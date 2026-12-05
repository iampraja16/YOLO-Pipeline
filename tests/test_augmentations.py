import pickle
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Load PyTorch DLLs before scikit-learn's OpenMP runtime on Windows.
import torch
import albumentations as A
import cv2
import numpy as np
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Albumentations
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.instance import Instances

from src.app.augmentation import resolve, kwargs
from src.data.augmentations import (
    build_albumentations_pipeline, build_training_augmentation,
    verify_training_augmentation,
)
from src.training.trainer import PotholeTrainer


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def test_rgb_clahe_matches_reference_and_preserves_labels(self):
        cfg = {"clahe": {"enabled": True, "clip_limit": [2, 2], "p": 1}}
        pipeline = Albumentations(transforms=build_albumentations_pipeline(cfg))
        boxes = np.array([[.5, .5, .25, .25]], dtype=np.float32)
        instances = Instances(boxes.copy(), bbox_format="xywh", normalized=True)
        classes = np.array([[0]], dtype=np.float32)
        out = pipeline({"img": self.image.copy(), "instances": instances, "cls": classes})
        reference = A.CLAHE(clip_limit=(2, 2), p=1)(image=self.image[..., ::-1].copy())["image"][..., ::-1]
        np.testing.assert_array_equal(out["img"], reference)
        np.testing.assert_array_equal(out["instances"].bboxes, boxes)
        self.assertIs(out["cls"], classes)
        self.assertFalse(np.array_equal(out["img"], self.image))

    def test_disabled_is_identity_and_disables_all_native_augmentation(self):
        args = build_training_augmentation({"enabled": False})
        self.assertEqual(args.pop("augmentations"), [])
        self.assertTrue(all(value == 0 for value in args.values()))
        result = Albumentations(transforms=[])({"img": self.image.copy()})
        np.testing.assert_array_equal(result["img"], self.image)

    def test_gamma_direction_and_preview_match_training(self):
        from scripts.visualize_augmentations import _make_compose_pipeline
        image = np.full((32, 32, 3), 32, np.uint8)
        for gamma, brighter in ((75, True), (130, False)):
            cfg = {"gamma": {"gamma_limit": [gamma, gamma], "p": 1}}
            preview = _make_compose_pipeline(cfg)(image=image.copy())["image"]
            training = Albumentations(transforms=build_albumentations_pipeline(cfg))({"img": image.copy()})["img"]
            np.testing.assert_array_equal(preview, training)
            self.assertEqual(float(preview.mean()) > 32, brighter)

    def test_transforms_survive_worker_pickle_and_albumentations_serialization(self):
        for name in ("traffic-pretrain-v1", "traffic-night-finetune-v1"):
            transforms = kwargs(resolve({"mode": "preset", "name": name}))["augmentations"]
            for restored in (pickle.loads(pickle.dumps(transforms)),
                             [A.from_dict(A.to_dict(t)) for t in transforms]):
                random.seed(8); np.random.seed(8)
                expected = A.Compose(transforms)(image=self.image.copy())["image"]
                random.seed(8); np.random.seed(8)
                actual = A.Compose(restored)(image=self.image.copy())["image"]
                np.testing.assert_array_equal(expected, actual)

    def test_both_stages_build_real_dataloader_and_save_effective_settings(self):
        trainer = PotholeTrainer.__new__(PotholeTrainer)
        trainer.cfg = yaml.safe_load(Path("configs/training.yaml").read_text())
        trainer.env = {"device": "cpu", "workers": 0}
        trainer.resume = False
        trainer._build_data_config = Mock(return_value="unused.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer.base_output = root
            (root / "images").mkdir(); (root / "labels").mkdir()
            self.assertTrue(cv2.imwrite(str(root / "images/test.jpg"), self.image))
            self.assertGreater((root / "images/test.jpg").stat().st_size, 0)
            (root / "labels/test.txt").write_text("0 0.5 0.5 0.25 0.25\n")
            for stage, mosaic in (("pretrain", .3), ("finetune", 0.0)):
                with self.subTest(stage=stage):
                    args = trainer._build_train_kwargs(trainer.cfg[stage], stage)
                    self.assertEqual(args["mosaic"], mosaic)
                    args.update(imgsz=64, batch=1, workers=0)
                    hyp = get_cfg(overrides=args)
                    dataset = YOLODataset(str(root / "images"), imgsz=64, batch_size=1,
                                          augment=True, hyp=hyp, data={"names": {0: "car"}})
                    sample = dataset[0]
                    self.assertEqual(tuple(sample["img"].shape), (3, 64, 64))
                    context = SimpleNamespace(args=hyp, train_loader=SimpleNamespace(dataset=dataset), save_dir=root)
                    verify_training_augmentation(context)
                    recorded = yaml.safe_load((root / "augmentation_effective.yaml").read_text())
                    self.assertEqual(recorded["geometry"]["mosaic"], mosaic)
                    self.assertEqual(recorded["input_color"], "BGR")
                    self.assertGreater(len(recorded["transforms"]), 2)

    def test_missing_dataloader_pipeline_fails(self):
        context = SimpleNamespace(args=SimpleNamespace(augmentations=[]),
                                  train_loader=SimpleNamespace(dataset=SimpleNamespace(transforms=[])))
        with self.assertRaisesRegex(RuntimeError, "missing"):
            verify_training_augmentation(context)

    def test_wrapper_failure_is_not_silently_ignored(self):
        with patch("ultralytics.data.augment.Albumentations", return_value=SimpleNamespace(transform=None)):
            with self.assertRaisesRegex(RuntimeError, "could not build"):
                build_training_augmentation({"enabled": False})

    def test_invalid_geometry_and_config_types_fail(self):
        with self.assertRaises(ValueError):
            build_training_augmentation({"geometric": {"scale_range": [.8, 1.1]}})
        for cfg in ({"enabled": "false"}, {"gamma": None}, {"gamma": {"enabled": "yes"}}):
            with self.assertRaises(ValueError):
                resolve({"mode": "custom", "config": cfg})


if __name__ == "__main__":
    unittest.main()
