import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from ultralytics import YOLO

from src.data.color_transforms import ReverseChannels
from src.export.inference import export_best_inference, prepare_inference


class InferenceCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "best.pt"
        model = YOLO("yolo11n.yaml").model.half()
        model.names = {0: "vehicle", **{i: str(i) for i in range(1, 80)}}
        model.args = {"task": "detect", "augmentations": [ReverseChannels()]}
        self.checkpoint = {
            "model": None, "ema": model, "epoch": 7,
            "train_args": {"task": "detect", "imgsz": 640, "augmentations": [ReverseChannels()]},
        }
        torch.save(self.checkpoint, self.source)

    def test_real_custom_augmentation_checkpoint_exports_and_preserves_weights(self):
        before = hashlib.sha256(self.source.read_bytes()).digest()
        target = prepare_inference(self.source)
        self.assertEqual(target, self.root / "best-inference.pt")
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).digest(), before)
        cleaned = torch.load(target, weights_only=False, map_location="cpu")
        self.assertNotIn("augmentations", cleaned["train_args"])
        self.assertNotIn("augmentations", cleaned["ema"].args)
        self.assertEqual(cleaned["train_args"]["imgsz"], 640)
        self.assertEqual(cleaned["epoch"], 7)
        self.assertEqual(cleaned["ema"].names, self.checkpoint["ema"].names)
        for name, weight in self.checkpoint["ema"].state_dict().items():
            actual = cleaned["ema"].state_dict()[name]
            self.assertEqual(actual.dtype, weight.dtype)
            torch.testing.assert_close(actual, weight, rtol=0, atol=0)
        # best.pt after Ultralytics final_eval uses model instead of ema.
        cleaned["model"], cleaned["ema"] = cleaned["ema"], None
        cleaned["model"].args["augmentations"] = [ReverseChannels()]
        torch.save(cleaned, self.source)
        self.assertEqual(prepare_inference(self.source), target)

    def test_unknown_training_dependency_fails_without_replacing_previous_export(self):
        self.checkpoint["ema"].unexpected_training_object = ReverseChannels()
        torch.save(self.checkpoint, self.source)
        target = self.root / "best-inference.pt"
        target.write_bytes(b"previous verified model")
        with self.assertRaisesRegex(RuntimeError, "Isolated inference verification failed"):
            prepare_inference(self.source)
        self.assertEqual(target.read_bytes(), b"previous verified model")
        self.assertFalse(list(self.root.glob(".inference-*")))

    def test_rejects_overwriting_training_checkpoint(self):
        before = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, "must differ"):
            prepare_inference(self.source, self.source)
        self.assertEqual(self.source.read_bytes(), before)

    def test_exports_checkpoint_saved_before_final_validation(self):
        self.checkpoint["ema"].args = SimpleNamespace(task="detect", augmentations=[ReverseChannels()])
        torch.save(self.checkpoint, self.source)
        before = hashlib.sha256(self.source.read_bytes()).digest()
        exported = torch.load(prepare_inference(self.source), weights_only=False, map_location="cpu")
        self.assertFalse(hasattr(exported["ema"].args, "augmentations"))
        self.assertEqual(exported["ema"].args.task, "detect")
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).digest(), before)

    def test_training_callback_exports_best_checkpoint(self):
        trainer = SimpleNamespace(best=self.source, last=self.root / "last.pt")
        with patch("src.export.inference.prepare_inference") as prepare:
            export_best_inference(trainer)
        prepare.assert_called_once_with(self.source)

    def test_one_epoch_training_automatically_exports_portable_model(self):
        import numpy as np
        from PIL import Image
        import yaml

        images = self.root / "images"
        labels = self.root / "labels"
        images.mkdir()
        labels.mkdir()
        for index in range(4):
            image = np.random.default_rng(index).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(image).save(images / f"{index}.png")
            (labels / f"{index}.txt").write_text("0 0.5 0.5 0.3 0.3\n")
        data = self.root / "data.yaml"
        data.write_text(yaml.safe_dump({"path": str(self.root), "train": "images", "val": "images", "names": {0: "vehicle"}}))
        model = YOLO("yolo11n.yaml")
        model.add_callback("on_train_end", export_best_inference)
        model.train(
            data=str(data), epochs=1, batch=2, imgsz=64, device="cpu", workers=0,
            pretrained=False, amp=False, plots=False, val=False, warmup_epochs=0,
            project=str(self.root / "training"), name="smoke", exist_ok=True,
            augmentations=[ReverseChannels(), ReverseChannels()], mosaic=0,
        )
        weights = self.root / "training/smoke/weights"
        self.assertTrue((weights / "best-inference.pt").is_file())
        self.assertTrue((weights / "best.pt").is_file())
        self.assertTrue((weights / "last.pt").is_file())


if __name__ == "__main__":
    unittest.main()
