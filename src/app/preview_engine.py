"""Render an isolated CPU sample from the Ultralytics training transform graph."""

import base64
import hashlib
import json
import os
import random
from importlib.metadata import version
from pathlib import Path

from . import augmentation
from .dataset import load_dataset


# Only public preset keys are accepted as effect names.
GEOMETRIC_KEYS = {
    "rotation": "degrees", "translation": "translate", "scale_range": "scale",
    "shear": "shear", "perspective": "perspective", "fliplr": "fliplr", "flipud": "flipud",
    "hsv_h": "hsv_h", "hsv_s": "hsv_s", "hsv_v": "hsv_v",
}
MIX_KEYS = {"mosaic", "mixup", "cutmix", "copy_paste"}
PROBABILITY_KEYS = {"fliplr", "flipud"} | MIX_KEYS


def _safe_file(root, path):
    return path.is_relative_to(root) and path.resolve() == path


def _training_paths(root, train, formats):
    if not train.is_relative_to(root):
        raise ValueError("Split train harus berada di dalam folder dataset.")
    paths = []
    for folder, directories, files in os.walk(train):
        parent = Path(folder)
        directories[:] = [name for name in directories if _safe_file(root, parent / name)]
        for name in files:
            path = parent / name
            if path.suffix.lower().lstrip(".") in formats and _safe_file(root, path) and path.is_file():
                paths.append(str(path))
    return sorted(paths)


def _effective_settings(resolved, task, effect, epoch, epochs):
    from ultralytics.cfg import get_cfg
    from src.data.augmentations import build_ultralytics_aug_kwargs

    hyp = get_cfg(overrides=augmentation.kwargs(resolved))
    mosaic_closed = bool(hyp.close_mosaic and 0 <= epochs - hyp.close_mosaic <= epoch)
    if not effect:
        return hyp, mosaic_closed

    if effect == "copy_paste" and task != "segment":
        raise ValueError("Copy-paste memerlukan polygon segmentasi.")
    off = build_ultralytics_aug_kwargs({"enabled": False})
    off["augmentations"] = []
    if effect == "geometric":
        off.update({key: getattr(hyp, key) for key in GEOMETRIC_KEYS.values()})
    elif effect in GEOMETRIC_KEYS or effect in MIX_KEYS:
        key = GEOMETRIC_KEYS.get(effect, effect)
        off[key] = 1.0 if key in PROBABILITY_KEYS else getattr(hyp, key)
    elif effect in resolved and effect not in {"enabled", "geometric"}:
        # The pinned factory owns effect parameters. Only this preview forces the selected effect.
        forced = dict(resolved[effect], enabled=True, p=1.0)
        off["augmentations"] = augmentation.kwargs({"enabled": True, effect: forced})["augmentations"]
    else:
        raise ValueError("Efek tidak tersedia pada resep ini.")
    return get_cfg(overrides=off), False


def _sample_labels(image, label_file, task, count):
    import numpy as np
    from ultralytics.utils.ops import segments2boxes

    segments = []
    rows = []
    if label_file.is_file():
        for line in label_file.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            label, *values = line.split()
            try:
                class_id = int(label)
                points = np.array(values, dtype=np.float32)
            except ValueError as exc:
                raise ValueError(f"Label harus berisi angka yang valid: {image.name}") from exc
            if (
                not 0 <= class_id < count
                or not np.all((0 <= points) & (points <= 1))
                or (task == "segment" and (len(points) < 6 or len(points) % 2))
                or (task == "detect" and (len(points) != 4 or points[2:].min() <= 0))
            ):
                raise ValueError(f"Anotasi tidak sesuai dengan task {task}: {image.name}")
            if task == "segment":
                segments.append(points.reshape(-1, 2))
                rows.append([class_id])
            else:
                rows.append([class_id, *points])
    if segments:
        labels = np.concatenate((np.asarray(rows, dtype=np.float32), segments2boxes(segments)), axis=1)
    else:
        labels = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    _, unique = np.unique(labels, axis=0, return_index=True)
    if len(unique) != len(labels):
        labels = labels[unique]
        segments = [segments[index] for index in unique] if segments else []
    return {
        "im_file": str(image), "cls": labels[:, :1], "bboxes": labels[:, 1:],
        "segments": segments, "keypoints": None, "normalized": True, "bbox_format": "xywh",
    }


def _frame(labels, task):
    import cv2
    import numpy as np

    frame = np.ascontiguousarray(labels["img"])
    height, width = frame.shape[:2]
    instances = labels["instances"]
    instances.convert_bbox("xywh")
    instances.normalize(width, height)
    coordinates = instances.bboxes
    if task == "segment":
        coordinates = [segment.reshape(-1) for segment in instances.segments]
    ok, data = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("Gambar preview tidak bisa dikodekan.")
    return {
        "image": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
        "width": width, "height": height,
        "annotations": [
            {"class_id": int(class_id[0]), "coordinates": np.clip(points.astype(float), 0, 1).round(6).tolist()}
            for class_id, points in zip(labels["cls"], coordinates)
        ],
    }


def render_preview(
    data_yaml: Path, sample: str, task: str, selection: dict, seed: int, imgsz: int,
    effect: str | None = None, epoch: int = 0, epochs: int = 100,
) -> dict:
    import copy
    import tempfile

    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import RandomPerspective
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import IMG_FORMATS, img2label_paths

    if task not in {"detect", "segment"} or not 0 <= epoch < epochs:
        raise ValueError("Task atau posisi epoch preview tidak valid.")
    if not 32 <= imgsz <= 1280 or imgsz % 32:
        raise ValueError("Ukuran preview harus 32–1280 piksel dan kelipatan 32.")
    yaml = data_yaml.resolve(strict=True)
    root = yaml.parent
    data, _ = load_dataset(yaml)
    train = Path(data["train"])
    candidates = _training_paths(root, train, IMG_FORMATS)
    if Path(sample).is_absolute():
        raise ValueError("Pilih gambar melalui ID relatif dataset.")
    selected = str(root / sample)
    if selected not in candidates:
        raise ValueError("Pilih gambar dari split train yang diizinkan.")
    names = data["names"]
    ordered_names = [names[key] for key in sorted(names, key=int)] if isinstance(names, dict) else names
    start = candidates.index(selected)
    resolved = augmentation.resolve(selection)
    hyp, mosaic_closed = _effective_settings(resolved, task, effect, epoch, epochs)

    class ReadOnlyDataset(YOLODataset):
        def get_img_files(self, _path):
            return candidates

        def get_labels(self):
            # Load only requested images and labels. Native scanning can write dataset caches.
            return [None] * len(self.im_files)

        def get_image_and_label(self, index):
            image = Path(self.im_files[index])
            relative = image.relative_to(root).as_posix()
            if not _safe_file(root, image):
                raise ValueError("Sumber gambar mengarah ke luar dataset.")
            sources.append(relative)
            if self.labels[index] is None:
                label_file = Path(img2label_paths([str(image)])[0])
                if label_file == image or not _safe_file(root, label_file):
                    raise ValueError(f"Folder label tidak valid untuk {relative}")
                self.labels[index] = _sample_labels(image, label_file, task, len(ordered_names))
            return super().get_image_and_label(index)

    # Only used inside the preview process. A fixed seed must not affect a trainer's RNG.
    def set_seed():
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)

    sources = []
    cv2.setNumThreads(1)
    set_seed()
    with tempfile.TemporaryDirectory(prefix="yolo-preview-") as temp:
        dataset = ReadOnlyDataset(img_path=str(train), imgsz=imgsz, augment=True, hyp=hyp, data=data, task=task)
        dataset.npy_files = [Path(temp) / "disabled.npy"] * len(dataset)
        if mosaic_closed:
            dataset.close_mosaic(hyp=hyp)
        original = dataset.get_image_and_label(start)
        neutral = RandomPerspective(degrees=0, translate=0, scale=0, shear=0, perspective=0, size=(imgsz, imgsz))
        baseline = _frame(neutral(copy.deepcopy(original)), task)
        # A preview replaces training's rolling image history with a repeatable warm buffer.
        warm = random.Random(seed).sample(range(len(dataset)), min(len(dataset), dataset.max_buffer_length))
        dataset.buffer = [index for index in warm if index != start] + [start]
        sources.clear()
        set_seed()
        labels = dataset.get_image_and_label(start)
        # Format converts polygons into raster training targets; the overlay needs their pre-raster vertices.
        for transform in dataset.transforms.transforms[:-1]:
            labels = transform(labels)
        result = _frame(labels, task)
    return {
        "original": baseline, "result": result, "sources": list(dict.fromkeys(sources)),
        "task": task, "imgsz": imgsz, "seed": seed, "epoch": epoch, "epochs": epochs,
        "effect": effect, "mosaic_closed": mosaic_closed, "names": ordered_names,
        "recipe_revision": hashlib.sha256(
            json.dumps(resolved, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16],
        "changed": baseline != result,
        "versions": {name: version(name) for name in ("ultralytics", "albumentations", "numpy")},
    }
