#!/usr/bin/env python3
"""Offline image-build check: real transforms, YOLO integration and worker serialization."""
import pickle
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from importlib.metadata import version
    import numpy as np
    from ultralytics.data.augment import Albumentations
    from src.app.augmentation import resolve, kwargs
    from PIL import Image
    import cv2

    for package, required in {"ultralytics": "8.4.118", "albumentations": "1.4.3",
                              "numpy": "1.26.4", "opencv-python": "4.10.0.84",
                              "opencv-python-headless": "4.10.0.84",
                              "scipy": "1.14.1",
                              "scikit-image": "0.22.0", "scikit-learn": "1.4.2"}.items():
        installed = version(package)
        if installed != required:
            raise RuntimeError(f"{package}: expected {required}, found {installed}; install requirements.txt")
    random.seed(42)
    np.random.seed(42)
    image = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    # Exercise real image codecs too, rather than only synthetic in-memory arrays.
    with tempfile.TemporaryDirectory() as temporary:
        for extension in ("jpg", "png"):
            path = Path(temporary) / f"check.{extension}"
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(f"OpenCV could not encode {extension}")
            with Image.open(path) as decoded:
                decoded.verify()
            if cv2.imread(str(path)) is None:
                raise RuntimeError(f"OpenCV could not decode {extension}")
    presets = Path(__file__).resolve().parents[1] / "configs" / "presets"
    for path in sorted(presets.glob("*.yaml")):
        cfg = resolve({"mode": "preset", "name": path.stem})
        transforms = pickle.loads(pickle.dumps(kwargs(cfg)["augmentations"]))
        pipeline = Albumentations(transforms=transforms)
        # Force every transform once, including low-probability weather branches.
        for transform in transforms:
            output = transform(image=image.copy(), force_apply=True)["image"]
            if output.shape != image.shape or output.dtype != image.dtype:
                raise RuntimeError(f"Invalid transform output: {path.stem}/{type(transform).__name__}")
        result = pipeline({"img": image.copy()})["img"]
        if result.shape != image.shape or result.dtype != image.dtype:
            raise RuntimeError(f"Invalid composed output: {path.stem}")
        print(f"PASS {path.stem}")
    print("Augmentation dependencies and all presets passed (no GPU, model or dataset download).")


if __name__ == "__main__":
    main()
