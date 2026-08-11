#!/usr/bin/env python3
"""
visualize_augmentations.py — Sanity-check augmentation pipeline visually.

Loads N random images from the training set, applies the augmentation config,
and saves a grid of (original | augmented) pairs for human inspection.
Run this BEFORE a full training run to confirm augmentations look correct.

Usage:
    python scripts/visualize_augmentations.py \\
        --data configs/data.yaml \\
        --aug configs/augmentation.yaml \\
        --n 8 \\
        --output aug_preview/
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
def load_aug_config(aug_yaml: str) -> dict:
    with open(aug_yaml) as f:
        return yaml.safe_load(f)


def build_augmentation_pipeline(cfg: dict) -> A.Compose:
    """Build Albumentations pipeline from config dict."""
    transforms = []

    def _enabled(key: str) -> bool:
        return cfg.get(key, {}).get("enabled", True)

    def _p(key: str, default: float = 0.5) -> float:
        return cfg.get(key, {}).get("p", default)

    if _enabled("horizontal_flip"):
        transforms.append(A.HorizontalFlip(p=_p("horizontal_flip")))

    if _enabled("rotate"):
        rot = cfg.get("rotate", {})
        transforms.append(A.Rotate(limit=rot.get("limit", 15), p=rot.get("p", 0.4)))

    if _enabled("random_scale"):
        rs = cfg.get("random_scale", {})
        transforms.append(A.RandomScale(scale_limit=rs.get("scale_limit", 0.2), p=rs.get("p", 0.4)))

    if _enabled("perspective"):
        pv = cfg.get("perspective", {})
        transforms.append(A.Perspective(scale=tuple(pv.get("scale", [0.02, 0.05])), p=pv.get("p", 0.2)))

    if _enabled("motion_blur"):
        mb = cfg.get("motion_blur", {})
        transforms.append(A.MotionBlur(blur_limit=tuple(mb.get("blur_limit", [7, 21])), p=mb.get("p", 0.5)))

    if _enabled("rain"):
        r = cfg.get("rain", {})
        transforms.append(A.RandomRain(
            slant_lower=r.get("slant_lower", -10),
            slant_upper=r.get("slant_upper", 10),
            drop_length=r.get("drop_length", 20),
            drop_width=r.get("drop_width", 1),
            blur_value=r.get("blur_value", 3),
            brightness_coefficient=r.get("brightness_coefficient", 0.8),
            p=r.get("p", 0.3),
        ))

    if _enabled("fog"):
        fg = cfg.get("fog", {})
        transforms.append(A.RandomFog(
            fog_coef_lower=fg.get("fog_coef_lower", 0.1),
            fog_coef_upper=fg.get("fog_coef_upper", 0.3),
            alpha_coef=fg.get("alpha_coef", 0.08),
            p=fg.get("p", 0.2),
        ))

    if _enabled("brightness_contrast"):
        bc = cfg.get("brightness_contrast", {})
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=bc.get("brightness_limit", 0.3),
            contrast_limit=bc.get("contrast_limit", 0.3),
            p=bc.get("p", 0.6),
        ))

    if _enabled("gamma"):
        gm = cfg.get("gamma", {})
        transforms.append(A.RandomGamma(gamma_limit=tuple(gm.get("gamma_limit", [60, 140])), p=gm.get("p", 0.3)))

    if _enabled("hue_saturation_value"):
        hsv = cfg.get("hue_saturation_value", {})
        transforms.append(A.HueSaturationValue(
            hue_shift_limit=hsv.get("hue_shift_limit", 10),
            sat_shift_limit=hsv.get("sat_shift_limit", 20),
            val_shift_limit=hsv.get("val_shift_limit", 20),
            p=hsv.get("p", 0.4),
        ))

    if _enabled("clahe"):
        cl = cfg.get("clahe", {})
        transforms.append(A.CLAHE(
            clip_limit=tuple(cl.get("clip_limit", [1.0, 4.0])),
            tile_grid_size=tuple(cl.get("tile_grid_size", [8, 8])),
            p=cl.get("p", 0.3),
        ))

    return A.Compose(transforms)


def make_grid(pairs: list[tuple[np.ndarray, np.ndarray]], cols: int = 4) -> np.ndarray:
    """Arrange (original, augmented) pairs into a grid."""
    rows = []
    for orig, aug in pairs:
        h = max(orig.shape[0], aug.shape[0])
        # pad to same height
        orig_padded = cv2.copyMakeBorder(orig, 0, h - orig.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        aug_padded = cv2.copyMakeBorder(aug, 0, h - aug.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        rows.append(np.hstack([orig_padded, aug_padded]))

    # Pad all rows to same width
    max_w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]

    # Stack in columns of `cols` pairs
    result_rows = []
    for i in range(0, len(rows), cols):
        chunk = rows[i : i + cols]
        # Pad chunk to cols items
        while len(chunk) < cols:
            chunk.append(np.zeros_like(chunk[0]))
        row_h = max(c.shape[0] for c in chunk)
        chunk = [cv2.copyMakeBorder(c, 0, row_h - c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in chunk]
        result_rows.append(np.hstack(chunk))
    return np.vstack(result_rows)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--aug", default="configs/augmentation.yaml")
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--n", type=int, default=8, help="Number of sample images")
    parser.add_argument("--output", default="aug_preview")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    with open(args.data) as f:
        data_cfg = yaml.safe_load(f)

    aug_cfg = load_aug_config(args.aug)
    if not aug_cfg.get("enabled", True):
        logger.warning("Augmentation is disabled in config. Showing originals only.")

    pipeline = build_augmentation_pipeline(aug_cfg) if aug_cfg.get("enabled", True) else None

    images_dir = Path(args.base_dir) / data_cfg["train"]
    if not images_dir.exists():
        logger.error("Images dir not found: %s", images_dir)
        return

    img_files = [p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not img_files:
        logger.error("No images found in %s", images_dir)
        return

    samples = random.sample(img_files, min(args.n, len(img_files)))
    pairs = []
    for img_path in samples:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if pipeline:
            aug = pipeline(image=img_rgb)["image"]
        else:
            aug = img_rgb.copy()
        orig_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        aug_bgr = cv2.cvtColor(aug, cv2.COLOR_RGB2BGR)
        # Add label
        cv2.putText(orig_bgr, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(aug_bgr, "Augmented", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        pairs.append((orig_bgr, aug_bgr))

    grid = make_grid(pairs)
    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)
    output_file = out_path / "augmentation_preview.jpg"
    cv2.imwrite(str(output_file), grid)
    logger.info("Augmentation preview saved: %s", output_file)


if __name__ == "__main__":
    main()
