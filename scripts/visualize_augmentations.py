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
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Add project root to sys.path so src.data.augmentations is importable
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.augmentations import build_albumentations_pipeline, load_augmentation_config


# ---------------------------------------------------------------------------
def _make_compose_pipeline(cfg: dict) -> "A.Compose | None":
    """Wrap factory list into A.Compose for visualisation."""
    transforms = build_albumentations_pipeline(cfg)
    if not transforms:
        return None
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
    np.random.seed(args.seed)

    with open(args.data) as f:
        data_cfg = yaml.safe_load(f)

    aug_cfg = load_augmentation_config(args.aug)
    if not aug_cfg.get("enabled", True):
        logger.warning("Augmentation is disabled in config. Showing originals only.")

    pipeline = _make_compose_pipeline(aug_cfg) if aug_cfg.get("enabled", True) else None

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
        if pipeline:
            aug_bgr = pipeline(image=img)["image"]
        else:
            aug_bgr = img.copy()
        orig_bgr = img.copy()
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
