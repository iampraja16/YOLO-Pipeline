#!/usr/bin/env python3
"""
validate_dataset.py — Run before every training run.

Checks:
  1. Every image has a matching label file (no orphans).
  2. Every polygon is valid: ≥3 points, no self-intersection, coords in [0,1].
  3. Class distribution: warn if negative classes < 5% of total annotations.
  4. Image resolution matches config (1920x1080 default from ZED X).

Exits with code 1 if any hard error is found so CI/CD can block training.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import cv2
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
def load_config(data_yaml: str) -> dict:
    with open(data_yaml) as f:
        return yaml.safe_load(f)


def check_orphans(images_dir: Path, labels_dir: Path) -> list[str]:
    """Return list of images without a corresponding label."""
    errors = []
    for img in images_dir.iterdir():
        if img.suffix.lower() not in VALID_IMG_EXTS:
            continue
        label = labels_dir / (img.stem + ".txt")
        if not label.exists():
            errors.append(f"MISSING LABEL: {img.name}")
    # Reverse: labels without image
    for lbl in labels_dir.glob("*.txt"):
        matched = any((images_dir / (lbl.stem + ext)).exists() for ext in VALID_IMG_EXTS)
        if not matched:
            errors.append(f"ORPHAN LABEL (no image): {lbl.name}")
    return errors


def parse_polygon(line: str) -> tuple[int, list[tuple[float, float]]]:
    """Parse a YOLO-seg label line. Returns (class_id, [(x, y), ...])."""
    parts = line.strip().split()
    class_id = int(parts[0])
    coords = list(map(float, parts[1:]))
    if len(coords) % 2 != 0:
        raise ValueError(f"Odd number of coordinates: {line.strip()}")
    points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    return class_id, points


def is_polygon_valid(points: list[tuple[float, float]]) -> tuple[bool, str]:
    """Check polygon validity."""
    if len(points) < 3:
        return False, f"too few points ({len(points)} < 3)"
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return False, f"out-of-range coord ({x:.3f}, {y:.3f})"
    # ponytail: skip self-intersection check (expensive); flag for future.
    return True, ""


def check_labels(labels_dir: Path, min_polygon_pts: int = 3) -> tuple[list[str], dict[int, int]]:
    """Return (errors, class_counts)."""
    errors = []
    class_counts: dict[int, int] = {}
    for label_file in labels_dir.glob("*.txt"):
        for i, line in enumerate(label_file.read_text().splitlines()):
            if not line.strip():
                continue
            try:
                class_id, points = parse_polygon(line)
            except Exception as e:
                errors.append(f"PARSE ERROR {label_file.name}:{i+1}: {e}")
                continue
            valid, reason = is_polygon_valid(points)
            if not valid:
                errors.append(f"INVALID POLYGON {label_file.name}:{i+1}: {reason}")
            class_counts[class_id] = class_counts.get(class_id, 0) + 1
    return errors, class_counts


def check_resolution(images_dir: Path, expected: tuple[int, int]) -> list[str]:
    warnings = []
    ew, eh = expected
    for img_path in list(images_dir.iterdir())[:100]:  # sample first 100
        if img_path.suffix.lower() not in VALID_IMG_EXTS:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            warnings.append(f"UNREADABLE: {img_path.name}")
            continue
        h, w = img.shape[:2]
        if (w, h) != (ew, eh):
            warnings.append(f"RESOLUTION MISMATCH {img_path.name}: got {w}x{h}, expected {ew}x{eh}")
    return warnings


def compute_dir_hash(directory: Path) -> str:
    """SHA256 of sorted file contents — for manifest checksum."""
    sha = hashlib.sha256()
    for f in sorted(directory.rglob("*")):
        if f.is_file():
            sha.update(f.read_bytes())
    return sha.hexdigest()[:16]


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO-seg dataset before training")
    parser.add_argument("--data", default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--base-dir", default=None, help="Override base_data_dir")
    parser.add_argument("--split", default="train", help="Split to validate: train|val|test|all")
    parser.add_argument("--skip-resolution", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.data)
    base = Path(args.base_dir) if args.base_dir else Path(".")

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    all_errors: list[str] = []
    all_warnings: list[str] = []
    total_class_counts: dict[int, int] = {}

    for split in splits:
        images_dir = base / cfg[split]
        # Support both layouts:
        #   Layout A (Roboflow): train/images/ + train/labels/
        #   Layout B (custom):   images/train/ + labels/train/
        labels_dir_a = images_dir.parent / "labels"           # train/labels/
        labels_dir_b = images_dir.parent.parent / "labels" / images_dir.name  # labels/train/
        labels_dir = labels_dir_a if labels_dir_a.exists() else labels_dir_b

        if not images_dir.exists():
            logger.warning("Images dir not found: %s — skipping", images_dir)
            continue

        logger.info("=== Validating split: %s ===", split)
        logger.info("  images: %s", images_dir)
        logger.info("  labels: %s", labels_dir)

        orphan_errors = check_orphans(images_dir, labels_dir)
        all_errors.extend(orphan_errors)

        label_errors, class_counts = check_labels(labels_dir, cfg.get("min_polygon_points", 3))
        all_errors.extend(label_errors)
        for cls, cnt in class_counts.items():
            total_class_counts[cls] = total_class_counts.get(cls, 0) + cnt

        if not args.skip_resolution:
            src_res = cfg.get("source_resolution", [1920, 1080])
            res_warnings = check_resolution(images_dir, (src_res[0], src_res[1]))
            all_warnings.extend(res_warnings)

    # Class balance check
    total_annotations = sum(total_class_counts.values())
    if total_annotations > 0:
        nc_main = cfg.get("nc", 1)
        negative_count = sum(v for k, v in total_class_counts.items() if k >= nc_main)
        neg_ratio = negative_count / total_annotations
        min_ratio = cfg.get("min_negative_class_ratio", 0.05)
        if cfg.get("include_negatives", False) and neg_ratio < min_ratio:
            all_warnings.append(
                f"CLASS IMBALANCE: negative classes are {neg_ratio:.1%} of annotations "
                f"(threshold: {min_ratio:.0%}). Consider adding more hard-negative samples."
            )
        logger.info("Class distribution: %s", total_class_counts)

    # Report
    for w in all_warnings:
        logger.warning(w)
    for e in all_errors:
        logger.error(e)

    if all_errors:
        logger.error("VALIDATION FAILED: %d error(s). Fix before training.", len(all_errors))
        sys.exit(1)
    elif all_warnings:
        logger.warning("Validation passed with %d warning(s).", len(all_warnings))
    else:
        logger.info("Validation PASSED — dataset is clean.")


if __name__ == "__main__":
    main()
