#!/usr/bin/env python3
"""
convert_annotations.py — Convert COCO JSON or Roboflow export → YOLO-seg format.

Supports:
  - COCO segmentation JSON (instances_*.json with segmentation polygons)
  - Roboflow YOLO-seg export (already YOLO format, pass-through with validation)

Usage:
    python scripts/convert_annotations.py \\
        --input annotations/coco_instances.json \\
        --format coco \\
        --output data/labels/train \\
        --images-dir data/images/train

    python scripts/convert_annotations.py \\
        --input roboflow_export/ \\
        --format roboflow_yolo \\
        --output data/labels/train
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# COCO JSON → YOLO-seg
# ---------------------------------------------------------------------------
def convert_coco(json_path: Path, output_dir: Path, images_dir: Path | None) -> None:
    with open(json_path) as f:
        coco = json.load(f)

    # Map image_id → filename and size
    img_info: dict[int, dict] = {img["id"]: img for img in coco.get("images", [])}

    # Map category_id → zero-indexed class_id
    # pothole → 0, hard-negatives in order after that
    categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
    cat_id_to_cls: dict[int, int] = {c["id"]: i for i, c in enumerate(categories)}
    logger.info("Categories: %s", {c["name"]: cat_id_to_cls[c["id"]] for c in categories})

    output_dir.mkdir(parents=True, exist_ok=True)

    # Group annotations by image
    from collections import defaultdict
    ann_by_image: dict[int, list] = defaultdict(list)
    for ann in coco.get("annotations", []):
        ann_by_image[ann["image_id"]].append(ann)

    n_written = 0
    for img_id, anns in ann_by_image.items():
        img = img_info[img_id]
        w, h = img["width"], img["height"]
        stem = Path(img["file_name"]).stem
        label_path = output_dir / f"{stem}.txt"

        lines = []
        for ann in anns:
            seg = ann.get("segmentation", [])
            if not seg or ann.get("iscrowd", 0):
                continue
            # Take the first (largest) polygon
            polygon = seg[0] if isinstance(seg[0], list) else seg
            cls_id = cat_id_to_cls.get(ann["category_id"], 0)

            # Normalise coordinates
            pts = [(polygon[i] / w, polygon[i + 1] / h) for i in range(0, len(polygon), 2)]
            flat = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
            lines.append(f"{cls_id} {flat}")

        if lines:
            label_path.write_text("\n".join(lines) + "\n")
            n_written += 1

    logger.info("Converted %d images → %s", n_written, output_dir)


# ---------------------------------------------------------------------------
# Roboflow YOLO-seg export (already correct format — validate + copy)
# ---------------------------------------------------------------------------
def convert_roboflow_yolo(src_dir: Path, output_dir: Path) -> None:
    """Validate and copy Roboflow YOLO-seg exports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for label_file in sorted(src_dir.rglob("*.txt")):
        if label_file.name == "classes.txt":
            continue
        # Basic validation: parse each line
        lines = label_file.read_text().splitlines()
        valid_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 7:  # class_id + ≥3 x,y pairs = 7 tokens minimum
                logger.warning("Skipping short line in %s: %s", label_file.name, line)
                continue
            valid_lines.append(line)
        dest = output_dir / label_file.name
        dest.write_text("\n".join(valid_lines) + "\n")
        n += 1
    logger.info("Copied/validated %d label files → %s", n, output_dir)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input: COCO JSON path or Roboflow dir")
    parser.add_argument("--format", required=True, choices=["coco", "roboflow_yolo"])
    parser.add_argument("--output", required=True, help="Output labels directory")
    parser.add_argument("--images-dir", default=None, help="Images dir (required for COCO)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    if args.format == "coco":
        convert_coco(
            json_path=Path(args.input),
            output_dir=output_dir,
            images_dir=Path(args.images_dir) if args.images_dir else None,
        )
    elif args.format == "roboflow_yolo":
        convert_roboflow_yolo(src_dir=Path(args.input), output_dir=output_dir)


if __name__ == "__main__":
    main()
