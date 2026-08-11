#!/usr/bin/env python3
"""
visualize_failures.py — Generate visual error analysis report.

Produces a grid of:
  - False positives (high confidence, no GT box)
  - False negatives (GT box missed by model)

Each image annotated with: filename, confidence, condition metadata.
For human review before production sign-off. Do not rely on metrics alone.

Usage:
    python scripts/visualize_failures.py \\
        --model checkpoints/finetune/best.pt \\
        --split splits/test_split.json \\
        --env configs/environment/on_prem.yaml \\
        --output eval_results/failures/ \\
        --top-k 20
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IOU_THRESHOLD = 0.3   # IoU threshold for matching pred to GT


def box_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    """IoU between two (x1,y1,x2,y2) boxes."""
    xi1 = max(b1[0], b2[0]); yi1 = max(b1[1], b2[1])
    xi2 = min(b1[2], b2[2]); yi2 = min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    area2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> List[np.ndarray]:
    """Load YOLO-seg labels, return list of (x1,y1,x2,y2) bboxes in pixel coords."""
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        coords = list(map(float, parts[1:]))
        xs = coords[0::2]
        ys = coords[1::2]
        x1, y1, x2, y2 = min(xs)*img_w, min(ys)*img_h, max(xs)*img_w, max(ys)*img_h
        boxes.append(np.array([x1, y1, x2, y2]))
    return boxes


def annotate_image(img: np.ndarray, boxes_pred: list, boxes_gt: list,
                   fp_mask: list, fn_mask: list, title: str) -> np.ndarray:
    """Draw GT (green), FP (red), FN (orange) boxes on image."""
    out = img.copy()
    for box in boxes_gt:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for box, is_fp in zip(boxes_pred, fp_mask):
        x1, y1, x2, y2 = map(int, box[:4])
        color = (0, 0, 255) if is_fp else (255, 165, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    cv2.putText(out, title, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    return out


def make_contact_sheet(images: list, max_cols: int = 4, target_h: int = 300) -> np.ndarray:
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    resized = []
    for img in images:
        scale = target_h / img.shape[0]
        w = int(img.shape[1] * scale)
        resized.append(cv2.resize(img, (w, target_h)))
    # Pad to max width in row
    rows = []
    for i in range(0, len(resized), max_cols):
        chunk = resized[i:i+max_cols]
        max_w = max(c.shape[1] for c in chunk)
        padded = [cv2.copyMakeBorder(c, 0, 0, 0, max_w - c.shape[1], cv2.BORDER_CONSTANT) for c in chunk]
        while len(padded) < max_cols:
            padded.append(np.zeros((target_h, max_w, 3), dtype=np.uint8))
        rows.append(np.hstack(padded))
    max_row_w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, max_row_w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True, help="JSON split file")
    parser.add_argument("--env", default="configs/environment/on_prem.yaml")
    parser.add_argument("--output", default="eval_results/failures")
    parser.add_argument("--top-k", type=int, default=20, help="Number of FP/FN cases to show")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    import yaml
    from ultralytics import YOLO

    with open(args.env) as f:
        env = yaml.safe_load(f)
    base_data = Path(env["base_data_dir"])
    device = env.get("device", "0")

    with open(args.split) as f:
        entries = json.load(f)["images"]

    model = YOLO(args.model)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    fp_images, fn_images = [], []
    fp_confs, fn_confs = [], []

    for entry in entries:
        filename = entry.get("filename", "")
        img_path = base_data / "images/test" / filename
        label_path = base_data / "labels/test" / (Path(filename).stem + ".txt")

        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        results = model.predict(str(img_path), device=device, conf=args.conf, verbose=False)
        pred_boxes_xyxy = []
        pred_confs = []
        if results and results[0].boxes is not None and len(results[0].boxes):
            pboxes = results[0].boxes.xyxy.cpu().numpy()
            pconfs = results[0].boxes.conf.cpu().numpy()
            pred_boxes_xyxy = list(pboxes)
            pred_confs = list(pconfs)

        gt_boxes = load_gt_boxes(label_path, w, h)

        # Match preds to GTs
        matched_gt = set()
        fp_mask = []
        for pb in pred_boxes_xyxy:
            matched = False
            for gi, gb in enumerate(gt_boxes):
                if gi not in matched_gt and box_iou(pb, gb) >= IOU_THRESHOLD:
                    matched_gt.add(gi)
                    matched = True
                    break
            fp_mask.append(not matched)

        fn_mask = [i not in matched_gt for i in range(len(gt_boxes))]

        has_fp = any(fp_mask)
        has_fn = any(fn_mask)

        meta = f"{entry.get('time_of_day','?')}/{entry.get('weather','?')}"
        if has_fp:
            max_fp_conf = max((c for c, fp in zip(pred_confs, fp_mask) if fp), default=0.0)
            annotated = annotate_image(img, pred_boxes_xyxy, gt_boxes, fp_mask, fn_mask,
                                       f"FP conf={max_fp_conf:.2f} {meta}")
            fp_images.append((max_fp_conf, annotated))

        if has_fn:
            annotated = annotate_image(img, pred_boxes_xyxy, gt_boxes, fp_mask, fn_mask,
                                       f"FN missed={sum(fn_mask)} {meta}")
            fn_images.append((len(gt_boxes), annotated))

    # Sort by severity and take top-k
    fp_images.sort(key=lambda x: -x[0])
    fn_images.sort(key=lambda x: -x[0])
    fp_imgs = [img for _, img in fp_images[: args.top_k]]
    fn_imgs = [img for _, img in fn_images[: args.top_k]]

    if fp_imgs:
        sheet = make_contact_sheet(fp_imgs)
        cv2.imwrite(str(output_dir / "false_positives.jpg"), sheet)
        logger.info("False positive sheet saved (%d cases)", len(fp_imgs))

    if fn_imgs:
        sheet = make_contact_sheet(fn_imgs)
        cv2.imwrite(str(output_dir / "false_negatives.jpg"), sheet)
        logger.info("False negative sheet saved (%d cases)", len(fn_imgs))

    summary = {"fp_count": len(fp_images), "fn_count": len(fn_images)}
    with open(output_dir / "failure_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Done. FP: %d, FN: %d", summary["fp_count"], summary["fn_count"])


if __name__ == "__main__":
    main()
