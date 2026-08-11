#!/usr/bin/env python3
"""
evaluate_severity_accuracy.py — Evaluate severity classification accuracy.

Takes test images with ground-truth manual diameter measurements,
runs model inference + depth-based diameter calculation,
outputs a 3x3 confusion matrix (low/medium/high) and error distribution.

Usage:
    python scripts/evaluate_severity_accuracy.py \\
        --model checkpoints/finetune/best.pt \\
        --test-manifest splits/test_split.json \\
        --depth-dir data/depth_maps/test \\
        --gt-measurements data/gt_measurements.json \\
        --output eval_results/severity/ \\
        --env configs/environment/on_prem.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test-manifest", required=True, help="JSON split file")
    parser.add_argument("--depth-dir", required=True)
    parser.add_argument("--gt-measurements", required=True, help="JSON: {filename: {diameter_cm, severity}}")
    parser.add_argument("--output", default="eval_results/severity")
    parser.add_argument("--env", default="configs/environment/on_prem.yaml")
    args = parser.parse_args()

    import yaml, cv2
    from ultralytics import YOLO
    from src.evaluation.severity import SeverityEvaluator

    with open(args.env) as f:
        env = yaml.safe_load(f)
    device = env.get("device", "0")

    with open(args.test_manifest) as f:
        manifest = json.load(f)["images"]

    with open(args.gt_measurements) as f:
        gt_data = json.load(f)  # {filename: {diameter_cm, severity}}

    model = YOLO(args.model)
    depth_dir = Path(args.depth_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = SeverityEvaluator()
    samples = []

    for entry in manifest:
        filename = entry.get("filename", "")
        gt = gt_data.get(filename)
        if gt is None:
            continue  # no ground truth for this image — skip

        img_path = Path(env["base_data_dir"]) / "images/test" / filename
        depth_path = depth_dir / (Path(filename).stem + ".npy")

        if not img_path.exists() or not depth_path.exists():
            logger.warning("Missing image or depth for %s — skipping", filename)
            continue

        # Run inference
        results = model.predict(str(img_path), device=device, verbose=False)
        if not results or results[0].masks is None:
            continue

        # Use the highest-confidence mask
        best_idx = int(results[0].boxes.conf.argmax())
        mask_data = results[0].masks.data[best_idx].cpu().numpy()
        # Resize mask to original image size
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        mask = cv2.resize(mask_data.astype(np.float32), (w, h)) > 0.5
        mask = mask.astype(np.uint8)

        depth_map = np.load(str(depth_path)).astype(np.float32)

        samples.append({
            "mask": mask,
            "depth_map": depth_map,
            "gt_diameter_cm": float(gt["diameter_cm"]),
            "gt_severity": gt["severity"],
        })

    if not samples:
        logger.error("No samples with ground truth found. Check --gt-measurements path.")
        sys.exit(1)

    logger.info("Evaluating severity on %d samples...", len(samples))
    results = evaluator.evaluate(samples)

    # Print confusion matrix
    cm = results["confusion_matrix"]
    classes = ["low", "medium", "high"]
    logger.info("Confusion matrix (rows=GT, cols=Pred):")
    logger.info("%-10s %s", "", "  ".join(f"{c:>8}" for c in classes))
    for i, cls in enumerate(classes):
        logger.info("%-10s %s", cls, "  ".join(f"{cm[i,j]:>8d}" for j in range(3)))

    logger.info("Per-class recall: %s", results["per_class_recall"])
    logger.info("Mean diameter error: %.1f cm", results["mean_diameter_error_cm"])
    logger.info("Accuracy: %.3f", results["accuracy"])

    # Save
    out = {
        "confusion_matrix": cm.tolist(),
        "per_class_recall": results["per_class_recall"],
        "mean_diameter_error_cm": results["mean_diameter_error_cm"],
        "accuracy": results["accuracy"],
        "n_samples": len(samples),
    }
    with open(output_dir / "severity_eval.json", "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Results saved to %s", output_dir)


if __name__ == "__main__":
    main()
