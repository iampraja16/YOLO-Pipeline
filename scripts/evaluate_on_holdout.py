#!/usr/bin/env python3
"""
evaluate_on_holdout.py — Final evaluation on the held-out test set.

This script uses the test split that was NEVER touched during training or HPO.
Run only when a model is being considered for production.

Usage:
    python scripts/evaluate_on_holdout.py \\
        --model checkpoints/finetune/best.pt \\
        --data configs/data.yaml \\
        --env configs/environment/on_prem.yaml \\
        --output eval_results/holdout/
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--env", default="configs/environment/on_prem.yaml")
    parser.add_argument("--output", default="eval_results/holdout")
    args = parser.parse_args()

    import tempfile

    import yaml
    from ultralytics import YOLO
    from src.evaluation.metrics import compute_detection_metrics, save_metrics

    with open(args.env) as f:
        env = yaml.safe_load(f)
    device = env.get("device", "0")

    # Resolve data.yaml: inject base_data_dir as YOLO 'path' key so that
    # relative paths (train/images, valid/images, test/images) resolve correctly.
    with open(args.data) as f:
        data_cfg = yaml.safe_load(f) or {}
    base_data_dir = env.get("base_data_dir", "")
    if not base_data_dir:
        logger.warning("base_data_dir not set in env config — dataset may not be found.")
    data_cfg["path"] = str(base_data_dir)
    tmp_data = tempfile.NamedTemporaryFile(
        mode="w", suffix="_data.yaml", delete=False, dir="/tmp"
    )
    yaml.dump(data_cfg, tmp_data)
    tmp_data.close()
    logger.info("Dataset root resolved to: %s", base_data_dir)

    logger.info("Loading model: %s", args.model)
    model = YOLO(args.model)

    logger.info("Running holdout evaluation on test split...")
    # Force split=test to use the test images only
    results = model.val(data=tmp_data.name, split="test", device=device)

    metrics = {}
    for k, v in results.results_dict.items():
        if v is not None:
            metrics[k.replace("metrics/", "")] = float(v)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, output_dir / "holdout_metrics.json")

    logger.info("Holdout evaluation complete:")
    for k, v in metrics.items():
        logger.info("  %s: %.4f", k, v)

    logger.info("Results saved to %s", output_dir)


if __name__ == "__main__":
    main()
