#!/usr/bin/env python3
"""
evaluate_stratified.py — Per-condition evaluation.

Breaks mAP / precision / recall by operating condition tags:
  - time_of_day: day / night / dusk
  - weather: dry / wet / rain
  - road_type: identifier for the toll road segment

Outputs a table + JSON. Aggregate-only metrics hide safety-critical failures
in night/rain conditions. This script surfaces them.

Usage:
    python scripts/evaluate_stratified.py \\
        --model checkpoints/finetune/best.pt \\
        --manifest dataset_manifest.yaml \\
        --split splits/test_split.json \\
        --data configs/data.yaml \\
        --env configs/environment/on_prem.yaml \\
        --output eval_results/stratified/
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def write_temp_data_yaml(image_paths: list[str], data_yaml: str, split_name: str) -> str:
    """Write a temporary data.yaml pointing at a subset of images."""
    import yaml, shutil

    with open(data_yaml) as f:
        base_cfg = yaml.safe_load(f)

    # Write image list to a temp txt file
    tmp_dir = tempfile.mkdtemp()
    img_list = Path(tmp_dir) / "images.txt"
    img_list.write_text("\n".join(image_paths) + "\n")

    # Write minimal data.yaml
    subset_cfg = {
        "nc": base_cfg["nc"],
        "names": base_cfg["names"],
        "val": str(img_list),
    }
    tmp_yaml = Path(tmp_dir) / f"data_{split_name}.yaml"
    with open(tmp_yaml, "w") as f:
        yaml.safe_dump(subset_cfg, f)
    return str(tmp_yaml)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", default="dataset_manifest.yaml")
    parser.add_argument("--split", required=True, help="JSON split file")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--env", default="configs/environment/on_prem.yaml")
    parser.add_argument("--output", default="eval_results/stratified")
    args = parser.parse_args()

    import yaml
    from ultralytics import YOLO

    with open(args.env) as f:
        env = yaml.safe_load(f)
    device = env.get("device", "0")
    base_data = Path(env["base_data_dir"])

    with open(args.split) as f:
        split_entries = json.load(f)["images"]

    model = YOLO(args.model)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group by condition
    CONDITION_KEYS = ["time_of_day", "weather", "road_type"]
    condition_groups: dict[str, list[str]] = defaultdict(list)
    for entry in split_entries:
        parts = [str(entry.get(k, "unknown")) for k in CONDITION_KEYS]
        cond = "_".join(parts)
        img_path = str(base_data / "images/test" / entry.get("filename", ""))
        condition_groups[cond].append(img_path)

    results_by_condition = {}
    for cond, img_paths in condition_groups.items():
        logger.info("Evaluating condition: %s (%d images)", cond, len(img_paths))
        tmp_yaml = write_temp_data_yaml(img_paths, args.data, cond)
        try:
            val_results = model.val(data=tmp_yaml, device=device, verbose=False)
            rd = val_results.results_dict
            results_by_condition[cond] = {
                "mAP50": float(rd.get("metrics/mAP50(B)", 0)),
                "precision": float(rd.get("metrics/precision(B)", 0)),
                "recall": float(rd.get("metrics/recall(B)", 0)),
                "n_images": len(img_paths),
            }
        except Exception as e:
            logger.warning("Evaluation failed for condition %s: %s", cond, e)
            results_by_condition[cond] = {
                "mAP50": None, "precision": None, "recall": None, "n_images": len(img_paths),
                "error": str(e),
            }

    # Print table
    print(f"\n{'Condition':<40} {'N':>6} {'mAP50':>8} {'Prec':>8} {'Recall':>8}")
    print("-" * 75)
    for cond, m in sorted(results_by_condition.items()):
        mAP = f"{m['mAP50']:.4f}" if m.get("mAP50") is not None else "  N/A"
        prec = f"{m['precision']:.4f}" if m.get("precision") is not None else "   N/A"
        rec = f"{m['recall']:.4f}" if m.get("recall") is not None else "   N/A"
        print(f"{cond:<40} {m['n_images']:>6} {mAP:>8} {prec:>8} {rec:>8}")

    # Save
    with open(output_dir / "stratified_results.json", "w") as f:
        json.dump(results_by_condition, f, indent=2)
    logger.info("Stratified results saved to %s", output_dir)


if __name__ == "__main__":
    main()
