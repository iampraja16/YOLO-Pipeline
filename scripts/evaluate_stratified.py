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


def write_temp_data_yaml(image_paths: list[str], data_yaml: str, split_name: str, directory: str) -> str:
    """Write a temporary data.yaml pointing at a subset of images."""
    import yaml

    with open(data_yaml, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # Write image list to a temp txt file
    img_list = Path(directory) / "images.txt"
    img_list.write_text("\n".join(image_paths) + "\n", encoding="utf-8")

    # Write minimal data.yaml
    subset_cfg = {
        "nc": len(base_cfg["names"]),
        "names": base_cfg["names"],
        "train": str(img_list),  # Required by YOLO validation; never used to train here.
        "val": str(img_list),
        "path": str(Path(directory).resolve()),
    }
    tmp_yaml = Path(directory) / "data.yaml"
    with open(tmp_yaml, "w") as f:
        yaml.safe_dump(subset_cfg, f)
    return str(tmp_yaml)


def resolve_test_images(entries, data_config, base_data):
    """Resolve manifest filenames relative to the configured test split directory."""
    test = data_config.get("test")
    if not isinstance(test, str) or Path(test).suffix.lower() == ".txt":
        raise ValueError("Stratified evaluation requires a test directory in data.yaml")
    test_dir = (Path(base_data) / test).resolve()
    groups = defaultdict(list)
    for entry in entries:
        filename = entry.get("filename")
        if not filename:
            raise ValueError("Every split entry requires filename")
        path = (test_dir / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        keys = ("time_of_day", "weather", "road_type", "glare")
        condition = "_".join(str(entry.get(k, "unknown")) for k in keys)
        groups[condition].append(str(path))
    if not groups:
        raise ValueError("No images to evaluate")
    return groups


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

    with open(args.data, encoding="utf-8") as stream:
        data_config = yaml.safe_load(stream)
    condition_groups = resolve_test_images(split_entries, data_config, base_data)

    results_by_condition = {}
    for cond, img_paths in condition_groups.items():
        logger.info("Evaluating condition: %s (%d images)", cond, len(img_paths))
        try:
            with tempfile.TemporaryDirectory() as temporary:
                tmp_yaml = write_temp_data_yaml(img_paths, args.data, cond, temporary)
                val_results = model.val(data=tmp_yaml, device=device, verbose=False)
            rd = val_results.results_dict
            results_by_condition[cond] = {
                "mAP50": float(rd["metrics/mAP50(B)"]),
                "precision": float(rd["metrics/precision(B)"]),
                "recall": float(rd["metrics/recall(B)"]),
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
    if any("error" in result for result in results_by_condition.values()):
        raise RuntimeError("One or more condition evaluations failed; inspect stratified_results.json")


if __name__ == "__main__":
    main()
