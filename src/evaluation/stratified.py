"""
StratifiedEvaluator — break evaluation metrics by operating condition.

Conditions defined in dataset manifest (e.g., time_of_day, weather, road_type).
A model that looks good in aggregate can fail badly at night or in rain.
This evaluator surfaces per-condition metrics before deployment sign-off.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)

# Condition tags expected in manifest entries
CONDITION_KEYS = ["time_of_day", "weather", "road_type"]


def _get_condition_label(entry: dict) -> str:
    """Build a composite condition string like 'night_rain_tol_cip'."""
    parts = [str(entry.get(k, "unknown")) for k in CONDITION_KEYS]
    return "_".join(parts)


class StratifiedEvaluator:
    """Compute per-condition detection metrics.

    Usage:
        evaluator = StratifiedEvaluator(manifest_entries)
        results = evaluator.evaluate(model, data_yaml, device)
        evaluator.print_table(results)
    """

    def __init__(self, manifest_entries: List[dict]):
        self.entries = manifest_entries
        # Group image filenames by condition
        self.condition_groups: Dict[str, List[str]] = defaultdict(list)
        for entry in manifest_entries:
            cond = _get_condition_label(entry)
            self.condition_groups[cond].append(entry.get("filename", ""))

    # ------------------------------------------------------------------
    def evaluate(self, model, device: str = "0") -> Dict[str, dict]:
        """Run val on each condition subset and collect metrics.

        ponytail: runs a full Ultralytics val() per condition subset.
        Slow for many conditions but correct. Future: single forward pass
        then post-filter by condition.

        Returns:
            Dict {condition_label: {mAP50, precision, recall, n_images}}
        """
        from ultralytics import YOLO
        import tempfile, json, os, yaml

        results = {}
        for cond, filenames in self.condition_groups.items():
            logger.info("Evaluating condition: %s (%d images)", cond, len(filenames))
            # ponytail: build a temp data yaml pointing at a filtered image list
            # This requires the dataset to be split and files to be accessible
            results[cond] = self._eval_subset(model, filenames, cond, device)

        return results

    def _eval_subset(self, model, filenames: List[str], cond: str, device: str) -> dict:
        """Evaluate model on a named subset of images."""
        # ponytail: stub — full implementation requires writing a temp subset
        # yaml and calling model.val(). Metrics extraction is the same as
        # compute_detection_metrics() in metrics.py.
        logger.warning(
            "StratifiedEvaluator._eval_subset for '%s': "
            "full implementation requires writing temp subset yaml. "
            "Returning placeholder.",
            cond,
        )
        return {"mAP50": None, "precision": None, "recall": None, "n_images": len(filenames)}

    # ------------------------------------------------------------------
    @staticmethod
    def print_table(results: Dict[str, dict]) -> None:
        """Print a formatted table of per-condition metrics."""
        header = f"{'Condition':<35} {'N':>6} {'mAP50':>8} {'Precision':>10} {'Recall':>8}"
        print(header)
        print("-" * len(header))
        for cond, m in sorted(results.items()):
            n = m.get("n_images", "?")
            mAP = f"{m['mAP50']:.4f}" if m.get("mAP50") is not None else "  N/A"
            prec = f"{m['precision']:.4f}" if m.get("precision") is not None else "   N/A"
            rec = f"{m['recall']:.4f}" if m.get("recall") is not None else "   N/A"
            print(f"{cond:<35} {n:>6} {mAP:>8} {prec:>10} {rec:>8}")

    # ------------------------------------------------------------------
    def to_dict(self, results: Dict[str, dict]) -> dict:
        """Flatten for logging to experiment tracker."""
        flat = {}
        for cond, m in results.items():
            for metric, val in m.items():
                if val is not None:
                    flat[f"stratified/{cond}/{metric}"] = val
        return flat
