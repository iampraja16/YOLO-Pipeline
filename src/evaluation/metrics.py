"""
Detection metrics helpers.

Ultralytics computes mAP internally during val(); this module provides
helpers to extract, aggregate, and save those metrics for regression gate
and experiment tracker consumption.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

# Keys emitted by Ultralytics results_dict for segmentation
_METRIC_KEYS = [
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "metrics/precision(M)",
    "metrics/recall(M)",
    "metrics/mAP50(M)",
    "metrics/mAP50-95(M)",
]


def compute_detection_metrics(model, data_yaml: str, device: str = "0") -> Dict[str, float]:
    """Run Ultralytics val() and return a clean metrics dict.

    Args:
        model: Loaded ultralytics.YOLO instance.
        data_yaml: Path to data.yaml.
        device: Device string.

    Returns:
        Dict of metric_name → float value.
    """
    results = model.val(data=data_yaml, device=device, verbose=False)
    metrics = {}
    for key in _METRIC_KEYS:
        val = results.results_dict.get(key)
        if val is not None:
            # Normalise key name: "metrics/mAP50(B)" → "mAP50"
            short = key.split("/")[1].split("(")[0]
            suffix = "(B)" if "(B)" in key else "(M)"
            metrics[f"{short}{suffix}"] = float(val)
    logger.info("Validation metrics: %s", metrics)
    return metrics


def save_metrics(metrics: Dict[str, float], output_path: str | Path) -> None:
    """Persist metrics dict as JSON (for regression gate comparison)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to %s", path)


def load_metrics(metrics_path: str | Path) -> Dict[str, float]:
    with open(metrics_path) as f:
        return json.load(f)
