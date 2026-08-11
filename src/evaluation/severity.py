"""
SeverityEvaluator — computes pothole severity from mask contour + depth map.

Severity is NOT a model output — it is derived deterministically from:
  1. Predicted segmentation mask contour → bounding ellipse → diameter estimate.
  2. Depth map (from ZED X) → scale to physical cm.

Classes:
  low    < 75 cm diameter
  medium  75–100 cm
  high   > 100 cm

This module also handles the evaluation against ground-truth manual measurements.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Severity boundaries in cm
_THRESHOLDS = {"low": 75.0, "medium": 100.0}  # high = > 100 cm


def classify_severity(diameter_cm: float) -> str:
    """Map diameter (cm) to severity label."""
    if diameter_cm < _THRESHOLDS["low"]:
        return "low"
    elif diameter_cm <= _THRESHOLDS["medium"]:
        return "medium"
    else:
        return "high"


def mask_to_diameter_cm(
    mask: np.ndarray,
    depth_map: np.ndarray,
    camera_intrinsics: dict,
) -> float:
    """Estimate pothole diameter in cm from segmentation mask + depth map.

    Args:
        mask: Binary mask, same shape as image (H, W), uint8 {0, 1}.
        depth_map: Per-pixel depth in meters, same shape (H, W), float32.
        camera_intrinsics: Dict with fx, fy, cx, cy (pixel focal lengths, principal point).

    Returns:
        Estimated diameter in cm.
    """
    import cv2

    contours, _ = cv2.findContours(
        (mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return 0.0

    # Use the largest contour
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        # Can't fit ellipse; fall back to bounding rect
        x, y, w, h = cv2.boundingRect(contour)
        pixel_diameter = max(w, h)
        cx_px, cy_px = x + w // 2, y + h // 2
    else:
        ellipse = cv2.fitEllipse(contour)
        (cx_px, cy_px), (minor_axis, major_axis), _ = ellipse
        pixel_diameter = max(minor_axis, major_axis)

    # Sample depth at centroid (median of mask pixels for robustness)
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return 0.0
    depth_median = float(np.median(depth_map[ys, xs]))  # metres
    if depth_median <= 0:
        return 0.0

    # Convert pixel diameter to physical size via pinhole model
    # physical_size = pixel_size * depth / focal_length
    fx = camera_intrinsics.get("fx", 700.0)  # default Jetson ZED X approx
    diameter_m = pixel_diameter * depth_median / fx
    return diameter_m * 100.0  # metres → cm


class SeverityEvaluator:
    """Compare predicted severity against ground-truth manual measurements.

    Args:
        camera_intrinsics: Dict {fx, fy, cx, cy}.
    """

    CLASSES = ["low", "medium", "high"]

    def __init__(self, camera_intrinsics: dict | None = None):
        self.intrinsics = camera_intrinsics or {"fx": 700.0, "fy": 700.0, "cx": 640.0, "cy": 360.0}

    # ------------------------------------------------------------------
    def evaluate(
        self,
        samples: List[dict],
    ) -> dict:
        """
        Args:
            samples: List of dicts, each with:
                "mask": np.ndarray binary mask
                "depth_map": np.ndarray depth in metres
                "gt_diameter_cm": float manual measurement
                "gt_severity": str "low"/"medium"/"high"

        Returns:
            Dict with confusion_matrix (3x3 np.ndarray), per_class_recall,
            diameter_errors_cm (list of floats), accuracy.
        """
        confusion = np.zeros((3, 3), dtype=int)
        diameter_errors = []

        cls_idx = {c: i for i, c in enumerate(self.CLASSES)}

        for s in samples:
            pred_diam = mask_to_diameter_cm(s["mask"], s["depth_map"], self.intrinsics)
            pred_sev = classify_severity(pred_diam)
            gt_sev = s["gt_severity"]
            gt_diam = s.get("gt_diameter_cm", 0.0)

            confusion[cls_idx[gt_sev], cls_idx[pred_sev]] += 1
            diameter_errors.append(abs(pred_diam - gt_diam))

        # Per-class recall
        per_class_recall = {}
        for i, cls in enumerate(self.CLASSES):
            total = confusion[i].sum()
            per_class_recall[cls] = float(confusion[i, i] / total) if total > 0 else 0.0

        accuracy = float(np.diag(confusion).sum() / max(confusion.sum(), 1))

        return {
            "confusion_matrix": confusion,
            "per_class_recall": per_class_recall,
            "diameter_errors_cm": diameter_errors,
            "mean_diameter_error_cm": float(np.mean(diameter_errors)) if diameter_errors else 0.0,
            "accuracy": accuracy,
        }
