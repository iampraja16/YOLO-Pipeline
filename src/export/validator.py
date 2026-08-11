"""
ExportValidator — numeric comparison between PyTorch and TensorRT outputs.

Validates that conversion to TensorRT FP16 did not introduce significant
accuracy degradation on a sample test set.

Tolerance is defined per spec: if mean absolute difference in confidence
scores exceeds `conf_tolerance`, raise a warning (not hard-fail by default —
the regression gate handles the mAP-level gate).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Default tolerance for output comparison
_DEFAULT_CONF_TOLERANCE = 0.02   # max mean absolute delta in confidence scores
_DEFAULT_BOX_TOLERANCE = 0.005   # max mean absolute delta in box coordinates (0-1)


class ExportValidator:
    """Compare PyTorch and TensorRT model outputs on the same sample set.

    Args:
        pytorch_model_path: Path to best.pt.
        engine_path: Path to exported .engine file.
        conf_tolerance: Max acceptable mean absolute delta in box confidences.
        box_tolerance: Max acceptable mean absolute delta in box coords.
    """

    def __init__(
        self,
        pytorch_model_path: str | Path,
        engine_path: str | Path,
        conf_tolerance: float = _DEFAULT_CONF_TOLERANCE,
        box_tolerance: float = _DEFAULT_BOX_TOLERANCE,
    ):
        self.pytorch_path = Path(pytorch_model_path)
        self.engine_path = Path(engine_path)
        self.conf_tolerance = conf_tolerance
        self.box_tolerance = box_tolerance

    # ------------------------------------------------------------------
    def validate(self, sample_images: List[str | Path]) -> dict:
        """Run both models on sample images, compare outputs.

        Args:
            sample_images: List of image paths (ideally from test set).

        Returns:
            Dict with pass/fail, mean_conf_delta, mean_box_delta.
        """
        from ultralytics import YOLO

        pt_model = YOLO(str(self.pytorch_path))
        trt_model = YOLO(str(self.engine_path))

        conf_deltas: List[float] = []
        box_deltas: List[float] = []

        for img_path in sample_images:
            pt_results = pt_model.predict(str(img_path), verbose=False)
            trt_results = trt_model.predict(str(img_path), verbose=False)

            for pt_r, trt_r in zip(pt_results, trt_results):
                if pt_r.boxes is not None and trt_r.boxes is not None:
                    pt_conf = pt_r.boxes.conf.cpu().numpy() if len(pt_r.boxes) else np.array([])
                    trt_conf = trt_r.boxes.conf.cpu().numpy() if len(trt_r.boxes) else np.array([])
                    # Compare top-k detections only (k = min of both)
                    k = min(len(pt_conf), len(trt_conf))
                    if k > 0:
                        conf_deltas.append(float(np.mean(np.abs(pt_conf[:k] - trt_conf[:k]))))

                    pt_boxes = pt_r.boxes.xywhn.cpu().numpy() if len(pt_r.boxes) else np.array([])
                    trt_boxes = trt_r.boxes.xywhn.cpu().numpy() if len(trt_r.boxes) else np.array([])
                    k_box = min(len(pt_boxes), len(trt_boxes))
                    if k_box > 0:
                        box_deltas.append(float(np.mean(np.abs(pt_boxes[:k_box] - trt_boxes[:k_box]))))

        mean_conf = float(np.mean(conf_deltas)) if conf_deltas else 0.0
        mean_box = float(np.mean(box_deltas)) if box_deltas else 0.0

        passed = mean_conf <= self.conf_tolerance and mean_box <= self.box_tolerance

        result = {
            "passed": passed,
            "mean_conf_delta": mean_conf,
            "mean_box_delta": mean_box,
            "conf_tolerance": self.conf_tolerance,
            "box_tolerance": self.box_tolerance,
            "n_samples": len(sample_images),
        }

        if passed:
            logger.info("Export validation PASSED: conf_delta=%.4f, box_delta=%.4f", mean_conf, mean_box)
        else:
            logger.warning(
                "Export validation FAILED: conf_delta=%.4f (tol=%.4f), box_delta=%.4f (tol=%.4f)",
                mean_conf, self.conf_tolerance, mean_box, self.box_tolerance,
            )

        return result
