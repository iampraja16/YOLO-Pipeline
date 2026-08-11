"""
ModelExporter — PyTorch → ONNX → TensorRT FP16.

Default precision: FP16 (NOT INT8).
INT8 is available as an explicit option but requires calibration data
and must be validated against the FP16 baseline before production use.

Ref: PROMPT section 11.
"""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ModelExporter:
    """Export a trained YOLO segmentation model to TensorRT FP16.

    Args:
        model_path: Path to best.pt (PyTorch).
        preprocessing_config: Path to preprocessing_config.yaml.
        output_dir: Directory for exported files.
    """

    def __init__(
        self,
        model_path: str | Path,
        preprocessing_config: str | Path = "configs/preprocessing_config.yaml",
        output_dir: str | Path = "export_output",
    ):
        self.model_path = Path(model_path)
        self.preprocessing_config = Path(preprocessing_config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def export_onnx(self, imgsz: int = 640) -> Path:
        """Export to ONNX."""
        from ultralytics import YOLO
        model = YOLO(str(self.model_path))
        onnx_path = model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True)
        out = self.output_dir / Path(onnx_path).name
        shutil.copy2(onnx_path, out)
        logger.info("ONNX exported: %s", out)
        return out

    # ------------------------------------------------------------------
    def export_tensorrt(
        self,
        imgsz: int = 640,
        precision: str = "fp16",
        int8_calib_data: str | None = None,
    ) -> Path:
        """Export to TensorRT engine.

        Args:
            precision: 'fp16' (default, production) or 'int8' (experimental only).
            int8_calib_data: Required if precision='int8' — path to calibration images.

        Returns:
            Path to .engine file.
        """
        if precision == "int8":
            if not int8_calib_data:
                raise ValueError(
                    "INT8 export requires int8_calib_data path. "
                    "INT8 is NOT the production default — validate missed-detection rate first."
                )
            logger.warning(
                "INT8 export requested. This is EXPERIMENTAL. "
                "Validate output numerically against FP16 before production use."
            )

        from ultralytics import YOLO
        model = YOLO(str(self.model_path))

        export_kwargs: dict[str, Any] = dict(
            format="engine",
            imgsz=imgsz,
            half=(precision == "fp16"),
            int8=(precision == "int8"),
        )
        if precision == "int8" and int8_calib_data:
            export_kwargs["data"] = int8_calib_data

        engine_path = model.export(**export_kwargs)
        out = self.output_dir / Path(engine_path).name
        shutil.copy2(engine_path, out)
        logger.info("TensorRT (%s) engine exported: %s", precision.upper(), out)
        return out

    # ------------------------------------------------------------------
    def bundle_metadata(self, metrics: dict, model_config: dict) -> Path:
        """Write model metadata JSON alongside the engine.

        Includes: classes, version, training date, metrics, preprocessing config.
        """
        with open(self.preprocessing_config) as f:
            preproc = yaml.safe_load(f)

        metadata = {
            "exported_at": datetime.utcnow().isoformat() + "Z",
            "model_path": str(self.model_path),
            "classes": model_config.get("names", ["pothole"]),
            "nc": model_config.get("nc", 1),
            "metrics": metrics,
            "preprocessing": preproc,
        }
        out = self.output_dir / "model_metadata.json"
        with open(out, "w") as f:
            json.dump(metadata, f, indent=2)

        # Also copy preprocessing_config.yaml into export bundle
        shutil.copy2(self.preprocessing_config, self.output_dir / "preprocessing_config.yaml")
        logger.info("Metadata bundled at %s", out)
        return out

    # ------------------------------------------------------------------
    def full_export(
        self,
        metrics: dict,
        model_config: dict,
        imgsz: int = 640,
        precision: str = "fp16",
    ) -> dict:
        """Run full export: ONNX → TensorRT → metadata bundle.

        Returns dict of output paths.
        """
        onnx = self.export_onnx(imgsz=imgsz)
        engine = self.export_tensorrt(imgsz=imgsz, precision=precision)
        meta = self.bundle_metadata(metrics, model_config)
        return {"onnx": str(onnx), "engine": str(engine), "metadata": str(meta)}
