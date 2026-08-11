#!/usr/bin/env python3
"""
export_model.py — Export model to TensorRT FP16 after regression gate passes.

WILL NOT RUN unless regression_gate_report.json exists and shows overall_passed=true.
This enforces the mandatory gate before production export.

Usage:
    # First run regression gate:
    python scripts/regression_gate.py --candidate eval_results/holdout/holdout_metrics.json ...

    # Then export:
    python scripts/export_model.py \\
        --model checkpoints/finetune/best.pt \\
        --gate-report regression_gate_report.json \\
        --metrics eval_results/holdout/holdout_metrics.json \\
        --env configs/environment/on_prem.yaml \\
        --output export_output/ \\
        --precision fp16
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def check_gate_report(report_path: str) -> None:
    """Abort if gate report is missing or shows failure."""
    path = Path(report_path)
    if not path.exists():
        logger.error(
            "Regression gate report not found: %s\n"
            "Run regression_gate.py first before exporting.",
            report_path,
        )
        sys.exit(1)

    with open(path) as f:
        report = json.load(f)

    if not report.get("overall_passed", False):
        failed = [c for c in report.get("checks", []) if not c["passed"]]
        logger.error("Regression gate FAILED (%d checks). Export blocked.", len(failed))
        for c in failed:
            logger.error("  %s", c["message"])
        sys.exit(1)

    logger.info("Regression gate passed ✓ — proceeding with export")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--gate-report", default="regression_gate_report.json")
    parser.add_argument("--metrics", required=True, help="Holdout metrics JSON")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--env", default="configs/environment/on_prem.yaml")
    parser.add_argument("--output", default="export_output")
    parser.add_argument("--precision", default="fp16", choices=["fp16", "int8"],
                        help="fp16 = production default; int8 = experimental only")
    parser.add_argument("--int8-calib", default=None,
                        help="Required if --precision int8: path to calibration images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-gate", action="store_true",
                        help="DANGER: skip regression gate (for local dev only)")
    args = parser.parse_args()

    if not args.skip_gate:
        check_gate_report(args.gate_report)
    else:
        logger.warning("--skip-gate specified: regression gate NOT enforced. DO NOT use in production.")

    import yaml
    from src.export.exporter import ModelExporter
    from src.export.validator import ExportValidator

    with open(args.env) as f:
        env = yaml.safe_load(f)
    with open(args.data) as f:
        data_cfg = yaml.safe_load(f)
    with open(args.metrics) as f:
        metrics = json.load(f)

    exporter = ModelExporter(
        model_path=args.model,
        preprocessing_config="configs/preprocessing_config.yaml",
        output_dir=args.output,
    )

    model_config = {
        "nc": data_cfg.get("nc", 1),
        "names": data_cfg.get("names", ["pothole"]),
    }

    if args.precision == "int8" and not args.int8_calib:
        logger.error("INT8 export requires --int8-calib path.")
        sys.exit(1)

    logger.info("Exporting model (precision=%s)...", args.precision.upper())
    outputs = exporter.full_export(
        metrics=metrics,
        model_config=model_config,
        imgsz=args.imgsz,
        precision=args.precision,
    )

    logger.info("Export complete:")
    for key, path in outputs.items():
        logger.info("  %s: %s", key, path)

    # Validate numerical consistency: compare PT vs TRT on a few test images
    import glob
    base_data = Path(env["base_data_dir"])
    test_imgs = list((base_data / "images/test").glob("*.jpg"))[:20]
    if test_imgs and outputs.get("engine"):
        logger.info("Validating PT vs TRT outputs on %d sample images...", len(test_imgs))
        validator = ExportValidator(
            pytorch_model_path=args.model,
            engine_path=outputs["engine"],
        )
        val_result = validator.validate(test_imgs)
        with open(Path(args.output) / "export_validation.json", "w") as f:
            json.dump(val_result, f, indent=2)
        if not val_result["passed"]:
            logger.warning("Export validation: numeric differences exceeded tolerance. Review carefully.")
    else:
        logger.info("Skipping PT/TRT comparison (no test images found or engine not built).")

    logger.info("Model export pipeline complete. Deliverables in: %s", args.output)


if __name__ == "__main__":
    main()
