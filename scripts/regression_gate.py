#!/usr/bin/env python3
"""
regression_gate.py — CI/CD gate before export.

Compares candidate model metrics against the current production baseline.
Exits with code 1 (FAIL) if any gate is violated.
export_model.py will check for a passing gate report before running.

Usage:
    python scripts/regression_gate.py \\
        --candidate eval_results/holdout/holdout_metrics.json \\
        --severity eval_results/severity/severity_eval.json \\
        --stratified eval_results/stratified/stratified_results.json \\
        --thresholds configs/regression_gate_thresholds.yaml \\
        --output regression_gate_report.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def check_gate(name: str, candidate: float | None, baseline: float | None, max_drop: float) -> tuple[bool, str]:
    if candidate is None:
        return False, f"{name}: candidate value missing"
    if baseline is None:
        logger.warning("No baseline for %s — skipping gate", name)
        return True, f"{name}: no baseline (skipped)"
    drop = baseline - candidate
    if drop > max_drop:
        msg = f"{name}: FAIL — candidate={candidate:.4f}, baseline={baseline:.4f}, drop={drop:.4f} > tolerance={max_drop}"
        return False, msg
    return True, f"{name}: PASS (drop={drop:.4f}, tol={max_drop})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, help="Candidate holdout_metrics.json")
    parser.add_argument("--severity", default=None, help="severity_eval.json")
    parser.add_argument("--stratified", default=None, help="stratified_results.json")
    parser.add_argument("--thresholds", default="configs/regression_gate_thresholds.yaml")
    parser.add_argument("--output", default="regression_gate_report.json")
    args = parser.parse_args()

    with open(args.thresholds) as f:
        thresholds = yaml.safe_load(f)

    candidate_metrics = load_json(args.candidate)

    # Load baseline
    baseline_path = thresholds.get("baseline_metrics_path")
    baseline_metrics: dict = {}
    if baseline_path and Path(baseline_path).exists():
        baseline_metrics = load_json(baseline_path)
        logger.info("Baseline loaded: %s", baseline_path)
    else:
        logger.warning("No baseline found at %s — aggregate gates skipped", baseline_path)

    gate_results = []
    all_passed = True

    # --- Aggregate gates ---
    for metric_name, gate_cfg in thresholds.get("gates", {}).items():
        max_drop = gate_cfg.get("max_drop", 0.0)
        # Try multiple key formats
        cand_val = (
            candidate_metrics.get(metric_name) or
            candidate_metrics.get(f"mAP50(B)") if "mAP50" in metric_name else None or
            candidate_metrics.get(metric_name.replace("_", "/"))
        )
        # Normalise
        key_map = {
            "mAP50": ["mAP50(B)", "metrics/mAP50(B)", "mAP50"],
            "mAP50_95": ["mAP50-95(B)", "metrics/mAP50-95(B)", "mAP50_95"],
            "precision": ["precision(B)", "metrics/precision(B)", "precision"],
            "recall": ["recall(B)", "metrics/recall(B)", "recall"],
        }
        keys_to_try = key_map.get(metric_name, [metric_name])
        cand_val = next((candidate_metrics.get(k) for k in keys_to_try if k in candidate_metrics), None)
        base_val = next((baseline_metrics.get(k) for k in keys_to_try if k in baseline_metrics), None)

        passed, msg = check_gate(metric_name, cand_val, base_val, max_drop)
        gate_results.append({"check": metric_name, "passed": passed, "message": msg})
        if not passed:
            all_passed = False
            logger.error("GATE FAIL: %s", msg)
        else:
            logger.info("GATE PASS: %s", msg)

    # --- Severity gates ---
    if args.severity and Path(args.severity).exists():
        severity_data = load_json(args.severity)
        recall_map = severity_data.get("per_class_recall", {})
        baseline_sev_path = Path(str(baseline_path).replace("baseline_metrics.json", "baseline_severity.json"))
        baseline_sev = load_json(str(baseline_sev_path)) if baseline_sev_path.exists() else {}
        baseline_recall = baseline_sev.get("per_class_recall", {})

        for sev_class, gate_cfg in thresholds.get("severity_gates", {}).items():
            # sev_class like "high_recall", "medium_recall"
            cls = sev_class.replace("_recall", "")
            max_drop = gate_cfg.get("max_drop", 0.0)
            cand = recall_map.get(cls)
            base = baseline_recall.get(cls)
            passed, msg = check_gate(sev_class, cand, base, max_drop)
            gate_results.append({"check": sev_class, "passed": passed, "message": msg})
            if not passed:
                all_passed = False
                logger.error("SEVERITY GATE FAIL: %s", msg)
            else:
                logger.info("SEVERITY GATE PASS: %s", msg)

        # Hard fail: high recall == 0
        if recall_map.get("high", 1.0) == 0.0:
            all_passed = False
            msg = "HARD FAIL: high-severity recall is 0.0 — model predicts no high-severity potholes"
            gate_results.append({"check": "hard_fail_high_recall_zero", "passed": False, "message": msg})
            logger.error(msg)

    # --- Stratified gates ---
    if args.stratified and Path(args.stratified).exists():
        strat_data = load_json(args.stratified)
        strat_gates = thresholds.get("stratified_gates", {})
        map_drop = strat_gates.get("mAP50_per_condition", {}).get("max_drop", 0.03)
        rec_drop = strat_gates.get("recall_per_condition", {}).get("max_drop", 0.03)

        # We don't have per-condition baseline here — just check for zero values as hard floor
        for cond, m in strat_data.items():
            mAP50 = m.get("mAP50")
            if mAP50 is not None and mAP50 == 0.0:
                msg = f"WARN: mAP50=0 for condition '{cond}' — model may be blind in this condition"
                logger.warning(msg)
                gate_results.append({"check": f"stratified_{cond}_mAP50_zero", "passed": False, "message": msg})
                all_passed = False

    # --- Write report ---
    report = {
        "overall_passed": all_passed,
        "checks": gate_results,
        "candidate_path": args.candidate,
    }
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Gate report saved: %s", args.output)

    if all_passed:
        logger.info("REGRESSION GATE: ALL PASSED ✓ — model cleared for export")
        sys.exit(0)
    else:
        failed = [r for r in gate_results if not r["passed"]]
        logger.error("REGRESSION GATE: FAILED (%d checks failed) — DO NOT export", len(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
