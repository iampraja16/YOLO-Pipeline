#!/usr/bin/env python3
"""
run_hpo.py — Launch Optuna HPO study.

Separated from ablation study: this finds optimal NUMERIC hyperparameters.
Architecture decisions are made via ablation (model_ablation_*.yaml).

Usage:
    python scripts/run_hpo.py \\
        --hpo configs/hpo_search_space.yaml \\
        --training configs/training.yaml \\
        --env configs/environment/on_prem.yaml \\
        --data configs/data.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optuna HPO for pothole detection")
    parser.add_argument("--hpo", default="configs/hpo_search_space.yaml")
    parser.add_argument("--training", default="configs/training.yaml")
    parser.add_argument("--env", default="configs/environment/on_prem.yaml")
    parser.add_argument("--data", default="configs/data.yaml")
    args = parser.parse_args()

    from src.hpo import HPOptimizer

    optimizer = HPOptimizer(
        hpo_config_path=args.hpo,
        training_config_path=args.training,
        env_config_path=args.env,
        data_config_path=args.data,
    )

    logger.info("Starting HPO study...")
    best_params = optimizer.run()
    logger.info("HPO complete. Best params: %s", best_params)
    logger.info("Best params saved to hpo_best_params.yaml — use these in training.yaml")


if __name__ == "__main__":
    main()
