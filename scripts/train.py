#!/usr/bin/env python3
"""
train.py — CLI entrypoint for YOLO-Pipeline training wizard.

Usage:
    python scripts/train.py --env on_prem --stage pretrain --project my_project
    python scripts/train.py --env on_prem --stage finetune --project my_project
"""
import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.trainer import PotholeTrainer  # ponytail: rename to YOLOTrainer when you generalise class name

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="YOLO-Pipeline training entrypoint")
    parser.add_argument("--env",     default="on_prem",
                        help="Environment profile: on_prem | colab")
    parser.add_argument("--stage",   default=None,
                        help="Override training stage: pretrain | finetune | distill")
    parser.add_argument("--project", default=None,
                        help="Project name (informational, reflected in configs by make.ps1)")
    parser.add_argument("--resume",  action="store_true",
                        help="Resume from last checkpoint")
    args = parser.parse_args()

    env_config = f"configs/environment/{args.env}.yaml"
    train_config = "configs/training.yaml"

    trainer = PotholeTrainer(
        training_config=train_config,
        env_config=env_config,
        resume=args.resume,
    )

    # Allow CLI stage override (make.ps1 patches training.yaml directly, but
    # this flag is a safety net so you can override without editing the file)
    if args.stage:
        trainer.cfg["stage"] = args.stage

    if args.project:
        trainer.cfg["experiment_name"] = args.project

    trainer.run()


if __name__ == "__main__":
    main()
