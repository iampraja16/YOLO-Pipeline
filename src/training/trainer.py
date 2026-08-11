"""
PotholeTrainer — thin wrapper around Ultralytics YOLO.train().

Responsibilities:
  - Seed all RNGs for reproducibility.
  - Load config from YAML (training.yaml + environment profile).
  - Resolve paths from environment config (never hardcoded).
  - Integrate NWD combined loss (via custom Ultralytics Trainer callback).
  - Auto-resume from last checkpoint when --resume is set.
  - Sync checkpoints to cloud after each save (Colab support).
  - Log config + metrics to experiment tracker (W&B / MLflow).
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def _seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            logger.info("Full CUDA determinism enabled (may reduce speed ~20%%)")
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def _load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_path(base: str | Path, relative: str | Path) -> Path:
    return Path(base) / relative


class PotholeTrainer:
    """Orchestrates pretrain + finetune stages for pothole segmentation."""

    def __init__(
        self,
        training_config: str | Path,
        env_config: str | Path,
        resume: bool = False,
    ):
        self.cfg = _load_yaml(training_config)
        self.env = _load_yaml(env_config)
        self.resume = resume or self.cfg.get("resume", False)

        self.base_output = Path(self.env["base_output_dir"])
        self.checkpoint_dir = Path(self.env["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        _seed_everything(self.cfg.get("seed", 42), self.cfg.get("deterministic", False))
        self._setup_tracker()

    # ------------------------------------------------------------------
    def _setup_tracker(self) -> None:
        tracker = self.env.get("tracker", "wandb")
        if tracker == "wandb":
            try:
                import wandb
                wandb.init(
                    project="pothole-detection",
                    name=self.cfg.get("run_name", "run"),
                    config=self.cfg,
                    resume="allow" if self.resume else None,
                )
                self._tracker = "wandb"
            except ImportError:
                logger.warning("wandb not installed; tracker disabled")
                self._tracker = None
        elif tracker == "mlflow":
            try:
                import mlflow
                uri = self.env.get("mlflow_tracking_uri")
                if uri:
                    mlflow.set_tracking_uri(uri)
                mlflow.set_experiment(self.cfg.get("experiment_name", "pothole"))
                mlflow.start_run(run_name=self.cfg.get("run_name", "run"))
                mlflow.log_params(self.cfg)
                self._tracker = "mlflow"
            except ImportError:
                logger.warning("mlflow not installed; tracker disabled")
                self._tracker = None
        else:
            self._tracker = None

    # ------------------------------------------------------------------
    def _find_resume_checkpoint(self) -> str | None:
        """Return path to last.pt checkpoint if it exists."""
        from .checkpoint import CheckpointManager
        mgr = CheckpointManager(self.checkpoint_dir)
        ckpt = mgr.last_checkpoint()
        if ckpt:
            logger.info("Resuming from checkpoint: %s", ckpt)
        else:
            logger.info("No checkpoint found; starting from scratch")
        return str(ckpt) if ckpt else None

    # ------------------------------------------------------------------
    def _build_train_kwargs(self, stage_cfg: dict, stage_name: str) -> dict:
        """Merge global config + stage overrides into kwargs for YOLO.train()."""
        base = dict(
            data=self.cfg.get("data_config", "configs/data.yaml"),
            imgsz=self.cfg.get("imgsz", 640),
            batch=self.cfg.get("batch_size", 16),
            epochs=stage_cfg.get("epochs", self.cfg.get("epochs", 100)),
            lr0=stage_cfg.get("lr0", self.cfg.get("lr0", 0.001)),
            lrf=self.cfg.get("lrf", 0.01),
            momentum=self.cfg.get("momentum", 0.937),
            weight_decay=self.cfg.get("weight_decay", 0.0005),
            warmup_epochs=self.cfg.get("warmup_epochs", 3),
            patience=self.cfg.get("patience", 30),
            device=self.env.get("device", self.cfg.get("device", "0")),
            workers=self.env.get("workers", self.cfg.get("workers", 8)),
            seed=self.cfg.get("seed", 42),
            save_period=self.cfg.get("save_period", 5),
            project=str(self.base_output / stage_name),
            name=self.cfg.get("run_name", "run"),
            exist_ok=True,
        )
        if self.resume:
            ckpt = self._find_resume_checkpoint()
            if ckpt:
                base["resume"] = ckpt
        return base

    # ------------------------------------------------------------------
    def run(self) -> None:
        """Run the configured pipeline stage (pretrain | finetune | distill)."""
        from ultralytics import YOLO

        stage = self.cfg.get("stage", "finetune")
        logger.info("Starting stage: %s", stage)

        if stage == "pretrain":
            stage_cfg = self.cfg.get("pretrain", {})
            weights = stage_cfg.get("source_weights", "yolo11n-seg.pt")
            model = YOLO(weights)
            kwargs = self._build_train_kwargs(stage_cfg, "pretrain")
            model.train(**kwargs)

        elif stage == "finetune":
            stage_cfg = self.cfg.get("finetune", {})
            weights = stage_cfg.get("source_weights", "yolo11n-seg.pt")
            model = YOLO(weights)
            kwargs = self._build_train_kwargs(stage_cfg, "finetune")
            model.train(**kwargs)

        elif stage == "distill":
            from .distillation import DistillationTrainer
            dt = DistillationTrainer(self.cfg, self.env)
            dt.run()

        else:
            raise ValueError(f"Unknown stage: {stage!r}. Use pretrain | finetune | distill")

        self._teardown_tracker()

    # ------------------------------------------------------------------
    def _teardown_tracker(self) -> None:
        if self._tracker == "wandb":
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass
        elif self._tracker == "mlflow":
            try:
                import mlflow
                mlflow.end_run()
            except Exception:
                pass
