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
    def _build_data_config(self) -> str:
        """Return path to a resolved data.yaml with absolute dataset root.

        data.yaml stores relative paths (images/train, images/val, images/test)
        to stay environment-agnostic.  YOLO resolves these relative to the
        'path' key in the YAML.  This method injects 'path' from the
        environment config's base_data_dir so YOLO can locate the dataset
        regardless of where the project is checked out.
        """
        import tempfile

        data_cfg_path = self.cfg.get("data_config", "configs/data.yaml")
        with open(data_cfg_path) as f:
            data = yaml.safe_load(f) or {}

        base_data_dir = self.env.get("base_data_dir", "")
        if not base_data_dir:
            logger.warning(
                "base_data_dir not set in environment config — "
                "YOLO may not find the dataset."
            )
        data["path"] = str(base_data_dir)
        logger.info("Dataset root resolved to: %s", base_data_dir)

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix="_data.yaml", delete=False
        )
        yaml.dump(data, tmp)
        tmp.close()
        return tmp.name

    # ------------------------------------------------------------------
    def _resolve_run_name(self, stage_name: str) -> str:
        """Auto-increment run folder name (run_001, run_002, ...) so history is preserved."""
        stage_dir = self.base_output / stage_name
        if not stage_dir.exists():
            return "run_001"

        existing_runs = [
            d.name for d in stage_dir.iterdir()
            if d.is_dir() and d.name.startswith("run_")
        ]
        if not existing_runs:
            return "run_001"

        if self.resume:
            # If resuming, continue inside the latest existing run folder
            existing_runs.sort()
            return existing_runs[-1]

        # Find highest integer suffix
        indices = []
        for r in existing_runs:
            parts = r.split("_")
            if len(parts) >= 2 and parts[-1].isdigit():
                indices.append(int(parts[-1]))

        next_idx = max(indices, default=0) + 1
        return f"run_{next_idx:03d}"

    # ------------------------------------------------------------------
    def _build_train_kwargs(self, stage_cfg: dict, stage_name: str) -> dict:
        """Merge global config + stage overrides into kwargs for YOLO.train()."""
        from src.data.augmentations import (
            build_training_augmentation,
            load_augmentation_config,
        )

        run_name = self._resolve_run_name(stage_name)
        logger.info("Resolved experiment run folder: %s/%s", stage_name, run_name)

        # --- Load augmentation config and build pipelines ---
        aug_config_path = stage_cfg.get("augmentation_config", self.cfg.get("augmentation_config", "configs/augmentation.yaml"))
        aug_cfg = load_augmentation_config(aug_config_path)
        aug_kwargs = build_training_augmentation(aug_cfg)
        logger.info("Augmentation config for %s: %s", stage_name, aug_config_path)

        base = dict(
            data=self._build_data_config(),
            imgsz=self.cfg.get("imgsz", 640),
            batch=self.cfg.get("batch_size", 16),
            epochs=stage_cfg.get("epochs", self.cfg.get("epochs", 100)),
            # --- Optimizer: must be set explicitly so YOLO does not fall back to
            #     optimizer=auto, which silently ignores lr0 and momentum. ---
            optimizer=self.cfg.get("optimizer", "AdamW"),
            lr0=stage_cfg.get("lr0", self.cfg.get("lr0", 0.001)),
            lrf=self.cfg.get("lrf", 0.01),
            momentum=self.cfg.get("momentum", 0.937),
            weight_decay=self.cfg.get("weight_decay", 0.0005),
            warmup_epochs=self.cfg.get("warmup_epochs", 3),
            warmup_momentum=self.cfg.get("warmup_momentum", 0.8),
            warmup_bias_lr=self.cfg.get("warmup_bias_lr", 0.1),
            patience=self.cfg.get("patience", 30),
            device=self.env.get("device", self.cfg.get("device", "0")),
            workers=self.env.get("workers", self.cfg.get("workers", 8)),
            seed=self.cfg.get("seed", 42),
            deterministic=self.cfg.get("deterministic", False),
            save_period=self.cfg.get("save_period", 5),
            # --- Loss weights ---
            box=self.cfg.get("box_loss_weight", 7.5),
            cls=self.cfg.get("cls_loss_weight", 0.5),
            # --- Output ---
            project=str(self.base_output / stage_name),
            name=run_name,
            exist_ok=self.resume,
        )
        # Includes an explicit empty list when augmentation is disabled.
        base.update(aug_kwargs)
        if self.resume:
            ckpt = self._find_resume_checkpoint()
            if ckpt:
                base["resume"] = ckpt
        # freeze: only applied when explicitly set in stage config (finetune use case)
        freeze = stage_cfg.get("freeze", None)
        if freeze is not None:
            base["freeze"] = freeze
        return base

    # ------------------------------------------------------------------
    def run(self) -> None:
        """Run the configured pipeline stage (pretrain | finetune | distill)."""
        from ultralytics import YOLO
        from src.data.augmentations import verify_training_augmentation
        from src.export.inference import export_best_inference

        stage = self.cfg.get("stage", "finetune")
        logger.info("Starting stage: %s", stage)

        if stage == "pretrain":
            stage_cfg = self.cfg.get("pretrain", {})
            weights = stage_cfg.get("source_weights", "yolo11n-seg.pt")
            model = YOLO(weights)
            model.add_callback("on_pretrain_routine_end", verify_training_augmentation)
            model.add_callback("on_train_end", export_best_inference)
            kwargs = self._build_train_kwargs(stage_cfg, "pretrain")
            model.train(**kwargs)

        elif stage == "finetune":
            stage_cfg = self.cfg.get("finetune", {})
            weights = stage_cfg.get("source_weights", "yolo11n-seg.pt")
            model = YOLO(weights)
            model.add_callback("on_pretrain_routine_end", verify_training_augmentation)
            model.add_callback("on_train_end", export_best_inference)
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
