"""
HPOptimizer — Optuna-based hyperparameter optimization.

Key design decisions:
  1. All trials use the SAME fixed train/val split (hpo_val_split in config).
     Never re-split per trial — that changes the evaluation target.
  2. Architecture choices (which modules to use) are NOT in the search space.
     Those are decided by the ablation study (model_ablation_*.yaml).
  3. Budget is hard-capped: n_trials OR timeout_hours, whichever first.
  4. Each trial is logged to the experiment tracker automatically.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


class HPOptimizer:
    """Run Optuna HPO over numeric hyperparameters.

    Args:
        hpo_config_path: Path to hpo_search_space.yaml.
        training_config_path: Path to training.yaml (used as base for each trial).
        env_config_path: Path to environment yaml.
        data_config_path: Path to data.yaml.
    """

    def __init__(
        self,
        hpo_config_path: str | Path,
        training_config_path: str | Path,
        env_config_path: str | Path,
        data_config_path: str | Path,
    ):
        self.hpo_cfg = _load_yaml(hpo_config_path)
        self.train_cfg = _load_yaml(training_config_path)
        self.env_cfg = _load_yaml(env_config_path)
        self.data_cfg = _load_yaml(data_config_path)

    # ------------------------------------------------------------------
    def _suggest(self, trial, name: str, spec: dict) -> Any:
        """Suggest a parameter value for a trial according to spec."""
        ptype = spec["type"]
        if ptype == "float":
            return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif ptype == "int":
            return trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
        elif ptype == "categorical":
            return trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown param type: {ptype}")

    # ------------------------------------------------------------------
    def objective(self, trial) -> float:
        """Single Optuna trial: train for trial_epochs, return val mAP50."""
        import optuna
        from ultralytics import YOLO

        search_space = self.hpo_cfg.get("search_space", {})
        params = {name: self._suggest(trial, name, spec) for name, spec in search_space.items()}

        logger.info("Trial %d params: %s", trial.number, params)

        # Merge trial params into training config
        cfg = dict(self.train_cfg)
        cfg["lr0"] = params.get("lr0", cfg.get("lr0", 0.001))
        cfg["weight_decay"] = params.get("weight_decay", cfg.get("weight_decay", 0.0005))
        cfg["batch_size"] = params.get("batch_size", cfg.get("batch_size", 16))
        cfg["warmup_epochs"] = params.get("warmup_epochs", cfg.get("warmup_epochs", 3))
        # NWD alpha
        cfg.setdefault("nwd_alpha", params.get("nwd_alpha", 0.5))

        model_weights = self.train_cfg.get("finetune", {}).get("source_weights", "yolo11n-seg.pt")
        model = YOLO(model_weights)
        from src.data.augmentations import verify_training_augmentation
        from src.export.inference import export_best_inference
        model.add_callback("on_pretrain_routine_end", verify_training_augmentation)
        model.add_callback("on_train_end", export_best_inference)

        trial_epochs = self.hpo_cfg.get("trial_epochs", 30)
        trial_imgsz = self.hpo_cfg.get("trial_imgsz", 640)

        # Load augmentation pipeline for HPO trials (same config as full training)
        aug_kwargs: dict = {}
        try:
            from src.data.augmentations import (
                build_training_augmentation,
                load_augmentation_config,
            )
            aug_config_path = self.train_cfg.get("finetune", {}).get("augmentation_config", self.train_cfg.get("augmentation_config", "configs/augmentation.yaml"))
            aug_cfg = load_augmentation_config(aug_config_path)
            aug_kwargs = build_training_augmentation(aug_cfg)
        except Exception as exc:
            raise ValueError("Could not load augmentation pipeline for HPO") from exc

        result = model.train(
            data=self.data_cfg.get("_resolved_path", "configs/data.yaml"),
            epochs=trial_epochs,
            imgsz=trial_imgsz,
            batch=cfg["batch_size"],
            lr0=cfg["lr0"],
            weight_decay=cfg["weight_decay"],
            warmup_epochs=cfg["warmup_epochs"],
            device=self.env_cfg.get("device", "0"),
            workers=self.env_cfg.get("workers", 4),
            seed=self.train_cfg.get("seed", 42),
            project="hpo_trials",
            name=f"trial_{trial.number}",
            exist_ok=True,
            verbose=False,
            **aug_kwargs,
        )

        # Extract validation mAP50 from results
        try:
            map50 = float(result.results_dict.get("metrics/mAP50(B)", 0.0))
        except Exception:
            map50 = 0.0

        # Report intermediate value for pruning
        trial.report(map50, step=trial_epochs)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        # Log to tracker if available
        self._log_trial(trial.number, params, map50)

        return map50

    # ------------------------------------------------------------------
    def _log_trial(self, trial_number: int, params: dict, map50: float) -> None:
        try:
            import wandb
            if wandb.run:
                wandb.log({"hpo/trial": trial_number, "hpo/mAP50": map50, **{f"hpo/{k}": v for k, v in params.items()}})
        except ImportError:
            pass

    # ------------------------------------------------------------------
    def run(self) -> dict:
        """Run the full HPO study. Returns best trial params."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.INFO)

        sampler_name = self.hpo_cfg.get("sampler", "TPESampler")
        sampler = getattr(optuna.samplers, sampler_name)(
            n_startup_trials=self.hpo_cfg.get("n_startup_trials", 10)
        )

        pruner_name = self.hpo_cfg.get("pruner", "MedianPruner")
        pruner = getattr(optuna.pruners, pruner_name)(
            n_startup_trials=self.hpo_cfg.get("pruner_n_startup_trials", 5),
            n_warmup_steps=self.hpo_cfg.get("pruner_n_warmup_steps", 10),
        )

        study = optuna.create_study(
            direction=self.hpo_cfg.get("direction", "maximize"),
            sampler=sampler,
            pruner=pruner,
            study_name="pothole_hpo",
        )

        n_trials = self.hpo_cfg.get("n_trials", 50)
        timeout_hours = self.hpo_cfg.get("timeout_hours", 12)
        timeout_sec = timeout_hours * 3600

        logger.info("Starting HPO: %d trials, timeout=%.1fh", n_trials, timeout_hours)
        study.optimize(self.objective, n_trials=n_trials, timeout=timeout_sec)

        best = study.best_trial
        logger.info("Best trial %d: mAP50=%.4f params=%s", best.number, best.value, best.params)

        # Save best params to file for use by trainer
        output = Path("hpo_best_params.yaml")
        with open(output, "w") as f:
            yaml.safe_dump({"best_params": best.params, "best_value": best.value}, f)
        logger.info("Best params saved to %s", output)

        return best.params
