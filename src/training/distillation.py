"""
DistillationTrainer — knowledge distillation from teacher to student.

Strategy: BCKD-inspired approach
  - Logit-level: KL-divergence between teacher and student class predictions.
  - Feature-level: channel-wise MSE between intermediate feature maps
    (selected neck layers).

This is an OPTIONAL stage (--use-distillation / stage: distill in training.yaml).
Teacher must be trained first (pretrain + finetune completed).

ponytail: feature-level distillation hook uses Ultralytics forward hooks,
          which depend on internal layer names that may change across versions.
          Pin Ultralytics version in requirements.txt and test after upgrades.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class _FeatureHook:
    """Captures intermediate feature maps from a named module."""

    def __init__(self):
        self.features: torch.Tensor | None = None

    def __call__(self, module, input, output):
        self.features = output

    def attach(self, module: nn.Module) -> "torch.utils.hooks.RemovableHook":
        return module.register_forward_hook(self)


class DistillationTrainer:
    """Train student model with teacher supervision.

    Args:
        cfg: Merged training config dict.
        env: Environment config dict.
    """

    def __init__(self, cfg: dict, env: dict):
        self.cfg = cfg
        self.env = env

    # ------------------------------------------------------------------
    def run(self) -> None:
        from ultralytics import YOLO

        teacher_weights = self.cfg.get("distillation", {}).get("teacher_weights")
        student_weights = self.cfg.get("distillation", {}).get("student_weights", "yolo11n-seg.pt")
        if not teacher_weights:
            raise ValueError("distillation.teacher_weights must be set in training.yaml")

        logger.info("Loading teacher: %s", teacher_weights)
        teacher = YOLO(teacher_weights).model.eval()

        logger.info("Loading student: %s", student_weights)
        student = YOLO(student_weights)

        device = self.env.get("device", "0")
        teacher = teacher.to(f"cuda:{device}" if device.isdigit() else device)

        # Freeze teacher entirely
        for p in teacher.parameters():
            p.requires_grad_(False)

        # ponytail: distillation training loop is intentionally thin here.
        # Full loop would require a custom Ultralytics Trainer subclass to
        # inject the distillation loss at each batch. Stub for now; extend
        # by overriding ultralytics.engine.trainer.BaseTrainer.criterion().
        logger.warning(
            "DistillationTrainer is a stub. To complete: "
            "subclass ultralytics.engine.trainer.BaseTrainer, "
            "override criterion() to add KL + feature MSE from teacher hooks, "
            "then call student.train(trainer=YourDistillTrainer, ...)."
        )

        # Distillation hyperparameters (configurable)
        dist_cfg = self.cfg.get("distillation", {})
        _kd_alpha = dist_cfg.get("kd_alpha", 0.5)      # logit loss weight
        _feat_beta = dist_cfg.get("feat_beta", 0.1)     # feature loss weight
        _temperature = dist_cfg.get("temperature", 4.0)

        logger.info(
            "Distillation config: kd_alpha=%.2f, feat_beta=%.2f, temperature=%.1f",
            _kd_alpha, _feat_beta, _temperature,
        )
        logger.info(
            "Implement the full loop in a Trainer subclass — see comment above."
        )

    # ------------------------------------------------------------------
    @staticmethod
    def kl_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float = 4.0,
    ) -> torch.Tensor:
        """Soft-target KL divergence (Hinton et al., 2015)."""
        t = temperature
        s = F.log_softmax(student_logits / t, dim=-1)
        with torch.no_grad():
            t_soft = F.softmax(teacher_logits / t, dim=-1)
        return F.kl_div(s, t_soft, reduction="batchmean") * (t ** 2)

    @staticmethod
    def feature_loss(
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Channel-wise MSE between feature maps (resized to match spatial dims)."""
        if student_feat.shape != teacher_feat.shape:
            student_feat = F.adaptive_avg_pool2d(student_feat, teacher_feat.shape[-2:])
        # Align channels via 1x1 conv is handled externally (projection head)
        return F.mse_loss(student_feat, teacher_feat.detach())
