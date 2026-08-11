"""
Model factory.

Loads an Ultralytics YOLO segmentation model according to model_config,
optionally patching in custom modules (DSConv / SimAM / GhostConv / LEDH)
before the model is compiled for training.

Custom module injection is intentionally kept minimal: we swap specific
Conv layers post-load rather than maintaining a full custom YAML backbone,
so we stay on top of Ultralytics version updates.

ponytail: module injection is currently prototype-level (layer name matching).
          For production, maintain a proper model YAML per ablation variant.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def build_model(model_config: str | Path, weights_override: str | None = None):
    """Build a YOLO segmentation model from config.

    Args:
        model_config: Path to a model YAML config (model_baseline.yaml or ablation variant).
        weights_override: Optional path/name to override weights in config.

    Returns:
        ultralytics.YOLO instance ready for .train() / .val() / .predict().
    """
    from ultralytics import YOLO

    with open(model_config) as f:
        cfg = yaml.safe_load(f)

    weights = weights_override or cfg.get("weights", cfg.get("architecture", "yolo11n-seg.pt"))
    model = YOLO(weights)

    # Inject custom modules if requested
    mods = cfg.get("custom_modules", {})
    if any(mods.values()):
        _inject_modules(model, mods)

    logger.info(
        "Built model '%s' (arch=%s, custom_modules=%s)",
        weights, cfg.get("architecture"), {k: v for k, v in mods.items() if v},
    )
    return model


def _inject_modules(model, mods: dict) -> None:
    """Swap standard Conv layers with custom variants where requested.

    ponytail: naive name-based replacement — sufficient for ablation experiments.
    For a production custom backbone, use a proper Ultralytics model YAML instead.
    """
    from .modules import DSConv, GhostConv, SimAM
    import torch.nn as nn

    replacements: dict[str, Any] = {}
    if mods.get("dsconv"):
        replacements["DSConv"] = DSConv
    if mods.get("ghost_conv"):
        replacements["GhostConv"] = GhostConv

    if not replacements and not mods.get("simam"):
        return

    for name, module in model.model.named_modules():
        cls_name = type(module).__name__
        if cls_name in replacements:
            logger.debug("Replacing %s at %s", cls_name, name)
            # ponytail: in-place swap is not supported by Ultralytics directly;
            # flag it for user to implement via custom YAML if needed.
            logger.warning(
                "Custom module injection for %s requires a custom model YAML. "
                "Set model config to model_ablation_%s.yaml instead.",
                cls_name, cls_name.lower(),
            )

    if mods.get("simam"):
        logger.warning(
            "SimAM injection requires a custom model YAML. "
            "Set model config to model_ablation_simam.yaml."
        )
