"""
Preprocessing utilities.

THIS IS THE CANONICAL IMPLEMENTATION of the preprocessing pipeline.
Training, inference, and export scripts all import from here.
The config is also written to preprocessing_config.yaml and bundled
with every exported model to prevent training/inference mismatch.

Ref: preprocessing_config.yaml for parameter values.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Default config path — resolved relative to project root
_DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "configs" / "preprocessing_config.yaml"


def load_preprocessing_config(config_path: str | Path = _DEFAULT_CONFIG) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def letterbox_resize(
    img: np.ndarray,
    target_size: Tuple[int, int],
    fill_color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize image with letterbox padding (aspect-ratio preserving).

    Returns:
        resized: letterboxed image
        scale: scale factor applied
        pad: (pad_w, pad_h) padding added on each side
    """
    h, w = img.shape[:2]
    tw, th = target_size
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    pad_w = (tw - nw) // 2
    pad_h = (th - nh) // 2

    out = np.full((th, tw, 3), fill_color, dtype=np.uint8)
    out[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized

    return out, scale, (pad_w, pad_h)


def preprocess_image(
    img_bgr: np.ndarray,
    config: dict | None = None,
) -> np.ndarray:
    """Full preprocessing pipeline: letterbox → channel convert → normalize.

    Args:
        img_bgr: H×W×3 uint8 BGR image (as loaded by cv2.imread).
        config: preprocessing config dict; loaded from default path if None.

    Returns:
        Float32 array of shape (1, 3, H, W) ready for model inference.
    """
    if config is None:
        config = load_preprocessing_config()

    w, h = config["input_size"]
    fill = tuple(config["letterbox"]["fill_color"])
    img, _, _ = letterbox_resize(img_bgr, (w, h), fill_color=fill)

    # BGR → RGB
    if config.get("channel_order", "RGB") == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize
    scale = config["normalize"]["scale"]
    img = img.astype(np.float32) / scale

    mean = config["normalize"].get("mean")
    std = config["normalize"].get("std")
    if mean is not None:
        img -= np.array(mean, dtype=np.float32)
    if std is not None:
        img /= np.array(std, dtype=np.float32)

    # HWC → CHW, add batch dim
    img = np.transpose(img, (2, 0, 1))[np.newaxis]
    return img


def build_transform(config_path: str | Path = _DEFAULT_CONFIG):
    """Return a callable that runs the full preprocessing pipeline.

    Convenience wrapper so callers don't need to pass config around.
    """
    config = load_preprocessing_config(config_path)

    def transform(img_bgr: np.ndarray) -> np.ndarray:
        return preprocess_image(img_bgr, config=config)

    return transform
