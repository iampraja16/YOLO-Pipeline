"""
PotholeDataset — lightweight wrapper that reads a YOLO-seg split directory
and surfaces image paths + label paths for use by the trainer.

This does NOT re-implement YOLO data loading (Ultralytics handles that);
it provides the split-file enumeration and integrity check layer.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)


class PotholeDataset:
    """Enumerate image/label pairs for one split.

    Args:
        images_dir: Directory containing .jpg/.png files.
        labels_dir: Directory containing .txt label files (same stem).
    """

    VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, images_dir: str | Path, labels_dir: str | Path):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self._pairs: List[Tuple[Path, Path]] = self._collect()

    # ------------------------------------------------------------------
    def _collect(self) -> List[Tuple[Path, Path]]:
        pairs = []
        for img_path in sorted(self.images_dir.iterdir()):
            if img_path.suffix.lower() not in self.VALID_IMG_EXTS:
                continue
            label_path = self.labels_dir / (img_path.stem + ".txt")
            if not label_path.exists():
                logger.warning("Missing label for %s — skipping", img_path.name)
                continue
            pairs.append((img_path, label_path))
        return pairs

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._pairs)

    def __iter__(self):
        return iter(self._pairs)

    def image_paths(self) -> List[Path]:
        return [p for p, _ in self._pairs]

    def label_paths(self) -> List[Path]:
        return [l for _, l in self._pairs]

    def summary(self) -> dict:
        return {
            "images_dir": str(self.images_dir),
            "labels_dir": str(self.labels_dir),
            "count": len(self._pairs),
        }
