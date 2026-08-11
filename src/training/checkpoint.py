"""
CheckpointManager — tracks, prunes, and syncs checkpoints.

Colab-safe: syncs to a configured target path (e.g., Google Drive mount)
after every save so progress isn't lost if the session dies.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manage checkpoint directory: find latest, prune old, sync to remote.

    Args:
        checkpoint_dir: Local directory where Ultralytics saves weights/.
        keep_last_n: Number of epoch checkpoints to retain (best.pt always kept).
        sync_enabled: Whether to sync checkpoints after each save.
        sync_target: Destination path to copy checkpoints to (e.g., Drive mount).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        keep_last_n: int = 3,
        sync_enabled: bool = False,
        sync_target: Optional[str | Path] = None,
    ):
        self.dir = Path(checkpoint_dir)
        self.keep_last_n = keep_last_n
        self.sync_enabled = sync_enabled
        self.sync_target = Path(sync_target) if sync_target else None

    # ------------------------------------------------------------------
    def last_checkpoint(self) -> Optional[Path]:
        """Return path to last.pt if it exists, else best.pt, else None."""
        for name in ("last.pt", "best.pt"):
            for candidate in self.dir.rglob(name):
                return candidate
        return None

    # ------------------------------------------------------------------
    def prune(self) -> None:
        """Delete old epoch checkpoints beyond keep_last_n.

        Always preserves best.pt and last.pt.
        """
        protected = {"best.pt", "last.pt"}
        epoch_ckpts = sorted(
            [p for p in self.dir.rglob("epoch*.pt") if p.name not in protected],
            key=lambda p: p.stat().st_mtime,
        )
        to_delete = epoch_ckpts[: max(0, len(epoch_ckpts) - self.keep_last_n)]
        for p in to_delete:
            p.unlink()
            logger.debug("Pruned checkpoint: %s", p)

    # ------------------------------------------------------------------
    def sync(self) -> None:
        """Copy checkpoint directory to sync_target (e.g., Google Drive)."""
        if not self.sync_enabled or self.sync_target is None:
            return
        self.sync_target.mkdir(parents=True, exist_ok=True)
        for pt_file in self.dir.rglob("*.pt"):
            dest = self.sync_target / pt_file.relative_to(self.dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pt_file, dest)
        logger.info("Checkpoints synced to %s", self.sync_target)

    # ------------------------------------------------------------------
    def save_and_sync(self) -> None:
        """Prune old checkpoints then sync. Call after each save_period."""
        self.prune()
        self.sync()
