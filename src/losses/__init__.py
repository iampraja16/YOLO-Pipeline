"""src/losses — NWD loss and combined loss wrapper."""
from .nwd_loss import NWDLoss
from .combined_loss import CombinedDetectionLoss

__all__ = ["NWDLoss", "CombinedDetectionLoss"]
