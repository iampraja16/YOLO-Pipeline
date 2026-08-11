"""
CombinedDetectionLoss — wraps Ultralytics' native loss and adds NWD.

Integration strategy:
  Ultralytics YOLO trainers compute loss internally via model.loss().
  The cleanest hook without forking Ultralytics is a custom Trainer subclass
  (see src/training/trainer.py) that overrides the loss computation step.
  This module provides the NWD component; the Trainer assembles the final scalar.

Loss = box_loss (IoU-based, from Ultralytics) * (1 - alpha)
     + NWD_loss                               * alpha
     + seg_loss  (Ultralytics mask loss, unchanged)
     + cls_loss  (Ultralytics class loss, unchanged)

alpha (nwd_alpha) is a HPO candidate (see hpo_search_space.yaml).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .nwd_loss import NWDLoss


class CombinedDetectionLoss(nn.Module):
    """Combine IoU-based box loss with NWD loss.

    Args:
        nwd_alpha: Weight of NWD vs IoU box loss [0, 1].
                   0 = pure IoU, 1 = pure NWD.
        nwd_constant: NWD Gaussian constant C.
    """

    def __init__(self, nwd_alpha: float = 0.5, nwd_constant: float = 12.8):
        super().__init__()
        self.nwd_alpha = nwd_alpha
        self.nwd = NWDLoss(constant=nwd_constant)

    # ------------------------------------------------------------------
    def combine(
        self,
        iou_loss: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """Blend IoU box loss with NWD loss.

        Args:
            iou_loss: Scalar IoU-based box loss from Ultralytics.
            pred_boxes: (N, 4) predicted (cx,cy,w,h).
            gt_boxes:   (N, 4) ground-truth (cx,cy,w,h).

        Returns:
            Combined scalar box loss.
        """
        nwd_loss = self.nwd(pred_boxes, gt_boxes)
        return (1.0 - self.nwd_alpha) * iou_loss + self.nwd_alpha * nwd_loss

    def forward(
        self,
        iou_loss: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> torch.Tensor:
        return self.combine(iou_loss, pred_boxes, gt_boxes)
