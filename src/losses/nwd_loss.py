"""
NWD Loss — Normalized Wasserstein Distance for bounding box regression.

Models each bounding box as a 2D Gaussian distribution and computes
the Wasserstein distance between predicted and ground-truth distributions.
More tolerant of small localization errors than IoU-based losses,
especially for small/distant objects.

Reference: arXiv:2110.13389 "A Normalized Gaussian Wasserstein Distance
           for Tiny Object Detection"
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class NWDLoss(nn.Module):
    """NWD loss for bounding box regression.

    Args:
        constant: Scaling constant C in the NWD formula.
                  Paper default is 12.8 (tuned on VisDrone); treat as HPO candidate.
    """

    def __init__(self, constant: float = 12.8):
        super().__init__()
        self.constant = constant

    # ------------------------------------------------------------------
    @staticmethod
    def _boxes_to_gaussian(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert (cx, cy, w, h) boxes to (mean, sigma) Gaussian params.

        mean  = (cx, cy)
        sigma = (w/2, h/2)  (modelling box as axis-aligned Gaussian)
        """
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        mean = torch.stack([cx, cy], dim=-1)          # (N, 2)
        sigma = torch.stack([w / 2, h / 2], dim=-1)   # (N, 2)
        return mean, sigma

    # ------------------------------------------------------------------
    def forward(
        self,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean NWD loss over a batch.

        Args:
            pred_boxes: (N, 4) tensor of predicted (cx, cy, w, h) boxes (0-1 normalised).
            gt_boxes:   (N, 4) tensor of ground-truth (cx, cy, w, h) boxes.

        Returns:
            Scalar loss value.
        """
        if pred_boxes.numel() == 0:
            return pred_boxes.sum() * 0  # differentiable zero

        pred_mean, pred_sigma = self._boxes_to_gaussian(pred_boxes)
        gt_mean, gt_sigma = self._boxes_to_gaussian(gt_boxes)

        # Wasserstein distance squared between two Gaussians:
        # W² = ||mu1 - mu2||² + ||sigma1 - sigma2||²   (axis-aligned case)
        d_mean = (pred_mean - gt_mean).pow(2).sum(dim=-1)
        d_sigma = (pred_sigma - gt_sigma).pow(2).sum(dim=-1)
        w2 = d_mean + d_sigma

        # Normalised: NWD = exp(-sqrt(W²) / C)
        nwd = torch.exp(-w2.sqrt() / self.constant)

        # Loss = 1 - NWD  (0 when perfect, 1 when completely wrong)
        loss = 1.0 - nwd
        return loss.mean()
