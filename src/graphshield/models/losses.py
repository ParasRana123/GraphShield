"""Loss functions designed for severely imbalanced fraud detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss operating directly on logits for severe class imbalance.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1.0, probs, 1.0 - probs)
        alpha_t = torch.where(targets == 1.0, self.alpha, 1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


def build_loss(
    loss_name: str = "focal",
    pos_weight: float = 1.0,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create a classification loss suited for imbalanced binary fraud labels."""
    name = loss_name.lower()
    if name == "focal":
        return FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    if name in ("weighted_bce", "bce"):
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    raise ValueError(f"Unsupported loss: {loss_name!r}. Choose 'focal' or 'weighted_bce'.")
