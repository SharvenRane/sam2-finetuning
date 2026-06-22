"""Segmentation losses."""

from __future__ import annotations

import torch


def dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Soft Dice loss between predicted mask logits and binary targets.

    Args:
        logits: (B, 1, H, W) raw mask logits.
        targets: (B, 1, H, W) binary ground truth in {0, 1}.

    Returns:
        Scalar loss in [0, 1], lower is better.
    """
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1).float()
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()
