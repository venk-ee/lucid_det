"""
Distribution Focal Loss (DFL) from Generalized Focal Loss.
Models continuous box-edge offsets as discrete probability distributions over [0, reg_max].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistributionFocalLoss(nn.Module):
    """
    Distribution Focal Loss (DFL).

    Given continuous target distance y in [0, reg_max], projects y onto its two
    nearest integer bins y_l = floor(y) and y_r = y_l + 1 with linear weights:
        DFL = (y_r - y) * CE(pred, y_l) + (y - y_l) * CE(pred, y_r)

    Args:
        reduction: Reduction mode ('none', 'mean', 'sum'). Default: 'none'.
    """

    def __init__(self, reduction: str = "none") -> None:
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(
                f"Unsupported reduction '{reduction}'. Choose 'none', 'mean', or 'sum'."
            )
        self.reduction = reduction

    def forward(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_dist: (..., reg_max + 1) unnormalized distribution logits.
            target: (...) continuous target values in [0, reg_max].

        Returns:
            Loss tensor (matching target shape if reduction == 'none', else scalar).
        """
        num_bins = pred_dist.shape[-1]
        reg_max = num_bins - 1

        # Cast to float32 for numerical stability under AMP fp16/bf16.
        logits = pred_dist.reshape(-1, num_bins).float()
        targets = target.reshape(-1).float().clamp(min=0.0, max=float(reg_max) - 1e-4)

        dis_left = targets.long()
        dis_right = dis_left + 1
        weight_left = dis_right.float() - targets
        weight_right = targets - dis_left.float()

        loss = (
            F.cross_entropy(logits, dis_left, reduction="none") * weight_left
            + F.cross_entropy(logits, dis_right, reduction="none") * weight_right
        )

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss.reshape(target.shape)
