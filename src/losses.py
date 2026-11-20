"""Controlled loss functions for continuous vs. ordinal retinal age estimation.

Implements the 4 experimental arms:
  1. smooth_l1          : Standard Smooth L1 on Z-score normalized age
  2. weighted_smooth_l1 : Inverse-frequency weighted Smooth L1 on Z-score normalized age
  3. coral              : Standard CORAL binary cross-entropy across (K-1) thresholds
  4. focal_coral        : Focal-modulated CORAL loss weighting each threshold by (1 - p_t)^gamma
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def labels_to_coral_levels(age_bins: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert integer class labels y in [0, K-1] to cumulative binary levels (B, K-1).

    level[b, j] = 1 if age_bins[b] > j else 0.
    """
    thresholds = torch.arange(num_classes - 1, device=age_bins.device).unsqueeze(0)
    return (age_bins.unsqueeze(1) > thresholds).float()


def decode_coral_expected_age(
    logits: torch.Tensor,
    min_age: int,
    bin_step: int,
) -> torch.Tensor:
    """Decode CORAL cumulative logits (B, K-1) into continuous predicted age (years).

    Uses bin midpoint expectation: min_age + 0.5 * bin_step + bin_step * sum_j sigmoid(z_j),
    eliminating the -0.5 * bin_step quantization bias of left-edge decoding.
    """
    probas = torch.sigmoid(logits)
    expected_bin = probas.sum(dim=1)
    return min_age + (0.5 * bin_step) + (expected_bin * bin_step)


class SmoothL1RegressionLoss(nn.Module):
    """Standard Smooth L1 loss with beta scaled to Z-score normalized age."""

    def __init__(self, beta_years: float, age_std: float) -> None:
        super().__init__()
        self.criterion = nn.SmoothL1Loss(beta=beta_years / age_std, reduction="mean")

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.criterion(preds, targets)


class WeightedSmoothL1RegressionLoss(nn.Module):
    """Frequency-weighted Smooth L1 loss targeting tail age rarity directly."""

    def __init__(self, beta_years: float, age_std: float) -> None:
        super().__init__()
        self.criterion = nn.SmoothL1Loss(beta=beta_years / age_std, reduction="none")

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        per_sample = self.criterion(preds, targets)
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
        return per_sample.mean()


class StandardCoralLoss(nn.Module):
    """Standard CORAL loss: sum of BCE across (K-1) cumulative binary thresholds."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        levels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, levels, reduction="none")
        return bce.sum(dim=1).mean()


class FocalCoralLoss(nn.Module):
    """Focal-modulated CORAL loss down-weighting easy distant age thresholds.

    L = mean_batch( sum_{j=1}^{K-1} (1 - p_{t,j})^gamma * BCE(z_j, y_j) )
    where p_{t,j} = exp(-BCE(z_j, y_j)).
    """

    def __init__(self, gamma: float = 1.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(
        self,
        logits: torch.Tensor,
        levels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, levels, reduction="none")
        pt = torch.exp(-bce)
        focal = ((1.0 - pt) ** self.gamma) * bce
        return focal.sum(dim=1).mean()


def build_loss(
    loss_fn: str,
    age_std: float,
    beta_years: float = 2.0,
    focal_gamma: float = 1.0,
) -> nn.Module:
    if loss_fn == "smooth_l1":
        return SmoothL1RegressionLoss(beta_years=beta_years, age_std=age_std)
    if loss_fn == "weighted_smooth_l1":
        return WeightedSmoothL1RegressionLoss(beta_years=beta_years, age_std=age_std)
    if loss_fn == "coral":
        return StandardCoralLoss()
    if loss_fn == "focal_coral":
        return FocalCoralLoss(gamma=focal_gamma)
    raise ValueError(f"Unknown loss_fn: {loss_fn}")
