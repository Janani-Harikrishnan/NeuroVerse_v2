"""Loss functions for multimodal 3D brain tumour segmentation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from monai.losses import DiceCELoss


class BrainTumorDiceCELoss(nn.Module):
    """Combined multi-class soft Dice + Cross-Entropy loss for {0, 1, 2, 3}.

    Formulation:
      L = lambda_dice * L_Dice(softmax(logits), onehot(y), exclude_bg=True)
        + lambda_ce   * L_CE(logits, y)
    Cross-entropy supervises all 4 classes (including background calibration),
    while soft Dice focuses on the three foreground tumour subregions {1, 2, 3}.
    """

    def __init__(
        self,
        lambda_dice: float = 1.0,
        lambda_ce: float = 1.0,
        squared_pred: bool = False,
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
    ) -> None:
        super().__init__()
        self.loss_fn = DiceCELoss(
            include_background=False,
            to_onehot_y=True,
            softmax=True,
            squared_pred=squared_pred,
            smooth_nr=smooth_nr,
            smooth_dr=smooth_dr,
            lambda_dice=lambda_dice,
            lambda_ce=lambda_ce,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute loss given logits [B, 4, D, H, W] and integer target [B, D, H, W] or [B, 1, D, H, W]."""
        if target.ndim == 4:
            target = target.unsqueeze(1)
        return self.loss_fn(logits, target)


def build_loss(loss_cfg: dict[str, Any]) -> nn.Module:
    """Build segmentation loss from config."""
    return BrainTumorDiceCELoss(
        lambda_dice=float(loss_cfg.get("lambda_dice", 1.0)),
        lambda_ce=float(loss_cfg.get("lambda_ce", 1.0)),
        squared_pred=bool(loss_cfg.get("squared_pred", False)),
    )
