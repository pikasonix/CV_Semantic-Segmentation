"""Các hàm loss cho semantic segmentation an toàn với AMP (D3)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from seg_core.constants import IGNORE_INDEX


def _align_logits_float(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits_f = logits.float()
    if logits_f.shape[-2:] != targets.shape[-2:]:
        logits_f = F.interpolate(
            logits_f,
            size=targets.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    return logits_f


def soft_dice_loss(
    logits_f: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Soft Dice đa lớp trên các pixel hợp lệ và lớp có mặt trong batch (D3)."""
    valid = targets != ignore_index
    if not valid.any():
        return logits_f.sum() * 0.0

    num_classes = logits_f.shape[1]
    probs = F.softmax(logits_f, dim=1)
    probs_v = probs.permute(0, 2, 3, 1)[valid]  # (N_valid, C)
    targets_v = targets[valid].long()  # (N_valid,)
    one_hot = F.one_hot(targets_v, num_classes=num_classes).float()  # (N_valid, C)

    present = one_hot.sum(dim=0) > 0
    if not present.any():
        return logits_f.sum() * 0.0

    intersection = (probs_v * one_hot).sum(dim=0)
    cardinality = probs_v.sum(dim=0) + one_hot.sum(dim=0)
    dice_per_class = (2.0 * intersection + smooth) / (cardinality + smooth)
    return 1.0 - dice_per_class[present].mean()


class CrossEntropyLoss2d(nn.Module):
    """Cross-Entropy an toàn với FP16, tự động upsample bilinear và bỏ qua ignore_index=255."""

    def __init__(self, ignore_index: int = IGNORE_INDEX) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = _align_logits_float(logits, targets)
        valid = targets != self.ignore_index
        if not valid.any():
            return logits_f.sum() * 0.0
        return F.cross_entropy(logits_f, targets.long(), ignore_index=self.ignore_index)


class CombinedCEDiceLoss(nn.Module):
    """Hàm loss kết hợp CE + lambda * SoftDice (D3)."""

    def __init__(
        self,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = _align_logits_float(logits, targets)
        valid = targets != self.ignore_index
        if not valid.any():
            return logits_f.sum() * 0.0
        ce = F.cross_entropy(logits_f, targets.long(), ignore_index=self.ignore_index)
        dice = soft_dice_loss(logits_f, targets, smooth=self.smooth, ignore_index=self.ignore_index)
        return ce + self.dice_weight * dice


class FocalDiceLoss(nn.Module):
    """Hàm loss kết hợp Focal (gamma=2.0) + lambda * SoftDice (D3)."""

    def __init__(
        self,
        gamma: float = 2.0,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = _align_logits_float(logits, targets)
        valid = targets != self.ignore_index
        if not valid.any():
            return logits_f.sum() * 0.0

        logits_v = logits_f.permute(0, 2, 3, 1)[valid]
        targets_v = targets[valid].long()
        ce_valid = F.cross_entropy(logits_v, targets_v, reduction="none")
        pt = torch.exp(-ce_valid)
        focal = (((1.0 - pt) ** self.gamma) * ce_valid).mean()

        dice = soft_dice_loss(logits_f, targets, smooth=self.smooth, ignore_index=self.ignore_index)
        return focal + self.dice_weight * dice


def build_loss(
    loss_type: str = "ce_dice",
    loss_lambda: float = 0.5,
    gamma: float = 2.0,
    smooth: float = 1e-6,
) -> nn.Module:
    """Khởi tạo module loss theo tên ('ce', 'ce_dice', 'focal_dice')."""
    if loss_type == "ce":
        return CrossEntropyLoss2d()
    if loss_type == "ce_dice":
        return CombinedCEDiceLoss(dice_weight=loss_lambda, smooth=smooth)
    if loss_type == "focal_dice":
        return FocalDiceLoss(gamma=gamma, dice_weight=loss_lambda, smooth=smooth)
    raise ValueError(
        f"Unsupported loss_type '{loss_type}'. Expected 'ce', 'ce_dice', or 'focal_dice'."
    )
