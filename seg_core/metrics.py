"""Confusion-matrix metrics (D2), trimap boundary IoU, and paired bootstrap CI (P1.8)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from seg_core.constants import IGNORE_INDEX, NUM_CLASSES


def compute_confusion_matrix(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Compute (num_classes, num_classes) int64 confusion matrix (rows=target, cols=pred)."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")

    valid = target != ignore_index
    if not np.any(valid):
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    pred_v = pred[valid].astype(np.int64)
    tgt_v = target[valid].astype(np.int64)
    idx = tgt_v * num_classes + pred_v
    cm = np.bincount(idx, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).astype(np.int64)


def metrics_from_confusion_matrix(cm: np.ndarray) -> dict[str, Any]:
    """Compute per-class IoU, mIoU, per-class Dice, mDice, and PA following D2 (nanmean)."""
    cm_f = cm.astype(np.float64)
    tp = np.diag(cm_f)
    fp = cm_f.sum(axis=0) - tp
    fn = cm_f.sum(axis=1) - tp

    iou_denom = tp + fp + fn
    per_class_iou = np.full(cm.shape[0], np.nan, dtype=np.float64)
    valid_iou = iou_denom > 0
    per_class_iou[valid_iou] = tp[valid_iou] / iou_denom[valid_iou]

    dice_denom = 2.0 * tp + fp + fn
    per_class_dice = np.full(cm.shape[0], np.nan, dtype=np.float64)
    valid_dice = dice_denom > 0
    per_class_dice[valid_dice] = (2.0 * tp[valid_dice]) / dice_denom[valid_dice]

    miou = float(np.nanmean(per_class_iou)) if np.any(valid_iou) else float("nan")
    mdice = float(np.nanmean(per_class_dice)) if np.any(valid_dice) else float("nan")
    total_valid = float(cm_f.sum())
    pa = float(tp.sum() / total_valid) if total_valid > 0 else float("nan")

    return {
        "per_class_iou": per_class_iou,
        "miou": miou,
        "per_class_dice": per_class_dice,
        "mdice": mdice,
        "pa": pa,
    }


def compute_trimap_confusion_matrix(
    pred: np.ndarray,
    target: np.ndarray,
    width: int,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Compute confusion matrix restricted to valid pixels within `width` px of void (255)."""
    if width <= 0:
        raise ValueError(f"Trimap width must be positive, got {width}")

    void_mask = (target == ignore_index).astype(np.uint8)
    if not np.any(void_mask):
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    ksize = 2 * int(width) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated_void = cv2.dilate(void_mask, kernel) > 0
    trimap_valid = (target != ignore_index) & dilated_void

    masked_target = np.full_like(target, fill_value=ignore_index)
    masked_target[trimap_valid] = target[trimap_valid]
    return compute_confusion_matrix(
        pred,
        masked_target,
        num_classes=num_classes,
        ignore_index=ignore_index,
    )


def bootstrap_miou_ci(
    per_image_cms: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap 95% CI of mIoU over per-image confusion matrices (N, C, C)."""
    n = len(per_image_cms)
    if n == 0:
        raise ValueError("per_image_cms must not be empty")

    rng = np.random.default_rng(seed)
    mious = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        cm_sum = per_image_cms[idx].sum(axis=0)
        mious[i] = metrics_from_confusion_matrix(cm_sum)["miou"]

    return {
        "mean": float(np.nanmean(mious)),
        "ci_low_2_5": float(np.nanpercentile(mious, 2.5)),
        "ci_high_97_5": float(np.nanpercentile(mious, 97.5)),
    }


def paired_bootstrap_delta_ci(
    cms_a: np.ndarray,
    cms_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for delta mIoU = mIoU(A) - mIoU(B) on shared sample indices."""
    if cms_a.shape != cms_b.shape:
        raise ValueError(f"Shape mismatch: cms_a {cms_a.shape} vs cms_b {cms_b.shape}")
    n = len(cms_a)
    if n == 0:
        raise ValueError("Confusion matrix arrays must not be empty")

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        miou_a = metrics_from_confusion_matrix(cms_a[idx].sum(axis=0))["miou"]
        miou_b = metrics_from_confusion_matrix(cms_b[idx].sum(axis=0))["miou"]
        deltas[i] = miou_a - miou_b

    mean_delta = float(np.nanmean(deltas))
    ci_low = float(np.nanpercentile(deltas, 2.5))
    ci_high = float(np.nanpercentile(deltas, 97.5))
    excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)

    return {
        "mean_delta": mean_delta,
        "ci_low_2_5": ci_low,
        "ci_high_97_5": ci_high,
        "excludes_zero": excludes_zero,
    }
