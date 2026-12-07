"""Tests for seg_core.metrics (D2, P1.8, P1.10)."""

from __future__ import annotations

import numpy as np
import torch
from torchmetrics.classification import MulticlassJaccardIndex

from seg_core.constants import IGNORE_INDEX, NUM_CLASSES
from seg_core.metrics import (
    compute_confusion_matrix,
    compute_trimap_confusion_matrix,
    metrics_from_confusion_matrix,
    paired_bootstrap_delta_ci,
)


def test_all_background_prediction_miou_formula() -> None:
    target = np.zeros((20, 20), dtype=np.uint8)
    target[2:6, 2:6] = 5
    target[10:14, 10:14] = 15
    target[0, :] = IGNORE_INDEX

    pred = np.zeros_like(target)
    cm = compute_confusion_matrix(pred, target)
    res = metrics_from_confusion_matrix(cm)

    valid = target != IGNORE_INDEX
    valid_bg = int(np.sum(target[valid] == 0))
    total_valid = int(np.sum(valid))
    present_classes = [int(c) for c in np.unique(target[valid])]
    k = len(present_classes)
    expected_miou = (valid_bg / total_valid) / k

    assert np.isclose(res["miou"], expected_miou, atol=1e-12)


def test_perfect_prediction_with_ignore_gives_100_pct() -> None:
    rng = np.random.default_rng(123)
    target = rng.integers(0, NUM_CLASSES, size=(32, 48), dtype=np.uint8)
    target[:5, :10] = IGNORE_INDEX

    pred = target.copy()
    pred[target == IGNORE_INDEX] = 0  # predictions on void pixels must be ignored

    cm = compute_confusion_matrix(pred, target)
    res = metrics_from_confusion_matrix(cm)
    assert np.isclose(res["miou"], 1.0, atol=1e-12)
    assert np.isclose(res["mdice"], 1.0, atol=1e-12)
    assert np.isclose(res["pa"], 1.0, atol=1e-12)


def test_matches_torchmetrics_d2_convention() -> None:
    rng = np.random.default_rng(42)
    tm_metric = MulticlassJaccardIndex(
        num_classes=NUM_CLASSES,
        average="none",
        ignore_index=IGNORE_INDEX,
    )

    total_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for _ in range(20):
        # Use subset of classes so some classes are completely absent (TP+FP+FN=0)
        target = rng.choice([0, 1, 3, 7, 15, IGNORE_INDEX], size=(32, 40)).astype(np.uint8)
        pred = rng.choice([0, 1, 3, 7, 12], size=(32, 40)).astype(np.uint8)
        total_cm += compute_confusion_matrix(pred, target)
        tm_metric.update(torch.from_numpy(pred).long(), torch.from_numpy(target).long())

    ours = metrics_from_confusion_matrix(total_cm)
    tm_per_class = tm_metric.compute().cpu().numpy()

    tp = np.diag(total_cm)
    fp = total_cm.sum(axis=0) - tp
    fn = total_cm.sum(axis=1) - tp
    active = (tp + fp + fn) > 0

    assert np.all(np.isnan(ours["per_class_iou"][~active]))
    assert np.allclose(ours["per_class_iou"][active], tm_per_class[active], atol=1e-6)
    expected_miou = float(np.mean(tm_per_class[active]))
    assert np.isclose(ours["miou"], expected_miou, atol=1e-6)


def test_trimap_and_paired_bootstrap_delta_ci() -> None:
    target = np.zeros((50, 50), dtype=np.uint8)
    target[20:30, 20:30] = IGNORE_INDEX  # void square
    target[18:20, 20:30] = 5  # within width=5 of void
    target[0:5, 0:5] = 7  # far from void (>15 px away)

    pred = np.zeros_like(target)
    pred[18:20, 20:30] = 5  # correct near void
    # Wrong far from void, should NOT affect trimap w=5

    cm_trimap = compute_trimap_confusion_matrix(pred, target, width=5)
    res_trimap = metrics_from_confusion_matrix(cm_trimap)
    assert np.isclose(res_trimap["miou"], 1.0, atol=1e-12)

    # Paired bootstrap CI
    cms_a = np.zeros((10, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cms_b = np.zeros((10, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for i in range(10):
        cms_a[i, 0, 0] = 90
        cms_a[i, 1, 1] = 80
        cms_a[i, 1, 0] = 20

        cms_b[i, 0, 0] = 90
        cms_b[i, 1, 1] = 40
        cms_b[i, 1, 0] = 60

    ci = paired_bootstrap_delta_ci(cms_a, cms_b, n_resamples=500, seed=42)
    assert ci["mean_delta"] > 0.0
    assert ci["ci_low_2_5"] > 0.0
    assert ci["excludes_zero"] is True
