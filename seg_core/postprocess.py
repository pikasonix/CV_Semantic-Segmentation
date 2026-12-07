"""Connected-component post-processing replacing small islands with 2nd-best class (P1.7)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def filter_connected_components(
    probs: np.ndarray,
    min_area_pct: float = 0.1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace foreground components smaller than min_area_pct% with 2nd-highest prob class."""
    if probs.ndim != 3:
        raise ValueError(f"Expected probs shape (C, H, W), got {probs.shape}")

    num_classes, h, w = probs.shape
    pred = probs.argmax(axis=0).astype(np.uint8)

    # Memory-efficient 2nd-best class via put_along_axis on copy
    probs_masked = np.array(probs, dtype=np.float32, copy=True)
    np.put_along_axis(probs_masked, pred[None, ...].astype(np.int64), -1e9, axis=0)
    second_best = probs_masked.argmax(axis=0).astype(np.uint8)

    min_pixels = (float(min_area_pct) / 100.0) * float(h * w)
    filtered_pred = pred.copy()
    removed_components = 0
    replaced_pixels = 0

    for cls_id in range(1, num_classes):
        binary = (pred == cls_id).astype(np.uint8)
        if not np.any(binary):
            continue
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_pixels:
                comp_mask = labels == comp_id
                filtered_pred[comp_mask] = second_best[comp_mask]
                removed_components += 1
                replaced_pixels += area

    stats_out = {
        "removed_components": removed_components,
        "replaced_pixels": replaced_pixels,
        "min_pixels": min_pixels,
    }
    return filtered_pred, stats_out
