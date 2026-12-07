"""Tests for seg_core.postprocess (P1.7, P1.10)."""

from __future__ import annotations

import numpy as np

from seg_core.constants import NUM_CLASSES
from seg_core.postprocess import filter_connected_components


def test_small_noise_replaced_by_second_best_not_background() -> None:
    h, w = 100, 100  # 10,000 pixels -> 0.1% threshold = 10 pixels
    probs = np.full((NUM_CLASSES, h, w), 1e-4, dtype=np.float32)

    # Large background and large person (15) region
    probs[0, :40, :] = 0.9
    probs[15, 40:, :] = 0.85

    # Small noise speck of class 3 (2x2 = 4 pixels < 10) inside person (15) region,
    # where 2nd highest prob is class 15 (0.40) > background 0 (1e-4)
    probs[3, 60:62, 60:62] = 0.55
    probs[15, 60:62, 60:62] = 0.40

    filtered, stats = filter_connected_components(probs, min_area_pct=0.1)
    assert stats["removed_components"] == 1
    assert stats["replaced_pixels"] == 4
    # Speck replaced by class 15, NOT background 0
    assert np.all(filtered[60:62, 60:62] == 15)
    # Large person region remains intact
    assert np.all(filtered[40:, :] == 15)
    # Background region remains intact
    assert np.all(filtered[:40, :] == 0)
