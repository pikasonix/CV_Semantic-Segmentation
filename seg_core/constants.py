"""Các hằng số dùng chung cho bài toán semantic segmentation trên PASCAL VOC 2012."""

from __future__ import annotations

import numpy as np

VOC_CLASSES: tuple[str, ...] = (
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tv/monitor",
)

NUM_CLASSES: int = 21
IGNORE_INDEX: int = 255

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _make_voc_palette(n: int = 256) -> list[int]:
    palette = [0] * (n * 3)
    for idx in range(n):
        r = g = b = 0
        c = idx
        for bit in range(8):
            r |= ((c >> 0) & 1) << (7 - bit)
            g |= ((c >> 1) & 1) << (7 - bit)
            b |= ((c >> 2) & 1) << (7 - bit)
            c >>= 3
        palette[3 * idx : 3 * idx + 3] = [r, g, b]
    return palette


VOC_PALETTE_FLAT: list[int] = _make_voc_palette(256)
VOC_COLORMAP: np.ndarray = np.array(VOC_PALETTE_FLAT[: NUM_CLASSES * 3], dtype=np.uint8).reshape(
    NUM_CLASSES, 3
)
