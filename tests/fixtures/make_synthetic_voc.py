"""Synthetic PASCAL VOC 2012 + SBD dataset generator for offline unit tests."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image


def _build_voc_palette() -> list[int]:
    """Build standard 256-color VOC palette (768 ints)."""
    palette = [0] * (256 * 3)
    for idx in range(256):
        r = g = b = 0
        c = idx
        for bit in range(8):
            r |= ((c >> 0) & 1) << (7 - bit)
            g |= ((c >> 1) & 1) << (7 - bit)
            b |= ((c >> 2) & 1) << (7 - bit)
            c >>= 3
        palette[3 * idx : 3 * idx + 3] = [r, g, b]
    return palette


VOC_PALETTE = _build_voc_palette()


def _save_palette_mask(mask: np.ndarray, path: Path) -> None:
    img = Image.fromarray(mask.astype(np.uint8), mode="P")
    img.putpalette(VOC_PALETTE)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def make_synthetic_voc(
    root: Path,
    num_voc_train: int = 24,
    num_voc_val: int = 8,
    num_sbd_extra: int = 20,
    num_voc_without_255: int = 4,
    aug_differs: bool = True,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create synthetic VOC + SBD directory tree with non-square RGB images and palette masks.

    Returns (voc_root, sbd_root).
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    voc_root = root / "VOC2012"
    sbd_root = root / "SBD"
    (voc_root / "JPEGImages").mkdir(parents=True, exist_ok=True)
    (voc_root / "SegmentationClass").mkdir(parents=True, exist_ok=True)
    (voc_root / "ImageSets" / "Segmentation").mkdir(parents=True, exist_ok=True)
    (sbd_root / "SegmentationClassAug").mkdir(parents=True, exist_ok=True)

    total_images = num_voc_train + num_voc_val + num_sbd_extra
    all_ids = [f"2007_{i + 1:06d}" for i in range(total_images)]

    voc_train_ids = all_ids[:num_voc_train]
    voc_val_ids = all_ids[num_voc_train : num_voc_train + num_voc_val]
    sbd_extra_ids = all_ids[num_voc_train + num_voc_val :]
    # SBD trainaug contains voc_train + sbd_extra (disjoint from voc_val)
    trainaug_ids = voc_train_ids + sbd_extra_ids

    for idx, img_id in enumerate(all_ids):
        # Non-square dimensions in [64, 200]
        w = rng.randrange(64, 196, 2)
        h = rng.randrange(64, 196, 2)
        if w == h:
            h = min(200, w + 16)

        rgb = np_rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(voc_root / "JPEGImages" / f"{img_id}.jpg")

        mask = np.zeros((h, w), dtype=np.uint8)
        # Ensure all 20 foreground classes (1..20) appear across voc_train candidates
        cls_primary = (idx % 20) + 1
        cls_secondary = ((idx + 7) % 20) + 1
        mask[h // 4 : h // 2, w // 4 : w // 2] = cls_primary
        mask[h // 2 : (3 * h) // 4, w // 2 : (3 * w) // 4] = cls_secondary

        # Add void (255) border unless this voc_train sample is designated without 255
        is_voc_train = idx < num_voc_train
        has_void = not (is_voc_train and idx >= (num_voc_train - num_voc_without_255))
        if has_void:
            mask[0:4, :] = 255

        if idx < num_voc_train + num_voc_val:
            _save_palette_mask(mask, voc_root / "SegmentationClass" / f"{img_id}.png")

        if img_id in trainaug_ids:
            if aug_differs and is_voc_train:
                aug_mask = mask.copy()
                # Replace 255 with 0 in aug mask so VOC vs Aug differ
                aug_mask[aug_mask == 255] = 0
                aug_mask[h // 8 : h // 4, w // 8 : w // 4] = cls_primary
            else:
                aug_mask = mask
            _save_palette_mask(aug_mask, sbd_root / "SegmentationClassAug" / f"{img_id}.png")

    (voc_root / "ImageSets" / "Segmentation" / "train.txt").write_text(
        "\n".join(voc_train_ids) + "\n", encoding="utf-8"
    )
    (voc_root / "ImageSets" / "Segmentation" / "val.txt").write_text(
        "\n".join(voc_val_ids) + "\n", encoding="utf-8"
    )
    (sbd_root / "trainaug.txt").write_text("\n".join(trainaug_ids) + "\n", encoding="utf-8")

    return voc_root, sbd_root
