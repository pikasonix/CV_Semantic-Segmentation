"""Tests for seg_core.transforms (P1.2, P1.10)."""

from __future__ import annotations

import albumentations as A
import numpy as np
import torch

from seg_core.constants import IGNORE_INDEX
from seg_core.transforms import (
    apply_eval_transform,
    build_eval_transform,
    build_train_transforms,
    compute_pad_meta,
    seed_transform,
)


def _iter_transform_names(tf: A.Compose) -> list[str]:
    return [type(t).__name__ for t in tf.transforms]


def test_train_transforms_structure_and_no_vertical_flip() -> None:
    full_tf = build_train_transforms(img_size=256, aug_mode="full")
    full_names = _iter_transform_names(full_tf)
    assert "VerticalFlip" not in full_names
    assert "RandomCrop" in full_names

    rs = next(t for t in full_tf.transforms if isinstance(t, A.RandomScale))
    assert rs.scale_limit == (-0.5, 1.0)

    basic_tf = build_train_transforms(img_size=256, aug_mode="basic")
    basic_names = _iter_transform_names(basic_tf)
    assert "VerticalFlip" not in basic_names
    assert "RandomCrop" not in basic_names


def test_train_transforms_mask_uint8_and_valid_labels() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(97, 151, 3), dtype=np.uint8)
    mask = rng.integers(0, 21, size=(97, 151), dtype=np.uint8)
    mask[:5, :] = IGNORE_INDEX

    for aug_mode in ("full", "basic"):
        tf = build_train_transforms(img_size=256, aug_mode=aug_mode)
        seed_transform(tf, 12345)
        out = tf(image=img, mask=mask)
        assert out["image"].shape == (3, 256, 256)
        assert out["mask"].dtype == torch.uint8
        assert out["mask"].shape == (256, 256)
        vals = set(out["mask"].unique().tolist())
        assert vals.issubset(set(range(21)) | {IGNORE_INDEX})


def test_seed_transform_reproducible() -> None:
    rng = np.random.default_rng(11)
    img = rng.integers(0, 256, size=(121, 199, 3), dtype=np.uint8)
    mask = rng.integers(0, 21, size=(121, 199), dtype=np.uint8)

    tf1 = build_train_transforms(img_size=256, aug_mode="full")
    tf2 = build_train_transforms(img_size=256, aug_mode="full")

    seed_transform(tf1, 999)
    out1 = tf1(image=img, mask=mask)

    seed_transform(tf2, 999)
    out2 = tf2(image=img, mask=mask)

    assert torch.equal(out1["image"], out2["image"])
    assert torch.equal(out1["mask"], out2["mask"])


def test_eval_pad_meta_even_and_odd_sentinel() -> None:
    # build_eval_transform runs sentinel self-check on (121, 199)
    eval_tf = build_eval_transform(eval_size=128)
    geom_only = A.Compose(eval_tf.transforms[:2])

    for orig_h, orig_w in [(120, 200), (121, 199), (199, 121)]:
        dummy_img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        sentinel_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        geom_out = geom_only(image=dummy_img, mask=sentinel_mask)
        padded = geom_out["mask"]
        assert padded.dtype == np.uint8

        meta = compute_pad_meta(orig_h, orig_w, 128)
        inner = padded[
            meta.pad_top : 128 - meta.pad_bottom,
            meta.pad_left : 128 - meta.pad_right,
        ]
        assert inner.shape == (meta.resized_h, meta.resized_w)
        assert np.all(inner == 0)

        border = np.ones_like(padded, dtype=bool)
        border[
            meta.pad_top : 128 - meta.pad_bottom,
            meta.pad_left : 128 - meta.pad_right,
        ] = False
        assert np.all(padded[border] == IGNORE_INDEX)

        tensor_img, meta_call = apply_eval_transform(dummy_img, eval_size=128, eval_tf=eval_tf)
        assert tensor_img.shape == (3, 128, 128)
        assert meta_call == meta
