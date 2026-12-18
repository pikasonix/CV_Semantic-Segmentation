"""Biến đổi ảnh/mask với Albumentations, PadMeta, tự kiểm tra biên pad và seed (D11)."""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from typing import Any

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

from seg_core.constants import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class PadMeta:
    """Thông tin hình học để khôi phục ảnh sau bước LongestMaxSize + PadIfNeeded ở giữa."""

    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int


def _build_pad_if_needed(h: int, w: int) -> A.PadIfNeeded:
    """Tạo PadIfNeeded cho cả Albumentations (ảnh pad 0, mask pad 255)."""
    sig = inspect.signature(A.PadIfNeeded.__init__).parameters
    kwargs: dict[str, Any] = {
        "min_height": h,
        "min_width": w,
        "border_mode": cv2.BORDER_CONSTANT,
        "position": "center",
    }
    if "fill_mask" in sig:
        kwargs["fill"] = 0
        kwargs["fill_mask"] = IGNORE_INDEX
    else:
        kwargs["value"] = 0
        kwargs["mask_value"] = IGNORE_INDEX
    return A.PadIfNeeded(**kwargs)


def seed_transform(tf: A.Compose, seed: int) -> None:
    """Đặt seed cố định cho pipeline Albumentations Compose để tái lập kết quả (D11)."""
    seed_int = int(seed)
    if hasattr(tf, "set_random_seed"):
        tf.set_random_seed(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int % (2**32))


def compute_pad_meta(orig_h: int, orig_w: int, eval_size: int) -> PadMeta:
    """Tính kích thước sau resize và viền pad ở giữa của LongestMaxSize + PadIfNeeded."""
    if orig_h <= 0 or orig_w <= 0 or eval_size <= 0:
        raise ValueError(f"Dimensions must be positive, got ({orig_h}, {orig_w}), {eval_size}")

    scale = eval_size / max(orig_h, orig_w)
    if orig_h >= orig_w:
        resized_h = eval_size
        resized_w = int(round(orig_w * scale))
    else:
        resized_w = eval_size
        resized_h = int(round(orig_h * scale))

    pad_top = (eval_size - resized_h) // 2
    pad_bottom = eval_size - resized_h - pad_top
    pad_left = (eval_size - resized_w) // 2
    pad_right = eval_size - resized_w - pad_left

    return PadMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        resized_h=resized_h,
        resized_w=resized_w,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
    )


def verify_eval_pad_alignment(
    geom_tf: A.Compose,
    eval_size: int,
    sentinel_hw: tuple[int, int] = (121, 199),
) -> None:
    """Tự kiểm tra lúc chạy bằng mask lẻ để đảm bảo PadMeta khớp với Albumentations."""
    sh, sw = sentinel_hw
    dummy_img = np.zeros((sh, sw, 3), dtype=np.uint8)
    sentinel_mask = np.zeros((sh, sw), dtype=np.uint8)
    out = geom_tf(image=dummy_img, mask=sentinel_mask)
    padded_mask = out["mask"]

    if padded_mask.dtype != np.uint8:
        raise RuntimeError(f"Expected uint8 mask from Albumentations, got {padded_mask.dtype}")
    if padded_mask.shape != (eval_size, eval_size):
        raise RuntimeError(
            f"Expected padded shape ({eval_size}, {eval_size}), got {padded_mask.shape}"
        )

    expected = compute_pad_meta(sh, sw, eval_size)
    ys, xs = np.where(padded_mask == 0)
    if len(ys) == 0 or len(xs) == 0:
        raise RuntimeError("Sentinel mask region vanished after eval transform")

    actual_pt = int(ys.min())
    actual_pb = int(eval_size - 1 - ys.max())
    actual_pl = int(xs.min())
    actual_pr = int(eval_size - 1 - xs.max())
    actual_rh = int(ys.max() - ys.min() + 1)
    actual_rw = int(xs.max() - xs.min() + 1)

    actual = (actual_rh, actual_rw, actual_pt, actual_pb, actual_pl, actual_pr)
    target = (
        expected.resized_h,
        expected.resized_w,
        expected.pad_top,
        expected.pad_bottom,
        expected.pad_left,
        expected.pad_right,
    )
    if actual != target:
        raise RuntimeError(
            f"PadMeta mismatch against Albumentations on sentinel {sentinel_hw} "
            f"at size {eval_size}: actual={actual}, expected={target}"
        )

    # Xác nhận toàn bộ pixel viền được pad thêm đều mang giá trị IGNORE_INDEX (255)
    outside = np.ones_like(padded_mask, dtype=bool)
    outside[
        expected.pad_top : eval_size - expected.pad_bottom,
        expected.pad_left : eval_size - expected.pad_right,
    ] = False
    if not np.all(padded_mask[outside] == IGNORE_INDEX):
        raise RuntimeError("Pad border pixels are not all IGNORE_INDEX (255)")


def build_train_transforms(img_size: int = 512, aug_mode: str = "full") -> A.Compose:
    """Tạo pipeline tăng cường dữ liệu khi train ('full' hoặc 'basic')."""
    if aug_mode == "full":
        ops = [
            A.LongestMaxSize(max_size=img_size),
            A.RandomScale(scale_limit=(-0.5, 1.0), p=1.0),
            _build_pad_if_needed(img_size, img_size),
            A.RandomCrop(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    elif aug_mode == "basic":
        ops = [
            A.LongestMaxSize(max_size=img_size),
            _build_pad_if_needed(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    else:
        raise ValueError(f"Unsupported aug_mode '{aug_mode}'. Expected 'full' or 'basic'.")

    return A.Compose(ops)


def build_eval_transform(eval_size: int = 512) -> A.Compose:
    """Tạo pipeline đánh giá cố định (chỉ resize/pad, không augment) kèm kiểm tra biên pad."""
    geom_ops = [
        A.LongestMaxSize(max_size=eval_size),
        _build_pad_if_needed(eval_size, eval_size),
    ]
    verify_eval_pad_alignment(A.Compose(geom_ops), eval_size=eval_size, sentinel_hw=(121, 199))

    return A.Compose(
        geom_ops
        + [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def apply_eval_transform(
    image_np: np.ndarray,
    eval_size: int = 512,
    eval_tf: A.Compose | None = None,
) -> tuple[Any, PadMeta]:
    """Áp dụng transform đánh giá cho ảnh RGB uint8 và trả về (tensor_3hw, PadMeta)."""
    orig_h, orig_w = image_np.shape[:2]
    tf = eval_tf if eval_tf is not None else build_eval_transform(eval_size)
    out = tf(image=image_np)
    pad_meta = compute_pad_meta(orig_h, orig_w, eval_size)
    return out["image"], pad_meta
