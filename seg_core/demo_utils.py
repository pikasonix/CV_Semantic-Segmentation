"""Shared preprocessing, rendering, legend, and comparison utilities for Gradio demo (P4A.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from seg_core.constants import IGNORE_INDEX, NUM_CLASSES, VOC_CLASSES, VOC_COLORMAP
from seg_core.dataset import load_voc_image, load_voc_mask
from seg_core.metrics import compute_confusion_matrix, metrics_from_confusion_matrix

VOID_RGB = np.array([128, 128, 128], dtype=np.uint8)
ERROR_CORRECT_RGB = np.array([235, 235, 235], dtype=np.uint8)
ERROR_FP_RGB = np.array([220, 40, 40], dtype=np.uint8)
ERROR_FN_RGB = np.array([40, 100, 225], dtype=np.uint8)
ERROR_WRONG_FG_RGB = np.array([230, 130, 30], dtype=np.uint8)
DISAGREE_RGB = np.array([220, 38, 127], dtype=np.uint8)
AGREE_RGB = np.array([235, 235, 235], dtype=np.uint8)


def preprocess_user_image(
    pil_img: Image.Image | np.ndarray | str | Path,
    max_side: int = 1280,
) -> tuple[np.ndarray, bool, tuple[int, int], tuple[int, int]]:
    """Preprocess user-uploaded image with EXIF transpose and max-side bilinear resize.

    Returns:
        (rgb_np, was_resized, orig_size, new_size) where sizes are (width, height).
    """
    if max_side <= 0:
        raise ValueError(f"max_side must be positive, got {max_side}")

    if isinstance(pil_img, (str, Path)):
        with Image.open(pil_img) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    elif isinstance(pil_img, np.ndarray):
        img = Image.fromarray(pil_img).convert("RGB")
    elif isinstance(pil_img, Image.Image):
        img = ImageOps.exif_transpose(pil_img).convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(pil_img)}")

    orig_w, orig_h = img.size
    orig_size = (int(orig_w), int(orig_h))

    long_side = max(orig_w, orig_h)
    if long_side > max_side:
        if orig_w >= orig_h:
            new_w = int(max_side)
            new_h = max(1, int(round(orig_h * (max_side / float(orig_w)))))
        else:
            new_h = int(max_side)
            new_w = max(1, int(round(orig_w * (max_side / float(orig_h)))))
        img = img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        was_resized = True
        new_size = (new_w, new_h)
    else:
        was_resized = False
        new_size = orig_size

    rgb_np = np.asarray(img, dtype=np.uint8)
    return rgb_np, was_resized, orig_size, new_size


def load_sample_image_and_gt(
    image_path: str | Path,
    mask_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load VOC sample image and optional GT mask exactly like eval.py (no EXIF, no resize)."""
    image_np = load_voc_image(image_path)
    gt_mask = load_voc_mask(mask_path) if mask_path is not None else None
    return image_np, gt_mask


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Colorize label mask (0..20) with VOC_COLORMAP and void (255) in neutral gray."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask < NUM_CLASSES
    rgb[valid] = VOC_COLORMAP[mask[valid]]
    rgb[mask == IGNORE_INDEX] = VOID_RGB
    return rgb


def render_overlay(
    image_np: np.ndarray,
    pred_mask: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend foreground predicted classes onto RGB image using VOC_COLORMAP."""
    if image_np.ndim != 3 or image_np.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {image_np.shape}")
    if pred_mask.shape != image_np.shape[:2]:
        raise ValueError(
            f"Shape mismatch: image {image_np.shape[:2]} vs pred_mask {pred_mask.shape}"
        )

    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    out = image_np.astype(np.float32).copy()
    fg = (pred_mask > 0) & (pred_mask < NUM_CLASSES)
    if np.any(fg) and alpha_clamped > 0.0:
        fg_colors = VOC_COLORMAP[pred_mask[fg]].astype(np.float32)
        out[fg] = (1.0 - alpha_clamped) * out[fg] + alpha_clamped * fg_colors
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _resolve_target_class(target_class: int | str | None) -> int | None:
    """Resolve target_class name/index to 0..20, or None for all foreground classes."""
    if target_class is None:
        return None
    if isinstance(target_class, (int, np.integer)):
        idx = int(target_class)
        if not (0 <= idx < NUM_CLASSES):
            raise ValueError(f"target_class index out of range 0..{NUM_CLASSES - 1}: {idx}")
        return idx
    name = str(target_class).strip()
    if name.lower() in {"all", "all_foreground", "foreground", "tất cả tiền cảnh"}:
        return None
    if name in VOC_CLASSES:
        return VOC_CLASSES.index(name)
    # Support formatted labels like "15: person"
    if ":" in name:
        prefix = name.split(":", 1)[0].strip()
        if prefix.isdigit():
            idx = int(prefix)
            if 0 <= idx < NUM_CLASSES:
                return idx
        suffix = name.split(":", 1)[1].strip()
        if suffix in VOC_CLASSES:
            return VOC_CLASSES.index(suffix)
    raise ValueError(f"Unknown target_class: {target_class!r}")


def render_background_removal(
    image_np: np.ndarray,
    pred_mask: np.ndarray,
    probs: np.ndarray,
    target_class: int | str | None = None,
    soft_alpha: bool = False,
) -> np.ndarray:
    """Extract target class cutout as RGBA uint8 (hard mask by default, optional soft alpha)."""
    if image_np.ndim != 3 or image_np.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {image_np.shape}")
    h, w = image_np.shape[:2]
    if pred_mask.shape != (h, w):
        raise ValueError(f"pred_mask shape {pred_mask.shape} != image {(h, w)}")
    if probs.ndim != 3 or probs.shape[1:] != (h, w):
        raise ValueError(f"probs shape {probs.shape} incompatible with image {(h, w)}")

    cls_idx = _resolve_target_class(target_class)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    if soft_alpha:
        if cls_idx is None:
            prob_map = np.clip(1.0 - probs[0], 0.0, 1.0)
        else:
            prob_map = np.clip(probs[cls_idx], 0.0, 1.0)
        alpha_u8 = np.clip(np.round(prob_map * 255.0), 0, 255).astype(np.uint8)
        rgba[..., :3] = image_np.astype(np.uint8)
        rgba[..., 3] = alpha_u8
    else:
        if cls_idx is None:
            keep = (pred_mask > 0) & (pred_mask < NUM_CLASSES)
        else:
            keep = pred_mask == cls_idx
        rgba[keep, :3] = image_np[keep]
        rgba[keep, 3] = 255

    return rgba


def compute_area_legend(pred_mask: np.ndarray) -> list[dict[str, Any]]:
    """Compute per-class pixel counts and area percentage sorted by area descending."""
    if pred_mask.ndim != 2:
        raise ValueError(f"Expected 2D pred_mask, got {pred_mask.shape}")
    total_pixels = int(pred_mask.size)
    if total_pixels == 0:
        return []

    unique_ids, counts = np.unique(pred_mask, return_counts=True)
    items: list[dict[str, Any]] = []
    for cls_id_raw, cnt_raw in zip(unique_ids.tolist(), counts.tolist(), strict=True):
        cls_id = int(cls_id_raw)
        cnt = int(cnt_raw)
        if cls_id < NUM_CLASSES:
            name = VOC_CLASSES[cls_id]
            rgb = VOC_COLORMAP[cls_id].tolist()
        elif cls_id == IGNORE_INDEX:
            name = "void"
            rgb = VOID_RGB.tolist()
        else:
            name = f"class_{cls_id}"
            rgb = [0, 0, 0]
        color_hex = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
        items.append(
            {
                "class_id": cls_id,
                "class_name": name,
                "color_rgb": rgb,
                "color_hex": color_hex,
                "pixels": cnt,
                "area_pct": (cnt / float(total_pixels)) * 100.0,
            }
        )

    items.sort(key=lambda x: (-x["area_pct"], x["class_id"]))
    return items


def render_legend_html(legend_items: list[dict[str, Any]]) -> str:
    """Format compute_area_legend() output into a compact HTML color legend."""
    if not legend_items:
        return "<p>Không có lớp nào được phát hiện.</p>"
    rows = []
    for item in legend_items:
        swatch = (
            f"<span style='display:inline-block;width:14px;height:14px;"
            f"background:{item['color_hex']};border:1px solid #555;"
            f"vertical-align:middle;margin-right:6px;border-radius:2px;'></span>"
        )
        rows.append(
            f"<div style='display:flex;align-items:center;justify-content:space-between;"
            f"padding:2px 6px;border-bottom:1px solid #eee;font-size:13px;'>"
            f"<span>{swatch}<strong>{item['class_name']}</strong> "
            f"(id={item['class_id']})</span>"
            f"<span>{item['area_pct']:.2f}%</span></div>"
        )
    return "<div>" + "".join(rows) + "</div>"


def render_gt_and_error_map(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Render GT (void=255 in gray), Error Map (FP=red, FN=blue, wrong-FG=orange), and mIoU."""
    if gt_mask.shape != pred_mask.shape:
        raise ValueError(f"Shape mismatch: gt {gt_mask.shape} vs pred {pred_mask.shape}")

    gt_rgb = colorize_mask(gt_mask)

    h, w = gt_mask.shape
    err = np.empty((h, w, 3), dtype=np.uint8)
    err[:] = ERROR_CORRECT_RGB

    valid = gt_mask != IGNORE_INDEX
    fp_mask = valid & (gt_mask == 0) & (pred_mask > 0)
    fn_mask = valid & (gt_mask > 0) & (pred_mask == 0)
    wrong_fg = valid & (gt_mask > 0) & (pred_mask > 0) & (pred_mask != gt_mask)

    err[fp_mask] = ERROR_FP_RGB
    err[fn_mask] = ERROR_FN_RGB
    err[wrong_fg] = ERROR_WRONG_FG_RGB
    err[~valid] = VOID_RGB

    cm = compute_confusion_matrix(pred_mask, gt_mask)
    image_miou = float(metrics_from_confusion_matrix(cm)["miou"])
    return gt_rgb, err, image_miou


def render_disagreement_map(pred_a: np.ndarray, pred_b: np.ndarray) -> np.ndarray:
    """Highlight pixels where two predicted masks disagree."""
    if pred_a.shape != pred_b.shape:
        raise ValueError(f"Shape mismatch: pred_a {pred_a.shape} vs pred_b {pred_b.shape}")
    h, w = pred_a.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:] = AGREE_RGB
    disagree = pred_a != pred_b
    out[disagree] = DISAGREE_RGB
    return out
