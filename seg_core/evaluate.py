"""Shared evaluation runner for train.py (per-epoch dev) and eval.py (D13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from seg_core.constants import NUM_CLASSES, VOC_PALETTE_FLAT
from seg_core.dataset import load_voc_image, load_voc_mask
from seg_core.inference import predict_probs_with_raw
from seg_core.metrics import compute_confusion_matrix
from seg_core.postprocess import filter_connected_components
from seg_core.transforms import build_eval_transform


def _save_palette_png(pred: np.ndarray, path: Path) -> None:
    img = Image.fromarray(pred.astype(np.uint8), mode="P")
    img.putpalette(VOC_PALETTE_FLAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _resolve_item_path(rel_or_abs: str, data_dir: Path | None) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() or data_dir is None:
        return p
    return data_dir / p


def run_eval(
    model: nn.Module,
    items: list[dict[str, str]],
    eval_size: int,
    device: str | torch.device,
    fp16: bool,
    use_tta: bool,
    postprocess_cfg: dict[str, Any] | None = None,
    save_masks_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
) -> dict[str, np.ndarray | None]:
    """Evaluate model on items, returning per-image confusion matrices for raw and post branches."""
    torch_device = torch.device(device)
    model.to(torch_device)
    model.eval()

    eval_tf = build_eval_transform(eval_size)
    base_dir = Path(data_dir) if data_dir is not None else None
    masks_root = Path(save_masks_dir) if save_masks_dir is not None else None

    cms_raw: list[np.ndarray] = []
    use_post = postprocess_cfg is not None
    cms_post: list[np.ndarray] | None = [] if use_post else None

    for idx, item in enumerate(items):
        item_id = item.get("id", f"{idx:06d}")
        image_np = load_voc_image(_resolve_item_path(item["image"], base_dir))
        target_mask = load_voc_mask(_resolve_item_path(item["mask"], base_dir))

        probs_raw, probs_tta = predict_probs_with_raw(
            model=model,
            image_np=image_np,
            eval_size=eval_size,
            device=torch_device,
            use_fp16=fp16,
            use_tta=use_tta,
            eval_tf=eval_tf,
        )

        pred_raw = probs_raw.argmax(axis=0).astype(np.uint8)
        cms_raw.append(compute_confusion_matrix(pred_raw, target_mask))

        if masks_root is not None:
            _save_palette_png(pred_raw, masks_root / "masks_raw" / f"{item_id}.png")

        if use_post and postprocess_cfg is not None and cms_post is not None:
            post_use_tta = bool(postprocess_cfg.get("use_tta", use_tta))
            base_probs = probs_tta if post_use_tta else probs_raw
            if postprocess_cfg.get("use_cc_filter", True):
                min_area = float(postprocess_cfg.get("min_area_pct", 0.1))
                pred_post, _ = filter_connected_components(base_probs, min_area_pct=min_area)
            else:
                pred_post = base_probs.argmax(axis=0).astype(np.uint8)
            cms_post.append(compute_confusion_matrix(pred_post, target_mask))

            if masks_root is not None:
                _save_palette_png(pred_post, masks_root / "masks_post" / f"{item_id}.png")

    if cms_raw:
        cm_raw_arr = np.stack(cms_raw, axis=0).astype(np.int64)
    else:
        cm_raw_arr = np.zeros((0, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    if cms_post is not None:
        cm_post_arr: np.ndarray | None = (
            np.stack(cms_post, axis=0).astype(np.int64)
            if cms_post
            else np.zeros((0, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        )
    else:
        cm_post_arr = None

    return {
        "per_image_cm_raw": cm_raw_arr,
        "per_image_cm_post": cm_post_arr,
    }
