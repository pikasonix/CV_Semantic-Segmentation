"""Unified inference with LongestMaxSize + center pad reversal and H-flip TTA (P1.6)."""

from __future__ import annotations

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seg_core.transforms import apply_eval_transform


def _infer_single_probs(
    model: nn.Module,
    image_np: np.ndarray,
    eval_size: int = 512,
    device: str | torch.device = "cuda",
    use_fp16: bool = False,
    eval_tf: A.Compose | None = None,
) -> np.ndarray:
    """Run single-pass inference and return float32 probability map (C, orig_h, orig_w)."""
    torch_device = torch.device(device)
    amp_enabled = bool(use_fp16 and torch_device.type == "cuda" and torch.cuda.is_available())

    img_tensor, pad_meta = apply_eval_transform(image_np, eval_size=eval_size, eval_tf=eval_tf)
    x = img_tensor.unsqueeze(0).to(torch_device)

    model.eval()
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(x)
            if hasattr(logits, "logits"):
                logits = logits.logits

        logits = logits.float()
        if logits.shape[-2:] != (eval_size, eval_size):
            logits = F.interpolate(
                logits,
                size=(eval_size, eval_size),
                mode="bilinear",
                align_corners=False,
            )

        top = pad_meta.pad_top
        bottom = eval_size - pad_meta.pad_bottom
        left = pad_meta.pad_left
        right = eval_size - pad_meta.pad_right
        unpadded = logits[:, :, top:bottom, left:right]

        if unpadded.shape[-2:] != (pad_meta.orig_h, pad_meta.orig_w):
            unpadded = F.interpolate(
                unpadded,
                size=(pad_meta.orig_h, pad_meta.orig_w),
                mode="bilinear",
                align_corners=False,
            )

        probs = F.softmax(unpadded.float(), dim=1).squeeze(0).cpu().numpy().astype(np.float32)

    return probs


def predict_probs_with_raw(
    model: nn.Module,
    image_np: np.ndarray,
    eval_size: int = 512,
    device: str | torch.device = "cuda",
    use_fp16: bool = False,
    use_tta: bool = False,
    eval_tf: A.Compose | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (probs_raw, probs_tta), reusing the original pass when TTA is enabled."""
    probs_raw = _infer_single_probs(
        model=model,
        image_np=image_np,
        eval_size=eval_size,
        device=device,
        use_fp16=use_fp16,
        eval_tf=eval_tf,
    )
    if not use_tta:
        return probs_raw, probs_raw

    flipped_img = np.ascontiguousarray(image_np[:, ::-1, :])
    probs_flip = _infer_single_probs(
        model=model,
        image_np=flipped_img,
        eval_size=eval_size,
        device=device,
        use_fp16=use_fp16,
        eval_tf=eval_tf,
    )
    probs_unflipped = probs_flip[:, :, ::-1]
    probs_tta = (0.5 * (probs_raw + probs_unflipped)).astype(np.float32)
    return probs_raw, probs_tta


def predict_probs(
    model: nn.Module,
    image_np: np.ndarray,
    eval_size: int = 512,
    device: str | torch.device = "cuda",
    use_fp16: bool = False,
    use_tta: bool = False,
    eval_tf: A.Compose | None = None,
) -> np.ndarray:
    """Predict per-class probabilities (C, orig_h, orig_w) float32, with optional H-flip TTA."""
    probs_raw, probs_tta = predict_probs_with_raw(
        model=model,
        image_np=image_np,
        eval_size=eval_size,
        device=device,
        use_fp16=use_fp16,
        use_tta=use_tta,
        eval_tf=eval_tf,
    )
    return probs_tta if use_tta else probs_raw
