"""Tests for seg_core.inference against independent pure-PyTorch reference (P1.6, P1.10)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from seg_core.constants import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES
from seg_core.inference import predict_probs


class _TinyQuarterResModel(nn.Module):
    """Deterministic small CNN outputting H/4 logits, mimicking SegFormer stride."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, num_classes, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _reference_predict_probs_pure_torch(
    model: nn.Module,
    image_np: np.ndarray,
    eval_size: int,
) -> np.ndarray:
    """Independent reference implementation using pure PyTorch + cv2 resize/pad."""
    import cv2

    orig_h, orig_w = image_np.shape[:2]
    scale = eval_size / max(orig_h, orig_w)
    if orig_h >= orig_w:
        resized_h = eval_size
        resized_w = int(round(orig_w * scale))
    else:
        resized_w = eval_size
        resized_h = int(round(orig_h * scale))

    resized = cv2.resize(image_np, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    pad_top = (eval_size - resized_h) // 2
    pad_bottom = eval_size - resized_h - pad_top
    pad_left = (eval_size - resized_w) // 2
    pad_right = eval_size - resized_w - pad_left

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    x = torch.from_numpy(padded).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    x = ((x - mean) / std).unsqueeze(0)

    model.eval()
    with torch.inference_mode():
        logits = model(x).float()
        if logits.shape[-2:] != (eval_size, eval_size):
            logits = F.interpolate(
                logits, size=(eval_size, eval_size), mode="bilinear", align_corners=False
            )
        unpadded = logits[
            :, :, pad_top : eval_size - pad_bottom, pad_left : eval_size - pad_right
        ]
        if unpadded.shape[-2:] != (orig_h, orig_w):
            unpadded = F.interpolate(
                unpadded, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
        probs = F.softmax(unpadded, dim=1).squeeze(0).numpy().astype(np.float32)
    return probs


@pytest.mark.parametrize("hw", [(121, 199), (300, 150)])
def test_predict_probs_matches_pure_torch_reference(hw: tuple[int, int]) -> None:
    torch.manual_seed(42)
    model = _TinyQuarterResModel()
    rng = np.random.default_rng(7)
    image_np = rng.integers(0, 256, size=(hw[0], hw[1], 3), dtype=np.uint8)

    got = predict_probs(model, image_np, eval_size=128, device="cpu", use_fp16=False, use_tta=False)
    ref = _reference_predict_probs_pure_torch(model, image_np, eval_size=128)

    assert got.shape == (NUM_CLASSES, hw[0], hw[1])
    assert got.dtype == np.float32
    max_diff = float(np.max(np.abs(got - ref)))
    assert max_diff < 1e-5

    # Verify TTA equals manual average of original and flipped passes
    got_tta = predict_probs(
        model, image_np, eval_size=128, device="cpu", use_fp16=False, use_tta=True
    )
    ref_flip = _reference_predict_probs_pure_torch(
        model, np.ascontiguousarray(image_np[:, ::-1, :]), eval_size=128
    )
    ref_tta = 0.5 * (ref + ref_flip[:, :, ::-1])
    assert float(np.max(np.abs(got_tta - ref_tta))) < 1e-5


def test_run_eval_raw_and_post_outputs(tmp_path) -> None:
    from seg_core.evaluate import run_eval
    from tests.fixtures.make_synthetic_voc import make_synthetic_voc

    voc_root, _ = make_synthetic_voc(
        tmp_path / "voc", num_voc_train=4, num_voc_val=3, num_sbd_extra=2
    )
    val_ids = (voc_root / "ImageSets" / "Segmentation" / "val.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    items = [
        {
            "id": img_id,
            "image": str(voc_root / "JPEGImages" / f"{img_id}.jpg"),
            "mask": str(voc_root / "SegmentationClass" / f"{img_id}.png"),
        }
        for img_id in val_ids
    ]

    torch.manual_seed(42)
    model = _TinyQuarterResModel()
    masks_dir = tmp_path / "eval_masks"
    res = run_eval(
        model=model,
        items=items,
        eval_size=128,
        device="cpu",
        fp16=False,
        use_tta=True,
        postprocess_cfg={"use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1},
        save_masks_dir=masks_dir,
    )

    assert res["per_image_cm_raw"] is not None
    assert res["per_image_cm_post"] is not None
    assert res["per_image_cm_raw"].shape == (len(items), NUM_CLASSES, NUM_CLASSES)
    assert res["per_image_cm_post"].shape == (len(items), NUM_CLASSES, NUM_CLASSES)
    for item in items:
        assert (masks_dir / "masks_raw" / f"{item['id']}.png").exists()
        assert (masks_dir / "masks_post" / f"{item['id']}.png").exists()
