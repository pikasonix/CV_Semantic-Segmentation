"""Integration & unit tests for Phase 4A Gradio v3 demo (seg_core/demo_utils.py & app.py)."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import gradio as gr
import huggingface_hub
import numpy as np
import pytest
import torch
from PIL import Image

import app
from seg_core.constants import IGNORE_INDEX, NUM_CLASSES, VOC_PALETTE_FLAT
from seg_core.demo_utils import (
    VOID_RGB,
    compute_area_legend,
    preprocess_user_image,
    render_background_removal,
    render_disagreement_map,
    render_gt_and_error_map,
    render_overlay,
)
from seg_core.models import build_model


def _save_dummy_checkpoints(bundle_dir: Path, keys: tuple[str, ...]) -> None:
    ckpt_root = bundle_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    for idx, key in enumerate(keys):
        torch.manual_seed(100 + idx)
        model_name = "segformer_b2" if key.startswith("segformer_b2") else key
        model = build_model(
            model_name=model_name,
            num_classes=NUM_CLASSES,
            init="random",
            configs_dir=Path("configs"),
        )
        out_dir = ckpt_root / key
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_dir / "best.pt")


def _make_sample_pair(
    bundle_dir: Path,
    sample_id: str,
    width: int = 180,
    height: int = 120,
) -> tuple[Path, Path]:
    img_dir = bundle_dir / "samples" / "images"
    msk_dir = bundle_dir / "samples" / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    img_path = img_dir / f"{sample_id}.jpg"
    Image.fromarray(rgb, mode="RGB").save(img_path, format="JPEG", quality=95)

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[20:90, 30:130] = 15  # person
    mask[18:22, 28:132] = IGNORE_INDEX  # void border
    mask_pil = Image.fromarray(mask, mode="P")
    mask_pil.putpalette(VOC_PALETTE_FLAT)
    mask_path = msk_dir / f"{sample_id}.png"
    mask_pil.save(mask_path)
    return img_path, mask_path


def _make_exif_rotated_jpeg(path: Path, raw_w: int = 1600, raw_h: int = 800) -> Path:
    """Create a wide RGB JPEG with EXIF Orientation=6 (90° CW -> portrait 800x1600)."""
    arr = np.zeros((raw_h, raw_w, 3), dtype=np.uint8)
    # Left half red, right half blue; after 90 deg CW (Orientation=6), top=red, bottom=blue
    arr[:, : raw_w // 2] = [220, 30, 30]
    arr[:, raw_w // 2 :] = [30, 30, 220]
    pil = Image.fromarray(arr, mode="RGB")
    exif = pil.getexif()
    exif[274] = 6  # Orientation: Rotate 270 CW / 90 CW display
    pil.save(path, format="JPEG", exif=exif.tobytes(), quality=95)
    return path


def test_app_import_has_no_module_side_effects() -> None:
    """Importing app.py outside ZeroGPU must not preload models at module level."""
    assert app.is_zerogpu_env() is False
    assert not hasattr(app, "demo")


def test_create_demo_and_optional_b2_variants(tmp_path: Path) -> None:
    _save_dummy_checkpoints(tmp_path, ("unet_r34", "deeplabv3plus_r50", "segformer_b0"))
    demo = app.create_demo(tmp_path)
    assert isinstance(demo, gr.Blocks)

    svc_base = app.DemoService(tmp_path)
    base_keys = {s.key for s in svc_base.available_specs}
    assert "segformer_b2" in base_keys
    assert "segformer_b2_best_recipe" not in base_keys
    assert "segformer_b2_ft2" not in base_keys

    # Adding optional B2 checkpoints exposes extra labeled options without overwriting segformer_b2
    _save_dummy_checkpoints(tmp_path, ("segformer_b2_best_recipe", "segformer_b2_ft2"))
    svc_extra = app.DemoService(tmp_path)
    extra_keys = [s.key for s in svc_extra.available_specs]
    assert "segformer_b2" in extra_keys
    assert "segformer_b2_best_recipe" in extra_keys
    assert "segformer_b2_ft2" in extra_keys


def test_demo_utils_preprocessing_and_renders(tmp_path: Path) -> None:
    exif_jpg = _make_exif_rotated_jpeg(tmp_path / "exif_wide.jpg", raw_w=1600, raw_h=800)
    with Image.open(exif_jpg) as raw_pil:
        rgb_np, was_resized, orig_size, new_size = preprocess_user_image(raw_pil, max_side=1280)

    # Orientation=6 transposes (1600x800) -> (800x1600), then downscales to (640x1280)
    assert orig_size == (800, 1600)
    assert new_size == (640, 1280)
    assert max(new_size) <= 1280
    assert was_resized is True
    assert rgb_np.shape == (1280, 640, 3)
    # Top should be reddish, bottom should be bluish after Orientation=6 rotation
    assert rgb_np[50, 320, 0] > 180 and rgb_np[50, 320, 2] < 80
    assert rgb_np[-50, 320, 2] > 180 and rgb_np[-50, 320, 0] < 80

    # Soft alpha RGBA & hard cutout
    pred = np.zeros((16, 16), dtype=np.uint8)
    pred[4:12, 4:12] = 15
    probs = np.zeros((NUM_CLASSES, 16, 16), dtype=np.float32)
    probs[0] = 0.8
    probs[15] = 0.2
    probs[15, 4:12, 4:12] = 0.75
    probs[0, 4:12, 4:12] = 0.25
    img_small = np.full((16, 16, 3), 200, dtype=np.uint8)

    cut_hard = render_background_removal(img_small, pred, probs, "person", soft_alpha=False)
    assert cut_hard.shape == (16, 16, 4) and cut_hard.dtype == np.uint8
    assert cut_hard[0, 0, 3] == 0 and cut_hard[8, 8, 3] == 255

    cut_soft = render_background_removal(img_small, pred, probs, "person", soft_alpha=True)
    assert cut_soft.shape == (16, 16, 4) and cut_soft.dtype == np.uint8
    assert 40 <= cut_soft[0, 0, 3] <= 60
    assert 180 <= cut_soft[8, 8, 3] <= 200

    overlay = render_overlay(img_small, pred, alpha=0.5)
    assert overlay.shape == img_small.shape and overlay.dtype == np.uint8
    assert not np.array_equal(overlay, img_small)

    legend = compute_area_legend(pred)
    assert abs(sum(item["area_pct"] for item in legend) - 100.0) < 1e-5

    gt = pred.copy()
    gt[0, :4] = IGNORE_INDEX
    gt_rgb, err_rgb, miou = render_gt_and_error_map(gt, pred)
    assert np.array_equal(gt_rgb[0, 0], VOID_RGB)
    assert np.array_equal(err_rgb[0, 0], VOID_RGB)
    assert miou == pytest.approx(1.0)

    pred_b = np.zeros_like(pred)
    dis = render_disagreement_map(pred, pred_b)
    assert dis.shape == (16, 16, 3)
    assert not np.array_equal(dis[8, 8], dis[0, 0])


def test_tab1_and_tab2_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Tab 1 (user EXIF > 1280px & sample GT) and Tab 2 (3 models) with zero network."""
    _save_dummy_checkpoints(tmp_path, ("unet_r34", "deeplabv3plus_r50", "segformer_b0"))
    img_path, mask_path = _make_sample_pair(tmp_path, "2007_000001", width=180, height=120)

    # Also provide top6_failures.json pointing to the same sample as a failure entry
    failures_payload = {
        "run_id": "bm_segformer_b2_s1",
        "split": "val",
        "branch": "post",
        "n_total_images": 1,
        "failures": [
            {
                "rank": 1,
                "id": "2007_000001",
                "miou": 0.15,
                "image": str(img_path),
                "mask": str(mask_path),
                "pred_mask": "",
            }
        ],
    }
    (tmp_path / "top6_failures.json").write_text(
        json.dumps(failures_payload), encoding="utf-8"
    )
    (tmp_path / "locked_postprocess.json").write_text(
        json.dumps({"use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1}),
        encoding="utf-8",
    )

    # Guard against any network / HF Hub download while HF_HUB_OFFLINE=1
    monkeypatch.setenv("HF_RELEASE_REPO_ID", "dummy-org/dummy-release")

    def _forbid_download(*_args, **_kwargs):
        raise AssertionError("hf_hub_download must not be called when HF_HUB_OFFLINE=1")

    def _forbid_socket(*_args, **_kwargs):
        raise AssertionError("Network socket connection attempted in offline test")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _forbid_download)
    monkeypatch.setattr(socket, "create_connection", _forbid_socket)

    service = app.DemoService(tmp_path)
    assert len(service.samples) == 1

    # 1) Tab 1 with EXIF-rotated >1280px uploaded image
    exif_jpg = _make_exif_rotated_jpeg(tmp_path / "user_upload.jpg", raw_w=1600, raw_h=800)
    out_user = service.run_tab1(
        uploaded_image=str(exif_jpg),
        sample_label=None,
        model_key="segformer_b0",
        alpha=0.5,
        use_tta=True,
        use_cc_filter=True,
        min_area_pct=0.1,
        show_raw_vs_post=True,
        target_class="person",
        soft_alpha=False,
        speed_mode=False,
    )
    assert out_user["overlay"].shape == (1280, 640, 3)
    assert out_user["cutout"].shape == (1280, 640, 4)
    assert out_user["mask_before"].shape == (1280, 640, 3)
    assert out_user["mask_after"].shape == (1280, 640, 3)
    assert out_user["gt_img"] is None
    assert out_user["error_img"] is None
    assert app.NO_BENCHMARK_TEXT in out_user["stats_md"]

    # 2) Tab 1 with sample image (is_sample=True -> exact original 120x180 size & GT Error Map)
    sample_label = service.samples[0]["label"]
    out_sample = service.run_tab1(
        uploaded_image=None,
        sample_label=sample_label,
        model_key="unet_r34",
        alpha=0.5,
        use_tta=False,
        use_cc_filter=True,
        min_area_pct=0.1,
        show_raw_vs_post=True,
        target_class="all_foreground",
        soft_alpha=True,
        speed_mode=True,
    )
    assert out_sample["overlay"].shape == (120, 180, 3)
    assert out_sample["gt_img"].shape == (120, 180, 3)
    assert out_sample["error_img"].shape == (120, 180, 3)
    assert "IoU ảnh mẫu" in out_sample["iou_md"]

    # 3) Tab 2 sequential comparison across 3 models + disagreement map
    out_tab2 = service.run_tab2(
        uploaded_image=None,
        sample_label=sample_label,
        selected_models=["unet_r34", "deeplabv3plus_r50", "segformer_b0"],
        alpha=0.5,
        use_tta=True,
        use_cc_filter=True,
        min_area_pct=0.1,
        disagree_a="unet_r34",
        disagree_b="segformer_b0",
    )
    assert len(out_tab2["gallery"]) == 3
    assert len(out_tab2["table"]) == 3
    assert out_tab2["disagree_img"].shape == (120, 180, 3)
    assert "Bản đồ bất đồng" in out_tab2["disagree_md"]

    # 4) Verify missing model checkpoint fails offline without calling network
    with pytest.raises(FileNotFoundError):
        service.get_model("segformer_b2")

    # 5) Verify benchmark.json lookup renders VOC val mIoU +/- CI 95%
    bench_payload = {
        "main_table": [
            {
                "row_id": "segformer_b0",
                "model_name": "segformer_b0",
                "raw": {"miou_mean": 0.72, "ci95_low": 0.70, "ci95_high": 0.74},
                "post": {"miou_mean": 0.745, "ci95_low": 0.725, "ci95_high": 0.765},
            }
        ],
        "extra_rows": [],
    }
    (tmp_path / "benchmark.json").write_text(json.dumps(bench_payload), encoding="utf-8")
    loaded_bench = app.load_benchmark_data(tmp_path)
    line = app._lookup_benchmark_line(loaded_bench, app.ALL_MODEL_SPECS["segformer_b0"])
    assert "74.50%" in line and "CI 95%" in line
