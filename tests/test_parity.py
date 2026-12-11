"""Offline tests for Phase 4B: parity_test.py and export_release_bundle.py (P4B.4)."""

from __future__ import annotations

import json
import shutil
import socket
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import torch
from PIL import Image

import app
from scripts.export_release_bundle import main as export_main
from scripts.parity_test import main as parity_main
from scripts.parity_test import run_parity_test
from seg_core.checkpoint import save_best_checkpoint
from seg_core.constants import IGNORE_INDEX, NUM_CLASSES, VOC_PALETTE_FLAT
from seg_core.models import build_model
from seg_core.runs_io import run_dir_for, write_state
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def _build_relative_dev_dataset(base_dir: Path, n_images: int = 20) -> Path:
    """Create 20 non-square synthetic VOC dev images with relative splits.json paths."""
    voc_root, _ = make_synthetic_voc(
        base_dir / "raw_voc",
        num_voc_train=max(24, n_images + 4),
        num_voc_val=4,
        num_sbd_extra=4,
        num_voc_without_255=2,
        seed=42,
    )
    data_dir = base_dir / "parity_dev_20"
    img_out = data_dir / "images"
    msk_out = data_dir / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    train_ids = (
        (voc_root / "ImageSets" / "Segmentation" / "train.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )[:n_images]

    dev_items: list[dict[str, str]] = []
    for img_id in train_ids:
        src_img = voc_root / "JPEGImages" / f"{img_id}.jpg"
        src_msk = voc_root / "SegmentationClass" / f"{img_id}.png"
        dst_img = img_out / f"{img_id}.jpg"
        dst_msk = msk_out / f"{img_id}.png"
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_msk, dst_msk)
        dev_items.append(
            {
                "id": img_id,
                "image": f"images/{img_id}.jpg",
                "mask": f"masks/{img_id}.png",
            }
        )

    (data_dir / "splits.json").write_text(
        json.dumps({"dev": dev_items}, indent=2) + "\n",
        encoding="utf-8",
    )
    return data_dir


def _create_perturbed_dummy_checkpoint(
    model_name: str,
    run_id: str,
    art_dir: Path,
    seed: int,
) -> Path:
    """Build seeded model and perturb classifier weights/biases to predict >= 3 classes."""
    torch.manual_seed(seed)
    model = build_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        init="random",
        configs_dir=Path("configs"),
    )
    with torch.no_grad():
        if model_name.startswith("segformer"):
            head = model.decode_head.classifier
        else:
            head = model.segmentation_head[0]
        # Amplify spatial feature sensitivity and balance logits across several classes
        head.weight.mul_(4.0)
        if head.bias is not None:
            head.bias.zero_()
            for cls_idx in range(1, 8):
                head.bias[cls_idx] = 0.05 * cls_idx

    ckpt_path = run_dir_for(run_id, art_dir) / "best.pt"
    save_best_checkpoint(model, ckpt_path)
    return ckpt_path


def test_parity_eval_vs_demo_cpu_fp32(tmp_path: Path) -> None:
    """Verify 100% pixel agreement & exact confusion matrix equality on 20 synthetic images."""
    data_dir = _build_relative_dev_dataset(tmp_path, n_images=20)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    (art_dir / "locked_postprocess.json").write_text(
        json.dumps({"use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1}),
        encoding="utf-8",
    )

    _create_perturbed_dummy_checkpoint("unet_r34", "bm_unet_r34_s1", art_dir, seed=101)
    _create_perturbed_dummy_checkpoint("segformer_b0", "bm_segformer_b0_s1", art_dir, seed=202)

    rc = parity_main(
        [
            "--split",
            "dev",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--configs-dir",
            "configs",
            "--runs-path",
            "runs.json",
            "--target-env",
            "local_cpu",
            "--models",
            "unet_r34",
            "segformer_b0",
            "--device",
            "cpu",
            "--n-images",
            "20",
            "--eval-size",
            "128",
        ]
    )
    assert rc == 0

    report_path = art_dir / "parity_report_local_cpu.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["target_env"] == "local_cpu"
    assert report["torch_version"] == torch.__version__
    assert report["gpu_name"] == "cpu"
    assert report["device"] == "cpu"
    assert report["precision"] == "fp32"
    assert report["split"] == "dev"
    assert report["n_images"] == 20
    assert report["all_passed"] is True

    for model_key in ("unet_r34", "segformer_b0"):
        entry = report["models"][model_key]
        assert len(entry["unique_pred_classes_eval"]) >= 3
        assert len(entry["unique_pred_classes_demo"]) >= 3
        assert entry["pixel_agreement_pct"] == 100.0
        assert entry["cm_exact_equal"] is True
        assert entry["cm_max_abs_diff"] == 0
        assert entry["delta_miou_pp"] == pytest.approx(0.0)
        assert entry["passed"] is True


def test_parity_rejects_val_split(tmp_path: Path) -> None:
    """Passing --split val must raise ValueError immediately to protect VOC val lock (D8)."""
    with pytest.raises(ValueError, match="dev"):
        run_parity_test(split="val", data_dir=tmp_path, artifacts_dir=tmp_path)

    with pytest.raises(ValueError, match="dev"):
        parity_main(
            ["--split", "val", "--data-dir", str(tmp_path), "--artifacts-dir", str(tmp_path)]
        )


def test_export_release_bundle_and_create_demo_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clean bundle export (no last/sync traps), static Space HTML, and offline demo."""
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Completed runs + multi-seed selection + trap files (last.pt / *sync*)
    for model_name, rid, seed, val_miou in (
        ("unet_r34", "bm_unet_r34_s1", 11, 0.72),
        ("segformer_b0", "bm_segformer_b0_s1", 22, 0.74),
        ("segformer_b2", "bm_segformer_b2_s1", 33, 0.80),
        ("segformer_b2", "bm_segformer_b2_s2", 44, 0.82),
    ):
        _create_perturbed_dummy_checkpoint(model_name, rid, art_dir, seed=seed)
        rdir = run_dir_for(rid, art_dir)
        write_state(rid, {"status": "done", "best_dev_miou": val_miou}, artifacts_dir=art_dir)
        (rdir / "eval_val").mkdir(parents=True, exist_ok=True)
        (rdir / "eval_val" / "summary.json").write_text(
            json.dumps({"post": {"miou": val_miou}}),
            encoding="utf-8",
        )
        # Trap files that must NEVER enter release_bundle
        (rdir / "last.pt").write_bytes(b"trap_last")
        (rdir / "last_sync.pt").write_bytes(b"trap_last_sync")
        (rdir / "best_sync.pt").write_bytes(b"trap_best_sync")
        (rdir / "state_sync.json").write_text("{}", encoding="utf-8")

    # Skipped run with trap files must not be exported
    skipped_dir = run_dir_for("bm_segformer_b2_best_recipe", art_dir)
    skipped_dir.mkdir(parents=True, exist_ok=True)
    write_state("bm_segformer_b2_best_recipe", {"status": "skipped"}, artifacts_dir=art_dir)
    (skipped_dir / "last.pt").write_bytes(b"trap_skipped_last")

    # 2. benchmark.json + locked_postprocess.json + 4 dummy plot PNGs
    benchmark_payload = {
        "meta": {"eval_split": "val", "n_images": 1449},
        "main_table": [
            {
                "row_id": "unet_r34",
                "label": "U-Net (ResNet-34)",
                "model_name": "unet_r34",
                "run_ids": ["bm_unet_r34_s1"],
                "raw": {"miou_mean": 0.71},
                "post": {
                    "miou_mean": 0.72,
                    "ci95_low": 0.70,
                    "ci95_high": 0.74,
                    "mdice": 0.81,
                    "pa": 0.93,
                },
                "speed": {"params_m": 24.4, "fp16": {"latency_ms": 12.3}},
            },
            {
                "row_id": "segformer_b0",
                "label": "SegFormer-B0",
                "model_name": "segformer_b0",
                "run_ids": ["bm_segformer_b0_s1"],
                "raw": {"miou_mean": 0.73},
                "post": {
                    "miou_mean": 0.74,
                    "ci95_low": 0.72,
                    "ci95_high": 0.76,
                    "mdice": 0.83,
                    "pa": 0.94,
                },
                "speed": {"params_m": 3.7, "fp16": {"latency_ms": 8.5}},
            },
        ],
        "extra_rows": [],
    }
    (art_dir / "benchmark.json").write_text(json.dumps(benchmark_payload), encoding="utf-8")
    (art_dir / "locked_postprocess.json").write_text(
        json.dumps({"use_tta": True, "use_cc_filter": True, "min_area_pct": 0.5}),
        encoding="utf-8",
    )

    plots_dir = art_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "fig1_qualitative_grid.png",
        "fig2_per_class_iou.png",
        "fig3_confusion_matrix.png",
        "fig4_top6_failures.png",
    ):
        Image.new("RGB", (64, 48), color=(30, 80, 150)).save(plots_dir / fname)

    # 3. 6 dummy sample images + GT masks + manifest.json
    samples_dir = tmp_path / "samples_src"
    samples_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, str]] = []
    rng = np.random.default_rng(7)
    for idx in range(6):
        sid = f"2008_0000{idx + 1:02d}"
        rgb = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(samples_dir / f"{sid}.jpg")
        msk = np.zeros((96, 128), dtype=np.uint8)
        msk[20:70, 30:100] = (idx % 5) + 1
        msk[0:4, :] = IGNORE_INDEX
        msk_pil = Image.fromarray(msk, mode="P")
        msk_pil.putpalette(VOC_PALETTE_FLAT)
        msk_pil.save(samples_dir / f"{sid}.png")
        manifest_entries.append(
            {
                "id": sid,
                "category": "failure" if idx >= 4 else "typical",
                "image": f"{sid}.jpg",
                "mask": f"{sid}.png",
            }
        )
    (samples_dir / "manifest.json").write_text(
        json.dumps(manifest_entries, indent=2),
        encoding="utf-8",
    )

    bundle_dir = tmp_path / "release_bundle"
    static_dir = tmp_path / "static_space"
    rc = export_main(
        [
            "--artifacts-dir",
            str(art_dir),
            "--out-dir",
            str(bundle_dir),
            "--static-dir",
            str(static_dir),
            "--samples-dir",
            str(samples_dir),
            "--plots-dir",
            str(plots_dir),
            "--runs-path",
            "runs.json",
            "--video-url",
            "https://example.com/backup_demo.mp4",
        ]
    )
    assert rc == 0

    # Assert forbidden files do not exist anywhere in release_bundle
    all_bundle_paths = list(bundle_dir.rglob("*"))
    assert not any(
        p.is_file()
        and (
            (p.name.startswith("last") and p.name.endswith(".pt"))
            or ("sync" in p.name.lower() and not p.name.endswith(".py"))
            or p.name.endswith(".tmp")
            or p.name.endswith(".pyc")
        )
        for p in all_bundle_paths
    )
    assert not any(p.is_dir() and p.name == "__pycache__" for p in all_bundle_paths)

    # Assert required files and structure
    for rel in (
        "app.py",
        "seg_core/evaluate.py",
        "configs/models.yaml",
        "benchmark.json",
        "locked_postprocess.json",
        "requirements.txt",
        "requirements-zerogpu.txt",
        "release_manifest.json",
        "checkpoints/unet_r34/best.pt",
        "checkpoints/segformer_b0/best.pt",
        "checkpoints/segformer_b2/best.pt",
        "samples/manifest.json",
        "samples/samples.json",
    ):
        assert (bundle_dir / rel).exists(), f"Missing {rel} in release_bundle"

    manifest = json.loads((bundle_dir / "release_manifest.json").read_text(encoding="utf-8"))
    assert manifest["exported_models"]["segformer_b2"]["chosen_run_id"] == "bm_segformer_b2_s2"
    assert manifest["n_sample_images"] == 6

    # Assert static_space/index.html & 4 plot assets
    index_path = static_dir / "index.html"
    assert index_path.is_file()
    html_text = index_path.read_text(encoding="utf-8")
    assert "U-Net (ResNet-34)" in html_text
    assert "74.00%" in html_text
    assert "https://example.com/backup_demo.mp4" in html_text
    for fname in (
        "fig1_qualitative_grid.png",
        "fig2_per_class_iou.png",
        "fig3_confusion_matrix.png",
        "fig4_top6_failures.png",
    ):
        assert (static_dir / "assets" / fname).is_file()
        assert f"assets/{fname}" in html_text

    # Verify create_demo(bundle_dir) initializes cleanly completely offline (HF_HUB_OFFLINE=1)
    def _forbid_socket(*_args, **_kwargs):
        raise AssertionError("Network socket connection attempted in offline bundle test")

    monkeypatch.setattr(socket, "create_connection", _forbid_socket)
    demo = app.create_demo(bundle_dir=bundle_dir, configs_dir=bundle_dir / "configs")
    assert isinstance(demo, gr.Blocks)

    service = app.DemoService(bundle_dir=bundle_dir, configs_dir=bundle_dir / "configs")
    assert len(service.samples) == 6
    out = service.run_tab1(
        uploaded_image=None,
        sample_label=service.samples[0]["label"],
        model_key="segformer_b0",
        alpha=0.5,
        use_tta=True,
        use_cc_filter=True,
        min_area_pct=0.5,
        show_raw_vs_post=True,
        target_class="all_foreground",
        soft_alpha=False,
        speed_mode=False,
    )
    assert out["overlay"].shape == (96, 128, 3)
    assert out["gt_img"].shape == (96, 128, 3)
