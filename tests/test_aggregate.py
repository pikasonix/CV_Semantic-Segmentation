"""Tests for eval.py --aggregate-benchmark (P3B.2, P3B.5)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import eval as eval_cli
from scripts.prepare_data import prepare_data
from seg_core.constants import IGNORE_INDEX, NUM_CLASSES, VOC_PALETTE_FLAT
from seg_core.dataset import load_voc_mask
from seg_core.metrics import compute_confusion_matrix
from seg_core.runs_io import run_dir_for, write_state
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def _save_mask(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8), mode="P")
    im.putpalette(VOC_PALETTE_FLAT)
    im.save(path)


def _write_fake_eval(
    run_id: str,
    split: str,
    items: list[dict[str, str]],
    data_dir: Path,
    art_dir: Path,
    correct_ratio: float,
    with_post: bool = True,
) -> None:
    eval_dir = run_dir_for(run_id, art_dir) / f"eval_{split}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    cms_raw: list[np.ndarray] = []
    cms_post: list[np.ndarray] = []

    for item in items:
        item_id = item["id"]
        gt = load_voc_mask(data_dir / item["mask"])
        pred_raw = gt.copy()
        pred_raw[gt == IGNORE_INDEX] = 0

        # Deterministically flip a fraction of valid pixels to background (0)
        h, w = gt.shape
        cutoff = int(h * (1.0 - correct_ratio))
        if cutoff > 0:
            pred_raw[:cutoff, :] = 0

        cms_raw.append(compute_confusion_matrix(pred_raw, gt))
        _save_mask(pred_raw, eval_dir / "masks_raw" / f"{item_id}.png")

        if with_post:
            pred_post = gt.copy()
            pred_post[gt == IGNORE_INDEX] = 0
            cutoff_post = max(0, cutoff - 2)
            if cutoff_post > 0:
                pred_post[:cutoff_post, :] = 0
            cms_post.append(compute_confusion_matrix(pred_post, gt))
            _save_mask(pred_post, eval_dir / "masks_post" / f"{item_id}.png")

    np.save(eval_dir / "per_image_cm_raw.npy", np.stack(cms_raw, axis=0).astype(np.int64))
    if with_post:
        np.save(eval_dir / "per_image_cm_post.npy", np.stack(cms_post, axis=0).astype(np.int64))


def test_aggregate_benchmark_schema_trimap_and_seed_std_rules(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=12,
        num_voc_val=4,
        num_sbd_extra=4,
        num_voc_without_255=2,
        seed=42,
    )
    data_dir = tmp_path / "data"
    prep = prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, dev_size=4, seed=42)
    val_items = prep["splits"]["val"]
    dev_items = prep["splits"]["dev"]

    runs_copy = tmp_path / "runs.json"
    shutil.copy2("runs.json", runs_copy)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # Populate synthetic speed_benchmark.json
    (art_dir / "speed_benchmark.json").write_text(
        json.dumps(
            {
                "models": {
                    "segformer_b2": {
                        "params": 27000000,
                        "gflops": 45.0,
                        "gflops_note": "FlopCounterMode FLOPs (~2x GMACs)",
                        "latency_ms": 12.5,
                        "fps": 80.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    # Main table runs (val)
    ratios = {
        "bm_unet_r34_s1": 0.55,
        "bm_unet_r34_s2": 0.58,
        "bm_deeplabv3p_r50_s1": 0.70,
        "bm_deeplabv3p_r50_s2": 0.72,
        "bm_segformer_b0_s1": 0.65,
        "bm_segformer_b2_s1": 0.85,
        "bm_segformer_b2_s2": 0.88,
        # Extra rows
        "bm_unet_mit_b2_s1": 0.80,
        "bm_segformer_b2_best_recipe": 0.89,
        "ft2_segformer_b2_voc_mask": 0.91,
        "ft2_segformer_b2_aug_ctrl": 0.86,
    }
    for rid, r in ratios.items():
        _write_fake_eval(rid, "val", val_items, data_dir, art_dir, correct_ratio=r, with_post=True)
        write_state(rid, {"status": "done"}, artifacts_dir=art_dir)

    # 8 ablation B0 runs (dev)
    ab_ratios = {
        "ab_b0_base_s1": 0.60,
        "ab_b0_base_s2": 0.64,
        "ab_b0_base_s3": 0.68,
        "ab_b0_loss_ce": 0.55,
        "ab_b0_loss_focal_dice": 0.62,
        "ab_b0_aug_basic": 0.57,
        "ab_b0_res_256": 0.50,
        "ab_b0_res_384": 0.58,
    }
    for rid, r in ab_ratios.items():
        _write_fake_eval(rid, "dev", dev_items, data_dir, art_dir, correct_ratio=r, with_post=True)
        write_state(rid, {"status": "done"}, artifacts_dir=art_dir)

    rc = eval_cli.main(
        [
            "--aggregate-benchmark",
            "--eval-split",
            "val",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--runs-path",
            str(runs_copy),
            "--n-resamples",
            "100",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    bench_path = art_dir / "benchmark.json"
    assert bench_path.exists()
    assert not (art_dir / "benchmark.json.tmp").exists()
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    # Top-level schema
    for key in ("meta", "main_table", "extra_rows", "ablation_b0", "paired_ci_matrix"):
        assert key in bench
    assert "lib_versions" in bench["meta"]
    assert "created_at_utc" in bench["meta"]

    # main_table: 4 rows, n < 3 -> std is None, both raw & post have mdice/per_class_dice/pa/trimap
    assert len(bench["main_table"]) == 4
    for row in bench["main_table"]:
        assert set(row.keys()) >= {"row_id", "label", "run_ids", "raw", "post", "speed"}
        for branch_name in ("raw", "post"):
            b = row[branch_name]
            assert b is not None
            assert len(b["miou_per_seed"]) == len(row["run_ids"])
            assert b["std"] is None  # n <= 2 -> std must be null
            assert b["miou_mean"] is not None
            assert b["ci95_low"] <= b["ci95_high"]
            assert b["mdice"] is not None
            assert len(b["per_class_dice"]) == NUM_CLASSES
            assert len(b["per_class_iou"]) == NUM_CLASSES
            assert b["pa"] is not None
            assert set(b["trimap_miou"].keys()) == {"5", "10", "15"}
            for w_val in b["trimap_miou"].values():
                assert w_val is not None

    b2_row = next(r for r in bench["main_table"] if r["row_id"] == "segformer_b2")
    assert b2_row["speed"]["gflops"] == 45.0
    assert len(b2_row["raw"]["miou_per_seed"]) == 2

    # extra_rows: 4 rows including Best Recipe and ft2_* with parent_run_id
    assert len(bench["extra_rows"]) == 4
    ft2_row = next(r for r in bench["extra_rows"] if r["row_id"] == "ft2_segformer_b2_voc_mask")
    assert ft2_row["parent_run_id"] == "bm_segformer_b2_s1"

    # ablation_b0: 8 rows, n=3 -> ddof=1 std and range = max - min
    assert len(bench["ablation_b0"]) == 8
    base_mious = [
        r["raw"]["miou_mean"]
        for r in bench["ablation_b0"]
        if r["run_id"] in {"ab_b0_base_s1", "ab_b0_base_s2", "ab_b0_base_s3"}
    ]
    expected_std = float(np.std(base_mious, ddof=1))
    expected_range = float(max(base_mious) - min(base_mious))
    assert bench["ablation_b0_summary"]["std"] == pytest.approx(expected_std)
    assert bench["ablation_b0_summary"]["range"] == pytest.approx(expected_range)
    for r in bench["ablation_b0"]:
        assert r["std"] == pytest.approx(expected_std)
        assert r["range"] == pytest.approx(expected_range)
        assert r["delta"] is not None

    # paired_ci_matrix
    assert "unet_r34" in bench["paired_ci_matrix"]["raw"]
    assert "segformer_b2" in bench["paired_ci_matrix"]["post"]["unet_r34"]
