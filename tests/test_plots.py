"""Tests for plot.py (P3B.4, P3B.5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import plot as plot_cli
from scripts.prepare_data import prepare_data
from seg_core.constants import IGNORE_INDEX, NUM_CLASSES, VOC_PALETTE_FLAT
from seg_core.dataset import load_voc_mask
from seg_core.metrics import compute_confusion_matrix
from seg_core.runs_io import run_dir_for
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def _save_mask(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8), mode="P")
    im.putpalette(VOC_PALETTE_FLAT)
    im.save(path)


def _populate_eval_for_plots(
    run_id: str,
    val_items: list[dict[str, str]],
    data_dir: Path,
    art_dir: Path,
    error_fraction_offset: float,
    include_post: bool = True,
) -> None:
    eval_dir = run_dir_for(run_id, art_dir) / "eval_val"
    cms_raw: list[np.ndarray] = []
    cms_post: list[np.ndarray] = []

    for idx, item in enumerate(val_items):
        item_id = item["id"]
        gt = load_voc_mask(data_dir / item["mask"])
        pred_raw = gt.copy()
        pred_raw[gt == IGNORE_INDEX] = 0

        # Create varying error patterns across images so top-k failures & confusions are non-trivial
        h, _ = gt.shape
        frac = min(0.9, max(0.05, error_fraction_offset + 0.1 * (idx % 4)))
        rows_err = int(h * frac)
        if rows_err > 0:
            pred_raw[:rows_err, :] = (idx + 1) % NUM_CLASSES

        cms_raw.append(compute_confusion_matrix(pred_raw, gt))
        _save_mask(pred_raw, eval_dir / "masks_raw" / f"{item_id}.png")

        if include_post:
            pred_post = pred_raw.copy()
            if rows_err > 2:
                pred_post[:2, :] = np.where(gt[:2, :] != IGNORE_INDEX, gt[:2, :], 0)
            cms_post.append(compute_confusion_matrix(pred_post, gt))
            _save_mask(pred_post, eval_dir / "masks_post" / f"{item_id}.png")

    eval_dir.mkdir(parents=True, exist_ok=True)
    np.save(eval_dir / "per_image_cm_raw.npy", np.stack(cms_raw, axis=0).astype(np.int64))
    if include_post:
        np.save(eval_dir / "per_image_cm_post.npy", np.stack(cms_post, axis=0).astype(np.int64))


def test_plot_generates_4_pngs_and_top6_failures_json(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=10,
        num_voc_val=8,
        num_sbd_extra=4,
        num_voc_without_255=2,
        seed=42,
    )
    data_dir = tmp_path / "data"
    prep = prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, dev_size=4, seed=42)
    val_items = prep["splits"]["val"]

    art_dir = tmp_path / "artifacts"
    _populate_eval_for_plots("bm_unet_r34_s1", val_items, data_dir, art_dir, 0.35, True)
    _populate_eval_for_plots("bm_deeplabv3p_r50_s1", val_items, data_dir, art_dir, 0.25, True)
    _populate_eval_for_plots("bm_segformer_b2_s1", val_items, data_dir, art_dir, 0.15, True)

    out_dir = tmp_path / "plots_post"
    rc = plot_cli.main(
        [
            "--dpi",
            "72",
            "--branch",
            "auto",
            "--eval-split",
            "val",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    expected_pngs = [
        "fig1_qualitative_grid.png",
        "fig2_per_class_iou.png",
        "fig3_confusion_matrix.png",
        "fig4_top6_failures.png",
    ]
    for name in expected_pngs:
        p = out_dir / name
        assert p.exists(), f"Missing plot {p}"
        assert p.stat().st_size > 0, f"Empty plot {p}"

    top6_path = out_dir / "top6_failures.json"
    assert top6_path.exists()
    top6 = json.loads(top6_path.read_text(encoding="utf-8"))
    assert top6["branch"] == "post"
    assert top6["split"] == "val"
    assert top6["run_id"] == "bm_segformer_b2_s1"
    assert len(top6["failures"]) == 6

    mious = [entry["miou"] for entry in top6["failures"] if entry["miou"] is not None]
    assert mious == sorted(mious)


def test_plot_branch_auto_falls_back_to_raw_and_post_requires_masks(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=10,
        num_voc_val=4,
        num_sbd_extra=4,
        num_voc_without_255=2,
        seed=43,
    )
    data_dir = tmp_path / "data"
    prep = prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, dev_size=4, seed=42)
    val_items = prep["splits"]["val"]

    art_dir = tmp_path / "artifacts"
    _populate_eval_for_plots("bm_unet_r34_s1", val_items, data_dir, art_dir, 0.35, False)
    _populate_eval_for_plots("bm_deeplabv3p_r50_s1", val_items, data_dir, art_dir, 0.25, False)
    _populate_eval_for_plots("bm_segformer_b2_s1", val_items, data_dir, art_dir, 0.15, False)

    assert plot_cli.resolve_branch("auto", "val", art_dir) == "raw"
    with pytest.raises(FileNotFoundError):
        plot_cli.resolve_branch("post", "val", art_dir)

    out_dir = tmp_path / "plots_raw"
    res = plot_cli.generate_all_plots(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        out_dir=out_dir,
        eval_split="val",
        branch="auto",
        dpi=72,
    )
    assert res["branch"] == "raw"
    top6 = json.loads((out_dir / "top6_failures.json").read_text(encoding="utf-8"))
    assert top6["branch"] == "raw"
    assert len(top6["failures"]) == 4
