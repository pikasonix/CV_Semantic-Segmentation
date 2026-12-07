"""Tests for Phase 0 data integrity, D5 dev split, audit branching, and copy_to_temp."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.copy_to_temp import sync_to_temp
from scripts.prepare_data import load_palette_mask, prepare_data, verify_splits
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def test_prepare_data_run_both_branches(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=30,
        num_voc_val=8,
        num_sbd_extra=20,
        num_voc_without_255=5,
        aug_differs=True,
        seed=42,
    )
    out_dir = tmp_path / "prepared"
    res = prepare_data(voc_root, sbd_root, out_dir, seed=42, dev_size=21, strict_counts=False)

    splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
    audit = json.loads((out_dir / "data_audit_report.json").read_text(encoding="utf-8"))

    assert res["audit_report"] == audit
    assert audit["two_stage_finetune_decision"] == "run_both_branches"

    expected_keys = {
        "dev",
        "train_final",
        "val",
        "voc_train_964_voc_mask",
        "voc_train_964_aug_mask",
        "sbd_only_964",
    }
    assert set(splits.keys()) == expected_keys
    assert len(splits["dev"]) == 21
    assert len(splits["val"]) == 8

    dev_ids = {e["id"] for e in splits["dev"]}
    train_final_ids = {e["id"] for e in splits["train_final"]}
    val_ids = {e["id"] for e in splits["val"]}
    voc_rem_ids = {e["id"] for e in splits["voc_train_964_voc_mask"]}
    sbd_only_ids = {e["id"] for e in splits["sbd_only_964"]}

    # Disjointness & sbd_only_964 checks
    assert dev_ids.isdisjoint(train_final_ids)
    assert dev_ids.isdisjoint(val_ids)
    assert train_final_ids.isdisjoint(val_ids)
    assert sbd_only_ids.isdisjoint(voc_rem_ids)
    assert sbd_only_ids.isdisjoint(dev_ids)
    assert sbd_only_ids.issubset(train_final_ids)

    # Check txt files exist
    assert (out_dir / "dev.txt").read_text(encoding="utf-8").splitlines() == [
        e["id"] for e in splits["dev"]
    ]
    assert (out_dir / "train_final.txt").read_text(encoding="utf-8").splitlines() == [
        e["id"] for e in splits["train_final"]
    ]
    assert (out_dir / "val.txt").read_text(encoding="utf-8").splitlines() == [
        e["id"] for e in splits["val"]
    ]

    # D5: every dev mask has 255, palette index preserved, and all candidate classes present in dev
    dev_classes: set[int] = set()
    for entry in splits["dev"]:
        mask_path = out_dir / entry["mask"]
        mask = load_palette_mask(mask_path)
        assert mask.dtype == np.uint8
        assert np.any(mask == 255)
        dev_classes.update(int(v) for v in np.unique(mask) if v != 255)

    assert dev_classes == set(range(21))


def test_prepare_data_skip_or_switch_sbd_control(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=28,
        num_voc_val=6,
        num_sbd_extra=18,
        num_voc_without_255=4,
        aug_differs=False,
        seed=42,
    )
    out_dir = tmp_path / "prepared"
    prepare_data(voc_root, sbd_root, out_dir, seed=42, dev_size=21, strict_counts=False)

    audit = json.loads((out_dir / "data_audit_report.json").read_text(encoding="utf-8"))
    splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))

    assert audit["two_stage_finetune_decision"] == "skip_or_switch_sbd_control"
    assert audit["mean_pixel_diff_ratio"] == 0.0
    assert len(splits["sbd_only_964"]) > 0


def test_prepare_data_d5_insufficient_candidates_raises(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=15,
        num_voc_val=5,
        num_sbd_extra=10,
        num_voc_without_255=10,  # only 5 candidates have 255
        seed=42,
    )
    with pytest.raises(ValueError, match="Insufficient dev candidates"):
        prepare_data(voc_root, sbd_root, tmp_path / "out", seed=42, dev_size=10)


def test_verify_splits_negative_leakage_and_missing_void(tmp_path: Path) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=10,
        num_voc_val=4,
        num_sbd_extra=6,
        num_voc_without_255=0,
        seed=42,
    )
    trainaug = [f"2007_{i + 1:06d}" for i in range(10)]
    dev = trainaug[:4]
    train_final = trainaug[4:]
    val = [f"2007_{i + 1:06d}" for i in range(10, 14)]

    # 1. trainaug intersects val
    with pytest.raises(AssertionError, match="trainaug intersects val"):
        verify_splits(trainaug + [val[0]], dev, train_final, val, voc_root)

    # 2. dev intersects train_final
    with pytest.raises(AssertionError, match="dev intersects train_final"):
        verify_splits(trainaug, dev, [dev[0]] + train_final, val, voc_root)

    # 3. dev intersects val
    with pytest.raises(AssertionError, match="dev intersects val"):
        verify_splits(trainaug, dev + [val[0]], train_final, val, voc_root)

    # 4. dev mask missing 255
    bad_mask_path = voc_root / "SegmentationClass" / f"{dev[0]}.png"
    arr = np.zeros((64, 80), dtype=np.uint8)
    Image.fromarray(arr, mode="P").save(bad_mask_path)
    with pytest.raises(AssertionError, match="no void \\(255\\)"):
        verify_splits(trainaug, dev, train_final, val, voc_root)


def test_copy_to_temp_behavior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "kaggle_input"
    dst = tmp_path / "kaggle_temp" / "voc_sbd"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "sample.txt").write_text("hello", encoding="utf-8")

    # Dry run does not copy
    res_dry = sync_to_temp(src=src, dst=dst, force=True, dry_run=True)
    assert res_dry["dry_run"] is True
    assert not dst.exists()

    # High GPU util without force skips
    res_skip = sync_to_temp(src=src, dst=dst, force=False, gpu_util=85.0)
    assert res_skip["synced"] is False
    assert res_skip["reason"] == "gpu_util_ok"

    # Low GPU util triggers sync
    res_sync = sync_to_temp(src=src, dst=dst, force=False, gpu_util=40.0)
    assert res_sync["synced"] is True
    assert (dst / "sub" / "sample.txt").read_text(encoding="utf-8") == "hello"

    # Insufficient disk space raises
    class _FakeUsage:
        free = 1

    monkeypatch.setattr(shutil, "disk_usage", lambda _: _FakeUsage())
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        sync_to_temp(src=src, dst=tmp_path / "kaggle_temp2" / "voc_sbd", force=True)
