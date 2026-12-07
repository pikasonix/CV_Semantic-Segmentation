"""Tests for eval.py dev/val evaluation and single-pass val lock (P3A.1, P3A.5, D8)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import eval as eval_cli
from scripts.prepare_data import prepare_data
from seg_core.checkpoint import save_best_checkpoint
from seg_core.constants import NUM_CLASSES
from seg_core.models import build_model
from seg_core.runs_io import read_state, run_dir_for
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def _setup_synthetic_eval_env(tmp_path: Path) -> tuple[Path, Path, Path, str, list[str], list[str]]:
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
    dev_ids = [item["id"] for item in prep["splits"]["dev"]]
    val_ids = [item["id"] for item in prep["splits"]["val"]]

    runs_copy = tmp_path / "runs.json"
    shutil.copy2("runs.json", runs_copy)

    art_dir = tmp_path / "artifacts"
    run_id = "ab_b0_res_256"
    run_dir = run_dir_for(run_id, art_dir)

    torch.manual_seed(42)
    model = build_model(
        "segformer_b0", num_classes=NUM_CLASSES, init="random", configs_dir="configs"
    )
    save_best_checkpoint(model, run_dir / "best.pt")

    return data_dir, art_dir, runs_copy, run_id, dev_ids, val_ids


def test_eval_dev_without_and_with_locked_postprocess(tmp_path: Path, monkeypatch) -> None:
    data_dir, art_dir, runs_copy, run_id, dev_ids, _ = _setup_synthetic_eval_env(tmp_path)
    monkeypatch.setenv("SEG_ARTIFACTS_DIR", str(art_dir))
    runs_before = runs_copy.read_text(encoding="utf-8")

    # 1) dev without locked_postprocess.json -> raw only, post = null
    rc = eval_cli.main(
        [
            "--run-id",
            run_id,
            "--split",
            "dev",
            "--data-dir",
            str(data_dir),
            "--runs-path",
            str(runs_copy),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    eval_dev_dir = run_dir_for(run_id, art_dir) / "eval_dev"
    cm_raw = np.load(eval_dev_dir / "per_image_cm_raw.npy")
    assert cm_raw.shape == (len(dev_ids), NUM_CLASSES, NUM_CLASSES)
    assert cm_raw.dtype == np.int64
    assert not (eval_dev_dir / "per_image_cm_post.npy").exists()
    assert not (eval_dev_dir / "masks_post").exists()

    for img_id in dev_ids:
        mask_path = eval_dev_dir / "masks_raw" / f"{img_id}.png"
        assert mask_path.exists()
        with Image.open(mask_path) as im:
            assert im.mode == "P"
            arr = np.asarray(im)
            assert arr.dtype == np.uint8

    summary_no_post = json.loads((eval_dev_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_no_post["post"] is None
    assert summary_no_post["raw"]["miou"] is not None
    assert summary_no_post["n_images"] == len(dev_ids)
    assert runs_copy.read_text(encoding="utf-8") == runs_before

    # 2) dev with locked_postprocess.json -> both raw and post
    lp_path = art_dir / "locked_postprocess.json"
    lp_path.write_text(
        json.dumps({"use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1}),
        encoding="utf-8",
    )
    summary_with_post = eval_cli.evaluate_run(
        run_id=run_id,
        split="dev",
        data_dir=data_dir,
        artifacts_dir=art_dir,
        device="cpu",
        runs_path=runs_copy,
    )
    assert summary_with_post["post"] is not None
    cm_post = np.load(eval_dev_dir / "per_image_cm_post.npy")
    assert cm_post.shape == (len(dev_ids), NUM_CLASSES, NUM_CLASSES)
    assert cm_post.dtype == np.int64
    for img_id in dev_ids:
        assert (eval_dev_dir / "masks_raw" / f"{img_id}.png").exists()
        assert (eval_dev_dir / "masks_post" / f"{img_id}.png").exists()


def test_eval_val_lock_crash_recovery_and_audit_override(tmp_path: Path, capsys) -> None:
    data_dir, art_dir, runs_copy, run_id, _, val_ids = _setup_synthetic_eval_env(tmp_path)
    run_dir = run_dir_for(run_id, art_dir)

    # Missing locked_postprocess.json -> val must fail
    with pytest.raises(FileNotFoundError, match="locked_postprocess.json"):
        eval_cli.evaluate_run(
            run_id=run_id,
            split="val",
            data_dir=data_dir,
            artifacts_dir=art_dir,
            device="cpu",
            runs_path=runs_copy,
        )
    assert read_state(run_id, art_dir)["voc_val_evaluated"] is False

    # Create locked_postprocess.json and simulate previous crash (.val_in_progress + stale tmp)
    lp_path = art_dir / "locked_postprocess.json"
    lp_path.write_text(
        json.dumps({"use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1}),
        encoding="utf-8",
    )
    (run_dir / ".val_in_progress").write_text("stale crash marker\n", encoding="utf-8")
    stale_tmp = run_dir / "eval_val.tmp"
    stale_tmp.mkdir(parents=True, exist_ok=True)
    (stale_tmp / "stale_file.txt").write_text("leftover", encoding="utf-8")

    # First val run recovers from crash, completes, removes marker, sets voc_val_evaluated=True
    rc1 = eval_cli.main(
        [
            "--run-id",
            run_id,
            "--split",
            "val",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--runs-path",
            str(runs_copy),
            "--device",
            "cpu",
        ]
    )
    assert rc1 == 0
    assert read_state(run_id, art_dir)["voc_val_evaluated"] is True
    assert not (run_dir / ".val_in_progress").exists()
    assert not (run_dir / "eval_val.tmp").exists()

    eval_val_dir = run_dir / "eval_val"
    assert not (eval_val_dir / "stale_file.txt").exists()
    assert np.load(eval_val_dir / "per_image_cm_raw.npy").shape == (
        len(val_ids),
        NUM_CLASSES,
        NUM_CLASSES,
    )
    assert np.load(eval_val_dir / "per_image_cm_post.npy").shape == (
        len(val_ids),
        NUM_CLASSES,
        NUM_CLASSES,
    )
    for img_id in val_ids:
        assert (eval_val_dir / "masks_raw" / f"{img_id}.png").exists()
        assert (eval_val_dir / "masks_post" / f"{img_id}.png").exists()

    # Second val run without --force-reeval-audit must be refused
    with pytest.raises(RuntimeError, match="voc_val_evaluated is already true"):
        eval_cli.evaluate_run(
            run_id=run_id,
            split="val",
            data_dir=data_dir,
            artifacts_dir=art_dir,
            device="cpu",
            runs_path=runs_copy,
        )
    rc2 = eval_cli.main(
        [
            "--run-id",
            run_id,
            "--split",
            "val",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--runs-path",
            str(runs_copy),
            "--device",
            "cpu",
        ]
    )
    assert rc2 == 1

    # Re-eval with --force-reeval-audit succeeds and logs red warning
    capsys.readouterr()
    rc3 = eval_cli.main(
        [
            "--run-id",
            run_id,
            "--split",
            "val",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--runs-path",
            str(runs_copy),
            "--device",
            "cpu",
            "--force-reeval-audit",
        ]
    )
    assert rc3 == 0
    captured = capsys.readouterr()
    assert "AUDIT RE-EVAL WARNING" in captured.err
