"""Tests for seg_core.runs_io and scripts/merge_runs.py (D6, P2.2, P2.8)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from scripts.merge_runs import merge_runs
from seg_core.runs_io import read_state, resolve_run, state_path_for, update_state, write_state


def test_per_run_state_atomic_and_env_isolation(tmp_path: Path, monkeypatch) -> None:
    art_dir = tmp_path / "artifacts"
    monkeypatch.setenv("SEG_ARTIFACTS_DIR", str(art_dir))

    runs_before = Path("runs.json").read_text(encoding="utf-8")
    cfg = resolve_run("bm_segformer_b0_s1", "runs.json")
    assert cfg["epochs"] == 40
    assert cfg["batch_size"] == 8

    # Initial read_state returns default schema without creating files
    init_state = read_state("bm_segformer_b0_s1")
    assert init_state["status"] == "pending"
    assert init_state["last_epoch"] == -1
    assert init_state["voc_val_evaluated"] is False

    # Write & update atomically without leaving .tmp files
    write_state("bm_segformer_b0_s1", {"status": "running", "last_epoch": 3, "lr_scale": 1.0})
    updated = update_state("bm_segformer_b0_s1", {"best_dev_miou": 0.7123, "last_epoch": 4})
    assert updated["best_dev_miou"] == 0.7123
    assert updated["last_epoch"] == 4

    s_path = state_path_for("bm_segformer_b0_s1")
    assert s_path.exists()
    assert not list(s_path.parent.glob("*.tmp"))

    # runs.json remains strictly unmodified (D6)
    assert Path("runs.json").read_text(encoding="utf-8") == runs_before


def test_merge_runs_prefers_higher_epoch_with_warning(tmp_path: Path) -> None:
    dir_a = tmp_path / "account_a"
    dir_b = tmp_path / "account_b"

    write_state(
        "bm_unet_r34_s1",
        {"status": "done", "last_epoch": 40, "best_dev_miou": 0.68},
        artifacts_dir=dir_a,
    )
    write_state(
        "bm_segformer_b0_s1",
        {"status": "running", "last_epoch": 12, "best_dev_miou": 0.61},
        artifacts_dir=dir_a,
    )
    # Account B resumed bm_segformer_b0_s1 further to epoch 25, plus ran bm_segformer_b2_s1
    write_state(
        "bm_segformer_b0_s1",
        {"status": "running", "last_epoch": 25, "best_dev_miou": 0.69},
        artifacts_dir=dir_b,
    )
    write_state(
        "bm_segformer_b2_s1",
        {"status": "done", "last_epoch": 40, "best_dev_miou": 0.75},
        artifacts_dir=dir_b,
    )

    out_path = tmp_path / "runs_merged.json"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = merge_runs(
            spec_path=Path("runs.json"),
            state_dirs=[dir_a, dir_b],
            out_path=out_path,
        )

    assert len(caught) == 1
    assert "bm_segformer_b0_s1" in str(caught[0].message)
    assert out_path.exists()
    assert not list(out_path.parent.glob("*.tmp"))

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded["runs"]) == 19
    assert len(merged["runs"]) == 19

    by_id = {r["run_id"]: r for r in loaded["runs"]}
    assert by_id["bm_unet_r34_s1"]["state"]["status"] == "done"
    assert by_id["bm_segformer_b0_s1"]["state"]["last_epoch"] == 25
    assert by_id["bm_segformer_b0_s1"]["state"]["best_dev_miou"] == 0.69
    assert by_id["bm_segformer_b2_s1"]["state"]["status"] == "done"
    assert by_id["ab_b0_base_s1"]["state"]["status"] == "pending"
