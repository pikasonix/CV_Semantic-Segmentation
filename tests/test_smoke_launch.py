"""Tests for launch_dual_t4, smoke_test, batch_size>=8 guard, and ft2 skip/control (P2.8)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.launch_dual_t4 import launch_dual_t4, plan_dual_t4_jobs
from scripts.launch_dual_t4 import parse_args as launch_parse_args
from scripts.prepare_data import prepare_data
from scripts.smoke_test import main as smoke_main
from seg_core.models import build_model
from seg_core.runs_io import read_state
from tests.fixtures.make_synthetic_voc import make_synthetic_voc
from train import resolve_batch_and_accum, train_run


def test_launch_dual_t4_dry_run_plan() -> None:
    args = launch_parse_args(
        [
            "--gpu0-runs",
            "bm_unet_r34_s1,bm_segformer_b0_s1",
            "--gpu1-runs",
            "bm_deeplabv3p_r50_s1,bm_segformer_b2_s1",
            "--dry-run",
        ]
    )
    jobs = plan_dual_t4_jobs(args)
    assert len(jobs) == 2

    assert jobs[0]["cuda_visible_devices"] == "0"
    assert jobs[0]["run_ids"] == ["bm_unet_r34_s1", "bm_segformer_b0_s1"]
    assert jobs[1]["cuda_visible_devices"] == "1"
    assert jobs[1]["run_ids"] == ["bm_deeplabv3p_r50_s1", "bm_segformer_b2_s1"]

    for job in jobs:
        for cmd in job["commands"]:
            idx = cmd.index("--num-workers")
            assert cmd[idx + 1] == "2"


def test_smoke_test_synthetic_cpu(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    rc = smoke_main(
        [
            "--synthetic",
            "--iters",
            "5",
            "--device",
            "cpu",
            "--artifacts-dir",
            str(art_dir),
        ]
    )
    assert rc == 0
    report_path = art_dir / "smoke_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["iters"] == 5
    assert report["it_per_sec"] > 0
    assert report["gpu_util_pct"] is None
    assert "est_40ep_hours_buffer_25pct" in report
    assert "est_40ep_hours_buffer_30pct" in report


def test_batch_size_guard_and_allow_batch4_fallback_restriction(tmp_path: Path) -> None:
    # Reject batch_size < 8 without fallback
    with pytest.raises(ValueError, match=">= 8"):
        resolve_batch_and_accum(
            "segformer_b2", batch_size=4, accum_steps=2, allow_batch4_fallback=False
        )

    # Allow 4x4 fallback ONLY on segformer_b0 / segformer_b2
    for sf_model in ("segformer_b0", "segformer_b2"):
        bs, acc, dev = resolve_batch_and_accum(
            sf_model, batch_size=8, accum_steps=2, allow_batch4_fallback=True
        )
        assert (bs, acc) == (4, 4)
        assert dev == "batch_size=4x4_oom_fallback"

    # Reject fallback on all 3 smp models
    for smp_model in ("unet_r34", "deeplabv3plus_r50", "unet_mit_b2"):
        with pytest.raises(ValueError, match="only permitted"):
            resolve_batch_and_accum(
                smp_model, batch_size=8, accum_steps=2, allow_batch4_fallback=True
            )

    # Verify train_run records recipe_deviation when --allow-batch4-fallback is used
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "voc", num_voc_train=6, num_voc_val=2, num_sbd_extra=4
    )
    data_dir = tmp_path / "data"
    prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, seed=42, dev_size=2)

    base_spec = json.loads(Path("runs.json").read_text(encoding="utf-8"))
    for r in base_spec["runs"]:
        if r["run_id"] == "bm_segformer_b0_s1":
            r["epochs"] = 1
            r["img_size"] = 64
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(base_spec), encoding="utf-8")
    art_dir = tmp_path / "artifacts"

    res = train_run(
        run_id="bm_segformer_b0_s1",
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        allow_batch4_fallback=True,
        device="cpu",
        _skip_eval=True,
    )
    assert res["status"] == "done"
    state = read_state("bm_segformer_b0_s1", artifacts_dir=art_dir)
    assert state["recipe_deviation"] == "batch_size=4x4_oom_fallback"


def test_ft2_skip_and_sbd_control_fallback(tmp_path: Path) -> None:
    # Make synthetic dataset where aug_differs=False -> skip_or_switch_sbd_control
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "voc",
        num_voc_train=8,
        num_voc_val=2,
        num_sbd_extra=8,
        aug_differs=False,
    )
    data_dir = tmp_path / "data"
    res_prep = prepare_data(
        voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, seed=42, dev_size=2
    )
    assert res_prep["audit_report"]["two_stage_finetune_decision"] == "skip_or_switch_sbd_control"

    base_spec = json.loads(Path("runs.json").read_text(encoding="utf-8"))
    for r in base_spec["runs"]:
        if r["run_id"] == "ft2_segformer_b2_voc_mask":
            r["epochs"] = 1
            r["img_size"] = 64
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(base_spec), encoding="utf-8")

    # Case 1: default (no fallback flag) -> marks status=skipped and exits cleanly
    art_skip = tmp_path / "art_skip"
    res_skip = train_run(
        run_id="ft2_segformer_b2_voc_mask",
        data_dir=data_dir,
        artifacts_dir=art_skip,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        device="cpu",
    )
    assert res_skip["status"] == "skipped"
    assert read_state("ft2_segformer_b2_voc_mask", artifacts_dir=art_skip)["status"] == "skipped"

    # Case 2: --allow-sbd-control-fallback -> loads parent best.pt and trains on sbd_only_964
    art_ctrl = tmp_path / "art_ctrl"
    parent_dir = art_ctrl / "runs" / "bm_segformer_b2_s1"
    parent_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    parent_model = build_model("segformer_b2", init="random", configs_dir="configs")
    torch.save(parent_model.state_dict(), parent_dir / "best.pt")

    res_ctrl = train_run(
        run_id="ft2_segformer_b2_voc_mask",
        data_dir=data_dir,
        artifacts_dir=art_ctrl,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        allow_sbd_control_fallback=True,
        device="cpu",
        _override_batch_size=2,
        _skip_eval=True,
    )
    assert res_ctrl["status"] == "done"
    state_ctrl = read_state("ft2_segformer_b2_voc_mask", artifacts_dir=art_ctrl)
    assert state_ctrl["status"] == "done"
    assert state_ctrl["recipe_deviation"] == "sbd_only_964_control_fallback"


def test_launch_dual_t4_sets_skip_squash_and_watchdog_terminates_hung_child(
    tmp_path: Path, monkeypatch
) -> None:
    import subprocess
    import sys

    import scripts.launch_dual_t4 as launch_mod

    # 1. Verify HF_SYNC_SKIP_SQUASH=1 and CUDA_VISIBLE_DEVICES=0/1 passed to child Popen env
    seen_envs: list[dict[str, str]] = []

    class _FastFakePopen:
        def __init__(self, cmd, env=None, stdout=None, stderr=None, text=None):
            seen_envs.append(dict(env or {}))
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FastFakePopen)
    art_env = tmp_path / "art_env"
    args_env = launch_parse_args(
        [
            "--gpu0-runs",
            "bm_unet_r34_s1",
            "--gpu1-runs",
            "bm_segformer_b0_s1",
            "--artifacts-dir",
            str(art_env),
        ]
    )
    rc_ok = launch_dual_t4(args_env)
    assert rc_ok == 0
    assert len(seen_envs) == 2
    by_dev = {e["CUDA_VISIBLE_DEVICES"]: e for e in seen_envs}
    assert set(by_dev.keys()) == {"0", "1"}
    assert by_dev["0"]["HF_SYNC_SKIP_SQUASH"] == "1"
    assert by_dev["1"]["HF_SYNC_SKIP_SQUASH"] == "1"

    # 2. Verify real hanging child process is terminated/killed by watchdog
    monkeypatch.undo()
    monkeypatch.setattr(
        launch_mod,
        "build_train_command",
        lambda run_id, python_exe, args: [
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
        ],
    )
    art_wd = tmp_path / "art_watchdog"
    args_wd = launch_parse_args(
        [
            "--gpu0-runs",
            "bm_segformer_b0_s1",
            "--artifacts-dir",
            str(art_wd),
        ]
    )
    rc_timeout = launch_dual_t4(args_wd, per_run_timeout=0.2, terminate_grace_sec=0.5)
    assert rc_timeout != 0
    log_text = (art_wd / "logs" / "gpu0.log").read_text(encoding="utf-8")
    assert "[WATCHDOG]" in log_text
    assert "watchdog_timeout" in log_text
