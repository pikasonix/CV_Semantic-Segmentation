"""Tests for Kill-and-Resume determinism, atomic checkpoints, and HF sync (D4, D11, P2.8)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
import torch

from scripts.prepare_data import prepare_data
from seg_core.checkpoint import cleanup_stale_tmp, restore_rng_states, save_checkpoint_atomic
from seg_core.runs_io import read_state
from tests.fixtures.make_synthetic_voc import make_synthetic_voc
from train import train_run


def _setup_two_epoch_env(tmp_path: Path, name: str) -> tuple[Path, Path, Path]:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / f"{name}_voc",
        num_voc_train=6,
        num_voc_val=2,
        num_sbd_extra=4,
        num_voc_without_255=1,
        seed=42,
    )
    data_dir = tmp_path / f"{name}_data"
    prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, seed=42, dev_size=2)

    base_spec = json.loads(Path("runs.json").read_text(encoding="utf-8"))
    for r in base_spec["runs"]:
        if r["run_id"] == "bm_segformer_b0_s1":
            r["epochs"] = 2
            r["img_size"] = 64
            r["accum_steps"] = 1
            r["warmup_epochs"] = 1
    runs_path = tmp_path / f"{name}_runs.json"
    runs_path.write_text(json.dumps(base_spec), encoding="utf-8")
    art_dir = tmp_path / f"{name}_artifacts"
    return data_dir, runs_path, art_dir


@pytest.mark.parametrize("num_workers", [0, 2])
def test_kill_and_resume_deterministic_across_workers(tmp_path: Path, num_workers: int) -> None:
    data_a, runs_a, art_a = _setup_two_epoch_env(tmp_path, f"cont_w{num_workers}")
    data_b, runs_b, art_b = _setup_two_epoch_env(tmp_path, f"res_w{num_workers}")

    # Run A: continuous 2 epochs
    res_cont = train_run(
        run_id="bm_segformer_b0_s1",
        resume=False,
        max_wall_hours=11.0,
        data_dir=data_a,
        artifacts_dir=art_a,
        runs_path=runs_a,
        init="random",
        dry_run_sync=True,
        num_workers=num_workers,
        device="cpu",
        _override_batch_size=2,
    )
    assert res_cont["status"] == "done"

    # Run B: auto-stop after epoch 1 (max_wall_hours=0.0), then resume for epoch 2
    res_part1 = train_run(
        run_id="bm_segformer_b0_s1",
        resume=False,
        max_wall_hours=0.0,
        data_dir=data_b,
        artifacts_dir=art_b,
        runs_path=runs_b,
        init="random",
        dry_run_sync=True,
        num_workers=num_workers,
        device="cpu",
        _override_batch_size=2,
    )
    assert res_part1["status"] == "running"
    assert res_part1["last_epoch"] == 1
    assert read_state("bm_segformer_b0_s1", artifacts_dir=art_b)["status"] == "running"

    res_part2 = train_run(
        run_id="bm_segformer_b0_s1",
        resume=True,
        max_wall_hours=11.0,
        data_dir=data_b,
        artifacts_dir=art_b,
        runs_path=runs_b,
        init="random",
        dry_run_sync=True,
        num_workers=num_workers,
        device="cpu",
        _override_batch_size=2,
    )
    assert res_part2["status"] == "done"
    assert res_part2["last_epoch"] == 2

    # Epoch 2 per-step losses must match within < 1e-5
    losses_cont = res_cont["epoch_step_losses"][2]
    losses_res = res_part2["epoch_step_losses"][2]
    assert len(losses_cont) == len(losses_res) and len(losses_cont) > 0
    for l_c, l_r in zip(losses_cont, losses_res, strict=True):
        assert abs(l_c - l_r) < 1e-5

    # Final model weights must match within < 1e-6
    sd_cont = torch.load(art_a / "runs" / "bm_segformer_b0_s1" / "last.pt", weights_only=False)[
        "model"
    ]
    sd_res = torch.load(art_b / "runs" / "bm_segformer_b0_s1" / "last.pt", weights_only=False)[
        "model"
    ]
    for key in sd_cont:
        max_diff = (sd_cont[key].float() - sd_res[key].float()).abs().max().item()
        assert max_diff < 1e-6

    # best.pt must load cleanly with weights_only=True (only state_dict)
    best_sd = torch.load(art_b / "runs" / "bm_segformer_b0_s1" / "best.pt", weights_only=True)
    assert isinstance(best_sd, dict)
    assert "model" not in best_sd


def test_atomic_checkpoint_and_stale_tmp_cleanup(tmp_path: Path) -> None:
    stale = tmp_path / "last.pt.tmp"
    stale.write_bytes(b"corrupt")
    removed = cleanup_stale_tmp(tmp_path)
    assert stale in removed
    assert not stale.exists()

    target = tmp_path / "ckpt.pt"
    save_checkpoint_atomic({"a": torch.tensor([1.0, 2.0])}, target)
    assert target.exists()
    assert not Path(f"{target}.tmp").exists()
    loaded = torch.load(target, weights_only=True)
    assert torch.equal(loaded["a"], torch.tensor([1.0, 2.0]))


def test_hf_sync_join_on_autostop_and_squash_on_done(tmp_path: Path, monkeypatch, capsys) -> None:
    data_dir, runs_path, art_dir = _setup_two_epoch_env(tmp_path, "hf_mock")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_do_not_log")

    uploaded_files: list[str] = []
    squash_calls: list[str] = []
    join_calls: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            uploaded_files.append(path_in_repo)

        def super_squash_history(self, repo_id, repo_type):
            squash_calls.append(repo_id)

    import seg_core.hf_sync as hf_mod

    monkeypatch.setattr(hf_mod, "HfApi", _FakeHfApi)

    orig_join = threading.Thread.join

    def _spy_join(self, timeout=None):
        if self.name.startswith("hf-sync-"):
            join_calls.append(self.name)
        return orig_join(self, timeout=timeout)

    monkeypatch.setattr(threading.Thread, "join", _spy_join)

    # Simulated auto-stop at epoch 1 -> must copy last_sync.pt and call upload_thread.join()
    train_run(
        run_id="bm_segformer_b0_s1",
        resume=False,
        max_wall_hours=0.0,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=False,
        hf_repo_id="user/seg-sync-private",
        device="cpu",
        _override_batch_size=2,
    )

    assert (art_dir / "runs" / "bm_segformer_b0_s1" / "last_sync.pt").exists()
    assert len(join_calls) >= 1
    assert "bm_segformer_b0_s1/last_sync.pt" in uploaded_files
    assert len(squash_calls) == 0  # not squashed on auto-stop

    # Resume to completion -> must call super_squash_history()
    train_run(
        run_id="bm_segformer_b0_s1",
        resume=True,
        max_wall_hours=11.0,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=False,
        hf_repo_id="user/seg-sync-private",
        device="cpu",
        _override_batch_size=2,
    )

    assert squash_calls == ["user/seg-sync-private"]
    captured = capsys.readouterr()
    assert "hf_super_secret_token_do_not_log" not in captured.out
    assert "hf_super_secret_token_do_not_log" not in captured.err


def test_restore_rng_states_cuda_casts_uint8_and_handles_device_count_mismatch(
    monkeypatch,
) -> None:
    """Regression test: multi-GPU non-uint8 rng_torch_cuda restores cleanly on 1 GPU."""
    cuda_calls: list[tuple[torch.Tensor, int]] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    def _fake_set_rng_state(new_state: torch.Tensor, device: int = 0) -> None:
        cuda_calls.append((new_state, device))

    monkeypatch.setattr(torch.cuda, "set_rng_state", _fake_set_rng_state)

    non_uint8_states = [
        torch.arange(16, dtype=torch.int64),
        torch.ones(16, dtype=torch.float32),
    ]
    restore_rng_states({"rng_torch_cuda": non_uint8_states})

    assert len(cuda_calls) == 1
    restored_tensor, target_device = cuda_calls[0]
    assert target_device == 0
    assert restored_tensor.dtype == torch.uint8
    assert restored_tensor.device.type == "cpu"
    assert restored_tensor.is_contiguous()
    assert torch.equal(restored_tensor, torch.arange(16, dtype=torch.uint8))


def test_hf_sync_daemon_join_timeout_and_state_json_sync(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import time

    import seg_core.hf_sync as hf_mod

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_should_never_print")

    run_dir = tmp_path / "runs" / "bm_segformer_b0_s1"
    run_dir.mkdir(parents=True, exist_ok=True)
    last_pt = run_dir / "last.pt"
    best_pt = run_dir / "best.pt"
    state_json = run_dir / "state.json"
    last_pt.write_bytes(b"last")
    best_pt.write_bytes(b"best")
    state_json.write_text(json.dumps({"status": "running", "last_epoch": 1}), encoding="utf-8")

    # 1. Verify daemon=True and state.json synced on best & snapshot, respecting dry_run/offline
    uploaded: list[tuple[str, str]] = []

    class _RecordingHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            uploaded.append((path_in_repo, Path(path_or_fileobj).name))

        def super_squash_history(self, repo_id, repo_type):
            raise AssertionError("super_squash_history should not be called here")

    monkeypatch.setattr(hf_mod, "HfApi", _RecordingHfApi)

    mgr = hf_mod.HFSyncManager(repo_id="user/private-repo", dry_run=False, offline=False)
    mgr.sync_best_async(best_pt, run_id="bm_segformer_b0_s1")
    assert mgr.upload_thread is not None
    assert mgr.upload_thread.daemon is True
    mgr.finalize_and_join(squash=False)

    mgr.sync_snapshot_async(last_pt, run_id="bm_segformer_b0_s1")
    assert mgr.upload_thread is not None
    assert mgr.upload_thread.daemon is True
    mgr.finalize_and_join(squash=False)

    uploaded_paths = [p for p, _ in uploaded]
    assert "bm_segformer_b0_s1/best.pt" in uploaded_paths
    assert "bm_segformer_b0_s1/last_sync.pt" in uploaded_paths
    assert uploaded_paths.count("bm_segformer_b0_s1/state.json") == 2

    # dry_run=True and offline=True must not upload anything
    uploaded.clear()
    mgr_dry = hf_mod.HFSyncManager(repo_id="user/private-repo", dry_run=True, offline=False)
    mgr_dry.sync_snapshot_async(last_pt, run_id="bm_segformer_b0_s1")
    mgr_dry.sync_best_async(best_pt, run_id="bm_segformer_b0_s1")
    mgr_dry.finalize_and_join(squash=True)
    assert uploaded == []

    mgr_off = hf_mod.HFSyncManager(repo_id="user/private-repo", dry_run=False, offline=True)
    mgr_off.sync_snapshot_async(last_pt, run_id="bm_segformer_b0_s1")
    mgr_off.finalize_and_join(squash=True)
    assert uploaded == []

    # 2. Hanging upload thread must NOT hang finalize_and_join beyond join_timeout
    release_event = threading.Event()

    class _HangingHfApi:
        def __init__(self, token=None) -> None:
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            release_event.wait(timeout=5.0)

    monkeypatch.setattr(hf_mod, "HfApi", _HangingHfApi)
    mgr_hang = hf_mod.HFSyncManager(repo_id="user/private-repo", dry_run=False, offline=False)
    mgr_hang.sync_snapshot_async(last_pt, run_id="bm_segformer_b0_s1")
    assert mgr_hang.upload_thread is not None
    assert mgr_hang.upload_thread.daemon is True

    t0 = time.monotonic()
    with pytest.warns(UserWarning, match="did not finish"):
        mgr_hang.finalize_and_join(squash=False, join_timeout=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    release_event.set()
    mgr_hang.upload_thread.join(timeout=2.0)

    captured = capsys.readouterr()
    assert "hf_secret_should_never_print" not in captured.out
    assert "hf_secret_should_never_print" not in captured.err


def test_hf_sync_skip_squash_and_squash_exception_nonfatal(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir, runs_path, art_dir = _setup_two_epoch_env(tmp_path, "hf_squash_guard")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    import seg_core.hf_sync as hf_mod

    squash_calls: list[str] = []
    uploaded_files: list[str] = []

    class _SquashFailHfApi:
        def __init__(self, token=None) -> None:
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            uploaded_files.append(path_in_repo)

        def super_squash_history(self, repo_id, repo_type):
            squash_calls.append(repo_id)
            raise RuntimeError("concurrent squash conflict")

    monkeypatch.setattr(hf_mod, "HfApi", _SquashFailHfApi)

    # Case 1: HF_SYNC_SKIP_SQUASH=1 skips super_squash_history and uploads done state.json
    monkeypatch.setenv("HF_SYNC_SKIP_SQUASH", "1")
    with pytest.warns(UserWarning, match="HF_SYNC_SKIP_SQUASH=1"):
        res_skip = train_run(
            run_id="bm_segformer_b0_s1",
            resume=False,
            max_wall_hours=11.0,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            runs_path=runs_path,
            init="random",
            dry_run_sync=False,
            hf_repo_id="user/seg-sync-private",
            device="cpu",
            _override_batch_size=2,
            _skip_eval=True,
        )
    assert res_skip["status"] == "done"
    assert squash_calls == []
    assert "bm_segformer_b0_s1/state.json" in uploaded_files

    # Case 2: super_squash_history exception warns but does NOT fail completed run
    monkeypatch.delenv("HF_SYNC_SKIP_SQUASH", raising=False)
    data_dir2, runs_path2, art_dir2 = _setup_two_epoch_env(tmp_path, "hf_squash_err")
    with pytest.warns(UserWarning, match="super_squash_history failed"):
        res_err = train_run(
            run_id="bm_segformer_b0_s1",
            resume=False,
            max_wall_hours=11.0,
            data_dir=data_dir2,
            artifacts_dir=art_dir2,
            runs_path=runs_path2,
            init="random",
            dry_run_sync=False,
            hf_repo_id="user/seg-sync-private",
            device="cpu",
            _override_batch_size=2,
            _skip_eval=True,
        )
    assert res_err["status"] == "done"
    assert squash_calls == ["user/seg-sync-private"]


def test_train_run_sets_opencv_threads_and_passes_dataloader_timeout(
    tmp_path: Path, monkeypatch
) -> None:
    import cv2

    import train as train_mod

    data_dir, runs_path, art_dir = _setup_two_epoch_env(tmp_path, "cv_timeout")
    recorded_cv: dict[str, Any] = {}
    recorded_timeouts: list[Any] = []

    monkeypatch.setattr(cv2, "setNumThreads", lambda n: recorded_cv.setdefault("threads", n))
    monkeypatch.setattr(
        cv2.ocl, "setUseOpenCL", lambda flag: recorded_cv.setdefault("opencl", flag)
    )

    orig_build_dl = train_mod.build_train_dataloader

    def _spy_build_dl(*args, **kwargs):
        dl = orig_build_dl(*args, **kwargs)
        recorded_timeouts.append(dl.timeout)
        return dl

    monkeypatch.setattr(train_mod, "build_train_dataloader", _spy_build_dl)

    res = train_run(
        run_id="bm_segformer_b0_s1",
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        num_workers=0,
        device="cpu",
        _override_batch_size=2,
        _skip_eval=True,
    )
    assert res["status"] == "done"
    assert recorded_cv == {"threads": 0, "opencl": False}
    assert recorded_timeouts and all(t == 0 for t in recorded_timeouts)
