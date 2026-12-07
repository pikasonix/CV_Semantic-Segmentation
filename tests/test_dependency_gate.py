"""Tests for Dependency Gate (D12), apply_gate_decision.py, and resolve_ft2_parent.py."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.apply_gate_decision import apply_gate_decision
from scripts.check_dependency_gate import ALL_ABLATION_RUN_IDS, check_dependency_gate
from scripts.resolve_ft2_parent import resolve_ft2_parent
from scripts.validate_runs import validate_runs_file
from seg_core.constants import NUM_CLASSES
from seg_core.runs_io import atomic_write_json, read_state, resolve_run, run_dir_for, write_state

COMMON_ENV = {
    "status": "done",
    "platform": "Linux-5.15.0-kaggle",
    "gpu_name": "Tesla T4",
    "lib_versions": {
        "torch": "2.4.0",
        "albumentations": "2.0.8",
        "transformers": "4.45.0",
    },
}


def _make_cms_from_class1_tps(tp_per_image: list[int], denom: int = 100) -> np.ndarray:
    """Build (N, 21, 21) confusion matrices where mIoU = mean(tp) / (2 * denom)."""
    n = len(tp_per_image)
    cms = np.zeros((n, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for i, tp1 in enumerate(tp_per_image):
        assert 0 <= tp1 < denom
        cms[i, 1, 1] = int(tp1)
        cms[i, 1, 2] = int(denom - tp1)
    return cms


def _write_ablation_run(
    art_dir: Path,
    run_id: str,
    tp_per_image: list[int],
    env_override: dict | None = None,
    denom: int = 100,
) -> None:
    state = dict(COMMON_ENV)
    if env_override:
        state.update(env_override)
    write_state(run_id, state, artifacts_dir=art_dir)
    cm_path = run_dir_for(run_id, art_dir) / "eval_dev" / "per_image_cm_raw.npy"
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cm_path, _make_cms_from_class1_tps(tp_per_image, denom=denom))


def _seed_all_ablations(
    art_dir: Path,
    tp_map: dict[str, list[int]],
    env_overrides: dict[str, dict] | None = None,
    denom: int = 100,
) -> None:
    env_overrides = env_overrides or {}
    for rid in ALL_ABLATION_RUN_IDS:
        _write_ablation_run(
            art_dir,
            rid,
            tp_map[rid],
            env_override=env_overrides.get(rid),
            denom=denom,
        )


def _write_dev_eval(art_dir: Path, run_id: str, miou: float) -> None:
    eval_dev = run_dir_for(run_id, art_dir) / "eval_dev"
    eval_dev.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        eval_dev / "summary.json",
        {"run_id": run_id, "split": "dev", "raw": {"miou": float(miou)}, "post": None},
    )


def test_gate_passes_and_combines_multiple_winning_factors(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    runs_copy = tmp_path / "runs.json"
    shutil.copy2("runs.json", runs_copy)

    # s1=0.750, s2=0.745, s3=0.755 -> 3-seed mean=0.750, range=0.010
    tp_map = {
        "ab_b0_base_s1": [50] * 20,
        "ab_b0_base_s2": [49] * 20,
        "ab_b0_base_s3": [51] * 20,
        "ab_b0_loss_ce": [46] * 20,  # delta < 0 -> fail
        "ab_b0_loss_focal_dice": [56] * 20,  # mIoU=0.780 (+0.030 > 0.010, CI > 0) -> win loss
        "ab_b0_aug_basic": [50] * 20,  # delta = 0 -> fail
        "ab_b0_res_256": [53] * 20,  # mIoU=0.765 (+0.015 > 0.010) -> pass
        "ab_b0_res_384": [55] * 20,  # mIoU=0.775 (+0.025 > 0.010) -> win res (bigger delta)
    }
    _seed_all_ablations(art_dir, tp_map)

    decision = check_dependency_gate(runs_json=runs_copy, artifacts_dir=art_dir, n_resamples=300)
    assert decision["use_best_recipe"] is True
    assert decision["selected_by_factor"] == {
        "loss": "ab_b0_loss_focal_dice",
        "aug": None,
        "res": "ab_b0_res_384",
    }
    assert decision["recipe"] == {
        "loss_type": "focal_dice",
        "aug_mode": "full",
        "img_size": 384,
    }
    assert decision["next_action"] == "run_bm_segformer_b2_best_recipe"

    # apply_gate_decision updates bm_segformer_b2_best_recipe without touching ft2_* parent_run_id
    applied = apply_gate_decision(runs_json=runs_copy, artifacts_dir=art_dir)
    assert applied["marked_skipped"] is False
    validate_runs_file(runs_copy)

    br = resolve_run("bm_segformer_b2_best_recipe", runs_copy)
    assert br["loss_type"] == "focal_dice"
    assert br["aug_mode"] == "full"
    assert br["img_size"] == 384
    assert br["parent_run_id"] is None
    assert (
        resolve_run("ft2_segformer_b2_voc_mask", runs_copy)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )
    assert (
        resolve_run("ft2_segformer_b2_aug_ctrl", runs_copy)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )


def test_gate_rejection_branches_ci_zero_range_and_negative(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    runs_copy = tmp_path / "runs.json"
    shutil.copy2("runs.json", runs_copy)

    # Use denom=64 for exact dyadic IEEE-754 mIoU values:
    # s1=0.75, s2=0.734375, s3=0.765625 -> mean=0.75, range=0.03125
    tp_map = {
        "ab_b0_base_s1": [32] * 20,
        "ab_b0_base_s2": [30] * 20,
        "ab_b0_base_s3": [34] * 20,
        # Branch 1: CI contains 0 despite positive delta > range (mean tp=36.8 -> +0.0375)
        "ab_b0_loss_ce": [62] * 11 + [6] * 9,
        # Branch 2: CI strictly > 0, exact tie delta == 3-seed range (+0.03125 == 0.03125)
        "ab_b0_loss_focal_dice": [36] * 20,
        # Branch 3: delta < 0
        "ab_b0_aug_basic": [24] * 20,
        # Branch 4: CI > 0, delta < 3-seed range (+0.015625 < 0.03125)
        "ab_b0_res_256": [34] * 20,
        "ab_b0_res_384": [30] * 20,
    }
    _seed_all_ablations(art_dir, tp_map, denom=64)

    decision = check_dependency_gate(runs_json=runs_copy, artifacts_dir=art_dir, n_resamples=400)
    by_id = {entry["run_id"]: entry for entry in decision["ablations"]}

    # Check CI contains 0 failure
    ce_res = by_id["ab_b0_loss_ce"]
    assert ce_res["delta_vs_s1"] > 0.0
    assert ce_res["cond2_beats_3seed_range"] is True
    assert ce_res["cond1_ci_positive"] is False
    assert ce_res["passed_gate"] is False

    # Check delta <= max - min failure (exact tie 0.04 == 0.04 must fail)
    fd_res = by_id["ab_b0_loss_focal_dice"]
    assert fd_res["cond1_ci_positive"] is True
    assert fd_res["cond2_beats_3seed_range"] is False
    assert fd_res["passed_gate"] is False

    # Check negative delta failure
    aug_res = by_id["ab_b0_aug_basic"]
    assert aug_res["delta_vs_s1"] < 0.0
    assert aug_res["passed_gate"] is False

    assert decision["use_best_recipe"] is False
    assert decision["next_action"] == "skip_bm_segformer_b2_best_recipe"

    # apply_gate_decision marks bm_segformer_b2_best_recipe skipped and leaves ft2_* untouched
    applied = apply_gate_decision(runs_json=runs_copy, artifacts_dir=art_dir)
    assert applied["marked_skipped"] is True
    assert read_state("bm_segformer_b2_best_recipe", art_dir)["status"] == "skipped"
    assert (
        resolve_run("ft2_segformer_b2_voc_mask", runs_copy)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )
    assert (
        resolve_run("ft2_segformer_b2_aug_ctrl", runs_copy)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )


def test_gate_rejects_mixed_platform_gpu_or_lib_versions(tmp_path: Path) -> None:
    tp_map = {rid: [50] * 10 for rid in ALL_ABLATION_RUN_IDS}
    runs_copy = tmp_path / "runs.json"
    shutil.copy2("runs.json", runs_copy)

    for field, bad_val in (
        ("platform", "Linux-Colab-Ubuntu"),
        ("gpu_name", "NVIDIA A100"),
        ("lib_versions", {"torch": "2.4.0", "albumentations": "1.4.0", "transformers": "4.45.0"}),
    ):
        art_dir = tmp_path / f"art_{field}"
        _seed_all_ablations(
            art_dir,
            tp_map,
            env_overrides={"ab_b0_res_256": {field: bad_val}},
        )
        with pytest.raises(ValueError, match="Ablation environment mismatch"):
            check_dependency_gate(runs_json=runs_copy, artifacts_dir=art_dir, n_resamples=100)


def test_resolve_ft2_parent_all_branches(tmp_path: Path) -> None:
    # 1) Missing dev evaluation raises FileNotFoundError
    art_missing = tmp_path / "art_missing"
    runs_missing = tmp_path / "runs_missing.json"
    shutil.copy2("runs.json", runs_missing)
    with pytest.raises(FileNotFoundError, match="bm_segformer_b2_s1"):
        resolve_ft2_parent(runs_json=runs_missing, artifacts_dir=art_missing)

    # 2) best_recipe wins over bm_segformer_b2_s1
    art_win = tmp_path / "art_win"
    runs_win = tmp_path / "runs_win.json"
    shutil.copy2("runs.json", runs_win)
    write_state("bm_segformer_b2_s1", {"status": "done", "best_dev_miou": 0.74}, art_win)
    write_state("bm_segformer_b2_best_recipe", {"status": "done", "best_dev_miou": 0.77}, art_win)
    _write_dev_eval(art_win, "bm_segformer_b2_s1", 0.74)
    _write_dev_eval(art_win, "bm_segformer_b2_best_recipe", 0.77)

    dec_win = resolve_ft2_parent(runs_json=runs_win, artifacts_dir=art_win)
    assert dec_win["selected_parent_run_id"] == "bm_segformer_b2_best_recipe"
    assert (
        resolve_run("ft2_segformer_b2_voc_mask", runs_win)["parent_run_id"]
        == "bm_segformer_b2_best_recipe"
    )
    assert (
        resolve_run("ft2_segformer_b2_aug_ctrl", runs_win)["parent_run_id"]
        == "bm_segformer_b2_best_recipe"
    )
    assert json.loads((art_win / "ft2_parent_decision.json").read_text(encoding="utf-8"))[
        "selected_parent_run_id"
    ] == "bm_segformer_b2_best_recipe"
    validate_runs_file(runs_win)

    # 3) best_recipe loses to bm_segformer_b2_s1
    art_lose = tmp_path / "art_lose"
    runs_lose = tmp_path / "runs_lose.json"
    shutil.copy2("runs.json", runs_lose)
    write_state("bm_segformer_b2_s1", {"status": "done", "best_dev_miou": 0.76}, art_lose)
    write_state("bm_segformer_b2_best_recipe", {"status": "done", "best_dev_miou": 0.75}, art_lose)
    _write_dev_eval(art_lose, "bm_segformer_b2_s1", 0.76)
    _write_dev_eval(art_lose, "bm_segformer_b2_best_recipe", 0.75)

    dec_lose = resolve_ft2_parent(runs_json=runs_lose, artifacts_dir=art_lose)
    assert dec_lose["selected_parent_run_id"] == "bm_segformer_b2_s1"
    assert (
        resolve_run("ft2_segformer_b2_voc_mask", runs_lose)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )
    assert (
        resolve_run("ft2_segformer_b2_aug_ctrl", runs_lose)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )
    validate_runs_file(runs_lose)

    # 4) best_recipe is skipped (no eval_dev needed for best_recipe) -> selects bm_segformer_b2_s1
    art_skip = tmp_path / "art_skip"
    runs_skip = tmp_path / "runs_skip.json"
    shutil.copy2("runs.json", runs_skip)
    write_state("bm_segformer_b2_s1", {"status": "done", "best_dev_miou": 0.74}, art_skip)
    write_state("bm_segformer_b2_best_recipe", {"status": "skipped"}, art_skip)
    _write_dev_eval(art_skip, "bm_segformer_b2_s1", 0.74)

    dec_skip = resolve_ft2_parent(runs_json=runs_skip, artifacts_dir=art_skip)
    assert dec_skip["selected_parent_run_id"] == "bm_segformer_b2_s1"
    assert dec_skip["candidates"]["bm_segformer_b2_best_recipe"]["status"] == "skipped"
    assert (
        resolve_run("ft2_segformer_b2_voc_mask", runs_skip)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )
    assert (
        resolve_run("ft2_segformer_b2_aug_ctrl", runs_skip)["parent_run_id"]
        == "bm_segformer_b2_s1"
    )
    validate_runs_file(runs_skip)
