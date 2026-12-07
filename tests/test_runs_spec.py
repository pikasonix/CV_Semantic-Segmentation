"""Tests for 19-run runs.json spec and scripts/validate_runs.py (P2.1, P2.8)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.validate_runs import validate_runs_data, validate_runs_file
from seg_core.runs_io import load_spec, resolve_run

EXPECTED_RUN_IDS = [
    "bm_unet_r34_s1",
    "bm_deeplabv3p_r50_s1",
    "bm_segformer_b0_s1",
    "bm_segformer_b2_s1",
    "bm_unet_mit_b2_s1",
    "ab_b0_base_s1",
    "ab_b0_base_s2",
    "ab_b0_base_s3",
    "ab_b0_loss_ce",
    "ab_b0_loss_focal_dice",
    "ab_b0_aug_basic",
    "ab_b0_res_256",
    "ab_b0_res_384",
    "bm_segformer_b2_best_recipe",
    "bm_segformer_b2_s2",
    "bm_deeplabv3p_r50_s2",
    "bm_unet_r34_s2",
    "ft2_segformer_b2_voc_mask",
    "ft2_segformer_b2_aug_ctrl",
]


def test_runs_json_spec_matches_section2() -> None:
    run_ids = validate_runs_file("runs.json")
    assert len(run_ids) == 19
    assert run_ids == EXPECTED_RUN_IDS

    spec = load_spec("runs.json")
    by_id = {r["run_id"]: resolve_run(r["run_id"], "runs.json") for r in spec["runs"]}

    # Seeds s1/s2/s3 = 42/43/44
    assert by_id["ab_b0_base_s1"]["seed"] == 42
    assert by_id["ab_b0_base_s2"]["seed"] == 43
    assert by_id["ab_b0_base_s3"]["seed"] == 44
    assert by_id["bm_segformer_b2_s2"]["seed"] == 43
    assert by_id["bm_deeplabv3p_r50_s2"]["seed"] == 43
    assert by_id["bm_unet_r34_s2"]["seed"] == 43

    # 8 ablation runs all use segformer_b0 and 30 epochs
    ab_runs = [r for rid, r in by_id.items() if rid.startswith("ab_b0_")]
    assert len(ab_runs) == 8
    assert all(r["model_name"] == "segformer_b0" for r in ab_runs)
    assert all(r["epochs"] == 30 for r in ab_runs)

    # bm_segformer_b2_best_recipe rules
    best_recipe = by_id["bm_segformer_b2_best_recipe"]
    assert best_recipe["group"] == "week1_confirm"
    assert best_recipe["parent_run_id"] is None
    assert best_recipe["conditional"] is True
    assert best_recipe["compare_to"] == "bm_segformer_b2_s1"
    assert best_recipe["epochs"] == 40

    # Two ft2_* runs rules
    for ft2_id in ("ft2_segformer_b2_voc_mask", "ft2_segformer_b2_aug_ctrl"):
        ft2 = by_id[ft2_id]
        assert ft2["epochs"] == 8
        assert ft2["warmup_epochs"] == 1
        assert ft2["parent_run_id"] == "bm_segformer_b2_s1"
        assert ft2["encoder_lr"] == pytest.approx(6e-6)
        assert ft2["decoder_lr"] == pytest.approx(6e-5)


def test_validate_runs_rejects_invalid_specs(tmp_path: Path) -> None:
    base_spec = json.loads(Path("runs.json").read_text(encoding="utf-8"))

    # Invalid count
    bad_count = copy.deepcopy(base_spec)
    bad_count["runs"].pop()
    with pytest.raises(ValueError, match="19"):
        validate_runs_data(bad_count)

    # Unknown parent_run_id
    bad_parent = copy.deepcopy(base_spec)
    bad_parent["runs"][-1]["parent_run_id"] = "non_existent_run"
    with pytest.raises(ValueError, match="unknown parent_run_id"):
        validate_runs_data(bad_parent)

    # Wrong group on best_recipe
    bad_group = copy.deepcopy(base_spec)
    for r in bad_group["runs"]:
        if r["run_id"] == "bm_segformer_b2_best_recipe":
            r["group"] = "week2"
    with pytest.raises(ValueError, match="week1_confirm"):
        validate_runs_data(bad_group)

    # epochs = null on ft2
    bad_ft2 = copy.deepcopy(base_spec)
    for r in bad_ft2["runs"]:
        if r["run_id"] == "ft2_segformer_b2_voc_mask":
            r["epochs"] = None
    with pytest.raises(ValueError, match="epochs"):
        validate_runs_data(bad_ft2)
