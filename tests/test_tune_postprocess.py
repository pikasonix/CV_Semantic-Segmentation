"""Tests for scripts/tune_postprocess.py (P3B.1, P3B.5)."""

from __future__ import annotations

import builtins
import json
import shutil
from pathlib import Path

import pytest
import torch

from scripts.prepare_data import prepare_data
from scripts.tune_postprocess import main as tune_main
from scripts.tune_postprocess import parse_args, select_postprocess_config, tune_postprocess
from seg_core.checkpoint import save_best_checkpoint
from seg_core.constants import NUM_CLASSES
from seg_core.models import build_model
from seg_core.runs_io import run_dir_for
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def test_tune_postprocess_rejects_val_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dev"):
        tune_postprocess(split="val", artifacts_dir=tmp_path)

    with pytest.raises(ValueError, match="dev"):
        tune_main(["--split", "val", "--artifacts-dir", str(tmp_path)])

    default_args = parse_args([])
    assert default_args.run_id == "bm_segformer_b2_s1"
    assert default_args.split == "dev"


def test_select_postprocess_config_bird_bottle_05pp_guard_and_ties() -> None:
    # Case 1: 0.25 passes (bird -0.4pp, bottle -0.5pp), 0.5 fails (bottle -0.51pp)
    candidates = [
        {"name": "raw", "use_tta": False, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.700, "bird_iou": 0.800, "bottle_iou": 0.600},
        {"name": "tta", "use_tta": True, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.710, "bird_iou": 0.810, "bottle_iou": 0.610},
        {"name": "tta_cc_0.05", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.05,
         "miou": 0.712, "bird_iou": 0.809, "bottle_iou": 0.609},
        {"name": "tta_cc_0.1", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1,
         "miou": 0.714, "bird_iou": 0.808, "bottle_iou": 0.608},
        {"name": "tta_cc_0.25", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.25,
         "miou": 0.718, "bird_iou": 0.806, "bottle_iou": 0.605},
        {"name": "tta_cc_0.5", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.5,
         "miou": 0.725, "bird_iou": 0.810, "bottle_iou": 0.6049},
    ]
    res1 = select_postprocess_config(candidates)
    assert res1["use_tta"] is True
    assert res1["use_cc_filter"] is True
    assert res1["min_area_pct"] == pytest.approx(0.25)
    assert res1["selected_config"] == "tta_cc_0.25"

    # Case 2: All CC candidates either hurt bird/bottle > 0.5pp or do not beat TTA mIoU -> TTA only
    candidates_no_cc = [
        {"name": "raw", "use_tta": False, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.700, "bird_iou": 0.800, "bottle_iou": 0.600},
        {"name": "tta", "use_tta": True, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.710, "bird_iou": 0.810, "bottle_iou": 0.610},
        {"name": "tta_cc_0.05", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.05,
         "miou": 0.710, "bird_iou": 0.810, "bottle_iou": 0.610},
        {"name": "tta_cc_0.1", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1,
         "miou": 0.715, "bird_iou": 0.804, "bottle_iou": 0.610},
    ]
    res2 = select_postprocess_config(candidates_no_cc)
    assert res2["use_tta"] is True
    assert res2["use_cc_filter"] is False
    assert res2["min_area_pct"] == 0.0
    assert res2["selected_config"] == "tta"

    # Case 3: Tie between raw and tta (and no CC gain) -> simpler raw wins
    candidates_tie_raw = [
        {"name": "raw", "use_tta": False, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.710, "bird_iou": 0.800, "bottle_iou": 0.600},
        {"name": "tta", "use_tta": True, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.710, "bird_iou": 0.800, "bottle_iou": 0.600},
        {"name": "tta_cc_0.05", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.05,
         "miou": 0.710, "bird_iou": 0.800, "bottle_iou": 0.600},
    ]
    res3 = select_postprocess_config(candidates_tie_raw)
    assert res3["use_tta"] is False
    assert res3["use_cc_filter"] is False
    assert res3["selected_config"] == "raw"

    # Case 4: Two CC candidates tie for highest valid mIoU -> smaller min_area_pct wins
    candidates_tie_cc = [
        {"name": "raw", "use_tta": False, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.700, "bird_iou": 0.800, "bottle_iou": 0.600},
        {"name": "tta", "use_tta": True, "use_cc_filter": False, "min_area_pct": 0.0,
         "miou": 0.710, "bird_iou": 0.810, "bottle_iou": 0.610},
        {"name": "tta_cc_0.1", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.1,
         "miou": 0.720, "bird_iou": 0.810, "bottle_iou": 0.610},
        {"name": "tta_cc_0.25", "use_tta": True, "use_cc_filter": True, "min_area_pct": 0.25,
         "miou": 0.720, "bird_iou": 0.810, "bottle_iou": 0.610},
    ]
    res4 = select_postprocess_config(candidates_tie_cc)
    assert res4["use_cc_filter"] is True
    assert res4["min_area_pct"] == pytest.approx(0.1)


def test_tune_postprocess_integration_synthetic_dev(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw",
        num_voc_train=10,
        num_voc_val=3,
        num_sbd_extra=4,
        num_voc_without_255=2,
        seed=42,
    )
    data_dir = tmp_path / "data"
    prep = prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, dev_size=4, seed=42)

    runs_copy = tmp_path / "runs.json"
    shutil.copy2("runs.json", runs_copy)

    art_dir = tmp_path / "artifacts"
    run_id = "ab_b0_res_256"
    torch.manual_seed(42)
    model = build_model(
        "segformer_b0", num_classes=NUM_CLASSES, init="random", configs_dir="configs"
    )
    save_best_checkpoint(model, run_dir_for(run_id, art_dir) / "best.pt")

    # Simulate missing pydensecrf even if present in environment
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("pydensecrf"):
            raise ImportError("Simulated missing pydensecrf")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    rc = tune_main(
        [
            "--run-id",
            run_id,
            "--split",
            "dev",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--runs-path",
            str(runs_copy),
            "--device",
            "cpu",
            "--enable-densecrf",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    assert "pydensecrf" in captured.err

    lp_path = art_dir / "locked_postprocess.json"
    assert lp_path.exists()
    assert not (art_dir / "locked_postprocess.json.tmp").exists()

    lp = json.loads(lp_path.read_text(encoding="utf-8"))
    for key in ("use_tta", "use_cc_filter", "min_area_pct", "tuned_on_run", "split", "n_images"):
        assert key in lp
    assert lp["tuned_on_run"] == run_id
    assert lp["split"] == "dev"
    assert lp["n_images"] == len(prep["splits"]["dev"])
    assert len(lp["candidates"]) == 6
    assert lp["densecrf"]["enabled"] is True
    assert lp["densecrf"]["available"] is False
