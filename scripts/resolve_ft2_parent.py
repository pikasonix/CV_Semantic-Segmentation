"""Chốt parent_run_id cho các run ft2_* sau khi các ứng viên B2 chấm xong tập dev (D12, P3A.4)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


BASE_CANDIDATE_ID = "bm_segformer_b2_s1"
BEST_RECIPE_CANDIDATE_ID = "bm_segformer_b2_best_recipe"
FT2_RUN_IDS = ("ft2_segformer_b2_voc_mask", "ft2_segformer_b2_aug_ctrl")


def _read_dev_miou(run_id: str, artifacts_dir: Path) -> float:
    """Đọc raw mIoU trên dev từ eval_dev/summary.json hoặc eval_dev/per_image_cm_raw.npy."""
    _ensure_repo_root()
    from seg_core.metrics import metrics_from_confusion_matrix
    from seg_core.runs_io import run_dir_for

    eval_dev_dir = run_dir_for(run_id, artifacts_dir) / "eval_dev"
    summary_path = eval_dev_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        miou = summary.get("raw", {}).get("miou")
        if miou is not None and math.isfinite(float(miou)):
            return float(miou)

    cm_path = eval_dev_dir / "per_image_cm_raw.npy"
    if cm_path.exists():
        cms = np.load(cm_path)
        if cms.ndim == 3 and len(cms) > 0:
            miou = float(metrics_from_confusion_matrix(cms.sum(axis=0))["miou"])
            if math.isfinite(miou):
                return miou

    raise FileNotFoundError(
        f"Missing dev evaluation results for '{run_id}' in {eval_dev_dir} "
        "(expected summary.json or per_image_cm_raw.npy)."
    )


def resolve_ft2_parent(
    runs_json: Path | str = Path("runs.json"),
    artifacts_dir: Path | str | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Chọn run có dev mIoU cao hơn giữa bm_segformer_b2_s1 và bm_segformer_b2_best_recipe."""
    _ensure_repo_root()
    from scripts.validate_runs import validate_runs_data
    from seg_core.runs_io import atomic_write_json, get_artifacts_dir, load_spec, read_state

    art_dir = get_artifacts_dir(artifacts_dir)
    s1_state = read_state(BASE_CANDIDATE_ID, art_dir)
    br_state = read_state(BEST_RECIPE_CANDIDATE_ID, art_dir)

    s1_dev_miou = _read_dev_miou(BASE_CANDIDATE_ID, art_dir)

    br_skipped = br_state.get("status") == "skipped"
    br_dev_miou: float | None = None
    if br_skipped:
        selected_parent = BASE_CANDIDATE_ID
        reason = (
            f"{BEST_RECIPE_CANDIDATE_ID} has status='skipped'; "
            f"defaulting ft2 parent_run_id to {BASE_CANDIDATE_ID}."
        )
    else:
        br_dev_miou = _read_dev_miou(BEST_RECIPE_CANDIDATE_ID, art_dir)
        if br_dev_miou > s1_dev_miou:
            selected_parent = BEST_RECIPE_CANDIDATE_ID
            reason = (
                f"{BEST_RECIPE_CANDIDATE_ID} dev mIoU ({br_dev_miou:.6f}) > "
                f"{BASE_CANDIDATE_ID} ({s1_dev_miou:.6f})."
            )
        else:
            selected_parent = BASE_CANDIDATE_ID
            reason = (
                f"{BASE_CANDIDATE_ID} dev mIoU ({s1_dev_miou:.6f}) >= "
                f"{BEST_RECIPE_CANDIDATE_ID} ({br_dev_miou:.6f})."
            )

    runs_path = Path(runs_json)
    spec = load_spec(runs_path)
    updated_ids: list[str] = []
    for run_entry in spec.get("runs", []):
        rid = run_entry.get("run_id")
        if rid in FT2_RUN_IDS:
            run_entry["parent_run_id"] = selected_parent
            updated_ids.append(rid)

    if set(updated_ids) != set(FT2_RUN_IDS):
        raise KeyError(
            f"Missing ft2_* runs in {runs_path}; found {updated_ids}, expected {list(FT2_RUN_IDS)}"
        )

    validate_runs_data(spec)
    atomic_write_json(runs_path, spec)

    decision = {
        "selected_parent_run_id": selected_parent,
        "updated_runs": updated_ids,
        "candidates": {
            BASE_CANDIDATE_ID: {
                "status": s1_state.get("status"),
                "dev_miou": s1_dev_miou,
                "state_best_dev_miou": s1_state.get("best_dev_miou"),
            },
            BEST_RECIPE_CANDIDATE_ID: {
                "status": br_state.get("status"),
                "dev_miou": br_dev_miou,
                "state_best_dev_miou": br_state.get("best_dev_miou"),
            },
        },
        "reason": reason,
    }
    target_out = (
        Path(out_path) if out_path is not None else (art_dir / "ft2_parent_decision.json")
    )
    atomic_write_json(target_out, decision)
    return decision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve parent_run_id for ft2_* runs from dev evaluation results."
    )
    parser.add_argument("--runs-json", type=Path, default=Path("runs.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        decision = resolve_ft2_parent(
            runs_json=args.runs_json,
            artifacts_dir=args.artifacts_dir,
            out_path=args.out,
        )
        print(
            f"Resolved ft2 parent_run_id -> {decision['selected_parent_run_id']} | "
            f"{decision['reason']}"
        )
        return 0
    except Exception as exc:
        print(f"RESOLVE FT2 PARENT ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
