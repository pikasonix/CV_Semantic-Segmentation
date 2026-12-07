"""Apply D12 Dependency Gate decision to bm_segformer_b2_best_recipe only (P3A.3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


TARGET_RUN_ID = "bm_segformer_b2_best_recipe"


def apply_gate_decision(
    gate_decision_path: Path | str | None = None,
    runs_json: Path | str = Path("runs.json"),
    artifacts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Update bm_segformer_b2_best_recipe in runs.json and mark skipped if use_best_recipe=false."""
    _ensure_repo_root()
    from scripts.validate_runs import validate_runs_data
    from seg_core.runs_io import (
        atomic_write_json,
        get_artifacts_dir,
        load_spec,
        update_state,
    )

    art_dir = get_artifacts_dir(artifacts_dir)
    gd_path = (
        Path(gate_decision_path)
        if gate_decision_path is not None
        else (art_dir / "gate_decision.json")
    )
    if not gd_path.exists():
        raise FileNotFoundError(f"Gate decision file not found: {gd_path}")

    decision = json.loads(gd_path.read_text(encoding="utf-8"))
    use_best_recipe = bool(decision["use_best_recipe"])
    recipe = decision.get("recipe", {})
    for req_key in ("loss_type", "aug_mode", "img_size"):
        if req_key not in recipe:
            raise KeyError(f"Missing '{req_key}' in gate decision recipe: {gd_path}")

    runs_path = Path(runs_json)
    spec = load_spec(runs_path)

    updated_target = False
    for run_entry in spec.get("runs", []):
        if run_entry.get("run_id") == TARGET_RUN_ID:
            run_entry["loss_type"] = str(recipe["loss_type"])
            run_entry["aug_mode"] = str(recipe["aug_mode"])
            run_entry["img_size"] = int(recipe["img_size"])
            updated_target = True
            break

    if not updated_target:
        raise KeyError(f"Run '{TARGET_RUN_ID}' not found in {runs_path}")

    # Validate updated spec (also guarantees ft2_* and parent_run_id invariants remain intact)
    validate_runs_data(spec)
    atomic_write_json(runs_path, spec)

    if not use_best_recipe:
        update_state(TARGET_RUN_ID, {"status": "skipped"}, artifacts_dir=art_dir)

    return {
        "target_run_id": TARGET_RUN_ID,
        "use_best_recipe": use_best_recipe,
        "applied_recipe": {
            "loss_type": str(recipe["loss_type"]),
            "aug_mode": str(recipe["aug_mode"]),
            "img_size": int(recipe["img_size"]),
        },
        "marked_skipped": not use_best_recipe,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply gate_decision.json to bm_segformer_b2_best_recipe in runs.json."
    )
    parser.add_argument("--gate-decision", type=Path, default=None)
    parser.add_argument("--runs-json", type=Path, default=Path("runs.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        res = apply_gate_decision(
            gate_decision_path=args.gate_decision,
            runs_json=args.runs_json,
            artifacts_dir=args.artifacts_dir,
        )
        print(json.dumps(res, indent=2))
        return 0
    except Exception as exc:
        print(f"APPLY GATE ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
