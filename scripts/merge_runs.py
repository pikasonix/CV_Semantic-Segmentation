"""Merge static runs.json spec with multiple per-run state directories (D6)."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

STATUS_PRIORITY = {
    "done": 4,
    "running": 3,
    "failed": 2,
    "skipped": 2,
    "pending": 1,
}


def _find_state_file(state_dir: Path, run_id: str) -> Path | None:
    """Locate state.json under <dir>/runs/<run_id>/state.json or <dir>/<run_id>/state.json."""
    cand_nested = state_dir / "runs" / run_id / "state.json"
    if cand_nested.exists():
        return cand_nested
    cand_direct = state_dir / run_id / "state.json"
    if cand_direct.exists():
        return cand_direct
    return None


def _state_sort_key(state: dict[str, Any]) -> tuple[int, int, float]:
    last_ep = int(state.get("last_epoch", -1))
    prio = STATUS_PRIORITY.get(str(state.get("status", "pending")), 0)
    wall = float(state.get("elapsed_wall_sec") or 0.0)
    return (last_ep, prio, wall)


def merge_runs(
    spec_path: Path,
    state_dirs: list[Path],
    out_path: Path,
) -> dict[str, Any]:
    """Merge static runs.json with per-run state.json across multiple state directories."""
    _ensure_repo_root()
    from seg_core.runs_io import atomic_write_json, default_state, load_spec

    spec = load_spec(spec_path)
    defaults = spec.get("defaults", {})
    merged_runs: list[dict[str, Any]] = []

    for raw_run in spec.get("runs", []):
        run_id = raw_run["run_id"]
        resolved = {**defaults, **raw_run}

        candidates: list[tuple[Path, dict[str, Any]]] = []
        for sdir in state_dirs:
            sfile = _find_state_file(sdir, run_id)
            if sfile is not None:
                loaded = json.loads(sfile.read_text(encoding="utf-8"))
                state_obj = {**default_state(run_id), **loaded, "run_id": run_id}
                candidates.append((sfile, state_obj))

        if not candidates:
            chosen_state = default_state(run_id)
        elif len(candidates) == 1:
            chosen_state = candidates[0][1]
        else:
            best_file, chosen_state = max(candidates, key=lambda item: _state_sort_key(item[1]))
            epochs_str = ", ".join(
                f"{p} (last_epoch={st.get('last_epoch', -1)})" for p, st in candidates
            )
            msg = (
                f"Duplicate state for run '{run_id}' across state dirs [{epochs_str}]; "
                f"selected {best_file}"
            )
            warnings.warn(msg, stacklevel=2)
            print(f"WARNING: {msg}", file=sys.stderr)

        merged_runs.append({**resolved, "state": chosen_state})

    merged = {
        "defaults": defaults,
        "runs": merged_runs,
    }
    atomic_write_json(out_path, merged)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge runs.json with multiple state directories.")
    parser.add_argument("--spec", type=Path, default=Path("runs.json"))
    parser.add_argument("--state-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    _ensure_repo_root()
    from seg_core.runs_io import get_artifacts_dir

    out_path = args.out if args.out is not None else (get_artifacts_dir() / "runs_merged.json")
    merged = merge_runs(spec_path=args.spec, state_dirs=args.state_dirs, out_path=out_path)
    print(f"Merged {len(merged['runs'])} runs -> {out_path}")


if __name__ == "__main__":
    main()
