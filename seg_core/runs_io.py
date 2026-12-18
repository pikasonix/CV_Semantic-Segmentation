"""Đọc spec tĩnh runs.json và đọc/ghi atomic state.json cho từng run (D6)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_RUNS_PATH = Path("runs.json")

STATE_FIELDS_DEFAULT: dict[str, Any] = {
    "status": "pending",
    "best_dev_miou": None,
    "last_epoch": -1,
    "nan_rollbacks": 0,
    "lr_scale": 1.0,
    "it_per_sec": None,
    "platform": None,
    "gpu_name": None,
    "lib_versions": {},
    "recipe_deviation": None,
    "voc_val_evaluated": False,
    "elapsed_wall_sec": 0.0,
}


def get_artifacts_dir(artifacts_dir: Path | str | None = None) -> Path:
    """Xác định thư mục artifacts từ --artifacts-dir, SEG_ARTIFACTS_DIR hoặc 'artifacts'."""
    if artifacts_dir is not None:
        return Path(artifacts_dir)
    env_dir = os.environ.get("SEG_ARTIFACTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path("artifacts")


def load_spec(runs_path: Path | str = DEFAULT_RUNS_PATH) -> dict[str, Any]:
    """Đọc file spec tĩnh runs.json (chỉ đọc)."""
    path = Path(runs_path)
    if not path.exists():
        raise FileNotFoundError(f"Spec file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_run(run_id: str, runs_path: Path | str = DEFAULT_RUNS_PATH) -> dict[str, Any]:
    """Tổng hợp cấu hình của một run bằng cách gộp defaults với phần ghi đè riêng."""
    spec = load_spec(runs_path)
    defaults = spec.get("defaults", {})
    for raw_run in spec.get("runs", []):
        if raw_run.get("run_id") == run_id:
            return {**defaults, **raw_run}
    raise KeyError(f"Run ID '{run_id}' not found in {runs_path}")


def list_run_ids(runs_path: Path | str = DEFAULT_RUNS_PATH) -> list[str]:
    """Trả về danh sách run_id theo thứ tự trong runs.json."""
    spec = load_spec(runs_path)
    return [r["run_id"] for r in spec.get("runs", [])]


def run_dir_for(run_id: str, artifacts_dir: Path | str | None = None) -> Path:
    """Trả về đường dẫn thư mục artifacts/runs/<run_id>."""
    return get_artifacts_dir(artifacts_dir) / "runs" / run_id


def state_path_for(run_id: str, artifacts_dir: Path | str | None = None) -> Path:
    """Trả về đường dẫn artifacts/runs/<run_id>/state.json."""
    return run_dir_for(run_id, artifacts_dir) / "state.json"


def default_state(run_id: str) -> dict[str, Any]:
    """Khởi tạo dict state mặc định cho run với đầy đủ các trường theo D6."""
    state = dict(STATE_FIELDS_DEFAULT)
    state["lib_versions"] = {}
    state["run_id"] = run_id
    return state


def atomic_write_json(path: Path | str, data: Any) -> Path:
    """Ghi JSON atomic qua <path>.tmp -> flush -> fsync -> os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")
    payload = json.dumps(data, indent=2, sort_keys=False) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_state(run_id: str, artifacts_dir: Path | str | None = None) -> dict[str, Any]:
    """Đọc state.json của run, trả về giá trị mặc định nếu file chưa tồn tại."""
    path = state_path_for(run_id, artifacts_dir)
    base = default_state(run_id)
    if not path.exists():
        return base
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid state.json format in {path}")
    return {**base, **loaded, "run_id": run_id}


def write_state(
    run_id: str,
    state: dict[str, Any],
    artifacts_dir: Path | str | None = None,
) -> Path:
    """Ghi atomic toàn bộ state của run vào artifacts/runs/<run_id>/state.json."""
    merged = {**default_state(run_id), **state, "run_id": run_id}
    path = state_path_for(run_id, artifacts_dir)
    return atomic_write_json(path, merged)


def update_state(
    run_id: str,
    updates: dict[str, Any],
    artifacts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Đọc-sửa-ghi atomic state của run."""
    current = read_state(run_id, artifacts_dir)
    current.update(updates)
    write_state(run_id, current, artifacts_dir)
    return current
