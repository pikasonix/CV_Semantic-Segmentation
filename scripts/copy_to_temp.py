"""Đồng bộ dataset từ /kaggle/input sang /kaggle/temp/voc_sbd khi cần."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def get_gpu_utilization() -> float | None:
    """Truy vấn % sử dụng GPU qua nvidia-smi, hoặc trả về None nếu không khả dụng."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        return float(lines[0])
    except Exception:
        return None


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def sync_to_temp(
    src: Path,
    dst: Path,
    force: bool = False,
    gpu_util: float | None = None,
    util_threshold: float = 70.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Copy dataset sang thư mục temp nếu được ép buộc hoặc GPU utilization thấp hơn ngưỡng."""
    if not src.exists():
        return {"synced": False, "reason": "src_missing", "src": str(src), "dst": str(dst)}

    if gpu_util is None and not force:
        gpu_util = get_gpu_utilization()

    should_sync = force or (gpu_util is not None and gpu_util < util_threshold)
    if not should_sync:
        return {
            "synced": False,
            "reason": "gpu_util_ok",
            "gpu_util": gpu_util,
            "src": str(src),
            "dst": str(dst),
        }

    needed_bytes = _dir_size_bytes(src)
    dst_parent = dst.parent if dst.parent.exists() else Path(".")
    free_bytes = shutil.disk_usage(dst_parent).free
    if free_bytes < needed_bytes:
        raise RuntimeError(
            f"Insufficient disk space at '{dst_parent}': "
            f"need {needed_bytes} bytes, free {free_bytes} bytes"
        )

    if dry_run:
        return {
            "synced": False,
            "dry_run": True,
            "would_sync": True,
            "needed_bytes": needed_bytes,
            "free_bytes": free_bytes,
            "src": str(src),
            "dst": str(dst),
        }

    t0 = time.monotonic()
    shutil.copytree(src, dst, dirs_exist_ok=True)
    elapsed_sec = round(time.monotonic() - t0, 4)
    return {
        "synced": True,
        "needed_bytes": needed_bytes,
        "free_bytes": free_bytes,
        "elapsed_sec": elapsed_sec,
        "src": str(src),
        "dst": str(dst),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync dataset to fast local temp storage.")
    parser.add_argument("--src", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--dst", type=Path, default=Path("/kaggle/temp/voc_sbd"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--gpu-util", type=float, default=None)
    parser.add_argument("--util-threshold", type=float, default=70.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = sync_to_temp(
        src=args.src,
        dst=args.dst,
        force=args.force,
        gpu_util=args.gpu_util,
        util_threshold=args.util_threshold,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
