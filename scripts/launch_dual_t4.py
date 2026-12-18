"""Trình chạy song song trên 2 GPU T4, xử lý tuần tự hàng đợi cho từng GPU (P2.6)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def parse_run_list(raw: str) -> list[str]:
    """Tách chuỗi run_id phân cách bởi dấu phẩy thành danh sách sạch."""
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_train_command(
    run_id: str,
    python_exe: str,
    args: argparse.Namespace,
) -> list[str]:
    """Tạo lệnh CLI gọi train.py với --num-workers 2 bắt buộc."""
    cmd = [
        python_exe,
        "train.py",
        "--run-id",
        run_id,
        "--num-workers",
        "2",
        "--runs-path",
        str(args.runs_path),
        "--data-dir",
        str(args.data_dir),
        "--init",
        str(args.init),
    ]
    if args.artifacts_dir is not None:
        cmd.extend(["--artifacts-dir", str(args.artifacts_dir)])
    if args.pretrained_dir is not None:
        cmd.extend(["--pretrained-dir", str(args.pretrained_dir)])
    if args.max_wall_hours is not None:
        cmd.extend(["--max-wall-hours", str(args.max_wall_hours)])
    if args.hf_repo_id:
        cmd.extend(["--hf-repo-id", str(args.hf_repo_id)])
    if args.resume:
        cmd.append("--resume")
    if args.dry_run_sync:
        cmd.append("--dry-run-sync")
    if args.allow_batch4_fallback:
        cmd.append("--allow-batch4-fallback")
    if args.allow_sbd_control_fallback:
        cmd.append("--allow-sbd-control-fallback")
    return cmd


def plan_dual_t4_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Lập kế hoạch thực thi có thứ tự cho từng GPU."""
    jobs: list[dict[str, Any]] = []
    for gpu_idx, raw_runs in ((0, args.gpu0_runs), (1, args.gpu1_runs)):
        run_ids = parse_run_list(raw_runs)
        if not run_ids:
            continue
        cmds = [build_train_command(rid, sys.executable, args) for rid in run_ids]
        jobs.append(
            {
                "gpu_idx": gpu_idx,
                "cuda_visible_devices": str(gpu_idx),
                "run_ids": run_ids,
                "commands": cmds,
            }
        )
    return jobs


def _run_gpu_queue(
    gpu_idx: int,
    run_ids: list[str],
    commands: list[list[str]],
    log_dir: Path,
    results: dict[int, int],
    per_run_timeout: float | None = None,
    terminate_grace_sec: float = 30.0,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"gpu{gpu_idx}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env["HF_SYNC_SKIP_SQUASH"] = "1"

    exit_code = 0
    with log_file.open("a", encoding="utf-8") as lf:
        for rid, cmd in zip(run_ids, commands, strict=True):
            lf.write(f"=== [GPU {gpu_idx}] START {rid}: {' '.join(cmd)} ===\n")
            lf.flush()
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
            )
            timed_out = False
            try:
                returncode = proc.wait(timeout=per_run_timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                lf.write(
                    f"[WATCHDOG] [GPU {gpu_idx}] {rid} exceeded timeout "
                    f"({per_run_timeout:.1f}s); sending terminate()...\n"
                )
                lf.flush()
                proc.terminate()
                try:
                    proc.wait(timeout=terminate_grace_sec)
                except subprocess.TimeoutExpired:
                    lf.write(
                        f"[WATCHDOG] [GPU {gpu_idx}] {rid} did not exit after "
                        f"{terminate_grace_sec:.1f}s; sending kill()...\n"
                    )
                    lf.flush()
                    proc.kill()
                    proc.wait()
                returncode = proc.returncode if proc.returncode not in (None, 0) else 124

            suffix = " (watchdog_timeout)" if timed_out else ""
            lf.write(f"=== [GPU {gpu_idx}] END {rid} exit={returncode}{suffix} ===\n")
            lf.flush()
            if returncode != 0:
                exit_code = returncode
                break
    results[gpu_idx] = exit_code


def launch_dual_t4(
    args: argparse.Namespace,
    per_run_timeout: float | None = None,
    terminate_grace_sec: float = 30.0,
) -> int:
    """Chạy các hàng đợi trên 2 GPU (hoặc in kế hoạch nếu bật dry-run)."""
    jobs = plan_dual_t4_jobs(args)
    if args.dry_run:
        for job in jobs:
            for rid, cmd in zip(job["run_ids"], job["commands"], strict=True):
                print(
                    f"[DRY-RUN] CUDA_VISIBLE_DEVICES={job['cuda_visible_devices']} "
                    f"run_id={rid} cmd={' '.join(cmd)}"
                )
        return 0

    if not jobs:
        print("No runs specified for --gpu0-runs or --gpu1-runs.")
        return 0

    _ensure_repo_root()
    from seg_core.runs_io import get_artifacts_dir

    art_dir = get_artifacts_dir(args.artifacts_dir)
    log_dir = art_dir / "logs"
    resolved_timeout = per_run_timeout
    if resolved_timeout is None and args.max_wall_hours is not None:
        resolved_timeout = float(args.max_wall_hours) * 3600.0 + 1800.0

    results: dict[int, int] = {}
    threads: list[threading.Thread] = []

    for job in jobs:
        t = threading.Thread(
            target=_run_gpu_queue,
            args=(
                job["gpu_idx"],
                job["run_ids"],
                job["commands"],
                log_dir,
                results,
                resolved_timeout,
                terminate_grace_sec,
            ),
            name=f"gpu-{job['gpu_idx']}-worker",
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    for code in results.values():
        if code != 0:
            return code
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch training runs across 2 T4 GPUs.")
    parser.add_argument("--gpu0-runs", type=str, default="")
    parser.add_argument("--gpu1-runs", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--init", choices=["random", "local", "online"], default="local")
    parser.add_argument("--pretrained-dir", type=Path, default=None)
    parser.add_argument("--max-wall-hours", type=float, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run-sync", action="store_true")
    parser.add_argument("--allow-batch4-fallback", action="store_true")
    parser.add_argument("--allow-sbd-control-fallback", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return launch_dual_t4(args)


if __name__ == "__main__":
    raise SystemExit(main())
