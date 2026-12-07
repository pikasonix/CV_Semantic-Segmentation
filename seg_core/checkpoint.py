"""Atomic checkpoints, RNG state capture/restore, and resume helpers (P2.3)."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from seg_core.hf_sync import download_last_sync_from_hub


def cleanup_stale_tmp(directory: Path | str) -> list[Path]:
    """Remove leftover *.tmp files inside directory on startup."""
    root = Path(directory)
    if not root.exists():
        return []
    removed: list[Path] = []
    for tmp_file in root.glob("*.tmp"):
        if tmp_file.is_file():
            tmp_file.unlink(missing_ok=True)
            removed.append(tmp_file)
    return removed


def save_checkpoint_atomic(obj: Any, filepath: Path | str) -> Path:
    """Atomically save checkpoint via <filepath>.tmp -> flush -> os.fsync -> os.replace."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")
    try:
        with tmp_path.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, Torch CPU, and Torch CUDA RNG states."""
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch_cpu": torch.random.get_rng_state(),
        "rng_torch_cuda": cuda_states,
    }


def _to_cpu_byte_tensor(state: Any) -> torch.ByteTensor:
    if isinstance(state, torch.Tensor):
        return state.detach().to(dtype=torch.uint8, device="cpu").contiguous()
    return torch.as_tensor(state, dtype=torch.uint8, device="cpu").contiguous()


def restore_rng_states(ckpt: dict[str, Any]) -> None:
    """Restore Python, NumPy, Torch CPU, and Torch CUDA RNG states from checkpoint."""
    if ckpt.get("rng_python") is not None:
        random.setstate(ckpt["rng_python"])
    if ckpt.get("rng_numpy") is not None:
        np.random.set_state(ckpt["rng_numpy"])
    if ckpt.get("rng_torch_cpu") is not None:
        torch.random.set_rng_state(_to_cpu_byte_tensor(ckpt["rng_torch_cpu"]))
    if torch.cuda.is_available() and ckpt.get("rng_torch_cuda") is not None:
        raw_cuda = ckpt["rng_torch_cuda"]
        if isinstance(raw_cuda, (list, tuple)):
            n_devs = min(len(raw_cuda), torch.cuda.device_count())
            for idx in range(n_devs):
                if raw_cuda[idx] is not None:
                    torch.cuda.set_rng_state(_to_cpu_byte_tensor(raw_cuda[idx]), device=idx)
        else:
            torch.cuda.set_rng_state(_to_cpu_byte_tensor(raw_cuda))


def save_last_checkpoint(
    filepath: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_miou: float | None,
    nan_rollbacks: int,
    lr_scale: float,
    elapsed_wall_sec: float,
) -> Path:
    """Save full resumable training state to last.pt atomically."""
    rng_states = capture_rng_states()
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best_miou": best_miou,
        "nan_rollbacks": int(nan_rollbacks),
        "lr_scale": float(lr_scale),
        "elapsed_wall_sec": float(elapsed_wall_sec),
        **rng_states,
    }
    return save_checkpoint_atomic(payload, filepath)


def save_best_checkpoint(model: nn.Module, filepath: Path | str) -> Path:
    """Save best.pt containing strictly model.state_dict() for weights_only=True loading."""
    return save_checkpoint_atomic(model.state_dict(), filepath)


def load_checkpoint_for_resume(
    run_dir: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    map_location: str | torch.device = "cpu",
    repo_id: str | None = None,
    run_id: str | None = None,
    offline: bool | None = None,
    dry_run: bool = False,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load last.pt from disk (or HF Hub fallback) and restore training + RNG states."""
    run_path = Path(run_dir)
    last_pt = run_path / "last.pt"

    if not last_pt.exists():
        if repo_id and run_id and not dry_run:
            download_last_sync_from_hub(
                run_id=run_id,
                dest=last_pt,
                repo_id=repo_id,
                offline=offline,
            )
        else:
            raise FileNotFoundError(f"Resume checkpoint not found on disk: {last_pt}")

    # Always load last.pt onto CPU first to avoid pushing extra RNG/optimizer tensors to VRAM
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)

    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng:
        restore_rng_states(ckpt)

    return ckpt
