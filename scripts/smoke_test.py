"""50-iteration smoke test measuring throughput, VRAM, GPU util, and ETA (P2.7)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def query_gpu_utilization() -> float | None:
    """Query GPU utilization (%) via NVML or nvidia-smi; return None if unavailable."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        val = float(util.gpu)
        pynvml.nvmlShutdown()
        return val
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        return float(lines[0]) if lines else None
    except Exception:
        return None


def run_smoke_test(
    model_name: str = "segformer_b0",
    iters: int = 50,
    batch_size: int | None = None,
    img_size: int | None = None,
    synthetic: bool = False,
    device: str | None = None,
    init: str | None = None,
    pretrained_dir: Path | str | None = None,
    configs_dir: Path | str = Path("configs"),
    artifacts_dir: Path | str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run N training iterations, measure throughput & VRAM, and write smoke_report.json."""
    _ensure_repo_root()
    from seg_core.constants import NUM_CLASSES
    from seg_core.losses import build_loss
    from seg_core.models import build_model, get_param_groups
    from seg_core.runs_io import atomic_write_json, get_artifacts_dir

    if model_name not in {"segformer_b0", "unet_r34"}:
        raise ValueError(f"smoke_test supports 'segformer_b0' or 'unet_r34', got '{model_name}'")
    if iters <= 0:
        raise ValueError(f"iters must be positive, got {iters}")

    resolved_bs = batch_size if batch_size is not None else (2 if synthetic else 8)
    resolved_size = img_size if img_size is not None else (64 if synthetic else 512)
    resolved_init = init if init is not None else ("random" if synthetic else "local")
    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = torch_device.type == "cuda"

    torch.manual_seed(seed)
    model = build_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        init=resolved_init,
        pretrained_dir=pretrained_dir,
        configs_dir=configs_dir,
    )
    model.to(torch_device)
    model.train()

    optimizer = torch.optim.AdamW(
        get_param_groups(model, encoder_lr=6e-5, decoder_lr=6e-4, weight_decay=0.01),
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = build_loss("ce_dice", loss_lambda=0.5)

    if use_amp:
        torch.cuda.reset_peak_memory_stats(torch_device)

    images = torch.randn(resolved_bs, 3, resolved_size, resolved_size, device=torch_device)
    targets = torch.randint(
        0, NUM_CLASSES, (resolved_bs, resolved_size, resolved_size), device=torch_device
    )

    util_samples: list[float] = []
    if use_amp:
        torch.cuda.synchronize(torch_device)
    t0 = time.monotonic()

    for step in range(iters):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if use_amp and (step == iters // 2 or step == iters - 1):
            u = query_gpu_utilization()
            if u is not None:
                util_samples.append(u)

    if use_amp:
        torch.cuda.synchronize(torch_device)
    elapsed_sec = max(1e-6, time.monotonic() - t0)
    it_per_sec = float(iters) / elapsed_sec

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(torch_device)) / (1024.0 * 1024.0)
        if use_amp
        else 0.0
    )
    gpu_util_pct: float | None = (
        float(sum(util_samples) / len(util_samples)) if util_samples else None
    )
    recommend_copy_to_temp = bool(gpu_util_pct is not None and gpu_util_pct < 70.0)

    # Estimate 40-epoch run duration (10,082 train_final images / 8 = 1,260 iters/epoch)
    iters_per_epoch_full = 10082 // max(1, resolved_bs)
    raw_40ep_hours = (40.0 * iters_per_epoch_full / max(1e-6, it_per_sec)) / 3600.0

    report: dict[str, Any] = {
        "model_name": model_name,
        "iters": int(iters),
        "batch_size": int(resolved_bs),
        "img_size": int(resolved_size),
        "synthetic": bool(synthetic),
        "device": str(torch_device),
        "elapsed_sec": round(elapsed_sec, 4),
        "it_per_sec": round(it_per_sec, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "gpu_util_pct": round(gpu_util_pct, 2) if gpu_util_pct is not None else None,
        "recommend_copy_to_temp": recommend_copy_to_temp,
        "est_40ep_hours_raw": round(raw_40ep_hours, 3),
        "est_40ep_hours_buffer_25pct": round(raw_40ep_hours * 1.25, 3),
        "est_40ep_hours_buffer_30pct": round(raw_40ep_hours * 1.30, 3),
    }

    art_dir = get_artifacts_dir(artifacts_dir)
    report_path = art_dir / "smoke_report.json"
    atomic_write_json(report_path, report)

    if recommend_copy_to_temp:
        print(
            f"RECOMMENDATION: GPU utilization {gpu_util_pct:.1f}% < 70%. "
            "Run `python scripts/copy_to_temp.py` before full training."
        )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="50-iteration training smoke test (P2.7).")
    parser.add_argument("--model", choices=["segformer_b0", "unet_r34"], default="segformer_b0")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--init", choices=["random", "local", "online"], default=None)
    parser.add_argument("--pretrained-dir", type=Path, default=None)
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_smoke_test(
        model_name=args.model,
        iters=args.iters,
        batch_size=args.batch_size,
        img_size=args.img_size,
        synthetic=args.synthetic,
        device=args.device,
        init=args.init,
        pretrained_dir=args.pretrained_dir,
        configs_dir=args.configs_dir,
        artifacts_dir=args.artifacts_dir,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
