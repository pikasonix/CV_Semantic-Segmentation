"""Single-GPU speed, Peak VRAM, Params, and FlopCounterMode GFLOPs benchmark (P3B.3)."""

from __future__ import annotations

import os

# Enforce single-GPU execution by default before importing torch
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


DEFAULT_MODELS: tuple[str, ...] = (
    "unet_r34",
    "deeplabv3plus_r50",
    "segformer_b0",
    "segformer_b2",
    "unet_mit_b2",
)
GFLOPS_NOTE = "FlopCounterMode FLOPs (~2x GMACs)"


def _measure_branch(
    model: torch.nn.Module,
    x: torch.Tensor,
    torch_device: torch.device,
    use_fp16: bool,
    warmup_iters: int,
    measure_iters: int,
    use_perf_counter: bool,
) -> dict[str, Any]:
    """Benchmark either FP32 or FP16 branch with isolated peak VRAM reset."""
    is_cuda = torch_device.type == "cuda" and torch.cuda.is_available()
    amp_enabled = bool(use_fp16 and is_cuda)

    if is_cuda:
        torch.cuda.synchronize(torch_device)
        torch.cuda.reset_peak_memory_stats(torch_device)

    model.eval()
    with torch.inference_mode():
        for _ in range(warmup_iters):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _ = model(x)
        if is_cuda:
            torch.cuda.synchronize(torch_device)

        if use_perf_counter or not is_cuda:
            t0 = time.perf_counter()
            for _ in range(measure_iters):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    _ = model(x)
            if is_cuda:
                torch.cuda.synchronize(torch_device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        else:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(measure_iters):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    _ = model(x)
            end_ev.record()
            torch.cuda.synchronize(torch_device)
            elapsed_ms = float(start_ev.elapsed_time(end_ev))

    latency_ms = float(elapsed_ms / max(measure_iters, 1))
    fps = float(1000.0 / latency_ms) if latency_ms > 0 else 0.0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(torch_device) / (1024.0 * 1024.0))
        if is_cuda
        else None
    )
    return {
        "latency_ms": latency_ms,
        "fps": fps,
        "peak_vram_mb": peak_vram_mb,
        "warmup_iters": int(warmup_iters),
        "measure_iters": int(measure_iters),
    }


def _count_flops(model: torch.nn.Module, x: torch.Tensor) -> float:
    """Measure forward FLOPs using torch.utils.flop_counter.FlopCounterMode."""
    model.eval()
    flop_counter = FlopCounterMode(display=False)
    with torch.inference_mode(), flop_counter:
        _ = model(x)
    total_flops = float(flop_counter.get_total_flops())
    return total_flops / 1e9


def run_speed_benchmark(
    models: list[str] | tuple[str, ...] = DEFAULT_MODELS,
    img_size: int = 512,
    warmup_iters: int = 60,
    measure_iters: int = 300,
    device: str | torch.device | None = None,
    configs_dir: Path | str = Path("configs"),
    artifacts_dir: Path | str | None = None,
    out_path: Path | str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run speed, VRAM, params, and GFLOPs benchmark for all requested models."""
    _ensure_repo_root()
    from seg_core.constants import NUM_CLASSES
    from seg_core.models import build_model
    from seg_core.runs_io import atomic_write_json, get_artifacts_dir

    if smoke:
        warmup_iters = 3
        measure_iters = 5
        if device is None:
            device = "cpu"

    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    is_cuda = torch_device.type == "cuda" and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(torch_device) if is_cuda else "cpu"
    cuda_version = torch.version.cuda if is_cuda else None

    results_by_model: dict[str, dict[str, Any]] = {}
    for model_name in models:
        model = build_model(
            model_name=model_name,
            num_classes=NUM_CLASSES,
            init="random",
            configs_dir=configs_dir,
        )
        model.to(torch_device)
        model.eval()

        params = int(sum(p.numel() for p in model.parameters()))
        x = torch.randn(1, 3, int(img_size), int(img_size), device=torch_device)
        gflops = _count_flops(model, x)

        # Separate peak memory reset before FP32 branch
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(torch_device)
        fp32_res = _measure_branch(
            model=model,
            x=x,
            torch_device=torch_device,
            use_fp16=False,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            use_perf_counter=smoke or (not is_cuda),
        )

        fp16_res: dict[str, Any] | None = None
        if is_cuda and not smoke:
            # Separate peak memory reset before FP16 branch
            torch.cuda.reset_peak_memory_stats(torch_device)
            fp16_res = _measure_branch(
                model=model,
                x=x,
                torch_device=torch_device,
                use_fp16=True,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                use_perf_counter=False,
            )

        results_by_model[model_name] = {
            "model_name": model_name,
            "input_shape": [1, 3, int(img_size), int(img_size)],
            "params": params,
            "params_m": float(params / 1e6),
            "gflops": float(gflops),
            "gflops_note": GFLOPS_NOTE,
            "fp32": fp32_res,
            "fp16": fp16_res,
            "latency_ms": fp16_res["latency_ms"] if fp16_res else fp32_res["latency_ms"],
            "fps": fp16_res["fps"] if fp16_res else fp32_res["fps"],
            "peak_vram_mb": (
                fp16_res["peak_vram_mb"] if fp16_res else fp32_res["peak_vram_mb"]
            ),
        }

    report: dict[str, Any] = {
        "meta": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(torch_device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": cuda_version,
            "smoke": bool(smoke),
            "gflops_note": GFLOPS_NOTE,
        },
        "models": results_by_model,
    }

    art_dir = get_artifacts_dir(artifacts_dir)
    target_out = Path(out_path) if out_path is not None else (art_dir / "speed_benchmark.json")
    atomic_write_json(target_out, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-GPU inference speed, VRAM, and FlopCounterMode benchmark (P3B.3)."
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated list of model names.",
    )
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--warmup-iters", type=int, default=60)
    parser.add_argument("--measure-iters", type=int, default=300)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_list:
        print("BENCHMARK SPEED ERROR: --models cannot be empty.", file=sys.stderr)
        return 1
    try:
        report = run_speed_benchmark(
            models=model_list,
            img_size=args.img_size,
            warmup_iters=args.warmup_iters,
            measure_iters=args.measure_iters,
            device=args.device,
            configs_dir=args.configs_dir,
            artifacts_dir=args.artifacts_dir,
            out_path=args.out,
            smoke=args.smoke,
        )
        summary = {
            name: {
                "params_m": round(entry["params_m"], 2),
                "gflops": round(entry["gflops"], 2),
                "fp32_ms": round(entry["fp32"]["latency_ms"], 2),
                "fp16_ms": round(entry["fp16"]["latency_ms"], 2) if entry["fp16"] else None,
            }
            for name, entry in report["models"].items()
        }
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        print(f"BENCHMARK SPEED ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
