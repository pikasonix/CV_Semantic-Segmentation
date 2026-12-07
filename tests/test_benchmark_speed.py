"""Tests for scripts/benchmark_speed.py (P3B.3, P3B.5)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.benchmark_speed import DEFAULT_MODELS, GFLOPS_NOTE, main


def test_benchmark_speed_smoke_cpu(tmp_path: Path) -> None:
    assert set(DEFAULT_MODELS) == {
        "unet_r34",
        "deeplabv3plus_r50",
        "segformer_b0",
        "segformer_b2",
        "unet_mit_b2",
    }

    out_file = tmp_path / "speed_benchmark.json"
    rc = main(
        [
            "--smoke",
            "--models",
            "segformer_b0,unet_r34",
            "--device",
            "cpu",
            "--artifacts-dir",
            str(tmp_path),
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    assert not (tmp_path / "speed_benchmark.json.tmp").exists()

    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["meta"]["gpu_name"] == "cpu"
    assert report["meta"]["smoke"] is True
    assert report["meta"]["gflops_note"] == GFLOPS_NOTE

    for m_name in ("segformer_b0", "unet_r34"):
        entry = report["models"][m_name]
        assert entry["params"] > 0
        assert entry["gflops"] > 0.0
        assert entry["gflops_note"] == "FlopCounterMode FLOPs (~2x GMACs)"
        assert entry["fp16"] is None
        assert entry["fp32"]["warmup_iters"] == 3
        assert entry["fp32"]["measure_iters"] == 5
        assert entry["fp32"]["latency_ms"] > 0.0
        assert entry["fp32"]["fps"] > 0.0
