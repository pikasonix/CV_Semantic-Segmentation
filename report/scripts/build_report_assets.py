"""Tạo hình ảnh cho báo cáo (copy fig1..fig4 và vẽ mới fig5, fig6 ở 300 DPI)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
REPORT_DIR = REPO_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"

STATIC_PLOTS = (
    "fig1_qualitative_grid.png",
    "fig2_per_class_iou.png",
    "fig3_confusion_matrix.png",
    "fig4_top6_failures.png",
)

ARCH_CURVES: tuple[dict[str, Any], ...] = (
    {
        "run_id": "bm_segformer_b2_s1",
        "label": "SegFormer-B2 (seed 42)",
        "color": "#d95f02",
        "linestyle": "-",
        "marker": "o",
        "annot_offset": (1.0, 1.3),
    },
    {
        "run_id": "bm_unet_mit_b2_s1",
        "label": "U-Net (MiT-B2, seed 42)",
        "color": "#7570b3",
        "linestyle": "-",
        "marker": "s",
        "annot_offset": (-8.5, 2.0),
    },
    {
        "run_id": "bm_deeplabv3p_r50_s1",
        "label": "DeepLabv3+ (ResNet-50, seed 42)",
        "color": "#1b9e77",
        "linestyle": "--",
        "marker": "^",
        "annot_offset": (-14.5, 0.9),
    },
    {
        "run_id": "bm_segformer_b0_s1",
        "label": "SegFormer-B0 (seed 42)",
        "color": "#e7298a",
        "linestyle": "-.",
        "marker": "D",
        "annot_offset": (-9.5, -13.5),
    },
    {
        "run_id": "bm_unet_r34_s1",
        "label": "U-Net (ResNet-34, seed 42)",
        "color": "#4c72b0",
        "linestyle": ":",
        "marker": "v",
        "annot_offset": (-6.0, -7.2),
    },
)


def copy_existing_plots() -> list[Path]:
    """Copy fig1..fig4 từ artifacts/plots/ sang report/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for fname in STATIC_PLOTS:
        src = PLOTS_DIR / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing source plot: {src}")
        dst = FIGURES_DIR / fname
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def generate_fig5_learning_curves(out_path: Path, dpi: int = 300) -> Path:
    """Vẽ đường cong Training Loss và Internal Dev mIoU qua 40 epoch của 5 kiến trúc."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax_loss, ax_miou) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=dpi)

    for cfg in ARCH_CURVES:
        log_path = ARTIFACTS_DIR / "runs" / cfg["run_id"] / "train_log.jsonl"
        if not log_path.is_file():
            raise FileNotFoundError(f"Missing training log: {log_path}")

        records = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        epochs = [int(r["epoch"]) for r in records]
        losses = [float(r["train_loss"]) for r in records]
        mious = [float(r["dev_miou"]) * 100.0 for r in records]

        ax_loss.plot(
            epochs,
            losses,
            label=cfg["label"],
            color=cfg["color"],
            linestyle=cfg["linestyle"],
            linewidth=2.0,
        )
        ax_miou.plot(
            epochs,
            mious,
            label=cfg["label"],
            color=cfg["color"],
            linestyle=cfg["linestyle"],
            linewidth=2.0,
        )

        best_idx = int(np.argmax(mious))
        best_ep = epochs[best_idx]
        best_val = mious[best_idx]
        ax_miou.scatter(
            [best_ep],
            [best_val],
            color=cfg["color"],
            marker=cfg["marker"],
            s=52,
            zorder=5,
            edgecolors="white",
            linewidths=0.8,
        )
        dx, dy = cfg["annot_offset"]
        ax_miou.annotate(
            f"Ep {best_ep}: {best_val:.2f}%",
            xy=(best_ep, best_val),
            xytext=(best_ep + dx, best_val + dy),
            fontsize=8.2,
            fontweight="bold",
            color=cfg["color"],
            arrowprops={
                "arrowstyle": "-",
                "color": cfg["color"],
                "lw": 0.8,
                "alpha": 0.7,
            },
        )

    ax_loss.set_title("Đường cong Training Loss qua 40 epoch", fontsize=11.5, fontweight="bold", pad=10)
    ax_loss.set_xlabel("Epoch", fontsize=10)
    ax_loss.set_ylabel("Training Loss (CE + 0.5·Dice)", fontsize=10)
    ax_loss.set_xlim(1, 40)
    ax_loss.set_ylim(0.0, 2.15)
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    ax_miou.set_title(
        "Validation mIoU trên Internal Dev (500 ảnh, Raw) qua 40 epoch",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_miou.set_xlabel("Epoch", fontsize=10)
    ax_miou.set_ylabel("Internal Dev mIoU (%)", fontsize=10)
    ax_miou.set_xlim(1, 41)
    ax_miou.set_ylim(20, 88)
    ax_miou.grid(True, linestyle="--", alpha=0.35)
    ax_miou.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Tốc độ hội tụ của 5 kiến trúc trên PASCAL VOC 2012 + SBD (512×512, FP16 AMP)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def generate_fig6_pareto_tradeoff(out_path: Path, dpi: int = 300) -> Path:
    """Vẽ biểu đồ VOC val Post mIoU (%) theo FP16 FPS (1x Tesla T4) kèm đường biên Pareto."""
    bench = json.loads((ARTIFACTS_DIR / "benchmark.json").read_text(encoding="utf-8"))
    speed = json.loads((ARTIFACTS_DIR / "speed_benchmark.json").read_text(encoding="utf-8"))

    rows_by_model: dict[str, dict[str, Any]] = {}
    for row in bench.get("main_table", []):
        rows_by_model[row["model_name"]] = row
    for row in bench.get("extra_rows", []):
        if row.get("status") == "done":
            rows_by_model[row["model_name"]] = row

    order = [
        "segformer_b0",
        "unet_r34",
        "deeplabv3plus_r50",
        "unet_mit_b2",
        "segformer_b2",
    ]
    colors = {
        "segformer_b0": "#e7298a",
        "unet_r34": "#4c72b0",
        "deeplabv3plus_r50": "#1b9e77",
        "unet_mit_b2": "#7570b3",
        "segformer_b2": "#d95f02",
    }
    offsets = {
        "segformer_b0": (-31.5, -0.35),
        "unet_r34": (-28.0, -1.55),
        "deeplabv3plus_r50": (-13.0, 2.0),
        "unet_mit_b2": (3.2, -1.3),
        "segformer_b2": (3.2, 0.7),
    }

    points: list[dict[str, Any]] = []
    for mname in order:
        row = rows_by_model[mname]
        sp = speed["models"][mname]
        miou_post = float(row["post"]["miou_mean"]) * 100.0
        fps_fp16 = float(sp["fp16"]["fps"])
        params_m = float(sp["params_m"])
        gflops = float(sp["gflops"])
        vram_fp16 = float(sp["fp16"]["peak_vram_mb"])
        points.append(
            {
                "model_name": mname,
                "label": row["label"],
                "miou": miou_post,
                "fps": fps_fp16,
                "params_m": params_m,
                "gflops": gflops,
                "vram": vram_fp16,
            }
        )

    # Tính đường biên Pareto (tối đa hóa đồng thời cả FPS và mIoU)
    pareto: list[dict[str, Any]] = []
    sorted_by_fps = sorted(points, key=lambda p: p["fps"], reverse=True)
    best_miou_so_far = -1.0
    for pt in sorted_by_fps:
        if pt["miou"] >= best_miou_so_far:
            pareto.append(pt)
            best_miou_so_far = pt["miou"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=dpi)

    # Đường biên Pareto
    ax.plot(
        [p["fps"] for p in pareto],
        [p["miou"] for p in pareto],
        linestyle="--",
        color="#334155",
        linewidth=1.6,
        alpha=0.75,
        label="Đường biên Pareto (mIoU vs. FPS)",
        zorder=2,
    )

    for pt in points:
        mname = pt["model_name"]
        # Kích thước bong bóng tỷ lệ theo params_m (có sàn tối thiểu để thấy rõ 3.72M)
        bubble_size = max(140.0, pt["params_m"] * 28.0)
        ax.scatter(
            [pt["fps"]],
            [pt["miou"]],
            s=bubble_size,
            color=colors[mname],
            alpha=0.85,
            edgecolors="#0f172a",
            linewidths=1.2,
            zorder=4,
        )
        dx, dy = offsets[mname]
        text = (
            f"{pt['label']}\n"
            f"mIoU: {pt['miou']:.2f}% | {pt['fps']:.1f} FPS\n"
            f"{pt['params_m']:.2f}M · {pt['gflops']:.1f} GFLOPs · {pt['vram']:.0f} MB"
        )
        ax.annotate(
            text,
            xy=(pt["fps"], pt["miou"]),
            xytext=(pt["fps"] + dx, pt["miou"] + dy),
            fontsize=8.3,
            fontweight="bold" if mname in {"segformer_b0", "unet_mit_b2", "segformer_b2"} else "normal",
            color="#0f172a",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": colors[mname],
                "alpha": 0.92,
                "lw": 1.1,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": colors[mname],
                "lw": 1.0,
            },
            zorder=5,
        )

    ax.set_title(
        "Đánh đổi Độ chính xác (VOC val Post mIoU) và Tốc độ (FPS FP16 trên 1× Tesla T4)\n"
        "Kích thước bóng tỷ lệ với số tham số (Params M); GFLOPs đo bằng torch FlopCounterMode (≈ 2× GMACs)",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Tốc độ suy luận FP16 (FPS, batch = 1, 512×512)", fontsize=10)
    ax.set_ylabel("VOC 2012 val Post mIoU (%)", fontsize=10)
    ax.set_xlim(22, 102)
    ax.set_ylim(69.8, 83.4)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=9.0, frameon=True, facecolor="white")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def main() -> int:
    copied = copy_existing_plots()
    fig5 = generate_fig5_learning_curves(FIGURES_DIR / "fig5_learning_curves.png", dpi=300)
    fig6 = generate_fig6_pareto_tradeoff(FIGURES_DIR / "fig6_pareto_tradeoff.png", dpi=300)
    print("Copied static figures:", [p.name for p in copied])
    print("Generated:", fig5.name, fig6.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
