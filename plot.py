"""Generate 4 publication plots and top6_failures.json from evaluation outputs (P3B.4)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from seg_core.constants import (  # noqa: E402
    IGNORE_INDEX,
    NUM_CLASSES,
    VOC_CLASSES,
    VOC_COLORMAP,
)
from seg_core.dataset import load_voc_image, load_voc_mask  # noqa: E402
from seg_core.metrics import metrics_from_confusion_matrix  # noqa: E402
from seg_core.runs_io import atomic_write_json, get_artifacts_dir, run_dir_for  # noqa: E402

MODEL_RUN_UNET_R34 = "bm_unet_r34_s1"
MODEL_RUN_DEEPLAB = "bm_deeplabv3p_r50_s1"
MODEL_RUN_SEGFORMER_B2 = "bm_segformer_b2_s1"

VOID_RGB = np.array([128, 128, 128], dtype=np.uint8)
ERROR_CORRECT_RGB = np.array([235, 235, 235], dtype=np.uint8)
ERROR_FP_RGB = np.array([220, 40, 40], dtype=np.uint8)
ERROR_FN_RGB = np.array([40, 100, 225], dtype=np.uint8)
ERROR_WRONG_FG_RGB = np.array([230, 130, 30], dtype=np.uint8)


def _load_split_items(data_dir: Path, split: str) -> list[dict[str, str]]:
    splits_path = data_dir / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits.json in data directory: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if split not in splits or not isinstance(splits[split], list) or len(splits[split]) == 0:
        raise ValueError(f"Missing or empty split '{split}' in {splits_path}")
    return splits[split]


def _resolve_item_path(rel_or_abs: str, data_dir: Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (data_dir / p)


def _has_post_branch(run_id: str, eval_split: str, art_dir: Path) -> bool:
    eval_dir = run_dir_for(run_id, art_dir) / f"eval_{eval_split}"
    cm_post = eval_dir / "per_image_cm_post.npy"
    masks_post = eval_dir / "masks_post"
    return cm_post.exists() and masks_post.is_dir() and any(masks_post.glob("*.png"))


def resolve_branch(
    branch_arg: str,
    eval_split: str,
    art_dir: Path,
    required_runs: tuple[str, ...] = (
        MODEL_RUN_UNET_R34,
        MODEL_RUN_DEEPLAB,
        MODEL_RUN_SEGFORMER_B2,
    ),
) -> str:
    """Resolve 'auto' to 'post' when masks_post/ + cm_post exist for required runs, else 'raw'."""
    if branch_arg not in {"auto", "post", "raw"}:
        raise ValueError(f"Unsupported branch '{branch_arg}'. Expected auto, post, or raw.")

    if branch_arg == "auto":
        if all(_has_post_branch(rid, eval_split, art_dir) for rid in required_runs):
            return "post"
        return "raw"

    if branch_arg == "post":
        missing = [rid for rid in required_runs if not _has_post_branch(rid, eval_split, art_dir)]
        if missing:
            raise FileNotFoundError(
                f"Branch 'post' requested for split '{eval_split}', "
                f"but masks_post/ or per_image_cm_post.npy missing for: {missing}"
            )
    return branch_arg


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Colorize VOC mask (0..20) with VOC_COLORMAP and void (255) in neutral gray."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask < NUM_CLASSES
    rgb[valid] = VOC_COLORMAP[mask[valid]]
    rgb[mask == IGNORE_INDEX] = VOID_RGB
    return rgb


def build_error_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Render error map: FP=red, FN=blue, wrong-foreground=orange, void(255)=gray."""
    h, w = target.shape
    err = np.empty((h, w, 3), dtype=np.uint8)
    err[:] = ERROR_CORRECT_RGB

    valid = target != IGNORE_INDEX
    fp_mask = valid & (target == 0) & (pred > 0)
    fn_mask = valid & (target > 0) & (pred == 0)
    wrong_fg = valid & (target > 0) & (pred > 0) & (pred != target)

    err[fp_mask] = ERROR_FP_RGB
    err[fn_mask] = ERROR_FN_RGB
    err[wrong_fg] = ERROR_WRONG_FG_RGB
    err[~valid] = VOID_RGB
    return err


def _load_cm_array(run_id: str, eval_split: str, branch: str, art_dir: Path) -> np.ndarray:
    cm_path = run_dir_for(run_id, art_dir) / f"eval_{eval_split}" / f"per_image_cm_{branch}.npy"
    if not cm_path.exists():
        raise FileNotFoundError(f"Missing confusion matrix file: {cm_path}")
    arr = np.load(cm_path)
    if arr.ndim != 3 or len(arr) == 0:
        raise ValueError(f"Invalid confusion matrix shape in {cm_path}: {arr.shape}")
    return arr


def _load_pred_mask(
    run_id: str,
    item_id: str,
    eval_split: str,
    branch: str,
    art_dir: Path,
) -> np.ndarray:
    mask_path = (
        run_dir_for(run_id, art_dir) / f"eval_{eval_split}" / f"masks_{branch}" / f"{item_id}.png"
    )
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing predicted mask: {mask_path}")
    return load_voc_mask(mask_path)


def plot_fig1_qualitative_grid(
    items: list[dict[str, str]],
    data_dir: Path,
    art_dir: Path,
    eval_split: str,
    branch: str,
    out_path: Path,
    dpi: int = 300,
    n_samples: int = 4,
) -> Path:
    """Fig 1: 5-column qualitative grid [Image | GT | U-Net R34 | DeepLabv3+ R50 | SegFormer-B2]."""
    # Select representative samples with the richest valid foreground class diversity
    scored: list[tuple[int, int, str]] = []
    for idx, item in enumerate(items):
        gt = load_voc_mask(_resolve_item_path(item["mask"], data_dir))
        fg_classes = int(np.sum((np.unique(gt) > 0) & (np.unique(gt) < NUM_CLASSES)))
        scored.append((fg_classes, -idx, item.get("id", f"{idx:06d}")))
    scored.sort(reverse=True)
    chosen_indices = sorted(-entry[1] for entry in scored[: min(n_samples, len(items))])

    n_rows_samples = len(chosen_indices)
    fig, axes = plt.subplots(
        nrows=n_rows_samples * 2,
        ncols=5,
        figsize=(16, max(4.2 * n_rows_samples, 4.5)),
        squeeze=False,
    )
    col_titles = [
        "Original Image",
        "Ground Truth (void=gray)",
        "U-Net (R34)",
        "DeepLabv3+ (R50)",
        "SegFormer-B2",
    ]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=10, fontweight="bold")

    model_runs = (MODEL_RUN_UNET_R34, MODEL_RUN_DEEPLAB, MODEL_RUN_SEGFORMER_B2)

    for s_idx, item_idx in enumerate(chosen_indices):
        item = items[item_idx]
        item_id = item.get("id", f"{item_idx:06d}")
        img_np = load_voc_image(_resolve_item_path(item["image"], data_dir))
        gt_mask = load_voc_mask(_resolve_item_path(item["mask"], data_dir))

        top_r = s_idx * 2
        bot_r = top_r + 1

        axes[top_r, 0].imshow(img_np)
        axes[top_r, 0].set_ylabel(item_id, fontsize=9, fontweight="bold")
        axes[top_r, 1].imshow(colorize_mask(gt_mask))

        axes[bot_r, 0].axis("off")
        axes[bot_r, 0].text(
            0.5,
            0.5,
            f"Sample {item_id}\nError Map row ->",
            ha="center",
            va="center",
            fontsize=8.5,
        )
        axes[bot_r, 1].axis("off")
        axes[bot_r, 1].text(
            0.5,
            0.5,
            "FP: Red | FN: Blue\nWrong FG: Orange\nVoid (255): Gray",
            ha="center",
            va="center",
            fontsize=8,
        )

        for m_offset, rid in enumerate(model_runs):
            col = 2 + m_offset
            pred = _load_pred_mask(rid, item_id, eval_split, branch, art_dir)
            axes[top_r, col].imshow(colorize_mask(pred))
            axes[bot_r, col].imshow(build_error_map(pred, gt_mask))

        for r in (top_r, bot_r):
            for c in range(5):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])

    fig.suptitle(
        f"Qualitative Comparison & Error Maps ({eval_split}, branch: {branch})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_fig2_per_class_iou(
    art_dir: Path,
    eval_split: str,
    branch: str,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Fig 2: Horizontal bar chart of 21-class IoU sorted low->high by SegFormer-B2."""
    cm_deeplab = _load_cm_array(MODEL_RUN_DEEPLAB, eval_split, branch, art_dir).sum(axis=0)
    cm_b2 = _load_cm_array(MODEL_RUN_SEGFORMER_B2, eval_split, branch, art_dir).sum(axis=0)

    iou_dl = metrics_from_confusion_matrix(cm_deeplab)["per_class_iou"] * 100.0
    iou_b2 = metrics_from_confusion_matrix(cm_b2)["per_class_iou"] * 100.0

    # Sort ascending by SegFormer-B2 IoU (NaNs placed first at -1)
    sort_keys = np.where(np.isnan(iou_b2), -1.0, iou_b2)
    order = np.argsort(sort_keys, kind="mergesort")

    labels = [VOC_CLASSES[i] for i in order]
    vals_b2 = [0.0 if math.isnan(float(iou_b2[i])) else float(iou_b2[i]) for i in order]
    vals_dl = [0.0 if math.isnan(float(iou_dl[i])) else float(iou_dl[i]) for i in order]
    is_na_b2 = [math.isnan(float(iou_b2[i])) for i in order]
    is_na_dl = [math.isnan(float(iou_dl[i])) for i in order]

    y = np.arange(NUM_CLASSES)
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, 9))
    bars_dl = ax.barh(
        y - height / 2, vals_dl, height=height, label="DeepLabv3+ (R50)", color="#4C72B0"
    )
    bars_b2 = ax.barh(y + height / 2, vals_b2, height=height, label="SegFormer-B2", color="#DD8452")

    for idx, bar in enumerate(bars_dl):
        txt = "N/A" if is_na_dl[idx] else f"{vals_dl[idx]:.1f}%"
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=7.5,
            color="#2c4673",
        )
    for idx, bar in enumerate(bars_b2):
        txt = "N/A" if is_na_b2[idx] else f"{vals_b2[idx]:.1f}%"
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=7.5,
            color="#8a441b",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("IoU (%)", fontsize=10)
    ax.set_title(
        f"Per-Class IoU (%): DeepLabv3+ R50 vs SegFormer-B2 ({eval_split}, branch: {branch})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_fig3_confusion_matrix(
    art_dir: Path,
    eval_split: str,
    branch: str,
    out_path: Path,
    dpi: int = 300,
    top_k_highlight: int = 5,
) -> Path:
    """Fig 3: 21x21 row-normalized confusion matrix heatmap with dynamic top highlights."""
    cm = _load_cm_array(MODEL_RUN_SEGFORMER_B2, eval_split, branch, art_dir).sum(axis=0)
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    ) * 100.0

    # Find top-K off-diagonal confusion pairs dynamically from data
    off_pairs: list[tuple[float, int, int]] = []
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            if r != c and cm_norm[r, c] > 0.0:
                off_pairs.append((float(cm_norm[r, c]), r, c))
    off_pairs.sort(reverse=True)
    top_pairs = off_pairs[:top_k_highlight]

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        cm_norm,
        ax=ax,
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        annot=True,
        fmt=".0f",
        annot_kws={"size": 6.5},
        xticklabels=VOC_CLASSES,
        yticklabels=VOC_CLASSES,
        cbar_kws={"label": "Row-Normalized (%)"},
    )

    for _, r, c in top_pairs:
        rect = mpatches.Rectangle(
            (c, r),
            1,
            1,
            fill=False,
            edgecolor="red",
            linewidth=2.0,
        )
        ax.add_patch(rect)

    pairs_str = ", ".join(
        f"{VOC_CLASSES[r]}->{VOC_CLASSES[c]} ({val:.1f}%)" for val, r, c in top_pairs
    )
    subtitle = f"Top confusions: {pairs_str}" if pairs_str else "No off-diagonal confusions"

    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("Ground Truth Class (void 255 filtered)", fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    ax.set_title(
        f"SegFormer-B2 Row-Normalized Confusion Matrix (%) ({eval_split}, branch: {branch})\n"
        f"{subtitle}",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_fig4_top6_failures(
    items: list[dict[str, str]],
    data_dir: Path,
    art_dir: Path,
    eval_split: str,
    branch: str,
    out_path: Path,
    json_out_path: Path,
    dpi: int = 300,
    top_k: int = 6,
) -> tuple[Path, dict[str, Any]]:
    """Fig 4: Top-6 lowest-mIoU failure cases for SegFormer-B2 + export top6_failures.json."""
    cms = _load_cm_array(MODEL_RUN_SEGFORMER_B2, eval_split, branch, art_dir)
    n_imgs = min(len(items), len(cms))

    ranked: list[tuple[int, float, int]] = []
    for idx in range(n_imgs):
        m = metrics_from_confusion_matrix(cms[idx])
        miou = float(m["miou"])
        is_nan = 1 if math.isnan(miou) else 0
        sort_val = 999.0 if math.isnan(miou) else miou
        ranked.append((is_nan, sort_val, idx))
    ranked.sort()

    chosen = ranked[: min(top_k, len(ranked))]
    k_actual = len(chosen)

    fig, axes = plt.subplots(
        nrows=k_actual,
        ncols=4,
        figsize=(13, max(2.8 * k_actual, 3.5)),
        squeeze=False,
    )
    col_titles = [
        "Original Image",
        "Ground Truth (void=gray)",
        "SegFormer-B2 Prediction",
        "Error Map (FP=Red, FN=Blue)",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=10, fontweight="bold")

    failures_list: list[dict[str, Any]] = []
    for row_idx, (_, _, item_idx) in enumerate(chosen):
        item = items[item_idx]
        item_id = item.get("id", f"{item_idx:06d}")
        m = metrics_from_confusion_matrix(cms[item_idx])
        miou_val = None if math.isnan(float(m["miou"])) else float(m["miou"])

        img_np = load_voc_image(_resolve_item_path(item["image"], data_dir))
        gt_mask = load_voc_mask(_resolve_item_path(item["mask"], data_dir))
        pred_mask = _load_pred_mask(MODEL_RUN_SEGFORMER_B2, item_id, eval_split, branch, art_dir)
        err_map = build_error_map(pred_mask, gt_mask)

        axes[row_idx, 0].imshow(img_np)
        iou_lbl = f"{miou_val * 100.0:.1f}%" if miou_val is not None else "N/A"
        axes[row_idx, 0].set_ylabel(
            f"#{row_idx + 1} {item_id}\nmIoU: {iou_lbl}",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[row_idx, 1].imshow(colorize_mask(gt_mask))
        axes[row_idx, 2].imshow(colorize_mask(pred_mask))
        axes[row_idx, 3].imshow(err_map)

        for c in range(4):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

        pred_rel = str(
            run_dir_for(MODEL_RUN_SEGFORMER_B2, art_dir)
            / f"eval_{eval_split}"
            / f"masks_{branch}"
            / f"{item_id}.png"
        )
        failures_list.append(
            {
                "rank": row_idx + 1,
                "id": item_id,
                "miou": miou_val,
                "image": item["image"],
                "mask": item["mask"],
                "pred_mask": pred_rel,
            }
        )

    fig.suptitle(
        f"Top-{k_actual} Failure Cases — SegFormer-B2 ({eval_split}, branch: {branch})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

    failures_payload = {
        "run_id": MODEL_RUN_SEGFORMER_B2,
        "split": eval_split,
        "branch": branch,
        "n_total_images": int(n_imgs),
        "failures": failures_list,
    }
    atomic_write_json(json_out_path, failures_payload)
    return out_path, failures_payload


def generate_all_plots(
    data_dir: Path | str = Path("data"),
    artifacts_dir: Path | str | None = None,
    out_dir: Path | str | None = None,
    eval_split: str = "val",
    branch: str = "auto",
    dpi: int = 300,
    n_qualitative: int = 4,
) -> dict[str, Any]:
    """Generate all 4 report figures and top6_failures.json."""
    data_root = Path(data_dir)
    art_dir = get_artifacts_dir(artifacts_dir)
    plots_dir = Path(out_dir) if out_dir is not None else (art_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    items = _load_split_items(data_root, eval_split)
    resolved_branch = resolve_branch(branch, eval_split, art_dir)

    fig1 = plot_fig1_qualitative_grid(
        items=items,
        data_dir=data_root,
        art_dir=art_dir,
        eval_split=eval_split,
        branch=resolved_branch,
        out_path=plots_dir / "fig1_qualitative_grid.png",
        dpi=dpi,
        n_samples=n_qualitative,
    )
    fig2 = plot_fig2_per_class_iou(
        art_dir=art_dir,
        eval_split=eval_split,
        branch=resolved_branch,
        out_path=plots_dir / "fig2_per_class_iou.png",
        dpi=dpi,
    )
    fig3 = plot_fig3_confusion_matrix(
        art_dir=art_dir,
        eval_split=eval_split,
        branch=resolved_branch,
        out_path=plots_dir / "fig3_confusion_matrix.png",
        dpi=dpi,
    )
    fig4, failures_payload = plot_fig4_top6_failures(
        items=items,
        data_dir=data_root,
        art_dir=art_dir,
        eval_split=eval_split,
        branch=resolved_branch,
        out_path=plots_dir / "fig4_top6_failures.png",
        json_out_path=plots_dir / "top6_failures.json",
        dpi=dpi,
    )

    return {
        "branch": resolved_branch,
        "eval_split": eval_split,
        "dpi": int(dpi),
        "files": {
            "fig1": str(fig1),
            "fig2": str(fig2),
            "fig3": str(fig3),
            "fig4": str(fig4),
            "top6_failures": str(plots_dir / "top6_failures.json"),
        },
        "n_failures": len(failures_payload["failures"]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 4 publication plots and top6_failures.json (P3B.4)."
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--branch", choices=["auto", "post", "raw"], default="auto")
    parser.add_argument("--eval-split", choices=["val", "dev"], default="val")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-qualitative", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    res = generate_all_plots(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        out_dir=args.out_dir,
        eval_split=args.eval_split,
        branch=args.branch,
        dpi=args.dpi,
        n_qualitative=args.n_qualitative,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
