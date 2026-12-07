"""Unified dev/val evaluator with atomic single-pass val lock (P3A.1, D2, D6, D7, D8, D13)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seg_core.constants import NUM_CLASSES
from seg_core.dataset import load_voc_mask
from seg_core.evaluate import run_eval
from seg_core.metrics import (
    bootstrap_miou_ci,
    compute_trimap_confusion_matrix,
    metrics_from_confusion_matrix,
    paired_bootstrap_delta_ci,
)
from seg_core.models import build_model
from seg_core.runs_io import (
    atomic_write_json,
    get_artifacts_dir,
    load_spec,
    read_state,
    resolve_run,
    run_dir_for,
    update_state,
)

logger = logging.getLogger(__name__)

RED_ANSI = "\033[91m"
RESET_ANSI = "\033[0m"


def _sanitize_float(val: float) -> float | None:
    if math.isnan(val) or math.isinf(val):
        return None
    return float(val)


def _summarize_branch(per_image_cm: np.ndarray) -> dict[str, Any]:
    """Compute aggregate metrics and bootstrap 95% CI from per-image confusion matrices."""
    total_cm = per_image_cm.sum(axis=0) if len(per_image_cm) > 0 else np.zeros(
        (NUM_CLASSES, NUM_CLASSES), dtype=np.int64
    )
    metrics = metrics_from_confusion_matrix(total_cm)
    ci95: dict[str, float | None] | None = None
    if len(per_image_cm) > 0:
        raw_ci = bootstrap_miou_ci(per_image_cm, n_resamples=1000, seed=42)
        ci95 = {k: _sanitize_float(v) for k, v in raw_ci.items()}

    return {
        "miou": _sanitize_float(metrics["miou"]),
        "mdice": _sanitize_float(metrics["mdice"]),
        "pa": _sanitize_float(metrics["pa"]),
        "per_class_iou": [_sanitize_float(x) for x in metrics["per_class_iou"].tolist()],
        "per_class_dice": [_sanitize_float(x) for x in metrics["per_class_dice"].tolist()],
        "ci95": ci95,
    }


def _load_split_items(data_dir: Path, split: str) -> list[dict[str, str]]:
    splits_path = data_dir / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits.json in data directory: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if split not in splits:
        raise KeyError(f"Split '{split}' not found in {splits_path}")
    items = splits[split]
    if not isinstance(items, list):
        raise ValueError(f"Invalid split format for '{split}' in {splits_path}")
    return items


def evaluate_run(
    run_id: str,
    split: str,
    data_dir: Path | str = Path("data"),
    artifacts_dir: Path | str | None = None,
    device: str | torch.device | None = None,
    fp16: bool = False,
    force_reeval_audit: bool = False,
    locked_postprocess: Path | str | None = None,
    runs_path: Path | str = Path("runs.json"),
    configs_dir: Path | str = Path("configs"),
    checkpoint_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a trained run's best.pt on dev or val split following D2, D6, D7, D8, D13."""
    if split not in {"dev", "val"}:
        raise ValueError(f"Unsupported split '{split}'. Expected 'dev' or 'val'.")

    art_dir = get_artifacts_dir(artifacts_dir)
    run_dir = run_dir_for(run_id, art_dir)
    state = read_state(run_id, art_dir)

    lp_path = (
        Path(locked_postprocess)
        if locked_postprocess is not None
        else (art_dir / "locked_postprocess.json")
    )

    if split == "val":
        if bool(state.get("voc_val_evaluated", False)):
            if not force_reeval_audit:
                raise RuntimeError(
                    f"Refusing to re-evaluate VOC val for run '{run_id}': "
                    "voc_val_evaluated is already true (D8)."
                )
            warn_msg = (
                f"[AUDIT RE-EVAL WARNING] Re-evaluating VOC val for '{run_id}' with "
                "--force-reeval-audit despite voc_val_evaluated=true."
            )
            logger.warning(warn_msg)
            print(f"{RED_ANSI}{warn_msg}{RESET_ANSI}", file=sys.stderr)

        if not lp_path.exists():
            raise FileNotFoundError(
                f"Missing locked_postprocess.json required for --split val (D8): {lp_path}"
            )
        postprocess_cfg: dict[str, Any] | None = json.loads(
            lp_path.read_text(encoding="utf-8")
        )
    else:
        if lp_path.exists():
            postprocess_cfg = json.loads(lp_path.read_text(encoding="utf-8"))
        else:
            postprocess_cfg = None

    run_cfg = resolve_run(run_id, runs_path=runs_path)
    model_name = str(run_cfg["model_name"])
    eval_size = int(run_cfg["img_size"])

    ckpt_path = (
        Path(checkpoint_path) if checkpoint_path is not None else (run_dir / "best.pt")
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    data_root = Path(data_dir)
    items = _load_split_items(data_root, split)

    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_fp16 = bool(fp16 and torch_device.type == "cuda" and torch.cuda.is_available())
    use_tta = bool(postprocess_cfg.get("use_tta", True)) if postprocess_cfg is not None else False

    model = build_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        init="random",
        configs_dir=configs_dir,
        checkpoint_path=ckpt_path,
    )

    final_dir = run_dir / f"eval_{split}"
    if split == "val":
        run_dir.mkdir(parents=True, exist_ok=True)
        work_dir = run_dir / "eval_val.tmp"
        marker_path = run_dir / ".val_in_progress"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "pid": os.getpid(),
                }
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        work_dir = final_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    eval_res = run_eval(
        model=model,
        items=items,
        eval_size=eval_size,
        device=torch_device,
        fp16=use_fp16,
        use_tta=use_tta,
        postprocess_cfg=postprocess_cfg,
        save_masks_dir=work_dir,
        data_dir=data_root,
    )

    cm_raw = eval_res["per_image_cm_raw"]
    assert cm_raw is not None
    np.save(work_dir / "per_image_cm_raw.npy", cm_raw.astype(np.int64))

    cm_post = eval_res["per_image_cm_post"]
    if cm_post is not None:
        np.save(work_dir / "per_image_cm_post.npy", cm_post.astype(np.int64))
    else:
        (work_dir / "per_image_cm_post.npy").unlink(missing_ok=True)
        stale_masks_post = work_dir / "masks_post"
        if stale_masks_post.exists():
            shutil.rmtree(stale_masks_post)

    raw_summary = _summarize_branch(cm_raw)
    post_summary = _summarize_branch(cm_post) if cm_post is not None else None

    summary: dict[str, Any] = {
        "run_id": run_id,
        "split": split,
        "model_name": model_name,
        "eval_size": eval_size,
        "n_images": int(len(items)),
        "checkpoint_path": str(ckpt_path),
        "locked_postprocess": postprocess_cfg,
        "raw": raw_summary,
        "post": post_summary,
    }
    atomic_write_json(work_dir / "summary.json", summary)

    if split == "val":
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(work_dir, final_dir)
        marker_path.unlink(missing_ok=True)
        update_state(run_id, {"voc_val_evaluated": True}, artifacts_dir=art_dir)
    else:
        if state.get("best_dev_miou") is None and raw_summary["miou"] is not None:
            update_state(
                run_id,
                {"best_dev_miou": raw_summary["miou"]},
                artifacts_dir=art_dir,
            )

    return summary


TRIMAP_WIDTHS: tuple[int, ...] = (5, 10, 15)

MAIN_TABLE_SPEC: tuple[dict[str, Any], ...] = (
    {
        "row_id": "unet_r34",
        "label": "U-Net (ResNet-34)",
        "model_name": "unet_r34",
        "run_ids": ["bm_unet_r34_s1", "bm_unet_r34_s2"],
    },
    {
        "row_id": "deeplabv3plus_r50",
        "label": "DeepLabv3+ (ResNet-50)",
        "model_name": "deeplabv3plus_r50",
        "run_ids": ["bm_deeplabv3p_r50_s1", "bm_deeplabv3p_r50_s2"],
    },
    {
        "row_id": "segformer_b0",
        "label": "SegFormer-B0",
        "model_name": "segformer_b0",
        "run_ids": ["bm_segformer_b0_s1"],
    },
    {
        "row_id": "segformer_b2",
        "label": "SegFormer-B2",
        "model_name": "segformer_b2",
        "run_ids": ["bm_segformer_b2_s1", "bm_segformer_b2_s2"],
    },
)


def _collect_lib_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    for pkg in (
        "albumentations",
        "transformers",
        "segmentation-models-pytorch",
        "torchmetrics",
        "scipy",
        "scikit-learn",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _compute_trimap_mious(
    masks_dir: Path,
    items: list[dict[str, str]],
    data_root: Path,
) -> dict[str, float | None]:
    """Compute Trimap mIoU for w in {5, 10, 15} from saved predicted mask PNGs."""
    if not masks_dir.exists():
        return {str(w): None for w in TRIMAP_WIDTHS}

    cms_by_w: dict[int, np.ndarray] = {
        w: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for w in TRIMAP_WIDTHS
    }
    matched = 0
    for idx, item in enumerate(items):
        item_id = item.get("id", f"{idx:06d}")
        pred_path = masks_dir / f"{item_id}.png"
        if not pred_path.exists():
            continue
        mask_p = Path(item["mask"])
        if not mask_p.is_absolute():
            mask_p = data_root / mask_p
        target_mask = load_voc_mask(mask_p)
        pred_mask = load_voc_mask(pred_path)
        matched += 1
        for w in TRIMAP_WIDTHS:
            cms_by_w[w] += compute_trimap_confusion_matrix(pred_mask, target_mask, width=w)

    if matched == 0:
        return {str(w): None for w in TRIMAP_WIDTHS}

    out: dict[str, float | None] = {}
    for w in TRIMAP_WIDTHS:
        miou = float(metrics_from_confusion_matrix(cms_by_w[w])["miou"])
        out[str(w)] = _sanitize_float(miou)
    return out


def _aggregate_seed_group(
    run_ids: list[str],
    eval_split: str,
    branch: str,
    art_dir: Path,
    items: list[dict[str, str]],
    data_root: Path,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    """Aggregate one or more seeds for a model row and branch ('raw' or 'post')."""
    seed_records: list[dict[str, Any]] = []
    first_cm_per_img: np.ndarray | None = None

    for rid in run_ids:
        eval_dir = run_dir_for(rid, art_dir) / f"eval_{eval_split}"
        cm_path = eval_dir / f"per_image_cm_{branch}.npy"
        if not cm_path.exists():
            continue
        cm_per_img = np.load(cm_path)
        if cm_per_img.ndim != 3 or len(cm_per_img) == 0:
            continue
        if first_cm_per_img is None:
            first_cm_per_img = cm_per_img

        total_cm = cm_per_img.sum(axis=0)
        m = metrics_from_confusion_matrix(total_cm)
        trimap = _compute_trimap_mious(eval_dir / f"masks_{branch}", items, data_root)
        seed_records.append(
            {
                "run_id": rid,
                "miou": float(m["miou"]),
                "mdice": float(m["mdice"]),
                "pa": float(m["pa"]),
                "per_class_iou": m["per_class_iou"],
                "per_class_dice": m["per_class_dice"],
                "trimap_miou": trimap,
            }
        )

    if not seed_records or first_cm_per_img is None:
        return None, None

    miou_per_seed = [_sanitize_float(r["miou"]) for r in seed_records]
    finite_mious = [float(r["miou"]) for r in seed_records if math.isfinite(r["miou"])]
    n_seeds = len(finite_mious)

    miou_mean = _sanitize_float(float(np.mean(finite_mious))) if n_seeds > 0 else None
    if n_seeds >= 3:
        std_val: float | None = _sanitize_float(float(np.std(finite_mious, ddof=1)))
        range_val: float | None = _sanitize_float(float(max(finite_mious) - min(finite_mious)))
    elif n_seeds == 2:
        std_val = None
        range_val = _sanitize_float(float(max(finite_mious) - min(finite_mious)))
    else:
        std_val = None
        range_val = None

    ci = bootstrap_miou_ci(first_cm_per_img, n_resamples=n_resamples, seed=seed)

    finite_mdice = [float(r["mdice"]) for r in seed_records if math.isfinite(r["mdice"])]
    finite_pa = [float(r["pa"]) for r in seed_records if math.isfinite(r["pa"])]

    iou_stack = np.vstack([r["per_class_iou"] for r in seed_records])
    dice_stack = np.vstack([r["per_class_dice"] for r in seed_records])
    per_class_iou: list[float | None] = []
    per_class_dice: list[float | None] = []
    for cls_idx in range(NUM_CLASSES):
        col_iou = iou_stack[:, cls_idx]
        col_dice = dice_stack[:, cls_idx]
        per_class_iou.append(
            _sanitize_float(float(np.nanmean(col_iou))) if np.any(~np.isnan(col_iou)) else None
        )
        per_class_dice.append(
            _sanitize_float(float(np.nanmean(col_dice))) if np.any(~np.isnan(col_dice)) else None
        )

    trimap_agg: dict[str, float | None] = {}
    for w in TRIMAP_WIDTHS:
        wk = str(w)
        vals = [r["trimap_miou"][wk] for r in seed_records if r["trimap_miou"][wk] is not None]
        trimap_agg[wk] = _sanitize_float(float(np.mean(vals))) if vals else None

    summary = {
        "miou_per_seed": miou_per_seed,
        "miou_mean": miou_mean,
        "std": std_val,
        "range": range_val,
        "ci95_low": _sanitize_float(float(ci["ci_low_2_5"])),
        "ci95_high": _sanitize_float(float(ci["ci_high_97_5"])),
        "mdice": _sanitize_float(float(np.mean(finite_mdice))) if finite_mdice else None,
        "per_class_dice": per_class_dice,
        "pa": _sanitize_float(float(np.mean(finite_pa))) if finite_pa else None,
        "trimap_miou": trimap_agg,
        "per_class_iou": per_class_iou,
    }
    return summary, first_cm_per_img


def _load_speed_lookup(speed_json: Path | None, art_dir: Path) -> dict[str, Any]:
    path = speed_json if speed_json is not None else (art_dir / "speed_benchmark.json")
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    models = payload.get("models", {})
    return models if isinstance(models, dict) else {}


def _build_paired_ci_matrix(
    cms_by_row: dict[str, np.ndarray],
    n_resamples: int,
    seed: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    row_ids = list(cms_by_row.keys())
    for row_a in row_ids:
        matrix[row_a] = {}
        cm_a = cms_by_row[row_a]
        for row_b in row_ids:
            cm_b = cms_by_row[row_b]
            if row_a == row_b:
                matrix[row_a][row_b] = {
                    "mean_delta": 0.0,
                    "ci_low_2_5": 0.0,
                    "ci_high_97_5": 0.0,
                    "excludes_zero": False,
                }
            elif cm_a.shape == cm_b.shape:
                res = paired_bootstrap_delta_ci(cm_a, cm_b, n_resamples=n_resamples, seed=seed)
                matrix[row_a][row_b] = {
                    "mean_delta": _sanitize_float(float(res["mean_delta"])),
                    "ci_low_2_5": _sanitize_float(float(res["ci_low_2_5"])),
                    "ci_high_97_5": _sanitize_float(float(res["ci_high_97_5"])),
                    "excludes_zero": bool(res["excludes_zero"]),
                }
    return matrix


def _resolve_ablation_eval_split(run_id: str, preferred_split: str, art_dir: Path) -> str:
    """Prefer eval_dev for B0 ablations (D12), falling back to preferred_split if present."""
    dev_cm = run_dir_for(run_id, art_dir) / "eval_dev" / "per_image_cm_raw.npy"
    if dev_cm.exists():
        return "dev"
    pref_cm = run_dir_for(run_id, art_dir) / f"eval_{preferred_split}" / "per_image_cm_raw.npy"
    if pref_cm.exists():
        return preferred_split
    return "dev"


def aggregate_benchmark(
    data_dir: Path | str = Path("data"),
    artifacts_dir: Path | str | None = None,
    runs_path: Path | str = Path("runs.json"),
    eval_split: str = "val",
    out_path: Path | str | None = None,
    speed_json: Path | str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate dev/val metrics, trimap mIoU, bootstrap CIs, ablations into benchmark.json."""
    if eval_split not in {"dev", "val"}:
        raise ValueError(f"Unsupported eval_split '{eval_split}'. Expected 'dev' or 'val'.")

    art_dir = get_artifacts_dir(artifacts_dir)
    data_root = Path(data_dir)
    items_main = _load_split_items(data_root, eval_split)
    try:
        items_dev = _load_split_items(data_root, "dev")
    except (FileNotFoundError, KeyError):
        items_dev = items_main

    spec = load_spec(runs_path)
    speed_lookup = _load_speed_lookup(
        Path(speed_json) if speed_json is not None else None,
        art_dir,
    )
    lp_path = art_dir / "locked_postprocess.json"
    locked_postprocess = (
        json.loads(lp_path.read_text(encoding="utf-8")) if lp_path.exists() else None
    )

    primary_raw_cms: dict[str, np.ndarray] = {}
    primary_post_cms: dict[str, np.ndarray] = {}

    main_table: list[dict[str, Any]] = []
    for row_spec in MAIN_TABLE_SPEC:
        row_id = str(row_spec["row_id"])
        model_name = str(row_spec["model_name"])
        cand_run_ids = list(row_spec["run_ids"])
        eval_run_ids = [
            rid
            for rid in cand_run_ids
            if (run_dir_for(rid, art_dir) / f"eval_{eval_split}" / "per_image_cm_raw.npy").exists()
        ]
        raw_summary, raw_cm0 = _aggregate_seed_group(
            eval_run_ids, eval_split, "raw", art_dir, items_main, data_root, n_resamples, seed
        )
        post_summary, post_cm0 = _aggregate_seed_group(
            eval_run_ids, eval_split, "post", art_dir, items_main, data_root, n_resamples, seed
        )
        if raw_cm0 is not None:
            primary_raw_cms[row_id] = raw_cm0
        if post_cm0 is not None:
            primary_post_cms[row_id] = post_cm0

        main_table.append(
            {
                "row_id": row_id,
                "label": row_spec["label"],
                "model_name": model_name,
                "run_ids": eval_run_ids if eval_run_ids else cand_run_ids,
                "raw": raw_summary,
                "post": post_summary,
                "speed": speed_lookup.get(model_name),
            }
        )

    extra_specs: list[dict[str, Any]] = [
        {
            "row_id": "unet_mit_b2",
            "label": "U-Net (MiT-B2)",
            "run_id": "bm_unet_mit_b2_s1",
            "optional": False,
        },
        {
            "row_id": "segformer_b2_best_recipe",
            "label": "SegFormer-B2 + Best Recipe",
            "run_id": "bm_segformer_b2_best_recipe",
            "optional": True,
        },
        {
            "row_id": "ft2_segformer_b2_voc_mask",
            "label": "SegFormer-B2 + Fine-tune 2 giai đoạn (VOC mask)",
            "run_id": "ft2_segformer_b2_voc_mask",
            "optional": False,
        },
        {
            "row_id": "ft2_segformer_b2_aug_ctrl",
            "label": "SegFormer-B2 + Fine-tune 2 giai đoạn (Đối chứng cùng nguồn mask)",
            "run_id": "ft2_segformer_b2_aug_ctrl",
            "optional": False,
        },
    ]

    extra_rows: list[dict[str, Any]] = []
    for esp in extra_specs:
        rid = str(esp["run_id"])
        run_cfg = resolve_run(rid, runs_path=runs_path)
        st = read_state(rid, art_dir)
        model_name = str(run_cfg["model_name"])
        has_eval = (
            run_dir_for(rid, art_dir) / f"eval_{eval_split}" / "per_image_cm_raw.npy"
        ).exists()
        if esp["optional"] and (st.get("status") == "skipped" or not has_eval):
            continue

        raw_summary, raw_cm0 = _aggregate_seed_group(
            [rid], eval_split, "raw", art_dir, items_main, data_root, n_resamples, seed
        )
        post_summary, post_cm0 = _aggregate_seed_group(
            [rid], eval_split, "post", art_dir, items_main, data_root, n_resamples, seed
        )
        row_id = str(esp["row_id"])
        if raw_cm0 is not None:
            primary_raw_cms[row_id] = raw_cm0
        if post_cm0 is not None:
            primary_post_cms[row_id] = post_cm0

        row_entry: dict[str, Any] = {
            "row_id": row_id,
            "label": esp["label"],
            "model_name": model_name,
            "run_ids": [rid],
            "parent_run_id": run_cfg.get("parent_run_id"),
            "mask_source": run_cfg.get("mask_source"),
            "status": st.get("status"),
            "raw": raw_summary,
            "post": post_summary,
            "speed": speed_lookup.get(model_name),
        }
        if "compare_to" in run_cfg:
            row_entry["compare_to"] = run_cfg["compare_to"]
        extra_rows.append(row_entry)

    # Ablation B0 (8 runs)
    ab_runs = [r for r in spec.get("runs", []) if r.get("group") == "ablation_b0"]
    base_seed_ids = ("ab_b0_base_s1", "ab_b0_base_s2", "ab_b0_base_s3")
    ab_eval_splits = {
        r["run_id"]: _resolve_ablation_eval_split(r["run_id"], eval_split, art_dir)
        for r in ab_runs
    }

    base_seed_mious: list[float] = []
    base_s1_miou: float | None = None
    for b_id in base_seed_ids:
        b_split = ab_eval_splits.get(b_id, "dev")
        b_items = items_dev if b_split == "dev" else items_main
        b_raw, _ = _aggregate_seed_group(
            [b_id], b_split, "raw", art_dir, b_items, data_root, n_resamples, seed
        )
        if b_raw is not None and b_raw["miou_mean"] is not None:
            val = float(b_raw["miou_mean"])
            base_seed_mious.append(val)
            if b_id == "ab_b0_base_s1":
                base_s1_miou = val

    n_base = len(base_seed_mious)
    base_3seed_mean = _sanitize_float(float(np.mean(base_seed_mious))) if n_base > 0 else None
    base_3seed_std = (
        _sanitize_float(float(np.std(base_seed_mious, ddof=1))) if n_base >= 3 else None
    )
    base_3seed_range = (
        _sanitize_float(float(max(base_seed_mious) - min(base_seed_mious)))
        if n_base >= 2
        else None
    )

    ablation_b0: list[dict[str, Any]] = []
    for r in ab_runs:
        rid = str(r["run_id"])
        cfg = resolve_run(rid, runs_path=runs_path)
        ab_sp = ab_eval_splits[rid]
        ab_items = items_dev if ab_sp == "dev" else items_main
        raw_summary, _ = _aggregate_seed_group(
            [rid], ab_sp, "raw", art_dir, ab_items, data_root, n_resamples, seed
        )
        post_summary, _ = _aggregate_seed_group(
            [rid], ab_sp, "post", art_dir, ab_items, data_root, n_resamples, seed
        )
        miou_val = raw_summary["miou_mean"] if raw_summary is not None else None
        delta_s1 = (
            _sanitize_float(float(miou_val) - base_s1_miou)
            if (miou_val is not None and base_s1_miou is not None)
            else None
        )
        delta_3mean = (
            _sanitize_float(float(miou_val) - base_3seed_mean)
            if (miou_val is not None and base_3seed_mean is not None)
            else None
        )
        ablation_b0.append(
            {
                "run_id": rid,
                "model_name": cfg["model_name"],
                "loss_type": cfg["loss_type"],
                "aug_mode": cfg["aug_mode"],
                "img_size": int(cfg["img_size"]),
                "seed": int(cfg["seed"]),
                "eval_split": ab_sp,
                "raw": raw_summary,
                "post": post_summary,
                "delta": delta_s1,
                "delta_vs_s1": delta_s1,
                "delta_vs_3seed_mean": delta_3mean,
                "std": base_3seed_std,
                "range": base_3seed_range,
            }
        )

    paired_ci_matrix = {
        "raw": _build_paired_ci_matrix(primary_raw_cms, n_resamples=n_resamples, seed=seed),
        "post": _build_paired_ci_matrix(primary_post_cms, n_resamples=n_resamples, seed=seed),
    }

    benchmark: dict[str, Any] = {
        "meta": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "eval_split": eval_split,
            "n_images": int(len(items_main)),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "lib_versions": _collect_lib_versions(),
            "locked_postprocess": locked_postprocess,
        },
        "main_table": main_table,
        "extra_rows": extra_rows,
        "ablation_b0": ablation_b0,
        "ablation_b0_summary": {
            "run_ids": list(base_seed_ids),
            "miou_per_seed": [_sanitize_float(x) for x in base_seed_mious],
            "miou_mean": base_3seed_mean,
            "std": base_3seed_std,
            "range": base_3seed_range,
        },
        "paired_ci_matrix": paired_ci_matrix,
    }

    target_out = Path(out_path) if out_path is not None else (art_dir / "benchmark.json")
    atomic_write_json(target_out, benchmark)
    return benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained checkpoint on dev/val or aggregate benchmark (P3A.1, P3B.2)."
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--split", choices=["dev", "val"], default=None)
    parser.add_argument("--aggregate-benchmark", action="store_true")
    parser.add_argument("--eval-split", choices=["dev", "val"], default="val")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--force-reeval-audit", action="store_true")
    parser.add_argument("--locked-postprocess", type=Path, default=None)
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--speed-json", type=Path, default=None)
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.aggregate_benchmark:
        try:
            bench = aggregate_benchmark(
                data_dir=args.data_dir,
                artifacts_dir=args.artifacts_dir,
                runs_path=args.runs_path,
                eval_split=args.eval_split,
                out_path=args.out,
                speed_json=args.speed_json,
                n_resamples=args.n_resamples,
                seed=args.seed,
            )
            print(
                json.dumps(
                    {
                        "eval_split": bench["meta"]["eval_split"],
                        "main_table_rows": len(bench["main_table"]),
                        "extra_rows": len(bench["extra_rows"]),
                        "ablation_b0_rows": len(bench["ablation_b0"]),
                    },
                    indent=2,
                )
            )
            return 0
        except Exception as exc:
            print(f"ERROR [aggregate-benchmark]: {exc}", file=sys.stderr)
            return 1

    if not args.run_id or not args.split:
        print(
            "ERROR: --run-id and --split are required unless --aggregate-benchmark is specified.",
            file=sys.stderr,
        )
        return 2

    try:
        summary = evaluate_run(
            run_id=args.run_id,
            split=args.split,
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            device=args.device,
            fp16=args.fp16,
            force_reeval_audit=args.force_reeval_audit,
            locked_postprocess=args.locked_postprocess,
            runs_path=args.runs_path,
            configs_dir=args.configs_dir,
            checkpoint_path=args.checkpoint_path,
        )
        print(
            json.dumps(
                {
                    "run_id": summary["run_id"],
                    "split": summary["split"],
                    "n_images": summary["n_images"],
                    "raw_miou": summary["raw"]["miou"],
                    "post_miou": summary["post"]["miou"] if summary["post"] else None,
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(f"ERROR [{args.run_id}/{args.split}]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
