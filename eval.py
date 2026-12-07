"""Unified dev/val evaluator with atomic single-pass val lock (P3A.1, D2, D6, D7, D8, D13)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seg_core.constants import NUM_CLASSES
from seg_core.evaluate import run_eval
from seg_core.metrics import bootstrap_miou_ci, metrics_from_confusion_matrix
from seg_core.models import build_model
from seg_core.runs_io import (
    atomic_write_json,
    get_artifacts_dir,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained checkpoint on dev or val (P3A.1)."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", choices=["dev", "val"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--force-reeval-audit", action="store_true")
    parser.add_argument("--locked-postprocess", type=Path, default=None)
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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
