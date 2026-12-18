"""Kiểm tra parity giữa eval.py (seg_core.evaluate) và app.py (is_sample=True) (P4B.1)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _split_tokens(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for val in values:
        for part in val.split(","):
            stripped = part.strip()
            if stripped:
                out.append(stripped)
    return out


def _sanitize_float(val: float) -> float | None:
    if math.isnan(val) or math.isinf(val):
        return None
    return float(val)


def _load_postprocess_config(
    art_dir: Path,
    locked_postprocess: Path | None = None,
) -> dict[str, Any]:
    lp_path = (
        Path(locked_postprocess)
        if locked_postprocess is not None
        else (art_dir / "locked_postprocess.json")
    )
    if lp_path.is_file():
        data = json.loads(lp_path.read_text(encoding="utf-8"))
        return {
            "use_tta": bool(data.get("use_tta", True)),
            "use_cc_filter": bool(data.get("use_cc_filter", True)),
            "min_area_pct": float(data.get("min_area_pct", 0.1)),
            "source": str(lp_path),
        }
    return {
        "use_tta": True,
        "use_cc_filter": True,
        "min_area_pct": 0.1,
        "source": "fallback_default",
    }


def _resolve_item_path(rel_or_abs: str, data_root: Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (data_root / p)


def _load_dev_items(data_root: Path, split: str, n_images: int) -> list[dict[str, str]]:
    if split != "dev":
        raise ValueError(
            f"parity_test.py only supports split='dev' (protecting VOC val lock D8), "
            f"got split='{split}'."
        )
    if n_images <= 0:
        raise ValueError(f"n_images must be positive, got {n_images}")

    splits_path = data_root / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing splits.json in data directory: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    items = splits.get("dev")
    if not isinstance(items, list) or len(items) == 0:
        raise ValueError(f"Empty or missing 'dev' split in {splits_path}")
    return items[:n_images]


def _resolve_targets(
    models: list[str] | None,
    runs: list[str] | None,
    art_dir: Path,
    runs_path: Path,
    bundle_dir: Path | None,
    eval_size_override: int | None,
    checkpoints: dict[str, Path] | None,
) -> list[dict[str, Any]]:
    _ensure_repo_root()
    from app import ALL_MODEL_SPECS, _find_local_checkpoint
    from seg_core.runs_io import resolve_run, run_dir_for

    by_run_id = {spec.run_id: spec for spec in ALL_MODEL_SPECS.values()}

    if checkpoints:
        resolved: list[dict[str, Any]] = []
        for key, ckpt in checkpoints.items():
            ckpt_path = Path(ckpt)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found for '{key}': {ckpt_path}")
            if key in ALL_MODEL_SPECS:
                spec = ALL_MODEL_SPECS[key]
                model_name = spec.model_name
                run_id = spec.run_id
                eval_size = eval_size_override or spec.eval_size
            elif key in by_run_id:
                spec = by_run_id[key]
                model_name = spec.model_name
                run_id = spec.run_id
                eval_size = eval_size_override or spec.eval_size
            else:
                cfg = resolve_run(key, runs_path=runs_path)
                model_name = str(cfg["model_name"])
                run_id = key
                eval_size = eval_size_override or int(cfg["img_size"])
            resolved.append(
                {
                    "key": key,
                    "model_name": model_name,
                    "run_id": run_id,
                    "eval_size": int(eval_size),
                    "checkpoint_path": ckpt_path,
                }
            )
        return resolved

    requested = _split_tokens(models) + _split_tokens(runs)
    resolved = []
    seen_keys: set[str] = set()

    if not requested:
        for spec in ALL_MODEL_SPECS.values():
            ckpt: Path | None = None
            if bundle_dir is not None:
                ckpt = _find_local_checkpoint(bundle_dir, spec)
            if ckpt is None:
                cand = run_dir_for(spec.run_id, art_dir) / "best.pt"
                if cand.is_file():
                    ckpt = cand
            if ckpt is None:
                ckpt = _find_local_checkpoint(art_dir, spec)
            if ckpt is not None:
                resolved.append(
                    {
                        "key": spec.key,
                        "model_name": spec.model_name,
                        "run_id": spec.run_id,
                        "eval_size": int(eval_size_override or spec.eval_size),
                        "checkpoint_path": ckpt,
                    }
                )
        if not resolved:
            raise FileNotFoundError(
                f"No model checkpoints found in artifacts_dir='{art_dir}' "
                f"or bundle_dir='{bundle_dir}'."
            )
        return resolved

    for token in requested:
        if token in seen_keys:
            continue
        seen_keys.add(token)

        if token in ALL_MODEL_SPECS:
            spec = ALL_MODEL_SPECS[token]
            model_name = spec.model_name
            run_id = spec.run_id
            eval_size = int(eval_size_override or spec.eval_size)
            ckpt = _find_local_checkpoint(bundle_dir, spec) if bundle_dir is not None else None
            if ckpt is None:
                cand = run_dir_for(run_id, art_dir) / "best.pt"
                if cand.is_file():
                    ckpt = cand
            if ckpt is None:
                ckpt = _find_local_checkpoint(art_dir, spec)
            if ckpt is None:
                raise FileNotFoundError(
                    f"Checkpoint not found for model '{token}' (run_id='{run_id}') "
                    f"in '{art_dir}'."
                )
        else:
            spec_opt = by_run_id.get(token)
            if runs_path.is_file():
                cfg = resolve_run(token, runs_path=runs_path)
                model_name = str(cfg["model_name"])
                eval_size = int(eval_size_override or cfg["img_size"])
            elif spec_opt is not None:
                model_name = spec_opt.model_name
                eval_size = int(eval_size_override or spec_opt.eval_size)
            else:
                raise KeyError(f"Unknown model or run_id '{token}'")
            run_id = token
            ckpt = None
            if bundle_dir is not None and spec_opt is not None:
                ckpt = _find_local_checkpoint(bundle_dir, spec_opt)
            if ckpt is None:
                cand = run_dir_for(run_id, art_dir) / "best.pt"
                if cand.is_file():
                    ckpt = cand
            if ckpt is None and spec_opt is not None:
                ckpt = _find_local_checkpoint(art_dir, spec_opt)
            if ckpt is None:
                raise FileNotFoundError(
                    f"Checkpoint not found for run_id '{run_id}' in '{art_dir}'."
                )

        resolved.append(
            {
                "key": token,
                "model_name": model_name,
                "run_id": run_id,
                "eval_size": eval_size,
                "checkpoint_path": ckpt,
            }
        )

    return resolved


def run_parity_test(
    split: str = "dev",
    data_dir: Path | str = Path("data"),
    artifacts_dir: Path | str | None = None,
    configs_dir: Path | str = Path("configs"),
    runs_path: Path | str = Path("runs.json"),
    bundle_dir: Path | str | None = None,
    target_env: str = "local_cpu",
    models: list[str] | None = None,
    runs: list[str] | None = None,
    device: str | torch.device | None = None,
    eval_device: str | torch.device | None = None,
    demo_device: str | torch.device | None = None,
    cross_device: bool = False,
    fp16: bool = False,
    n_images: int = 20,
    eval_size: int | None = None,
    locked_postprocess: Path | str | None = None,
    out_path: Path | str | None = None,
    checkpoints: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """So sánh kết quả eval.py (seg_core.evaluate) với app.py (is_sample=True) trên các model."""
    _ensure_repo_root()
    from app import run_single_inference
    from seg_core.constants import NUM_CLASSES
    from seg_core.dataset import load_voc_mask
    from seg_core.demo_utils import load_sample_image_and_gt
    from seg_core.evaluate import run_eval
    from seg_core.metrics import compute_confusion_matrix, metrics_from_confusion_matrix
    from seg_core.models import build_model
    from seg_core.runs_io import atomic_write_json, get_artifacts_dir

    data_root = Path(data_dir)
    items = _load_dev_items(data_root, split=split, n_images=n_images)

    art_dir = get_artifacts_dir(artifacts_dir)
    lp_cfg = _load_postprocess_config(
        art_dir,
        Path(locked_postprocess) if locked_postprocess is not None else None,
    )
    use_tta = bool(lp_cfg["use_tta"])
    use_cc_filter = bool(lp_cfg["use_cc_filter"])
    min_area_pct = float(lp_cfg["min_area_pct"])

    base_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    eval_dev = torch.device(eval_device) if eval_device is not None else base_device
    demo_dev = torch.device(demo_device) if demo_device is not None else base_device
    is_cross_device = bool(cross_device or (eval_dev != demo_dev))

    eval_use_fp16 = bool(fp16 and eval_dev.type == "cuda" and torch.cuda.is_available())
    demo_use_fp16 = bool(fp16 and demo_dev.type == "cuda" and torch.cuda.is_available())
    precision_str = "fp16" if fp16 else "fp32"
    same_device_fp32 = (not fp16) and (not is_cross_device)

    gpu_name = "cpu"
    if torch.cuda.is_available() and (eval_dev.type == "cuda" or demo_dev.type == "cuda"):
        cuda_idx = eval_dev.index if (eval_dev.type == "cuda" and eval_dev.index is not None) else 0
        gpu_name = torch.cuda.get_device_name(cuda_idx)

    targets = _resolve_targets(
        models=models,
        runs=runs,
        art_dir=art_dir,
        runs_path=Path(runs_path),
        bundle_dir=Path(bundle_dir) if bundle_dir is not None else None,
        eval_size_override=eval_size,
        checkpoints=checkpoints,
    )

    model_results: dict[str, Any] = {}
    for target in targets:
        key = str(target["key"])
        model_name = str(target["model_name"])
        run_id = str(target["run_id"])
        item_eval_size = int(target["eval_size"])
        ckpt_path = Path(target["checkpoint_path"])

        model = build_model(
            model_name=model_name,
            num_classes=NUM_CLASSES,
            init="random",
            configs_dir=configs_dir,
            checkpoint_path=ckpt_path,
        )
        model.eval()

        with tempfile.TemporaryDirectory(prefix=f"parity_{key}_") as tmp_dir_str:
            tmp_eval_dir = Path(tmp_dir_str)
            eval_res = run_eval(
                model=model,
                items=items,
                eval_size=item_eval_size,
                device=eval_dev,
                fp16=eval_use_fp16,
                use_tta=use_tta,
                postprocess_cfg={
                    "use_tta": use_tta,
                    "use_cc_filter": use_cc_filter,
                    "min_area_pct": min_area_pct,
                },
                save_masks_dir=tmp_eval_dir,
                data_dir=data_root,
            )

            cm_post_per_img = eval_res["per_image_cm_post"]
            assert cm_post_per_img is not None
            cm_eval = cm_post_per_img.sum(axis=0).astype(np.int64)
            cm_demo = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

            total_pixels = 0
            matching_pixels = 0
            unique_eval_classes: set[int] = set()
            unique_demo_classes: set[int] = set()

            for idx, item in enumerate(items):
                item_id = item.get("id", f"{idx:06d}")
                img_path = _resolve_item_path(item["image"], data_root)
                mask_path = _resolve_item_path(item["mask"], data_root)

                image_np, gt_mask = load_sample_image_and_gt(img_path, mask_path)
                assert gt_mask is not None

                demo_res = run_single_inference(
                    model=model,
                    image_np=image_np,
                    eval_size=item_eval_size,
                    device=demo_dev,
                    use_fp16=demo_use_fp16,
                    use_tta=use_tta,
                    use_cc_filter=use_cc_filter,
                    min_area_pct=min_area_pct,
                    warmup_iters=0,
                )
                pred_demo = demo_res["pred_final"]
                pred_eval = load_voc_mask(tmp_eval_dir / "masks_post" / f"{item_id}.png")
                if pred_eval.shape != pred_demo.shape:
                    raise AssertionError(
                        f"Shape mismatch on '{item_id}': eval={pred_eval.shape} vs "
                        f"demo={pred_demo.shape}"
                    )

                total_pixels += int(pred_eval.size)
                matching_pixels += int(np.sum(pred_eval == pred_demo))
                unique_eval_classes.update(int(c) for c in np.unique(pred_eval).tolist())
                unique_demo_classes.update(int(c) for c in np.unique(pred_demo).tolist())
                cm_demo += compute_confusion_matrix(pred_demo, gt_mask)

        pixel_agreement_pct = (
            float((matching_pixels / total_pixels) * 100.0) if total_pixels > 0 else 100.0
        )
        cm_max_abs_diff = int(np.max(np.abs(cm_eval - cm_demo)))
        cm_exact_equal = bool(np.array_equal(cm_eval, cm_demo))

        miou_eval_raw = float(metrics_from_confusion_matrix(cm_eval)["miou"])
        miou_demo_raw = float(metrics_from_confusion_matrix(cm_demo)["miou"])
        if math.isnan(miou_eval_raw) and math.isnan(miou_demo_raw):
            delta_miou_pp_raw = 0.0
        elif math.isfinite(miou_eval_raw) and math.isfinite(miou_demo_raw):
            delta_miou_pp_raw = float((miou_demo_raw - miou_eval_raw) * 100.0)
        else:
            delta_miou_pp_raw = float("nan")

        if same_device_fp32:
            passed = bool(pixel_agreement_pct == 100.0 and cm_exact_equal)
        else:
            passed = bool(
                pixel_agreement_pct >= 99.9
                and math.isfinite(delta_miou_pp_raw)
                and abs(delta_miou_pp_raw) < 0.1
            )

        model_results[key] = {
            "model_key": key,
            "model_name": model_name,
            "run_id": run_id,
            "checkpoint_path": str(ckpt_path),
            "eval_size": item_eval_size,
            "n_images": len(items),
            "total_pixels": total_pixels,
            "matching_pixels": matching_pixels,
            "pixel_agreement_pct": pixel_agreement_pct,
            "cm_max_abs_diff": cm_max_abs_diff,
            "cm_exact_equal": cm_exact_equal,
            "miou_eval": _sanitize_float(miou_eval_raw),
            "miou_demo": _sanitize_float(miou_demo_raw),
            "delta_miou_pp": _sanitize_float(delta_miou_pp_raw),
            "unique_pred_classes_eval": sorted(unique_eval_classes),
            "unique_pred_classes_demo": sorted(unique_demo_classes),
            "passed": passed,
        }

    all_passed = bool(model_results) and all(
        bool(entry["passed"]) for entry in model_results.values()
    )
    report: dict[str, Any] = {
        "target_env": target_env,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "device": str(eval_dev),
        "eval_device": str(eval_dev),
        "demo_device": str(demo_dev),
        "is_cross_device": is_cross_device,
        "precision": precision_str,
        "split": split,
        "n_images": len(items),
        "postprocess_cfg": lp_cfg,
        "pass_criteria": {
            "mode": "same_device_fp32" if same_device_fp32 else "fp16_or_cross_device",
            "min_pixel_agreement_pct": 100.0 if same_device_fp32 else 99.9,
            "require_cm_exact_equal": same_device_fp32,
            "max_abs_delta_miou_pp": 0.0 if same_device_fp32 else 0.1,
        },
        "models": model_results,
        "all_passed": all_passed,
    }

    target_out = (
        Path(out_path)
        if out_path is not None
        else (art_dir / f"parity_report_{target_env}.json")
    )
    atomic_write_json(target_out, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pixel-level parity verification between eval.py and app.py (P4B.1)."
    )
    parser.add_argument("--split", default="dev", help="Must be 'dev'; 'val' is rejected.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--target-env", type=str, default="local_cpu")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--eval-device", type=str, default=None)
    parser.add_argument("--demo-device", type=str, default=None)
    parser.add_argument("--cross-device", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--n-images", type=int, default=20)
    parser.add_argument("--eval-size", type=int, default=None)
    parser.add_argument("--locked-postprocess", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.split != "dev":
        raise ValueError(
            f"parity_test.py only supports split='dev' (protecting VOC val lock D8), "
            f"got split='{args.split}'."
        )

    report = run_parity_test(
        split=args.split,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        configs_dir=args.configs_dir,
        runs_path=args.runs_path,
        bundle_dir=args.bundle_dir,
        target_env=args.target_env,
        models=args.models,
        runs=args.runs,
        device=args.device,
        eval_device=args.eval_device,
        demo_device=args.demo_device,
        cross_device=args.cross_device,
        fp16=args.fp16,
        n_images=args.n_images,
        eval_size=args.eval_size,
        locked_postprocess=args.locked_postprocess,
        out_path=args.out,
    )
    summary = {
        "target_env": report["target_env"],
        "precision": report["precision"],
        "n_images": report["n_images"],
        "all_passed": report["all_passed"],
        "models": {
            k: {
                "pixel_agreement_pct": v["pixel_agreement_pct"],
                "cm_exact_equal": v["cm_exact_equal"],
                "delta_miou_pp": v["delta_miou_pp"],
                "passed": v["passed"],
            }
            for k, v in report["models"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
