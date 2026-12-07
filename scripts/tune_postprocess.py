"""Sequential post-processing tuning on internal dev split only (D7, P3B.1)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


logger = logging.getLogger(__name__)

MIN_AREA_GRID: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5)
MAX_SMALL_CLASS_DROP_PP: float = 0.5
DENSECRF_MAX_IMAGES: int = 200


def _clean_float(val: float) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return float(val)


def _eval_cm_metrics(cm: np.ndarray) -> dict[str, Any]:
    _ensure_repo_root()
    from seg_core.constants import VOC_CLASSES
    from seg_core.metrics import metrics_from_confusion_matrix

    m = metrics_from_confusion_matrix(cm)
    bird_idx = VOC_CLASSES.index("bird")
    bottle_idx = VOC_CLASSES.index("bottle")
    return {
        "miou": float(m["miou"]),
        "mdice": float(m["mdice"]),
        "pa": float(m["pa"]),
        "bird_iou": float(m["per_class_iou"][bird_idx]),
        "bottle_iou": float(m["per_class_iou"][bottle_idx]),
    }


def select_postprocess_config(
    candidates: list[dict[str, Any]],
    max_drop_pp: float = MAX_SMALL_CLASS_DROP_PP,
) -> dict[str, Any]:
    """Select locked post-processing config following P3B.1 rules and tie-breaking.

    Sequence: raw argmax -> H-Flip TTA -> TTA + CC filter (min_area_pct in {0.05, 0.1, 0.25, 0.5}).
    CC filter is enabled only if dev mIoU strictly increases AND neither bird nor bottle IoU drops
    by more than `max_drop_pp` percentage points compared to H-Flip TTA. Ties prefer simpler config.
    """
    raw_cand = next(
        (c for c in candidates if not c["use_tta"] and not c["use_cc_filter"]),
        None,
    )
    tta_cand = next(
        (c for c in candidates if c["use_tta"] and not c["use_cc_filter"]),
        None,
    )
    if raw_cand is None or tta_cand is None:
        raise ValueError("Candidates must include both 'raw' and 'tta' baseline entries.")

    # Step 1: raw vs H-Flip TTA (ties choose simpler raw)
    if float(tta_cand["miou"]) > float(raw_cand["miou"]) + 1e-12:
        baseline = tta_cand
    else:
        baseline = raw_cand

    tta_miou = float(tta_cand["miou"])
    tta_bird = float(tta_cand.get("bird_iou", float("nan")))
    tta_bottle = float(tta_cand.get("bottle_iou", float("nan")))
    base_miou = float(baseline["miou"])

    enriched: list[dict[str, Any]] = []
    passing_cc: list[dict[str, Any]] = []

    for cand in candidates:
        c_miou = float(cand["miou"])
        c_bird = float(cand.get("bird_iou", float("nan")))
        c_bottle = float(cand.get("bottle_iou", float("nan")))

        if math.isnan(tta_bird):
            bird_delta_pp: float | None = None
            bird_ok = True
        elif math.isnan(c_bird):
            bird_delta_pp = -tta_bird * 100.0
            bird_ok = False
        else:
            bird_delta_pp = (c_bird - tta_bird) * 100.0
            bird_ok = bird_delta_pp >= (-max_drop_pp - 1e-9)

        if math.isnan(tta_bottle):
            bottle_delta_pp: float | None = None
            bottle_ok = True
        elif math.isnan(c_bottle):
            bottle_delta_pp = -tta_bottle * 100.0
            bottle_ok = False
        else:
            bottle_delta_pp = (c_bottle - tta_bottle) * 100.0
            bottle_ok = bottle_delta_pp >= (-max_drop_pp - 1e-9)

        passes_protection = bool(bird_ok and bottle_ok)
        improves_miou = bool(
            cand["use_cc_filter"]
            and c_miou > tta_miou + 1e-12
            and c_miou > base_miou + 1e-12
        )

        row = {
            "name": str(cand["name"]),
            "use_tta": bool(cand["use_tta"]),
            "use_cc_filter": bool(cand["use_cc_filter"]),
            "min_area_pct": float(cand.get("min_area_pct", 0.0)),
            "miou": _clean_float(c_miou),
            "bird_iou": _clean_float(c_bird),
            "bottle_iou": _clean_float(c_bottle),
            "delta_miou_vs_tta_pp": _clean_float((c_miou - tta_miou) * 100.0),
            "delta_bird_pp_vs_tta": _clean_float(bird_delta_pp)
            if bird_delta_pp is not None
            else None,
            "delta_bottle_pp_vs_tta": _clean_float(bottle_delta_pp)
            if bottle_delta_pp is not None
            else None,
            "passes_protection": passes_protection,
            "eligible_for_selection": bool(improves_miou and passes_protection),
        }
        enriched.append(row)
        if cand["use_cc_filter"] and improves_miou and passes_protection:
            passing_cc.append(row)

    if passing_cc:
        # Highest mIoU wins; ties pick smaller min_area_pct (simpler / less aggressive filtering)
        best_row = max(
            passing_cc,
            key=lambda r: (round(float(r["miou"]), 12), -float(r["min_area_pct"])),
        )
        selected = {
            "use_tta": True,
            "use_cc_filter": True,
            "min_area_pct": float(best_row["min_area_pct"]),
            "selected_config": best_row["name"],
        }
    else:
        selected = {
            "use_tta": bool(baseline["use_tta"]),
            "use_cc_filter": False,
            "min_area_pct": 0.0,
            "selected_config": str(baseline["name"]),
        }

    return {
        **selected,
        "candidates": enriched,
    }


def _apply_densecrf_single(image_np: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Run DenseCRF on a single image (C, H, W) probabilities."""
    import pydensecrf.densecrf as dcrf  # type: ignore[import-not-found]
    from pydensecrf.utils import unary_from_softmax  # type: ignore[import-not-found]

    num_classes, h, w = probs.shape
    d = dcrf.DenseCRF2D(w, h, num_classes)
    unary = unary_from_softmax(np.ascontiguousarray(probs, dtype=np.float32))
    d.setUnaryEnergy(unary)
    d.addPairwiseGaussian(sxy=3, compat=3)
    d.addPairwiseBilateral(sxy=50, srgb=5, rgbim=np.ascontiguousarray(image_np), compat=5)
    q = d.inference(5)
    return np.argmax(q, axis=0).reshape(h, w).astype(np.uint8)


def tune_postprocess(
    run_id: str = "bm_segformer_b2_s1",
    split: str = "dev",
    data_dir: Path | str = Path("data"),
    artifacts_dir: Path | str | None = None,
    runs_path: Path | str = Path("runs.json"),
    configs_dir: Path | str = Path("configs"),
    checkpoint_path: Path | str | None = None,
    out_path: Path | str | None = None,
    device: str | torch.device | None = None,
    fp16: bool = False,
    enable_densecrf: bool = False,
    min_area_grid: tuple[float, ...] = MIN_AREA_GRID,
) -> dict[str, Any]:
    """Tune post-processing sequentially on internal dev split and save locked_postprocess.json."""
    if split != "dev":
        raise ValueError(
            f"tune_postprocess.py only runs on internal 'dev' split (D7), got split='{split}'."
        )

    _ensure_repo_root()
    from seg_core.constants import NUM_CLASSES
    from seg_core.dataset import load_voc_image, load_voc_mask
    from seg_core.inference import predict_probs_with_raw
    from seg_core.metrics import compute_confusion_matrix
    from seg_core.models import build_model
    from seg_core.postprocess import filter_connected_components
    from seg_core.runs_io import atomic_write_json, get_artifacts_dir, resolve_run, run_dir_for
    from seg_core.transforms import build_eval_transform

    art_dir = get_artifacts_dir(artifacts_dir)
    run_cfg = resolve_run(run_id, runs_path=runs_path)
    model_name = str(run_cfg["model_name"])
    eval_size = int(run_cfg["img_size"])

    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else (run_dir_for(run_id, art_dir) / "best.pt")
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for '{run_id}': {ckpt_path}")

    data_root = Path(data_dir)
    splits_path = data_root / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits.json in data directory: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    items = splits.get("dev")
    if not isinstance(items, list) or len(items) == 0:
        raise ValueError(f"Empty or invalid 'dev' split in {splits_path}")

    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_fp16 = bool(fp16 and torch_device.type == "cuda" and torch.cuda.is_available())

    model = build_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        init="random",
        configs_dir=configs_dir,
        checkpoint_path=ckpt_path,
    )
    model.to(torch_device)
    model.eval()
    eval_tf = build_eval_transform(eval_size)

    has_densecrf = False
    densecrf_warning: str | None = None
    if enable_densecrf:
        try:
            import pydensecrf  # noqa: F401  # type: ignore[import-not-found]

            has_densecrf = True
        except ImportError:
            densecrf_warning = (
                "pydensecrf is not installed; skipping optional DenseCRF evaluation."
            )
            warnings.warn(densecrf_warning, stacklevel=2)
            print(f"WARNING: {densecrf_warning}", file=sys.stderr)

    cm_raw = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_tta = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    cm_cc_map: dict[float, np.ndarray] = {
        float(pct): np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for pct in min_area_grid
    }
    cm_crf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    crf_limit = min(DENSECRF_MAX_IMAGES, len(items))

    for idx, item in enumerate(items):
        img_p = Path(item["image"])
        mask_p = Path(item["mask"])
        if not img_p.is_absolute():
            img_p = data_root / img_p
        if not mask_p.is_absolute():
            mask_p = data_root / mask_p

        image_np = load_voc_image(img_p)
        target_mask = load_voc_mask(mask_p)

        probs_raw, probs_tta = predict_probs_with_raw(
            model=model,
            image_np=image_np,
            eval_size=eval_size,
            device=torch_device,
            use_fp16=use_fp16,
            use_tta=True,
            eval_tf=eval_tf,
        )

        pred_raw = probs_raw.argmax(axis=0).astype(np.uint8)
        pred_tta = probs_tta.argmax(axis=0).astype(np.uint8)
        cm_raw += compute_confusion_matrix(pred_raw, target_mask)
        cm_tta += compute_confusion_matrix(pred_tta, target_mask)

        for pct in min_area_grid:
            pct_f = float(pct)
            pred_cc, _ = filter_connected_components(probs_tta, min_area_pct=pct_f)
            cm_cc_map[pct_f] += compute_confusion_matrix(pred_cc, target_mask)

        if has_densecrf and idx < crf_limit:
            pred_crf = _apply_densecrf_single(image_np, probs_tta)
            cm_crf += compute_confusion_matrix(pred_crf, target_mask)

    raw_m = _eval_cm_metrics(cm_raw)
    tta_m = _eval_cm_metrics(cm_tta)
    candidates: list[dict[str, Any]] = [
        {"name": "raw", "use_tta": False, "use_cc_filter": False, "min_area_pct": 0.0, **raw_m},
        {"name": "tta", "use_tta": True, "use_cc_filter": False, "min_area_pct": 0.0, **tta_m},
    ]
    for pct in min_area_grid:
        pct_f = float(pct)
        cc_m = _eval_cm_metrics(cm_cc_map[pct_f])
        candidates.append(
            {
                "name": f"tta_cc_{pct_f}",
                "use_tta": True,
                "use_cc_filter": True,
                "min_area_pct": pct_f,
                **cc_m,
            }
        )

    decision = select_postprocess_config(candidates, max_drop_pp=MAX_SMALL_CLASS_DROP_PP)

    densecrf_info: dict[str, Any] = {
        "enabled": bool(enable_densecrf),
        "available": bool(has_densecrf),
        "n_images": int(crf_limit) if has_densecrf else 0,
        "warning": densecrf_warning,
        "metrics": _eval_cm_metrics(cm_crf) if has_densecrf else None,
    }

    result: dict[str, Any] = {
        "use_tta": bool(decision["use_tta"]),
        "use_cc_filter": bool(decision["use_cc_filter"]),
        "min_area_pct": float(decision["min_area_pct"]),
        "tuned_on_run": run_id,
        "split": "dev",
        "n_images": int(len(items)),
        "selected_config": decision["selected_config"],
        "bird_bottle_protection_pp": MAX_SMALL_CLASS_DROP_PP,
        "candidates": decision["candidates"],
        "densecrf": densecrf_info,
    }

    target_out = Path(out_path) if out_path is not None else (art_dir / "locked_postprocess.json")
    atomic_write_json(target_out, result)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune post-processing configuration on internal dev split (D7, P3B.1)."
    )
    parser.add_argument("--run-id", default="bm_segformer_b2_s1")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--enable-densecrf", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.split != "dev":
        raise ValueError(
            f"tune_postprocess.py only runs on internal 'dev' split (D7), got split='{args.split}'."
        )
    try:
        res = tune_postprocess(
            run_id=args.run_id,
            split=args.split,
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            runs_path=args.runs_path,
            configs_dir=args.configs_dir,
            checkpoint_path=args.checkpoint_path,
            out_path=args.out,
            device=args.device,
            fp16=args.fp16,
            enable_densecrf=args.enable_densecrf,
        )
        print(
            json.dumps(
                {
                    "selected_config": res["selected_config"],
                    "use_tta": res["use_tta"],
                    "use_cc_filter": res["use_cc_filter"],
                    "min_area_pct": res["min_area_pct"],
                    "n_images": res["n_images"],
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(f"TUNE POSTPROCESS ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
