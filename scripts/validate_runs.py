"""Validate runs.json schema against Section 2 and Decision Log (P2.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SUPPORTED_MODELS = {
    "segformer_b0",
    "segformer_b2",
    "unet_r34",
    "deeplabv3plus_r50",
    "unet_mit_b2",
}
SUPPORTED_LOSSES = {"ce", "ce_dice", "focal_dice"}
SUPPORTED_AUG_MODES = {"full", "basic"}
REQUIRED_RESOLVED_FIELDS = {
    "run_id",
    "group",
    "model_name",
    "epochs",
    "seed",
    "batch_size",
    "accum_steps",
    "img_size",
    "loss_type",
    "loss_lambda",
    "aug_mode",
    "mask_source",
    "warmup_epochs",
    "scheduler",
    "power",
    "weight_decay",
    "max_wall_hours",
    "encoder_lr",
    "decoder_lr",
    "parent_run_id",
}


def validate_runs_data(spec: dict[str, Any]) -> list[str]:
    """Validate an already-loaded runs.json dict. Returns list of run_ids or raises ValueError."""
    if not isinstance(spec, dict):
        raise ValueError("runs.json top-level must be a JSON object")
    if "defaults" not in spec or not isinstance(spec["defaults"], dict):
        raise ValueError("runs.json must contain a 'defaults' object")
    if "runs" not in spec or not isinstance(spec["runs"], list):
        raise ValueError("runs.json must contain a 'runs' array")

    defaults = spec["defaults"]
    runs = spec["runs"]
    if len(runs) != 19:
        raise ValueError(f"Expected exactly 19 runs in runs.json, got {len(runs)}")

    run_ids: list[str] = []
    seen: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}

    for idx, raw_run in enumerate(runs):
        if not isinstance(raw_run, dict):
            raise ValueError(f"Run at index {idx} must be a JSON object")
        merged = {**defaults, **raw_run}
        missing = sorted(k for k in REQUIRED_RESOLVED_FIELDS if k not in merged)
        if missing:
            raise ValueError(
                f"Run '{merged.get('run_id', f'index_{idx}')}' missing required fields: {missing}"
            )
        rid = merged["run_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid run_id at index {idx}: {rid!r}")
        if rid in seen:
            raise ValueError(f"Duplicate run_id found: '{rid}'")
        seen.add(rid)
        run_ids.append(rid)
        by_id[rid] = merged

        if merged["model_name"] not in SUPPORTED_MODELS:
            raise ValueError(f"Run '{rid}' has unsupported model_name '{merged['model_name']}'")
        if not isinstance(merged["epochs"], int) or merged["epochs"] <= 0:
            raise ValueError(
                f"Run '{rid}' must have positive integer epochs, got {merged['epochs']!r}"
            )
        if not isinstance(merged["batch_size"], int) or merged["batch_size"] < 8:
            raise ValueError(f"Run '{rid}' batch_size must be >= 8, got {merged['batch_size']!r}")
        if merged["loss_type"] not in SUPPORTED_LOSSES:
            raise ValueError(f"Run '{rid}' unsupported loss_type '{merged['loss_type']}'")
        if merged["aug_mode"] not in SUPPORTED_AUG_MODES:
            raise ValueError(f"Run '{rid}' unsupported aug_mode '{merged['aug_mode']}'")

    # Validate parent_run_id references
    for rid, merged in by_id.items():
        parent_id = merged["parent_run_id"]
        if parent_id is not None:
            if parent_id not in seen:
                raise ValueError(f"Run '{rid}' references unknown parent_run_id '{parent_id}'")
            if parent_id == rid:
                raise ValueError(f"Run '{rid}' cannot set parent_run_id to itself")

    # Validate bm_segformer_b2_best_recipe rules (Section 2 & Appendix B)
    best_recipe = by_id.get("bm_segformer_b2_best_recipe")
    if best_recipe is None:
        raise ValueError("Missing required run 'bm_segformer_b2_best_recipe'")
    if best_recipe["group"] != "week1_confirm":
        raise ValueError(
            "'bm_segformer_b2_best_recipe' group must be 'week1_confirm', "
            f"got '{best_recipe['group']}'"
        )
    if best_recipe["parent_run_id"] is not None:
        raise ValueError("'bm_segformer_b2_best_recipe' parent_run_id must be null")
    if best_recipe.get("conditional") is not True:
        raise ValueError("'bm_segformer_b2_best_recipe' must have conditional=true")
    if best_recipe.get("compare_to") != "bm_segformer_b2_s1":
        raise ValueError("'bm_segformer_b2_best_recipe' must have compare_to='bm_segformer_b2_s1'")

    # Validate ft2_* rules (Section 2 & Appendix A/B)
    for ft2_id in ("ft2_segformer_b2_voc_mask", "ft2_segformer_b2_aug_ctrl"):
        ft2 = by_id.get(ft2_id)
        if ft2 is None:
            raise ValueError(f"Missing required ft2 run '{ft2_id}'")
        if ft2["epochs"] != 8:
            raise ValueError(f"'{ft2_id}' must have epochs=8, got {ft2['epochs']}")
        if ft2["warmup_epochs"] != 1:
            raise ValueError(f"'{ft2_id}' must have warmup_epochs=1, got {ft2['warmup_epochs']}")
        if ft2["parent_run_id"] is None:
            raise ValueError(f"'{ft2_id}' must have non-null parent_run_id")

    return run_ids


def validate_runs_file(runs_path: Path | str) -> list[str]:
    """Load and validate a runs.json file."""
    path = Path(runs_path)
    if not path.exists():
        raise FileNotFoundError(f"runs spec file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return validate_runs_data(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate runs.json spec (19 runs).")
    parser.add_argument("runs_path", nargs="?", type=Path, default=Path("runs.json"))
    args = parser.parse_args()

    try:
        run_ids = validate_runs_file(args.runs_path)
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"OK: validated {len(run_ids)} runs in {args.runs_path}")


if __name__ == "__main__":
    main()
