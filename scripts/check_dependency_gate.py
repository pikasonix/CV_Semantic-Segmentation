"""Check D12 Dependency Gate across the 8 ablation_b0 runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


BASE_SEED_RUN_IDS = (
    "ab_b0_base_s1",
    "ab_b0_base_s2",
    "ab_b0_base_s3",
)

FACTOR_VARIANTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "loss": ("loss_type", ("ab_b0_loss_ce", "ab_b0_loss_focal_dice")),
    "aug": ("aug_mode", ("ab_b0_aug_basic",)),
    "res": ("img_size", ("ab_b0_res_256", "ab_b0_res_384")),
}

ALL_ABLATION_RUN_IDS = BASE_SEED_RUN_IDS + tuple(
    rid for _, rids in FACTOR_VARIANTS.values() for rid in rids
)


def _verify_ablation_homogeneity(
    run_ids: tuple[str, ...],
    artifacts_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Ensure all 8 ablation_b0 runs share identical platform, gpu_name, and lib_versions."""
    _ensure_repo_root()
    from seg_core.runs_io import read_state, state_path_for

    states: dict[str, dict[str, Any]] = {}
    for rid in run_ids:
        s_path = state_path_for(rid, artifacts_dir)
        if not s_path.exists():
            raise FileNotFoundError(
                f"Missing state.json for ablation run '{rid}': {s_path}"
            )
        st = read_state(rid, artifacts_dir)
        if (
            not st.get("platform")
            or not st.get("gpu_name")
            or not isinstance(st.get("lib_versions"), dict)
            or len(st["lib_versions"]) == 0
        ):
            raise ValueError(
                f"Ablation run '{rid}' is missing required homogeneity metadata "
                "(platform, gpu_name, lib_versions) in state.json."
            )
        states[rid] = st

    ref_id = run_ids[0]
    ref = states[ref_id]
    for rid in run_ids[1:]:
        st = states[rid]
        mismatches: list[str] = []
        for field in ("platform", "gpu_name", "lib_versions"):
            if st[field] != ref[field]:
                mismatches.append(f"{field}: {st[field]!r} != {ref[field]!r}")
        if mismatches:
            raise ValueError(
                f"Ablation environment mismatch between '{ref_id}' and '{rid}' "
                f"(cannot mix Kaggle/Colab or different library versions): {'; '.join(mismatches)}"
            )
    return states


def check_dependency_gate(
    runs_json: Path | str = Path("runs.json"),
    artifacts_dir: Path | str | None = None,
    out_path: Path | str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate D12 Dependency Gate on dev raw confusion matrices and write gate_decision.json."""
    _ensure_repo_root()
    from seg_core.metrics import metrics_from_confusion_matrix, paired_bootstrap_delta_ci
    from seg_core.runs_io import (
        atomic_write_json,
        get_artifacts_dir,
        load_spec,
        resolve_run,
        run_dir_for,
    )

    art_dir = get_artifacts_dir(artifacts_dir)
    spec = load_spec(runs_json)
    ab_in_spec = {
        r["run_id"] for r in spec.get("runs", []) if r.get("group") == "ablation_b0"
    }
    missing_spec = sorted(set(ALL_ABLATION_RUN_IDS) - ab_in_spec)
    if missing_spec:
        raise ValueError(f"Missing expected ablation_b0 runs in {runs_json}: {missing_spec}")

    _verify_ablation_homogeneity(ALL_ABLATION_RUN_IDS, art_dir)

    cms_by_id: dict[str, np.ndarray] = {}
    mious: dict[str, float] = {}
    for rid in ALL_ABLATION_RUN_IDS:
        cm_path = run_dir_for(rid, art_dir) / "eval_dev" / "per_image_cm_raw.npy"
        if not cm_path.exists():
            raise FileNotFoundError(
                f"Missing dev evaluation confusion matrix for '{rid}': {cm_path}"
            )
        cms = np.load(cm_path)
        if cms.ndim != 3 or cms.shape[0] == 0:
            raise ValueError(f"Invalid per_image_cm_raw shape for '{rid}': {cms.shape}")
        cms_by_id[rid] = cms
        miou = float(metrics_from_confusion_matrix(cms.sum(axis=0))["miou"])
        mious[rid] = miou

    seed3_mious = [mious[rid] for rid in BASE_SEED_RUN_IDS]
    seed3_mean = float(np.mean(seed3_mious))
    seed3_range = float(np.max(seed3_mious) - np.min(seed3_mious))

    base_s1_id = BASE_SEED_RUN_IDS[0]
    cms_s1 = cms_by_id[base_s1_id]
    miou_s1 = mious[base_s1_id]
    base_cfg = resolve_run(base_s1_id, runs_path=runs_json)

    ablation_results: list[dict[str, Any]] = []
    selected_by_factor: dict[str, str | None] = {}
    recipe: dict[str, Any] = {
        "loss_type": base_cfg["loss_type"],
        "aug_mode": base_cfg["aug_mode"],
        "img_size": int(base_cfg["img_size"]),
    }

    for factor_name, (cfg_field, variant_ids) in FACTOR_VARIANTS.items():
        passing_candidates: list[dict[str, Any]] = []
        for vid in variant_ids:
            v_cfg = resolve_run(vid, runs_path=runs_json)
            ci = paired_bootstrap_delta_ci(
                cms_by_id[vid],
                cms_s1,
                n_resamples=n_resamples,
                seed=seed,
            )
            delta_vs_s1 = float(mious[vid] - miou_s1)
            delta_vs_3seed_mean = float(mious[vid] - seed3_mean)

            cond1_ci_positive = bool(
                delta_vs_s1 > 0.0
                and ci["excludes_zero"]
                and float(ci["ci_low_2_5"]) > 0.0
            )
            cond2_beats_range = bool(delta_vs_3seed_mean > seed3_range)
            passed_gate = bool(cond1_ci_positive and cond2_beats_range)

            entry = {
                "run_id": vid,
                "factor": factor_name,
                "field": cfg_field,
                "value": v_cfg[cfg_field],
                "miou": mious[vid],
                "delta_vs_s1": delta_vs_s1,
                "ci95": {
                    "mean_delta": float(ci["mean_delta"]),
                    "ci_low_2_5": float(ci["ci_low_2_5"]),
                    "ci_high_97_5": float(ci["ci_high_97_5"]),
                    "excludes_zero": bool(ci["excludes_zero"]),
                },
                "delta_vs_3seed_mean": delta_vs_3seed_mean,
                "seed3_range": seed3_range,
                "cond1_ci_positive": cond1_ci_positive,
                "cond2_beats_3seed_range": cond2_beats_range,
                "passed_gate": passed_gate,
            }
            ablation_results.append(entry)
            if passed_gate:
                passing_candidates.append(entry)

        if passing_candidates:
            best = max(
                passing_candidates,
                key=lambda item: (item["delta_vs_s1"], item["delta_vs_3seed_mean"]),
            )
            selected_by_factor[factor_name] = str(best["run_id"])
            recipe[cfg_field] = best["value"]
        else:
            selected_by_factor[factor_name] = None

    use_best_recipe = any(v is not None for v in selected_by_factor.values())
    if use_best_recipe:
        winners = [f"{k}={v}" for k, v in selected_by_factor.items() if v is not None]
        reason = (
            f"Gate passed for factor(s): {', '.join(winners)}. "
            f"Combined recipe: {recipe}."
        )
        next_action = "run_bm_segformer_b2_best_recipe"
    else:
        reason = (
            "No ablation variant passed both D12 gate conditions "
            "(95% paired CI > 0 vs s1 and delta vs 3-seed mean > 3-seed range)."
        )
        next_action = "skip_bm_segformer_b2_best_recipe"

    decision: dict[str, Any] = {
        "base_3seed": {
            "run_ids": list(BASE_SEED_RUN_IDS),
            "mious": {rid: mious[rid] for rid in BASE_SEED_RUN_IDS},
            "mean": seed3_mean,
            "range": seed3_range,
        },
        "ablations": ablation_results,
        "selected_by_factor": selected_by_factor,
        "recipe": recipe,
        "use_best_recipe": use_best_recipe,
        "reason": reason,
        "next_action": next_action,
    }

    target_out = Path(out_path) if out_path is not None else (art_dir / "gate_decision.json")
    atomic_write_json(target_out, decision)
    return decision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check D12 Dependency Gate on B0 ablations.")
    parser.add_argument("--runs-json", type=Path, default=Path("runs.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        decision = check_dependency_gate(
            runs_json=args.runs_json,
            artifacts_dir=args.artifacts_dir,
            out_path=args.out,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        print(
            f"Gate decision: use_best_recipe={decision['use_best_recipe']} | "
            f"recipe={decision['recipe']} | next_action={decision['next_action']}"
        )
        return 0
    except Exception as exc:
        print(f"DEPENDENCY GATE ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
