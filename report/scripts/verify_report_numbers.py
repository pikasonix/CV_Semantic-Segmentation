"""Automated cross-verification of LaTeX report numbers, references, citations, and syntax."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
REPORT_DIR = REPO_ROOT / "report"
SECTIONS_DIR = REPORT_DIR / "sections"
FIGURES_DIR = REPORT_DIR / "figures"
BIB_PATH = REPORT_DIR / "references.bib"
MAIN_TEX = REPORT_DIR / "main.tex"


def read_all_tex() -> dict[str, str]:
    files: dict[str, str] = {"main.tex": MAIN_TEX.read_text(encoding="utf-8")}
    for p in sorted(SECTIONS_DIR.glob("*.tex")):
        files[p.name] = p.read_text(encoding="utf-8")
    return files


def normalize_tex_numbers(text: str) -> str:
    """Normalize Vietnamese LaTeX decimal commas {,} to standard dots for matching."""
    return text.replace("{,}", ".").replace(",", ".")


def check_figures(tex_files: dict[str, str]) -> list[str]:
    errors: list[str] = []
    expected = [
        "fig1_qualitative_grid.png",
        "fig2_per_class_iou.png",
        "fig3_confusion_matrix.png",
        "fig4_top6_failures.png",
        "fig5_learning_curves.png",
        "fig6_pareto_tradeoff.png",
    ]
    for fname in expected:
        p = FIGURES_DIR / fname
        if not p.is_file():
            errors.append(f"Missing figure file: {p}")
            continue
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))
            if min(dpi) < 299.0:
                errors.append(f"Figure {fname} DPI < 300: {dpi}")

    for name, content in tex_files.items():
        # Strip comments before scanning \includegraphics
        clean = re.sub(r"(?<!\\)%.*", "", content)
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            img_ref = m.group(1).strip()
            candidate = FIGURES_DIR / img_ref
            if not candidate.is_file():
                errors.append(f"{name}: \\includegraphics target not found: {img_ref}")
    return errors


def check_labels_refs_cites(tex_files: dict[str, str]) -> list[str]:
    errors: list[str] = []
    labels: dict[str, list[str]] = {}
    refs: list[tuple[str, str]] = []
    cites: list[tuple[str, str]] = []

    for name, content in tex_files.items():
        clean = re.sub(r"(?<!\\)%.*", "", content)
        for m in re.finditer(r"\\label\{([^}]+)\}", clean):
            labels.setdefault(m.group(1).strip(), []).append(name)
        for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", clean):
            refs.append((name, m.group(1).strip()))
        for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            for key in m.group(1).split(","):
                cites.append((name, key.strip()))

    for lbl, srcs in labels.items():
        if len(srcs) > 1:
            errors.append(f"Duplicate \\label{{{lbl}}} in {srcs}")

    ref_keys = {ref_key for _, ref_key in refs}
    for src, ref_key in refs:
        if ref_key not in labels:
            errors.append(f"{src}: Undefined \\ref{{{ref_key}}}")

    for lbl, srcs in labels.items():
        if lbl.startswith(("fig:", "tab:")) and lbl not in ref_keys:
            errors.append(f"Unreferenced label \\label{{{lbl}}} from {srcs}")

    for name, content in tex_files.items():
        if name == "main.tex":
            continue
        clean = re.sub(r"(?<!\\)%.*", "", content)
        for env in ("figure", "table"):
            for m in re.finditer(rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", clean, flags=re.S):
                if not re.search(r"\\label\{(?:fig|tab):[^}]+\}", m.group(0)):
                    errors.append(f"{name}: {env} environment missing \\label{{fig/tab:...}}")

    bib_text = BIB_PATH.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    for src, ckey in cites:
        if ckey not in bib_keys:
            errors.append(f"{src}: Undefined \\cite{{{ckey}}}")

    return errors


def check_latex_syntax(tex_files: dict[str, str]) -> list[str]:
    errors: list[str] = []
    for name, content in tex_files.items():
        # Remove verbatim blocks for structural checks
        no_verb = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", content, flags=re.S)
        lines = no_verb.splitlines()

        brace_depth = 0
        env_stack: list[tuple[str, int]] = []
        in_math_env = False
        for idx, raw_line in enumerate(lines, 1):
            # Strip comments (unescaped %)
            line = re.sub(r"(?<!\\)%.*", "", raw_line)

            # Check brace balance ignoring \{ and \}
            stripped_esc = line.replace(r"\{", "").replace(r"\}", "")
            for ch in stripped_esc:
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth -= 1
                    if brace_depth < 0:
                        errors.append(f"{name}:{idx}: Extra closing brace '}}'")
                        brace_depth = 0

            # Check \begin{...} / \end{...}
            for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
                kind, env = m.group(1), m.group(2)
                if kind == "begin":
                    env_stack.append((env, idx))
                    if env in {"equation", "equation*", "align", "align*", "gather", "gather*"}:
                        in_math_env = True
                else:
                    if not env_stack or env_stack[-1][0] != env:
                        top = env_stack[-1] if env_stack else ("<empty>", 0)
                        errors.append(
                            f"{name}:{idx}: Mismatched \\end{{{env}}} (stack top: {top})"
                        )
                    else:
                        env_stack.pop()
                    if env in {"equation", "equation*", "align", "align*", "gather", "gather*"}:
                        in_math_env = any(
                            e in {"equation", "equation*", "align", "align*", "gather", "gather*"}
                            for e, _ in env_stack
                        )

            if in_math_env:
                continue

            # Check unescaped underscore outside math / \texttt / \url / \input / \includegraphics / etc.
            line_no_cmds = re.sub(
                r"\\(?:texttt|url|label|ref|eqref|cite|input|multicolumn)\{[^}]*\}",
                "",
                line,
            )
            line_no_cmds = re.sub(
                r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}",
                "",
                line_no_cmds,
            )
            # Handle nested braces inside \texttt{...} like \texttt{LR (\texttt{...})} or \texttt{x\_y}
            line_no_cmds = re.sub(r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", "", line_no_cmds)
            line_no_math = re.sub(r"\$[^$]*\$", "", line_no_cmds)
            if re.search(r"(?<!\\)_", line_no_math):
                errors.append(
                    f"{name}:{idx}: Potential unescaped '_' outside math/code: {line.strip()}"
                )

            # Check unescaped '&' outside tabular/tabularx/align
            in_tabular = any(e in {"tabular", "tabularx", "align", "align*", "cases"} for e, _ in env_stack)
            if not in_tabular and re.search(r"(?<!\\)&", line_no_math):
                errors.append(
                    f"{name}:{idx}: Potential unescaped '&' outside tabular/align: {line.strip()}"
                )

        if brace_depth != 0:
            errors.append(f"{name}: Unbalanced braces at EOF (depth={brace_depth})")
        if env_stack:
            errors.append(f"{name}: Unclosed environments at EOF: {env_stack}")

    return errors


def _assert_contains_pct(haystack: str, val: float, label: str, errors: list[str], decimals: int = 2) -> None:
    s = f"{val * 100.0:.{decimals}f}"
    if s not in haystack:
        errors.append(f"Missing expected value '{s}%' for {label}")


def check_numbers(tex_files: dict[str, str]) -> list[str]:
    errors: list[str] = []
    sec5 = normalize_tex_numbers(tex_files["05_results_analysis.tex"])
    sec6 = normalize_tex_numbers(tex_files["06_deployment_parity.tex"])
    sec8 = normalize_tex_numbers(tex_files["08_appendix.tex"])

    bench = json.loads((ARTIFACTS_DIR / "benchmark.json").read_text(encoding="utf-8"))
    speed = json.loads((ARTIFACTS_DIR / "speed_benchmark.json").read_text(encoding="utf-8"))
    lp = json.loads((ARTIFACTS_DIR / "locked_postprocess.json").read_text(encoding="utf-8"))
    gate = json.loads((ARTIFACTS_DIR / "gate_decision.json").read_text(encoding="utf-8"))
    parity = json.loads((ARTIFACTS_DIR / "parity_report_local_cpu.json").read_text(encoding="utf-8"))
    top6 = json.loads((ARTIFACTS_DIR / "plots" / "top6_failures.json").read_text(encoding="utf-8"))
    merged = json.loads((ARTIFACTS_DIR / "runs_merged.json").read_text(encoding="utf-8"))

    # 1. Main table & extra_rows (U-Net MiT-B2)
    for row in bench["main_table"] + [r for r in bench["extra_rows"] if r.get("status") == "done"]:
        lbl = row["label"]
        raw = row["raw"]
        post = row["post"]
        assert raw["std"] is None and post["std"] is None, f"Expected std=None for {lbl}"
        _assert_contains_pct(sec5, raw["miou_mean"], f"{lbl} raw mIoU", errors)
        _assert_contains_pct(sec5, post["miou_mean"], f"{lbl} post mIoU", errors)
        _assert_contains_pct(sec5, post["ci95_low"], f"{lbl} post CI low", errors)
        _assert_contains_pct(sec5, post["ci95_high"], f"{lbl} post CI high", errors)
        _assert_contains_pct(sec5, post["mdice"], f"{lbl} post mDice", errors)
        _assert_contains_pct(sec5, post["pa"], f"{lbl} post PA", errors)
        for w in ("5", "10", "15"):
            _assert_contains_pct(sec5, post["trimap_miou"][w], f"{lbl} trimap w={w}", errors)

    # Check std = N/A rule on benchmark table
    if "std" not in sec5 or "N/A" not in sec5:
        errors.append("05_results_analysis.tex must explicitly mark std = N/A for n < 3")

    # 2. Ablation B0 + summary + gate
    for row in bench["ablation_b0"]:
        _assert_contains_pct(sec5, row["raw"]["miou_mean"], f"ablation {row['run_id']}", errors)
    ab_sum = bench["ablation_b0_summary"]
    _assert_contains_pct(sec5, ab_sum["miou_mean"], "ablation 3-seed mean", errors)
    _assert_contains_pct(sec5, ab_sum["std"], "ablation 3-seed std", errors)
    _assert_contains_pct(sec5, ab_sum["range"], "ablation 3-seed range", errors)
    if gate["use_best_recipe"] is not False:
        errors.append("Unexpected gate use_best_recipe != False")

    # 3. Locked postprocess candidates
    for cand in lp["candidates"]:
        _assert_contains_pct(sec5, cand["miou"], f"postprocess {cand['name']} miou", errors)
        _assert_contains_pct(sec5, cand["bird_iou"], f"postprocess {cand['name']} bird", errors)
        _assert_contains_pct(sec5, cand["bottle_iou"], f"postprocess {cand['name']} bottle", errors)

    # 4. Speed benchmark
    for mname, sp in speed["models"].items():
        if f"{sp['params_m']:.2f}" not in sec5:
            errors.append(f"Missing params_m for {mname}")
        if f"{sp['gflops']:.2f}" not in sec5:
            errors.append(f"Missing gflops for {mname}")
        if f"{sp['fp32']['fps']:.2f}" not in sec5 or f"{sp['fp16']['fps']:.2f}" not in sec5:
            errors.append(f"Missing FPS for {mname}")
        if f"{sp['fp32']['peak_vram_mb']:.2f}" not in sec5 or f"{sp['fp16']['peak_vram_mb']:.2f}" not in sec5:
            errors.append(f"Missing peak VRAM for {mname}")

    # 5. Top-6 failures
    for entry in top6["failures"]:
        fid = entry["id"].replace("_", r"\_")
        if fid not in tex_files["05_results_analysis.tex"]:
            errors.append(f"Missing top6 failure ID {entry['id']} in 05_results_analysis.tex")
        _assert_contains_pct(sec5, entry["miou"], f"top6 {entry['id']} mIoU", errors)

    # 6. Parity report
    if "3.672.640" not in sec6:
        errors.append("Missing total_pixels 3.672.640 in 06_deployment_parity.tex")
    for mname, mres in parity["models"].items():
        if mres["run_id"].replace("_", r"\_") not in tex_files["06_deployment_parity.tex"]:
            errors.append(f"Missing parity run_id {mres['run_id']} in 06_deployment_parity.tex")
        if f"{mres['pixel_agreement_pct']:.2f}" not in sec6:
            errors.append(f"Missing parity pixel agreement for {mname}")

    # 7. All 19 runs in Appendix
    for r in merged["runs"]:
        rid_esc = r["run_id"].replace("_", r"\_")
        if rid_esc not in tex_files["08_appendix.tex"]:
            errors.append(f"Missing run_id {r['run_id']} in 08_appendix.tex")
        dev_m = r["state"].get("best_dev_miou")
        if dev_m is not None:
            _assert_contains_pct(sec8, dev_m, f"appendix {r['run_id']} dev_miou", errors)

    return errors


def main() -> int:
    tex_files = {k: v.replace("\\allowbreak ", "").replace("\\allowbreak", "") for k, v in read_all_tex().items()}
    all_errors: list[str] = []
    all_errors.extend(check_figures(tex_files))
    all_errors.extend(check_labels_refs_cites(tex_files))
    all_errors.extend(check_latex_syntax(tex_files))
    all_errors.extend(check_numbers(tex_files))

    if all_errors:
        print(f"FAILED with {len(all_errors)} issue(s):")
        for err in all_errors:
            print(" -", err)
        return 1

    print("ALL CHECKS PASSED:")
    print(" - 6 core figures present at 300 DPI and all \\includegraphics targets valid")
    print(" - All \\label / \\ref / \\cite resolved and every table/figure has an active \\ref")
    print(" - Balanced LaTeX braces, environments, and escaped special chars")
    print(" - 100% numeric cross-verification against artifacts/*.json passed (0 discrepancies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
