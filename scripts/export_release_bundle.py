"""Xuất release_bundle sạch và static Space (P4B.2)."""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _ensure_repo_root() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


PLOT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "fig1_qualitative_grid.png",
        "Hình 1 — Lưới đối chiếu trực quan 5 cột (Input, Ground Truth, U-Net R34, "
        "DeepLabv3+ R50, SegFormer-B2)",
        "So sánh trực quan trên tập PASCAL VOC 2012 val sau hậu xử lý.",
    ),
    (
        "fig2_per_class_iou.png",
        "Hình 2 — Per-Class IoU trên 21 lớp PASCAL VOC 2012",
        "Biểu đồ cột ngang so sánh IoU từng lớp giữa các kiến trúc chính.",
    ),
    (
        "fig3_confusion_matrix.png",
        "Hình 3 — Ma trận nhầm lẫn chuẩn hóa 21×21",
        "Phân bố nhầm lẫn giữa các lớp đối tượng và nền trên VOC 2012 val.",
    ),
    (
        "fig4_top6_failures.png",
        "Hình 4 — Top-6 ca thất bại (IoU thấp nhất) và Error Map",
        "Các trường hợp dự đoán kém nhất của SegFormer-B2 kèm bản đồ lỗi FP/FN.",
    ),
)

IGNORE_COPY_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    ".cache",
    "*.tmp",
)

FORBIDDEN_DIR_NAMES = {
    ".git",
    ".cache",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


def assert_no_forbidden_files(bundle_dir: Path) -> None:
    """Kiểm tra release_bundle không chứa last*.pt, *sync*, .tmp hay file cache/git."""
    violations: list[str] = []
    for path in bundle_dir.rglob("*"):
        rel = path.relative_to(bundle_dir)
        parts_lower = [p.lower() for p in rel.parts]
        if any(part in FORBIDDEN_DIR_NAMES for part in parts_lower):
            violations.append(str(rel))
            continue
        if path.is_file():
            name = path.name.lower()
            if (
                (name.startswith("last") and name.endswith(".pt"))
                or ("sync" in name and not name.endswith(".py"))
                or name.endswith(".tmp")
                or name.endswith(".pyc")
                or name.endswith(".pyo")
            ):
                violations.append(str(rel))
    if violations:
        raise RuntimeError(
            "Release bundle contains forbidden files/directories: " + ", ".join(sorted(violations))
        )


def _read_eval_miou(run_dir: Path, split: str) -> float | None:
    summary_path = run_dir / f"eval_{split}" / "summary.json"
    if not summary_path.is_file():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    for branch in ("post", "raw"):
        branch_data = data.get(branch)
        if isinstance(branch_data, dict):
            val = branch_data.get("miou")
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return float(val)
    return None


def _load_merged_states(art_dir: Path) -> dict[str, dict[str, Any]]:
    merged_path = art_dir / "runs_merged.json"
    if not merged_path.is_file():
        return {}
    try:
        payload = json.loads(merged_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for entry in payload.get("runs", []):
        rid = entry.get("run_id")
        st = entry.get("state")
        if isinstance(rid, str) and isinstance(st, dict):
            out[rid] = st
    return out


def _select_best_checkpoint(
    spec_key: str,
    spec_run_id: str,
    spec_model_name: str,
    spec_optional: bool,
    runs_spec: dict[str, Any] | None,
    merged_states: dict[str, dict[str, Any]],
    art_dir: Path,
) -> dict[str, Any] | None:
    _ensure_repo_root()
    from seg_core.runs_io import read_state, run_dir_for, state_path_for

    candidates: list[str] = [spec_run_id]
    if not spec_optional and runs_spec is not None:
        for raw_run in runs_spec.get("runs", []):
            rid = raw_run.get("run_id")
            if (
                isinstance(rid, str)
                and rid not in candidates
                and raw_run.get("model_name") == spec_model_name
                and raw_run.get("group") in {"benchmark", "week2"}
            ):
                candidates.append(rid)

    eligible: list[dict[str, Any]] = []
    for idx, rid in enumerate(candidates):
        if state_path_for(rid, art_dir).is_file():
            state = read_state(rid, art_dir)
        elif rid in merged_states:
            state = merged_states[rid]
        else:
            state = {}

        if state.get("status") != "done":
            continue

        run_dir = run_dir_for(rid, art_dir)
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.is_file():
            continue

        val_miou = _read_eval_miou(run_dir, "val")
        dev_miou = state.get("best_dev_miou")
        if not isinstance(dev_miou, (int, float)) or not math.isfinite(float(dev_miou)):
            dev_miou = _read_eval_miou(run_dir, "dev")
        else:
            dev_miou = float(dev_miou)

        score = (
            1 if val_miou is not None else 0,
            val_miou if val_miou is not None else -1.0,
            1 if dev_miou is not None else 0,
            dev_miou if dev_miou is not None else -1.0,
            -idx,
        )
        criterion = (
            "best_val_miou"
            if val_miou is not None
            else ("best_dev_miou" if dev_miou is not None else "default_seed_order")
        )
        eligible.append(
            {
                "spec_key": spec_key,
                "chosen_run_id": rid,
                "checkpoint_path": ckpt_path,
                "val_miou": val_miou,
                "dev_miou": dev_miou,
                "criterion": criterion,
                "score": score,
                "candidates_considered": candidates,
            }
        )

    if not eligible:
        return None
    eligible.sort(key=lambda item: item["score"], reverse=True)
    return eligible[0]


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return f"{float(val) * 100.0:.2f}%"
    return "—"


def _fmt_ci(branch: dict[str, Any] | None) -> str:
    if not isinstance(branch, dict):
        return "—"
    lo = branch.get("ci95_low")
    hi = branch.get("ci95_high")
    if (
        isinstance(lo, (int, float))
        and isinstance(hi, (int, float))
        and math.isfinite(float(lo))
        and math.isfinite(float(hi))
    ):
        return f"[{float(lo) * 100.0:.2f}%, {float(hi) * 100.0:.2f}%]"
    return "—"


def _fmt_speed(speed: dict[str, Any] | None) -> str:
    if not isinstance(speed, dict):
        return "—"
    params_m = speed.get("params_m")
    fp16 = speed.get("fp16") if isinstance(speed.get("fp16"), dict) else {}
    fp32 = speed.get("fp32") if isinstance(speed.get("fp32"), dict) else {}
    latency = (
        fp16.get("latency_ms") if fp16.get("latency_ms") is not None else fp32.get("latency_ms")
    )
    parts: list[str] = []
    if isinstance(params_m, (int, float)):
        parts.append(f"{float(params_m):.1f}M params")
    if isinstance(latency, (int, float)):
        parts.append(f"{float(latency):.1f} ms")
    return " · ".join(parts) if parts else "—"


def _render_video_section(video_url: str | None) -> str:
    if video_url and video_url.strip():
        clean_url = video_url.strip()
        escaped = html.escape(clean_url, quote=True)
        lower = clean_url.lower()
        if lower.endswith((".mp4", ".webm", ".ogg")):
            return (
                f'<video controls preload="metadata" style="width:100%;max-width:860px;'
                f'border-radius:8px;background:#0f172a;">'
                f'<source src="{escaped}">'
                f'Trình duyệt không hỗ trợ thẻ video. <a href="{escaped}">Tải video demo</a>.'
                f"</video>"
            )
        return (
            f'<div class="video-box">'
            f'<p>Video demo dự phòng (2–3 phút):</p>'
            f'<iframe src="{escaped}" title="Backup Demo Video" allowfullscreen '
            f'style="width:100%;max-width:860px;height:460px;border:0;border-radius:8px;"></iframe>'
            f'<p class="muted"><a href="{escaped}" target="_blank" rel="noopener">'
            f"Mở video trong tab mới</a></p>"
            f"</div>"
        )
    return (
        '<div class="video-placeholder">'
        "<p><strong>Khung video demo dự phòng (2–3 phút)</strong></p>"
        '<p class="muted">Gắn đường dẫn video qua tham số '
        "<code>--video-url</code> khi xuất bản static Space.</p>"
        "</div>"
    )


def build_static_index_html(
    benchmark: dict[str, Any] | None,
    locked_postprocess: dict[str, Any] | None,
    copied_plots: dict[str, bool],
    video_url: str | None = None,
) -> str:
    """Render file static_space/index.html độc lập gồm bảng tóm tắt, 4 biểu đồ và khung video."""
    rows_html: list[str] = []
    if benchmark:
        all_rows = list(benchmark.get("main_table", [])) + list(benchmark.get("extra_rows", []))
        for row in all_rows:
            label = html.escape(str(row.get("label") or row.get("row_id") or ""))
            run_ids = ", ".join(str(r) for r in row.get("run_ids", []))
            raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
            post = row.get("post") if isinstance(row.get("post"), dict) else {}
            best_branch = post if post else raw
            rows_html.append(
                "<tr>"
                f"<td><strong>{label}</strong><br>"
                f"<span class='muted'>{html.escape(run_ids)}</span></td>"
                f"<td>{_fmt_pct(raw.get('miou_mean'))}</td>"
                f"<td><strong>{_fmt_pct(post.get('miou_mean'))}</strong></td>"
                f"<td>{_fmt_ci(best_branch)}</td>"
                f"<td>{_fmt_pct(best_branch.get('mdice'))}</td>"
                f"<td>{_fmt_pct(best_branch.get('pa'))}</td>"
                f"<td>{html.escape(_fmt_speed(row.get('speed')))}</td>"
                "</tr>"
            )
    table_body = (
        "\n".join(rows_html)
        if rows_html
        else "<tr><td colspan='7'>Chưa có số liệu benchmark.json.</td></tr>"
    )

    if locked_postprocess:
        lp_text = (
            f"use_tta={locked_postprocess.get('use_tta')}, "
            f"use_cc_filter={locked_postprocess.get('use_cc_filter')}, "
            f"min_area_pct={locked_postprocess.get('min_area_pct')}"
        )
    else:
        lp_text = "Chưa có locked_postprocess.json"

    meta = benchmark.get("meta", {}) if isinstance(benchmark, dict) else {}
    eval_split = html.escape(str(meta.get("eval_split", "val")))
    n_images = html.escape(str(meta.get("n_images", "—")))

    figures_html: list[str] = []
    for filename, title, caption in PLOT_SPECS:
        if copied_plots.get(filename):
            img_block = (
                f'<img src="assets/{html.escape(filename)}" alt="{html.escape(title)}" '
                'loading="lazy">'
            )
        else:
            esc_fn = html.escape(filename)
            img_block = f'<div class="missing-plot">Chưa có tệp hình <code>{esc_fn}</code></div>'
        figures_html.append(
            "<figure class='card'>"
            f"{img_block}"
            f"<figcaption><strong>{html.escape(title)}</strong>"
            f"<p class='muted'>{html.escape(caption)}</p></figcaption>"
            "</figure>"
        )

    video_html = _render_video_section(video_url)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PASCAL VOC 2012 Semantic Segmentation — Benchmark &amp; Report</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #1d4ed8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    header {{
      background: #0f172a;
      color: #f8fafc;
      padding: 2rem 1.25rem;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 1.5rem 1.25rem 3rem;
    }}
    header .container {{ padding-top: 0; padding-bottom: 0; }}
    h1 {{ margin: 0 0 0.4rem; font-size: 1.75rem; }}
    h2 {{
      margin: 2rem 0 0.9rem;
      font-size: 1.3rem;
      border-bottom: 2px solid var(--border);
      padding-bottom: 0.35rem;
    }}
    .badge {{
      display: inline-block;
      background: #1e293b;
      color: #e2e8f0;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      font-size: 0.85rem;
      margin-top: 0.5rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem;
      margin: 0 0 1.25rem;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.94rem; }}
    th, td {{ padding: 0.65rem 0.75rem; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1.25rem;
    }}
    figure img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); }}
    figcaption {{ margin-top: 0.65rem; }}
    .muted {{ color: var(--muted); font-size: 0.88rem; margin: 0.25rem 0 0; }}
    .video-placeholder, .missing-plot {{
      border: 2px dashed #cbd5e1;
      border-radius: 8px;
      padding: 2rem 1.25rem;
      text-align: center;
      background: #f8fafc;
    }}
    code {{ background: #e2e8f0; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.88em; }}
  </style>
</head>
<body>
  <header>
    <div class="container">
      <h1>PASCAL VOC 2012 Semantic Segmentation</h1>
      <p>Static Space Showcase — So sánh CNN &amp; Transformer (U-Net, DeepLabv3+, SegFormer)</p>
      <span class="badge">
        Split: {eval_split} ({n_images} ảnh) · Post-process: {html.escape(lp_text)}
      </span>
    </div>
  </header>
  <main class="container">
    <section>
      <h2>Bảng tổng hợp kết quả đánh giá</h2>
      <div class="card table-wrap">
        <table>
          <thead>
            <tr>
              <th>Mô hình</th>
              <th>Raw mIoU</th>
              <th>Post mIoU</th>
              <th>95% Bootstrap CI</th>
              <th>mDice</th>
              <th>Pixel Acc</th>
              <th>Tốc độ / Tham số</th>
            </tr>
          </thead>
          <tbody>
            {table_body}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>4 bộ hình báo cáo trực quan &amp; phân tích lỗi</h2>
      <div class="grid-2">
        {"".join(figures_html)}
      </div>
    </section>

    <section>
      <h2>Video Demo Dự Phòng (2–3 phút)</h2>
      <div class="card">
        {video_html}
      </div>
    </section>
  </main>
</body>
</html>
"""


def export_release_bundle(
    artifacts_dir: Path | str | None = None,
    out_dir: Path | str = Path("release_bundle"),
    static_dir: Path | str = Path("static_space"),
    samples_dir: Path | str = Path("assets/samples"),
    plots_dir: Path | str | None = None,
    runs_path: Path | str = Path("runs.json"),
    configs_dir: Path | str = Path("configs"),
    app_path: Path | str = Path("app.py"),
    seg_core_dir: Path | str = Path("seg_core"),
    requirements_path: Path | str = Path("requirements.txt"),
    requirements_zerogpu_path: Path | str = Path("requirements-zerogpu.txt"),
    video_url: str | None = None,
) -> dict[str, Any]:
    """Xuất thư mục release_bundle/ sạch và static_space/index.html độc lập."""
    _ensure_repo_root()
    from app import EXTRA_MODEL_SPECS, MAIN_MODEL_SPECS
    from seg_core.runs_io import atomic_write_json, get_artifacts_dir, load_spec

    art_dir = get_artifacts_dir(artifacts_dir)
    bundle_root = Path(out_dir)
    static_root = Path(static_dir)
    samples_root = Path(samples_dir)
    plots_root = Path(plots_dir) if plots_dir is not None else (art_dir / "plots")

    if bundle_root.resolve() == Path.cwd().resolve():
        raise ValueError("--out-dir cannot be the repository root itself.")
    if static_root.resolve() == Path.cwd().resolve():
        raise ValueError("--static-dir cannot be the repository root itself.")

    required_files = [
        ("app.py", Path(app_path)),
        ("requirements.txt", Path(requirements_path)),
        ("requirements-zerogpu.txt", Path(requirements_zerogpu_path)),
        ("benchmark.json", art_dir / "benchmark.json"),
        ("locked_postprocess.json", art_dir / "locked_postprocess.json"),
    ]
    for label, p in required_files:
        if not p.is_file():
            raise FileNotFoundError(f"Required file for release bundle missing ({label}): {p}")

    for label, d in (
        ("seg_core", Path(seg_core_dir)),
        ("configs", Path(configs_dir)),
        ("samples", samples_root),
    ):
        if not d.is_dir():
            raise FileNotFoundError(f"Required directory for release bundle missing ({label}): {d}")

    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)

    # 1. Copy app, thư viện cốt lõi, configs, requirements và các JSON artifacts
    shutil.copy2(app_path, bundle_root / "app.py")
    shutil.copy2(requirements_path, bundle_root / "requirements.txt")
    shutil.copy2(requirements_zerogpu_path, bundle_root / "requirements-zerogpu.txt")
    shutil.copy2(art_dir / "benchmark.json", bundle_root / "benchmark.json")
    shutil.copy2(art_dir / "locked_postprocess.json", bundle_root / "locked_postprocess.json")

    shutil.copytree(seg_core_dir, bundle_root / "seg_core", ignore=IGNORE_COPY_PATTERNS)
    shutil.copytree(configs_dir, bundle_root / "configs", ignore=IGNORE_COPY_PATTERNS)
    shutil.copytree(samples_root, bundle_root / "samples", ignore=IGNORE_COPY_PATTERNS)

    # Đảm bảo app.py::discover_samples đọc đúng phân loại (typical/failure) từ manifest.json
    manifest_src = bundle_root / "samples" / "manifest.json"
    samples_json_dst = bundle_root / "samples" / "samples.json"
    if manifest_src.is_file() and not samples_json_dst.is_file():
        shutil.copy2(manifest_src, samples_json_dst)

    # 2. Chỉ xuất best.pt cho các model đã hoàn thành (status == "done")
    runs_spec = load_spec(runs_path) if Path(runs_path).is_file() else None
    merged_states = _load_merged_states(art_dir)
    checkpoints_dir = bundle_root / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    exported_models: dict[str, Any] = {}
    for spec in (*MAIN_MODEL_SPECS, *EXTRA_MODEL_SPECS):
        chosen = _select_best_checkpoint(
            spec_key=spec.key,
            spec_run_id=spec.run_id,
            spec_model_name=spec.model_name,
            spec_optional=spec.optional,
            runs_spec=runs_spec,
            merged_states=merged_states,
            art_dir=art_dir,
        )
        if chosen is None:
            continue
        dest_ckpt = checkpoints_dir / spec.key / "best.pt"
        dest_ckpt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chosen["checkpoint_path"], dest_ckpt)
        exported_models[spec.key] = {
            "label": spec.label,
            "model_name": spec.model_name,
            "chosen_run_id": chosen["chosen_run_id"],
            "selection_criterion": chosen["criterion"],
            "val_miou": chosen["val_miou"],
            "dev_miou": chosen["dev_miou"],
            "candidates_considered": chosen["candidates_considered"],
            "bundle_checkpoint": str(dest_ckpt.relative_to(bundle_root)).replace("\\", "/"),
        }

    # 3. Kiểm tra lại các file bị cấm sau khi xuất
    assert_no_forbidden_files(bundle_root)

    sample_files = [
        p
        for p in (bundle_root / "samples").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    ]
    release_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts_dir": str(art_dir),
        "exported_models": exported_models,
        "n_sample_images": len(sample_files),
        "forbidden_check_passed": True,
    }
    atomic_write_json(bundle_root / "release_manifest.json", release_manifest)

    # 4. Tạo static_space/index.html và copy 4 biểu đồ báo cáo PNG
    if static_root.exists():
        shutil.rmtree(static_root)
    static_assets = static_root / "assets"
    static_assets.mkdir(parents=True, exist_ok=True)

    copied_plots: dict[str, bool] = {}
    for filename, _title, _caption in PLOT_SPECS:
        src_plot = plots_root / filename
        if src_plot.is_file():
            shutil.copy2(src_plot, static_assets / filename)
            copied_plots[filename] = True
        else:
            copied_plots[filename] = False

    benchmark_data = json.loads((bundle_root / "benchmark.json").read_text(encoding="utf-8"))
    lp_data = json.loads((bundle_root / "locked_postprocess.json").read_text(encoding="utf-8"))
    index_html = build_static_index_html(
        benchmark=benchmark_data,
        locked_postprocess=lp_data,
        copied_plots=copied_plots,
        video_url=video_url,
    )
    (static_root / "index.html").write_text(index_html, encoding="utf-8")

    return {
        "bundle_dir": str(bundle_root),
        "static_dir": str(static_root),
        "exported_models": exported_models,
        "copied_plots": copied_plots,
        "n_sample_images": len(sample_files),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export clean release_bundle/ and static_space/index.html (P4B.2)."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("release_bundle"))
    parser.add_argument("--static-dir", type=Path, default=Path("static_space"))
    parser.add_argument("--samples-dir", type=Path, default=Path("assets/samples"))
    parser.add_argument("--plots-dir", type=Path, default=None)
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--app-path", type=Path, default=Path("app.py"))
    parser.add_argument("--seg-core-dir", type=Path, default=Path("seg_core"))
    parser.add_argument("--requirements-path", type=Path, default=Path("requirements.txt"))
    parser.add_argument(
        "--requirements-zerogpu-path",
        type=Path,
        default=Path("requirements-zerogpu.txt"),
    )
    parser.add_argument("--video-url", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = export_release_bundle(
        artifacts_dir=args.artifacts_dir,
        out_dir=args.out_dir,
        static_dir=args.static_dir,
        samples_dir=args.samples_dir,
        plots_dir=args.plots_dir,
        runs_path=args.runs_path,
        configs_dir=args.configs_dir,
        app_path=args.app_path,
        seg_core_dir=args.seg_core_dir,
        requirements_path=args.requirements_path,
        requirements_zerogpu_path=args.requirements_zerogpu_path,
        video_url=args.video_url,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
