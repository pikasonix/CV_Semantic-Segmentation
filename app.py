"""Gradio v3 two-tab demo with create_demo factory, HF release loader, and ZeroGPU fallback."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
import torch.nn as nn

from seg_core.constants import NUM_CLASSES, VOC_CLASSES
from seg_core.demo_utils import (
    colorize_mask,
    compute_area_legend,
    load_sample_image_and_gt,
    preprocess_user_image,
    render_background_removal,
    render_disagreement_map,
    render_gt_and_error_map,
    render_legend_html,
    render_overlay,
)
from seg_core.inference import predict_probs_with_raw
from seg_core.models import build_model
from seg_core.postprocess import filter_connected_components
from seg_core.transforms import build_eval_transform

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:

    class _SpacesFallback:
        @staticmethod
        def GPU(duration: int = 60, **_kwargs: Any):
            def decorator(fn: Any) -> Any:
                return fn

            return decorator

    spaces = _SpacesFallback()


DEFAULT_BUNDLE_DIR = Path(os.getenv("SEG_BUNDLE_DIR", "."))
DEFAULT_CONFIGS_DIR = Path("configs")

SPEED_DISCLAIMER = (
    "⚠️ **Lưu ý tốc độ:** Tốc độ chỉ mang tính tham khảo "
    "(phụ thuộc thiết bị; số chính thức đo trên 1 GPU T4 cố định trong 1 phiên)."
)
SCOPE_WARNING = (
    "⚠️ **Cảnh báo phạm vi:** Mô hình chỉ nhận diện **20 lớp PASCAL VOC + nền**; "
    "các vật thể ngoài danh sách (như laptop, cốc, điện thoại...) sẽ được gán vào nền."
)
SAMPLE_NOTE = (
    "ℹ️ **Ảnh mẫu chọn lọc:** bao gồm *ca tiêu biểu* hoặc "
    "*ca thất bại chọn tự động theo IoU thấp nhất* — lưu ý: **mẫu không đại diện cho mIoU**."
)
NO_BENCHMARK_TEXT = "Chưa có số liệu chính thức — bản dựng thử nghiệm"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a selectable demo model variant."""

    key: str
    label: str
    model_name: str
    run_id: str
    bench_row_id: str
    eval_size: int = 512
    optional: bool = False


MAIN_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="unet_r34",
        label="U-Net (ResNet-34)",
        model_name="unet_r34",
        run_id="bm_unet_r34_s1",
        bench_row_id="unet_r34",
    ),
    ModelSpec(
        key="deeplabv3plus_r50",
        label="DeepLabv3+ (ResNet-50)",
        model_name="deeplabv3plus_r50",
        run_id="bm_deeplabv3p_r50_s1",
        bench_row_id="deeplabv3plus_r50",
    ),
    ModelSpec(
        key="segformer_b0",
        label="SegFormer-B0",
        model_name="segformer_b0",
        run_id="bm_segformer_b0_s1",
        bench_row_id="segformer_b0",
    ),
    ModelSpec(
        key="segformer_b2",
        label="SegFormer-B2",
        model_name="segformer_b2",
        run_id="bm_segformer_b2_s1",
        bench_row_id="segformer_b2",
    ),
    ModelSpec(
        key="unet_mit_b2",
        label="U-Net (MiT-B2)",
        model_name="unet_mit_b2",
        run_id="bm_unet_mit_b2_s1",
        bench_row_id="unet_mit_b2",
    ),
)

EXTRA_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="segformer_b2_best_recipe",
        label="SegFormer-B2 + Best Recipe",
        model_name="segformer_b2",
        run_id="bm_segformer_b2_best_recipe",
        bench_row_id="segformer_b2_best_recipe",
        optional=True,
    ),
    ModelSpec(
        key="segformer_b2_ft2",
        label="SegFormer-B2 + Fine-tune 2 giai đoạn",
        model_name="segformer_b2",
        run_id="ft2_segformer_b2_voc_mask",
        bench_row_id="ft2_segformer_b2_voc_mask",
        optional=True,
    ),
)

ALL_MODEL_SPECS: dict[str, ModelSpec] = {
    spec.key: spec for spec in (*MAIN_MODEL_SPECS, *EXTRA_MODEL_SPECS)
}


def is_zerogpu_env() -> bool:
    """Detect Hugging Face Spaces ZeroGPU runtime via official SPACES_ZERO_GPU env var."""
    return os.getenv("SPACES_ZERO_GPU") == "1"


def _find_local_checkpoint(bundle_dir: Path, spec: ModelSpec) -> Path | None:
    """Search standard local release bundle locations for a model's best.pt."""
    candidates = [
        bundle_dir / "checkpoints" / spec.key / "best.pt",
        bundle_dir / "checkpoints" / f"{spec.key}.pt",
        bundle_dir / spec.key / "best.pt",
        bundle_dir / f"{spec.key}_best.pt",
        bundle_dir / f"{spec.key}.pt",
        bundle_dir / "runs" / spec.run_id / "best.pt",
        bundle_dir / "artifacts" / "runs" / spec.run_id / "best.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _resolve_checkpoint_path(bundle_dir: Path, spec: ModelSpec) -> Path | None:
    """Resolve checkpoint locally first, then optionally download from HF release repo."""
    local_ckpt = _find_local_checkpoint(bundle_dir, spec)
    if local_ckpt is not None:
        return local_ckpt

    if os.getenv("HF_HUB_OFFLINE") == "1":
        return None

    repo_id = os.getenv("HF_RELEASE_REPO_ID", "").strip()
    if not repo_id:
        return None

    from huggingface_hub import hf_hub_download

    token = os.getenv("HF_TOKEN") or None
    download_dir = bundle_dir / "checkpoints"
    download_dir.mkdir(parents=True, exist_ok=True)
    remote_candidates = [
        f"checkpoints/{spec.key}/best.pt",
        f"{spec.key}/best.pt",
        f"runs/{spec.run_id}/best.pt",
        f"{spec.key}.pt",
    ]
    for remote_filename in remote_candidates:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=remote_filename,
                token=token,
                local_dir=download_dir,
            )
            p = Path(downloaded)
            if p.is_file():
                return p
        except Exception:
            continue
    return None


def load_benchmark_data(bundle_dir: Path) -> dict[str, Any] | None:
    """Load benchmark.json from bundle_dir if present."""
    for candidate in (
        bundle_dir / "benchmark.json",
        bundle_dir / "artifacts" / "benchmark.json",
    ):
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
    return None


def load_locked_postprocess(bundle_dir: Path) -> dict[str, Any]:
    """Load locked_postprocess.json defaults from bundle_dir if present."""
    defaults: dict[str, Any] = {
        "use_tta": True,
        "use_cc_filter": True,
        "min_area_pct": 0.1,
    }
    for candidate in (
        bundle_dir / "locked_postprocess.json",
        bundle_dir / "artifacts" / "locked_postprocess.json",
    ):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                defaults["use_tta"] = bool(data.get("use_tta", True))
                defaults["use_cc_filter"] = bool(data.get("use_cc_filter", True))
                defaults["min_area_pct"] = float(data.get("min_area_pct", 0.1))
                return defaults
            except (json.JSONDecodeError, TypeError, ValueError):
                return defaults
    return defaults


def _resolve_sample_file(raw_path: str | None, bundle_dir: Path) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    for base in (bundle_dir, bundle_dir / "samples", bundle_dir / "assets" / "samples"):
        cand = base / p
        if cand.is_file():
            return cand
        cand_name = base / p.name
        if cand_name.is_file():
            return cand_name
        for sub in ("images", "masks"):
            cand_sub = base / sub / p.name
            if cand_sub.is_file():
                return cand_sub
    return None


def discover_samples(bundle_dir: Path) -> list[dict[str, Any]]:
    """Discover 6-8 curated sample images (typical + top6_failures) with optional GT."""
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for manifest_path in (
        bundle_dir / "samples" / "samples.json",
        bundle_dir / "samples.json",
        bundle_dir / "assets" / "samples" / "samples.json",
    ):
        if manifest_path.is_file():
            try:
                raw_list = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw_list, dict):
                    raw_list = raw_list.get("samples", [])
                for entry in raw_list:
                    sid = str(entry.get("id", len(samples)))
                    img_p = _resolve_sample_file(entry.get("image"), bundle_dir)
                    if img_p is None or sid in seen_ids:
                        continue
                    msk_p = _resolve_sample_file(entry.get("mask"), bundle_dir)
                    cat = str(entry.get("category", "typical"))
                    tag = (
                        "Ca thất bại (IoU thấp nhất)"
                        if cat == "failure"
                        else "Ca tiêu biểu"
                    )
                    samples.append(
                        {
                            "id": sid,
                            "category": cat,
                            "label": f"{tag} — {sid} (mẫu không đại diện cho mIoU)",
                            "image_path": img_p,
                            "mask_path": msk_p,
                            "miou": entry.get("miou"),
                        }
                    )
                    seen_ids.add(sid)
            except (json.JSONDecodeError, TypeError):
                pass

    for fail_path in (
        bundle_dir / "top6_failures.json",
        bundle_dir / "plots" / "top6_failures.json",
        bundle_dir / "artifacts" / "plots" / "top6_failures.json",
        bundle_dir / "samples" / "top6_failures.json",
    ):
        if fail_path.is_file():
            try:
                payload = json.loads(fail_path.read_text(encoding="utf-8"))
                failures = payload.get("failures", [])
                added_failures = 0
                for entry in failures:
                    if added_failures >= 4:
                        break
                    sid = str(entry.get("id", ""))
                    if not sid or sid in seen_ids:
                        continue
                    img_p = _resolve_sample_file(entry.get("image"), bundle_dir)
                    if img_p is None:
                        continue
                    msk_p = _resolve_sample_file(entry.get("mask"), bundle_dir)
                    samples.append(
                        {
                            "id": sid,
                            "category": "failure",
                            "label": (
                                f"Ca thất bại chọn tự động theo IoU thấp nhất — {sid} "
                                "(mẫu không đại diện cho mIoU)"
                            ),
                            "image_path": img_p,
                            "mask_path": msk_p,
                            "miou": entry.get("miou"),
                        }
                    )
                    seen_ids.add(sid)
                    added_failures += 1
            except (json.JSONDecodeError, TypeError):
                pass

    if len(samples) < 8:
        for sample_dir in (bundle_dir / "samples", bundle_dir / "assets" / "samples"):
            img_dir = sample_dir / "images" if (sample_dir / "images").is_dir() else sample_dir
            mask_dir = sample_dir / "masks" if (sample_dir / "masks").is_dir() else sample_dir
            if not img_dir.is_dir():
                continue
            for img_p in sorted(img_dir.iterdir()):
                if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                if img_p.parent == mask_dir and img_p.name.endswith("_mask.png"):
                    continue
                sid = img_p.stem
                if sid in seen_ids:
                    continue
                msk_cand = mask_dir / f"{sid}.png"
                if not msk_cand.is_file() or msk_cand == img_p:
                    msk_cand = mask_dir / f"{sid}_mask.png"
                msk_p = msk_cand if msk_cand.is_file() and msk_cand != img_p else None
                samples.append(
                    {
                        "id": sid,
                        "category": "typical",
                        "label": f"Ca tiêu biểu — {sid} (mẫu không đại diện cho mIoU)",
                        "image_path": img_p,
                        "mask_path": msk_p,
                        "miou": None,
                    }
                )
                seen_ids.add(sid)
                if len(samples) >= 8:
                    break
            if len(samples) >= 8:
                break

    return samples[:8]


def _lookup_benchmark_line(benchmark: dict[str, Any] | None, spec: ModelSpec) -> str:
    """Format VOC val mIoU +/- 95% CI line from benchmark.json or fallback message."""
    if not benchmark:
        return NO_BENCHMARK_TEXT

    rows = list(benchmark.get("main_table", [])) + list(benchmark.get("extra_rows", []))
    matched: dict[str, Any] | None = None
    for row in rows:
        if row.get("row_id") == spec.bench_row_id or row.get("model_name") == spec.model_name:
            if row.get("row_id") == spec.bench_row_id:
                matched = row
                break
            if matched is None:
                matched = row

    if matched is None:
        return NO_BENCHMARK_TEXT

    branch_name = "post" if matched.get("post") else "raw"
    branch_data = matched.get(branch_name)
    if not isinstance(branch_data, dict) or branch_data.get("miou_mean") is None:
        return NO_BENCHMARK_TEXT

    miou_pct = float(branch_data["miou_mean"]) * 100.0
    ci_low = branch_data.get("ci95_low")
    ci_high = branch_data.get("ci95_high")
    if ci_low is not None and ci_high is not None:
        low_pct = float(ci_low) * 100.0
        high_pct = float(ci_high) * 100.0
        half_width = 0.5 * (high_pct - low_pct)
        return (
            f"VOC val ({branch_name}): **{miou_pct:.2f}%** "
            f"(± {half_width:.2f} pp, CI 95%: [{low_pct:.2f}%, {high_pct:.2f}%])"
        )
    return f"VOC val ({branch_name}): **{miou_pct:.2f}%**"


def run_single_inference(
    model: nn.Module,
    image_np: np.ndarray,
    eval_size: int = 512,
    device: str | torch.device = "cpu",
    use_fp16: bool = False,
    use_tta: bool = False,
    use_cc_filter: bool = False,
    min_area_pct: float = 0.1,
    warmup_iters: int = 0,
) -> dict[str, Any]:
    """Core single-image inference + postprocessing returning raw/post masks and timings.

    Importable directly by parity_test.py (Phase 4B) with identical semantics to eval.py.
    """
    torch_device = torch.device(device)
    is_cuda = torch_device.type == "cuda" and torch.cuda.is_available()
    model.to(torch_device)
    model.eval()

    eval_tf = build_eval_transform(eval_size)

    if warmup_iters > 0:
        dummy = torch.zeros((1, 3, eval_size, eval_size), dtype=torch.float32, device=torch_device)
        amp_enabled = bool(use_fp16 and is_cuda)
        with torch.inference_mode():
            for _ in range(warmup_iters):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    _ = model(dummy)
        if is_cuda:
            torch.cuda.synchronize(torch_device)

    if is_cuda:
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        probs_raw, probs_tta = predict_probs_with_raw(
            model=model,
            image_np=image_np,
            eval_size=eval_size,
            device=torch_device,
            use_fp16=use_fp16,
            use_tta=use_tta,
            eval_tf=eval_tf,
        )
        end_ev.record()
        torch.cuda.synchronize(torch_device)
        model_ms = float(start_ev.elapsed_time(end_ev))
    else:
        t0 = time.perf_counter()
        probs_raw, probs_tta = predict_probs_with_raw(
            model=model,
            image_np=image_np,
            eval_size=eval_size,
            device=torch_device,
            use_fp16=False,
            use_tta=use_tta,
            eval_tf=eval_tf,
        )
        model_ms = (time.perf_counter() - t0) * 1000.0

    probs = probs_tta if use_tta else probs_raw
    pred_raw = probs.argmax(axis=0).astype(np.uint8)

    t_post0 = time.perf_counter()
    if use_cc_filter:
        pred_final, cc_stats = filter_connected_components(probs, min_area_pct=min_area_pct)
    else:
        pred_final = pred_raw.copy()
        cc_stats = {"removed_components": 0, "replaced_pixels": 0, "min_pixels": 0.0}
    postprocess_ms = (time.perf_counter() - t_post0) * 1000.0

    return {
        "probs": probs,
        "probs_raw": probs_raw,
        "pred_raw": pred_raw,
        "pred_final": pred_final,
        "cc_stats": cc_stats,
        "model_ms": float(model_ms),
        "postprocess_ms": float(postprocess_ms),
    }


class DemoService:
    """Stateful model/sample/benchmark manager powering Gradio Tab 1 and Tab 2."""

    def __init__(
        self,
        bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
        configs_dir: Path | str = DEFAULT_CONFIGS_DIR,
        preload: bool = False,
        warmup: bool = False,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.configs_dir = Path(configs_dir)
        self.benchmark = load_benchmark_data(self.bundle_dir)
        self.locked_postprocess = load_locked_postprocess(self.bundle_dir)
        self.samples = discover_samples(self.bundle_dir)
        self.sample_by_label: dict[str, dict[str, Any]] = {
            s["label"]: s for s in self.samples
        }

        self._models: dict[str, nn.Module] = {}
        self._param_counts: dict[str, int] = {}
        self.available_specs: list[ModelSpec] = self._discover_available_specs()

        if preload:
            self.preload_models(warmup=warmup)

    def _discover_available_specs(self) -> list[ModelSpec]:
        specs: list[ModelSpec] = list(MAIN_MODEL_SPECS)
        for extra in EXTRA_MODEL_SPECS:
            if _find_local_checkpoint(self.bundle_dir, extra) is not None:
                specs.append(extra)
        return specs

    def get_model_choices(self) -> list[tuple[str, str]]:
        return [(s.label, s.key) for s in self.available_specs]

    def get_model(self, model_key: str) -> nn.Module:
        if model_key in self._models:
            return self._models[model_key]

        if model_key not in ALL_MODEL_SPECS:
            raise KeyError(f"Unknown model_key '{model_key}'")
        spec = ALL_MODEL_SPECS[model_key]
        ckpt_path = _resolve_checkpoint_path(self.bundle_dir, spec)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"Không tìm thấy trọng số cho '{spec.label}' trong '{self.bundle_dir}' "
                "(và không thể tải từ HF Release Repo)."
            )

        model = build_model(
            model_name=spec.model_name,
            num_classes=NUM_CLASSES,
            init="random",
            configs_dir=self.configs_dir,
            checkpoint_path=ckpt_path,
        )
        model.eval()
        self._models[model_key] = model
        self._param_counts[model_key] = sum(p.numel() for p in model.parameters())
        return model

    def preload_models(self, warmup: bool = False) -> None:
        """Load available models (and optionally run 2 dummy warm-up passes on non-ZeroGPU)."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = device.type == "cuda"
        for spec in self.available_specs:
            if _find_local_checkpoint(self.bundle_dir, spec) is None:
                continue
            model = self.get_model(spec.key)
            if warmup:
                model.to(device)
                dummy = torch.zeros(
                    (1, 3, spec.eval_size, spec.eval_size),
                    dtype=torch.float32,
                    device=device,
                )
                with torch.inference_mode():
                    for _ in range(2):
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                            _ = model(dummy)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)

    def _prepare_input(
        self,
        uploaded_image: str | Path | np.ndarray | Any | None,
        sample_label: str | None,
    ) -> tuple[np.ndarray, np.ndarray | None, bool, str]:
        """Prepare input image, choosing sample (raw parity) if selected else user upload."""
        if sample_label and sample_label in self.sample_by_label:
            sample = self.sample_by_label[sample_label]
            img_np, gt_mask = load_sample_image_and_gt(
                sample["image_path"],
                sample.get("mask_path"),
            )
            h, w = img_np.shape[:2]
            notice = (
                f"Đang dùng ảnh mẫu **{sample['id']}** (`{w}×{h}`, đọc nguyên bản `is_sample=True` "
                "khớp `eval.py`). Lưu ý: mẫu không đại diện cho mIoU."
            )
            return img_np, gt_mask, True, notice

        if uploaded_image is None:
            raise ValueError("Vui lòng tải lên một ảnh hoặc chọn một ảnh mẫu.")

        rgb_np, was_resized, orig_size, new_size = preprocess_user_image(
            uploaded_image, max_side=1280
        )
        if was_resized:
            notice = (
                f"Ảnh tải lên đã được xoay theo EXIF (nếu có) và thu nhỏ giữ tỉ lệ từ "
                f"`{orig_size[0]}×{orig_size[1]}` xuống `{new_size[0]}×{new_size[1]}` "
                "(cạnh dài tối đa 1280 px)."
            )
        else:
            notice = (
                f"Ảnh tải lên kích thước `{new_size[0]}×{new_size[1]}` (không cần thu nhỏ)."
            )
        return rgb_np, None, False, notice

    def run_tab1(
        self,
        uploaded_image: str | Path | np.ndarray | Any | None,
        sample_label: str | None,
        model_key: str,
        alpha: float,
        use_tta: bool,
        use_cc_filter: bool,
        min_area_pct: float,
        show_raw_vs_post: bool,
        target_class: str,
        soft_alpha: bool,
        speed_mode: bool,
    ) -> dict[str, Any]:
        """Execute Tab 1 single-model segmentation & background removal."""
        rgb_np, gt_mask, is_sample, input_notice = self._prepare_input(
            uploaded_image, sample_label
        )
        spec = ALL_MODEL_SPECS[model_key]
        model = self.get_model(model_key)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = device.type == "cuda"
        zerogpu = is_zerogpu_env()
        warmup_iters = 2 if speed_mode else 0

        res = run_single_inference(
            model=model,
            image_np=rgb_np,
            eval_size=spec.eval_size,
            device=device,
            use_fp16=use_fp16,
            use_tta=use_tta,
            use_cc_filter=use_cc_filter,
            min_area_pct=min_area_pct,
            warmup_iters=warmup_iters,
        )

        pred_raw = res["pred_raw"]
        pred_final = res["pred_final"]
        probs = res["probs"]
        model_ms = res["model_ms"]
        post_ms = res["postprocess_ms"]
        total_ms = max(model_ms + post_ms, 1e-6)
        fps = 1000.0 / total_ms

        overlay_img = render_overlay(rgb_np, pred_final, alpha=alpha)
        cutout_rgba = render_background_removal(
            rgb_np,
            pred_final,
            probs=probs,
            target_class=target_class,
            soft_alpha=soft_alpha,
        )

        mask_before_rgb = colorize_mask(pred_raw) if show_raw_vs_post else None
        mask_after_rgb = colorize_mask(pred_final) if show_raw_vs_post else None

        legend_items = compute_area_legend(pred_final)
        legend_html = render_legend_html(legend_items)

        params_m = self._param_counts[model_key] / 1e6
        precision_str = "FP16" if use_fp16 else "FP32"
        device_str = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        )
        timing_note = "gồm khởi động" if (zerogpu and not speed_mode) else "đã warm-up"
        bench_line = _lookup_benchmark_line(self.benchmark, spec)

        stats_md = (
            f"### Thông số suy luận — {spec.label}\n"
            f"- **Model:** `{model_ms:.2f} ms` ({timing_note}) | "
            f"**Post-process:** `{post_ms:.2f} ms` | **FPS:** `{fps:.2f}`\n"
            f"- **Thiết bị:** `{device_str}` | **Precision:** `{precision_str}` | "
            f"**TTA:** `{'Bật' if use_tta else 'Tắt'}` | **Tham số:** `{params_m:.2f}M`\n"
            f"- **Tham chiếu đánh giá:** {bench_line}\n"
            f"- {SPEED_DISCLAIMER}"
        )

        if is_sample and gt_mask is not None:
            gt_rgb, err_rgb, img_miou = render_gt_and_error_map(gt_mask, pred_final)
            iou_text = (
                f"**IoU ảnh mẫu:** `{img_miou * 100.0:.2f}%`"
                if not math.isnan(img_miou)
                else "**IoU ảnh mẫu:** `N/A`"
            )
            iou_md = (
                f"{iou_text} · Đỏ: FP | Xanh dương: FN | Cam: Nhầm lớp tiền cảnh | "
                "Xám: Void (`255`)"
            )
        else:
            gt_rgb = None
            err_rgb = None
            iou_md = "*Chỉ hiển thị Ground Truth, Error Map và IoU khi chọn ảnh mẫu có GT.*"

        return {
            "notice": input_notice,
            "overlay": overlay_img,
            "cutout": cutout_rgba,
            "mask_before": mask_before_rgb,
            "mask_after": mask_after_rgb,
            "legend_html": legend_html,
            "legend_items": legend_items,
            "stats_md": stats_md,
            "gt_img": gt_rgb,
            "error_img": err_rgb,
            "iou_md": iou_md,
            "model_ms": model_ms,
            "postprocess_ms": post_ms,
            "pred_raw": pred_raw,
            "pred_final": pred_final,
        }

    def run_tab2(
        self,
        uploaded_image: str | Path | np.ndarray | Any | None,
        sample_label: str | None,
        selected_models: list[str],
        alpha: float,
        use_tta: bool,
        use_cc_filter: bool,
        min_area_pct: float,
        disagree_a: str | None,
        disagree_b: str | None,
    ) -> dict[str, Any]:
        """Execute Tab 2 sequential multi-model comparison in a single GPU invocation."""
        if not selected_models:
            raise ValueError("Vui lòng chọn ít nhất 1 mô hình để so sánh.")

        rgb_np, _, _, input_notice = self._prepare_input(uploaded_image, sample_label)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = device.type == "cuda"

        gallery_items: list[tuple[np.ndarray, str]] = []
        table_rows: list[list[Any]] = []
        preds_by_key: dict[str, np.ndarray] = {}

        for model_key in selected_models:
            if model_key not in ALL_MODEL_SPECS:
                continue
            spec = ALL_MODEL_SPECS[model_key]
            model = self.get_model(model_key)
            res = run_single_inference(
                model=model,
                image_np=rgb_np,
                eval_size=spec.eval_size,
                device=device,
                use_fp16=use_fp16,
                use_tta=use_tta,
                use_cc_filter=use_cc_filter,
                min_area_pct=min_area_pct,
                warmup_iters=0,
            )
            pred_final = res["pred_final"]
            preds_by_key[model_key] = pred_final
            overlay = render_overlay(rgb_np, pred_final, alpha=alpha)
            gallery_items.append((overlay, spec.label))

            fg_classes = int(np.sum((np.unique(pred_final) > 0) & (np.unique(pred_final) < 21)))
            params_m = self._param_counts[model_key] / 1e6
            total_ms = res["model_ms"] + res["postprocess_ms"]
            table_rows.append(
                [
                    spec.label,
                    round(res["model_ms"], 2),
                    round(res["postprocess_ms"], 2),
                    round(total_ms, 2),
                    round(params_m, 2),
                    fg_classes,
                ]
            )

        disagree_img: np.ndarray | None = None
        disagree_md = "Chọn 2 mô hình đã chạy để xem bản đồ bất đồng."
        if (
            disagree_a
            and disagree_b
            and disagree_a in preds_by_key
            and disagree_b in preds_by_key
        ):
            pred_a = preds_by_key[disagree_a]
            pred_b = preds_by_key[disagree_b]
            disagree_img = render_disagreement_map(pred_a, pred_b)
            disagree_pct = float(np.mean(pred_a != pred_b) * 100.0)
            lbl_a = ALL_MODEL_SPECS[disagree_a].label
            lbl_b = ALL_MODEL_SPECS[disagree_b].label
            disagree_md = (
                f"**Bản đồ bất đồng:** `{lbl_a}` vs `{lbl_b}` — "
                f"tỉ lệ pixel khác nhau: **{disagree_pct:.2f}%** (màu hồng đậm)."
            )

        return {
            "notice": input_notice,
            "gallery": gallery_items,
            "table": table_rows,
            "disagree_img": disagree_img,
            "disagree_md": disagree_md,
            "preds_by_key": preds_by_key,
        }


def create_demo(
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    configs_dir: Path | str = DEFAULT_CONFIGS_DIR,
    preload: bool = False,
    warmup: bool = False,
) -> gr.Blocks:
    """Build the 2-tab Gradio Blocks UI cleanly without module-level side effects."""
    service = DemoService(
        bundle_dir=bundle_dir,
        configs_dir=configs_dir,
        preload=preload,
        warmup=warmup,
    )
    lp_defaults = service.locked_postprocess
    model_choices = service.get_model_choices()
    default_model_key = "segformer_b2" if any(k == "segformer_b2" for _, k in model_choices) else (
        model_choices[0][1]
    )

    sample_choices: list[str] = ["Không dùng ảnh mẫu (dùng ảnh tải lên)"] + [
        s["label"] for s in service.samples
    ]
    bg_class_choices: list[tuple[str, str]] = [
        ("Tất cả tiền cảnh (1..20)", "all_foreground")
    ] + [(f"{idx}: {name}", name) for idx, name in enumerate(VOC_CLASSES) if idx > 0]

    default_tab2_models = [
        k
        for k in ("unet_r34", "deeplabv3plus_r50", "segformer_b2")
        if any(mk == k for _, mk in model_choices)
    ]
    if not default_tab2_models:
        default_tab2_models = [k for _, k in model_choices[:3]]

    @spaces.GPU(duration=25)
    def _on_tab1_run(
        uploaded_image: str | None,
        sample_label: str,
        model_key: str,
        alpha: float,
        use_tta: bool,
        use_cc_filter: bool,
        min_area_pct: float,
        show_raw_vs_post: bool,
        target_class: str,
        soft_alpha: bool,
        speed_mode: bool,
    ) -> tuple[Any, ...]:
        chosen_sample = (
            None if sample_label == "Không dùng ảnh mẫu (dùng ảnh tải lên)" else sample_label
        )
        out = service.run_tab1(
            uploaded_image=uploaded_image,
            sample_label=chosen_sample,
            model_key=model_key,
            alpha=alpha,
            use_tta=use_tta,
            use_cc_filter=use_cc_filter,
            min_area_pct=min_area_pct,
            show_raw_vs_post=show_raw_vs_post,
            target_class=target_class,
            soft_alpha=soft_alpha,
            speed_mode=speed_mode,
        )
        return (
            out["notice"],
            out["overlay"],
            out["cutout"],
            gr.update(value=out["mask_before"], visible=show_raw_vs_post),
            gr.update(value=out["mask_after"], visible=show_raw_vs_post),
            out["legend_html"],
            out["stats_md"],
            out["gt_img"],
            out["error_img"],
            out["iou_md"],
        )

    @spaces.GPU(duration=30)
    def _on_tab2_run(
        uploaded_image: str | None,
        sample_label: str,
        selected_models: list[str],
        alpha: float,
        use_tta: bool,
        use_cc_filter: bool,
        min_area_pct: float,
        disagree_a: str,
        disagree_b: str,
    ) -> tuple[Any, ...]:
        chosen_sample = (
            None if sample_label == "Không dùng ảnh mẫu (dùng ảnh tải lên)" else sample_label
        )
        out = service.run_tab2(
            uploaded_image=uploaded_image,
            sample_label=chosen_sample,
            selected_models=selected_models,
            alpha=alpha,
            use_tta=use_tta,
            use_cc_filter=use_cc_filter,
            min_area_pct=min_area_pct,
            disagree_a=disagree_a,
            disagree_b=disagree_b,
        )
        return (
            out["notice"],
            out["gallery"],
            out["table"],
            out["disagree_img"],
            out["disagree_md"],
        )

    with gr.Blocks(title="PASCAL VOC 2012 Semantic Segmentation Demo (v3)") as demo:
        gr.Markdown("# PASCAL VOC 2012 Semantic Segmentation — Demo v3")
        gr.Markdown(SPEED_DISCLAIMER)

        with gr.Tabs():
            with gr.Tab("Thẻ 1 — Phân vùng đơn mô hình & Tách nền"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t1_image = gr.Image(
                            type="filepath",
                            label="Tải ảnh người dùng",
                        )
                        gr.Markdown(SCOPE_WARNING)
                        t1_sample = gr.Dropdown(
                            choices=sample_choices,
                            value=sample_choices[0],
                            label="Hoặc chọn ảnh mẫu VOC có GT",
                        )
                        gr.Markdown(SAMPLE_NOTE)
                        t1_model = gr.Dropdown(
                            choices=model_choices,
                            value=default_model_key,
                            label="Chọn mô hình",
                        )
                        t1_alpha = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.5,
                            step=0.05,
                            label="Độ trong suốt overlay (alpha)",
                        )
                        with gr.Row():
                            t1_tta = gr.Checkbox(
                                value=bool(lp_defaults["use_tta"]),
                                label="Bật H-Flip TTA",
                            )
                            t1_cc = gr.Checkbox(
                                value=bool(lp_defaults["use_cc_filter"]),
                                label="Bật Lọc CC",
                            )
                        t1_min_area = gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            value=float(lp_defaults["min_area_pct"]),
                            step=0.05,
                            label="Ngưỡng diện tích lọc CC (%)",
                        )
                        t1_show_raw_post = gr.Checkbox(
                            value=True,
                            label="Hiện mask trước & sau lọc CC",
                        )
                        t1_bg_class = gr.Dropdown(
                            choices=bg_class_choices,
                            value="all_foreground",
                            label="Lớp tách nền",
                        )
                        with gr.Row():
                            t1_soft_alpha = gr.Checkbox(
                                value=False,
                                label="Alpha mềm (Soft Alpha RGBA)",
                            )
                            t1_speed_mode = gr.Checkbox(
                                value=False,
                                label="Chế độ đo tốc độ (warm-up 2 lượt bỏ đi)",
                            )
                        t1_run_btn = gr.Button("Chạy phân vùng", variant="primary")

                    with gr.Column(scale=2):
                        t1_notice = gr.Markdown("")
                        with gr.Row():
                            t1_overlay = gr.Image(label="Overlay phân vùng", type="numpy")
                            t1_cutout = gr.Image(
                                label="Ảnh tách nền (RGBA)",
                                type="numpy",
                                image_mode="RGBA",
                            )
                        with gr.Row():
                            t1_mask_before = gr.Image(label="Mask trước lọc CC", type="numpy")
                            t1_mask_after = gr.Image(label="Mask sau lọc CC", type="numpy")
                        t1_stats = gr.Markdown("")
                        t1_legend = gr.HTML(label="Chú giải màu & % diện tích")
                        with gr.Row():
                            t1_gt_img = gr.Image(label="Ground Truth (void=255 xám)", type="numpy")
                            t1_err_img = gr.Image(
                                label="Error Map (FP đỏ, FN xanh dương)",
                                type="numpy",
                            )
                        t1_iou_md = gr.Markdown("")

                t1_run_btn.click(
                    fn=_on_tab1_run,
                    inputs=[
                        t1_image,
                        t1_sample,
                        t1_model,
                        t1_alpha,
                        t1_tta,
                        t1_cc,
                        t1_min_area,
                        t1_show_raw_post,
                        t1_bg_class,
                        t1_soft_alpha,
                        t1_speed_mode,
                    ],
                    outputs=[
                        t1_notice,
                        t1_overlay,
                        t1_cutout,
                        t1_mask_before,
                        t1_mask_after,
                        t1_legend,
                        t1_stats,
                        t1_gt_img,
                        t1_err_img,
                        t1_iou_md,
                    ],
                )

            with gr.Tab("Thẻ 2 — So sánh song song đa mô hình"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t2_image = gr.Image(
                            type="filepath",
                            label="Tải ảnh người dùng",
                        )
                        gr.Markdown(SCOPE_WARNING)
                        t2_sample = gr.Dropdown(
                            choices=sample_choices,
                            value=sample_choices[0],
                            label="Hoặc chọn ảnh mẫu VOC",
                        )
                        t2_models = gr.CheckboxGroup(
                            choices=model_choices,
                            value=default_tab2_models,
                            label=(
                                "Chọn 3–4 mô hình so sánh "
                                "(dùng chung TTA & ngưỡng lọc CC với Thẻ 1)"
                            ),
                        )
                        with gr.Row():
                            t2_dis_a = gr.Dropdown(
                                choices=model_choices,
                                value=default_tab2_models[0] if default_tab2_models else None,
                                label="Bất đồng — Mô hình A",
                            )
                            t2_dis_b = gr.Dropdown(
                                choices=model_choices,
                                value=(
                                    default_tab2_models[-1]
                                    if len(default_tab2_models) >= 2
                                    else None
                                ),
                                label="Bất đồng — Mô hình B",
                            )
                        t2_run_btn = gr.Button("So sánh đa mô hình", variant="primary")

                    with gr.Column(scale=2):
                        t2_notice = gr.Markdown("")
                        t2_gallery = gr.Gallery(
                            label="Overlay ngang hàng",
                            columns=4,
                            height="auto",
                        )
                        t2_table = gr.Dataframe(
                            headers=[
                                "Mô hình",
                                "Model (ms)",
                                "Post (ms)",
                                "Tổng (ms)",
                                "Tham số (M)",
                                "Số lớp phát hiện",
                            ],
                            label="Bảng đối chiếu suy luận",
                        )
                        t2_dis_md = gr.Markdown("")
                        t2_dis_img = gr.Image(
                            label="Bản đồ bất đồng giữa 2 mô hình",
                            type="numpy",
                        )

                t2_run_btn.click(
                    fn=_on_tab2_run,
                    inputs=[
                        t2_image,
                        t2_sample,
                        t2_models,
                        t1_alpha,
                        t1_tta,
                        t1_cc,
                        t1_min_area,
                        t2_dis_a,
                        t2_dis_b,
                    ],
                    outputs=[
                        t2_notice,
                        t2_gallery,
                        t2_table,
                        t2_dis_img,
                        t2_dis_md,
                    ],
                )

    return demo


# Only preload models at module level when running directly on Hugging Face ZeroGPU Space.
if is_zerogpu_env():
    demo = create_demo(
        bundle_dir=DEFAULT_BUNDLE_DIR,
        configs_dir=DEFAULT_CONFIGS_DIR,
        preload=True,
        warmup=False,
    )


if __name__ == "__main__":
    if is_zerogpu_env():
        app_demo = demo
    else:
        app_demo = create_demo(
            bundle_dir=DEFAULT_BUNDLE_DIR,
            configs_dir=DEFAULT_CONFIGS_DIR,
            preload=True,
            warmup=True,
        )
    app_demo.queue(default_concurrency_limit=1)
    app_demo.launch()
