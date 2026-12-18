"""Kiểm tra môi trường Python/ML cục bộ và in tóm tắt dạng JSON."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import platform
from typing import Any


def _safe_version(pkg_name: str) -> str | None:
    try:
        mod = importlib.import_module(pkg_name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def get_env_info() -> dict[str, Any]:
    """Thu thập metadata môi trường theo yêu cầu DoD Phase 0 và D10."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch": None,
        "cuda": False,
        "gpu_name": "cpu",
        "cpu_count": os.cpu_count(),
        "albumentations": None,
        "transformers": _safe_version("transformers"),
        "smp": _safe_version("segmentation_models_pytorch"),
        "gradio": _safe_version("gradio"),
        "albu_major": None,
        "pad_mask_kwarg": None,
        "smp_supports_mit_b2": False,
    }

    try:
        import torch

        info["torch"] = torch.__version__
        cuda_avail = bool(torch.cuda.is_available())
        info["cuda"] = cuda_avail
        if cuda_avail:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    try:
        import albumentations as A

        ver = getattr(A, "__version__", "0.0.0")
        info["albumentations"] = ver
        major = int(ver.split(".")[0])
        info["albu_major"] = major
        sig = inspect.signature(A.PadIfNeeded.__init__)
        if "fill_mask" in sig.parameters:
            info["pad_mask_kwarg"] = "fill_mask"
        elif "mask_value" in sig.parameters:
            info["pad_mask_kwarg"] = "mask_value"
        else:
            info["pad_mask_kwarg"] = "fill_mask" if major >= 2 else "mask_value"
    except Exception:
        pass

    try:
        import segmentation_models_pytorch as smp

        info["smp_supports_mit_b2"] = "mit_b2" in smp.encoders.get_encoder_names()
    except Exception:
        pass

    return info


def main() -> None:
    print(json.dumps(get_env_info(), indent=2))


if __name__ == "__main__":
    main()
