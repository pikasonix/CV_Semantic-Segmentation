"""Fetch pretrained encoder weights only (no decode_head) for offline Kaggle/Colab use.

[OWNER] Run once in an environment with internet access, then package `pretrained/`
as a private Kaggle Dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml


def fetch_segformer_encoder(hf_model_id: str, out_path: Path) -> Path:
    """Download SegformerModel encoder weights (excluding decode_head) and save state_dict."""
    from transformers import SegformerModel

    encoder = SegformerModel.from_pretrained(hf_model_id)
    state_dict = encoder.state_dict()
    bad_keys = [k for k in state_dict if k.startswith("decode_head")]
    if bad_keys:
        raise RuntimeError(f"Unexpected decode_head keys in encoder state_dict: {bad_keys[:5]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, out_path)
    return out_path


def fetch_smp_encoder(model_name: str, cfg: dict[str, Any], out_path: Path) -> Path:
    """Download ImageNet encoder weights for an smp model and save encoder.state_dict()."""
    import segmentation_models_pytorch as smp

    arch_name = cfg["arch"]
    arch_cls = getattr(smp, arch_name)
    encoder_name = cfg["encoder_name"]
    fallback_encoder = cfg.get("fallback_encoder")

    kwargs: dict[str, Any] = {
        "encoder_name": encoder_name,
        "encoder_weights": "imagenet",
        "in_channels": int(cfg.get("in_channels", 3)),
        "classes": int(cfg.get("classes", 21)),
    }
    if "encoder_output_stride" in cfg:
        kwargs["encoder_output_stride"] = int(cfg["encoder_output_stride"])

    try:
        model = arch_cls(**kwargs)
    except Exception:
        if not fallback_encoder:
            raise
        kwargs["encoder_name"] = fallback_encoder
        model = arch_cls(**kwargs)

    state_dict = model.encoder.state_dict()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, out_path)
    return out_path


def fetch_all(out_dir: Path, models_yaml: Path) -> dict[str, Path]:
    """Fetch encoder-only pretrained weights for all models declared in models.yaml."""
    with models_yaml.open("r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    models_cfg: dict[str, dict[str, Any]] = spec["models"]
    saved: dict[str, Path] = {}
    for model_name, cfg in models_cfg.items():
        out_path = out_dir / f"{model_name}_encoder.pt"
        if cfg["family"] == "segformer":
            fetch_segformer_encoder(cfg["encoder_name"], out_path)
        elif cfg["family"] == "smp":
            fetch_smp_encoder(model_name, cfg, out_path)
        else:
            raise ValueError(f"Unknown model family '{cfg['family']}' for '{model_name}'")
        saved[model_name] = out_path
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch encoder-only pretrained weights.")
    parser.add_argument("--out-dir", type=Path, default=Path("pretrained"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    args = parser.parse_args()

    saved = fetch_all(args.out_dir, args.models_yaml)
    for name, path in saved.items():
        print(f"Saved {name} encoder -> {path}")


if __name__ == "__main__":
    main()
