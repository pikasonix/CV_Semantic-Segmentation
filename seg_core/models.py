"""Model factory (SegFormer & smp) with offline config/encoder loading (D9)."""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import yaml
from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerModel

from seg_core.constants import NUM_CLASSES


class SegformerWrapper(nn.Module):
    """Thin wrapper exposing .segformer and .decode_head and returning raw logits tensor."""

    def __init__(self, hf_model: SegformerForSemanticSegmentation) -> None:
        super().__init__()
        self.segformer = hf_model.segformer
        self.decode_head = hf_model.decode_head
        self.config = hf_model.config

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.segformer(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        return self.decode_head(outputs.hidden_states)


def _load_models_yaml(configs_dir: Path) -> dict[str, dict[str, Any]]:
    yaml_path = configs_dir / "models.yaml"
    if not yaml_path.exists():
        return {}
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("models", {})


def _load_segformer_encoder_local(
    model: SegformerWrapper,
    encoder_path: Path,
) -> None:
    if not encoder_path.exists():
        raise FileNotFoundError(f"Missing local SegFormer encoder weights: {encoder_path}")
    raw_sd = torch.load(encoder_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_sd, dict):
        raise ValueError(f"Invalid encoder state_dict format in {encoder_path}")

    # Ensure keys target `segformer.*` and never contain `decode_head.*`
    bad_keys = [k for k in raw_sd if k.startswith("decode_head")]
    if bad_keys:
        raise AssertionError(
            f"Encoder checkpoint must not contain decode_head keys: {bad_keys[:5]}"
        )

    prefixed_sd = {
        (k if k.startswith("segformer.") else f"segformer.{k}"): v for k, v in raw_sd.items()
    }
    incompatible = model.load_state_dict(prefixed_sd, strict=False)

    expected_decode_params = {
        f"decode_head.{name}" for name, _ in model.decode_head.named_parameters()
    }
    actual_missing = set(incompatible.missing_keys)
    if incompatible.unexpected_keys:
        raise AssertionError(
            f"Unexpected keys when loading encoder: {incompatible.unexpected_keys}"
        )
    non_decode_missing = {k for k in actual_missing if not k.startswith("decode_head.")}
    missing_decode_params = expected_decode_params - actual_missing
    if non_decode_missing or missing_decode_params:
        raise AssertionError(
            f"Missing keys must belong to decode_head.* only (D9). "
            f"non_decode_missing={sorted(non_decode_missing)[:5]}, "
            f"missing_decode_params={sorted(missing_decode_params)[:5]}"
        )


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    init: str = "random",
    pretrained_dir: Path | str | None = None,
    configs_dir: Path | str = "configs",
    checkpoint_path: Path | str | None = None,
) -> nn.Module:
    """Build one of the 5 supported segmentation architectures (D9)."""
    if init not in {"random", "local", "online"}:
        raise ValueError(f"Unsupported init='{init}'. Expected 'random', 'local', or 'online'.")

    cfg_root = Path(configs_dir)
    models_spec = _load_models_yaml(cfg_root)
    spec = models_spec.get(model_name, {})

    if model_name in {"segformer_b0", "segformer_b2"}:
        cfg_path = cfg_root / model_name / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing SegFormer offline config: {cfg_path}")
        hf_cfg = SegformerConfig.from_json_file(str(cfg_path))
        hf_cfg.num_labels = num_classes
        hf_model = SegformerForSemanticSegmentation(hf_cfg)
        model: nn.Module = SegformerWrapper(hf_model)

        if init == "local":
            p_dir = Path(pretrained_dir) if pretrained_dir is not None else Path("pretrained")
            _load_segformer_encoder_local(model, p_dir / f"{model_name}_encoder.pt")
        elif init == "online":
            hf_id = spec.get(
                "encoder_name",
                "nvidia/mit-b0" if model_name == "segformer_b0" else "nvidia/mit-b2",
            )
            enc = SegformerModel.from_pretrained(hf_id)
            model.segformer.load_state_dict(enc.state_dict(), strict=True)

    elif model_name in {"unet_r34", "deeplabv3plus_r50", "unet_mit_b2"}:
        enc_weights = "imagenet" if init == "online" else None
        if model_name == "unet_r34":
            model = smp.Unet(
                encoder_name=spec.get("encoder_name", "resnet34"),
                encoder_weights=enc_weights,
                in_channels=int(spec.get("in_channels", 3)),
                classes=num_classes,
            )
        elif model_name == "deeplabv3plus_r50":
            model = smp.DeepLabV3Plus(
                encoder_name=spec.get("encoder_name", "resnet50"),
                encoder_output_stride=int(spec.get("encoder_output_stride", 16)),
                encoder_weights=enc_weights,
                in_channels=int(spec.get("in_channels", 3)),
                classes=num_classes,
            )
        else:
            enc_name = spec.get("encoder_name", "mit_b2")
            fallback = spec.get("fallback_encoder", "mit_b1")
            if enc_name not in smp.encoders.get_encoder_names():
                warnings.warn(
                    f"Encoder '{enc_name}' not supported by installed smp; "
                    f"falling back to '{fallback}'.",
                    stacklevel=2,
                )
                enc_name = fallback
            model = smp.Unet(
                encoder_name=enc_name,
                encoder_weights=enc_weights,
                in_channels=int(spec.get("in_channels", 3)),
                classes=num_classes,
            )

        if init == "local":
            p_dir = Path(pretrained_dir) if pretrained_dir is not None else Path("pretrained")
            enc_path = p_dir / f"{model_name}_encoder.pt"
            if not enc_path.exists():
                raise FileNotFoundError(f"Missing local smp encoder weights: {enc_path}")
            enc_sd = torch.load(enc_path, map_location="cpu", weights_only=True)
            sig = inspect.signature(model.encoder.load_state_dict)
            if "strict" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                model.encoder.load_state_dict(enc_sd, strict=True)
            else:
                model.encoder.load_state_dict(enc_sd)
    else:
        raise ValueError(f"Unknown model_name '{model_name}'")

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)

    return model


def get_param_groups(
    model: nn.Module,
    encoder_lr: float,
    decoder_lr: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Split all model parameters into disjoint encoder and decoder parameter groups."""
    is_segformer = hasattr(model, "segformer") and hasattr(model, "decode_head")
    encoder_params: list[nn.Parameter] = []
    decoder_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if is_segformer:
            if name.startswith("segformer."):
                encoder_params.append(param)
            elif name.startswith("decode_head."):
                decoder_params.append(param)
            else:
                raise ValueError(f"Unexpected SegFormer parameter name '{name}'")
        else:
            if name.startswith("encoder."):
                encoder_params.append(param)
            else:
                decoder_params.append(param)

    enc_ids = {id(p) for p in encoder_params}
    dec_ids = {id(p) for p in decoder_params}
    all_ids = {id(p) for p in model.parameters()}

    assert enc_ids.isdisjoint(dec_ids), "Encoder and decoder param groups overlap!"
    assert (enc_ids | dec_ids) == all_ids, "Encoder + decoder param groups do not cover 100%!"

    return [
        {"params": encoder_params, "lr": encoder_lr, "weight_decay": weight_decay},
        {"params": decoder_params, "lr": decoder_lr, "weight_decay": weight_decay},
    ]
