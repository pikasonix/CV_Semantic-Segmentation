"""Tests for offline model configs (P0.3, P0.9) and encoder-only fetch_pretrained (P0.5)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import SegformerConfig

from scripts.fetch_pretrained import fetch_all


def test_offline_env_vars_set() -> None:
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_segformer_configs_load_offline() -> None:
    b0_cfg = SegformerConfig.from_json_file("configs/segformer_b0/config.json")
    assert b0_cfg.num_labels == 21
    assert list(b0_cfg.hidden_sizes) == [32, 64, 160, 256]
    assert list(b0_cfg.depths) == [2, 2, 2, 2]
    assert b0_cfg.decoder_hidden_size == 256

    b2_cfg = SegformerConfig.from_json_file("configs/segformer_b2/config.json")
    assert b2_cfg.num_labels == 21
    assert list(b2_cfg.hidden_sizes) == [64, 128, 320, 512]
    assert list(b2_cfg.depths) == [3, 4, 6, 3]
    assert b2_cfg.decoder_hidden_size == 768


def test_models_yaml_offline() -> None:
    with Path("configs/models.yaml").open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    models = data["models"]
    expected = {"segformer_b0", "segformer_b2", "unet_r34", "deeplabv3plus_r50", "unet_mit_b2"}
    assert set(models.keys()) == expected

    for name in expected:
        assert models[name]["classes"] == 21
        assert models[name]["in_channels"] == 3

    assert models["deeplabv3plus_r50"]["encoder_output_stride"] == 16
    assert models["unet_mit_b2"]["fallback_encoder"] == "mit_b1"


def test_fetch_pretrained_encoder_only_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import segmentation_models_pytorch as smp
    import transformers

    class _DummySegformerEncoder:
        def state_dict(self) -> dict[str, torch.Tensor]:
            return {"encoder.block.weight": torch.zeros(2, 2)}

    class _DummySmpModel:
        def __init__(self) -> None:
            self.encoder = SimpleNamespace(
                state_dict=lambda: {"conv1.weight": torch.ones(2, 2)}
            )

    monkeypatch.setattr(
        transformers.SegformerModel,
        "from_pretrained",
        staticmethod(lambda model_id: _DummySegformerEncoder()),
    )
    monkeypatch.setattr(smp, "Unet", lambda **kwargs: _DummySmpModel())
    monkeypatch.setattr(smp, "DeepLabV3Plus", lambda **kwargs: _DummySmpModel())

    saved = fetch_all(tmp_path / "pretrained", Path("configs/models.yaml"))
    assert len(saved) == 5

    for name in ("segformer_b0", "segformer_b2"):
        sd = torch.load(saved[name], map_location="cpu", weights_only=True)
        assert not any(k.startswith("decode_head") for k in sd)
        assert "encoder.block.weight" in sd

    for name in ("unet_r34", "deeplabv3plus_r50", "unet_mit_b2"):
        sd = torch.load(saved[name], map_location="cpu", weights_only=True)
        assert "conv1.weight" in sd
