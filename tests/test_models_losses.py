"""Tests for seg_core.models and seg_core.losses (D3, D9, P1.4, P1.5, P1.10)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from seg_core.constants import IGNORE_INDEX, NUM_CLASSES
from seg_core.losses import CombinedCEDiceLoss, FocalDiceLoss, build_loss, soft_dice_loss
from seg_core.models import build_model, get_param_groups


@pytest.mark.parametrize(
    "model_name",
    ["segformer_b0", "segformer_b2", "unet_r34", "deeplabv3plus_r50", "unet_mit_b2"],
)
def test_build_all_five_models_random_offline(model_name: str) -> None:
    model = build_model(model_name, num_classes=NUM_CLASSES, init="random", configs_dir="configs")
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
    assert isinstance(logits, torch.Tensor)
    assert logits.shape[0] == 2
    assert logits.shape[1] == NUM_CLASSES

    groups = get_param_groups(model, encoder_lr=1e-4, decoder_lr=1e-3, weight_decay=0.01)
    assert len(groups) == 2
    enc_ids = {id(p) for p in groups[0]["params"]}
    dec_ids = {id(p) for p in groups[1]["params"]}
    all_ids = {id(p) for p in model.parameters()}
    assert enc_ids.isdisjoint(dec_ids)
    assert (enc_ids | dec_ids) == all_ids


def test_segformer_local_encoder_reinitializes_decode_head_per_seed(tmp_path: Path) -> None:
    torch.manual_seed(1)
    ref_model = build_model("segformer_b0", init="random", configs_dir="configs")
    enc_sd = ref_model.segformer.state_dict()
    enc_path = tmp_path / "segformer_b0_encoder.pt"
    torch.save(enc_sd, enc_path)

    torch.manual_seed(42)
    m_s1 = build_model("segformer_b0", init="local", pretrained_dir=tmp_path, configs_dir="configs")

    torch.manual_seed(43)
    m_s2 = build_model("segformer_b0", init="local", pretrained_dir=tmp_path, configs_dir="configs")

    # Encoder weights match the saved local encoder
    for k, v in enc_sd.items():
        assert torch.equal(m_s1.segformer.state_dict()[k], v)
        assert torch.equal(m_s2.segformer.state_dict()[k], v)

    # Decode head differs between seed 42 and seed 43 (D9)
    diffs = [
        not torch.equal(p1, p2)
        for p1, p2 in zip(m_s1.decode_head.parameters(), m_s2.decode_head.parameters(), strict=True)
    ]
    assert any(diffs)

    # Missing encoder keys must raise AssertionError
    bad_sd = {k: v for i, (k, v) in enumerate(enc_sd.items()) if i > 0}
    torch.save(bad_sd, enc_path)
    with pytest.raises(AssertionError, match="Missing keys must belong to decode_head"):
        build_model("segformer_b0", init="local", pretrained_dir=tmp_path, configs_dir="configs")


def test_checkpoint_path_loads_weights(tmp_path: Path) -> None:
    torch.manual_seed(7)
    m1 = build_model("segformer_b0", init="random", configs_dir="configs")
    ckpt_path = tmp_path / "best.pt"
    torch.save(m1.state_dict(), ckpt_path)

    torch.manual_seed(999)
    m2 = build_model(
        "segformer_b0", init="random", configs_dir="configs", checkpoint_path=ckpt_path
    )
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])


def test_losses_fp16_safe_and_ignore_255_and_dice_rules() -> None:
    torch.manual_seed(0)
    logits = (torch.randn(2, NUM_CLASSES, 16, 16) * 20.0).half()
    targets = torch.randint(0, NUM_CLASSES, (2, 16, 16), dtype=torch.long)
    targets[:, :4, :] = IGNORE_INDEX

    for loss_type in ("ce", "ce_dice", "focal_dice"):
        criterion = build_loss(loss_type)
        val = criterion(logits, targets)
        assert torch.isfinite(val)
        assert val.dtype == torch.float32

        # Modifying logits at ignore_index=255 pixels must NOT change loss
        logits_mod = logits.clone()
        logits_mod[:, :, :4, :] = 100.0
        val_mod = criterion(logits_mod, targets)
        assert torch.allclose(val, val_mod, atol=1e-6)

    # All-255 batch returns finite 0.0
    all_ignore = torch.full((2, 16, 16), IGNORE_INDEX, dtype=torch.long)
    for loss_type in ("ce", "ce_dice", "focal_dice"):
        val_ign = build_loss(loss_type)(logits, all_ignore)
        assert torch.isfinite(val_ign)
        assert val_ign.item() == 0.0

    # Verify D3 Dice averages only over classes present in valid targets
    small_logits = torch.randn(1, NUM_CLASSES, 4, 4)
    small_targets = torch.zeros((1, 4, 4), dtype=torch.long)
    small_targets[0, 0, 0] = 3  # only classes 0 and 3 present
    small_targets[0, 1, 1] = IGNORE_INDEX

    dice_val = soft_dice_loss(small_logits, small_targets, smooth=1e-6)
    probs = F.softmax(small_logits.float(), dim=1)
    valid = small_targets != IGNORE_INDEX
    pv = probs.permute(0, 2, 3, 1)[valid]
    tv = F.one_hot(small_targets[valid], NUM_CLASSES).float()
    manual_dices = []
    for c in (0, 3):
        inter = (pv[:, c] * tv[:, c]).sum()
        denom = pv[:, c].sum() + tv[:, c].sum()
        manual_dices.append((2.0 * inter + 1e-6) / (denom + 1e-6))
    expected_dice = 1.0 - torch.stack(manual_dices).mean()
    assert torch.allclose(dice_val, expected_dice, atol=1e-6)

    # Check CombinedCEDiceLoss formula = CE + 0.5 * Dice
    ce_val = F.cross_entropy(small_logits.float(), small_targets, ignore_index=IGNORE_INDEX)
    ce_dice = CombinedCEDiceLoss(dice_weight=0.5)(small_logits, small_targets)
    assert torch.allclose(ce_dice, ce_val + 0.5 * expected_dice, atol=1e-6)

    # Check FocalDiceLoss finite and matches manual focal(gamma=2) + 0.5 * Dice
    focal_dice = FocalDiceLoss(gamma=2.0, dice_weight=0.5)(small_logits, small_targets)
    ce_per_px = F.cross_entropy(
        small_logits.float().permute(0, 2, 3, 1)[valid],
        small_targets[valid],
        reduction="none",
    )
    manual_focal = (((1.0 - torch.exp(-ce_per_px)) ** 2.0) * ce_per_px).mean()
    assert torch.allclose(focal_dice, manual_focal + 0.5 * expected_dice, atol=1e-6)
