"""Tests for seg_core.dataset (D1, D11, P1.3, P1.10)."""

from __future__ import annotations

from pathlib import Path

import torch

from seg_core.dataset import VOCSegmentationDataset, build_train_dataloader, voc_collate_fn
from seg_core.transforms import build_train_transforms
from tests.fixtures.make_synthetic_voc import make_synthetic_voc


def _make_items(voc_root: Path, n: int = 4) -> list[dict[str, str]]:
    ids = (voc_root / "ImageSets" / "Segmentation" / "train.txt").read_text(
        encoding="utf-8"
    ).splitlines()[:n]
    return [
        {
            "id": img_id,
            "image": str(voc_root / "JPEGImages" / f"{img_id}.jpg"),
            "mask": str(voc_root / "SegmentationClass" / f"{img_id}.png"),
        }
        for img_id in ids
    ]


def test_dataset_deterministic_epoch_and_rollback(tmp_path: Path) -> None:
    voc_root, _ = make_synthetic_voc(
        tmp_path / "voc", num_voc_train=6, num_voc_val=2, num_sbd_extra=2
    )
    items = _make_items(voc_root, n=4)
    tf = build_train_transforms(img_size=128, aug_mode="full")

    ds_a = VOCSegmentationDataset(items, transform=tf, seed=42, is_train=True)
    ds_b = VOCSegmentationDataset(items, transform=tf, seed=42, is_train=True)

    ds_a.set_epoch(epoch=1, rollback_count=0)
    ds_b.set_epoch(epoch=1, rollback_count=0)
    sample_a1 = ds_a[0]
    sample_b1 = ds_b[0]

    assert sample_a1["mask"].dtype == torch.uint8
    assert torch.equal(sample_a1["image"], sample_b1["image"])
    assert torch.equal(sample_a1["mask"], sample_b1["mask"])

    # Changing epoch changes augmentation
    ds_a.set_epoch(epoch=2, rollback_count=0)
    sample_a_ep2 = ds_a[0]
    assert not (
        torch.equal(sample_a1["image"], sample_a_ep2["image"])
        and torch.equal(sample_a1["mask"], sample_a_ep2["mask"])
    )

    # Changing rollback_count changes augmentation
    ds_a.set_epoch(epoch=1, rollback_count=1)
    sample_a_rb1 = ds_a[0]
    assert not (
        torch.equal(sample_a1["image"], sample_a_rb1["image"])
        and torch.equal(sample_a1["mask"], sample_a_rb1["mask"])
    )


def test_dataset_uint8_before_collate_and_long_after_collate(tmp_path: Path) -> None:
    voc_root, _ = make_synthetic_voc(
        tmp_path / "voc", num_voc_train=6, num_voc_val=2, num_sbd_extra=2
    )
    items = _make_items(voc_root, n=4)
    tf = build_train_transforms(img_size=128, aug_mode="basic")
    ds = VOCSegmentationDataset(items, transform=tf, seed=42, is_train=True)

    s0 = ds[0]
    s1 = ds[1]
    assert s0["mask"].dtype == torch.uint8

    batch = voc_collate_fn([s0, s1])
    assert batch["mask"].dtype == torch.long
    assert batch["mask"].shape == (2, 128, 128)
    assert batch["image"].shape == (2, 3, 128, 128)

    dl = build_train_dataloader(ds, batch_size=2, num_workers=0, seed=42, epoch=0)
    assert dl.persistent_workers is False
    assert dl.timeout == 0
    first_batch = next(iter(dl))
    assert first_batch["mask"].dtype == torch.long


def test_build_train_dataloader_timeout_by_num_workers(tmp_path: Path) -> None:
    voc_root, _ = make_synthetic_voc(
        tmp_path / "voc_timeout", num_voc_train=4, num_voc_val=2, num_sbd_extra=2
    )
    items = _make_items(voc_root, n=4)
    tf = build_train_transforms(img_size=64, aug_mode="basic")
    ds = VOCSegmentationDataset(items, transform=tf, seed=42, is_train=True)

    dl_w0 = build_train_dataloader(ds, batch_size=2, num_workers=0, seed=42, epoch=0)
    assert dl_w0.timeout == 0
    assert dl_w0.persistent_workers is False

    # Passing a custom timeout when num_workers == 0 must still force timeout=0 (avoid ValueError)
    dl_w0_custom = build_train_dataloader(
        ds, batch_size=2, num_workers=0, seed=42, epoch=0, timeout=15
    )
    assert dl_w0_custom.timeout == 0

    dl_w2 = build_train_dataloader(ds, batch_size=2, num_workers=2, seed=42, epoch=0)
    assert dl_w2.timeout == 600
    assert dl_w2.persistent_workers is False

    dl_w2_custom = build_train_dataloader(
        ds, batch_size=2, num_workers=2, seed=42, epoch=0, timeout=12
    )
    assert dl_w2_custom.timeout == 12
