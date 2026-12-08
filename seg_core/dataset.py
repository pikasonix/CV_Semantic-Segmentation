"""Dataset, deterministic seeding (D11), and uint8->long collate (D1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from seg_core.constants import IGNORE_INDEX, NUM_CLASSES
from seg_core.transforms import seed_transform


def load_voc_image(path: Path | str) -> np.ndarray:
    """Load RGB image as uint8 NumPy array (H, W, 3)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_voc_mask(path: Path | str) -> np.ndarray:
    """Load VOC palette/grayscale mask as uint8 NumPy array (H, W) with values in {0..20, 255}."""
    with Image.open(path) as img:
        if img.mode == "RGB":
            raise ValueError(f"Mask must be palette/grayscale ('P'/'L'), got RGB: {path}")
        mask = np.asarray(img, dtype=np.uint8)
    valid_vals = np.all((mask < NUM_CLASSES) | (mask == IGNORE_INDEX))
    if not valid_vals:
        bad = np.unique(mask[(mask >= NUM_CLASSES) & (mask != IGNORE_INDEX)])
        raise ValueError(f"Invalid mask class indices {bad.tolist()} in {path}")
    return mask


def _sample_seed(seed: int, epoch: int, idx: int, rollback_count: int) -> int:
    return int(np.random.SeedSequence([seed, epoch, idx, rollback_count]).generate_state(1)[0])


def make_sampler_generator(seed: int, epoch: int, rollback_count: int = 0) -> torch.Generator:
    """Create deterministic torch.Generator for DataLoader shuffling (D11)."""
    gen = torch.Generator()
    s = int(np.random.SeedSequence([seed, epoch, rollback_count]).generate_state(1)[0])
    gen.manual_seed(s)
    return gen


class VOCSegmentationDataset(Dataset):
    """PASCAL VOC + SBD dataset preserving uint8 masks inside transforms (D1, D11)."""

    def __init__(
        self,
        items: list[dict[str, str]],
        transform: A.Compose | None = None,
        data_dir: Path | str | None = None,
        seed: int = 42,
        is_train: bool = True,
    ) -> None:
        self.items = items
        self.transform = transform
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.seed = int(seed)
        self.is_train = is_train
        self.epoch = 0
        self.rollback_count = 0

    def set_epoch(self, epoch: int, rollback_count: int = 0) -> None:
        """Update epoch and rollback counter for per-sample deterministic RNG (D11)."""
        self.epoch = int(epoch)
        self.rollback_count = int(rollback_count)

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute() or self.data_dir is None:
            return p
        return self.data_dir / p

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.items[idx]
        image = load_voc_image(self._resolve_path(entry["image"]))
        mask = load_voc_mask(self._resolve_path(entry["mask"]))

        if self.transform is not None:
            if self.is_train:
                s = _sample_seed(self.seed, self.epoch, idx, self.rollback_count)
                seed_transform(self.transform, s)
            transformed = self.transform(image=image, mask=mask)
            image_out = transformed["image"]
            mask_out = transformed["mask"]
            if isinstance(mask_out, torch.Tensor):
                if mask_out.dtype != torch.uint8:
                    raise TypeError(
                        f"Expected uint8 mask tensor before collate (D1), got {mask_out.dtype}"
                    )
            elif mask_out.dtype != np.uint8:
                raise TypeError(
                    f"Expected uint8 mask ndarray before collate (D1), got {mask_out.dtype}"
                )
        else:
            image_out = image
            mask_out = mask

        return {
            "id": entry.get("id", str(idx)),
            "image": image_out,
            "mask": mask_out,
        }


def voc_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate batch and cast masks from uint8 to torch.long after ToTensorV2 (D1)."""
    images = torch.stack([torch.as_tensor(b["image"]) for b in batch], dim=0)
    masks = torch.stack([torch.as_tensor(b["mask"]) for b in batch], dim=0).long()
    ids = [b["id"] for b in batch]
    return {"id": ids, "image": images, "mask": masks}


def build_train_dataloader(
    dataset: VOCSegmentationDataset,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    epoch: int = 0,
    rollback_count: int = 0,
    drop_last: bool = True,
    timeout: float | None = None,
) -> DataLoader:
    """Build DataLoader with persistent_workers=False and deterministic generator (D11)."""
    dataset.set_epoch(epoch, rollback_count)
    gen = make_sampler_generator(seed=seed, epoch=epoch, rollback_count=rollback_count)
    dl_timeout = (600 if timeout is None else timeout) if num_workers > 0 else 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        generator=gen,
        collate_fn=voc_collate_fn,
        timeout=dl_timeout,
    )
