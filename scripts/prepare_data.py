"""Chuẩn bị splits cho PASCAL VOC 2012 + SBD, tách dev phân tầng (D5) và xuất báo cáo kiểm toán."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from seg_core.constants import IGNORE_INDEX, NUM_CLASSES


def read_id_list(path: Path) -> list[str]:
    """Đọc danh sách image ID khác rỗng từ file text, giữ nguyên thứ tự."""
    with path.open("r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_palette_mask(path: Path) -> np.ndarray:
    """Đọc mask segmentation giữ nguyên chỉ số palette (không convert RGB)."""
    with Image.open(path) as img:
        # Không convert sang RGB để giữ nguyên chỉ số lớp (0..20) và nhãn biên (255)
        if img.mode == "RGB":
            raise ValueError(f"Expected palette/grayscale mask, got RGB for {path}")
        return np.asarray(img, dtype=np.uint8)


def _resolve_trainaug_txt(sbd_root: Path) -> Path:
    # Hỗ trợ 2 cấu trúc thư mục phổ biến của bộ SBD trainaug.txt
    direct = sbd_root / "trainaug.txt"
    if direct.exists():
        return direct
    nested = sbd_root / "ImageSets" / "Segmentation" / "trainaug.txt"
    if nested.exists():
        return nested
    raise FileNotFoundError(f"Could not find trainaug.txt under {sbd_root}")


def _resolve_aug_mask_path(sbd_root: Path, voc_root: Path, img_id: str) -> Path:
    # Ưu tiên tìm mask SegmentationClassAug trong thư mục SBD trước, rồi tới VOC
    sbd_path = sbd_root / "SegmentationClassAug" / f"{img_id}.png"
    if sbd_path.exists():
        return sbd_path
    voc_aug_path = voc_root / "SegmentationClassAug" / f"{img_id}.png"
    if voc_aug_path.exists():
        return voc_aug_path
    raise FileNotFoundError(f"Missing SegmentationClassAug mask for '{img_id}'")


def _relpath_posix(target: Path, base: Path) -> str:
    return os.path.relpath(target.resolve(), base.resolve()).replace("\\", "/")


def select_stratified_dev(
    candidate_classes: dict[str, set[int]],
    dev_size: int,
    seed: int = 42,
) -> list[str]:
    """Thuật toán greedy chọn tập dev phân tầng, ưu tiên lớp hiếm trước (D5)."""
    if len(candidate_classes) < dev_size:
        raise ValueError(
            f"Insufficient dev candidates with pixel 255: "
            f"found {len(candidate_classes)}, required {dev_size}"
        )

    # Trộn ngẫu nhiên danh sách ứng viên với seed cố định để tránh lệch theo ID ảnh
    rng = random.Random(seed)
    remaining = list(candidate_classes.keys())
    rng.shuffle(remaining)

    # Đếm tổng số ảnh chứa từng lớp (0..20) trong toàn bộ tập ứng viên
    total_freq: dict[int, int] = {c: 0 for c in range(NUM_CLASSES)}
    for img_id in remaining:
        for c in candidate_classes[img_id]:
            if 0 <= c < NUM_CLASSES:
                total_freq[c] += 1

    selected: list[str] = []
    # Đếm số ảnh đã được chọn vào dev của từng lớp (khởi tạo = 0)
    selected_freq: dict[int, int] = {c: 0 for c in range(NUM_CLASSES)}
    remaining_set = set(remaining)

    while len(selected) < dev_size:
        # Tìm các lớp còn xuất hiện trong danh sách ứng viên chưa chọn
        avail_classes: set[int] = set()
        for img_id in remaining:
            if img_id in remaining_set:
                avail_classes.update(c for c in candidate_classes[img_id] if 0 <= c < NUM_CLASSES)

        if avail_classes:
            # Chọn lớp có ít ảnh đã chọn nhất (nếu hòa thì ưu tiên lớp hiếm nhất)
            target_cls = min(
                avail_classes,
                key=lambda c: (selected_freq[c], total_freq[c], c),
            )
            # Lấy ảnh đầu tiên còn lại có chứa lớp thiếu hụt nhất (target_cls)
            chosen_id = next(
                img_id
                for img_id in remaining
                if img_id in remaining_set and target_cls in candidate_classes[img_id]
            )
        else:
            chosen_id = next(img_id for img_id in remaining if img_id in remaining_set)

        selected.append(chosen_id)
        remaining_set.remove(chosen_id)
        # Cộng dồn tần suất cho mọi lớp có mặt trong ảnh vừa chọn
        for c in candidate_classes[chosen_id]:
            if 0 <= c < NUM_CLASSES:
                selected_freq[c] += 1

    return selected


def verify_splits(
    trainaug_ids: list[str],
    dev_ids: list[str],
    train_final_ids: list[str],
    val_ids: list[str],
    voc_root: Path,
) -> None:
    """Enforce the 4 hard leakage and dev-void assertions (P0.6)."""
    trainaug_set = set(trainaug_ids)
    dev_set = set(dev_ids)
    train_final_set = set(train_final_ids)
    val_set = set(val_ids)

    # 3 assert chống rò rỉ ID ảnh giữa các tập train / dev / val
    assert trainaug_set.isdisjoint(val_set), (
        f"Leakage: trainaug intersects val ({len(trainaug_set & val_set)} ids)"
    )
    assert dev_set.isdisjoint(train_final_set), (
        f"Leakage: dev intersects train_final ({len(dev_set & train_final_set)} ids)"
    )
    assert dev_set.isdisjoint(val_set), (
        f"Leakage: dev intersects val ({len(dev_set & val_set)} ids)"
    )

    # Assert thứ 4: mọi ảnh dev phải có pixel biên 255 để tính được Trimap mIoU
    for img_id in dev_ids:
        mask = load_palette_mask(voc_root / "SegmentationClass" / f"{img_id}.png")
        assert np.any(mask == IGNORE_INDEX), (
            f"Dev mask for '{img_id}' has no void (255) pixel"
        )


def prepare_data(
    voc_root: Path,
    sbd_root: Path,
    out_dir: Path,
    seed: int = 42,
    dev_size: int = 500,
    strict_counts: bool = False,
) -> dict[str, Any]:
    """Xuất splits.json, các file danh sách .txt và data_audit_report.json."""
    # Bước 1: Đọc các danh sách ID gốc từ VOC (train=1.464, val=1.449) và SBD (trainaug)
    voc_train_ids = read_id_list(voc_root / "ImageSets" / "Segmentation" / "train.txt")
    val_ids = read_id_list(voc_root / "ImageSets" / "Segmentation" / "val.txt")
    raw_trainaug_ids = read_id_list(_resolve_trainaug_txt(sbd_root))

    # Loại bỏ mọi ID thuộc VOC val khỏi trainaug để tránh rò rỉ SBD -> val (còn 10.582)
    val_set = set(val_ids)
    trainaug_ids = [img_id for img_id in raw_trainaug_ids if img_id not in val_set]

    if strict_counts:
        if len(trainaug_ids) != 10582:
            raise ValueError(f"Expected trainaug=10582, got {len(trainaug_ids)}")
        if len(val_ids) != 1449:
            raise ValueError(f"Expected val=1449, got {len(val_ids)}")
        if len(voc_train_ids) != 1464:
            raise ValueError(f"Expected voc_train=1464, got {len(voc_train_ids)}")

    # Bước 2: Lọc ứng viên dev từ voc_train (chỉ lấy mask có pixel biên 255)
    candidate_classes: dict[str, set[int]] = {}
    for img_id in voc_train_ids:
        mask_path = voc_root / "SegmentationClass" / f"{img_id}.png"
        mask = load_palette_mask(mask_path)
        if np.any(mask == IGNORE_INDEX):
            unique_vals = set(int(v) for v in np.unique(mask) if v != IGNORE_INDEX)
            candidate_classes[img_id] = unique_vals

    # Bước 3: Chọn 500 ảnh internal dev phân tầng (ưu tiên lớp hiếm) và lấy phần bù train_final
    dev_ids = select_stratified_dev(candidate_classes, dev_size=dev_size, seed=seed)
    dev_set = set(dev_ids)
    train_final_ids = [img_id for img_id in trainaug_ids if img_id not in dev_set]

    if strict_counts:
        if len(dev_ids) != 500:
            raise ValueError(f"Expected dev=500, got {len(dev_ids)}")
        if len(train_final_ids) != 10082:
            raise ValueError(f"Expected train_final=10082, got {len(train_final_ids)}")

    # Bước 4: Kiểm tra 4 ràng buộc chống rò rỉ và pixel biên 255
    verify_splits(trainaug_ids, dev_ids, train_final_ids, val_ids, voc_root)

    # Bước 5: Kiểm toán voc_train_rem = voc_train - dev (~964 ảnh)
    # So sánh từng pixel giữa mask VOC gốc và mask SBD Aug để quyết định có chạy nhánh ft2_* không
    voc_train_rem = [img_id for img_id in voc_train_ids if img_id not in dev_set]
    voc_masks_with_255 = 0
    aug_masks_with_255 = 0
    diff_ratios: list[float] = []

    for img_id in voc_train_rem:
        voc_mask = load_palette_mask(voc_root / "SegmentationClass" / f"{img_id}.png")
        aug_mask = load_palette_mask(_resolve_aug_mask_path(sbd_root, voc_root, img_id))
        if np.any(voc_mask == IGNORE_INDEX):
            voc_masks_with_255 += 1
        if np.any(aug_mask == IGNORE_INDEX):
            aug_masks_with_255 += 1
        if voc_mask.shape != aug_mask.shape:
            diff_ratios.append(1.0)
        else:
            diff_ratios.append(float(np.mean(voc_mask != aug_mask)))

    # Nếu 2 bộ mask giống hệt nhau (mean_diff_ratio == 0) thì skip nhánh fine-tune ft2_*
    mean_diff_ratio = float(np.mean(diff_ratios)) if diff_ratios else 0.0
    if voc_masks_with_255 != aug_masks_with_255 or mean_diff_ratio > 0.0:
        decision = "run_both_branches"
    else:
        decision = "skip_or_switch_sbd_control"

    audit_report = {
        "voc_train_rem_count": len(voc_train_rem),
        "voc_masks_with_255": voc_masks_with_255,
        "aug_masks_with_255": aug_masks_with_255,
        "mean_pixel_diff_ratio": mean_diff_ratio,
        "two_stage_finetune_decision": decision,
    }

    # Bước 6: Tạo tập đối chứng sbd_only_964 từ train_final - voc_train_rem
    voc_rem_set = set(voc_train_rem)
    sbd_only_pool = [img_id for img_id in train_final_ids if img_id not in voc_rem_set]
    rng = random.Random(seed)
    sample_n = min(len(voc_train_rem), len(sbd_only_pool))
    sbd_only_ids = rng.sample(sbd_only_pool, sample_n)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Định dạng đường dẫn tương đối kiểu POSIX để chạy đồng nhất trên Windows/Linux/Kaggle
    def _make_voc_entries(ids: list[str]) -> list[dict[str, str]]:
        return [
            {
                "id": img_id,
                "image": _relpath_posix(voc_root / "JPEGImages" / f"{img_id}.jpg", out_dir),
                "mask": _relpath_posix(voc_root / "SegmentationClass" / f"{img_id}.png", out_dir),
            }
            for img_id in ids
        ]

    def _make_aug_entries(ids: list[str]) -> list[dict[str, str]]:
        return [
            {
                "id": img_id,
                "image": _relpath_posix(voc_root / "JPEGImages" / f"{img_id}.jpg", out_dir),
                "mask": _relpath_posix(_resolve_aug_mask_path(sbd_root, voc_root, img_id), out_dir),
            }
            for img_id in ids
        ]

    # Bước 7: Xuất splits.json, data_audit_report.json và các file .txt
    splits = {
        "dev": _make_voc_entries(dev_ids),
        "train_final": _make_aug_entries(train_final_ids),
        "val": _make_voc_entries(val_ids),
        "voc_train_964_voc_mask": _make_voc_entries(voc_train_rem),
        "voc_train_964_aug_mask": _make_aug_entries(voc_train_rem),
        "sbd_only_964": _make_aug_entries(sbd_only_ids),
    }

    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out_dir / "data_audit_report.json").write_text(
        json.dumps(audit_report, indent=2), encoding="utf-8"
    )

    split_txt_map = [
        ("dev.txt", dev_ids),
        ("train_final.txt", train_final_ids),
        ("val.txt", val_ids),
    ]
    for fname, ids in split_txt_map:
        (out_dir / fname).write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")

    return {"splits": splits, "audit_report": audit_report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VOC 2012 + SBD splits and audit report.")
    parser.add_argument("--voc-root", type=Path, required=True)
    parser.add_argument("--sbd-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--strict-counts", action="store_true")
    args = parser.parse_args()

    res = prepare_data(
        voc_root=args.voc_root,
        sbd_root=args.sbd_root,
        out_dir=args.out_dir,
        seed=args.seed,
        dev_size=args.dev_size,
        strict_counts=args.strict_counts,
    )
    print(json.dumps(res["audit_report"], indent=2))


if __name__ == "__main__":
    main()
