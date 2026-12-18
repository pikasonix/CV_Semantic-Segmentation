# 00. Tổng quan Dự án & Pipeline End-to-End

## 1. Tóm tắt bài toán
- **Bài toán:** Semantic Segmentation (Phân vùng ngữ nghĩa) đa lớp trên **PASCAL VOC 2012 + SBD** ($21$ lớp: $20$ lớp đối tượng + `background` `0`, kèm nhãn biên bỏ qua `ignore_index = 255`).
- **Mục tiêu cốt lõi:**
  1. **Đối chứng công bằng** $5$ kiến trúc thuộc 3 họ (CNN Encoder-Decoder, CNN ASPP, Hierarchical Vision Transformer và mô hình lai) trên **cùng một pipeline hợp nhất** (`seg_core/`).
  2. **Tách biến Encoder vs. Decoder** bằng nhánh `U-Net (MiT-B2)` (dùng chung backbone `mit_b2` với `SegFormer-B2`, chỉ đổi đầu giải mã).
  3. **Chống rò rỉ dữ liệu & Kỷ luật thống kê:** tách riêng `internal dev` ($500$ ảnh) cho mọi thử nghiệm Ablation/Tune; khóa cứng `VOC val` ($1.449$ ảnh) chỉ đánh giá **1 lượt duy nhất**; kiểm định bằng Paired Bootstrap CI $95\%$.
  4. **Triển khai thực tế & Pixel Parity:** đóng gói Gradio Demo 2 thẻ trên Hugging Face Spaces ZeroGPU (chạy được cả offline), chứng minh trùng khớp $100{,}0\%$ từng pixel với bộ đánh giá khoa học.

---

## 2. Sơ đồ Pipeline Tổng thể (End-to-End)

```mermaid
flowchart TD
    A["1. Chuẩn bị & Kiểm toán dữ liệu<br/>scripts/prepare_data.py"] -->|splits.json + 4 asserts + data_audit_report.json| B["2. Khởi tạo Encoder Offline<br/>scripts/fetch_pretrained.py -> pretrained/"]
    B --> C["3. Huấn luyện có chịu lỗi<br/>train.py (runs.json + state.json + HF Sync)"]
    
    C -->|8 runs Ablation B0 30ep| D["4a. Chấm Dev + Dependency Gate D12<br/>eval.py --split dev -> check_dependency_gate.py"]
    D -->|apply_gate_decision.py| E["Quyết định bm_segformer_b2_best_recipe<br/>(Kết quả: skipped do chưa qua Gate)"]
    
    C -->|bm_segformer_b2_s1| F["4b. Chốt parent ft2_* & Tune Hậu xử lý<br/>resolve_ft2_parent.py + tune_postprocess.py (trên dev)"]
    F -->|locked_postprocess.json: tta_cc_0.5| G["5. Đánh giá chính thức 1 lượt VOC val<br/>eval.py --split val (Khóa D8)"]
    
    G --> H["6. Tổng hợp & Đo tốc độ & Vẽ hình<br/>eval.py --aggregate-benchmark<br/>benchmark_speed.py + plot.py"]
    H -->|benchmark.json + 4 PNG| I["7. Đóng gói & Kiểm chứng Demo<br/>export_release_bundle.py + parity_test.py + app.py"]
```

---

## 3. Kiến trúc mã nguồn (Codebase Map)

| Thành phần | Vai trò chính |
| :--- | :--- |
| **`seg_core/`** | Lõi dùng chung duy nhất cho cả Train, Eval và Demo (đảm bảo không lệch logic):<br>• `constants.py`: $21$ tên lớp VOC, bảng màu `VOC_COLORMAP`, `IGNORE_INDEX=255`, `IMAGENET_MEAN/STD`.<br>• `transforms.py`: Pipeline `Albumentations`, `PadMeta`, self-check sentinel $121\times 199$, `seed_transform`.<br>• `dataset.py`: Đọc mask `uint8`, `SeedSequence` theo từng mẫu, `voc_collate_fn` ép `.long()`.<br>• `models.py`: Factory `build_model` cho 5 kiến trúc (`random`/`local`/`online`), `get_param_groups`.<br>• `losses.py`: `ce`, `ce_dice` ($\lambda=0{,}5$), `focal_dice` ($\gamma=2{,}0, \lambda=0{,}5$) an toàn FP16.<br>• `inference.py`: Suy luận chuẩn hoá + đảo pad `PadMeta` + H-Flip TTA tái sử dụng lượt gốc.<br>• `postprocess.py`: Lọc thành phần liên thông $8$-lân cận, thay thế bằng lớp xác suất cao thứ 2.<br>• `metrics.py` & `evaluate.py`: Confusion Matrix, mIoU/mDice/PA, Trimap mIoU, Paired Bootstrap CI.<br>• `checkpoint.py`, `runs_io.py`, `hf_sync.py`: Lưu atomic `.tmp -> os.replace`, quản lý `state.json`, đồng bộ HF Hub.<br>• `demo_utils.py`: Tiền xử lý ảnh người dùng vs ảnh mẫu, render overlay, tách nền RGBA, Error/Disagreement map. |
| **`configs/`** | Cấu hình offline: `models.yaml`, `segformer_b0/config.json`, `segformer_b2/config.json`. |
| **`train.py`** | Harness huấn luyện AMP FP16, `AdamW` differential LR, `LambdaLR`, NaN rollback (D4), auto-stop $11\text{h}$. |
| **`eval.py`** | Đánh giá `dev` / `val` (khóa 1 lượt D8) và tổng hợp `benchmark.json` (`--aggregate-benchmark`). |
| **`scripts/`** | `prepare_data.py`, `fetch_pretrained.py`, `smoke_test.py`, `launch_dual_t4.py`, `check_dependency_gate.py`, `apply_gate_decision.py`, `resolve_ft2_parent.py`, `tune_postprocess.py`, `benchmark_speed.py`, `parity_test.py`, `export_release_bundle.py`, `merge_runs.py`. |
| **`plot.py` & `app.py`** | `plot.py` sinh các hình phân tích & `top6_failures.json`; `app.py` dựng Gradio 2 thẻ (`create_demo`). |
| **`runs.json` vs `state.json`** | **Tách biệt tĩnh/động (D6):** `runs.json` là spec tĩnh không bao giờ bị ghi đè khi train; trạng thái động nằm riêng tại `artifacts/runs/<run_id>/state.json` để tránh race condition khi chạy song song trên 2 GPU T4. |

---

## 4. Quy hoạch 19 Thực nghiệm (`runs.json`)

Tổng ngân sách chạy trên NVIDIA Tesla T4: **16/19 run hoàn tất (`done`)** tiêu tốn **$64{,}20$ giờ GPU** ($0$ lần `nan_rollbacks`, `lr_scale = 1.0`), **3/19 run bỏ qua có kiểm soát (`skipped`)**.

| Nhóm | Số run | Danh sách & Cấu hình đặc trưng | Trạng thái thực tế |
| :--- | :---: | :--- | :--- |
| **`benchmark`** (Tuần 1, 40 ep, seed 42) | 5 | `bm_unet_r34_s1`, `bm_deeplabv3p_r50_s1`, `bm_segformer_b0_s1`, `bm_segformer_b2_s1`, `bm_unet_mit_b2_s1` ($512\times 512$, `ce_dice`, `aug=full`) | **5/5 `done`** |
| **`ablation_b0`** (Tuần 1, 30 ep, `segformer_b0`) | 8 | • 3 seed chuẩn (`42, 43, 44`): `ab_b0_base_s1/s2/s3`<br>• Loss: `ab_b0_loss_ce`, `ab_b0_loss_focal_dice`<br>• Aug: `ab_b0_aug_basic`<br>• Size: `ab_b0_res_256`, `ab_b0_res_384` | **8/8 `done`** |
| **`week1_confirm`** (40 ep, seed 42) | 1 | `bm_segformer_b2_best_recipe` (`conditional: true`, chạy nếu Ablation B0 qua Gate D12) | **`skipped`** (Không biến thể B0 nào qua Gate D12) |
| **`week2` — Tái lập** (40 ep, seed 43) | 3 | `bm_segformer_b2_s2`, `bm_deeplabv3p_r50_s2`, `bm_unet_r34_s2` | **3/3 `done`** |
| **`week2` — Fine-tune 2 giai đoạn** (8 ep, LR `/10`) | 2 | `ft2_segformer_b2_voc_mask`, `ft2_segformer_b2_aug_ctrl` (Parent chốt là `bm_segformer_b2_s1`) | **`skipped`** (Audit $964$ ảnh: mask VOC $\equiv$ mask Aug) |
