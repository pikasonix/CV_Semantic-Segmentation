# 03. Thuật toán cốt lõi: Transform, Loss, Training, Inference, Hậu xử lý & Metrics

## 1. Pipeline Tiền xử lý & Augmentation (`seg_core/transforms.py`)

Toàn bộ $5$ mô hình dùng chung **Albumentations 2.0.8** (cấm `SegformerImageProcessor` để tránh lệch nội suy hoặc chuẩn hóa kép). Ảnh chuẩn hóa theo thống kê ImageNet.

- **Train `full` ($S \in \{256, 384, 512\}$):**
  `LongestMaxSize(S)` $\rightarrow$ `RandomScale(scale_limit=(-0.5, 1.0))` *(tức tỷ lệ $0{,}5\times \text{--} 2{,}0\times$)* $\rightarrow$ `PadIfNeeded(S, S)` $\rightarrow$ `RandomCrop(S, S)` $\rightarrow$ `HorizontalFlip(p=0.5)` $\rightarrow$ `RandomBrightnessContrast(p=0.5)` $\rightarrow$ `GaussianBlur(blur_limit=(3,7), p=0.3)` $\rightarrow$ `Normalize` $\rightarrow$ `ToTensorV2`.
  - *Cấm `VerticalFlip`*: ảnh tự nhiên tuân theo tiên nghiệm trọng lực (trời ở trên, xe/người ở dưới).
- **Train `basic` (ablation):** `LongestMaxSize(S)` $\rightarrow$ `PadIfNeeded(S, S)` $\rightarrow$ `HorizontalFlip(p=0.5)` $\rightarrow$ `Normalize` $\rightarrow$ `ToTensorV2`.
- **Padding thông minh & Kiểm tra Sentinel lẻ (P1.2):**
  - Ảnh pad giá trị `0`, **mask pad giá trị `255` (`IGNORE_INDEX`)** theo `position='center'` (tự thích ứng API `fill_mask=255` của Albumentations 2.x và `mask_value=255` của 1.x).
  - Trong `build_eval_transform`: hàm `verify_eval_pad_alignment` chạy tự kiểm tra ngay lúc khởi tạo bằng **mặt nạ sentinel kích thước lẻ `121×199`** để xác nhận `PadMeta` (`orig_h, orig_w, resized_h, resized_w, pad_top, pad_bottom, pad_left, pad_right`) khớp từng pixel với Albumentations, ngăn lỗi lệch $1\text{ px}$ khi chạy khác môi trường.
  - **Không bao giờ resize mask Ground Truth khi Eval** — luôn khôi phục dự đoán về `(orig_h, orig_w)` để tính metric chuẩn.

---

## 2. Hàm mất mát an toàn FP16 (`seg_core/losses.py` — Decision D3)

Mọi hàm loss tự động: (i) ép `logits.float()` (FP32) để chống tràn số khi dùng AMP FP16, (ii) nội suy bilinear (`align_corners=False`) logits (VD: $H/4$ của SegFormer) về kích thước mask target, và (iii) bỏ qua pixel `255`.

1. **Cross-Entropy (`ce`):** Tính trên tập pixel hợp lệ $\mathcal{V} = \{i : y_i \neq 255\}$.
2. **Multi-class Soft Dice (`soft_dice_loss`):**
   $$\mathcal{L}_{\text{Dice}} = 1 - \frac{1}{|\mathcal{C}_{\text{present}}|} \sum_{c \in \mathcal{C}_{\text{present}}} \frac{2 \sum_{i \in \mathcal{V}} p_{i,c}\, \mathbb{I}(y_i = c) + \epsilon}{\sum_{i \in \mathcal{V}} p_{i,c} + \sum_{i \in \mathcal{V}} \mathbb{I}(y_i = c) + \epsilon}, \quad (\epsilon = 10^{-6})$$
   - Chỉ lấy trung bình trên $\mathcal{C}_{\text{present}}$ (các lớp thực sự xuất hiện trong target hợp lệ của batch hiện tại) để không làm nhiễu gradient bởi lớp vắng mặt.
3. **Tổ hợp `ce_dice` (nền):** $\mathcal{L}_{\text{CE}} + 0{,}5 \cdot \mathcal{L}_{\text{Dice}}$. (CE ổn định gradient + xác suất; Dice chống mất cân bằng lớp nền/vật nhỏ).
4. **Tổ hợp `focal_dice` (ablation):** $\mathcal{L}_{\text{Focal}}(\gamma=2{,}0) + 0{,}5 \cdot \mathcal{L}_{\text{Dice}}$.

---

## 3. Huấn luyện chịu lỗi & Tái lập (`train.py` — Decisions D4, D11)

- **Optimizer & Differential LR:** `AdamW` (`weight_decay = 0.01`, $\beta = (0.9, 0.999)$). `get_param_groups` tách rời $100\%$ tham số encoder và decoder:
  - Họ MiT (`segformer_b0`, `segformer_b2`, `unet_mit_b2`): `6e-5` (encoder) / `6e-4` (decoder).
  - Họ ResNet (`unet_r34`, `deeplabv3plus_r50`): `1e-4` / `1e-3`.
  - Fine-tune 2 giai đoạn (`ft2_*`): `6e-6` / `6e-5`.
- **Scheduler (`LambdaLR`):** Step theo **mỗi optimizer step** (Linear Warmup $2$ epoch $\rightarrow$ Polynomial Decay `power = 1.0`), nhân hệ số `lr_scale`. Chỉ gọi `scheduler.step()` khi `GradScaler` thực sự cập nhật (`scaler.get_scale() >= old_scale`).
- **Batch size & Bảo vệ BatchNorm:** `batch_size = 8`, `accum_steps = 2` (effective batch $= 16$) dưới AMP FP16, gradient clip norm $1.0$. Cấm `batch_size < 8` cho các model dùng `BatchNorm2d` (chỉ SegFormer có fallback `4×4` nếu bật cờ `--allow-batch4-fallback`).
- **Cơ chế NaN Rollback (D4):**
  - Ghi `last.pt` ngay từ epoch $0$ trước step đầu tiên.
  - Nếu gặp loss không hữu hạn (`not torch.isfinite(loss)`): bỏ qua step đó; nếu liên tiếp `nan_patience = 3` step $\rightarrow$ rollback về `last.pt`, giảm `lr_scale *= 0.5`, tăng `nan_rollbacks`, và **restart lại epoch hiện tại** (tối đa $5$ rollback, vượt thì `status = failed`).
- **Tái lập tuyệt đối bất biến theo `num_workers` (D11):**
  - Cấm `persistent_workers=True`.
  - Thứ tự batch dùng `SeedSequence([seed, epoch, rollback_count])`.
  - Augmentation từng mẫu dùng `SeedSequence([seed, epoch, idx, rollback_count])` — khi rollback/restart epoch, `rollback_count` đổi nên không lặp lại đúng batch gây NaN.
- **Lưu trữ & Đồng bộ:** Ghi checkpoint atomic (`.tmp` $\rightarrow$ `flush` $\rightarrow$ `os.fsync` $\rightarrow$ `os.replace`), đẩy nền `last_sync.pt` và `best.pt` lên HF Hub, tự dừng an toàn (`auto-stop`) tại mốc $11{,}0$ giờ để nối phiên không mất quá $1$ epoch.

---

## 4. Suy luận, H-Flip TTA & Hậu xử lý (`inference.py`, `postprocess.py`)

```
Ảnh gốc (H_orig, W_orig)
   │
   ├─► Nhánh gốc: LongestMaxSize(S) + Pad Center ─► Model ─► Upsample (S, S) ─► Cắt Pad (PadMeta) ─► Bilinear (H_orig, W_orig) ─► Softmax FP32 ─► P_raw
   │
   └─► Nhánh lật (nếu TTA): Lật ngang ảnh ─► (quy trình y hệt) ─► Lật ngược xác suất ─► P_flip
                                                                                            │
                              P_tta = 0.5 * (P_raw + P_flip) ◄──────────────────────────────┘
                                            │
                                            ▼
                   Lọc thành phần liên thông (filter_connected_components)
```

- **Thuật toán `filter_connected_components(probs, min_area_pct)`:**
  1. Lấy nhãn dự đoán ban đầu `pred = probs.argmax(0)`.
  2. Tìm lớp **xác suất cao thứ hai** `second_best` tại mọi điểm ảnh (gán `-1e9` vào vị trí `pred` trên bản sao `probs` rồi `argmax(0)`).
  3. Ngưỡng diện tích tương đối theo ảnh: $A_{\min} = \frac{\texttt{min\_area\_pct}}{100} \times H_{\text{orig}} \times W_{\text{orig}}$.
  4. Với mỗi lớp tiền cảnh $c \in \{1 \dots 20\}$, chạy `cv2.connectedComponentsWithStats(..., connectivity=8)`. Các cụm có diện tích $< A_{\min}$ **không xóa cứng về nền `0`** (tránh đục lỗ giả bên trong vật thể) mà **gán lại bằng `second_best`** tại đúng các pixel đó.
- **Tinh chỉnh & Khóa trên `internal dev` (`tune_postprocess.py`, D7):**
  - Quét `raw`, `tta`, `tta_cc_{0.05, 0.1, 0.25, 0.5}` bằng `bm_segformer_b2_s1` trên `500` ảnh `dev`.
  - **Ràng buộc bảo vệ lớp nhỏ:** chỉ chọn CC filter nếu mIoU tăng và IoU hai lớp nhỏ `bird`, `bottle` **không giảm quá $0{,}5$ điểm phần trăm** so với `tta`.
  - Kết quả khóa: **`tta_cc_0.5`** (`use_tta=true`, `use_cc_filter=true`, `min_area_pct=0.5`).

---

## 5. Thước đo đánh giá & Kiểm định thống kê (`metrics.py`, Decisions D2, D8, D12)

- **Confusion Matrix cộng dồn toàn tập (D2):** Cộng dồn ma trận $21\times 21$ trên tất cả pixel hợp lệ ($y_i \neq 255$) của toàn bộ tập ảnh (`np.bincount`), sau đó tính:
  $$\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \quad \text{Dice}_c = \frac{2 TP_c}{2 TP_c + FP_c + FN_c}, \quad \text{PA} = \frac{\sum TP_c}{\sum M_{ck}}$$
  Lớp không có cả trong GT lẫn dự đoán ($TP_c + FP_c + FN_c = 0$) trả về `NaN` và loại khỏi `nanmean`; lớp có trong GT nhưng đoán sai sạch tính `0.0`.
- **Trimap mIoU ($w \in \{5, 10, 15\}$ px):** Dùng `cv2.dilate` với phần tử cấu trúc hình elip $(2w+1)\times(2w+1)$ giãn vùng `void = 255` trên GT, chỉ đánh giá trên các pixel hợp lệ (`!= 255`) rơi vào dải biên giãn nở đó $\rightarrow$ đo trực tiếp **độ sắc nét đường biên**.
- **Bootstrap CI $95\%$ & Paired Bootstrap (1.000 lượt, seed 42):** Lưu ma trận nhầm lẫn từng ảnh $(N, 21, 21)$. Khi so sánh 2 model $A$ và $B$, bốc mẫu lặp chung một tập chỉ số ảnh để loại phương sai độ khó giữa các ảnh (`paired_bootstrap_delta_ci`). Khác biệt có ý nghĩa thống kê khi $\text{CI}_{95\%}(\Delta\text{mIoU})$ **không chứa $0$**.
- **Quy tắc `std` theo số seed $n$:** Với $n = 3$ (Ablation base) tính `std (ddof=1)` và `range = max - min`; với $n < 3$ (`1` hoặc `2` seed), đặt **`std = N/A`** và liệt kê thẳng từng seed để trung thực thống kê.
- **Cổng phụ thuộc D12 (`check_dependency_gate.py`):** Một biến thể Ablation B0 chỉ thắng và được ghép vào `bm_segformer_b2_best_recipe` khi thỏa **đồng thời 2 điều kiện** trên `dev`:
  1. Paired Bootstrap CI $95\%$ của $\Delta$ (so với `ab_b0_base_s1`) nằm hoàn toàn dương ($\text{CI}_{2.5\%} > 0$).
  2. $\Delta$ so với trung bình 3 seed chuẩn (`74.22%`) **lớn hơn biên độ** $(\max - \min)$ của 3 seed đó (`0.6174` pp).
- **Khóa 1 lượt `VOC val` (D8):** `eval.py --split val` ghi tạm kèm file `.val_in_progress`; chỉ đặt `voc_val_evaluated = true` trong `state.json` khi chạy xong toàn tập. Đã `true` thì từ chối chạy lại (trừ `--force-reeval-audit`).
