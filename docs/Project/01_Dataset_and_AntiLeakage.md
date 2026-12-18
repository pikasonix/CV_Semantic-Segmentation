# 01. Cấu trúc Dataset PASCAL VOC 2012 + SBD & Chống rò rỉ dữ liệu

## 1. Vì sao chọn PASCAL VOC 2012 + SBD?
- **PASCAL VOC 2012 gốc** chỉ có **$1.464$ ảnh train** (`SegmentationClass`) — quá nhỏ để train các mô hình Transformer như SegFormer-B2 ($27{,}36\text{M}$ params) mà không bị overfitting.
- **Kết hợp SBD (Semantic Boundaries Dataset)** qua danh sách `trainaug` nâng tập train lên **$10.582$ ảnh**, giữ nguyên **$1.449$ ảnh `val`** làm tập đánh giá chuẩn.
- **21 nhãn ngữ nghĩa:**
  - Chỉ số `0`: `background` (chiếm đa số điểm ảnh).
  - Chỉ số `1..20`: `aeroplane`, `bicycle`, `bird`, `boat`, `bottle`, `bus`, `car`, `cat`, `chair`, `cow`, `diningtable`, `dog`, `horse`, `motorbike`, `person`, `pottedplant`, `sheep`, `sofa`, `train`, `tv/monitor`.
  - Chỉ số `255` (`IGNORE_INDEX`): **dải viền `void`** rộng khoảng $\sim 5\text{ px}$ bao quanh ranh giới vật thể hoặc vùng mơ hồ trên mask `SegmentationClass` chuẩn VOC.

---

## 2. Định dạng dữ liệu & Quy ước kiểu dữ liệu (Decision D1)
- **Ảnh đầu vào:** RGB $3$ kênh (`uint8`), kích thước gốc **không vuông, đa dạng** (từ $\sim 300\text{ px}$ đến $500\text{ px}$).
- **Mặt nạ (Mask):** PNG 1 kênh **bảng màu chỉ số** (`mode='P'` hoặc `'L'`).
  - **Bẫy kỹ thuật tránh được:** Phải đọc trực tiếp bằng `PIL.Image.open` $\rightarrow$ `np.asarray(..., dtype=np.uint8)` (cấm `.convert('RGB')`, nếu không chỉ số lớp $0..20$ và $255$ sẽ bị biến thành mã màu RGB sai lệch).
  - **Dtype `uint8` $\rightarrow$ `torch.long` (D1):** Xuyên suốt `Dataset` và `Albumentations`, mask bắt buộc là **`uint8`** vì `cv2.resize(..., INTER_NEAREST)` không hỗ trợ `int64`. Chỉ sau `ToTensorV2()` trong `voc_collate_fn`, mask mới được ép sang `.long()` để đưa vào hàm Loss.

---

## 3. Quy trình chia tập 4 lớp & Chống rò rỉ (`scripts/prepare_data.py`)

Trên PASCAL VOC 2012, tập `VOC test` ($1.456$ ảnh) bị ẩn nhãn hoàn toàn trên server chấm bài. Do đó nhiều bài làm mắc lỗi **rò rỉ chọn mẫu (selection bias)**: vừa dùng `VOC val` để early-stopping/tune, vừa báo cáo điểm cuối trên chính `VOC val`. Ngoài ra, SBD gốc ($11.355$ ảnh) có một phần trùng với `VOC val`.

Hệ thống giải quyết triệt để bằng phân chia 4 tập tách biệt:

```
SBD trainaug.txt (11.355 ảnh)
   │  [Lọc bỏ mọi ID nằm trong VOC val.txt]
   ▼
trainaug chuẩn (10.582 ảnh)
   │
   ├──► Lọc ứng viên từ VOC train (1.464 ảnh) có >= 1 pixel 255
   │       │  [Thuật toán tham lam phân tầng select_stratified_dev, seed=42]
   │       ▼
   │    internal dev (500 ảnh) ──► Mask: SegmentationClass (VOC gốc, giữ nguyên viền 255)
   │                               Vai trò: Chọn best.pt, chạy 8 run Ablation, Gate D12, Tune hậu xử lý
   │
   └──► train_final = trainaug \ dev (10.082 ảnh)
           │                       Mask: SegmentationClassAug
           │                       Vai trò: Huấn luyện toàn bộ các model
           │
        VOC val (1.449 ảnh) ─────► Mask: SegmentationClass (VOC gốc)
                                   Vai trò: Đánh giá chính thức ĐÚNG 1 LẦN DUY NHẤT (Khóa D8)
```

### Thuật toán tách `internal dev` phân tầng (`select_stratified_dev` — D5)
1. **Lọc ứng viên:** Chỉ lấy ảnh trong $1.464$ ảnh `VOC train` mà mask `SegmentationClass` có **ít nhất 1 pixel `255`** (để đảm bảo `dev` tính được **Trimap mIoU** vùng biên và giữ đúng chuẩn nhãn VOC). Nếu số ứng viên $< 500$, raise lỗi ngay.
2. **Tham lam ưu tiên lớp hiếm (Greedy Stratified):**
   - Xáo trộn danh sách ứng viên với `seed=42`, thống kê tần suất xuất hiện của từng lớp `0..20` (`total_freq`).
   - Lặp đến khi đủ $500$ ảnh: ở mỗi bước, tìm lớp `target_cls` có số ảnh đã chọn (`selected_freq[c]`) **nhỏ nhất** (nếu hòa thì ưu tiên lớp có `total_freq[c]` hiếm hơn), rồi chọn ảnh tiếp theo chứa `target_cls` và cập nhật bộ đếm.
   - Đảm bảo **mọi lớp hiếm** đều có đại diện đầy đủ trong `internal dev`.

### 4 Assert cứng chống rò rỉ (`verify_splits`)
Mỗi lần chạy `prepare_data.py` đều kiểm tra cứng:
1. `trainaug ∩ val == ∅` (không rò rỉ SBD sang `VOC val`).
2. `dev ∩ train_final == ∅` (tập chọn checkpoint hoàn toàn độc lập với tập train).
3. `dev ∩ val == ∅` (hai tập thẩm định không giao nhau).
4. Mọi mask trong `dev` đều có **ít nhất 1 pixel `255`**.

---

## 4. Kiểm toán dữ liệu 964 ảnh & Quyết định `skipped` cho nhánh `ft2_*`
- **Giả thuyết ban đầu (Two-Stage Fine-tune `ft2_*`):** Theo tài liệu gốc, mask SBD (`SegmentationClassAug`) có biên đa giác thô và thiếu dải `255`, nên dự kiến sau khi train $40$ epoch trên `train_final`, sẽ fine-tune thêm $8$ epoch (LR giảm $10\times$: `6e-6 / 6e-5`) trên `voc_train_rem = VOC train \ dev` ($964$ ảnh) dùng mask chuẩn `SegmentationClass` (kèm nhánh đối chứng dùng `SegmentationClassAug` trên cùng $964$ ảnh).
- **Kiểm toán thực tế (`data_audit_report.json`):** `prepare_data.py` so sánh **từng pixel** giữa `SegmentationClass` và `SegmentationClassAug` trên $964$ ảnh `voc_train_rem`:
  - Nếu `voc_masks_with_255 == aug_masks_with_255` và `mean_pixel_diff_ratio == 0.0` (tức bản phân phối SBD tải về đã gộp sẵn mask VOC gốc vào `SegmentationClassAug` cho các ảnh trùng), hệ thống xuất cờ `two_stage_finetune_decision = "skip_or_switch_sbd_control"`.
  - Khi chạy thực tế trên dữ liệu Kaggle, cờ này được kích hoạt $\rightarrow$ `resolve_ft2_parent.py` vẫn chốt parent `bm_segformer_b2_s1` (`dev mIoU = 82.81%`), và `train.py` chủ động đánh `status = skipped` cho cả 2 run `ft2_*` thay vì chạy thí nghiệm đối chứng vô nghĩa.
