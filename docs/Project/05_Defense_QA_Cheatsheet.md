# 05. Tài liệu Hỏi Đáp Bảo Vệ Đồ Án (Q&A Cheatsheet)

Tổng hợp các câu hỏi phản biện trọng tâm mà Hội đồng thường đặt ra khi chấm bài và cách trả lời ngắn gọn, trúng đích dựa trên số liệu thực tế của dự án.

---

### Câu 1: Vì sao chỉ tách `500` ảnh làm `internal dev` và giữ `VOC val` làm bài thi 1 lượt duy nhất?
- **Trả lời:** Vì `VOC test` ($1.456$ ảnh) bị ẩn nhãn trên server chấm bài. Nếu vừa dùng `VOC val` ($1.449$ ảnh) để early-stopping, chọn thuật toán ở Ablation, tune hậu xử lý, rồi lại báo cáo điểm cuối trên chính `VOC val`, kết quả sẽ bị thổi phồng do **rò rỉ lựa chọn mô hình (selection bias)**.
- Nhóm tách $500$ ảnh từ `VOC train` (lọc các ảnh có nhãn biên `255`, chọn phân tầng ưu tiên lớp hiếm trước) làm `internal dev` để làm mọi việc phát triển; `VOC val` được khóa bằng cờ `voc_val_evaluated` và `.val_in_progress` (Decision D8) để chỉ chấm **đúng 1 lần** sau khi toàn bộ pipeline và `locked_postprocess.json` đã khóa cứng.

### Câu 2: Tại sao có 19 runs trong thiết kế nhưng chỉ chạy 16 runs và đánh `skipped` 3 runs? Có phải thiếu thời gian không?
- **Trả lời:** Không phải thiếu thời gian, mà là **tuân thủ kỷ luật kiểm định đã đăng ký trước (pre-registered gates)**:
  1. **`bm_segformer_b2_best_recipe` (`skipped`):** Theo Cổng phụ thuộc D12, một thay đổi ở Ablation B0 chỉ được đưa lên SegFormer-B2 ($8$ giờ GPU) nếu thỏa cả 2 điều kiện trên `dev`: (i) Paired Bootstrap CI $95\%$ dương tách biệt $0$, và (ii) mức tăng lớn hơn biên độ dao động $3$ seed chuẩn (`0.62` pp). Biến thể cao nhất (`focal_dice`) chỉ đạt CI $[-0{,}28, +0{,}94]$ pp (chứa $0$) và tăng $+0{,}59$ pp ($< 0{,}62$ pp) nên trượt Gate $\rightarrow$ giữ công thức chuẩn.
  2. **`ft2_segformer_b2_voc_mask` & `ft2_segformer_b2_aug_ctrl` (`skipped`):** Giả thuyết ban đầu là fine-tune $8$ epoch cuối dùng mask VOC gốc sắc nét hơn mask SBD thô trên $964$ ảnh giao thoa. Tuy nhiên script kiểm toán pixel-by-pixel (`prepare_data.py`) phát hiện trên dữ liệu tải về, $2$ bộ mask này giống nhau $100\%$ (`mean_pixel_diff_ratio = 0.0`) $\rightarrow$ biến độc lập không tồn tại nên dừng có kiểm soát.

### Câu 3: Tại sao `U-Net (MiT-B2)` và `SegFormer-B2` dùng chung backbone `mit_b2`, cùng $\sim 27{,}4\text{M}$ params, nhưng `U-Net (MiT-B2)` lại nhanh hơn và tốn ít VRAM hơn $3{,}56\times$?
- **Trả lời:** Đây là phát hiện phần cứng quan trọng của đồ án:
  - `SegFormer-B2` dùng đầu giải mã **All-MLP** với chiều ẩn lớn $C_{\text{dec}} = 768$. Nó chiếu cả $4$ tầng đặc trưng về $768$ kênh và ghép nối lại thành **tensor $3.072$ kênh** ngay trên lưới độ phân giải $H/4 \times W/4$ ($128\times 128 = 16.384$ điểm ảnh), dẫn đến $121{,}43$ GFLOPs và $754{,}73$ MB Peak VRAM (FP16).
  - `U-Net (MiT-B2)` dùng decoder tích chập dạng tháp thu hẹp dần số kênh khi tăng độ phân giải, nên chỉ tốn **$64{,}10$ GFLOPs ($-47{,}2\%$)**, **$211{,}92$ MB VRAM (nhẹ hơn $3{,}56\times$)** và đạt **$45{,}39$ FPS** (so với $32{,}88$ FPS của SegFormer-B2), trong khi mIoU gần như tương đương ($80{,}81\%$ vs $80{,}39\%$ cùng seed $42$, khác biệt không có ý nghĩa thống kê).

### Câu 4: Khi `SegFormer-B0` hay `U-Net (MiT-B2)` mới có $n=1$ seed (hoặc $n=2$ seed), nhóm đánh giá độ tin cậy thống kê như thế nào?
- **Trả lời:** Nhóm tách bạch rõ hai loại phương sai:
  - Với $n < 3$ seed, hệ thống đặt **`std = N/A`** (không ép tính độ lệch chuẩn mẫu vốn vô nghĩa trên $n=1,2$) và báo cáo thẳng từng seed + biên độ.
  - Để so sánh 2 mô hình trên cùng tập ảnh `VOC val` ($1.449$ ảnh), nhóm dùng **Paired Bootstrap CI $95\%$ ($1.000$ lượt)** lấy mẫu lại cùng bộ chỉ số ảnh, nhờ đó khẳng định được `SegFormer-B2` vượt `DeepLabv3+ R50` ($+3{,}85$ pp, CI $[+2{,}06, +5{,}57]$) và `SegFormer-B0` vượt `U-Net R34` ($+2{,}23$ pp, CI $[+0{,}60, +3{,}95]$) một cách có ý nghĩa thống kê trên tập đánh giá.

### Câu 5: Nhãn biên `255` trong VOC có ý nghĩa gì? Nó được dùng ở đâu và bỏ qua ở đâu?
- **Trả lời:** Nhãn `255` (`void / ignore`) là dải viền rộng $\sim 5\text{ px}$ quanh vật thể hoặc vùng không chắc chắn.
  - **Trong Transform:** `PadIfNeeded` bắt buộc đệm phần mở rộng của mask bằng `255` (giữ dtype `uint8` trong Albumentations rồi mới ép `.long()` ở collate).
  - **Trong Loss & mIoU tổng thể:** Pixel `255` bị **loại bỏ hoàn toàn** (`ignore_index=255` ở CE, mask `targets != 255` ở Soft Dice và `compute_confusion_matrix`).
  - **Trong Trimap mIoU:** Chính nhãn `255` được giãn nở hình thái học ($w \in \{5, 10, 15\}$ px) để **khoanh vùng ranh giới vật thể**, giúp định lượng riêng độ sắc nét đường biên (nơi SegFormer-B2 đạt $70{,}33\%$ tại $w=5$, vượt DeepLabv3+ $64{,}80\%$).

### Câu 6: Thuật toán lọc Connected Components (`tta_cc_0.5`) có làm mất các vật thể nhỏ như `bird` hay `bottle` không?
- **Trả lời:** Không, nhờ 2 thiết kế bảo vệ:
  1. Thay vì xóa cụm nhiễu nhỏ ($< 0{,}5\%$ diện tích ảnh) về lớp nền `0` (gây đục lỗ), thuật toán **gán lại bằng lớp có xác suất softmax cao thứ hai**.
  2. Khi tune trên `dev`, bắt buộc kiểm tra IoU của `bird` và `bottle` không giảm quá $0{,}5$ pp. Thực tế `tta_cc_0.5` giúp `bird` tăng $+0{,}07$ pp ($96{,}58\%$) và `bottle` tăng $+0{,}41$ pp ($79{,}50\%$) trên `dev`, và cải thiện đồng loạt **$8/8$ run** khi đưa sang `VOC val`.

### Câu 7: GFLOPs trong bảng tốc độ sao có ghi chú `~2x GMACs`?
- **Trả lời:** Nhiều bài báo (như SegFormer gốc) báo cáo **GMACs** (1 phép nhân-cộng = 1 MAC), trong khi `torch.utils.flop_counter.FlopCounterMode` của PyTorch đếm **FLOPs** (1 MAC $\approx$ 2 FLOPs). Nhóm ghi rõ `gflops_note: "FlopCounterMode FLOPs (~2x GMACs)"` để người đọc không nhầm lẫn hệ số $2\times$ khi đối chiếu với paper gốc.

### Câu 8: Làm sao đảm bảo Demo trên web (`app.py`) chạy giống hệt kết quả báo cáo (`eval.py`)?
- **Trả lời:**
  1. `app.py` dùng chung $100\%$ lõi `seg_core/` (`transforms`, `inference`, `postprocess`), không viết lại hàm resize/normalize riêng.
  2. Ảnh mẫu có GT (`is_sample=True`) bỏ qua bước xoay EXIF và thu nhỏ $1280\text{ px}$ dành cho ảnh người dùng tải lên.
  3. Chạy `scripts/parity_test.py` trên $20$ ảnh `dev` ($3.672.640$ pixels) với cấu hình `tta_cc_0.5`: cả **$5/5$ mô hình đạt $100{,}00\%$ Pixel Agreement**, sai khác Confusion Matrix bằng `0`, độ phủ dự đoán $19\text{--}20/21$ lớp.

### Câu 9: Hạn chế lớn nhất của hệ thống hiện tại và hướng phát triển nếu làm tiếp?
- **Trả lời:**
  - **Hạn chế:** (1) Một số model mới chạy $1\text{--}2$ seed do giới hạn $64{,}20$ giờ GPU; (2) Input $512\times 512$ + đầu ra $H/4$ làm yếu chi tiết siêu mảnh (`bicycle` $43{,}59\%$ IoU); (3) Lớp nội thất (`chair`, `sofa`, `diningtable`) dễ rò sang nền khi bị che khuất; (4) Tập lớp đóng $20$ vật thể (gặp laptop/thỏ sẽ nhầm sang `tv/monitor`/`cat`) và không tách từng cá thể (Semantic vs Instance).
  - **Hướng phát triển:** (1) Mở rộng sang **Panoptic / Open-Vocabulary Segmentation** (Mask2Former / Grounded-SAM); (2) Thêm **Boundary Loss / Lovász-Softmax** cải thiện biên & vật mảnh; (3) **Knowledge Distillation** từ `SegFormer-B2` ($81{,}21\%$) sang `SegFormer-B0` ($91{,}19$ FPS); (4) Xuất **ONNX / TensorRT INT8** cho thiết bị biên.
