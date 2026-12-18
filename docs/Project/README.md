# Tài liệu Chuẩn bị Thuyết trình Bảo vệ Đồ án

Bộ tài liệu tóm tắt cô đọng toàn bộ kiến trúc, thuật toán, dữ liệu, kết quả thực nghiệm và kịch bản hỏi đáp của dự án **Semantic Segmentation trên PASCAL VOC 2012 + SBD**, tổng hợp từ `plan.md`, `report/main.tex` và mã nguồn `seg_core/`.

## Danh mục tài liệu

| File | Nội dung chính | Mục đích khi bảo vệ |
| :--- | :--- | :--- |
| [00_Overview_Pipeline.md](./00_Overview_Pipeline.md) | Sơ đồ Pipeline End-to-End, bản đồ codebase (`seg_core/`, `scripts/`, `runs.json` vs `state.json`), tổng hợp 19 runs ($16$ `done`, $3$ `skipped`). | Nắm bức tranh tổng thể và luồng chạy hệ thống. |
| [01_Dataset_and_AntiLeakage.md](./01_Dataset_and_AntiLeakage.md) | Cấu trúc PASCAL VOC 2012 + SBD ($21$ lớp + nhãn biên `255`), quy trình tách 4 tập chống rò rỉ, thuật toán tách phân tầng `internal dev` ($500$ ảnh) và kiểm toán $964$ ảnh. | Giải thích cách xử lý dữ liệu sạch, không rò rỉ `VOC val`. |
| [02_Models_and_Architectures.md](./02_Models_and_Architectures.md) | Cấu trúc 5 mô hình (`U-Net R34`, `DeepLabv3+ R50`, `SegFormer-B0/B2`, `U-Net MiT-B2`), cơ chế MiT & All-MLP, nhánh tách biến Encoder/Decoder và nạp pretrained offline D9. | Trình bày lý thuyết mô hình & giải thích nghịch lý VRAM/GFLOPs. |
| [03_Algorithms_Training_Inference.md](./03_Algorithms_Training_Inference.md) | Chi tiết thuật toán Transform (`PadMeta`, sentinel `121×199`), Loss FP16 (`CE+0.5*Dice`), Training (`LambdaLR`, NaN rollback, `SeedSequence`), TTA + CC filter, Metrics (Trimap, Paired Bootstrap, Gate D12). | Trả lời sâu về kỹ thuật cài đặt & thuật toán xử lý ảnh. |
| [04_Results_and_Demo_Parity.md](./04_Results_and_Demo_Parity.md) | Bảng số liệu Ablation B0, Tune hậu xử lý (`tta_cc_0.5`), Benchmark `VOC val` + tốc độ Tesla T4, phân tích lỗi & Top-6 ca thất bại, kiến trúc Demo ZeroGPU & 100% Pixel Parity. | Trình bày kết quả, phân tích định lượng/định tính & Demo. |
| [05_Defense_QA_Cheatsheet.md](./05_Defense_QA_Cheatsheet.md) | 9 câu hỏi phản biện sắc bén nhất kèm câu trả lời chuẩn xác theo số liệu thực tế. | Ôn tập trước giờ bảo vệ với Hội đồng. |

---

## Gợi ý khung sườn Slide thuyết trình (8–10 phút)

1. **Slide 1 — Đặt vấn đề & Mục tiêu:** Định vị Semantic Segmentation ($21$ lớp VOC), lý do chọn đối chứng CNN (`U-Net R34`, `DeepLabv3+ R50`) vs. Transformer (`SegFormer-B0/B2`) + nhánh tách biến `U-Net (MiT-B2)`.
2. **Slide 2 — Dữ liệu & Chống rò rỉ:** Quy trình `trainaug (10.582)` $\rightarrow$ `train_final (10.082)` + `internal dev (500, phân tầng có 255)` + `VOC val (1.449, khóa 1 lượt D8)`; vai trò nhãn `255`.
3. **Slide 3 — Pipeline & Kiến trúc mô hình:** Pipeline `seg_core/` thống nhất; cơ chế `MiT` (Overlapped Patch, Efficient Self-Attention, Mix-FFN không PE) vs `ASPP` vs `U-Net Skip`; nhánh tách biến `U-Net (MiT-B2)`.
4. **Slide 4 — Thuật toán huấn luyện & Hậu xử lý:** `CE + 0.5*Dice`, `AdamW` differential LR (`10x`), `LambdaLR`, NaN rollback + `SeedSequence`, H-Flip TTA + `CC filter (0.5%)` gán lớp cao thứ 2.
5. **Slide 5 — Ablation B0 & Gate D12:** Độ phân giải $512 \rightarrow 256$ tụt $-4{,}43$ pp; Aug `full` tăng $+1{,}18$ pp; kỷ luật `skipped` 3 run (`best_recipe` & `ft2_*`).
6. **Slide 6 — Kết quả Benchmark `VOC val` & Pareto:** `SegFormer-B2` đạt **$81{,}21\%$** Post mIoU (Trimap $w=5$: $70{,}33\%$); `U-Net (MiT-B2)` đạt **$80{,}81\%$** nhưng nhẹ hơn $3{,}56\times$ VRAM và nhanh hơn $+38{,}1\%$ FPS; `SegFormer-B0` đạt **$91{,}19$ FPS** với $3{,}72\text{M}$ params.
7. **Slide 7 — Phân tích lỗi & Demo ZeroGPU + Parity:** Ma trận nhầm lẫn (nội thất rò sang nền, `bicycle` nan hoa mảnh) + Top-6 ca thất bại; Demo 2 thẻ HF ZeroGPU đạt **$100{,}0\%$ Pixel Parity** ($3{,}67\text{M}$ pixels).
8. **Slide 8 — Kết luận & Hướng phát triển:** Tóm tắt 4 đóng góp chính, hạn chế trung thực ($n$ seed, tập lớp đóng) và hướng mở rộng (Panoptic/Open-vocab, Knowledge Distillation, TensorRT).
