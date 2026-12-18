# 04. Kết quả Thực nghiệm, Phân tích Lỗi, Demo ZeroGPU & Parity

## 1. Ablation Study trên `internal dev` (500 ảnh, SegFormer-B0 30 ep)

| Run ID | Thay đổi | Dev mIoU (Raw) | $\Delta$ vs. `s1` | Paired CI 95% (pp) | $\Delta$ vs. 3-seed | Gate D12 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ab_b0_base_s1/s2/s3` | Chuẩn (`ce_dice`, `full`, $512$) | $74{,}53 / 74{,}21 / 73{,}92\%$ | — | — | Mean $74{,}22\%$ (Range $0{,}62$ pp) | Chuẩn |
| `ab_b0_loss_ce` | Loss `ce` | $74{,}31\%$ | $-0{,}23$ pp | $[-1{,}16, +0{,}64]$ | $+0{,}09$ pp | Trượt |
| `ab_b0_loss_focal_dice` | Loss `focal_dice` | **$74{,}81\%$** | $+0{,}28$ pp | $[-0{,}28, +0{,}94]$ | $+0{,}59$ pp | Trượt (CI chứa 0 & $< 0{,}62$ pp) |
| `ab_b0_aug_basic` | Aug `basic` | $73{,}35\%$ | $-1{,}18$ pp | $[-2{,}84, +0{,}38]$ | $-0{,}87$ pp | Trượt |
| `ab_b0_res_384` | Size $384\times 384$ | $73{,}45\%$ | $-1{,}08$ pp | $[-2{,}33, +0{,}21]$ | $-0{,}77$ pp | Trượt |
| `ab_b0_res_256` | Size $256\times 256$ | $70{,}11\%$ | **$-4{,}43$ pp** | $[-6{,}06, -2{,}89]$ | $-4{,}11$ pp | Trượt |

**Kết luận Ablation:**
- **Độ phân giải đầu vào** ảnh hưởng mạnh nhất (hạ xuống $256$ làm đầu ra $H/4 = 64\times 64$ mất chi tiết biên, tụt $-4{,}43$ pp có ý nghĩa thống kê).
- **Augmentation `full`** (Scale + Crop + Photometric) giúp tăng $+1{,}18$ pp so với `basic`.
- Vì không có biến thể nào vượt cả 2 điều kiện của Gate D12, `bm_segformer_b2_best_recipe` được đánh **`skipped`**, giữ nguyên công thức chuẩn (`ce_dice`, `full`, $512$).

---

## 2. Tinh chỉnh hậu xử lý trên `internal dev` (`bm_segformer_b2_s1`)

| Cấu hình | Dev mIoU | `bird` IoU | `bottle` IoU | $\Delta$ mIoU vs. TTA | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `raw` | $82{,}81\%$ | $96{,}35\%$ | $78{,}31\%$ | $-0{,}483$ pp | — |
| `tta` (H-Flip) | $83{,}30\%$ | $96{,}51\%$ | $79{,}09\%$ | $0{,}000$ pp | Chuẩn đối chiếu |
| `tta_cc_0.05` .. `0.25` | $83{,}31\% \text{--} 83{,}33\%$ | $96{,}52\% \text{--} 96{,}54\%$ | $79{,}15\% \text{--} 79{,}28\%$ | $+0{,}009 \text{--} +0{,}031$ pp | Đạt bảo vệ |
| **`tta_cc_0.5`** | **$83{,}35\%$** | **$96{,}58\%$** | **$79{,}50\%$** | **$+0{,}049$ pp** | **ĐẠT & KHÓA** |

*(Nhờ gán lại lớp xác suất cao thứ 2 thay vì xóa về nền `0`, `bottle` không bị tụt mà còn tăng $+0{,}41$ pp so với `tta`).*

---

## 3. Benchmark chính thức trên `VOC val` (1.449 ảnh) & Tốc độ (`1× Tesla T4`)

| Mô hình | $n$ seed | Raw mIoU | Post mIoU (`tta_cc_0.5`) | CI 95% (Post) | mDice (Post) | Trimap Post ($w=5/10/15$) | FP16 FPS ($512^2$) | FP16 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net (R34)** | $2$ | $71{,}64\%$ | $72{,}59\%$ | $[70{,}20, 73{,}67]$ | $82{,}76\%$ | $62{,}19 / 66{,}24 / 68{,}45$ | $91{,}11$ | $193{,}3\text{ MB}$ |
| **DeepLabv3+ (R50)** | $2$ | $75{,}93\%$ | $76{,}81\%$ | $[74{,}64, 78{,}24]$ | $85{,}75\%$ | $64{,}80 / 69{,}06 / 71{,}40$ | $85{,}98$ | $191{,}8\text{ MB}$ |
| **SegFormer-B0** | $1$ | $73{,}75\%$ | $74{,}21\%$ | $[72{,}29, 75{,}95]$ | $84{,}06\%$ | $60{,}85 / 65{,}47 / 68{,}12$ | **$91{,}19$** | $198{,}7\text{ MB}$ |
| **SegFormer-B2** | $2$ | **$80{,}78\%$** | **$81{,}21\%$** | $[78{,}78, 81{,}89]$ | **$88{,}62\%$** | **$70{,}33 / 74{,}50 / 76{,}68$** | $32{,}88$ | $754{,}7\text{ MB}$ |
| *U-Net (MiT-B2) [Tách biến]* | $1$ | $80{,}08\%$ | $80{,}81\%$ | $[79{,}24, 82{,}38]$ | $88{,}28\%$ | $69{,}92 / 74{,}09 / 76{,}25$ | **$45{,}39$** | **$211{,}9\text{ MB}$** |

*(Lưu ý: Khi $n < 3$, `std = N/A`. Giá trị từng seed Post: U-Net R34 `71.93 / 73.26%`; DeepLabv3+ R50 `76.50 / 77.13%`; SegFormer-B2 `80.39 / 82.03%`).*

### 4 Phát hiện khoa học cốt lõi:
1. **Hierarchical Self-Attention vượt trội CNN:** `SegFormer-B2` vượt `DeepLabv3+ (R50)` **$+3{,}85$ pp** (Paired CI $95\%$: $[+2{,}06, +5{,}57]$ pp) và vượt `U-Net (R34)` **$+8{,}40$ pp** ($[+6{,}64, +10{,}34]$ pp). `SegFormer-B0` ($3{,}72\text{M}$ params) vượt `U-Net (R34)` ($24{,}44\text{M}$) **$+2{,}23$ pp** ($[+0{,}60, +3{,}95]$ pp) và chi phối hoàn toàn trên đường biên Pareto.
2. **Phát hiện tách biến Encoder vs. Decoder:** Trên cùng seed $42$, `U-Net (MiT-B2)` ($80{,}81\%$) so với `SegFormer-B2 (s1)` ($80{,}39\%$) chênh $+0{,}46$ pp nhưng Paired CI $95\%$ là $[-0{,}71, +1{,}62]$ pp (**chứa $0$, không khác biệt thống kê**); Trimap biên $w=5$ gần như tương đương ($69{,}92\%$ vs $70{,}33\%$). $\Rightarrow$ **Bước nhảy $\sim 81\%$ mIoU đến từ Encoder MiT-B2**, còn **Decoder quyết định tốc độ & VRAM** (U-Net decoder giảm $47{,}2\%$ GFLOPs và $3{,}56\times$ VRAM so với All-MLP $C_{\text{dec}}=768$).
3. **Hậu xử lý tổng quát hóa tốt:** `tta_cc_0.5` khóa từ `dev` cải thiện đồng nhất **$8/8$ run** trên `VOC val` ($+0{,}42$ đến $+1{,}15$ pp).
4. **Tốc độ hội tụ:** MiT-B2 đạt $> 71\%$ dev mIoU ngay epoch $1$ và $\sim 80\%$ ở epoch $5$, trong khi DeepLabv3+ R50 cần tới epoch $39$ mới đạt đỉnh $78{,}01\%$.

---

## 4. Phân tích lỗi & Top-6 ca thất bại

- **Lớp đạt IoU cao nhất (`> 90%`, SegFormer-B2 2-seed):** `cat` ($95{,}52\%$), `background` ($95{,}25\%$), `bus` ($94{,}62\%$), `bird` ($93{,}79\%$), `cow` ($93{,}32\%$), `dog` ($91{,}93\%$), `car` ($91{,}85\%$), `sheep` ($91{,}69\%$).
- **Lớp khó nhất (`< 65%`):** `bicycle` ($43{,}59\%$ — nan hoa mảnh hơn lưới $H/4$ và gán nhãn phần rỗng), `chair` ($50{,}26\%$), `sofa` ($52{,}73\%$), `diningtable` ($57{,}64\%$).
- **Ma trận nhầm lẫn $21\times 21$ (5 cặp lớn nhất ngoài đường chéo):**
  1. Bỏ sót đồ nội thất vào `background`: `diningtable -> bg` ($28{,}1\%$), `sofa -> bg` ($27{,}1\%$), `chair -> bg` ($17{,}3\%$) (do bị đồ vật, người ngồi che phủ hoặc cắt ở rìa ảnh).
  2. Nhầm lẫn liên lớp nội thất: `sofa -> chair` ($11{,}6\%$), `chair -> sofa` ($9{,}8\%$).
- **Top-6 ca thất bại nặng nhất (`10.05%` đến `20.75%` mIoU):** Xuất phát từ 3 nguyên nhân chính: (i) **vật thể ngoài 20 lớp VOC** (laptop bị đoán thành `tv/monitor`, thỏ bị đoán thành `cat`), (ii) **nền nhiễu cấu trúc** (xe đạp trước tường graffiti), và (iii) **che khuất nặng / thiếu sáng / góc hẹp**.

---

## 5. Demo Gradio `v3`, Release Bundle & Kiểm chứng 100% Pixel Parity

- **Gói phát hành sạch (`scripts/export_release_bundle.py` $\rightarrow$ `release_bundle/`):**
  - Tách riêng khỏi repo sync huấn luyện (không chứa `last.pt` hay lịch sử LFS). Chỉ chọn **`best.pt` thuần** của seed có `val Post mIoU` cao nhất cho $5$ model (`bm_segformer_b2_s2`: $82{,}03\%$, `bm_unet_mit_b2_s1`: $80{,}81\%$, `bm_deeplabv3p_r50_s2`: $77{,}13\%$, `bm_segformer_b0_s1`: $74{,}21\%$, `bm_unet_r34_s2`: $73{,}26\%$), kèm `configs/`, `seg_core/`, `benchmark.json`, `locked_postprocess.json`, $8$ ảnh mẫu.
- **Thiết kế Demo `app.py`:**
  - **Tách luồng ảnh:** Ảnh người dùng tải lên qua `preprocess_user_image` (xoay EXIF + resize cạnh dài $\le 1280\text{ px}$ tránh OOM tensor $21\times H\times W$); ảnh mẫu VOC (`is_sample=True`) đọc nguyên bản không xoay/resize để giữ parity.
  - **Thẻ 1:** Đơn mô hình + tách nền RGBA (mask cứng hoặc alpha mềm từ softmax) + mask trước/sau CC + bảng diện tích lớp + Error Map/IoU khi xem ảnh mẫu.
  - **Thẻ 2:** So sánh song song $3\text{--}5$ mô hình trong **đúng 1 lần gọi `@spaces.GPU(duration=30)`** + bảng đối chiếu + **Disagreement Map** (bản đồ bất đồng giữa 2 model).
  - Hỗ trợ **HF Spaces ZeroGPU** (`SPACES_ZERO_GPU=1`), chế độ **Offline** (`HF_HUB_OFFLINE=1`), và **Static Space** dự phòng (`static_space/index.html`).
- **Kiểm chứng Pixel Parity (`scripts/parity_test.py`):**
  - Chạy trên $20$ ảnh cố định từ `internal dev` (**$3.672.640$ pixels**, cấm chạy trên `val`), so khớp `seg_core.evaluate.run_eval` với `app.run_single_inference(..., is_sample=True)` dưới cấu hình `tta_cc_0.5`.
  - Kết quả: **5/5 mô hình đạt $100{,}00\%$ khớp từng pixel**, sai khác ma trận nhầm lẫn $= 0$, $\Delta\text{mIoU} = 0{,}00\text{ pp}$, độ phủ dự đoán $19\text{--}20/21$ lớp (loại trừ parity tầm thường).
