# 02. Giải phẫu Thuật toán 5 Mô hình & Sơ đồ Kiến trúc (Chuẩn bị Bảo vệ)

Tài liệu này mô tả chi tiết thuật toán, luồng tensor (tại kích thước chuẩn $512 \times 512$, $21$ lớp PASCAL VOC), phân tích toán học và sơ đồ Mermaid cho cả $5$ kiến trúc được cài đặt thống nhất trong [`seg_core/models.py`](file:///d:/CODE/CV/seg_core/models.py) và [`configs/models.yaml`](file:///d:/CODE/CV/configs/models.yaml).

---

## 1. Bảng tổng quan đối chứng $5$ kiến trúc

Toàn bộ số lượng tham số chi tiết dưới đây được trích trực tiếp từ mô hình khởi tạo bởi `build_model()`, kết hợp với số liệu đo phần cứng trên $1\times$ NVIDIA Tesla T4 ([`artifacts/speed_benchmark.json`](file:///d:/CODE/CV/artifacts/speed_benchmark.json)) và kết quả chính thức trên `VOC val` $1.449$ ảnh ([`artifacts/benchmark.json`](file:///d:/CODE/CV/artifacts/benchmark.json)).

| Mô hình | Họ kiến trúc | Encoder (Params) | Decoder + Head (Params) | Tổng Params | GFLOPs (`512²`) | FP16 FPS | FP16 VRAM | VOC val Post mIoU | Trimap $w=5$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unet_r34`** | CNN Encoder-Decoder | ResNet-34 (`21,28M`) | U-Net Skip (`3,15M`) | `24,44M` | `64,02` | `91,11` | `193,3 MB` | `72,59%` | `62,19%` |
| **`deeplabv3plus_r50`** | CNN Atrous + Pyramid | ResNet-50 $\text{OS}=16$ (`23,51M`) | ASPP + $1/4$ Conv (`3,17M`) | `26,68M` | `73,29` | `85,98` | `191,8 MB` | `76,81%` | `64,80%` |
| **`segformer_b0`** | Hierarchical ViT | MiT-B0 (`3,32M`) | All-MLP $C_{\text{dec}}=256$ (`0,40M`) | `3,72M` | `15,69` | **`91,19`** | `198,7 MB` | `74,21%` | `60,85%` |
| **`segformer_b2`** | Hierarchical ViT | MiT-B2 (`24,20M`) | All-MLP $C_{\text{dec}}=768$ (`3,17M`) | `27,36M` | `121,43` | `32,88` | `754,7 MB` | **`81,21%`** | **`70,33%`** |
| **`unet_mit_b2`** | **Hybrid (Tách biến)** | **MiT-B2 (`24,20M`)** | **U-Net Skip (`3,28M`)** | `27,48M` | **`64,10`** | **`45,39`** | **`211,9 MB`** | `80,81%` | `69,92%` |

*(Ghi chú: GFLOPs đo bằng `torch.utils.flop_counter.FlopCounterMode`, bằng $\approx 2\times$ GMACs theo quy ước báo cáo các bài báo gốc).*

### Sơ đồ định vị $5$ mô hình & Logic thiết kế thực nghiệm

```mermaid
flowchart TB
    IMG["Ảnh đầu vào<br/>(B, 3, 512, 512)"] --> ENC_CNN["Nhóm Encoder CNN"]
    IMG --> ENC_VIT["Nhóm Encoder Transformer phân cấp"]

    subgraph CNN_FAM["1. Họ CNN (Cục bộ -> Đa tỷ lệ)"]
        ENC_CNN --> R34["ResNet-34<br/>Stride 32 (16x16)"]
        ENC_CNN --> R50["ResNet-50 OS=16<br/>Atrous Stage 4 (32x32)"]
        R34 --> DEC_UNET1["U-Net Decoder<br/>Skip 1/16 -> 1/2, xuất H"]
        R50 --> DEC_ASPP["ASPP (1, 12, 24, 36 + Pool)<br/>+ Low-level 1/4, xuất H/4"]
        DEC_UNET1 --> M1["U-Net (R34)<br/>72,59% mIoU | 91,11 FPS"]
        DEC_ASPP --> M2["DeepLabv3+ (R50)<br/>76,81% mIoU | 85,98 FPS"]
    end

    subgraph VIT_FAM["2. Họ Transformer & Nhánh tách biến"]
        ENC_VIT --> MIT0["MiT-B0<br/>3,32M params"]
        ENC_VIT --> MIT2["MiT-B2<br/>24,20M params (Dùng chung)"]
        MIT0 --> DEC_MLP0["All-MLP (C=256)<br/>xuất H/4"]
        MIT2 --> DEC_MLP2["All-MLP (C=768)<br/>xuất H/4"]
        MIT2 --> DEC_UNET2["U-Net Skip Decoder<br/>xuất H (Tách biến)"]
        DEC_MLP0 --> M3["SegFormer-B0<br/>74,21% mIoU | 91,19 FPS"]
        DEC_MLP2 --> M4["SegFormer-B2<br/>81,21% mIoU | 32,88 FPS | 754,7 MB"]
        DEC_UNET2 --> M5["U-Net (MiT-B2)<br/>80,81% mIoU | 45,39 FPS | 211,9 MB"]
    end

    M2 -.->|"Đối chứng CNN vs ViT (~27M params)"| M4
    M4 -.->|"Tách biến: Giữ MiT-B2, chỉ đổi Decoder"| M5
```

---

## 2. Mô hình 1: `unet_r34` — U-Net (ResNet-34)

### 2.1. Ý tưởng thuật toán & Vai trò trong đồ án
- **Cơ chế cốt lõi:** Kiến trúc chữ U đối xứng gồm nhánh thu hẹp (*Encoder* trích xuất ngữ cảnh trừu tượng theo tháp giảm phân giải) và nhánh mở rộng (*Decoder* khôi phục độ phân giải từng nấc $2\times$). Điểm đặc trưng nhất là **Skip Concatenation**: nối trực tiếp bản đồ đặc trưng độ phân giải cao từ Encoder sang tầng Decoder tương ứng, giúp khôi phục lại tọa độ biên vật thể vốn bị làm mờ qua các lớp pooling/stride.
- **Vai trò đối chứng:** Đại diện cho **Baseline CNN kinh điển** có độ phân giải đầu ra đầy đủ $H \times W$ ($512 \times 512$), giúp kiểm chứng xem chỉ giữ đường biên bằng skip connection có đủ hay không khi thiếu ngữ cảnh tầm xa.

### 2.2. Giải phẫu luồng dữ liệu ($1 \times 3 \times 512 \times 512$, `smp.Unet`)
1. **Encoder (`resnet34`, `21.284.672` params):**
   Gồm khối Stem (`Conv 7×7, stride=2` $\to$ `MaxPool 3×3, stride=2`) và $4$ stage Residual dùng `BasicBlock` (mỗi block là 2 tầng `Conv 3×3 + BN + ReLU` kèm đường cộng tắt $y = \mathcal{F}(x) + x$ chống suy giảm gradient), với số block `[3, 4, 6, 3]`:
   - $F_1$ (`1/2`): `(1, 64, 256, 256)` — sau `Conv 7×7 s2`
   - $F_2$ (`1/4`): `(1, 64, 128, 128)` — Stage 1 (`3` blocks)
   - $F_3$ (`1/8`): `(1, 128, 64, 64)` — Stage 2 (`4` blocks)
   - $F_4$ (`1/16`): `(1, 256, 32, 32)` — Stage 3 (`6` blocks)
   - $F_5$ (`1/32`): `(1, 512, 16, 16)` — Stage 4 (`3` blocks, Bottleneck)
2. **Decoder (`UnetDecoder`, `3.151.552` params):**
   Gồm $5$ `UnetDecoderBlock`; mỗi block thực hiện `Bilinear Upsample 2×` nhánh dưới $\to$ `Concat` theo kênh với skip cùng cấp $\to$ `2 × (Conv 3×3 + BN + ReLU)`:
   - **Block 0 (`16² → 32²`):** Upsample $F_5$ (`512`) + Skip $F_4$ (`256`) $\Rightarrow$ `768` kênh $\to$ `256` kênh.
   - **Block 1 (`32² → 64²`):** Upsample (`256`) + Skip $F_3$ (`128`) $\Rightarrow$ `384` kênh $\to$ `128` kênh.
   - **Block 2 (`64² → 128²`):** Upsample (`128`) + Skip $F_2$ (`64`) $\Rightarrow$ `192` kênh $\to$ `64` kênh.
   - **Block 3 (`128² → 256²`):** Upsample (`64`) + Skip $F_1$ (`64`) $\Rightarrow$ `128` kênh $\to$ `32` kênh.
   - **Block 4 (`256² → 512²`):** Upsample (`32`), không nối ảnh gốc $F_0$ (`3` kênh) $\Rightarrow$ `32` kênh $\to$ `16` kênh.
3. **Segmentation Head (`3.045` params):**
   - `Conv2d(16 → 21, kernel_size=3, padding=1)` $\to$ xuất trực tiếp logits `(1, 21, 512, 512)`.

### 2.3. Sơ đồ kiến trúc Mermaid (`unet_r34`)

```mermaid
flowchart LR
    IN["Input RGB<br/>(3, 512, 512)"] --> S1["Stem Conv 7x7 s2<br/>F1: (64, 256, 256)"]
    S1 --> S2["MaxPool + ResStage 1 (x3)<br/>F2: (64, 128, 128)"]
    S2 --> S3["ResStage 2 (x4)<br/>F3: (128, 64, 64)"]
    S3 --> S4["ResStage 3 (x6)<br/>F4: (256, 32, 32)"]
    S4 --> S5["ResStage 4 (x3)<br/>F5: (512, 16, 16)"]

    S5 -->|"Upsample 2x (512)"| D0["Block 0: 768->256<br/>(2x Conv 3x3 + BN + ReLU)<br/>(256, 32, 32)"]
    S4 -. "Skip F4 (256)" .-> D0

    D0 -->|"Upsample 2x (256)"| D1["Block 1: 384->128<br/>(2x Conv 3x3 + BN + ReLU)<br/>(128, 64, 64)"]
    S3 -. "Skip F3 (128)" .-> D1

    D1 -->|"Upsample 2x (128)"| D2["Block 2: 192->64<br/>(2x Conv 3x3 + BN + ReLU)<br/>(64, 128, 128)"]
    S2 -. "Skip F2 (64)" .-> D2

    D2 -->|"Upsample 2x (64)"| D3["Block 3: 128->32<br/>(2x Conv 3x3 + BN + ReLU)<br/>(32, 256, 256)"]
    S1 -. "Skip F1 (64)" .-> D3

    D3 -->|"Upsample 2x (32)"| D4["Block 4: 32->16<br/>(Không nối ảnh gốc)<br/>(16, 512, 512)"]
    D4 --> HEAD["Conv 3x3 (16->21)<br/>Logits (21, 512, 512)"]
```

### 2.4. Điểm nhấn khi trình bày bảo vệ
- **Ưu điểm:** Kiến trúc đơn giản, FP16 chạy cực nhanh (`91,11 FPS`, `193,3 MB` VRAM).
- **Nhược điểm thực nghiệm:** Do nhân tích chập $3 \times 3$ có **trường tiếp nhận hiệu dụng (ERF) cục bộ**, U-Net R34 đạt thấp nhất (`72,59%` Post mIoU), thường bị đứt gãy trên vật thể rộng hoặc bị che khuất (`diningtable`, `sofa`) và thua kém toàn diện `SegFormer-B0` dù nặng hơn $6{,}6\times$ về tham số (`24,44M` vs `3,72M`).

---

## 3. Mô hình 2: `deeplabv3plus_r50` — DeepLabv3+ (ResNet-50, $\text{OS}=16$)

### 3.1. Ý tưởng thuật toán & Vai trò trong đồ án
- **Hai bài toán mà CNN thường gặp phải khi phân vùng:**
  1. Nếu giảm mẫu xuống $1/32$ ($16 \times 16$), chi tiết vị trí các vật thể nhỏ bị mất không phục hồi được.
  2. Vật thể trên ảnh có tỷ lệ co giãn rất lớn (từ cái chai nhỏ tới xe buýt chiếm nửa ảnh), nhân $3\times 3$ thông thường không bao quát được ngữ cảnh đa tỷ lệ.
- **Ba cơ chế toán học giải quyết của DeepLabv3+:**
  1. **Atrous (Dilated) Convolution trong Backbone ($\text{OS}=16$):** Thay phép trượt stride $2$ ở Stage 4 của ResNet-50 bằng tích chập giãn nở với độ giãn $r$:
     $$y[i] = \sum_{k} x[i + r \cdot k]\, w[k]$$
     Giúp giữ độ phân giải feature map sâu nhất ở **$1/16$ ($32 \times 32$)** thay vì $1/32$, đồng thời vẫn mở rộng trường tiếp nhận mà không tăng số tham số.
  2. **ASPP (*Atrous Spatial Pyramid Pooling*):** Chạy song song nhiều nhánh tích chập có tỷ lệ giãn nở khác nhau để bắt đồng thời ngữ cảnh hẹp, vừa, rộng và toàn ảnh (`Global Average Pooling`).
  3. **Depthwise Separable Convolution:** Tách `Conv 3×3` tiêu chuẩn thành **Depthwise Conv $3\times 3$** (`groups = C_in`, lọc không gian độc lập từng kênh) + **Pointwise Conv $1\times 1$** (trộn thông tin giữa các kênh), giúp giảm mạnh FLOPs ở các nhánh dilation lớn và trong Decoder.
- **Vai trò đối chứng:** Đại diện **CNN mạnh nhất**, có số tham số (`26,68M`) ngang bằng trực tiếp với `SegFormer-B2` (`27,36M`).

### 3.2. Giải phẫu luồng dữ liệu thực tế (`smp.DeepLabV3Plus`, `26.682.725` params)
1. **Encoder (`resnet50`, `output_stride=16`, `23.508.032` params):**
   Dùng `Bottleneck` (`Conv 1×1 → Conv 3×3 → Conv 1×1`):
   - $F_1$ (`1/2`): `(1, 64, 256, 256)`
   - $F_2$ (`1/4`): `(1, 256, 128, 128)` — **được chọn làm Low-level feature** đưa thẳng vào Decoder.
   - $F_3$ (`1/8`): `(1, 512, 64, 64)`
   - $F_4$ (`1/16`): `(1, 1024, 32, 32)`
   - $F_5$ (`1/16`): `(1, 2048, 32, 32)` — Stage 4 dùng Atrous Conv nên **không giảm xuống $16\times 16$**.
2. **Decoder (`DeepLabV3PlusDecoder`, `3.169.296` params):**
   - **Khối ASPP** xử lý $F_5$ `(2048, 32, 32)` qua $5$ nhánh song song (mỗi nhánh xuất `256` kênh + `BN + ReLU`):
     - Nhánh 0: `Conv 1×1` ($2048 \to 256$).
     - Nhánh 1: `ASPPSeparableConv` ($3\times 3$, `dilation=12, pad=12`) $\to 256$.
     - Nhánh 2: `ASPPSeparableConv` ($3\times 3$, `dilation=24, pad=24`) $\to 256$.
     - Nhánh 3: `ASPPSeparableConv` ($3\times 3$, `dilation=36, pad=36`) $\to 256$.
     - Nhánh 4 (`ASPPPooling`): `AdaptiveAvgPool2d(1×1)` $\to$ `Conv 1×1 (2048 → 256)` $\to$ `Bilinear Upsample` về `(256, 32, 32)`.
     *(Lưu ý chi tiết cài đặt để trả lời Hội đồng: bài báo DeepLabv3+ gốc dùng bộ dilation `(6, 12, 18)` cho $\text{OS}=16$, còn `smp 0.6.0` cài đặt mặc định `(12, 24, 36)` dùng SeparableConv nhằm bao phủ ảnh $512^2$ rộng hơn).*
   - **Nén & Tinh chỉnh ASPP:** Nối $5$ nhánh (`1280` kênh) $\to$ `Conv 1×1 (1280 → 256) + BN + ReLU + Dropout(0.5)` $\to$ `SeparableConv 3×3 (256 → 256) + BN + ReLU` $\to$ `Bilinear Upsample 4×` lên **`(256, 128, 128)`**.
   - **Hợp nhất Low-level $1/4$:** $F_2$ `(256, 128, 128)` qua `block1` (`Conv 1×1: 256 → 48 + BN + ReLU`) để giảm số kênh tầng nông tránh lấn át ngữ nghĩa sâu $\to$ nối `256 + 48 = 304` kênh $\to$ qua `block2` (`SeparableConv 3×3: 304 → 256 + BN + ReLU`) cho `(256, 128, 128)`.
3. **Segmentation Head (`5.397` params):**
   - `Conv2d(256 → 21, kernel_size=1)` tại $128\times 128$ $\to$ `Bilinear Upsample 4×` về `(1, 21, 512, 512)`.

### 3.3. Sơ đồ kiến trúc Mermaid (`deeplabv3plus_r50`)

```mermaid
flowchart TB
    IN["Input RGB<br/>(3, 512, 512)"] --> R_LOW["ResNet-50 Stage 1<br/>F2 Low-level: (256, 128, 128)"]
    R_LOW --> R_MID["Stage 2-3 (Stride 2)<br/>F4: (1024, 32, 32)"]
    R_MID --> R_DEEP["Stage 4 (Atrous OS=16)<br/>F5: (2048, 32, 32)"]

    subgraph ASPP["Khối ASPP tại 32x32 (5 nhánh song song)"]
        B0["Conv 1x1<br/>2048 -> 256"]
        B1["SepConv 3x3, r=12<br/>2048 -> 256"]
        B2["SepConv 3x3, r=24<br/>2048 -> 256"]
        B3["SepConv 3x3, r=36<br/>2048 -> 256"]
        B4["Global AvgPool -> Conv 1x1<br/>-> Upsample (256, 32, 32)"]
    end

    R_DEEP --> B0 & B1 & B2 & B3 & B4
    B0 & B1 & B2 & B3 & B4 --> CAT_ASPP["Concat 5 nhánh (1280, 32, 32)<br/>-> Conv 1x1 (256) + Dropout(0.5)<br/>-> SepConv 3x3 (256)"]
    CAT_ASPP -->|"Bilinear Upsample 4x"| UP4["Ngữ cảnh sâu<br/>(256, 128, 128)"]

    R_LOW -->|"block1: Conv 1x1 + BN + ReLU"| LOW48["Đặc trưng nông<br/>(48, 128, 128)"]

    UP4 & LOW48 --> FUSE["Concat (304, 128, 128)<br/>-> block2: SepConv 3x3 (304 -> 256)"]
    FUSE --> HEAD["Conv 1x1 (256 -> 21)<br/>-> Upsample 4x -> (21, 512, 512)"]
```

### 3.4. Điểm nhấn khi trình bày bảo vệ
- **Ưu điểm:** `76,81%` Post mIoU (cao nhất họ CNN), tốc độ `85,98 FPS` với `191,8 MB` VRAM; khớp tốt chuẩn tham chiếu cộng đồng (`VainF` ~77,2%) dù tập train ít hơn `500` ảnh (do tách `internal dev`).
- **Hạn chế:** Hội tụ rất chậm (cần tới epoch $39$ mới đạt đỉnh `dev`), và phép lấy mẫu dilated dạng lưới thưa kém linh hoạt hơn Self-Attention trong việc liên kết ngữ cảnh dài giữa đầu–thân vật thể (như `cow` thua `SegFormer-B2` $-11{,}4$ pp và `horse` thua $-10{,}4$ pp trên seed 42).

---

## 4. Mô hình 3 & 4: `segformer_b0` & `segformer_b2` — SegFormer (MiT + All-MLP)

### 4.1. Cấu hình cố định của hai biến thể
Cài đặt từ [`configs/segformer_b0/config.json`](file:///d:/CODE/CV/configs/segformer_b0/config.json) và [`configs/segformer_b2/config.json`](file:///d:/CODE/CV/configs/segformer_b2/config.json):

| Tham số | SegFormer-B0 | SegFormer-B2 | Ý nghĩa kỹ thuật |
| :--- | :---: | :---: | :--- |
| `hidden_sizes` ($C_1..C_4$) | `[32, 64, 160, 256]` | `[64, 128, 320, 512]` | Số kênh đặc trưng qua $4$ stage ($1/4 \to 1/32$) |
| `depths` (số `SegformerLayer`) | `[2, 2, 2, 2]` (8 blocks) | `[3, 4, 6, 3]` (16 blocks) | Độ sâu mạng Transformer mỗi stage |
| `num_attention_heads` | `[1, 2, 5, 8]` | `[1, 2, 5, 8]` | Chiều mỗi head cố định: $32$ (B0) hoặc $64$ (B2) |
| `sr_ratios` ($R_1..R_4$) | `[8, 4, 2, 1]` | `[8, 4, 2, 1]` | Hệ số nén chiều không gian của $K, V$ |
| `patch_sizes` / `strides` | `[7, 3, 3, 3]` / `[4, 2, 2, 2]` | `[7, 3, 3, 3]` / `[4, 2, 2, 2]` | Tích chập chồng lấp ($K > S$) tạo token |
| `mlp_ratios` | `[4, 4, 4, 4]` | `[4, 4, 4, 4]` | Hệ số mở rộng trong Mix-FFN |
| `decoder_hidden_size` ($C_{\text{dec}}$) | **`256`** | **`768`** | Chiều chiếu chung trong All-MLP Decoder |
| **Params Encoder / Decoder** | `3,32M / 0,40M` | `24,20M / 3,17M` | Tổng `3,72M` (B0) vs `27,36M` (B2) |

### 4.2. Ba cải tiến thuật toán cốt lõi của Encoder Mix Transformer (MiT)

1. **Overlapped Patch Merging (`SegformerOverlapPatchEmbeddings`):**
   - Khác với ViT/Swin cắt ảnh thành các ô vuông rời nhau (dễ làm đứt mạch biên tại ranh giới patch), MiT dùng `Conv2d` với $K > S$ kèm padding $P = \lfloor K/2 \rfloor$ rồi chuẩn hóa `LayerNorm`:
     - Stage 1: `Conv 7×7, stride=4, pad=3` $\to$ $(H/4 \times W/4) = 128\times 128$ ($N_1 = 16.384$ tokens).
     - Stage 2–4: `Conv 3×3, stride=2, pad=1` $\to$ $64^2$ ($N_2=4.096$), $32^2$ ($N_3=1.024$), $16^2$ ($N_4=256$).
   - Sự chồng lấp vùng tiếp nhận giữ nguyên tính liên tục không gian cục bộ trước khi đưa vào Self-Attention.

2. **Efficient Self-Attention (`SegformerAttention` + `SegformerSequenceReduction`):**
   - Trong Self-Attention chuẩn:
     $$\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_{\text{head}}}}\right) V$$
     Nếu ở Stage 1 ($N_1 = 16.384$ tokens) mà tính trực tiếp $QK^\top$, ma trận chú ý có kích thước $16.384 \times 16.384 \approx 2{,}68 \times 10^8$ phần tử mỗi head, làm tràn bộ nhớ.
   - **Giải pháp Sequence Reduction:** Giữ nguyên $Q \in \mathbb{R}^{N_i \times C_i}$, còn tensor đầu vào của $K, V$ được đưa qua `Conv2d(C_i, C_i, kernel_size=R_i, stride=R_i)` + `LayerNorm` (khi $R_i > 1$) để gộp không gian $R_i \times R_i$ ô thành $1$ token, giảm số token của $K, V$ từ $N_i$ xuống **$N_i / R_i^2$**:
     - Stage 1 ($128^2, R_1=8$): $K, V$ thu gọn về $16\times 16 = \mathbf{256}$ tokens (giảm $64\times$).
     - Stage 2 ($64^2, R_2=4$): $K, V$ thu gọn về $16\times 16 = \mathbf{256}$ tokens (giảm $16\times$).
     - Stage 3 ($32^2, R_3=2$): $K, V$ thu gọn về $16\times 16 = \mathbf{256}$ tokens (giảm $4\times$).
     - Stage 4 ($16^2, R_4=1$): Không nén, giữ nguyên $\mathbf{256}$ tokens.
   - Độ phức tạp giảm từ $O(N^2)$ xuống $O(N^2 / R_i^2)$ — tầng nông vẫn giữ trường tiếp nhận toàn cục trong chi phí nhẹ!

3. **Mix-FFN — Cơ chế loại bỏ Positional Encoding (`SegformerMixMLP`):**
   - Thay vì cộng mã vị trí (PE) cố định theo kích thước ảnh (vốn phải nội suy và dễ gây tụt điểm khi ảnh lúc test có kích thước khác lúc train), MiT chèn một lớp **Depthwise Convolution $3\times 3$** (`groups = 4*C_i, padding=1`) vào giữa hai lớp MLP:
     $$\mathbf{x}_{\text{out}} = \text{Linear}_2\!\Big(\text{GELU}\big(\text{DWConv}_{3\times 3}(\text{Linear}_1(\mathbf{x}_{\text{in}}))\big)\Big) + \mathbf{x}_{\text{in}}$$
   - **Vì sao thay thế được PE?** `padding=1` của `DWConv 3×3` rò rỉ thông tin khoảng cách từ đường viền ảnh vào sâu bên trong (*zero-padding boundary leakage*), giúp Transformer tự nhận biết vị trí không gian tương đối một cách **bất biến theo kích thước ảnh đầu vào** (hoạt động mượt ở $256, 384, 512$ hoặc kích thước bất kỳ).

### 4.3. Thuật toán All-MLP Decoder (`SegformerDecodeHead`)
Nhờ tầng sâu của MiT đã có trường tiếp nhận toàn cục, SegFormer không cần bộ giải mã phức tạp như ASPP hay U-Net Skip Conv mà chỉ dùng $4$ bước tuyến tính:
1. **Linear Projection:** $4$ module `SegformerMLP` (`Linear: C_i → C_dec`) chiếu đặc trưng từ $4$ stage về cùng số kênh (`256` ở B0, `768` ở B2).
2. **Unified Upsampling:** Nội suy bilinear cả $4$ tensor về cùng độ phân giải **$H/4 \times W/4 = 128 \times 128$**.
3. **Concat & Linear Fuse:** Ghép $4$ nhánh theo chiều kênh thành $(B, 4 C_{\text{dec}}, 128, 128)$ (`1.024` kênh ở B0; **`3.072` kênh** ở B2) $\to$ `Conv 1×1 (4*C_dec → C_dec)` + `BatchNorm2d` + `ReLU` + `Dropout(0.1)`.
4. **Classifier:** `Conv 1×1 (C_dec → 21)` xuất logits ở độ phân giải $1/4$: `(B, 21, 128, 128)`. (Khi tính Loss và Inference, `seg_core` nội suy bilinear `align_corners=False` về kích thước đích).

### 4.4. Sơ đồ kiến trúc Mermaid (`segformer_b0` & `segformer_b2`)

#### (a) Luồng tổng thể 4 Stage MiT + All-MLP Decoder
```mermaid
flowchart TB
    IN["Input RGB<br/>(3, 512, 512)"] --> ST1["Stage 1: Patch 7x7 s4<br/>MiT x2 (B0) / x3 (B2), R=8<br/>F1: (32|64, 128, 128)"]
    ST1 --> ST2["Stage 2: Patch 3x3 s2<br/>MiT x2 (B0) / x4 (B2), R=4<br/>F2: (64|128, 64, 64)"]
    ST2 --> ST3["Stage 3: Patch 3x3 s2<br/>MiT x2 (B0) / x6 (B2), R=2<br/>F3: (160|320, 32, 32)"]
    ST3 --> ST4["Stage 4: Patch 3x3 s2<br/>MiT x2 (B0) / x3 (B2), R=1<br/>F4: (256|512, 16, 16)"]

    ST1 -->|"MLP Linear -> C_dec"| P1["(C_dec, 128, 128)"]
    ST2 -->|"MLP Linear -> C_dec<br/>Upsample 2x"| P2["(C_dec, 128, 128)"]
    ST3 -->|"MLP Linear -> C_dec<br/>Upsample 4x"| P3["(C_dec, 128, 128)"]
    ST4 -->|"MLP Linear -> C_dec<br/>Upsample 8x"| P4["(C_dec, 128, 128)"]

    P1 & P2 & P3 & P4 --> FUSE["Concat: (4*C_dec, 128, 128)<br/>[B0: 1024 | B2: 3072 kênh]<br/>-> Conv 1x1 (C_dec) + BN + ReLU + Drop"]
    FUSE --> CLS["Classifier Conv 1x1 (C_dec -> 21)<br/>Logits (21, 128, 128)"]
    CLS -->|"Bilinear Upsample<br/>(trong Loss / Inference)"| OUT["Logits chuẩn hóa<br/>(21, 512, 512) -> (21, H_orig, W_orig)"]
```

#### (b) Giải phẫu bên trong 1 khối `SegformerLayer` (MiT Block)
```mermaid
flowchart LR
    X["Token Feature X<br/>(N, C_i)"] --> LN1["LayerNorm"]
    LN1 --> Q["q_proj<br/>Q: (N, C_i)"]
    LN1 -->|"Reshape 2D"| SR["Sequence Reduction<br/>Conv RxR stride R + LN<br/>(Khi R>1 -> N/R² tokens)"]
    SR --> KV["k_proj, v_proj<br/>K, V: (N/R², C_i)"]
    Q & KV --> ATT["Multi-Head Attention<br/>Softmax(QK^T / sqrt(d)) V<br/>-> o_proj + DropPath"]
    X -.->|"Residual Add"| ADD1(("+"))
    ATT --> ADD1

    ADD1 --> LN2["LayerNorm"]
    LN2 --> FC1["Linear (C_i -> 4*C_i)"]
    FC1 --> DW["DWConv 3x3 (pad=1)<br/>Thay Positional Encoding"]
    DW --> GELU["GELU -> Linear (4*C_i -> C_i)<br/>+ DropPath"]
    ADD1 -.->|"Residual Add"| ADD2(("+"))
    GELU --> ADD2
    ADD2 --> Y["Output Block<br/>(N, C_i)"]
```

### 4.5. Điểm nhấn khi trình bày bảo vệ
- **SegFormer-B0 (`3,72M`):** Đứng trên đỉnh đường biên Pareto cho thiết bị biên (`91,19 FPS`, `74,21%` mIoU), vượt hẳn `U-Net R34` ($+2{,}23$ pp, CI 95% $[+0{,}60, +3{,}95]$) dù nhẹ hơn gần $7\times$.
- **SegFormer-B2 (`27,36M`):** Đạt đỉnh chính xác **`81,21%` Post mIoU** và **`70,33%` Trimap $w=5$**, vượt `DeepLabv3+ R50` **$+3{,}85$ pp** (CI 95% $[+2{,}06, +5{,}57]$ pp) nhờ Self-Attention toàn cục ngay từ tầng nông.
- **Hạn chế của đầu ra $H/4$:** Ở độ phân giải đầu vào $512^2$, logits chỉ ở $128\times 128$ (bước lưới $4\text{ px}$); khi hạ đầu vào xuống $256^2$ ở Ablation (`ab_b0_res_256`), logits co còn $64\times 64$ khiến điểm tụt tới $-4{,}43$ pp. Chi tiết nan hoa mảnh như `bicycle` ($43{,}59\%$) cũng chịu ảnh hưởng từ lưới $H/4$ này.

---

## 5. Mô hình 5: `unet_mit_b2` — Nhánh tách biến Encoder vs. Decoder

### 5.1. Tại sao bắt buộc phải có mô hình thứ 5 này?
Nếu chỉ đối chiếu `DeepLabv3+ (ResNet-50)` ($76{,}81\%$) với `SegFormer-B2` ($81{,}21\%$), ta đã thay đổi **đồng thời hai yếu tố**:
1. Encoder: `ResNet-50` $\longrightarrow$ `MiT-B2`
2. Decoder: `ASPP + 1/4 Conv` $\longrightarrow$ `All-MLP`

Để không phạm lỗi quy kết sai nguyên nhân (*confounding variables*), đồ án thiết kế mô hình kiểm soát biến **`unet_mit_b2`** (`smp.Unet('mit_b2')`): giữ nguyên **chính xác $100\%$ Encoder `MiT-B2`** (`24.196.288` tham số, trùng từng tham số với `segformer_b2`), chỉ thay phần Decoder bằng **`UnetDecoder`** (`3.280.576` tham số) xuất trực tiếp ở độ phân giải đầy đủ $H\times W$.

### 5.2. Chi tiết luồng dữ liệu thực tế (`27.479.909` params)
- **Encoder `mit_b2` (`24.196.288` params):** Vì MiT bắt đầu chia patch với stride `4`, bản đồ đặc trưng tại $1/2$ ($256\times 256$) là tensor rỗng $0$ kênh `(1, 0, 256, 256)`. Danh sách feature map đưa vào `UnetDecoder` gồm:
  `[(3, 512²), (0, 256²), (64, 128²), (128, 64²), (320, 32²), (512, 16²)]`.
- **Decoder `UnetDecoder` (`3.280.576` params):**
  - Block 0 (`16² → 32²`): Upsample $F_5(512)$ + Skip $F_4(320)$ $\Rightarrow$ **`832` kênh** $\to$ `256` kênh.
  - Block 1 (`32² → 64²`): Upsample (`256`) + Skip $F_3(128)$ $\Rightarrow$ `384` kênh $\to$ `128` kênh.
  - Block 2 (`64² → 128²`): Upsample (`128`) + Skip $F_2(64)$ $\Rightarrow$ `192` kênh $\to$ `64` kênh.
  - Block 3 (`128² → 256²`): Upsample (`64`) + Skip rỗng $F_1(0)$ $\Rightarrow$ `64` kênh $\to$ `32` kênh.
  - Block 4 (`256² → 512²`): Upsample (`32`), không nối ảnh gốc $\Rightarrow$ `32` kênh $\to$ `16` kênh.
- **Segmentation Head (`3.045` params):** `Conv 3×3 (16 → 21)` tại `(1, 21, 512, 512)`.

### 5.3. Sơ đồ đối chứng tách biến: `SegFormer-B2` vs. `U-Net (MiT-B2)`

```mermaid
flowchart TB
    IN["Ảnh đầu vào (3, 512, 512)"] --> MIT["Encoder chung: MiT-B2 (24,20M params)<br/>F1(64,128²) | F2(128,64²) | F3(320,32²) | F4(512,16²)"]

    MIT -->|"Nhánh A: All-MLP Decoder (3,17M)"| A1["Chiếu cả 4 tầng lên C_dec=768<br/>Upsample tất cả về 128x128 (16.384 điểm)<br/>Concat 4x768 = 3.072 kênh trên lưới 128²"]
    A1 --> A2["Conv 1x1 (3072 -> 768) + BN + ReLU<br/>Conv 1x1 (768 -> 21) tại H/4<br/>SegFormer-B2: 81,21% mIoU<br/>121,43 GFLOPs | 754,7 MB VRAM | 32,88 FPS"]

    MIT -->|"Nhánh B: U-Net Skip Decoder (3,28M)"| B1["Giải mã dạng tháp thu hẹp kênh:<br/>16²(832->256) -> 32²(384->128) -> 64²(192->64)<br/>-> 128²(64->32) -> 256²->512²(32->16)"]
    B1 --> B2["Conv 3x3 (16 -> 21) tại full HxW<br/>U-Net (MiT-B2): 80,81% mIoU<br/>64,10 GFLOPs (-47,2%) | 211,9 MB (-3,56x) | 45,39 FPS (+38,1%)"]
```

### 5.4. Hai kết luận đắt giá nhất từ nhánh tách biến (Trọng tâm bảo vệ)
1. **Nguồn gốc bước nhảy độ chính xác ($\sim 81\%$ mIoU):**
   Khi so khớp trực tiếp trên cùng seed `42` (`VOC val`), `U-Net (MiT-B2)` đạt `80,81%` so với `SegFormer-B2 (s1)` `80,39%` (chênh $+0{,}46$ pp với Paired Bootstrap CI 95% là $[-0{,}71, +1{,}62]$ pp — **chứa $0$, không khác biệt thống kê**); độ nét biên Trimap $w=5$ cũng tương đương (`69,92%` vs `70,33%`). Điều này chứng minh **sự vượt trội trước CNN đến từ bộ trích xuất đặc trưng toàn cục đa tỷ lệ MiT-B2, chứ không phải nhờ đầu All-MLP**.
2. **Giải thích nghịch lý phần cứng (`SegFormer-B2` vs `U-Net MiT-B2`):**
   Dù tổng số tham số gần như bằng nhau (`27,36M` vs `27,48M`), `SegFormer-B2` ngốn tới **`121,43` GFLOPs** và **`754,73` MB Peak VRAM (FP16)**, còn `U-Net (MiT-B2)` chỉ tốn **`64,10` GFLOPs ($-47{,}2\%$)**, **`211,92` MB VRAM (nhẹ hơn $3{,}56\times$)** và nhanh hơn **$+38{,}1\%$ (`45,39` vs `32,88` FPS)**.
   - **Nguyên nhân toán học:** Ở độ phân giải $128 \times 128 = 16.384$ điểm ảnh, `All-MLP` của SegFormer-B2 giữ đồng thời $4$ bản đồ $768$ kênh và ghép thành tensor khổng lồ **`3.072` kênh** $(B, 3072, 128, 128)$, rồi nhân ma trận dày `3072 → 768` trên toàn bộ $16.384$ điểm. Ngược lại, `UnetDecoder` chỉ giữ số kênh lớn ở độ phân giải rất nhỏ ($32^2 \to 64^2$) và giảm dần còn `32`, `16` kênh ở $256^2, 512^2$, giảm mạnh cả số phép nhân-cộng lẫn băng thông bộ nhớ trung gian.

---

## 6. Cơ chế kỹ thuật thống nhất trong `seg_core/models.py`

### 6.1. Nạp Pretrained Offline chống đóng băng `decode_head` (Decision D9)
- Hỗ trợ 3 chế độ `init`: `'random'` (unit test), `'local'` (train offline Kaggle từ `pretrained/`), `'online'` (tải qua mạng).
- **Kỷ luật khởi tạo theo seed:** `scripts/fetch_pretrained.py` chỉ trích và lưu **riêng trọng số Encoder** (`pretrained/segformer_b0_encoder.pt`, `segformer_b2_encoder.pt`, `unet_r34_encoder.pt`, `deeplabv3plus_r50_encoder.pt`, `unet_mit_b2_encoder.pt`), **tuyệt đối không lưu `decode_head`**.
- Trước khi gọi `build_model(init='local')`, `train.py` bắt buộc gọi `torch.manual_seed(seed)` để `decode_head` / `decoder` được khởi tạo ngẫu nhiên chuẩn xác theo từng seed (`42, 43, 44`); đồng thời `_load_segformer_encoder_local` thực thi `assert` kiểm tra danh sách khóa thiếu chỉ thuộc đúng tập `decode_head.*`.

### 6.2. Phân tách nhóm tham số & Differential Learning Rate (`get_param_groups`)
- Hàm `get_param_groups` tách rời $100\%$ tham số của mô hình thành 2 tập không giao nhau (`assert enc_ids.isdisjoint(dec_ids)` và `(enc_ids | dec_ids) == all_ids`):
  - **Encoder (`segformer.*` / `encoder.*`):** học với LR nhỏ ($1\times$: `6e-5` cho họ MiT, `1e-4` cho họ ResNet) để bảo toàn biểu diễn ImageNet đã học.
  - **Decoder + Head (`decode_head.*` / `decoder.*` + `segmentation_head.*`):** khởi tạo ngẫu nhiên nên được gán LR lớn gấp **$10\times$** (`6e-4` cho MiT, `1e-3` cho ResNet) để hội tụ nhanh cùng Encoder.

### 6.3. Cây quyết định chọn mô hình triển khai thực tế

```mermaid
flowchart LR
    Q{"Mục tiêu triển khai?"}
    Q -->|"Thiết bị biên / Real-time (> 90 FPS)"| C1["SegFormer-B0<br/>3,72M | 91,19 FPS | 74,21% mIoU"]
    Q -->|"Cân bằng Tốc độ - VRAM - Độ chính xác"| C2["U-Net (MiT-B2)<br/>27,48M | 45,39 FPS | 211,9 MB | 80,81% mIoU"]
    Q -->|"Ưu tiên Độ chính xác & Biên tối đa"| C3["SegFormer-B2<br/>27,36M | 32,88 FPS | 754,7 MB | 81,21% mIoU"]
```
