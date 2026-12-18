# 06. Báo cáo Smoke Test & Đánh giá Quy hoạch Runs trên Kaggle T4×2

> **Nguồn số liệu:** Notebook thực nghiệm `train-voc-seg_(smoke_test).ipynb` (Kaggle Tesla T4, `2026-12-07`), [scripts/smoke_test.py](../../scripts/smoke_test.py), [runs.json](../../runs.json) và nhật ký thực thi [artifacts/runs_merged.json](../../artifacts/runs_merged.json).
> *(Lưu ý: tệp [artifacts/smoke_report.json](../../artifacts/smoke_report.json) trong repo hiện chỉ là log kiểm thử `--synthetic` trên CPU local, không phải log GPU T4).*

---

## 1. Kết quả Smoke Test trên Kaggle (`Tesla T4`)

### 1.1. Kiểm tra môi trường & Schema (`check_env.py`, `validate_runs.py`)
- **Hạ tầng:** Python `3.13.16`, PyTorch `2.11.0+cu130`, GPU `NVIDIA Tesla T4` (15–16 GB VRAM), `cpu_count = 4`.
- **Thư viện:** `albumentations 2.0.8` (`fill_mask`), `transformers 5.26.0`, `smp 0.6.0` (`mit_b2 = true`), `gradio 6.33.0`; `runs.json` hợp lệ đủ `19` runs.

### 1.2. Benchmark vi mô 50 iterations (`scripts/smoke_test.py`, `batch=8`, `512×512`, AMP FP16)
| Mô hình | `it/s` (tensor trên GPU) | Peak VRAM | GPU Util | Ước lượng 40 ep (`raw`) | Ước lượng 40 ep (`+25%..+30%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`segformer_b0`** | $2{,}91\text{ it/s}$ ($17{,}21\text{ s}$) | $2.58\text{ GB}$ ($2.576{,}6\text{ MB}$) | $98{,}0\%$ | $4{,}82\text{ giờ}$ | $6{,}02\text{ -- }6{,}26\text{ giờ}$ |
| **`unet_r34`** | $3{,}25\text{ it/s}$ ($15{,}39\text{ s}$) | $3.18\text{ GB}$ ($3.175{,}3\text{ MB}$) | $99{,}0\%$ | $4{,}31\text{ giờ}$ | $5{,}39\text{ -- }5{,}60\text{ giờ}$ |

### 1.3. Chạy thử trên dữ liệu thật + Kill-and-Resume (`ab_b0_base_s1`, `num_workers=2`)
Phép thử trên dữ liệu thật phát hiện **nút thắt cổ chai I/O** mà `smoke_test.py` (tensor tổng hợp nằm sẵn trên GPU) không lộ ra:

| Lượt chạy thử | Nguồn đọc dữ liệu | Tốc độ thực tế | Thời gian 1 epoch + eval + sync | Kết quả & Trạng thái |
| :--- | :--- | :---: | :---: | :--- |
| **Lượt 1** (Epoch 1) | Đọc trực tiếp `/kaggle/input` | **$1{,}45\text{ it/s}$** | **$937{,}74\text{ s}$ ($\approx 15{,}6\text{ phút}$)** | `best_dev_miou = 0.5188`, đẩy `best_sync.pt` ($15{,}0\text{ MB}$) & `last_sync.pt` ($44{,}9\text{ MB}$) lên HF thành công |
| **Bước đệm** (`cp -r`) | Copy sang `/kaggle/temp/voc_sbd` | — | **$788{,}8\text{ s}$ ($\approx 13{,}1\text{ phút}$)** (1 lần đầu phiên) | Rebind `splits.json` trong `< 0{,}2\text{ s}$ |
| **Lượt 2** (`--resume` Epoch 2, đã xóa `last.pt` local) | Đọc từ `/kaggle/temp/voc_sbd` | **$4{,}44\text{ it/s}$ ($\uparrow 3{,}06\times$)** | **$307{,}41\text{ s}$ ($\approx 5{,}1\text{ phút}$, $\downarrow 3{,}05\times$)** | Resume chuẩn từ HF Hub, `best_dev_miou = 0.6259` |

**Kết luận kỹ thuật từ Smoke Test:**
1. **VRAM `batch_size = 8` an toàn trên T4** ($\sim 2{,}6\text{--}3{,}2\text{ GB}$ với mô hình nhẹ), đủ giữ nguyên chuẩn `BatchNorm2d` ($\ge 8$, kết hợp `accum_steps=2` cho effective batch $16$) mà không cần hạ xuống batch $4$.
2. **Bắt buộc `copy_to_temp` đầu mỗi phiên Kaggle:** dù `smoke_test.py` báo `gpu_util = 98-99%` (`recommend_copy_to_temp = false`), thực tế đọc ảnh/mask từ FUSE `/kaggle/input` làm tốc độ giảm hơn $3\times$ ($1{,}45$ vs $4{,}44\text{ it/s}$). Bỏ $13$ phút copy đầu phiên giúp rút ngắn mỗi run 30–40 epoch từ $\sim 8\text{--}16\text{ giờ}$ xuống còn **$2{,}2\text{--}8{,}2\text{ giờ}$**.
3. **Cơ chế Kill-and-Resume + HF Sync hoạt động đúng:** auto-stop (`--max-wall-hours`), tải lại `last_sync.pt` khi mất đĩa local, và nối tiếp epoch không đứt gãy.

---

## 2. Đánh giá: Vì sao lại thiết kế các runs như `plan.md` và phải chia 2 tài khoản Kaggle?

### 2.1. Tổng quỹ giờ GPU thực tế đo được (`artifacts/runs_merged.json`)
| Nhóm runs | Số run | Kết quả thực tế | Tốc độ thực tế (`it/s`) | Tổng giờ GPU T4 |
| :--- | :---: | :---: | :---: | :---: |
| **`benchmark`** (5 model, 40 ep, seed 42) | 5 | 5 `done` | $1{,}82\text{ -- }4{,}46$ (`B2`: $1{,}82$; `MiT-B2`: $2{,}30$) | **$27{,}68\text{ giờ}$** (`B2`: $8{,}18\text{h}$; `U-Net MiT-B2`: $6{,}55\text{h}$) |
| **`ablation_b0`** (`segformer_b0`, 30 ep) | 8 | 8 `done` | $3{,}81\text{ -- }11{,}85$ | **$19{,}39\text{ giờ}$** ($1{,}22\text{ -- }3{,}11\text{h/run}$) |
| **`week1_confirm`** (`bm_segformer_b2_best_recipe`) | 1 | `skipped` | — | **$0{,}00\text{ giờ}$** (dự trù $\sim 8\text{h}$ nếu qua Gate D12) |
| **`week2`** (tái lập seed 43: `B2`, `R50`, `R34`) | 3 | 3 `done` | $1{,}93\text{ -- }3{,}31$ | **$17{,}12\text{ giờ}$** (`B2_s2`: $7{,}74\text{h}$) |
| **`week2` (`ft2_*` 8 ep)** | 2 | 2 `skipped` | — | **$0{,}00\text{ giờ}$** (dự trù $\sim 3\text{--}4\text{h}$ nếu mask khác) |
| **Tổng cộng** | **19** | **16 `done` / 3 `skipped`** | — | **$64{,}20\text{ giờ}$** (tới $\sim 76\text{ giờ}$ nếu chạy cả 19 run) |

### 2.2. Vì sao cấu trúc `runs.json` được thiết kế như vậy?
1. **Đưa toàn bộ `8` bài Ablation về `SegFormer-B0` (`30 epoch`) kèm Gate D12:**
   - Sau `copy_to_temp`, `SegFormer-B0` chạy hết $30$ epoch chỉ mất **$2{,}24\text{ -- }3{,}11\text{ giờ/run}$** (tổng $8$ run $= 19{,}39\text{ giờ}$), trong khi `SegFormer-B2` chạy $40$ epoch tốn tới **$7{,}74\text{ -- }8{,}18\text{ giờ/run}$**.
   - Nếu chạy $8$ ablation trên `SegFormer-B2` ($\sim 6\text{h/run}$ ở $30$ ep $\approx 48\text{ giờ}$), riêng cụm ablation sẽ tiêu sạch quỹ GPU. Vì vậy đồ án dùng `B0` làm phép sàng lọc nhanh, khóa cứng **Cổng phụ thuộc D12** để chỉ chạy `bm_segformer_b2_best_recipe` ($\sim 8\text{h}$) khi có biến thể thắng chắc chắn (thực tế trượt Gate nên tiết kiệm được $\sim 8\text{h}$).
2. **Phân bổ số seed theo chi phí (`n=3` cho B0 base, `n=2` cho 3 model chính, `n=1` cho `B0`/`U-Net MiT-B2`):**
   - Với $64{,}20\text{ giờ}$ đã dùng cho $16$ run, nếu chạy đủ $3$ seed cho toàn bộ $5$ mô hình benchmark ($15$ run $\times \sim 5{,}5\text{h} \approx 83\text{ giờ}$) cộng ablation sẽ vượt ngưỡng khả thi của dự án $2$ tuần trên GPU miễn phí.
   - Thiết kế $1$ seed cho `SegFormer-B0` ($3{,}56\text{h}$) và nhánh tách biến `U-Net (MiT-B2)` ($6{,}55\text{h}$), lặp lại seed 43 cho $3$ đại diện chính (`SegFormer-B2`, `DeepLabv3+ R50`, `U-Net R34`), và dùng **Paired Bootstrap CI 95%** để kiểm định khác biệt có ý nghĩa thống kê mà không cần bội chi GPU.
3. **Giới hạn `max_wall_hours = 11.0` & xếp cặp trên `T4×2`:**
   - Mỗi run nặng nhất (`SegFormer-B2`: $7{,}74\text{--}8{,}18\text{h}$) vừa gọn trong giới hạn $12\text{h/phiên}$ của Kaggle (chừa biên an toàn ở mốc $11\text{h}$). Trên máy `T4×2`, `launch_dual_t4.py` chạy song song $2$ run độc lập trên `GPU 0` và `GPU 1` nên giảm được một nửa thời gian chờ thực tế.

### 2.3. Vì sao bắt buộc phải chia runs giữa 2 tài khoản Kaggle (A và B)?
1. **Rào cản cứng `30 giờ GPU / tuần / tài khoản` của Kaggle (và cơ chế tính `2×` trên `T4×2`):**
   - Mỗi tài khoản Kaggle free chỉ được cấp **$30\text{ giờ}$ GPU/tuần** (chạy đồng thời `T4×2` trong $1$ giờ đồng hồ sẽ trừ **$2\text{ giờ}$** vào quota $30\text{h}$).
   - Riêng **Tuần 1** đã gồm `5 benchmark` ($27{,}68\text{h}$) + `8 ablation_b0` ($19{,}39\text{h}$) $=$ **$47{,}07\text{ giờ}$** (chưa kể $+8\text{h}$ nếu `best_recipe` qua cổng $\rightarrow \sim 55\text{ giờ}$). **Một tài khoản ($30\text{h/tuần}$) chắc chắn bị khóa quota giữa Tuần 1.**
   - Khi chia đôi cho **2 tài khoản A và B**, tổng ngân sách tăng lên **$60\text{ giờ/tuần}$** ($120\text{ giờ / 2 tuần}$), đủ gánh toàn bộ $47{,}07\text{h}$ ở Tuần 1 và $17{,}12\text{h}$ (hoặc $\sim 21\text{h}$ nếu có `ft2_*`) ở Tuần 2 mà vẫn còn dư biên dự phòng cho các lần resume/đo `benchmark_speed.py`.
2. **Thiết kế kỹ thuật cho phép chia 2 tài khoản không xung đột:**
   - Tách riêng 2 repo HF sync (`voc-seg-sync-a` và `voc-seg-sync-b`) để không ghi đè `last_sync.pt` khi chạy song song.
   - Tách trạng thái động vào từng tệp `artifacts/runs/<run_id>/state.json` (Decision D6) và dùng `scripts/merge_runs.py --state-dirs A B` để hợp nhất sạch về `artifacts/runs_merged.json`.
