https://www.kaggle.com/datasets/pikasonix/voc-seg-pretrained-encoders/settings
Vào trang Dataset vừa tạo → tab **Settings** → mục **Sharing** → thêm tài khoản Kaggle của thành viên còn lại với quyền **Viewer**.


### Ghi nhận nhanh cho báo cáo từ kết quả Gate
Giải thích: lý do không chạy `bm_segformer_b2_best_recipe` https://gemini.google.com/app/c623863c1686186e

- **Công thức mặc định (`ce_dice`, `full`, `512`) giữ vững vị trí tốt nhất:** `ab_b0_loss_focal_dice` tuy nhỉnh hơn về điểm số thô (`0.7481` so với `0.7453` của `s1`), nhưng trượt cả hai điều kiện D12—CI 95% ghép cặp `[-0.0028, +0.0094]` chứa `0` và $\Delta$ so với trung bình 3 seed (`+0.0059`) vẫn nhỏ hơn biên độ nhiễu seed (`0.0062`).
    
- **Độ phân giải 512 tạo khác biệt có ý nghĩa thống kê:** hạ xuống `256` giảm sâu `-4.43` điểm phần trăm (`CI 95%: [-0.0606, -0.0289]`, tách hẳn khỏi `0`), còn `384` và `aug_basic` đều giảm khoảng `1.1` điểm phần trăm so với bản chuẩn.



### Lỗi treo Kaggle
Phiên huấn luyện bị treo đủ 6 tiếng (làm lãng phí hơn 3.3 tiếng quota GPU nhàn rỗi) là do hiệu ứng domino từ **3 mắt xích**: tiến trình trên **GPU 0** bị kẹt cứng giữa chừng, cơ chế tự ngắt giờ của `train.py` không thể kích hoạt, và script tổng `launch_dual_t4.py` chờ vô thời hạn.

### 1. Diễn biến thực tế trên 2 GPU

Hai tiến trình huấn luyện chạy độc lập trên 2 card T4 trong cùng một container Kaggle:

- **GPU 1 (`ab_b0_loss_focal_dice`):** Hoạt động hoàn hảo, chạy đủ 30 epoch trong **2.65 giờ**, sau đó nén log/checkpoint đẩy lên Hugging Face và tự thoát sạch sẽ.
    
- **GPU 0 (`ab_b0_loss_ce`):** Chạy trơn tru qua 8 epoch đầu tiên trong **34.7 phút**, nhưng vừa bước vào epoch 9 thì rơi vào trạng thái **deadlock** (tiến trình không báo lỗi crash mà đứng im hoàn toàn — thường do worker của PyTorch `DataLoader` bị kẹt pipe/shared memory hoặc treo I/O khi đọc dữ liệu).
    

### 2. Tại sao cơ chế tự ngắt không cứu được phiên?

- **`--max-wall-hours` bị vô hiệu hóa:** Tham số giới hạn thời gian chạy trong `train.py` chỉ được kiểm tra **ở cuối mỗi epoch**. Vì GPU 0 bị kẹt cứng _ngay bên trong_ epoch 9, code không bao giờ chạy tới cuối epoch để kiểm tra đồng hồ và tự thoát.
    
- **`launch_dual_t4.py` giữ container mở mãi:** Script điều phối này đợi **cả 2 tiến trình con** cùng kết thúc thì mới đóng phiên. Dù GPU 1 đã hoàn thành nhiệm vụ từ giờ thứ 2.65, `launch_dual_t4.py` vẫn đứng chờ GPU 0 vô thời hạn cho đến khi Kaggle cưỡng chế ngắt phiên ở mốc 6 tiếng.
    

### 3. Cách chặn triệt để cho lần chạy sau

1. **Đặt timeout cứng ở tiến trình cha (`launch_dual_t4.py`):** Thay vì gọi `.wait()` vô hạn, hãy truyền giới hạn thời gian (ví dụ `timeout=5.5 * 3600` giây) vào `subprocess.wait(timeout=...)` hoặc dùng vòng lặp giám sát thời gian tổng để chủ động gọi `proc.kill()` khi quá giờ. _Xác minh:_ Chạy thử với timeout 60 giây trên `launch_dual_t4.py` để đảm bảo script tự hủy tiến trình con và thoát container đúng hạn.
    
2. **Kiểm tra `--max-wall-hours` theo từng batch:** Đưa điều kiện kiểm tra thời gian vào bên trong vòng lặp `for batch in train_loader:` (lưu checkpoint tạm rồi thoát) thay vì chỉ kiểm tra ở cuối epoch.
    
3. **Đặt `timeout` cho PyTorch `DataLoader`:** Nếu đang dùng `num_workers > 0`, hãy thêm `timeout=120` (giây) vào `DataLoader(...)` để PyTorch tự báo lỗi `RuntimeError` nếu worker đọc dữ liệu bị treo quá 2 phút, tránh tình trạng im lặng khóa chết cả GPU.
---


---

Tổng thể luồng Cell 3 → 4 → 5 bám đúng trình tự kiểm thử trước khi train dài, nhưng **chưa chạy ngay nguyên văn được** vì có **5 lỗi kỹ thuật** ẩn trong đoạn lệnh trên có thể làm crash CLI, sai đường dẫn dữ liệu hoặc bị Kaggle cắt ngang phiên trước khi kịp đồng bộ checkpoint.

  

## 1. Năm điểm cần sửa ngay trước khi chạy Cell 3–5

- **Lỗi dính dấu `#` sát tham số lệnh (gãy cú pháp bash ngay lập tức):** Các đoạn `--force#`, `--max-wall-hours 0.08#`, `--help#`, `--dry-run#` thiếu xuống dòng trước dấu `#`. Bash sẽ đọc liền thành tên cờ sai hoặc làm `argparse` báo lỗi ép kiểu số thực (`invalid float value: '0.08#'`). Cần tách xuống dòng riêng cho mọi dòng comment.
    
- **Lệch `DATA_DIR` nếu bật `copy_to_temp.py` ở Cell 3:** Ở Cell 2, `splits.json` trong `/kaggle/temp/voc_sbd_prepared` đang ghi cứng đường dẫn ảnh trỏ vào `/kaggle/input/datasets/...`. Nếu `copy_to_temp.py` chỉ chép ảnh/mask sang `/kaggle/temp/voc_sbd` mà không tự viết lại `splits.json`, thì việc bạn đổi tay `DATA_DIR = "/kaggle/temp/voc_sbd"` sẽ làm `train.py` không tìm thấy `splits.json` (hoặc vẫn đọc ảnh từ `/kaggle/input`). Hãy kiểm tra `copy_to_temp.py --help` trước; nếu nó chỉ chép ảnh thô thì sau khi copy xong chỉ cần gán lại `VOC_ROOT` và `AUG_DIR` trỏ vào `/kaggle/temp/voc_sbd` rồi chạy lại bước viết `splits.json` (mất < 0.2s) để đường dẫn thật sự ăn ổ tạm.
    
- **Thiếu truyền Repo HF Sync riêng cho A & B ở Cell 4–5 (và tối ưu mốc dừng Cell 4):** Cell 2 mới nạp `HF_TOKEN`, chưa khai báo `repo_id` (`voc-seg-sync-a` cho A, `voc-seg-sync-b` cho B). Sau khi xem `train.py --help`, nhớ bổ sung đúng cờ/biến môi trường repo sync cho cả Cell 4 và Cell 5. Ngoài ra ở Cell 4, đặt `--max-wall-hours 0.001` (3.6 giây) thay vì `0.08` (4.8 phút) sẽ đảm bảo `train.py` dừng đúng ngay cuối Epoch 1 để test auto-stop + HF sync nhanh gọn (vì `train.py` chỉ kiểm tra hết giờ ở cuối mỗi epoch).
    
- **Bẫy để chung Cell 3–4 trong phiên _Save & Run All (Commit)_:** Nếu để nguyên Cell 3, Cell 4 và Cell 5 trong cùng 1 notebook rồi bấm **Save & Run All**, Cell 4 sẽ chạy thử `ab_b0_base_s1` rồi chạy lệnh `rm -f last.pt` ngay trước khi Cell 5 khởi chạy chính `ab_b0_base_s1`. Quy chuẩn đúng:
    
    - **Chạy Interactive 1 lần duy nhất:** Cell 1 → Cell 2 → Cell 3 (Smoke Test trên cả `segformer_b0` và `unet_r34` để kiểm tra ngưỡng `GPU util < 70%`) → Cell 4 (Kill-and-Resume).
        
    - **Khi bấm _Save & Run All (Commit)_ để train dài:** Xóa hoặc comment hoàn toàn Cell 3 và Cell 4, chỉ giữ lại Cell 1 (clone + pip), Cell 2 (nạp path + `splits.json` + tùy chọn copy temp nếu Cell 3 yêu cầu) và Cell 5 (`launch_dual_t4.py`).
        
- **Bẫy vượt trần 12 giờ của Kaggle khi xếp nối tiếp 2 run trên 1 GPU ở Cell 5:** Kaggle cắt cứng phiên Commit ở đúng mốc 12 giờ. Theo đặc tả, `train.py` tự tính thời gian bằng `time.monotonic() - start` của riêng tiến trình đó. Nếu `launch_dual_t4.py` không tự trừ thời gian đã trôi của run 1 khi mở run 2, mà cả 2 run đều nhận `--max-wall-hours 11.0`, thì run 2 sẽ chạy quá mốc 12 giờ và bị Kaggle kill ngang trước khi kịp lưu `last_sync.pt` và chạy `upload_thread.join()`. Hãy kiểm tra cơ chế này trong `launch_dual_t4.py --help`; nếu launcher chuyển nguyên `--max-wall-hours` sang từng run con, bạn cần ước lượng tổng thời gian hàng đợi từ `it/s` ở Cell 3 để xếp cặp run vừa trong 11 giờ (hoặc chia ngân sách giờ phù hợp cho run sau).
    

## 2. Góp ý cho mục Lưu ý vận hành (giữ sạch `/kaggle/working`)

- **Không cần chuyển `--artifacts-dir` sang `/kaggle/temp/artifacts`:** Với kích thước các mô hình trong dự án (SegFormer-B0 ~60 MB/checkpoint, SegFormer-B2 / DeepLabv3+ R50 ~450 MB cho `last.pt` + ~150 MB cho `best.pt`), kể cả chạy 4 run trong 1 phiên cũng chỉ tốn tối đa **1.5–2.5 GB**, còn cách rất xa giới hạn 20 GB của `/kaggle/working`. Giữ nguyên `--artifacts-dir /kaggle/working/artifacts` an toàn hơn hẳn vì nếu phiên bị ngắt bất ngờ, bạn không bị mất `state.json` và log JSONL nằm trong `/kaggle/temp`.
    
- **Chạy nối phiên (Resume) ở Cell 5:** Sau phiên 11 giờ đầu tiên, nếu có run chưa xong hết số epoch (`status = running`), nhớ kiểm tra xem `launch_dual_t4.py` có cờ `--resume` (hoặc `train.py` tự resume) trước khi bấm Commit phiên tiếp theo để tránh ghi đè lại từ Epoch 0.
    

## 3. Bản lệnh đã sửa sạch cú pháp cho Cell 3, 4 và 5

### Cell 3 (Chỉ chạy Interactive 1 lần — Smoke Test)

Python

```
!python scripts/smoke_test.py --help
```

Python

```
# Chạy kiểm tra cả segformer_b0 và unet_r34 (khớp tên cờ --model theo --help ở trên)
!python scripts/smoke_test.py --iters 50 --device cuda --data-dir "$DATA_DIR" --pretrained-dir "$PRETRAINED_DIR"
!cat /kaggle/working/artifacts/smoke_report.json
```

_(Chỉ chạy tiếp dòng dưới nếu `smoke_report.json` báo `GPU util < 70%`, và kiểm tra `--help` của `copy_to_temp.py` xem có cần chạy lại đoạn rebind `splits.json` của Cell 2 không)_:

  

Python

```
!python scripts/copy_to_temp.py --help
!python scripts/copy_to_temp.py --dry-run
!python scripts/copy_to_temp.py --force
```

### Cell 4 (Chỉ chạy Interactive 1 lần — Test Kill-and-Resume + HF Sync)

Python

```
!python train.py --help
```

Python

```
# Điền tên repo sync riêng (vd: pikasonix/voc-seg-sync-a) theo đúng tên biến/cờ hiện ra ở --help
# Lượt 1: đặt --max-wall-hours 0.001 để dừng sạch ngay sau Epoch 1 và đẩy last_sync.pt lên HF
!python train.py \
  --run-id ab_b0_base_s1 \
  --init local \
  --pretrained-dir "$PRETRAINED_DIR" \
  --data-dir "$DATA_DIR" \
  --artifacts-dir /kaggle/working/artifacts \
  --num-workers 2 \
  --max-wall-hours 0.001

# Lượt 2: xóa last.pt cục bộ (giả lập mất phiên Kaggle) rồi --resume từ HF
!rm -f /kaggle/working/artifacts/runs/ab_b0_base_s1/last.pt
!python train.py \
  --run-id ab_b0_base_s1 \
  --resume \
  --init local \
  --pretrained-dir "$PRETRAINED_DIR" \
  --data-dir "$DATA_DIR" \
  --artifacts-dir /kaggle/working/artifacts \
  --num-workers 2 \
  --max-wall-hours 0.001
```

### Cell 5 (Chạy _Save & Run All / Commit_ — đã xóa/comment Cell 3 & Cell 4)

Python

```
!python scripts/launch_dual_t4.py --help
```

Python

```
# 1. Kiểm tra dry-run trước khi bấm Commit
!python scripts/launch_dual_t4.py \
  --gpu0-runs ab_b0_base_s1,ab_b0_loss_ce \
  --gpu1-runs ab_b0_base_s2,ab_b0_loss_focal_dice \
  --dry-run
```

Python

```
# 2. Chạy thật (bổ sung cờ HF repo / --artifacts-dir / --resume theo --help của launcher)
!python scripts/launch_dual_t4.py \
  --gpu0-runs ab_b0_base_s1,ab_b0_loss_ce \
  --gpu1-runs ab_b0_base_s2,ab_b0_loss_focal_dice \
  --init local \
  --pretrained-dir "$PRETRAINED_DIR" \
  --data-dir "$DATA_DIR" \
  --max-wall-hours 11.0
```

Khi Phase 2 đã push lên GitHub, bạn chỉ cần chạy 3 lệnh `--help` (`smoke_test.py`, `train.py`, `launch_dual_t4.py`) rồi dán output vào đây — tôi sẽ chốt giúp bạn đúng 100% lệnh cuối cùng kèm lịch chia run rời nhau tối ưu cho Thành viên A và Thành viên B.


