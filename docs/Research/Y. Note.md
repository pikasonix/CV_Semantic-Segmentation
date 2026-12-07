https://www.kaggle.com/datasets/pikasonix/voc-seg-pretrained-encoders/settings
Vào trang Dataset vừa tạo → tab **Settings** → mục **Sharing** → thêm tài khoản Kaggle của thành viên còn lại với quyền **Viewer**.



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