# AGENTS.md — Hợp đồng làm việc & Decision Log

Chép nguyên văn Mục 0 và Mục 1 từ `plan.md` (v2.2).

## 0. Hợp đồng làm việc của Agent (áp dụng mọi phase)

- **0.1 Thứ tự ưu tiên khi có mâu thuẫn:** (1) Decision Log (mục 1) → (2) Spec 19 runs (mục 2) → (3) nội dung phase → (4) phán đoán của agent. Mâu thuẫn không giải được theo thứ tự này thì BLOCKED (0.5).
- **0.2 Theo dõi trạng thái:** tạo `PROGRESS.md` ở root. Mỗi task ID (ví dụ P1.3) có trạng thái `TODO` / `DOING` / `DONE` / `BLOCKED`, lệnh test chạy gần nhất kèm kết quả, và danh sách \[CẦN XÁC NHẬN\]. Cập nhật sau mỗi task; đọc lại ở đầu mỗi phiên làm việc.
- **0.3 Vòng tự sửa lỗi:** khi lệnh trả `exit_code != 0`, đọc toàn bộ traceback, tìm nguyên nhân gốc, sửa mã nguồn rồi chạy lại toàn bộ lệnh DoD của phase. Nếu cùng một lỗi (cùng traceback) vẫn còn sau 3 lần sửa thì dừng và BLOCKED.
- **0.4 Cấm vượt cổng bằng cách gian lận:** không sửa, xóa, `skip`, `xfail` test; không nới ngưỡng hay bỏ `assert`; không dùng `# noqa` hàng loạt hoặc tắt rule `ruff` để qua lint; không hard-code kết quả mong đợi; không mock quá mức khiến test không còn kiểm tra logic thật. Chỉ được sửa test khi test sai so với Decision Log, và phải ghi lý do vào `PROGRESS.md`.
- **0.5 BLOCKED:** khi plan mâu thuẫn, không khả thi hoặc thiếu dữ kiện, ghi vào `PROGRESS.md` (vấn đề, đã thử gì, đề xuất), dừng phase và báo owner. Không tự đoán tham số khoa học (LR, epoch, seed, ngưỡng).
- **0.6 Môi trường:** máy local có thể không có GPU, internet hay dữ liệu VOC thật. Mọi test chỉ dùng fixture synthetic (`tests/fixtures/make_synthetic_voc.py`: ảnh RGB không vuông 64–200 px, mask có đủ lớp `0..20` và `255`, id dạng `2007_000001`). Bước cần mạng hoặc dữ liệu thật gắn **\[OWNER\]**: agent chỉ viết script và test synthetic, không chạy trên dữ liệu thật.
- **0.7 Bảo mật và repo sạch:** không commit token, `*.pt`, `pretrained/`, dữ liệu, `artifacts/` lớn. `HF_TOKEN` chỉ đọc từ biến môi trường, không in ra log.
- **0.8 Regression và commit:** DoD mỗi phase luôn chạy tương thích đa hệ điều hành (Linux/macOS/Windows PowerShell) gồm `ruff check .` và `pytest -q tests/` (biến `HF_HUB_OFFLINE=1` được thiết lập tự động trong `tests/conftest.py`). Trước commit chạy `git status`, chỉ `git add` file thuộc phase, không có file lạ.
- **0.9 Phạm vi phiên:** mỗi phase là một phiên làm việc; không bắt đầu phase sau khi commit phase trước chưa xong.

## 1. Decision Log (các quyết định đã chốt)

**D1 — Dtype mask.** Mask là `uint8` `(H, W)` xuyên suốt dataset và Albumentations, vì `cv2.resize` không nhận `int64`. Chỉ ép `.long()` sau `ToTensorV2` (trong collate hoặc bước train). Test: mask `uint8` trong transform, `long` sau collate.

**D2 — Quy ước metric.** $\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}$. Lớp có $TP_c + FP_c + FN_c = 0$ (vắng mặt cả GT lẫn dự đoán) trả `NaN` và bị loại khỏi trung bình (`nanmean`). Lớp có trong GT nhưng không đúng pixel nào thì $\text{IoU} = 0$. $\text{mIoU} = \text{nanmean}$ trên 21 lớp; Dice và PA theo cùng quy ước. Test đối chiếu `torchmetrics` dùng `average='none'` rồi tự `nanmean` trên các lớp có $TP + FP + FN > 0$, để không phụ thuộc cách `torchmetrics` xử lý lớp vắng mặt giữa các phiên bản.

**D3 — Dice loss.** Soft Dice đa lớp trên pixel hợp lệ (`target != 255`), softmax trên `logits.float()`, `smooth = 1e-6`, trung bình trên các lớp có xuất hiện trong target hợp lệ của batch; batch không có lớp nào thì số hạng Dice = 0. `ce_dice` $= \text{CE} + \lambda \cdot \text{Dice}$ với $\lambda = 0.5$. `focal_dice` thay CE bằng Focal ($\gamma = 2.0$), cùng $\lambda = 0.5$. Bỏ Lovász vì không run nào dùng.

**D4 — NaN/Inf, Scheduler và Rollback.**
- **Scheduler:** dùng `torch.optim.lr_scheduler.LambdaLR` step theo **mỗi optimizer step** (Linear Warmup → Polynomial Decay `power = 1.0`). Chỉ gọi `scheduler.step()` khi `GradScaler` thực sự cập nhật trọng số (bỏ qua `scheduler.step()` nếu `GradScaler` skip step do `inf` gradient).
- **NaN/Inf & Rollback:** chỉ xét loss không hữu hạn (`not torch.isfinite(loss)`); gradient `inf` do `GradScaler` tự xử lý và không tính là NaN. `nan_patience = 3`: step có loss không hữu hạn thì bỏ step (không backward); 3 step liên tiếp như vậy thì rollback về `last.pt`, gọi `optimizer.zero_grad(set_to_none=True)`, cập nhật hệ số `lr_scale *= 0.5` trong hàm lambda của `LambdaLR` (lưu `lr_scale` vào `last.pt` để `scheduler.step()` không ghi đè LR), tăng `nan_rollbacks`, và **restart lại epoch hiện tại** (đưa `nan_rollbacks` vào seed theo D11 để không lặp lại đúng batch gây NaN). Tối đa 5 rollback mỗi run, vượt thì `status = failed`. `last.pt` phải tồn tại trước step đầu tiên (ghi bản epoch 0 ngay sau khi khởi tạo).

**D5 — Tách dev.** Ứng viên dev là ảnh trong 1,464 VOC `train` mà mask `SegmentationClass` có ít nhất 1 pixel `255`. Chọn `dev_size = 500` ảnh bằng thuật toán greedy phân tầng tự viết (ưu tiên lớp hiếm trước, seed 42, không thêm dependency). Nếu số ứng viên nhỏ hơn `dev_size` thì raise lỗi kèm số liệu, không được nới điều kiện. Assert thứ 4 giữ nguyên.

**D6 — Trạng thái run, hết race condition.** `runs.json` là spec tĩnh; `train.py` và `eval.py` không ghi vào nó. Mọi trường thay đổi (`status`, `best_dev_miou`, `last_epoch`, `nan_rollbacks`, `lr_scale`, `it_per_sec`, `platform`, `gpu_name`, `lib_versions`, `recipe_deviation`, `voc_val_evaluated`, `elapsed_wall_sec`) nằm trong `artifacts/runs/<run_id>/state.json`, mỗi file chỉ do một tiến trình sở hữu, ghi atomic (`.tmp` → `os.replace`). `scripts/merge_runs.py` gộp spec và nhiều thư mục state (tài khoản A, B) thành `runs_merged.json`. Thư mục artifacts lấy từ `--artifacts-dir` hoặc biến `SEG_ARTIFACTS_DIR` để test dùng `tmp_path`, không bao giờ chạm file thật.

**D7 — `locked_postprocess.json`.** Một cấu hình chung cho mọi mô hình, tune trên `internal dev` bằng run `bm_segformer_b2_s1`. `eval.py` luôn báo cáo cả nhánh `raw` (`argmax` gốc) lẫn nhánh `post` (hậu xử lý) nên việc so sánh vẫn công bằng.

**D8 — Khóa chấm VOC val.** `eval.py --split val` ghi kết quả vào thư mục tạm và tạo file `.val_in_progress`; chỉ khi chạy xong toàn bộ mới đổi tên thư mục kết quả và đặt `voc_val_evaluated = true` trong `state.json`. Cờ đã `true` thì từ chối (trừ `--force-reeval-audit`, log đỏ). Nếu `.val_in_progress` còn sót mà cờ vẫn `false` (lần trước crash) thì cho chạy lại bình thường. Yêu cầu `locked_postprocess.json` tồn tại, nếu không thì báo lỗi.

**D9 — Pretrained và config offline (chống đóng băng `decode_head`).**
- `build_model(..., init=)` có 3 chế độ: `random` (test, Demo), `local` (đọc từ `pretrained/`), `online` (tải từ HF/ImageNet, cần mạng).
- `train.py` **bắt buộc gọi `torch.manual_seed(seed)` trước `build_model`** để khởi tạo ngẫu nhiên `decode_head` (SegFormer) và decoder (`smp`) đúng theo từng seed.
- `scripts/fetch_pretrained.py` **\[OWNER\]** chạy 1 lần có mạng và **chỉ lưu phần encoder** vào `pretrained/` (đóng gói thành Kaggle Dataset): `pretrained/segformer_b0_encoder.pt` và `pretrained/segformer_b2_encoder.pt` (trích `state_dict` từ `SegformerModel.from_pretrained("nvidia/mit-b0")` / `"nvidia/mit-b2"`, tuyệt đối không lưu `decode_head` ngẫu nhiên), cùng `pretrained/<model>_encoder.pt` (encoder ImageNet) cho 3 mô hình `smp`.
- Khi `build_model(init='local')` nạp SegFormer: luôn dựng mới `SegformerForSemanticSegmentation(config)` (theo seed hiện tại), nạp `segformer.*` từ file encoder cục bộ và **assert danh sách khóa thiếu chỉ thuộc đúng tập `decode_head.*`** (không có khóa lạ nào bị thiếu hoặc thừa).
- Nếu agent không có mạng, `config.json` được dựng bằng `SegformerConfig(...)` với tham số sau: B0: `hidden_sizes=[32,64,160,256]`, `depths=[2,2,2,2]`, `decoder_hidden_size=256`. B2: `hidden_sizes=[64,128,320,512]`, `depths=[3,4,6,3]`, `decoder_hidden_size=768`. Chung: `num_attention_heads=[1,2,5,8]`, `sr_ratios=[8,4,2,1]`, `patch_sizes=[7,3,3,3]`, `strides=[4,2,2,2]`, `mlp_ratios=[4,4,4,4]`, `num_labels=21`.

**D10 — Pin phiên bản.** `requirements.txt` pin `==` theo đúng phiên bản đang cài và chạy xanh test trên máy agent (ghi `artifacts/env_local.json`), không gồm `torch`/`torchvision`. Trên Kaggle/Colab không cài lại `torch`: dùng bản có sẵn của image và ghi vào `lib_versions` của từng run. `requirements-zerogpu.txt` xử lý ở Phase 4B.

**D11 — Tái lập, DataLoader và resume.**
- Cấm `persistent_workers=True` trong `DataLoader` (tránh `set_epoch` không đồng bộ vào worker).
- Thứ tự sampler lấy từ `torch.Generator` seed bởi `int(np.random.SeedSequence([seed, epoch, rollback_count]).generate_state(1)[0])`.
- Augmentation dùng RNG riêng theo từng mẫu bằng `int(np.random.SeedSequence([seed, epoch, idx, rollback_count]).generate_state(1)[0])` (qua hàm `seed_transform` hỗ trợ cả Albumentations 1.x và 2.x), đảm bảo không va chạm và bất biến theo `num_workers`.
- Resume chỉ tại ranh giới epoch; phiên bị kill giữa epoch mất tối đa 1 epoch.

**D12 — Dependency Gate, Best Recipe và chốt `parent_run_id` cho `ft2_*`.**
- Một biến thể ablation B0 qua gate khi đồng thời: (1) CI 95% ghép cặp của $\Delta\text{mIoU}$ giữa biến thể và `ab_b0_base_s1` (cùng seed 42, trên dev) không chứa 0 và $\Delta > 0$; (2) $\Delta\text{mIoU}$ so với trung bình 3 seed B0 chuẩn lớn hơn $(\max - \min)$ của 3 seed đó. Với mỗi yếu tố (loss, aug, res) chọn biến thể qua gate có $\Delta$ lớn nhất; ghép các yếu tố thắng thành recipe. Không yếu tố nào qua gate thì `use_best_recipe = false`.
- `scripts/apply_gate_decision.py` (chạy tay, một tiến trình sau khi đủ 8 run B0) ghi recipe vào mục `bm_segformer_b2_best_recipe` của `runs.json`; nếu `use_best_recipe = false` thì đánh run này `skipped` trong state.
- **Tách riêng bước chốt `parent_run_id` của `ft2_*`:** `scripts/resolve_ft2_parent.py` chỉ chạy **sau khi** `bm_segformer_b2_s1` và `bm_segformer_b2_best_recipe` (nếu không `skipped`) đều đã chấm `dev`. Script chọn run có `best_dev_miou` cao hơn (nếu `best_recipe` bị `skipped` thì chọn `bm_segformer_b2_s1`) và ghi cố định `parent_run_id` cho cả hai run `ft2_*`.

**D13 — Đánh giá dev dùng chung.** `seg_core/evaluate.py` là hàm duy nhất tính ma trận nhầm lẫn trên dev/val. `train.py` (mỗi epoch, `eval_size = img_size`, không TTA, FP16 nếu có CUDA) và `eval.py` cùng gọi hàm này.

**D14 — Go/No-Go.** Mốc 18h00 07/12 chỉ yêu cầu Track A (Phase 0, 1, 2, 3A). Phase 3B, 4A, 4B chạy song song khi GPU đang train.
