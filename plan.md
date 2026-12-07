# Kế hoạch Triển khai Kỹ thuật v2.2 — Semantic Segmentation PASCAL VOC 2012 + SBD

Phiên bản 2.2 · 07/12/2026 · Dành cho AI Coding Agent (Antigravity IDE) · Thay thế hoàn toàn v1, v2 & v2.1

Tài liệu này tự đủ: agent không cần Tài liệu D/E/F, Bảng 1 hay file nào khác. Mọi điểm chưa chốt được gắn nhãn **\[CẦN XÁC NHẬN\]**: agent không tự điền mà ghi vào `PROGRESS.md` và dừng đúng task đó. Các quyết định trong Phụ lục A đã được chốt cho bản v2.2 để agent chạy thông suốt; danh sách thay đổi từ v2.1 lên v2.2 nằm ở Phụ lục B.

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

## 2. Spec 19 runs (nội dung `runs.json`)

Giá trị mặc định (`defaults`), áp cho mọi run trừ khi dòng run ghi khác:

- `batch_size = 8`, `accum_steps = 2`, `img_size = 512`, `loss_type = ce_dice`, `loss_lambda = 0.5`, `aug_mode = full`, `mask_source = aug`, `warmup_epochs = 2`, scheduler `LambdaLR` (Linear Warmup → Poly `power = 1.0`), `weight_decay = 0.01`, `max_wall_hours = 11`.
- LR (encoder / decoder): họ MiT (`segformer_b0`, `segformer_b2`, `unet_mit_b2`) là `6e-5 / 6e-4`; họ ResNet (`unet_r34`, `deeplabv3plus_r50`) là `1e-4 / 1e-3`; các run `ft2_*` là `6e-6 / 6e-5`.
- Seed: `s1 = 42`, `s2 = 43`, `s3 = 44`.

| run_id | group | model_name | epochs | khác mặc định | parent_run_id |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `bm_unet_r34_s1` | `benchmark` | `unet_r34` | 40 | seed 42 | `null` |
| `bm_deeplabv3p_r50_s1` | `benchmark` | `deeplabv3plus_r50` | 40 | seed 42 | `null` |
| `bm_segformer_b0_s1` | `benchmark` | `segformer_b0` | 40 | seed 42 | `null` |
| `bm_segformer_b2_s1` | `benchmark` | `segformer_b2` | 40 | seed 42 | `null` |
| `bm_unet_mit_b2_s1` | `benchmark` | `unet_mit_b2` | 40 | seed 42 | `null` |
| `ab_b0_base_s1` | `ablation_b0` | `segformer_b0` | 30 | seed 42 | `null` |
| `ab_b0_base_s2` | `ablation_b0` | `segformer_b0` | 30 | seed 43 | `null` |
| `ab_b0_base_s3` | `ablation_b0` | `segformer_b0` | 30 | seed 44 | `null` |
| `ab_b0_loss_ce` | `ablation_b0` | `segformer_b0` | 30 | `loss_type = ce`, seed 42 | `null` |
| `ab_b0_loss_focal_dice` | `ablation_b0` | `segformer_b0` | 30 | `loss_type = focal_dice`, seed 42 | `null` |
| `ab_b0_aug_basic` | `ablation_b0` | `segformer_b0` | 30 | `aug_mode = basic`, seed 42 | `null` |
| `ab_b0_res_256` | `ablation_b0` | `segformer_b0` | 30 | `img_size = 256`, seed 42 | `null` |
| `ab_b0_res_384` | `ablation_b0` | `segformer_b0` | 30 | `img_size = 384`, seed 42 | `null` |
| `bm_segformer_b2_best_recipe` | `week1_confirm` | `segformer_b2` | 40 | `conditional: true`, `compare_to: bm_segformer_b2_s1`, loss/aug/img_size do gate (D12) điền, seed 42 | `null` |
| `bm_segformer_b2_s2` | `week2` | `segformer_b2` | 40 | seed 43 | `null` |
| `bm_deeplabv3p_r50_s2` | `week2` | `deeplabv3plus_r50` | 40 | seed 43 | `null` |
| `bm_unet_r34_s2` | `week2` | `unet_r34` | 40 | seed 43 | `null` |
| `ft2_segformer_b2_voc_mask` | `week2` | `segformer_b2` | 8 | LR ft2, `warmup_epochs = 1`, `mask_source = voc_train_964_voc_mask`, seed 42 | `bm_segformer_b2_s1` *(chốt lại bởi `resolve_ft2_parent.py`)* |
| `ft2_segformer_b2_aug_ctrl` | `week2` | `segformer_b2` | 8 | LR ft2, `warmup_epochs = 1`, `mask_source = voc_train_964_aug_mask`, seed 42 | `bm_segformer_b2_s1` *(chốt lại bởi `resolve_ft2_parent.py`)* |

Quy tắc: `epochs` đã chốt là `8` và `warmup_epochs = 1` cho hai run `ft2_*` (nếu đặt `epochs = null` thì `train.py` vẫn phải raise lỗi). `bm_segformer_b2_best_recipe` thuộc nhóm 14 run cốt lõi Tuần 1 (`week1_confirm`), luôn train mới 40 ep từ ImageNet nên `parent_run_id = null` (dùng trường `compare_to` để đối chiếu). Việc gán run vào phiên Kaggle (A1, B1, A2) là vận hành, nằm ngoài phạm vi agent; `launch_dual_t4.py` nhận danh sách `run_id` qua CLI.

## 3. Lộ trình và Go/No-Go

| Track | Phase | Trọng tâm | Cổng kiểm chứng |
| :-- | :-- | :-- | :-- |
| A (trước 18h00) | 0 | Repo, môi trường, tách dữ liệu, config offline | 4 assert chống rò rỉ, tách dev đúng D5, config nạp offline |
| A | 1 | `seg_core/` | pad = 255, sentinel lẻ, mask uint8, loss FP16 an toàn, metric đúng D2, inference khớp bản tham chiếu |
| A | 2 | Train harness, `runs.json`, launcher, smoke test | NaN rollback (`LambdaLR` + `lr_scale`), Kill-and-Resume, atomic save, schema 19 runs |
| A | 3A | `eval.py` (dev/val), Dependency Gate, `resolve_ft2_parent.py` | Khóa val 1 lượt, gate đúng các nhánh, chọn đúng parent cho `ft2_*` |
| B (song song GPU) | 3B | Tune hậu xử lý, aggregate, tốc độ (`FlopCounterMode`), 4 bộ hình | Test tích hợp trên dữ liệu synthetic |
| B | 4A | Demo Gradio `v3` (`create_demo`) | Chạy offline + HF release repo, ảnh người dùng và ảnh mẫu xử lý tách biệt |
| B | 4B | Parity Test, release bundle, ZeroGPU | Parity theo tiêu chuẩn mục 4B |

Go/No-Go: toàn bộ Track A xanh (`ruff check .` + `pytest -q tests/`) và 4 commit đã tạo. Track B không chặn việc khởi chạy GPU.

## Phase 0: Repo, môi trường và toàn vẹn dữ liệu

**Scope:** `AGENTS.md`, `PROGRESS.md`, `pyproject.toml`, `.gitignore`, `requirements.txt`, `configs/models.yaml`, `configs/segformer_b0/config.json`, `configs/segformer_b2/config.json`, `scripts/check_env.py`, `scripts/fetch_pretrained.py`, `scripts/prepare_data.py`, `scripts/copy_to_temp.py`, `tests/conftest.py`, `tests/fixtures/make_synthetic_voc.py`, `tests/test_data_integrity.py`, `tests/test_configs_offline.py`.

- **P0.1 Cây thư mục và file quản trị:** tạo `seg_core/` (kèm `__init__.py`), `configs/`, `scripts/`, `tests/`, `artifacts/`, `assets/samples/`. `AGENTS.md` chép nguyên mục 0 và 1 của tài liệu này. `pyproject.toml`: ruff line-length 100, rule E, F, I, B; pytest `testpaths = tests`. Tạo `tests/conftest.py` thiết lập `os.environ.setdefault("HF_HUB_OFFLINE", "1")` và `os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")` ở đầu phiên test để chạy đồng nhất trên mọi OS (Linux/macOS/Windows PowerShell).
- **P0.2 `requirements.txt`:** theo D10; gồm `albumentations`, `opencv-python-headless`, `transformers`, `segmentation-models-pytorch`, `torchmetrics`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `gradio`, `huggingface_hub`, `pyyaml`, `filelock`, `pytest`, `ruff` (không cần `thop`/`fvcore`, dùng `FlopCounterMode` có sẵn trong PyTorch). Xuất `artifacts/env_local.json`.
- **P0.3 Config offline:** dựng `configs/segformer_b0/config.json` và `configs/segformer_b2/config.json` theo D9. `configs/models.yaml` khai báo từng mô hình: `encoder_name`, `encoder_output_stride` (16 cho `deeplabv3plus_r50`), `classes: 21`, `in_channels: 3`, và `fallback_encoder: mit_b1` cho `unet_mit_b2`.
- **P0.4 `check_env.py`:** in JSON gồm `python_version`, `torch`, `cuda`, `gpu_name` (hoặc `cpu`), `cpu_count`, `albumentations`, `transformers`, `smp`, `gradio`, `albu_major`, cờ `pad_mask_kwarg` (`fill_mask` cho 2.x, `mask_value` cho 1.x) và `smp_supports_mit_b2`.
- **P0.5 `fetch_pretrained.py` \[OWNER chạy\]:** theo D9 (chỉ lưu encoder `SegformerModel` cho B0/B2 và encoder ImageNet cho `smp`, tuyệt đối không lưu `decode_head`). Agent chỉ viết script và test bằng monkeypatch, không gọi mạng.
- **P0.6 `prepare_data.py`:** tham số `--voc-root --sbd-root --out-dir --seed 42 --dev-size 500 --strict-counts`.
  - Đọc `train.txt`, `val.txt` (VOC), `trainaug.txt` (SBD); lọc `trainaug` không trùng `val`.
  - Tách dev theo D5. `train_final = trainaug − dev`. Mask của dev và val trỏ về `SegmentationClass` gốc (đọc palette index bằng `PIL.Image.open`, không convert RGB; giữ nguyên `0..20` và `255`); mask `train_final` lấy từ `SegmentationClassAug`.
  - `--strict-counts` (dùng với dữ liệu thật): kiểm tra `trainaug = 10,582`, `val = 1,449`, `voc_train = 1,464`, `dev = 500`, `train_final = 10,082`; lệch thì dừng.
  - 4 assert cứng: (1) `trainaug ∩ val = ∅`; (2) `dev ∩ train_final = ∅`; (3) `dev ∩ val = ∅`; (4) mọi mask dev có ít nhất 1 pixel `255`.
  - Đối chiếu `voc_train_rem = voc_train − dev` (\~964 ảnh): so pixel-by-pixel mask `SegmentationClassAug` với `SegmentationClass`, đếm số mask có pixel `255` ở mỗi nguồn và tỉ lệ pixel khác biệt trung bình. Ghi `data_audit_report.json` với `two_stage_finetune_decision = run_both_branches` nếu hai nguồn khác nhau (số mask chứa 255 khác nhau hoặc tỉ lệ khác biệt > 0), ngược lại `skip_or_switch_sbd_control`.
  - Xuất `splits.json` (đường dẫn tương đối ảnh/mask cho `dev`, `train_final`, `val`, `voc_train_964_voc_mask`, `voc_train_964_aug_mask`, và `sbd_only_964` — lấy ngẫu nhiên theo `seed=42` từ `train_final − voc_train_rem` để dự phòng nhánh `skip_or_switch_sbd_control`), `dev.txt`, `train_final.txt`, `val.txt`.
- **P0.7 `copy_to_temp.py`:** nếu đang ở Kaggle (`/kaggle/input`) và có `--force` hoặc `GPU util < 70%` thì đồng bộ dataset sang `/kaggle/temp/voc_sbd` kèm kiểm tra dung lượng trống và log thời gian; có `--dry-run`. Test bằng thư mục tạm.
- **P0.8 Fixture và test dữ liệu:** `make_synthetic_voc.py` sinh `trainaug`, `VOC train`, `VOC val`, `SegmentationClass` có `255`, `SegmentationClassAug` có cả trường hợp giống và khác. `test_data_integrity.py` kiểm tra: 4 assert (kèm negative test cố tình chèn rò rỉ hoặc xóa `255`); D5 (ứng viên ít hơn `dev_size` thì lỗi, mọi mask dev có 255, mọi lớp có trong ứng viên đều có mặt trong dev); rẽ nhánh `data_audit_report.json` cho cả hai kết quả và tồn tại `sbd_only_964` không giao với `voc_train_rem` hay `dev`.
- **P0.9 `test_configs_offline.py`:** dựng `SegformerConfig` từ hai file JSON và `models.yaml` load hợp lệ khi offline.

**DoD Phase 0:**

```bash
ruff check .
python scripts/check_env.py
pytest -q tests/
```

**Commit:** `git commit -m "chore(setup): repo layout, offline configs, data integrity pipeline"`

## Phase 1: Core Engine `seg_core/`

**Scope:** `seg_core/constants.py`, `transforms.py`, `dataset.py`, `models.py`, `losses.py`, `inference.py`, `postprocess.py`, `metrics.py`, `evaluate.py`; `tests/test_transforms.py`, `test_dataset.py`, `test_models_losses.py`, `test_metrics.py`, `test_postprocess.py`, `test_inference_reference.py`, `test_static_guards.py`.

- **P1.1 `constants.py`:** `VOC_CLASSES` (21 tên, `0: background` … `20: tv/monitor`), `VOC_COLORMAP` (21×3 `uint8` chuẩn VOC), `IGNORE_INDEX = 255`, `IMAGENET_MEAN = (0.485, 0.456, 0.406)`, `IMAGENET_STD = (0.229, 0.224, 0.225)`.
- **P1.2 `transforms.py` (cấm `SegformerImageProcessor`):**
  - `_build_pad_if_needed(h, w)` kiểm tra signature `A.PadIfNeeded` để truyền `fill_mask=255` (2.x) hoặc `mask_value=255` (1.x), `border_mode=cv2.BORDER_CONSTANT`, pad ảnh bằng 0, `position='center'`.
  - Train Full Aug ($S \in \{256, 384, 512\}$): `LongestMaxSize(S)` → `RandomScale(scale_limit=(-0.5, 1.0))` (tương ứng $0.5\times$–$2.0\times$; không viết `(0.5, 2.0)`) → `PadIfNeeded(S, S)` → `RandomCrop(S, S)` → `HorizontalFlip(p=0.5)` (cấm `VerticalFlip`) → quang trắc chỉ áp lên ảnh (`RandomBrightnessContrast` hoặc `ColorJitter`, `GaussianBlur`) → `Normalize` → `ToTensorV2`.
  - Train Basic Aug (ablation): `LongestMaxSize(S)` → `PadIfNeeded(S, S)` → `HorizontalFlip(p=0.5)` → `Normalize` → `ToTensorV2`.
  - Eval: `LongestMaxSize(S)` → pad center → `Normalize` → `ToTensorV2`; trả tensor `(3, S, S)` và `PadMeta(orig_h, orig_w, resized_h, resized_w, pad_top, pad_bottom, pad_left, pad_right)`. Bổ sung **runtime self-check bằng mask sentinel kích thước lẻ** (ví dụ `121×199`) ngay khi dựng transform eval để khẳng định `PadMeta` khớp tuyệt đối vị trí pad của phiên bản Albumentations đang chạy (bắt lỗi lệch 1 px ngay lúc chạy trên Kaggle nếu khác phiên bản local). Không bao giờ resize mask GT trong eval.
  - `seed_transform(tf, seed)` theo D11 (dùng `set_random_seed` nếu có, ngược lại seed `random` và `numpy`).
- **P1.3 `dataset.py`:** ảnh qua PIL `.convert('RGB')` → NumPy; mask giữ mode `P`/`L` → `np.array(..., dtype=np.uint8)` (D1), assert giá trị thuộc `{0..20, 255}`. `VOCSegmentationDataset` có `set_epoch(epoch, rollback_count=0)` và seed riêng từng mẫu bằng `int(np.random.SeedSequence([seed, epoch, idx, rollback_count]).generate_state(1)[0])` theo D11; hàm collate ép mask `.long()`.
- **P1.4 `models.py`:** `build_model(model_name, num_classes=21, init='random', pretrained_dir=None, configs_dir='configs', checkpoint_path=None)` theo D9.
  - `segformer_b0`, `segformer_b2`: dựng từ `SegformerConfig.from_json_file` với `SegformerForSemanticSegmentation(config)` (không gọi HF Hub khi `init='random'` hoặc `'local'`); khi `init='local'`, nạp encoder `pretrained/segformer_<b0|b2>_encoder.pt` và **assert khóa thiếu chỉ đúng tập `decode_head.*`** (để `decode_head` luôn khởi tạo mới theo `torch.manual_seed(seed)`). Wrapper `forward(pixel_values)` luôn trả tensor logits `(B, 21, h, w)` (không truyền `labels`).
  - `unet_r34` (`smp.Unet('resnet34')`), `deeplabv3plus_r50` (`smp.DeepLabV3Plus('resnet50', encoder_output_stride=16)`), `unet_mit_b2` (`smp.Unet('mit_b2')`, tự kiểm tra hỗ trợ và chuyển `mit_b1` kèm ghi chú nếu cần): `encoder_weights=None` khi `init != 'online'`; khi `init='local'`, nạp `pretrained/<model>_encoder.pt` vào `model.encoder`.
  - `checkpoint_path`: nạp bằng `torch.load(..., map_location='cpu', weights_only=True)`.
  - `get_param_groups(model, encoder_lr, decoder_lr, weight_decay=0.01)`: SegFormer lấy `segformer.*` làm encoder và `decode_head.*` làm decoder; `smp` lấy `encoder.*` làm encoder, phần còn lại là decoder. Hai nhóm rời nhau và phủ 100% tham số.
- **P1.5 `losses.py`:** `CombinedCEDiceLoss` và `FocalDiceLoss` theo D3. Trong `forward(logits, targets)`: nếu kích thước khác nhau thì upsample bilinear `logits` (`align_corners=False`) về `targets`; ép `logits.float()` trước CE (`ignore_index=255`) và Dice; mask `valid = targets != 255`. `loss_type` hỗ trợ `ce`, `ce_dice`, `focal_dice`.
- **P1.6 `inference.py`:** `predict_probs(model, image_np, eval_size=512, device='cuda', use_fp16=False, use_tta=False)`: transform + `PadMeta` → forward trong `torch.inference_mode()` (autocast FP16 nếu `use_fp16` và có CUDA) → nếu logits ở `H/4` thì upsample bilinear về `(S, S)` → cắt pad theo `PadMeta` → upsample bilinear về `(orig_h, orig_w)` → ép `float32` → `softmax(dim=1)`. Nếu `use_tta`: lật ngang ảnh gốc, lặp lại, lật ngược bản đồ xác suất rồi lấy trung bình hai bản.
- **P1.7 `postprocess.py`:** `filter_connected_components(probs, min_area_pct=0.1)` với `probs` `(21, H, W)` float32. `pred = probs.argmax(0)`; lớp xác suất cao thứ hai tính tiết kiệm bộ nhớ: sao chép `probs`, gán giá trị rất nhỏ tại kênh `pred` bằng `np.put_along_axis` rồi `argmax(0)`. `min_pixels = (min_area_pct / 100) × H × W`. Với mỗi lớp `c` trong `1..20`: `cv2.connectedComponentsWithStats((pred == c).astype(np.uint8), connectivity=8)`; thành phần có `area < min_pixels` thì gán lại bằng lớp cao thứ hai tại vị trí đó (không gán cứng về 0). Trả `filtered_pred` và thống kê số thành phần/pixel đã lọc.
- **P1.8 `metrics.py`:** `compute_confusion_matrix` (`np.bincount`, `(21, 21)` `int64`, bỏ `255`); `metrics_from_confusion_matrix` (per-class IoU, mIoU, per-class Dice, mDice, PA theo D2); `compute_trimap_confusion_matrix(pred, target, width)` với $w \in \{5, 10, 15\}$ (giãn vùng `target == 255` bằng `cv2.dilate`, chỉ giữ pixel `(target != 255) & dilated_void`); `bootstrap_miou_ci(per_image_cms, n_resamples=1000, seed=42)` và `paired_bootstrap_delta_ci(cms_a, cms_b, n_resamples=1000, seed=42)` (cùng tập chỉ số ảnh cho A và B, cộng dồn ma trận mỗi lượt, trả `mean_delta, ci_low_2_5, ci_high_97_5, excludes_zero`).
- **P1.9 `evaluate.py` (D13):** `run_eval(model, items, eval_size, device, fp16, use_tta, postprocess_cfg=None, save_masks_dir=None)` trả `per_image_cm_raw` và `per_image_cm_post` (nếu có cấu hình) dạng `(N, 21, 21)`; raw dùng lượt suy luận gốc, TTA tái dùng lượt đó cộng lượt lật. Khi truyền `save_masks_dir`, lưu tách biệt vào `masks_raw/` và `masks_post/`.
- **P1.10 Test:**
  - `test_transforms.py`: mọi pixel pad của mask sau transform bằng `255` (đối chiếu `PadMeta` bằng mask sentinel trên cả kích thước chẵn `120×200` lẫn lẻ `121×199`); mask `uint8`; không có `VerticalFlip`; tập nhãn mask giữ nguyên `{0..20, 255}`; `RandomScale` nằm trong `[0.5×, 2.0×]`; `seed_transform` tái lập được.
  - `test_dataset.py`: cùng `(seed, epoch, idx, rollback_count)` cho đầu ra giống hệt, khác `epoch` hoặc `rollback_count` cho đầu ra khác; mask `uint8` trong dataset và `long` sau collate.
  - `test_models_losses.py`: khởi tạo `init='random'` cả 5 kiến trúc khi offline, kiểm tra shape logits; test nạp `init='local'` với file encoder giả lập khẳng định `decode_head` khác nhau giữa hai `torch.manual_seed` khác nhau và khóa thiếu chỉ đúng `decode_head.*`; `get_param_groups` tách rời và phủ đủ tham số; loss nhận logits FP16 không sinh `NaN`/`Inf`; đổi giá trị logits tại pixel `255` không làm đổi loss; các ca Dice theo D3.
  - `test_metrics.py`: (1) dự đoán toàn nền cho $\text{mIoU} = \frac{\text{valid\_bg\_pixels} / \text{total\_valid\_pixels}}{K}$ với $K$ là số lớp có mặt trong GT, tính độc lập từ GT; (2) dự đoán trùng GT cho $\text{mIoU} = 100\%$ kể cả khi có pixel `255`; (3) khớp `torchmetrics.MulticlassJaccardIndex(num_classes=21, average='none', ignore_index=255)` trên 20 ảnh ngẫu nhiên theo quy ước D2 (chú ý thứ tự `(preds, target)`); (4) `compute_trimap_confusion_matrix` và `paired_bootstrap_delta_ci`.
  - `test_postprocess.py`: đốm nhiễu `< 0.1%` nằm trong vật thể lớp `15` (person) được gán về `15`, không thành lỗ nền `0`; thành phần lớn không bị đụng tới.
  - `test_inference_reference.py`: trên ảnh không vuông (`121×199` và `300×150`, $S = 128$) với mô hình nhỏ seed cố định, `predict_probs` khớp bản tham chiếu viết độc lập bằng torch thuần trong sai số `1e-5` ở CPU FP32; kết quả TTA bằng trung bình tính tay hai lượt.
  - `test_static_guards.py`: kiểm tra tĩnh (bằng Python thuần, chạy trên mọi OS) xác nhận không có `SegformerImageProcessor` trong `seg_core/` và các script không định nghĩa lại hằng số/bảng màu của `seg_core/`.

**DoD Phase 1:**

```bash
ruff check .
pytest -q tests/
```

**Commit:** `git commit -m "feat(core): unified seg_core engine with AMP-safe losses, TTA, CC postprocess, unit tests"`

## Phase 2: Training Harness, chịu lỗi, `runs.json` và test đường găng

**Scope:** `runs.json`, `seg_core/runs_io.py`, `seg_core/checkpoint.py`, `seg_core/hf_sync.py`, `train.py`, `scripts/launch_dual_t4.py`, `scripts/smoke_test.py`, `scripts/merge_runs.py`, `scripts/validate_runs.py`; `tests/test_runs_spec.py`, `test_runs_io.py`, `test_amp_nan_rollback.py`, `test_fault_tolerance.py`, `test_smoke_launch.py`.

- **P2.1 `runs.json` và `validate_runs.py`:** sinh `runs.json` dạng `{defaults, runs: [19 mục]}` đúng mục 2. `validate_runs.py` kiểm tra: đủ 19 `run_id` duy nhất, `parent_run_id` (nếu không `null`) tồn tại, `bm_segformer_b2_best_recipe` có `group = week1_confirm` và `parent_run_id = null`, hai `ft2_*` có `epochs = 8` và `warmup_epochs = 1`, đủ trường bắt buộc sau khi gộp `defaults`.
- **P2.2 `runs_io.py` và `merge_runs.py` (D6):** `load_spec()`, `resolve_run(run_id)` (gộp `defaults`), `read_state` / `write_state` atomic, thư mục artifacts lấy từ `--artifacts-dir` hoặc `SEG_ARTIFACTS_DIR`. `merge_runs.py --state-dirs A B` gộp spec với nhiều thư mục state thành `runs_merged.json`; khi hai nguồn cùng có một `run_id`, ưu tiên state có `last_epoch` lớn hơn và in cảnh báo.
- **P2.3 `checkpoint.py`:**
  - `save_checkpoint_atomic(obj, filepath)`: mở `f'{filepath}.tmp'`, `torch.save(obj, f)`, `f.flush()`, `os.fsync(f.fileno())`, rồi `os.replace`. Khi khởi động xóa mọi `.tmp` sót lại.
  - `last.pt` chứa `model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `best_miou`, `nan_rollbacks`, `lr_scale`, `rng_python`, `rng_numpy`, `rng_torch_cpu`, `rng_torch_cuda`, `elapsed_wall_sec`. `best.pt` chỉ chứa `model.state_dict()`.
  - `load_checkpoint_for_resume(...)` khôi phục toàn bộ trạng thái kể cả RNG và `lr_scale`; nếu đĩa chưa có `last.pt` thì tải `last_sync.pt` từ HF Hub private.
- **P2.4 `hf_sync.py`:** `HfApi` với `HF_TOKEN` từ biến môi trường (hoặc Kaggle/Colab Secrets).
  - `sync_snapshot_async(last_pt_path, repo_id, run_id)`: copy `last.pt` sang `last_sync.pt` rồi đẩy trong `threading.Thread` nền; kích hoạt mỗi 4–5 epoch hoặc mỗi 30–45 phút.
  - `sync_best_async(...)`: đẩy ngay khi `dev mIoU` lập kỷ lục mới.
  - `download_best_from_hub(parent_run_id, dest)`: tải `best.pt` của run cha cho các run `ft2_*` khi đĩa cục bộ chưa có (khác phiên Kaggle).
  - `finalize_and_join(squash=False)`: bắt buộc `upload_thread.join()` trước khi thoát; khi run `done` gọi `api.super_squash_history(repo_id=repo_id, repo_type='model')`.
  - Có `dry_run=True` / `offline=True` cho test local.
- **P2.5 `train.py`:**
  - Tham số: `--run-id`, `--resume`, `--max-wall-hours 11.0`, `--data-dir`, `--artifacts-dir`, `--init {random,local,online}`, `--pretrained-dir`, `--dry-run-sync`, `--allow-batch4-fallback`, `--allow-sbd-control-fallback`, `--num-workers`.
  - Đọc cấu hình qua `resolve_run(run_id)`; `epochs = null` thì raise lỗi. Ghi `lib_versions`, `platform`, `gpu_name` vào `state.json` ngay khi bắt đầu.
  - **Bắt buộc gọi `torch.manual_seed(seed)` trước `build_model`** (D9). Khởi tạo `DataLoader` với **`persistent_workers=False`** (D11).
  - Run `ft2_*`: đọc `data_audit_report.json`. Nếu `two_stage_finetune_decision == "skip_or_switch_sbd_control"` thì mặc định đánh `status = skipped` và thoát mã `0` kèm thông báo rõ ràng; chỉ chạy khi có cờ `--allow-sbd-control-fallback` (dùng split `sbd_only_964` cho nhánh đối chứng). Khi chạy, nạp `best.pt` của `parent_run_id` (từ đĩa hoặc `download_best_from_hub`), dùng LR `6e-6 / 6e-5`, `warmup_epochs = 1` và `mask_source` đúng spec.
  - `AdamW(betas=(0.9, 0.999), weight_decay=0.01)` với differential LR; scheduler **`LambdaLR` step theo optimizer step** (Linear Warmup theo `warmup_epochs` → Polynomial Decay `power=1.0`, nhân kèm biến động `lr_scale` theo D4).
  - Vòng lặp AMP: `torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp)`; `loss = loss / accum_steps`; `scaler.scale(loss).backward()`; đủ `accum_steps` thì `scaler.unscale_(optimizer)` → `clip_grad_norm_(model.parameters(), 1.0)` → lưu `old_scale = scaler.get_scale()` → `scaler.step(optimizer)` → `scaler.update()` → chỉ gọi `scheduler.step()` nếu `scaler.get_scale() >= old_scale` (không bị skip) → `optimizer.zero_grad(set_to_none=True)`.
  - Chống OOM và NaN: kiểm tra cứng `batch_size >= 8` (BatchNorm trong decoder). Cờ `--allow-batch4-fallback` **chỉ được phép dùng cho `segformer_b0` hoặc `segformer_b2`** (raise `ValueError` nếu dùng cho `unet_r34`, `deeplabv3plus_r50`, `unet_mit_b2`), tự động ép `batch_size = 4, accum_steps = 4` (giữ nguyên effective batch size = 16) và ghi `batch_size=4x4_oom_fallback` vào `recipe_deviation` của state. Gọi `torch.cuda.empty_cache()` trước mỗi lần đánh giá dev. Xử lý NaN và restart epoch theo D4 & D11.
  - Đánh giá dev mỗi epoch qua `seg_core/evaluate.py` (D13); cập nhật `best.pt` và state khi `dev mIoU` lập kỷ lục. Ghi log mỗi epoch dạng JSONL. Ghi `last.pt` bản epoch 0 trước step đầu tiên (D4).
  - Auto-stop: cuối mỗi epoch nếu `time.monotonic() - start >= max_wall_hours * 3600` thì lưu `last.pt`, copy sang `last_sync.pt`, upload lần cuối, `upload_thread.join()`, thoát mã `0` và giữ `status = running` để phiên sau resume. Run hoàn tất thì `status = done` và `finalize_and_join(squash=True)`. Lỗi không phục hồi thì thoát mã khác 0 và `status = failed`.
- **P2.6 `launch_dual_t4.py`:** nhận `--gpu0-runs a,b` và `--gpu1-runs c,d`; mỗi GPU chạy tuần tự danh sách của nó trong một tiến trình con riêng với `CUDA_VISIBLE_DEVICES=0` hoặc `1`, ép `num_workers=2`, log riêng, trả mã thoát tổng hợp. Có `--dry-run` in ra lệnh sẽ chạy.
- **P2.7 `smoke_test.py`:** chạy đúng 50 iteration trên `segformer_b0` hoặc `unet_r34` (hỗ trợ `--synthetic --device cpu`); đo `it/s`, Peak VRAM (`torch.cuda.max_memory_allocated()`), GPU utilization qua NVML/`nvidia-smi` (không có thì `null`); in khuyến nghị bật `copy_to_temp.py` nếu `GPU util < 70%`; ước lượng thời gian có buffer +25–30%. Kết quả ghi vào `artifacts/smoke_report.json`.
- **P2.8 Test:**
  - `test_runs_spec.py`: đúng 19 run, id khớp mục 2, seed s1/s2/s3 = 42/43/44, 8 run `ab_b0_*` cùng `model_name = segformer_b0`, `bm_segformer_b2_best_recipe` có `group = week1_confirm` và `parent_run_id = null`, hai `ft2_*` có `epochs = 8`, `warmup_epochs = 1` và `parent_run_id`.
  - `test_runs_io.py`: ghi atomic không để sót `.tmp`; `merge_runs.py` gộp đúng từ hai thư mục state; mọi test dùng `tmp_path`.
  - `test_amp_nan_rollback.py`: (a) 1 step loss NaN thì bỏ step, không rollback; (b) 3 step liên tiếp thì rollback đúng trọng số `last.pt`, `lr_scale = 0.5`, **xác nhận LR sau các lần `scheduler.step()` tiếp theo vẫn giữ đúng hệ số 0.5× (không bị ghi đè)**, `nan_rollbacks = 1`, và thứ tự batch của epoch restart khác trước rollback; (c) hơn 5 rollback thì `status = failed`.
  - `test_fault_tolerance.py`: Kill-and-Resume trên dữ liệu synthetic (CPU, thử `num_workers = 0` và `2`): chạy liền 2 epoch so với chạy 1 epoch, dừng, resume sang epoch 2; sai khác loss từng step của epoch 2 `< 1e-5` và trọng số cuối khớp trong `1e-6`. Test atomic save; mock HF sync: `upload_thread.join()` được gọi khi chạm auto-stop giả lập, `super_squash_history()` được gọi khi run `done`.
  - `test_smoke_launch.py`: `launch_dual_t4.py --dry-run` sinh đúng `CUDA_VISIBLE_DEVICES` và `num_workers=2`; `smoke_test.py --synthetic` exit 0; guard `batch_size >= 8` hoạt động, `--allow-batch4-fallback` chỉ cho phép trên `segformer_b0`/`segformer_b2` (lỗi trên `unet_r34`), tự đặt `4×4` và ghi `recipe_deviation`; kiểm tra nhánh `skip_or_switch_sbd_control` bỏ qua `ft2_*` đúng quy tắc.

**DoD Phase 2:**

```bash
ruff check .
python scripts/validate_runs.py runs.json
python scripts/smoke_test.py --synthetic --iters 50 --device cpu
pytest -q tests/
```

**Commit:** `git commit -m "feat(train): fault-tolerant AMP harness, 19-run spec, per-run state, HF sync, resume tests"`

## Phase 3A: `eval.py` (dev/val), Dependency Gate và `resolve_ft2_parent.py`

**Scope:** `eval.py`, `scripts/check_dependency_gate.py`, `scripts/apply_gate_decision.py`, `scripts/resolve_ft2_parent.py`; `tests/test_eval_core.py`, `tests/test_dependency_gate.py`.

- **P3A.1 `eval.py` lõi:** tham số `--run-id --split {dev,val} --data-dir --artifacts-dir --device --fp16`; nạp `best.pt` qua `build_model(checkpoint_path=...)`.
  - Trong một vòng suy luận duy nhất trên ảnh gốc (`LongestMaxSize(S)` → pad → infer → cắt pad → upsample về `(H_orig, W_orig)`): lấy `probs_raw` từ lượt gốc, tái dùng lượt đó cộng lượt lật ngang để có `probs_tta`, rồi hậu xử lý theo `locked_postprocess.json`. Tính và lưu hai bộ `per_image_cm_raw.npy` và `per_image_cm_post.npy` kích thước `(N, 21, 21)` vào `artifacts/runs/<run_id>/eval_<split>/`, cùng `summary.json` và mặt nạ dự đoán PNG `uint8` tách rõ hai thư mục `masks_raw/` và `masks_post/`.
  - `--split dev`: nếu chưa có `locked_postprocess.json` thì chỉ xuất bản `raw` (`post = null`, chỉ lưu `masks_raw/`).
  - `--split val`: theo D8 (thư mục tạm, `.val_in_progress`, cờ `voc_val_evaluated` chỉ đặt sau khi chạy xong, `--force-reeval-audit`); bắt buộc có `locked_postprocess.json`.
  - Chỉ import bảng màu, transform, inference, post-process, metric, evaluate từ `seg_core/`.
- **P3A.2 `check_dependency_gate.py` (D12):**
  - Kiểm tra đồng nhất cụm Ablation B0: cả 8 run có cùng `platform`, `gpu_name`, `lib_versions` trong `state.json`; lệch thì báo lỗi ngay.
  - Đọc `eval_dev/per_image_cm_raw.npy` của các run B0, chạy `paired_bootstrap_delta_ci` và áp hai điều kiện của D12.
  - Xuất `artifacts/gate_decision.json`: từng bài ablation với `delta`, CI, kết quả hai điều kiện; recipe được chọn; `use_best_recipe`; lý do; và `next_action`.
- **P3A.3 `apply_gate_decision.py`:** đọc `gate_decision.json`, ghi recipe vào mục `bm_segformer_b2_best_recipe` của `runs.json`; nếu `use_best_recipe = false` thì đánh run này `skipped` trong state (không đụng tới `parent_run_id` của `ft2_*` ở bước này).
- **P3A.4 `resolve_ft2_parent.py` (D12):** chạy sau khi `bm_segformer_b2_s1` và `bm_segformer_b2_best_recipe` (nếu không `skipped`) đều đã chấm `dev`; chọn run có `best_dev_miou` cao hơn (nếu `best_recipe` bị `skipped` thì chọn `bm_segformer_b2_s1`) và cập nhật cố định `parent_run_id` cho cả hai run `ft2_*` trong `runs.json`, ghi log quyết định vào `artifacts/ft2_parent_decision.json`.
- **P3A.5 Test:**
  - `test_eval_core.py` (checkpoint dummy, dữ liệu synthetic): `per_image_cm` có shape `(N, 21, 21)` cho cả `raw` và `post`, lưu đủ `masks_raw/` và `masks_post/`; khóa val: lần 1 thành công đặt cờ, lần 2 bị từ chối; crash giả lập (còn `.val_in_progress`, cờ `false`) thì cho chạy lại; `--force-reeval-audit` chạy được kèm log cảnh báo; thiếu `locked_postprocess.json` thì `--split val` báo lỗi.
  - `test_dependency_gate.py`: nhánh qua gate; nhánh trượt vì CI chứa 0; nhánh trượt vì `delta <= max − min`; nhánh `delta < 0`; nhánh phát hiện trộn Kaggle/Colab; nhánh ghép nhiều yếu tố thành recipe; `apply_gate_decision.py` và `resolve_ft2_parent.py` ghi đúng trên bản sao `runs.json` trong `tmp_path` (gồm cả nhánh `best_recipe` thắng, thua và `skipped`).

**DoD Phase 3A:**

```bash
ruff check .
pytest -q tests/
```

**Commit:** `git commit -m "feat(eval): dev/val evaluator with single-pass val lock, dependency gate, and ft2 parent resolver"`

### Checkpoint Go/No-Go (18h00 07/12)

Đạt khi Phase 0, 1, 2, 3A đều có commit, `ruff check .` và `pytest -q tests/` xanh toàn bộ, và `PROGRESS.md` không còn task `BLOCKED`.

## Phase 3B: Tune hậu xử lý, aggregate, tốc độ và 4 bộ hình (Track B)

**Scope:** `scripts/tune_postprocess.py`, `eval.py --aggregate-benchmark`, `scripts/benchmark_speed.py`, `plot.py`; `tests/test_tune_postprocess.py`, `test_aggregate.py`, `test_benchmark_speed.py`, `test_plots.py`.

- **P3B.1 `tune_postprocess.py` (chỉ chạy trên `internal dev`):**
  - Truyền `--split val` thì ném `ValueError` ngay. Tự nạp `best.pt` của `bm_segformer_b2_s1` (D7) để suy luận trực tiếp trên `dev`.
  - Đánh giá tuần tự: `argmax` gốc → `H-Flip TTA` → `TTA + CC filter` với `min_area_pct ∈ {0.05, 0.1, 0.25, 0.5}`.
  - Lập bảng biến thiên IoU của hai lớp nhỏ `bottle` và `bird` so với bản TTA gốc. Chỉ chọn `use_cc_filter = true` khi mIoU dev tăng và IoU `bottle`, `bird` không giảm quá **0.5 điểm phần trăm**. Hòa thì chọn cấu hình đơn giản hơn.
  - Nhánh tùy chọn `--enable-densecrf`: bọc `try: import pydensecrf`; không cài được thì bỏ qua kèm cảnh báo; nếu có thì chỉ chạy trên đúng 200 ảnh cố định lấy từ dev.
  - Xuất `artifacts/locked_postprocess.json` gồm `use_tta`, `use_cc_filter`, `min_area_pct`, `tuned_on_run`, `split`, `n_images`.
- **P3B.2 Aggregate (`eval.py --aggregate-benchmark`), chạy hoàn toàn trên CPU:**
  - Tính Trimap mIoU với $w \in \{5, 10, 15\}$ từ `masks_raw/` và `masks_post/`; Bootstrap CI 95% (1,000 lần, seed 42) và ma trận Bootstrap CI 95% ghép cặp giữa các mô hình.
  - Quy tắc báo cáo theo số seed $n$: với $n < 3$ (các mô hình có đúng 2 seed) xuất từng giá trị mIoU và trung bình, đặt `std = null`; với $n = 3$ (B0 chuẩn) tính độ lệch chuẩn mẫu (`ddof = 1`) và `range = max - min`.
  - Schema `benchmark.json` ổn định để `app.py` đọc tự động: `meta` (phiên bản thư viện, ngày); `main_table` (4 mô hình nền 40 epoch; mỗi dòng có `row_id`, `label`, `run_ids`, nhánh `raw: {miou_per_seed, miou_mean, std, ci95_low, ci95_high, mdice, per_class_dice, pa, trimap_miou, per_class_iou}`, nhánh `post: {...}`, và `speed`); `extra_rows` (`U-Net MiT-B2`, `SegFormer-B2 + Best Recipe` nếu có, `SegFormer-B2 + Fine-tune 2 giai đoạn` và run đối chứng cùng nguồn mask, kèm `parent_run_id`); `ablation_b0` (8 dòng kèm $\Delta$ so với base và `range` của 3 seed); `paired_ci_matrix`.
- **P3B.3 `benchmark_speed.py`:** chạy trên 1 GPU (`CUDA_VISIBLE_DEVICES=0`), ghi `gpu_name`, `torch_version`, `cuda_version`. Mỗi mô hình: `model.eval()`, `torch.inference_mode()`, batch 1, input `(1, 3, 512, 512)`, `warmup_iters = 60` (cấu hình 50–100), `measure_iters = 300` (cấu hình 300–500) bằng `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()`, riêng cho FP32 và FP16 (**bắt buộc gọi `torch.cuda.reset_peak_memory_stats()` tách riêng trước nhánh FP32 và trước nhánh FP16**). Tính params, **GFLOPs bằng `torch.utils.flop_counter.FlopCounterMode`** (ghi rõ trường `gflops_note: "FlopCounterMode FLOPs (~2x GMACs)"` để tránh lệch 2× khi so với bài báo dùng MACs), Peak VRAM, latency, FPS. Có chế độ `--smoke` chạy được trên CPU (3 warm-up, 5 timed, bỏ FP16) để test; số đo chính thức là bước **\[OWNER\]** trên T4.
- **P3B.4 `plot.py`:** `matplotlib.use('Agg')`, tham số `--dpi` (mặc định 300), `--branch {auto,post,raw}` (mặc định `auto`: dùng `post` khi có `masks_post/`, ngược lại `raw`, và **ghi rõ tên nhánh trên tiêu đề hình**), import bảng màu từ `seg_core/`.
  1. Hình 1: lưới 5 cột `[Ảnh gốc | GT (void 255 viền xám) | U-Net R34 | DeepLabv3+ R50 | SegFormer-B2]`, hàng dưới là Error Map (FP đỏ, FN xanh dương, bỏ qua vùng `255`).
  2. Hình 2: cột ngang Per-Class IoU 21 lớp, xếp thấp lên cao theo mô hình chính, so song song `DeepLabv3+ R50` và `SegFormer-B2`, có nhãn giá trị %.
  3. Hình 3: ma trận nhầm lẫn 21×21 chuẩn hóa theo hàng (đã lọc `255`), heatmap có số, khoanh nổi bật các cặp nhầm lẫn cao nhất tính từ dữ liệu, không hard-code.
  4. Hình 4: Top-6 ca thất bại nặng nhất trong `VOC val` theo IoU ảnh của SegFormer-B2, kèm Error Map và IoU; xuất `top6_failures.json` cho Demo.
- **P3B.5 Test:** `tune_postprocess` từ chối `val`, chạy đủ lưới trên dev synthetic và chọn đúng cấu hình theo ngưỡng 0.5 điểm phần trăm; aggregate đúng schema nhánh `raw`/`post` (có đủ `mdice`, `per_class_dice`, `pa`) và quy tắc `std` theo $n$; `benchmark_speed --smoke` exit 0 và có đủ trường `gflops` + `gflops_note`; `plot.py` sinh đủ 4 file PNG kích thước lớn hơn 0 (dpi thấp cho nhanh) và `top6_failures.json` hợp lệ.

**DoD Phase 3B:**

```bash
ruff check .
pytest -q tests/
```

**Commit:** `git commit -m "feat(eval): postprocess tuning, benchmark aggregation, FlopCounterMode speed benchmark, report plots"`

## Phase 4A: Demo Gradio `v3` (Track B)

**Scope:** `app.py`, `seg_core/demo_utils.py`, `tests/test_demo_app.py`.

- **P4A.1 `demo_utils.py` (tách ảnh người dùng và ảnh mẫu có GT):**
  - `preprocess_user_image(pil_img, max_side=1280)`: `ImageOps.exif_transpose` → `.convert('RGB')`; nếu `max(W, H) > 1280` thì thu nhỏ giữ tỉ lệ (bilinear), trả cờ `was_resized` cùng kích thước cũ/mới để giao diện thông báo.
  - Ảnh mẫu VOC có GT (`is_sample=True`) đọc nguyên bản như `eval.py`, không `exif_transpose`, không thu nhỏ, để bảo toàn parity.
  - Hàm render dùng chung `VOC_COLORMAP`: `render_overlay`, `render_background_removal` (mask cứng mặc định; tùy chọn alpha mềm từ softmax của lớp mục tiêu, xuất RGBA), `compute_area_legend` (% diện tích từng lớp), `render_gt_and_error_map` (viền xám vùng `255`, FP đỏ, FN xanh dương, IoU ảnh), `render_disagreement_map`.
- **P4A.2 `app.py`:** tách hàm dựng giao diện `create_demo(bundle_dir)` để `pytest` và `parity_test.py` import sạch không gây side-effect nạp model mức module; chỉ nạp model mức module khi chạy trực tiếp trên Space ZeroGPU (agent đối chiếu tài liệu ZeroGPU hiện hành cho cách phát hiện môi trường, không hard-code tên biến đoán mò). Gọi `demo.queue(default_concurrency_limit=1)` trước `demo.launch`.
  - `@spaces.GPU` bọc `try: import spaces` với decorator no-op dự phòng; nạp mô hình bằng `build_model(init='random', checkpoint_path=best.pt)` từ `configs/` cục bộ, `weights_only=True`.
  - **Nguồn trọng số linh hoạt (Offline + HF Release Repo):** ưu tiên đọc `best.pt` từ `bundle_dir`; nếu chưa có trên đĩa và `HF_HUB_OFFLINE != "1"` và có biến môi trường `HF_RELEASE_REPO_ID` thì tự tải qua `hf_hub_download(repo_id=..., filename=..., token=os.getenv("HF_TOKEN"))` (repo phát hành riêng, tách khỏi repo sync `last.pt`). Khi `HF_HUB_OFFLINE=1`, chạy 100% cục bộ không gọi mạng.
  - **Warm-up theo nền tảng:** khi chạy **Local / Colab / Kaggle** (không phải ZeroGPU), nạp sẵn và chạy warm-up (2 lượt dummy) cho các mô hình ngay khi khởi động; trên **ZeroGPU**, mặc định không warm-up và ghi nhãn *gồm khởi động*, chỉ chạy 1–2 lượt bỏ đi trong `@spaces.GPU(duration=25)` khi bật chế độ đo tốc độ.
  - Hỗ trợ 5 checkpoint của bảng chính; tự hiện thêm `SegFormer-B2 + Best Recipe` và `SegFormer-B2 + Fine-tune 2 giai đoạn` thành lựa chọn riêng có nhãn nếu có trọng số trong thư mục phát hành (không ghi đè bản nền).
  - Đọc `benchmark.json` tự động; thiếu số liệu thì hiển thị: *Chưa có số liệu chính thức — bản dựng thử nghiệm*.
  - Ba nhãn cảnh báo cố định: (1) tốc độ chỉ mang tính tham khảo (phụ thuộc thiết bị, số chính thức đo trên 1 GPU T4 cố định trong 1 phiên); (2) phạm vi nhận diện ngay dưới ô tải ảnh (chỉ 20 lớp VOC + nền, vật ngoài danh sách như laptop, cốc sẽ vào nền); (3) nhãn ảnh mẫu chọn lọc trên Thẻ 1 (ca tiêu biểu, hoặc ca thất bại chọn tự động theo IoU thấp nhất) kèm ghi chú mẫu không đại diện cho mIoU.
  - **Thẻ 1 (đơn mô hình, tách nền):** đầu vào là ảnh tải lên hoặc 6–8 ảnh mẫu (3–4 ca tiêu biểu và 3–4 ca từ `top6_failures.json`) kèm GT. Điều khiển: chọn mô hình, `alpha`, bật/tắt TTA, bật/tắt lọc CC kèm ngưỡng `%` (mặc định đọc từ `locked_postprocess.json`), hiện mask trước/sau lọc, chọn lớp tách nền và alpha mềm, chế độ đo tốc độ. Đo riêng `model_ms` (`torch.cuda.Event` hoặc `time.perf_counter` trên CPU) và `postprocess_ms`. Hiển thị overlay, ảnh tách nền, mask trước/sau lọc, chú giải màu kèm % diện tích, thẻ thông số (model ms, post-process ms, FPS, thiết bị, FP32/FP16, TTA, params, dòng tham chiếu mIoU VOC val ± CI 95%), và khung GT + Error Map + IoU khi chọn ảnh mẫu.
  - **Thẻ 2 (so sánh song song):** chọn 3–4 mô hình (mặc định U-Net R34, DeepLabv3+ R50, SegFormer-B2; tùy chọn thêm SegFormer-B0, U-Net MiT-B2), dùng chung thiết lập TTA và ngưỡng lọc với Thẻ 1. Toàn bộ suy luận tuần tự gói vào đúng 1 lần gọi `@spaces.GPU(duration=30)`. Hiển thị overlay ngang hàng, bảng đối chiếu (thời gian, số tham số, số lớp phát hiện đếm theo cùng ngưỡng lọc diện tích) và tùy chọn bản đồ bất đồng giữa 2 mô hình.
- **P4A.3 Test (`test_demo_app.py`):** tạo checkpoint dummy cho 3 mô hình trong `tmp_path`; gọi `create_demo(tmp_path)`; chạy logic Thẻ 1 (ảnh tải lên lớn hơn 1280 px có EXIF orientation, và ảnh mẫu có GT) và Thẻ 2 (so sánh tuần tự 3 mô hình kèm bản đồ bất đồng); xác nhận ảnh tải lên được xoay đúng và có cạnh dài không quá 1280 px, ảnh mẫu giữ nguyên kích thước gốc; `gr.Blocks` dựng xong không lỗi; không có kết nối mạng nào phát sinh.

**DoD Phase 4A:**

```bash
ruff check .
pytest -q tests/
```

**Commit:** `git commit -m "feat(demo): 2-tab Gradio v3 with create_demo factory, HF release loader, ZeroGPU fallback, and offline mode"`

## Phase 4B: Parity Test, release bundle, ZeroGPU (Track B)

**Scope:** `scripts/parity_test.py`, `scripts/export_release_bundle.py`, `requirements-zerogpu.txt`, `tests/test_parity.py`.

- **P4B.1 `parity_test.py`:** chạy trên cố định \~20 ảnh lấy từ `internal dev` (truyền `val` thì raise lỗi). Với từng mô hình riêng biệt, so đầu ra của `eval.py` (đường `seg_core.evaluate`) với hàm inference lõi của `app.py` (`is_sample=True`), cùng độ chính xác, cùng thiết lập TTA và lọc CC. Tính: (1) `pixel_agreement_pct` trên toàn bộ 20 ảnh; (2) sai khác tuyệt đối trên ma trận nhầm lẫn 21×21 cộng dồn; (3) `delta_miou` trên tập lớp có mặt. Tiêu chuẩn pass: cùng thiết bị và FP32 thì `pixel_agreement_pct == 100.0` và `np.array_equal(cm_eval, cm_demo)`; khác thiết bị hoặc FP16 thì `pixel_agreement_pct >= 99.9` và `abs(delta_miou) < 0.1` điểm phần trăm. Xuất `artifacts/parity_report_<target_env>.json` kèm `torch_version`, `gpu_name`, `device`, `precision`.
- **P4B.2 `export_release_bundle.py`:** tạo `release_bundle/` sạch gồm `best.pt` của từng mô hình hoàn chỉnh (tuyệt đối không có `last.pt` hay lịch sử LFS), `seg_core/`, `app.py`, `configs/`, `benchmark.json`, `locked_postprocess.json`, `requirements.txt`, `requirements-zerogpu.txt`, 6–8 ảnh mẫu kèm GT. Sinh `static_space/index.html` gọn nhẹ gắn lưới 5 cột, 4 bộ hình báo cáo và chỗ nhúng video dự phòng 2–3 phút.
- **P4B.3 `requirements-zerogpu.txt`:** lấy phiên bản `torch` và Python được ZeroGPU hỗ trợ từ tài liệu ZeroGPU hiện hành; nếu agent không có mạng thì tạo file tạm đánh dấu **\[CẦN XÁC NHẬN\]** và để owner điền (danh sách này thay đổi theo thời gian nên không hard-code từ trí nhớ).
- **P4B.4 Test (`test_parity.py`):** dùng checkpoint dummy khởi tạo ngẫu nhiên có seed và được nhiễu trọng số để dự đoán có ít nhất 3 lớp khác nhau trên 20 ảnh synthetic (test tự khẳng định điều này, tránh parity tầm thường); ít nhất 2 kiến trúc (`unet_r34` và `segformer_b0`); xác nhận khớp 100.0% từng pixel và ma trận nhầm lẫn 21×21 trùng khớp tuyệt đối trên cùng thiết bị FP32. Thêm test `export_release_bundle.py`: bundle không chứa `last.pt` và chứa đủ file liệt kê.

**DoD Phase 4B:**

```bash
ruff check .
pytest -q tests/
```

**Commit:** `git commit -m "feat(release): parity test, release bundle exporter, zerogpu requirements"`

## Checklist bàn giao cho Owner (vận hành trên hạ tầng thật)

1. **\[OWNER, Sáng Ngày 1 — 07/12\]** Trên cả 2 tài khoản Kaggle chính chủ của Thành viên A & B: kiểm tra số giờ GPU còn lại, ngày/giờ reset quota thực tế, **xác minh SĐT & bật Internet** trong Kaggle Settings; kiểm tra email xác thực và **tuổi tài khoản HF (> 30 ngày)** của cả 2 thành viên để chốt sớm kênh ZeroGPU.
2. **\[OWNER, có mạng\]** Chạy `scripts/fetch_pretrained.py`, đóng gói `pretrained/` (chỉ chứa encoder) thành Kaggle Dataset private và cấp quyền `Viewer` cho thành viên còn lại.
3. **\[OWNER, dữ liệu thật\]** Chạy `scripts/prepare_data.py --strict-counts` trên VOC 2012 + SBD, xác nhận 4 assert xanh, đọc `data_audit_report.json` để chốt cặp run `ft2_*` (nếu là `skip_or_switch_sbd_control` thì bỏ qua hoặc dùng cờ `--allow-sbd-control-fallback` với `sbd_only_964`). Đẩy bộ dữ liệu lên Kaggle Dataset private (`Viewer`).
4. **\[OWNER, trước 18h00 T2\]** Chạy `scripts/smoke_test.py` (50 iteration) trên Kaggle `T4×2`; nếu `GPU util < 70%` trên SegFormer-B0 hoặc U-Net R34 thì bật `scripts/copy_to_temp.py` ở đầu mỗi phiên. Chạy thử Kill-and-Resume 2 epoch với `HF_TOKEN` thật để xác nhận `last_sync.pt` và `upload_thread.join()` hoạt động.
5. **\[OWNER, tối T2 — Playbook #1b\]** Chạy Colab dry-run (~15 phút) kiểm tra thông code, tải Dataset, `HF_TOKEN`, ghi nhận `torch.cuda.get_device_name(0)` & `os.cpu_count()` (chỉ kiểm tra kỹ thuật sẵn sàng dự phòng, không benchmark tốc độ).
6. Trong khi train: sau mỗi run ablation B0 hoàn tất, chạy `eval.py --split dev --run-id <id>`; đủ 8 run thì chạy `check_dependency_gate.py` rồi `apply_gate_decision.py`.
7. Sau khi `bm_segformer_b2_s1` và `bm_segformer_b2_best_recipe` (nếu chạy) hoàn tất và chấm `dev`, chạy `scripts/resolve_ft2_parent.py` để chốt `parent_run_id` cho hai run `ft2_*`.
8. Chạy `scripts/tune_postprocess.py` (nạp thẳng `best.pt` của `bm_segformer_b2_s1` chạy trên `dev`) để sinh `locked_postprocess.json`. Chỉ sau đó mới chạy `eval.py --split val` cho từng run (đúng 1 lần mỗi run).
9. Dùng `scripts/merge_runs.py` gộp state của hai tài khoản; chạy `benchmark_speed.py` trên 1 GPU T4 cố định; chạy `eval.py --aggregate-benchmark` và `plot.py`.
10. Đẩy `best.pt` + `config.json` + `benchmark.json` lên **repo model phát hành riêng** trên HF Hub (tách khỏi repo private sync `last.pt`); chạy `parity_test.py` trên từng đích triển khai (Kaggle/Colab, ZeroGPU, offline local); dựng `release_bundle/` và kiểm thử Space ZeroGPU (nếu tài khoản HF đủ tuổi) cùng phương án Static Space, video dự phòng 2–3 phút và `HF_HUB_OFFLINE=1`.

## Phụ lục A: Các tham số đã chốt cho v2.2

| Mục | Giá trị đã chốt | Ghi chú |
| :-- | :-- | :-- |
| D3 công thức loss | `CE + 0.5 · Dice`; Focal $\gamma = 2.0$ | Thống nhất cho toàn bộ Benchmark & Ablation |
| D7 phạm vi `locked_postprocess.json` | Một cấu hình chung, tune bằng `bm_segformer_b2_s1` | `eval.py` luôn báo cáo cả `raw` và `post` |
| D12 baseline và cách ghép recipe | CI so với `ab_b0_base_s1`; điều kiện 2 so với trung bình 3 seed; ghép từng yếu tố thắng | Chốt `parent_run_id` cho `ft2_*` tách sang `resolve_ft2_parent.py` |
| Seed | `s1 = 42`, `s2 = 43`, `s3 = 44` | Dùng `np.random.SeedSequence` theo D11 |
| `epochs` và `warmup_epochs` của `ft2_*` | `epochs = 8`, `warmup_epochs = 1` | Nằm giữa khung 5–10 ep, tránh warmup lại quá lâu từ `best.pt` |
| Ngưỡng giảm IoU `bottle`/`bird` khi chọn CC filter | `0.5` điểm phần trăm | Bảo vệ lớp vật thể nhỏ |
| `requirements-zerogpu.txt` | **\[CẦN XÁC NHẬN\]** (nếu agent không có mạng) | Đối chiếu tài liệu ZeroGPU ở Phase 4B |

## Phụ lục B: Thay đổi từ v2.1 sang v2.2

| Điểm cập nhật từ v2.1 | Cách xử lý ở v2.2 |
| :-- | :-- |
| `bm_segformer_b2_best_recipe` gán nhầm `group = week2` | Đổi thành `group = week1_confirm` (thuộc 14 run cốt lõi Tuần 1, `Phiên A2`) và cập nhật `validate_runs.py` / `test_runs_spec.py` |
| Hai run `ft2_*` (8 ep) ăn mặc định `warmup_epochs = 2` | Chốt riêng `warmup_epochs = 1` cho `ft2_*` trong Mục 2 và Phụ lục A |
| `Train Basic Aug` có bước `RandomCrop(S, S)` thừa sau `PadIfNeeded(S, S)` | Gỡ `RandomCrop(S, S)` khỏi `Basic Aug` (P1.2) |
| Chưa đặc tả nhánh `skip_or_switch_sbd_control` của `ft2_*` và phạm vi `--allow-batch4-fallback` | `prepare_data.py` xuất thêm `sbd_only_964`; `train.py` mặc định `skipped` cho `ft2_*` khi gặp cờ (trừ khi bật `--allow-sbd-control-fallback`); khóa `--allow-batch4-fallback` chỉ cho `segformer_b0`/`segformer_b2` và tự ép `4×4` |
| Schema `benchmark.json` (P3B.2) thiếu `Dice/F1` và `PA`; `benchmark_speed.py` cần reset Peak VRAM riêng từng nhánh | Bổ sung `mdice`, `per_class_dice`, `pa` vào nhánh `raw`/`post` của `benchmark.json`; gọi `torch.cuda.reset_peak_memory_stats()` tách riêng cho FP32 và FP16 |
| `app.py` (P4A.2) thiếu tải `best.pt` từ HF release repo riêng và warm-up lúc khởi động cho Local/Colab/Kaggle | Thêm cơ chế `HF_RELEASE_REPO_ID` + `hf_hub_download` (vẫn giữ ưu tiên cục bộ & `HF_HUB_OFFLINE=1`); thêm warm-up 2 lượt lúc khởi động cho Local/Colab/Kaggle |
| Checklist Owner thiếu một số mốc hạ tầng từ Tài liệu E & F | Bổ sung bước kiểm tra Kaggle/HF sáng Ngày 1, Colab dry-run (~15 phút), và bước đẩy repo model phát hành riêng trên HF Hub |