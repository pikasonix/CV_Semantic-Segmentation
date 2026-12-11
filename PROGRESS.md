# PROGRESS.md — Trạng thái triển khai

## Phase 0: Repo, môi trường và toàn vẹn dữ liệu

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P0.1 | Cây thư mục, `AGENTS.md`, `PROGRESS.md`, `pyproject.toml`, `.gitignore`, `tests/conftest.py` | DONE | `ruff check .` -> `All checks passed!` | `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` trong `tests/conftest.py` |
| P0.2 | `requirements.txt` & `artifacts/env_local.json` | DONE | `.\.venv\Scripts\python.exe scripts/check_env.py` -> exit 0 | Pin `==` 15 gói (không gồm `torch`/`torchvision`) |
| P0.3 | Config offline (`models.yaml`, `segformer_b0/config.json`, `segformer_b2/config.json`) | DONE | `pytest -q tests/` -> `9 passed in 15.51s` | Theo D9 |
| P0.4 | `scripts/check_env.py` | DONE | `.\.venv\Scripts\python.exe scripts/check_env.py` -> exit 0 | `albu_major=2`, `pad_mask_kwarg=fill_mask`, `smp_supports_mit_b2=true` |
| P0.5 | `scripts/fetch_pretrained.py` [OWNER chạy] | DONE | `pytest -q tests/` (`test_fetch_pretrained_encoder_only_monkeypatch`) -> passed | Chỉ lưu encoder, không lưu `decode_head` |
| P0.6 | `scripts/prepare_data.py` | DONE | `pytest -q tests/` (`test_data_integrity.py`) -> passed | Đọc palette index, D5, 4 assert, `data_audit_report.json`, `sbd_only_964` |
| P0.7 | `scripts/copy_to_temp.py` | DONE | `pytest -q tests/` (`test_copy_to_temp_behavior`) -> passed | Kiểm tra `--dry-run`, ngưỡng GPU util, dung lượng trống |
| P0.8 | `tests/fixtures/make_synthetic_voc.py` & `tests/test_data_integrity.py` | DONE | `pytest -q tests/` -> `9 passed in 15.51s` | Ảnh không vuông 64–200 px, mask đủ lớp `0..20` và `255` |
| P0.9 | `tests/test_configs_offline.py` | DONE | `pytest -q tests/` -> `9 passed in 15.51s` | Chạy hoàn toàn offline (`HF_HUB_OFFLINE=1`) |

## Phase 1: Core Engine `seg_core/`

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P1.1 | `seg_core/constants.py` | DONE | `pytest -q tests/` -> `33 passed in 17.87s` | `VOC_CLASSES`, `VOC_COLORMAP`, `IGNORE_INDEX=255`, `IMAGENET_MEAN/STD` |
| P1.2 | `seg_core/transforms.py` | DONE | `pytest -q tests/test_transforms.py` -> passed | Không `SegformerImageProcessor`; `RandomScale(-0.5, 1.0)`; Basic Aug bỏ `RandomCrop`; sentinel `121x199` |
| P1.3 | `seg_core/dataset.py` | DONE | `pytest -q tests/test_dataset.py` -> passed | Mask `uint8` trong dataset, `.long()` trong collate; `SeedSequence([seed, epoch, idx, rollback_count])`; `persistent_workers=False` |
| P1.4 | `seg_core/models.py` | DONE | `pytest -q tests/test_models_losses.py` -> passed | 5 kiến trúc offline, assert khóa thiếu chỉ thuộc `decode_head.*`, `weights_only=True`, `get_param_groups` |
| P1.5 | `seg_core/losses.py` | DONE | `pytest -q tests/test_models_losses.py` -> passed | `ce`, `ce_dice`, `focal_dice`, ép `logits.float()`, an toàn FP16 |
| P1.6 | `seg_core/inference.py` | DONE | `pytest -q tests/test_inference_reference.py` -> passed | Cắt pad `PadMeta`, H-flip TTA, khớp bản tham chiếu torch thuần `< 1e-5` |
| P1.7 | `seg_core/postprocess.py` | DONE | `pytest -q tests/test_postprocess.py` -> passed | Thay thành phần nhỏ bằng lớp xác suất cao thứ 2 |
| P1.8 | `seg_core/metrics.py` | DONE | `pytest -q tests/test_metrics.py` -> passed | Khớp `torchmetrics` (`average='none'`, `nanmean` D2), trimap, paired bootstrap CI |
| P1.9 | `seg_core/evaluate.py` | DONE | `pytest -q tests/test_inference_reference.py` -> passed | Lưu `masks_raw/`, `masks_post/`, trả `(N, 21, 21)` cho raw & post |
| P1.10 | Bộ 7 test Phase 1 + static guards | DONE | `ruff check .` (`All checks passed!`) & `pytest -q tests/` (`33 passed in 17.87s`) | Đủ 7 file test P1.10 |

## Phase 2: Training Harness, chịu lỗi, `runs.json` và test đường găng

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P2.1 | `runs.json` (19 runs) & `scripts/validate_runs.py` | DONE | `python scripts/validate_runs.py runs.json` -> `OK: validated 19 runs` | `bm_segformer_b2_best_recipe` (`week1_confirm`, `parent_run_id=null`), `ft2_*` (`epochs=8`, `warmup_epochs=1`) |
| P2.2 | `seg_core/runs_io.py` & `scripts/merge_runs.py` | DONE | `pytest -q tests/test_runs_io.py` -> passed | Ghi atomic `state.json`, không sửa `runs.json`, `--artifacts-dir` / `SEG_ARTIFACTS_DIR` |
| P2.3 | `seg_core/checkpoint.py` | DONE | `pytest -q tests/test_fault_tolerance.py` -> passed | `save_checkpoint_atomic` (`flush`+`fsync`+`replace`), xóa `.tmp`, `last.pt` epoch 0, `best.pt` chỉ `state_dict` |
| P2.4 | `seg_core/hf_sync.py` | DONE | `pytest -q tests/test_fault_tolerance.py` -> passed | `last_sync.pt` nền, `upload_thread.join()`, `super_squash_history`, `download_best_from_hub`, không log `HF_TOKEN` |
| P2.5 | `train.py` | DONE | `pytest -q tests/test_amp_nan_rollback.py tests/test_fault_tolerance.py` -> passed | D9 seed trước `build_model`, D4 `LambdaLR` + `lr_scale` rollback, guard `batch_size>=8`, `ft2_*` skip/control, auto-stop |
| P2.6 | `scripts/launch_dual_t4.py` | DONE | `pytest -q tests/test_smoke_launch.py` -> passed | `CUDA_VISIBLE_DEVICES=0/1`, ép `num_workers=2`, `--dry-run` |
| P2.7 | `scripts/smoke_test.py` | DONE | `python scripts/smoke_test.py --synthetic --iters 50 --device cpu` -> exit 0 | 50 iters, đo VRAM/GPU util, khuyến nghị `copy_to_temp.py` nếu `<70%`, `smoke_report.json` |
| P2.8 | Bộ 5 test Phase 2 | DONE | `ruff check .` & `pytest -q tests/` -> `50 passed in 75.86s` | `test_runs_spec`, `test_runs_io`, `test_amp_nan_rollback`, `test_fault_tolerance`, `test_smoke_launch` |

## Phase 3A: `eval.py` (dev/val), Dependency Gate và `resolve_ft2_parent.py`

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P3A.1 | `eval.py` (lõi đánh giá `dev` / `val`) | DONE | `pytest -q tests/test_eval_core.py` -> passed | Import từ `seg_core/evaluate.py`, TTA tái dùng lượt gốc, khóa `val` 1 lượt (`.val_in_progress`, `voc_val_evaluated`, `--force-reeval-audit`) |
| P3A.2 | `scripts/check_dependency_gate.py` | DONE | `pytest -q tests/test_dependency_gate.py` -> passed | Kiểm tra đồng nhất `platform`/`gpu_name`/`lib_versions` 8 run B0, 2 điều kiện D12, ghép recipe đa yếu tố |
| P3A.3 | `scripts/apply_gate_decision.py` | DONE | `pytest -q tests/test_dependency_gate.py` -> passed | Cập nhật atomic `bm_segformer_b2_best_recipe` trong `runs.json` / đánh `skipped`, không đụng `ft2_*` |
| P3A.4 | `scripts/resolve_ft2_parent.py` | DONE | `pytest -q tests/test_dependency_gate.py` -> passed | Chốt `parent_run_id` cho `ft2_*` sau khi chấm `dev`, xuất `ft2_parent_decision.json` |
| P3A.5 | `tests/test_eval_core.py` & `tests/test_dependency_gate.py` | DONE | `ruff check .` (`All checks passed!`) & `pytest -q tests/` (`56 passed in 74.85s`) | Phủ đủ dev không/có `locked_postprocess`, khóa `val`, các nhánh gate & `resolve_ft2_parent` |

## Phase 3B: Tune hậu xử lý, aggregate, tốc độ và 4 bộ hình (Track B)

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P3B.1 | `scripts/tune_postprocess.py` | DONE | `pytest -q tests/test_tune_postprocess.py` -> passed | Chặn `--split val` (`ValueError`), lưới TTA + CC `{0.05, 0.1, 0.25, 0.5}`, bảo vệ `bottle`/`bird` <= 0.5 pp, `--enable-densecrf` tùy chọn, atomic `locked_postprocess.json` |
| P3B.2 | `eval.py --aggregate-benchmark` | DONE | `pytest -q tests/test_aggregate.py` -> passed | Trimap mIoU `w={5,10,15}`, Bootstrap CI 95% + `paired_ci_matrix`, `std=null` khi `n<3`, `ddof=1` + `range` khi `n=3`, `benchmark.json` |
| P3B.3 | `scripts/benchmark_speed.py` | DONE | `pytest -q tests/test_benchmark_speed.py` -> passed | `CUDA_VISIBLE_DEVICES=0`, tách `reset_peak_memory_stats()` FP32/FP16, `FlopCounterMode` + `gflops_note`, `--smoke` CPU |
| P3B.4 | `plot.py` | DONE | `pytest -q tests/test_plots.py` -> passed | `Agg` backend, `--branch {auto,post,raw}` ghi trên tiêu đề, 4 PNG (`fig1`..`fig4`) + `top6_failures.json` |
| P3B.5 | Bộ 4 test Phase 3B | DONE | `ruff check .` (`All checks passed!`) & `pytest -q tests/` (`63 passed in 113.52s`) | Đủ 4 file test P3B.5, toàn bộ Phase 0–3B xanh |

## Phase 4A: Demo Gradio `v3` (Track B)

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P4A.1 | `seg_core/demo_utils.py` | DONE | `pytest -q tests/test_demo_app.py` -> passed | `preprocess_user_image` (`exif_transpose`, bilinear `max_side=1280`), `load_sample_image_and_gt` (parity `eval.py`), `render_overlay`, `render_background_removal` (hard & soft RGBA), `compute_area_legend`, `render_gt_and_error_map`, `render_disagreement_map` |
| P4A.2 | `app.py` (Gradio `gr.Blocks`, 2 thẻ) | DONE | `pytest -q tests/test_demo_app.py` -> passed | `create_demo(bundle_dir)` factory, `run_single_inference` dùng chung Phase 4B, `SPACES_ZERO_GPU=1` check, `@spaces.GPU` fallback, `HF_RELEASE_REPO_ID` + `HF_HUB_OFFLINE=1`, 5 model chính + B2 variants tùy chọn, `benchmark.json`, 3 nhãn cảnh báo, Thẻ 1 & Thẻ 2 |
| P4A.3 | `tests/test_demo_app.py` | DONE | `ruff check .` (`All checks passed!`) & `pytest -q tests/` (`67 passed, 2 warnings in 133.10s`) | Test 3 model dummy, EXIF >1280px, ảnh mẫu GT `is_sample=True`, Thẻ 2 + disagreement map, không kết nối mạng (`HF_HUB_OFFLINE=1`) |

## Hotfix Kaggle T4x2 (sau Phase 4A)

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| HF-T4x2 | Chống deadlock OpenCV/DataLoader, `daemon=True` & `join(timeout=180.0)` trong `hf_sync`, `HF_SYNC_SKIP_SQUASH=1` & `try/except` squash, sync kèm `state.json`, watchdog trong `launch_dual_t4.py` | DONE | `ruff check .` (`All checks passed!`) & `pytest -q tests/` (`72 passed, 2 warnings in 130.61s`) | Sửa `train.py`, `seg_core/dataset.py`, `seg_core/hf_sync.py`, `scripts/launch_dual_t4.py`, bổ sung 5 test hồi quy trong `tests/test_dataset.py`, `tests/test_fault_tolerance.py`, `tests/test_smoke_launch.py` |

## Phase 4B: Parity Test, Release Bundle & ZeroGPU (Track B)

| Task ID | Mô tả | Trạng thái | Lệnh test gần nhất & kết quả | Ghi chú |
| :-- | :-- | :-- | :-- | :-- |
| P4B.1 | `scripts/parity_test.py` | DONE | `pytest -q tests/test_parity.py` -> `3 passed in 26.70s` | Chặn `--split val` (`ValueError`), giải đường dẫn `splits.json` tương đối/tuyệt đối, đối chiếu `seg_core.evaluate` vs `app.run_single_inference` (`is_sample=True`), tiêu chuẩn FP32 (`100.0%` & `cm_exact_equal`) & FP16/cross-device (`>=99.9%` & `abs(delta_miou_pp)<0.1`), xuất `parity_report_<target_env>.json` |
| P4B.2 | `scripts/export_release_bundle.py` | DONE | `pytest -q tests/test_parity.py` -> `3 passed in 26.70s` | Xuất `release_bundle/` sạch (chỉ `best.pt` các run `status == "done"`, chọn seed `val` tốt nhất ghi vào `release_manifest.json`, hậu kiểm cấm `last*.pt`/`*sync*`/cache), đồng bộ `samples/samples.json`, sinh `static_space/index.html` + 4 hình báo cáo + khung video dự phòng; cập nhật `.gitignore` thêm `static_space/` |
| P4B.3 | `requirements-zerogpu.txt` | DONE | `ruff check .` (`All checks passed!`) | Đối chiếu tài liệu HF ZeroGPU (hỗ trợ `torch >= 2.8.0` đến `2.13.0`, Python `3.10`/`3.12`, không pin `spaces` do nền tảng tự inject); giữ `# [CẦN XÁC NHẬN]` cho pin `torch`/`torchvision`/`sdk_version` tại thời điểm deploy Space thật |
| P4B.4 | `tests/test_parity.py` | DONE | `ruff check .` (`All checks passed!`) & `pytest -q tests/` (`75 passed, 2 warnings in 127.88s`) | 20 ảnh synthetic không vuông + `unet_r34` & `segformer_b0` nhiễu trọng số có kiểm soát (`>= 3` lớp dự đoán), kiểm tra `pixel_agreement_pct == 100.0`, `cm_exact_equal`, negative `--split val`, kiểm thử `export_release_bundle.py` + `app.create_demo(bundle_dir)` offline (`HF_HUB_OFFLINE=1`) |

## Danh sách [CẦN XÁC NHẬN]

- `requirements-zerogpu.txt` (P4B.3): Đối chiếu thực tế khi tạo Space ZeroGPU trên Hugging Face: xác nhận phiên bản `torch` / `torchvision` pre-installed của ZeroGPU container (tài liệu hiện hành hỗ trợ `torch >= 2.8.0` đến `2.13.0`, trong khi `.venv` local đang là `2.15.0+cpu`), không pin `spaces`, và cấu hình `sdk_version` / `python_version: "3.12"` trong `README.md` frontmatter của Space.
