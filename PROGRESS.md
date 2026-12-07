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

## Danh sách [CẦN XÁC NHẬN]

- Chưa có.
