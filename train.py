"""Pipeline training AMP chịu lỗi (fault-tolerant) cho PASCAL VOC 2012 + SBD (Phase 2, P2.5)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from seg_core.checkpoint import (
    cleanup_stale_tmp,
    load_checkpoint_for_resume,
    save_best_checkpoint,
    save_last_checkpoint,
)
from seg_core.constants import NUM_CLASSES
from seg_core.dataset import VOCSegmentationDataset, build_train_dataloader
from seg_core.evaluate import run_eval
from seg_core.hf_sync import HFSyncManager, download_best_from_hub
from seg_core.losses import build_loss
from seg_core.metrics import metrics_from_confusion_matrix
from seg_core.models import build_model, get_param_groups
from seg_core.runs_io import get_artifacts_dir, read_state, resolve_run, run_dir_for, update_state
from seg_core.transforms import build_train_transforms

SMP_MODELS = {"unet_r34", "deeplabv3plus_r50", "unet_mit_b2"}
SEGFORMER_MODELS = {"segformer_b0", "segformer_b2"}


def collect_env_metadata(device: torch.device) -> dict[str, Any]:
    """Thu thập thông tin platform, tên GPU và phiên bản thư viện để lưu state.json (D6, D10)."""
    gpu_name = "cpu"
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device)

    lib_versions: dict[str, str] = {"torch": torch.__version__}
    for pkg in ("albumentations", "transformers", "segmentation-models-pytorch", "torchmetrics"):
        try:
            lib_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass

    return {
        "platform": platform.platform(),
        "gpu_name": gpu_name,
        "lib_versions": lib_versions,
    }


def resolve_batch_and_accum(
    model_name: str,
    batch_size: int,
    accum_steps: int,
    allow_batch4_fallback: bool,
) -> tuple[int, int, str | None]:
    """Kiểm tra batch_size >= 8; chỉ cho phép --allow-batch4-fallback với SegFormer (P2.5)."""
    if allow_batch4_fallback:
        if model_name not in SEGFORMER_MODELS:
            raise ValueError(
                f"--allow-batch4-fallback is only permitted for {sorted(SEGFORMER_MODELS)}, "
                f"got '{model_name}' (BatchNorm decoder requires batch_size >= 8)."
            )
        return 4, 4, "batch_size=4x4_oom_fallback"

    if batch_size < 8:
        raise ValueError(
            f"batch_size must be >= 8 (got {batch_size}). "
            "Use --allow-batch4-fallback only for segformer_b0 / segformer_b2."
        )
    return int(batch_size), int(accum_steps), None


def make_poly_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    power: float = 1.0,
    lr_state: dict[str, float] | None = None,
) -> tuple[LambdaLR, dict[str, float]]:
    """Tạo LambdaLR (Linear Warmup -> Poly Decay) nhân với lr_state['lr_scale'] (D4)."""
    state_ref = lr_state if lr_state is not None else {"lr_scale": 1.0}
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            base = float(step + 1) / float(warmup_steps)
        else:
            decay_steps = max(1, total_steps - warmup_steps)
            progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
            base = max(0.0, (1.0 - progress) ** float(power))
        return float(base * state_ref["lr_scale"])

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return scheduler, state_ref


def sync_optimizer_lr_with_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
) -> None:
    """Tính lại LR cho từng param group tại scheduler.last_epoch (sau rollback/resume lr_scale)."""
    current_mults = [fn(scheduler.last_epoch) for fn in scheduler.lr_lambdas]
    for pg, base_lr, mult in zip(
        optimizer.param_groups, scheduler.base_lrs, current_mults, strict=True
    ):
        pg["lr"] = base_lr * mult
    scheduler._last_lr = [pg["lr"] for pg in optimizer.param_groups]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_train_split_key(
    run_id: str,
    mask_source: str,
    data_dir: Path,
    allow_sbd_control_fallback: bool,
) -> tuple[str, str | None, bool]:
    """Trả về (split_key, recipe_deviation, should_skip) xử lý quyết định audit cho ft2_*."""
    if not run_id.startswith("ft2_"):
        split_key = "train_final" if mask_source == "aug" else mask_source
        return split_key, None, False

    audit_path = data_dir / "data_audit_report.json"
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing data_audit_report.json required for ft2 run '{run_id}': {audit_path}"
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    decision = audit.get("two_stage_finetune_decision")
    if decision == "skip_or_switch_sbd_control":
        if not allow_sbd_control_fallback:
            return mask_source, None, True
        return "sbd_only_964", "sbd_only_964_control_fallback", False

    split_key = "train_final" if mask_source == "aug" else mask_source
    return split_key, None, False


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def train_run(
    run_id: str,
    resume: bool = False,
    max_wall_hours: float | None = None,
    data_dir: Path | str = Path("data"),
    artifacts_dir: Path | str | None = None,
    runs_path: Path | str = Path("runs.json"),
    configs_dir: Path | str = Path("configs"),
    init: str = "local",
    pretrained_dir: Path | str | None = None,
    dry_run_sync: bool = False,
    allow_batch4_fallback: bool = False,
    allow_sbd_control_fallback: bool = False,
    num_workers: int = 0,
    device: str | torch.device | None = None,
    hf_repo_id: str | None = None,
    sync_every_epochs: int = 4,
    sync_every_minutes: float = 30.0,
    dataloader_timeout: float | None = None,
    _override_batch_size: int | None = None,
    _override_loss_fn: Any = None,
    _max_nan_rollbacks: int = 5,
    _nan_patience: int = 3,
    _skip_eval: bool = False,
) -> dict[str, Any]:
    """Chạy training cho một run_id với cơ chế chịu lỗi theo D4/D6/D9/D11."""
    session_start = time.monotonic()
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    run_cfg = resolve_run(run_id, runs_path=runs_path)

    epochs = run_cfg.get("epochs")
    if not isinstance(epochs, int) or epochs <= 0:
        raise ValueError(f"Run '{run_id}' has invalid epochs={epochs!r}")

    model_name = str(run_cfg["model_name"])
    seed = int(run_cfg["seed"])
    img_size = int(run_cfg["img_size"])
    aug_mode = str(run_cfg["aug_mode"])
    loss_type = str(run_cfg["loss_type"])
    loss_lambda = float(run_cfg["loss_lambda"])
    warmup_epochs = int(run_cfg["warmup_epochs"])
    power = float(run_cfg.get("power", 1.0))
    weight_decay = float(run_cfg["weight_decay"])
    encoder_lr = float(run_cfg["encoder_lr"])
    decoder_lr = float(run_cfg["decoder_lr"])
    wall_limit_hours = float(
        max_wall_hours if max_wall_hours is not None else run_cfg.get("max_wall_hours", 11.0)
    )

    if _override_batch_size is not None:
        batch_size = int(_override_batch_size)
        accum_steps = int(run_cfg["accum_steps"])
        batch_deviation = None
    else:
        batch_size, accum_steps, batch_deviation = resolve_batch_and_accum(
            model_name=model_name,
            batch_size=int(run_cfg["batch_size"]),
            accum_steps=int(run_cfg["accum_steps"]),
            allow_batch4_fallback=allow_batch4_fallback,
        )

    art_dir = get_artifacts_dir(artifacts_dir)
    run_dir = run_dir_for(run_id, art_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_tmp(run_dir)

    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = torch_device.type == "cuda"

    env_meta = collect_env_metadata(torch_device)
    data_root = Path(data_dir)

    split_key, sbd_deviation, should_skip = _resolve_train_split_key(
        run_id=run_id,
        mask_source=str(run_cfg["mask_source"]),
        data_dir=data_root,
        allow_sbd_control_fallback=allow_sbd_control_fallback,
    )
    deviations = [d for d in (batch_deviation, sbd_deviation) if d is not None]
    recipe_deviation = ";".join(deviations) if deviations else None

    if should_skip:
        update_state(
            run_id,
            {
                **env_meta,
                "status": "skipped",
                "recipe_deviation": recipe_deviation,
            },
            artifacts_dir=art_dir,
        )
        print(
            f"[{run_id}] two_stage_finetune_decision == 'skip_or_switch_sbd_control'; "
            "marking status='skipped' and exiting cleanly "
            "(pass --allow-sbd-control-fallback to run)."
        )
        return {"run_id": run_id, "status": "skipped", "epoch_step_losses": {}}

    splits_path = data_root / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits.json at {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if split_key not in splits:
        raise KeyError(f"Split '{split_key}' not found in {splits_path}")
    train_items = splits[split_key]
    dev_items = splits["dev"]

    sync_mgr = HFSyncManager(repo_id=hf_repo_id, dry_run=dry_run_sync)

    # D9: Bắt buộc seed torch (và numpy/python) TRƯỚC khi gọi build_model
    _seed_all(seed)

    parent_ckpt_path: Path | None = None
    model_init = init
    if run_id.startswith("ft2_") and not resume:
        parent_id = run_cfg.get("parent_run_id")
        if not parent_id:
            raise ValueError(f"ft2 run '{run_id}' requires non-null parent_run_id")
        candidate_best = run_dir_for(str(parent_id), art_dir) / "best.pt"
        if not candidate_best.exists():
            download_best_from_hub(
                parent_run_id=str(parent_id),
                dest=candidate_best,
                repo_id=hf_repo_id,
            )
        parent_ckpt_path = candidate_best
        model_init = "random"

    model = build_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        init=model_init,
        pretrained_dir=pretrained_dir,
        configs_dir=configs_dir,
        checkpoint_path=parent_ckpt_path,
    )
    model.to(torch_device)

    train_tf = build_train_transforms(img_size=img_size, aug_mode=aug_mode)
    train_ds = VOCSegmentationDataset(
        items=train_items,
        transform=train_tf,
        data_dir=data_root,
        seed=seed,
        is_train=True,
    )
    drop_last = len(train_ds) >= batch_size
    batches_per_epoch = (
        len(train_ds) // batch_size if drop_last else max(1, math.ceil(len(train_ds) / batch_size))
    )
    opt_steps_per_epoch = max(1, math.ceil(batches_per_epoch / accum_steps))
    total_opt_steps = max(1, epochs * opt_steps_per_epoch)
    warmup_steps = int(warmup_epochs * opt_steps_per_epoch)

    param_groups = get_param_groups(
        model,
        encoder_lr=encoder_lr,
        decoder_lr=decoder_lr,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=weight_decay)
    lr_state: dict[str, float] = {"lr_scale": 1.0}
    scheduler, lr_state = make_poly_warmup_scheduler(
        optimizer=optimizer,
        total_steps=total_opt_steps,
        warmup_steps=warmup_steps,
        power=power,
        lr_state=lr_state,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = (
        _override_loss_fn if _override_loss_fn is not None else build_loss(loss_type, loss_lambda)
    )

    last_pt_path = run_dir / "last.pt"
    best_pt_path = run_dir / "best.pt"
    log_path = run_dir / "train_log.jsonl"

    prior_elapsed_sec = 0.0
    best_miou: float | None = None
    nan_rollbacks = 0
    lr_scale = 1.0
    start_epoch = 1

    if resume:
        ckpt = load_checkpoint_for_resume(
            run_dir=run_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=torch_device,
            repo_id=hf_repo_id,
            run_id=run_id,
            dry_run=dry_run_sync,
            restore_rng=True,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        best_miou = ckpt.get("best_miou")
        nan_rollbacks = int(ckpt.get("nan_rollbacks", 0))
        lr_scale = float(ckpt.get("lr_scale", 1.0))
        lr_state["lr_scale"] = lr_scale
        sync_optimizer_lr_with_scheduler(optimizer, scheduler)
        prior_elapsed_sec = float(ckpt.get("elapsed_wall_sec", 0.0))
    else:
        # D4: last.pt bắt buộc phải tồn tại trước step training đầu tiên (bản chụp epoch 0)
        save_last_checkpoint(
            filepath=last_pt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=0,
            best_miou=None,
            nan_rollbacks=0,
            lr_scale=1.0,
            elapsed_wall_sec=0.0,
        )

    existing_state = read_state(run_id, artifacts_dir=art_dir)
    update_state(
        run_id,
        {
            **env_meta,
            "status": "running",
            "last_epoch": start_epoch - 1,
            "best_dev_miou": best_miou,
            "nan_rollbacks": nan_rollbacks,
            "lr_scale": lr_scale,
            "recipe_deviation": recipe_deviation or existing_state.get("recipe_deviation"),
            "elapsed_wall_sec": prior_elapsed_sec,
        },
        artifacts_dir=art_dir,
    )

    epoch_step_losses: dict[int, list[float]] = {}
    last_sync_time = time.monotonic()
    auto_stopped = False
    epoch = start_epoch

    try:
        while epoch <= epochs:
            ep_start = time.monotonic()
            model.train()
            optimizer.zero_grad(set_to_none=True)

            train_loader = build_train_dataloader(
                dataset=train_ds,
                batch_size=batch_size,
                num_workers=num_workers,
                seed=seed,
                epoch=epoch,
                rollback_count=nan_rollbacks,
                drop_last=drop_last,
                timeout=dataloader_timeout,
            )

            consecutive_nan = 0
            accum_counter = 0
            rolled_back = False
            step_losses: list[float] = []
            num_batches = len(train_loader)

            for batch_idx, batch in enumerate(train_loader):
                images = batch["image"].to(torch_device, non_blocking=use_amp)
                masks = batch["mask"].to(torch_device, non_blocking=use_amp)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, masks)

                if not torch.isfinite(loss):
                    consecutive_nan += 1
                    accum_counter = 0
                    optimizer.zero_grad(set_to_none=True)
                    step_losses.append(float("nan"))

                    if consecutive_nan >= _nan_patience:
                        nan_rollbacks += 1
                        if nan_rollbacks > _max_nan_rollbacks:
                            total_wall = prior_elapsed_sec + (time.monotonic() - session_start)
                            update_state(
                                run_id,
                                {
                                    "status": "failed",
                                    "nan_rollbacks": nan_rollbacks,
                                    "lr_scale": lr_scale,
                                    "elapsed_wall_sec": total_wall,
                                },
                                artifacts_dir=art_dir,
                            )
                            raise RuntimeError(
                                f"Run '{run_id}' exceeded max NaN rollbacks "
                                f"({nan_rollbacks} > {_max_nan_rollbacks})."
                            )

                        ckpt = load_checkpoint_for_resume(
                            run_dir=run_dir,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            map_location=torch_device,
                            restore_rng=True,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        lr_scale = float(ckpt.get("lr_scale", lr_scale)) * 0.5
                        lr_state["lr_scale"] = lr_scale
                        sync_optimizer_lr_with_scheduler(optimizer, scheduler)

                        total_wall = prior_elapsed_sec + (time.monotonic() - session_start)
                        save_last_checkpoint(
                            filepath=last_pt_path,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            epoch=int(ckpt["epoch"]),
                            best_miou=ckpt.get("best_miou"),
                            nan_rollbacks=nan_rollbacks,
                            lr_scale=lr_scale,
                            elapsed_wall_sec=total_wall,
                        )
                        update_state(
                            run_id,
                            {
                                "nan_rollbacks": nan_rollbacks,
                                "lr_scale": lr_scale,
                                "elapsed_wall_sec": total_wall,
                            },
                            artifacts_dir=art_dir,
                        )
                        rolled_back = True
                        break
                    continue

                consecutive_nan = 0
                step_losses.append(float(loss.detach().item()))
                scaled_loss = loss / float(accum_steps)
                scaler.scale(scaled_loss).backward()
                accum_counter += 1

                is_last_batch = batch_idx == (num_batches - 1)
                if accum_counter >= accum_steps or is_last_batch:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0

            if rolled_back:
                # Chạy lại epoch hiện tại với seed nan_rollbacks mới (D4, D11)
                continue

            epoch_step_losses[epoch] = step_losses
            ep_sec = max(1e-6, time.monotonic() - ep_start)
            it_per_sec = float(num_batches) / ep_sec

            if torch_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            dev_miou: float | None = None
            dev_mdice: float | None = None
            dev_pa: float | None = None
            if not _skip_eval and len(dev_items) > 0:
                eval_res = run_eval(
                    model=model,
                    items=dev_items,
                    eval_size=img_size,
                    device=torch_device,
                    fp16=use_amp,
                    use_tta=False,
                    postprocess_cfg=None,
                    save_masks_dir=None,
                    data_dir=data_root,
                )
                cm_raw = eval_res["per_image_cm_raw"]
                if cm_raw is not None and len(cm_raw) > 0:
                    m = metrics_from_confusion_matrix(cm_raw.sum(axis=0))
                    if not math.isnan(m["miou"]):
                        dev_miou = float(m["miou"])
                    if not math.isnan(m["mdice"]):
                        dev_mdice = float(m["mdice"])
                    if not math.isnan(m["pa"]):
                        dev_pa = float(m["pa"])

            if dev_miou is not None and (best_miou is None or dev_miou > best_miou):
                best_miou = dev_miou
                save_best_checkpoint(model, best_pt_path)
                sync_mgr.sync_best_async(best_pt_path, repo_id=hf_repo_id, run_id=run_id)
            elif not best_pt_path.exists():
                save_best_checkpoint(model, best_pt_path)

            total_wall = prior_elapsed_sec + (time.monotonic() - session_start)
            save_last_checkpoint(
                filepath=last_pt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_miou=best_miou,
                nan_rollbacks=nan_rollbacks,
                lr_scale=lr_scale,
                elapsed_wall_sec=total_wall,
            )

            finite_losses = [v for v in step_losses if math.isfinite(v)]
            mean_loss = float(sum(finite_losses) / len(finite_losses)) if finite_losses else None
            _append_jsonl(
                log_path,
                {
                    "epoch": epoch,
                    "train_loss": mean_loss,
                    "dev_miou": dev_miou,
                    "dev_mdice": dev_mdice,
                    "dev_pa": dev_pa,
                    "lr_encoder": float(optimizer.param_groups[0]["lr"]),
                    "lr_decoder": float(optimizer.param_groups[1]["lr"]),
                    "lr_scale": lr_scale,
                    "nan_rollbacks": nan_rollbacks,
                    "it_per_sec": it_per_sec,
                    "elapsed_wall_sec": total_wall,
                },
            )

            update_state(
                run_id,
                {
                    "status": "running",
                    "last_epoch": epoch,
                    "best_dev_miou": best_miou,
                    "nan_rollbacks": nan_rollbacks,
                    "lr_scale": lr_scale,
                    "it_per_sec": it_per_sec,
                    "elapsed_wall_sec": total_wall,
                },
                artifacts_dir=art_dir,
            )

            now = time.monotonic()
            wall_elapsed_session = now - session_start
            if epoch < epochs and wall_elapsed_session >= wall_limit_hours * 3600.0:
                sync_mgr.sync_snapshot_async(last_pt_path, repo_id=hf_repo_id, run_id=run_id)
                sync_mgr.finalize_and_join(squash=False)
                auto_stopped = True
                break

            due_by_epoch = (sync_every_epochs > 0) and (epoch % sync_every_epochs == 0)
            due_by_time = (sync_every_minutes > 0) and (
                (now - last_sync_time) >= sync_every_minutes * 60.0
            )
            if due_by_epoch or due_by_time:
                sync_mgr.sync_snapshot_async(last_pt_path, repo_id=hf_repo_id, run_id=run_id)
                last_sync_time = now

            epoch += 1

    except Exception:
        total_wall = prior_elapsed_sec + (time.monotonic() - session_start)
        update_state(
            run_id,
            {"status": "failed", "elapsed_wall_sec": total_wall},
            artifacts_dir=art_dir,
        )
        sync_mgr.sync_state_async(run_dir / "state.json", repo_id=hf_repo_id, run_id=run_id)
        sync_mgr.finalize_and_join(squash=False)
        raise

    if auto_stopped:
        return {
            "run_id": run_id,
            "status": "running",
            "last_epoch": epoch,
            "best_dev_miou": best_miou,
            "nan_rollbacks": nan_rollbacks,
            "lr_scale": lr_scale,
            "epoch_step_losses": epoch_step_losses,
        }

    total_wall = prior_elapsed_sec + (time.monotonic() - session_start)
    update_state(
        run_id,
        {
            "status": "done",
            "last_epoch": epochs,
            "best_dev_miou": best_miou,
            "nan_rollbacks": nan_rollbacks,
            "lr_scale": lr_scale,
            "elapsed_wall_sec": total_wall,
        },
        artifacts_dir=art_dir,
    )
    sync_mgr.sync_snapshot_async(last_pt_path, repo_id=hf_repo_id, run_id=run_id)
    sync_mgr.finalize_and_join(squash=True)
    return {
        "run_id": run_id,
        "status": "done",
        "last_epoch": epochs,
        "best_dev_miou": best_miou,
        "nan_rollbacks": nan_rollbacks,
        "lr_scale": lr_scale,
        "epoch_step_losses": epoch_step_losses,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fault-tolerant training harness (Phase 2).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-wall-hours", type=float, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--runs-path", type=Path, default=Path("runs.json"))
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--init", choices=["random", "local", "online"], default="local")
    parser.add_argument("--pretrained-dir", type=Path, default=None)
    parser.add_argument("--dry-run-sync", action="store_true")
    parser.add_argument("--allow-batch4-fallback", action="store_true")
    parser.add_argument("--allow-sbd-control-fallback", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dataloader-timeout", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=os.environ.get("HF_SYNC_REPO_ID"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        train_run(
            run_id=args.run_id,
            resume=args.resume,
            max_wall_hours=args.max_wall_hours,
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            runs_path=args.runs_path,
            configs_dir=args.configs_dir,
            init=args.init,
            pretrained_dir=args.pretrained_dir,
            dry_run_sync=args.dry_run_sync,
            allow_batch4_fallback=args.allow_batch4_fallback,
            allow_sbd_control_fallback=args.allow_sbd_control_fallback,
            num_workers=args.num_workers,
            dataloader_timeout=args.dataloader_timeout,
            device=args.device,
            hf_repo_id=args.hf_repo_id,
        )
        return 0
    except Exception as exc:
        print(f"ERROR [{args.run_id}]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
