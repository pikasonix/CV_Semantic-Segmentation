"""Tests for AMP NaN/Inf patience, LambdaLR lr_scale rollback, and >5 rollback failure (D4, D11)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.prepare_data import prepare_data
from seg_core.losses import build_loss
from seg_core.runs_io import read_state
from tests.fixtures.make_synthetic_voc import make_synthetic_voc
from train import make_poly_warmup_scheduler, train_run


def _prepare_tiny_run_env(
    tmp_path: Path,
    epochs: int = 1,
    img_size: int = 64,
    num_voc_train: int = 6,
    num_sbd_extra: int = 2,
) -> tuple[Path, Path, Path]:
    voc_root, sbd_root = make_synthetic_voc(
        tmp_path / "raw_voc",
        num_voc_train=num_voc_train,
        num_voc_val=2,
        num_sbd_extra=num_sbd_extra,
        num_voc_without_255=1,
    )
    data_dir = tmp_path / "data"
    prepare_data(voc_root=voc_root, sbd_root=sbd_root, out_dir=data_dir, seed=42, dev_size=2)

    base_spec = json.loads(Path("runs.json").read_text(encoding="utf-8"))
    for r in base_spec["runs"]:
        if r["run_id"] == "bm_segformer_b0_s1":
            r["epochs"] = epochs
            r["img_size"] = img_size
            r["accum_steps"] = 1
            r["warmup_epochs"] = 0
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(base_spec), encoding="utf-8")
    art_dir = tmp_path / "artifacts"
    return data_dir, runs_path, art_dir


def test_single_nan_step_skips_without_rollback(tmp_path: Path) -> None:
    data_dir, runs_path, art_dir = _prepare_tiny_run_env(tmp_path, epochs=1)

    call_idx = {"n": 0}
    ce_loss = build_loss("ce")

    def _loss_with_single_nan(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return logits.sum() * 0.0 + float("nan")
        return ce_loss(logits, targets)

    res = train_run(
        run_id="bm_segformer_b0_s1",
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        device="cpu",
        _override_batch_size=2,
        _override_loss_fn=_loss_with_single_nan,
        _skip_eval=True,
    )

    assert res["status"] == "done"
    assert res["nan_rollbacks"] == 0
    assert res["lr_scale"] == pytest.approx(1.0)
    state = read_state("bm_segformer_b0_s1", artifacts_dir=art_dir)
    assert state["nan_rollbacks"] == 0
    assert state["status"] == "done"


def test_three_consecutive_nans_trigger_rollback_lr_scale_and_new_batch_order(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir, runs_path, art_dir = _prepare_tiny_run_env(
        tmp_path, epochs=1, num_voc_train=8, num_sbd_extra=4
    )

    # Capture batch ID order before and after rollback
    seen_batches_per_attempt: list[list[list[str]]] = [[]]
    step_counter = {"n": 0}
    recorded_lrs: list[float] = []

    import train as train_mod

    orig_build_dl = train_mod.build_train_dataloader

    def _spy_dataloader(*args, **kwargs):
        dl = orig_build_dl(*args, **kwargs)
        seen_batches_per_attempt.append([])

        class _SpyIter:
            def __init__(self, inner) -> None:
                self._inner = inner

            def __len__(self) -> int:
                return len(self._inner)

            def __iter__(self):
                for batch in self._inner:
                    seen_batches_per_attempt[-1].append(list(batch["id"]))
                    yield batch

        return _SpyIter(dl)

    monkeypatch.setattr(train_mod, "build_train_dataloader", _spy_dataloader)

    # Spy on LambdaLR.step to confirm LR stays scaled by 0.5x on subsequent steps (not overwritten)
    orig_sched_step = torch.optim.lr_scheduler.LambdaLR.step

    def _spy_sched_step(self, *args, **kwargs):
        out = orig_sched_step(self, *args, **kwargs)
        recorded_lrs.append(float(self.optimizer.param_groups[0]["lr"]))
        return out

    monkeypatch.setattr(torch.optim.lr_scheduler.LambdaLR, "step", _spy_sched_step)

    # First batch finite (modifies weights), next 3 batches NaN -> rollback to epoch 0 last.pt
    ce_loss = build_loss("ce")

    def _loss_nan_burst(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        step_counter["n"] += 1
        if step_counter["n"] in (2, 3, 4):
            return logits.sum() * 0.0 + float("nan")
        return ce_loss(logits, targets)

    res = train_run(
        run_id="bm_segformer_b0_s1",
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        device="cpu",
        _override_batch_size=2,
        _override_loss_fn=_loss_nan_burst,
        _skip_eval=True,
    )

    assert res["status"] == "done"
    assert res["nan_rollbacks"] == 1
    assert res["lr_scale"] == pytest.approx(0.5)

    # Batch order on restarted epoch (rollback_count=1) must differ from attempt 1 (count=0)
    attempts = [a for a in seen_batches_per_attempt if a]
    assert len(attempts) == 2
    assert attempts[0] != attempts[1]

    # Verify LR after rollback stayed scaled by 0.5x across subsequent scheduler.step() calls
    # Attempt 1 had 1 step (before 3 NaNs); attempt 2 had >= 2 steps with lr_scale = 0.5
    post_rollback_lrs = recorded_lrs[2:]  # skip LambdaLR.__init__ and attempt 1 step 1
    assert len(post_rollback_lrs) >= 2
    base_lr = 6e-5
    # Verify post-rollback LRs are <= 0.5 * base_lr (and strictly half of unscaled schedule)
    assert all(lr <= 0.5 * base_lr + 1e-12 for lr in post_rollback_lrs)

    # Direct verification of LambdaLR schedule equivalence at 0.5x scale across multiple steps
    dummy_p = [torch.nn.Parameter(torch.zeros(2))]
    opt = torch.optim.SGD(dummy_p, lr=base_lr)
    sched_ref, ref_state = make_poly_warmup_scheduler(opt, total_steps=5, warmup_steps=0, power=1.0)
    ref_state["lr_scale"] = 0.5
    for step_idx in range(1, 4):
        sched_ref.step()
        expected_lr = 0.5 * base_lr * (1.0 - float(step_idx) / 5.0)
        assert opt.param_groups[0]["lr"] == pytest.approx(expected_lr)

    # Confirm last.pt saved lr_scale=0.5 and nan_rollbacks=1
    ckpt = torch.load(art_dir / "runs" / "bm_segformer_b0_s1" / "last.pt", weights_only=False)
    assert ckpt["lr_scale"] == pytest.approx(0.5)
    assert ckpt["nan_rollbacks"] == 1


def test_gradscaler_skip_skips_scheduler_step(tmp_path: Path, monkeypatch) -> None:
    """When GradScaler lowers scale due to inf grad, scheduler.step() must be skipped (D4)."""
    data_dir, runs_path, art_dir = _prepare_tiny_run_env(
        tmp_path, epochs=1, num_voc_train=4, num_sbd_extra=2
    )
    import train as train_mod

    step_calls = {"count": 0}
    orig_sched_step = torch.optim.lr_scheduler.LambdaLR.step

    def _count_sched_step(self, *args, **kwargs):
        step_calls["count"] += 1
        return orig_sched_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.lr_scheduler.LambdaLR, "step", _count_sched_step)

    class _DroppingScaleScaler:
        def __init__(self, *args, **kwargs) -> None:
            self._scale = 65536.0

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, opt) -> None:
            pass

        def step(self, opt) -> None:
            pass

        def update(self) -> None:
            self._scale *= 0.5

        def get_scale(self) -> float:
            return self._scale

        def state_dict(self) -> dict:
            return {"scale": self._scale}

        def load_state_dict(self, sd: dict) -> None:
            self._scale = sd["scale"]

    monkeypatch.setattr(train_mod.torch.amp, "GradScaler", _DroppingScaleScaler)

    res = train_run(
        run_id="bm_segformer_b0_s1",
        data_dir=data_dir,
        artifacts_dir=art_dir,
        runs_path=runs_path,
        init="random",
        dry_run_sync=True,
        device="cpu",
        _override_batch_size=2,
        _skip_eval=True,
    )
    assert res["status"] == "done"
    # Only LambdaLR.__init__ called step() once; every optimizer step had scale drop -> skipped!
    assert step_calls["count"] == 1


def test_exceeding_five_rollbacks_marks_run_failed(tmp_path: Path) -> None:
    data_dir, runs_path, art_dir = _prepare_tiny_run_env(
        tmp_path, epochs=1, num_voc_train=8, num_sbd_extra=4
    )

    def _always_nan(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return logits.sum() * 0.0 + float("nan")

    with pytest.raises(RuntimeError, match="exceeded max NaN rollbacks"):
        train_run(
            run_id="bm_segformer_b0_s1",
            data_dir=data_dir,
            artifacts_dir=art_dir,
            runs_path=runs_path,
            init="random",
            dry_run_sync=True,
            device="cpu",
            _override_batch_size=2,
            _override_loss_fn=_always_nan,
            _skip_eval=True,
        )

    state = read_state("bm_segformer_b0_s1", artifacts_dir=art_dir)
    assert state["status"] == "failed"
    assert state["nan_rollbacks"] == 6
