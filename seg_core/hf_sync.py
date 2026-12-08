"""Background HF Hub synchronization and download helpers (P2.4)."""

from __future__ import annotations

import os
import shutil
import threading
import warnings
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


def _is_offline(offline: bool | None = None) -> bool:
    if offline is not None:
        return bool(offline)
    return os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def _get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    return token if token else None


def _atomic_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{dst}.tmp")
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def _download_from_hub(
    repo_id: str,
    filename_in_repo: str,
    dest: Path | str,
    offline: bool | None = None,
) -> Path:
    if _is_offline(offline):
        raise RuntimeError(
            f"Cannot download '{filename_in_repo}' from '{repo_id}' while HF_HUB_OFFLINE=1."
        )
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename_in_repo,
        repo_type="model",
        token=_get_hf_token(),
        local_dir=str(dest_path.parent),
    )
    downloaded_path = Path(downloaded)
    if downloaded_path.resolve() != dest_path.resolve():
        _atomic_copy(downloaded_path, dest_path)
    return dest_path


def download_best_from_hub(
    parent_run_id: str,
    dest: Path | str,
    repo_id: str | None = None,
    offline: bool | None = None,
) -> Path:
    """Download <parent_run_id>/best.pt from private HF Hub repo to dest."""
    resolved_repo = repo_id or os.environ.get("HF_SYNC_REPO_ID")
    if not resolved_repo:
        raise RuntimeError(
            f"Cannot download best.pt for '{parent_run_id}': no HF repo_id / HF_SYNC_REPO_ID set."
        )
    return _download_from_hub(
        repo_id=resolved_repo,
        filename_in_repo=f"{parent_run_id}/best.pt",
        dest=dest,
        offline=offline,
    )


def download_last_sync_from_hub(
    run_id: str,
    dest: Path | str,
    repo_id: str | None = None,
    offline: bool | None = None,
) -> Path:
    """Download <run_id>/last_sync.pt from private HF Hub repo to dest."""
    resolved_repo = repo_id or os.environ.get("HF_SYNC_REPO_ID")
    if not resolved_repo:
        raise RuntimeError(
            f"Cannot download last_sync.pt for '{run_id}': no HF repo_id / HF_SYNC_REPO_ID set."
        )
    return _download_from_hub(
        repo_id=resolved_repo,
        filename_in_repo=f"{run_id}/last_sync.pt",
        dest=dest,
        offline=offline,
    )


class HFSyncManager:
    """Manages non-blocking snapshot/best/state uploads and clean join/squash on exit."""

    def __init__(
        self,
        repo_id: str | None = None,
        dry_run: bool = False,
        offline: bool | None = None,
        join_timeout: float = 180.0,
    ) -> None:
        self.repo_id = repo_id or os.environ.get("HF_SYNC_REPO_ID")
        self.dry_run = bool(dry_run)
        self.offline = _is_offline(offline)
        self.join_timeout = float(join_timeout)
        self.upload_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.last_error: Exception | None = None

    def _build_api(self) -> HfApi:
        return HfApi(token=_get_hf_token())

    def _launch_uploads(
        self,
        uploads: list[tuple[Path, str]],
        repo_id: str,
        commit_message: str,
        thread_name: str,
    ) -> threading.Thread:
        with self._lock:
            if self.upload_thread is not None and self.upload_thread.is_alive():
                self.upload_thread.join(timeout=self.join_timeout)
                if self.upload_thread.is_alive():
                    warnings.warn(
                        f"Previous HF sync thread '{self.upload_thread.name}' is still alive "
                        f"after {self.join_timeout}s; skipping '{thread_name}'.",
                        stacklevel=2,
                    )
                    return self.upload_thread

            def _worker() -> None:
                try:
                    api = self._build_api()
                except Exception as exc:  # pragma: no cover - defensive background log
                    self.last_error = exc
                    warnings.warn(
                        f"HF sync client init failed for '{thread_name}': {exc}",
                        stacklevel=2,
                    )
                    return
                for local_file, path_in_repo in uploads:
                    try:
                        api.upload_file(
                            path_or_fileobj=str(local_file),
                            path_in_repo=path_in_repo,
                            repo_id=repo_id,
                            repo_type="model",
                            commit_message=commit_message,
                        )
                    except Exception as exc:  # pragma: no cover - defensive background log
                        self.last_error = exc
                        warnings.warn(
                            f"HF sync upload failed for '{path_in_repo}': {exc}",
                            stacklevel=2,
                        )

            thread = threading.Thread(target=_worker, daemon=True, name=thread_name)
            thread.start()
            self.upload_thread = thread
            return thread

    def _launch_upload(
        self,
        local_file: Path,
        path_in_repo: str,
        repo_id: str,
        commit_message: str,
    ) -> threading.Thread:
        return self._launch_uploads(
            uploads=[(local_file, path_in_repo)],
            repo_id=repo_id,
            commit_message=commit_message,
            thread_name=f"hf-sync-{path_in_repo}",
        )

    def _prepare_state_upload(self, run_dir: Path, run_id: str) -> tuple[Path, str] | None:
        state_src = run_dir / "state.json"
        if not state_src.exists():
            return None
        state_sync = run_dir / "state_sync.json"
        _atomic_copy(state_src, state_sync)
        return state_sync, f"{run_id}/state.json"

    def sync_snapshot_async(
        self,
        last_pt_path: Path | str,
        repo_id: str | None = None,
        run_id: str | None = None,
    ) -> Path:
        """Copy last.pt -> last_sync.pt atomically and upload (with state.json) in background."""
        src = Path(last_pt_path)
        sync_copy = src.parent / "last_sync.pt"
        _atomic_copy(src, sync_copy)
        rid = run_id or src.parent.name
        state_item = self._prepare_state_upload(src.parent, rid)

        target_repo = repo_id or self.repo_id
        if self.dry_run or self.offline or not target_repo:
            return sync_copy

        uploads: list[tuple[Path, str]] = [(sync_copy, f"{rid}/last_sync.pt")]
        if state_item is not None:
            uploads.append(state_item)
        self._launch_uploads(
            uploads=uploads,
            repo_id=target_repo,
            commit_message=f"Sync snapshot for {rid}",
            thread_name=f"hf-sync-{rid}/last_sync.pt",
        )
        return sync_copy

    def sync_best_async(
        self,
        best_pt_path: Path | str,
        repo_id: str | None = None,
        run_id: str | None = None,
    ) -> Path:
        """Upload best.pt (with state.json) in background thread when dev mIoU improves."""
        src = Path(best_pt_path)
        sync_copy = src.parent / "best_sync.pt"
        _atomic_copy(src, sync_copy)
        rid = run_id or src.parent.name
        state_item = self._prepare_state_upload(src.parent, rid)

        target_repo = repo_id or self.repo_id
        if self.dry_run or self.offline or not target_repo:
            return sync_copy

        uploads: list[tuple[Path, str]] = [(sync_copy, f"{rid}/best.pt")]
        if state_item is not None:
            uploads.append(state_item)
        self._launch_uploads(
            uploads=uploads,
            repo_id=target_repo,
            commit_message=f"Sync best checkpoint for {rid}",
            thread_name=f"hf-sync-{rid}/best.pt",
        )
        return sync_copy

    def sync_state_async(
        self,
        state_json_path: Path | str,
        repo_id: str | None = None,
        run_id: str | None = None,
    ) -> Path | None:
        """Copy state.json -> state_sync.json atomically and upload in background thread."""
        src = Path(state_json_path)
        if not src.exists():
            return None
        rid = run_id or src.parent.name
        sync_copy = src.parent / "state_sync.json"
        _atomic_copy(src, sync_copy)

        target_repo = repo_id or self.repo_id
        if self.dry_run or self.offline or not target_repo:
            return sync_copy

        self._launch_uploads(
            uploads=[(sync_copy, f"{rid}/state.json")],
            repo_id=target_repo,
            commit_message=f"Sync state for {rid}",
            thread_name=f"hf-sync-{rid}/state.json",
        )
        return sync_copy

    def finalize_and_join(
        self,
        squash: bool = False,
        repo_id: str | None = None,
        join_timeout: float = 180.0,
    ) -> None:
        """Wait for any active upload thread to complete, optionally squashing HF history."""
        with self._lock:
            thread = self.upload_thread
        if thread is not None:
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                warnings.warn(
                    f"HF sync upload thread '{thread.name}' did not finish within "
                    f"{join_timeout}s; continuing exit.",
                    stacklevel=2,
                )

        target_repo = repo_id or self.repo_id
        if squash and not self.dry_run and not self.offline and target_repo:
            if os.getenv("HF_SYNC_SKIP_SQUASH", "0") == "1":
                warnings.warn(
                    f"Skipping super_squash_history for '{target_repo}' "
                    "(HF_SYNC_SKIP_SQUASH=1).",
                    stacklevel=2,
                )
                return
            try:
                api = self._build_api()
                api.super_squash_history(repo_id=target_repo, repo_type="model")
            except Exception as exc:  # pragma: no cover - defensive cleanup
                warnings.warn(
                    f"HF super_squash_history failed for '{target_repo}': {exc}",
                    stacklevel=2,
                )


def sync_snapshot_async(
    last_pt_path: Path | str,
    repo_id: str | None,
    run_id: str,
    manager: HFSyncManager | None = None,
    dry_run: bool = False,
    offline: bool | None = None,
) -> tuple[HFSyncManager, Path]:
    """Module-level helper to copy last.pt -> last_sync.pt and upload asynchronously."""
    mgr = manager or HFSyncManager(repo_id=repo_id, dry_run=dry_run, offline=offline)
    sync_path = mgr.sync_snapshot_async(last_pt_path=last_pt_path, repo_id=repo_id, run_id=run_id)
    return mgr, sync_path


def sync_best_async(
    best_pt_path: Path | str,
    repo_id: str | None,
    run_id: str,
    manager: HFSyncManager | None = None,
    dry_run: bool = False,
    offline: bool | None = None,
) -> tuple[HFSyncManager, Path]:
    """Module-level helper to upload best.pt asynchronously."""
    mgr = manager or HFSyncManager(repo_id=repo_id, dry_run=dry_run, offline=offline)
    sync_path = mgr.sync_best_async(best_pt_path=best_pt_path, repo_id=repo_id, run_id=run_id)
    return mgr, sync_path


def sync_state_async(
    state_json_path: Path | str,
    repo_id: str | None,
    run_id: str,
    manager: HFSyncManager | None = None,
    dry_run: bool = False,
    offline: bool | None = None,
) -> tuple[HFSyncManager, Path | None]:
    """Module-level helper to upload state.json asynchronously."""
    mgr = manager or HFSyncManager(repo_id=repo_id, dry_run=dry_run, offline=offline)
    sync_path = mgr.sync_state_async(
        state_json_path=state_json_path, repo_id=repo_id, run_id=run_id
    )
    return mgr, sync_path


def finalize_and_join(
    manager: HFSyncManager | None,
    squash: bool = False,
    repo_id: str | None = None,
    join_timeout: float = 180.0,
) -> Any:
    """Wait for upload thread completion and optionally squash repository history."""
    if manager is None:
        return None
    manager.finalize_and_join(squash=squash, repo_id=repo_id, join_timeout=join_timeout)
    return manager
