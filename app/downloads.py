"""Background download manager for GGUF files.

Features:
- Queue with a bounded worker pool (DOWNLOAD_WORKERS).
- Resumable HTTP downloads via Range requests and `.part` files; a paused or
  failed download resumes from the bytes already on disk.
- Per-part expected size and SHA-256 verification (from Hugging Face LFS
  metadata) so partial/corrupt files never become `ready`.
- Atomic rename `.part` -> final file on completion.
- Cancellation (pause) via per-job cancel events.
"""
from __future__ import annotations

import gc
import hashlib
import logging
import os
import queue
import re
import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from . import database as db
from .config import settings
from .hf_service import hf_headers, resolve_url

log = logging.getLogger("gguf-gateway.downloads")

CHUNK_SIZE = 1024 * 1024  # 1 MiB
PROGRESS_INTERVAL_SECONDS = 2.0

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(value: str) -> str:
    return _SAFE_SLUG_RE.sub("_", value).strip("._") or "model"


def model_dir(repo: str, source: str, url: str = "", api_id: str = "") -> str:
    if source in ("hf_repo", "hf_url"):
        return os.path.join(settings.models_dir, _slug(repo))
    if source == "direct_url":
        # Per-model directory: two direct-URL models that happen to share a
        # basename must never adopt each other's files.
        host = urlparse(url).netloc.replace(":", "_") or "remote"
        return os.path.join(settings.models_dir, "direct",
                            f"{_slug(host)}_{_slug(api_id)}")
    return settings.models_dir


def _sha256_file(path: str, chunk_size: int = 4 * CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class DownloadManager:
    def __init__(self) -> None:
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._active: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._started = False
        self.on_complete: Optional[Callable[[Dict[str, Any]], None]] = None

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for i in range(max(1, settings.download_workers)):
            t = threading.Thread(target=self._worker_loop,
                                 name=f"dl-worker-{i}", daemon=True)
            t.start()

    # -- public API ---------------------------------------------------------

    def enqueue(self, model_id: str) -> bool:
        """Returns False if this model is already queued or downloading."""
        with self._lock:
            if model_id in self._active:
                return False
            self._active[model_id] = threading.Event()
        self._queue.put(model_id)
        return True

    def cancel(self, model_id: str) -> bool:
        with self._lock:
            event = self._active.get(model_id)
        if event:
            event.set()
            return True
        return False

    def is_busy(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._active

    def busy_ids(self) -> List[str]:
        with self._lock:
            return list(self._active.keys())

    # -- internals ----------------------------------------------------------

    def _worker_loop(self) -> None:
        while True:
            model_id = self._queue.get()
            try:
                self._run_job(model_id)
            except requests.RequestException as exc:
                db.update_model(model_id, status="error",
                                error=f"Network error: {exc}. Press Download to resume.")
            except OSError as exc:
                db.update_model(model_id, status="error",
                                error=f"Disk error: {exc}. Check volume space.")
            except Exception as exc:  # never kill the worker
                db.update_model(model_id, status="error",
                                error=f"Unexpected error: {exc}")
            finally:
                with self._lock:
                    self._active.pop(model_id, None)
                self._queue.task_done()

    def _run_job(self, model_id: str) -> None:
        model = db.get_model(model_id)
        if not model:
            return
        if model["source"] == "local":
            db.update_model(model_id, status="ready", error=None)
            return

        with self._lock:
            cancel_event = self._active.get(model_id)

        parts: List[Dict[str, Any]] = [
            p for p in (model.get("parts") or []) if isinstance(p, dict) and p.get("filename")
        ]
        if not parts:
            db.update_model(model_id, status="error",
                            error="No .gguf file resolved for this model. "
                                  "Use 'Inspect on Hugging Face' to re-pick a file.")
            return

        total_size = model.get("size_bytes") or sum(p.get("size") or 0 for p in parts)
        repo = model.get("repo") or ""
        source_url = model.get("source_url") or ""
        target_dir = model_dir(repo, model["source"], source_url, model["api_id"])
        os.makedirs(target_dir, exist_ok=True)

        db.update_model(model_id, status="downloading", error=None, downloaded_bytes=0)

        done_overall = 0
        for part in parts:
            filename = part["filename"]
            expected_size = part.get("size") or 0
            expected_sha = (part.get("sha256") or "").lower()
            target_path = os.path.join(target_dir, filename)
            part_path = target_path + ".part"

            ok = self._download_one(
                model=model,
                filename=filename,
                url=self._url_for(model, filename),
                part_path=part_path,
                target_path=target_path,
                expected_size=expected_size,
                cancel_event=cancel_event,
                done_before=done_overall,
                total_size=total_size,
            )
            if not ok:
                return  # cancelled; status already updated to 'paused'

            actual_size = os.path.getsize(target_path)
            if expected_size and actual_size != expected_size:
                os.remove(target_path)
                db.update_model(
                    model_id, status="error",
                    error=f"Size mismatch for {filename}: got {actual_size} bytes, "
                          f"expected {expected_size}. Press Download to retry.")
                return
            if expected_sha:
                actual_sha = _sha256_file(target_path)
                if actual_sha != expected_sha:
                    os.remove(target_path)
                    db.update_model(
                        model_id, status="error",
                        error=f"SHA-256 mismatch for {filename}; file removed. "
                              "Press Download to retry.")
                    return
            done_overall += actual_size

        file_path = os.path.join(target_dir, parts[0]["filename"])
        db.update_model(
            model_id, status="ready", error=None, file_path=file_path,
            downloaded_bytes=done_overall,
        )
        if self.on_complete:
            try:
                refreshed = db.get_model(model_id)
                if refreshed:
                    self.on_complete(refreshed)
            except Exception:
                log.exception("on_complete hook failed for %s", model_id)

    def _url_for(self, model: Dict[str, Any], filename: str) -> str:
        if model["source"] == "direct_url":
            return model.get("source_url") or ""
        if model["source"] == "local":
            return ""
        return resolve_url(model["repo"], filename, model.get("revision") or "main")

    def _download_one(
        self,
        model: Dict[str, Any],
        filename: str,
        url: str,
        part_path: str,
        target_path: str,
        expected_size: int,
        cancel_event: Optional[threading.Event],
        done_before: int,
        total_size: int,
    ) -> bool:
        """Download one file with resume + cancel. Returns True on success,
        False when paused/cancelled."""
        resume_from = 0
        if os.path.exists(part_path):
            resume_from = os.path.getsize(part_path)
        elif os.path.exists(target_path):
            # Already fully downloaded in a previous run.
            return True

        headers = hf_headers({"Accept": "*/*"})
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"

        response = requests.get(url, headers=headers, stream=True,
                                allow_redirects=True, timeout=(30, 180))
        restarted = False
        if resume_from and response.status_code == 200:
            # Server ignored the Range header -> restart from scratch.
            resume_from = 0
            restarted = True
        if response.status_code >= 400:
            raise _download_http_error(response, model, filename)

        content_length = response.headers.get("content-length")
        content_total = int(content_length) if content_length and content_length.isdigit() else None

        done = resume_from
        last_ts = time.time()
        mode = "wb" if (resume_from == 0 or restarted) else "ab"
        with open(part_path, mode) as fh:
            # chunk_size=None -> yield whatever arrives; keeps cancel signals
            # and progress updates responsive even on slow/throttled sources.
            for chunk in response.iter_content(chunk_size=None):
                if cancel_event is not None and cancel_event.is_set():
                    fh.flush()
                    db.update_model(
                        model["id"], status="paused",
                        error="Download paused; press Download to resume.",
                        downloaded_bytes=done_before + done)
                    return False
                if not chunk:
                    continue
                fh.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last_ts >= PROGRESS_INTERVAL_SECONDS:
                    db.update_model(model["id"],
                                    downloaded_bytes=done_before + done,
                                    error=None)
                    last_ts = now

        final_size = os.path.getsize(part_path)
        expected_final = expected_size or (content_total or 0)
        if resume_from and response.status_code == 206 and content_total:
            expected_final = resume_from + content_total
        if expected_final and final_size != expected_final:
            raise requests.RequestException(
                f"Incomplete download of {filename}: got {final_size} bytes, "
                f"expected {expected_final}. Press Download to resume.")
        os.replace(part_path, target_path)
        return True


def _download_http_error(response: requests.Response, model: Dict[str, Any],
                         filename: str) -> requests.RequestException:
    code = response.status_code
    if code in (401, 403):
        return requests.RequestException(
            f"HTTP {code}: access denied for {filename}. Is the repo gated? "
            "Set HF_TOKEN and retry.")
    if code == 404:
        return requests.RequestException(
            f"HTTP 404: {filename} not found in "
            f"'{model.get('repo') or model.get('source_url') or 'source'}'.")
    if code == 429:
        return requests.RequestException(
            "HTTP 429: Hugging Face rate limit hit. Wait a moment, set HF_TOKEN, "
            "or point HF_ENDPOINT at a mirror, then press Download again.")
    try:
        response.raise_for_status()
    except requests.RequestException as exc:
        return exc
    return requests.RequestException(f"HTTP {code} while downloading {filename}.")


def delete_model_files(model: Dict[str, Any]) -> int:
    """Remove the model's files from disk. Returns freed bytes."""
    freed = 0
    source = model["source"]
    repo = model.get("repo") or ""
    url = model.get("source_url") or ""
    directory = model_dir(repo, source, url, model.get("api_id") or "")
    target_dir = os.path.abspath(directory)
    models_root = os.path.abspath(settings.models_dir)
    if os.path.isdir(target_dir) and target_dir.startswith(models_root + os.sep):
        for root, _dirs, files in os.walk(target_dir):
            for name in files:
                if name.endswith(".gguf") or name.endswith(".part"):
                    try:
                        freed += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        log.warning("could not stat %s during cleanup", name)
        shutil.rmtree(target_dir, ignore_errors=True)
    else:
        fp = model.get("file_path")
        if fp and os.path.isfile(fp):
            try:
                freed += os.path.getsize(fp)
            except OSError:
                log.warning("could not stat %s during cleanup", fp)
            try:
                os.remove(fp)
            except OSError:
                log.warning("could not remove %s during cleanup", fp)
    gc.collect()
    return freed


download_manager = DownloadManager()
