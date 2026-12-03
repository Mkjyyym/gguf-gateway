"""llama.cpp runtime: load / unload / generate with safe serialization.

Concurrency model
-----------------
- `_state_lock` (RLock) guards load/unload transitions. Only one swap can
  happen at a time, and a swap always unloads the previous model first, so
  two models are never resident simultaneously (prevents OOM crashes).
- `_gen_lock` (Lock) serializes actual inference: llama.cpp models are not
  thread-safe for concurrent evaluate() calls. Streams hold the lock until
  the client disconnects or the stream finishes (released in `finally`).

`llama_cpp` is imported lazily so the web dashboard works even when the
inference wheel is missing (e.g. UI-only development environments).
"""
from __future__ import annotations

import gc
import threading
import time
from typing import Any, Dict, Generator, List, Optional

from . import database as db
from .config import settings
from .errors import conflict, not_found, runtime_failure


class ModelRuntime:
    def __init__(self) -> None:
        self._state_lock = threading.RLock()
        self._gen_lock = threading.Lock()
        self._llm: Any = None
        self._loaded_api_id: Optional[str] = None
        self._load_error: Optional[str] = None
        self._loading: bool = False
        self._swaps: int = 0

    # -- introspection ------------------------------------------------------

    def state(self) -> Dict[str, Any]:
        return {
            "loaded_model": self._loaded_api_id,
            "loading": self._loading,
            "load_error": self._load_error,
            "swaps": self._swaps,
        }

    def is_loaded(self, api_id: str) -> bool:
        return self._loaded_api_id == api_id and self._llm is not None

    # -- load / unload ------------------------------------------------------

    def unload(self) -> None:
        with self._state_lock:
            if self._llm is None:
                return
            self._llm = None
            self._loaded_api_id = None
            db.set_setting("active_model", "")
            gc.collect()

    def load(self, model: Dict[str, Any]) -> None:
        """Load a model into memory, unloading any resident model first."""
        api_id = model["api_id"]
        if model.get("status") == "downloading":
            raise conflict("Model is still downloading.", code="model_downloading")
        if model.get("status") != "ready":
            raise conflict(
                f"Model '{api_id}' is not ready (status: {model.get('status')}). "
                "Download it first.", code="model_not_ready")
        file_path = model.get("file_path") or ""
        import os as _os
        if not file_path:
            raise conflict("Model has no file on disk. Download it first.",
                           code="model_no_file")
        if not _os.path.isfile(file_path):
            raise conflict(
                f"Model file is missing on disk: {file_path}. "
                "Re-download the model.", code="model_file_missing")

        with self._state_lock:
            if self.is_loaded(api_id):
                return
            self._loading = True
            self._load_error = None
            try:
                try:
                    from llama_cpp import Llama
                except ImportError as exc:
                    raise runtime_failure(
                        "llama-cpp-python is not installed in this environment. "
                        "Install it (see Dockerfile / requirements.txt) and restart."
                    ) from exc
                # Unload first: never hold two models in memory at once.
                if self._llm is not None:
                    self._llm = None
                    gc.collect()
                start = time.time()
                llm = Llama(
                    model_path=file_path,
                    n_ctx=settings.n_ctx,
                    n_threads=settings.effective_threads,
                    n_gpu_layers=settings.n_gpu_layers,
                    n_batch=min(512, max(1, settings.n_ctx)),
                    verbose=False,
                )
                self._llm = llm
                self._loaded_api_id = api_id
                self._swaps += 1
                db.set_setting("active_model", api_id)
                return
            except GatewayHTTPError:
                self._load_error = "model load failed (see server log)"
                raise
            except Exception as exc:
                self._load_error = str(exc)
                self._llm = None
                self._loaded_api_id = None
                raise runtime_failure(
                    f"Failed to load '{api_id}': {exc}. Common causes: not enough "
                    "RAM (lower quant or N_CTX), corrupt file (re-download), or "
                    "unsupported GGUF version.")
            finally:
                self._loading = False

    def ensure_model(self, requested_api_id: Optional[str]) -> Dict[str, Any]:
        """Resolve the model a /v1 request targets, auto-swapping if enabled."""
        if requested_api_id:
            model = db.get_model(requested_api_id)
            if not model:
                raise not_found(
                    f"Model '{requested_api_id}' is not registered. See "
                    "GET /v1/models for available ids.",
                    code="model_not_found")
        else:
            active = db.get_setting("active_model", "")
            model = db.get_model(active) if active else None
            if not model:
                ready = next((m for m in db.list_models() if m["status"] == "ready"), None)
                if not ready:
                    raise conflict(
                        "No model is ready. Download and activate one in the "
                        "dashboard (or POST /api/models).", code="no_active_model")
                model = ready
            requested_api_id = model["api_id"]

        if model.get("status") == "downloading":
            raise conflict(
                f"Model '{requested_api_id}' is still downloading "
                f"({model.get('downloaded_bytes', 0)}/{model.get('size_bytes') or '?'} "
                "bytes).", code="model_downloading")
        if model.get("status") != "ready":
            raise conflict(
                f"Model '{requested_api_id}' is not ready (status: "
                f"{model.get('status')}).", code="model_not_ready")

        if not self.is_loaded(model["api_id"]):
            if not settings.auto_swap_on_request:
                raise conflict(
                    f"Model '{requested_api_id}' is not active. Activate it in "
                    "the dashboard or enable AUTO_SWAP_ON_REQUEST.",
                    code="model_not_active")
            self.load(model)
        return model

    # -- generation ---------------------------------------------------------

    @property
    def loaded_api_id(self) -> Optional[str]:
        return self._loaded_api_id

    def chat(
        self,
        model_api_id: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float],
        top_p: Optional[float],
        max_tokens: Optional[int],
        stop: Optional[List[str]],
        stream: bool,
    ):
        llm = self._require_llm(model_api_id)
        kwargs = dict(
            messages=messages,
            temperature=1.0 if temperature is None else temperature,
            top_p=1.0 if top_p is None else top_p,
            max_tokens=max_tokens or 1024,
            stop=stop or None,
        )
        if stream:
            return self._stream(llm.create_chat_completion(**kwargs, stream=True))
        with self._gen_lock:
            return llm.create_chat_completion(**kwargs, stream=False)

    def completion(
        self,
        model_api_id: str,
        prompt: str,
        temperature: Optional[float],
        top_p: Optional[float],
        max_tokens: Optional[int],
        stop: Optional[List[str]],
        stream: bool,
    ):
        llm = self._require_llm(model_api_id)
        kwargs = dict(
            prompt=prompt,
            temperature=1.0 if temperature is None else temperature,
            top_p=1.0 if top_p is None else top_p,
            max_tokens=max_tokens or 1024,
            stop=stop or None,
        )
        if stream:
            return self._stream(llm.create_completion(**kwargs, stream=True))
        with self._gen_lock:
            return llm.create_completion(**kwargs, stream=False)

    def _require_llm(self, api_id: str) -> Any:
        with self._state_lock:
            llm = self._llm
            loaded = self._loaded_api_id
        if llm is None or loaded != api_id:
            model = db.get_model(api_id)
            if model:
                self.load(model)
                with self._state_lock:
                    llm = self._llm
            if llm is None:
                raise conflict(
                    f"Model '{api_id}' is not loaded anymore.", code="model_not_active")
        return llm

    def _stream(self, iterator: Generator[Dict[str, Any], None, None]):
        """Wrap llama.cpp's stream iterator with the generation lock."""
        acquired = False
        try:
            self._gen_lock.acquire()
            acquired = True
            for chunk in iterator:
                yield chunk
        finally:
            if acquired:
                self._gen_lock.release()

    # -- token accounting ---------------------------------------------------

    def estimate_prompt_tokens(self, model_api_id: str, text: str) -> int:
        llm = None
        with self._state_lock:
            if self._loaded_api_id == model_api_id:
                llm = self._llm
        if llm is not None:
            try:
                return len(llm.tokenize(text.encode("utf-8"), add_bos=False))
            except Exception:
                # Tokenizer unavailable for this model -> character heuristic.
                return max(1, len(text) // 4)
        return max(1, len(text) // 4)

    def health(self) -> Dict[str, Any]:
        return {
            "runtime": {
                "n_ctx": settings.n_ctx,
                "n_threads": settings.effective_threads,
                "n_gpu_layers": settings.n_gpu_layers,
                "auto_swap_on_request": settings.auto_swap_on_request,
            },
            "loaded_model": self._loaded_api_id,
            "loading": self._loading,
            "load_error": self._load_error,
            "llama_cpp_installed": _llama_cpp_available(),
        }


def _llama_cpp_available() -> bool:
    try:
        import llama_cpp  # noqa: F401
        return True
    except Exception:
        return False


runtime = ModelRuntime()
