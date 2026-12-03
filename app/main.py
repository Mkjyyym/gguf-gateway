"""FastAPI application assembly: routing, static dashboard, startup bootstrap."""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import database as db
from .config import settings
from .downloads import download_manager
from .errors import GatewayHTTPError
from .hf_service import list_repo_gguf_files, pick_default_file
from .manage_api import load_runtime_overrides, router as manage_router
from .openai_api import router as openai_router
from .runtime import runtime

log = logging.getLogger("gguf-gateway")

APP_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(APP_DIR, "static")


# --------------------------------------------------------------------------
# Default model bootstrap (runs in a background thread so startup never blocks)
# --------------------------------------------------------------------------

def _bootstrap_default_model() -> None:
    if not settings.default_hf_repo:
        return
    try:
        repo = settings.default_hf_repo
        existing = db.get_model(f"{repo}/{settings.default_gguf_file}") if settings.default_gguf_file else None
        candidates = [m for m in db.list_models()
                      if m.get("repo") == repo and m.get("is_default")]
        if candidates and candidates[0].get("status") in ("ready", "downloading", "queued"):
            model = candidates[0]
        elif candidates:
            model = candidates[0]
        else:
            filename = settings.default_gguf_file
            listing = None
            if not filename:
                try:
                    listing = list_repo_gguf_files(repo)
                    filename = pick_default_file("", listing, repo)
                except GatewayHTTPError as exc:
                    row = db.upsert_model({
                        "api_id": f"{repo}/(pick-a-quant)",
                        "source": "hf_repo",
                        "repo": repo,
                        "filename": "",
                        "display_name": f"{repo.split('/')[1] if '/' in repo else repo} (default)",
                        "size_bytes": 0,
                        "parts": [],
                        "status": "error",
                        "error": f"Could not list repo: {exc.message}. Open the "
                                 "dashboard and add the model manually, or press "
                                 "'Inspect on Hugging Face' later.",
                        "is_default": True,
                    })
                    log.warning("Default repo listing failed: %s", exc.message)
                    return
            if not filename:
                row = db.upsert_model({
                    "api_id": f"{repo}/(pick-a-quant)",
                    "source": "hf_repo",
                    "repo": repo,
                    "filename": "",
                    "display_name": f"{repo.split('/')[1] if '/' in repo else repo} (default)",
                    "size_bytes": 0,
                    "parts": [],
                    "status": "error",
                    "error": "Repository contains no .gguf files.",
                    "is_default": True,
                })
                log.warning("Default repo has no .gguf files: %s", repo)
                return
            file_entry = None
            if listing:
                file_entry = next(
                    (f for f in listing.get("files", []) if f["filename"] == filename), None)
            from .hf_service import parts_for

            part_names = parts_for(filename, (listing or {}).get("files", []))
            parts = []
            for pname in part_names:
                pentry = next((f for f in (listing or {}).get("files", [])
                               if f["filename"] == pname), None) if listing else None
                parts.append({
                    "filename": pname,
                    "size": (pentry or {}).get("size") or 0,
                    "sha256": (pentry or {}).get("sha256") or "",
                })
            model = db.upsert_model({
                "api_id": f"{repo}/{filename}",
                "source": "hf_repo",
                "repo": repo,
                "filename": filename,
                "display_name": f"{repo.split('/')[1] if '/' in repo else repo} · {filename}",
                "quant": (file_entry or {}).get("quant") or "",
                "size_bytes": sum(p["size"] for p in parts),
                "sha256": (file_entry or {}).get("sha256") or "",
                "parts": parts,
                "status": "registered",
                "is_default": True,
            })
            log.info("Registered default model %s (%s)", model["api_id"],
                     _fmt_bytes(model.get("size_bytes") or 0))

        if settings.auto_download_default and model.get("status") in ("registered", "error", "paused"):
            if model.get("parts"):
                db.update_model(model["id"], status="queued", error=None)
                if download_manager.enqueue(model["id"]):
                    log.info("Default model download queued: %s", model["api_id"])
            elif model.get("filename"):
                pass  # no parts resolved; dashboard refresh needed
        if settings.auto_load_default and model.get("status") == "ready" and not runtime.loaded_api_id:
            try:
                runtime.load(model)
                log.info("Default model loaded: %s", model["api_id"])
            except GatewayHTTPError as exc:
                log.warning("Default model load failed: %s", exc.message)
    except Exception as exc:  # bootstrap must never crash the server
        log.exception("Default model bootstrap failed: %s", exc)


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n = int(n / 1024)
    return f"{n:.1f}PB"


def _on_download_complete(model: Dict[str, Any]) -> None:
    """Auto-load hook: after a download finishes, load the default model."""
    if not model or not settings.auto_load_default:
        return
    if not model.get("is_default"):
        return
    if runtime.loaded_api_id:
        return
    try:
        runtime.load(model)
        log.info("Auto-loaded downloaded default model: %s", model["api_id"])
    except GatewayHTTPError as exc:
        log.warning("Auto-load failed for %s: %s", model["api_id"], exc.message)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    load_runtime_overrides()
    download_manager.on_complete = _on_download_complete
    download_manager.start()
    threading.Thread(target=_bootstrap_default_model, name="bootstrap",
                     daemon=True).start()
    yield


# --------------------------------------------------------------------------
# Error handling
# --------------------------------------------------------------------------

def _gateway_error_response(request: Request, exc: GatewayHTTPError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.to_payload())


app = FastAPI(
    title="GGUF Gateway",
    description="OpenAI-compatible API gateway for GGUF models on Railway. "
                "Served by FastAPI + llama.cpp (llama-cpp-python).",
    version=settings.version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(GatewayHTTPError)
def handle_gateway_error(request: Request, exc: GatewayHTTPError):
    return _gateway_error_response(request, exc)


@app.exception_handler(RequestValidationError)
def handle_validation_error(request: Request, exc: RequestValidationError):
    message = "; ".join(
        f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg', '')}"
        for err in exc.errors()
    ) or "Invalid request body."
    return JSONResponse(
        status_code=400,
        content={"error": {"message": message, "type": "invalid_request_error",
                           "param": None, "code": "bad_request"}},
    )


@app.exception_handler(Exception)
def handle_unexpected_error(request: Request, exc: Exception):
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": {"message": f"Internal error: {exc}",
                           "type": "server_error", "param": None,
                           "code": "internal_error"}},
    )


# --------------------------------------------------------------------------
# Public health + routes
# --------------------------------------------------------------------------

@app.get("/health")
def health(request: Request) -> Dict[str, Any]:
    root = str(request.base_url).rstrip("/")
    payload = {
        "status": "ok",
        "version": settings.version,
        "base_url": f"{root}/v1",
        "loaded_model": runtime.state()["loaded_model"],
        "loading": runtime.state()["loading"],
        "load_error": runtime.state()["load_error"],
        "storage": settings.storage_stats(),
        "llama_cpp_installed": runtime.health()["llama_cpp_installed"],
    }
    payload["runtime"] = runtime.health()["runtime"]
    return payload


app.include_router(openai_router)
app.include_router(manage_router)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
