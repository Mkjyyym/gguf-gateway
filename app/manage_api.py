"""Management endpoints under /api: keys, models, HF inspection, settings."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Request

from . import database as db
from .config import settings
from .downloads import delete_model_files, download_manager
from .errors import GatewayHTTPError, conflict, not_found
from .hf_service import (
    hf_endpoint,
    list_repo_gguf_files,
    normalize_repo,
    parse_hf_url,
    parts_for,
    pick_default_file,
)
from .runtime import runtime
from .schemas import (
    ApiKeyCreate,
    ApiKeyPatch,
    ModelAddDirectUrl,
    ModelAddHfRepo,
    ModelAddHfUrl,
    ModelAddLocal,
    RuntimeSettingsPatch,
)
from .security import require_admin

router = APIRouter(prefix="/api", dependencies=[Depends(require_admin)])


# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------

@router.get("/overview")
def overview(request: Request) -> Dict[str, Any]:
    root = str(request.base_url).rstrip("/")
    runtime_state = runtime.state()
    active_setting = db.get_setting("active_model", "")
    loaded = runtime_state["loaded_model"] or active_setting or None
    return {
        "version": settings.version,
        "base_url": f"{root}/v1",
        "default_hf_repo": settings.default_hf_repo,
        "default_gguf_file": settings.default_gguf_file,
        "auto_download_default": settings.auto_download_default,
        "auto_load_default": settings.auto_load_default,
        "hf_endpoint": hf_endpoint(),
        "hf_token_set": bool(settings.hf_token),
        "admin_protected": bool(settings.admin_token),
        "master_key_set": bool(settings.master_api_key),
        "loaded_model": loaded,
        "runtime_state": runtime_state,
        "storage": settings.storage_stats(),
        "runtime": runtime.health()["runtime"],
        "llama_cpp_installed": runtime.health()["llama_cpp_installed"],
        "counts": {
            "api_keys": len(db.list_api_keys()),
            "models": len(db.list_models()),
            **db.usage_summary(),
        },
    }


@router.get("/health")
def api_health() -> Dict[str, Any]:
    return {"status": "ok"}


# --------------------------------------------------------------------------
# API keys
# --------------------------------------------------------------------------

@router.get("/keys")
def get_keys() -> Dict[str, Any]:
    return {"keys": db.list_api_keys()}


@router.post("/keys")
def post_keys(body: ApiKeyCreate) -> Dict[str, Any]:
    created = db.create_api_key(body.name)
    return {"message": "API key created. Store it now: it is shown only once.",
            **created}


@router.patch("/keys/{key_id}")
def patch_key(key_id: str, body: ApiKeyPatch) -> Dict[str, Any]:
    if not db.set_api_key_enabled(key_id, body.enabled):
        raise not_found("API key not found.", code="key_not_found")
    return {"message": "Key updated."}


@router.delete("/keys/{key_id}")
def delete_key(key_id: str) -> Dict[str, Any]:
    if not db.delete_api_key(key_id):
        raise not_found("API key not found.", code="key_not_found")
    return {"message": "Key deleted."}


# --------------------------------------------------------------------------
# Hugging Face inspection
# --------------------------------------------------------------------------

@router.get("/hf/list")
def hf_list(repo: str) -> Dict[str, Any]:
    return list_repo_gguf_files(repo)


# --------------------------------------------------------------------------
# Model registry CRUD
# --------------------------------------------------------------------------

def _model_payload(m: Dict[str, Any]) -> Dict[str, Any]:
    m = dict(m)
    m["busy"] = download_manager.is_busy(m["id"])
    m["runtime_loaded"] = runtime.is_loaded(m["api_id"])
    return m


@router.get("/models")
def get_models() -> Dict[str, Any]:
    return {"models": [_model_payload(m) for m in db.list_models()],
            "runtime": runtime.state()}


@router.get("/models/{model_id}")
def get_model_detail(model_id: str) -> Dict[str, Any]:
    model = db.require_model_or_404(model_id)
    return {"model": _model_payload(model)}


@router.post("/models")
def add_model(body: Dict[str, Any], request: Request):
    source = (body.get("source") or "").strip()
    download = bool(body.get("download", True))

    if source == "hf_repo":
        parsed = ModelAddHfRepo(**body)
        repo = normalize_repo(parsed.repo)
        listing: Optional[Dict[str, Any]] = None
        if not parsed.file:
            try:
                listing = list_repo_gguf_files(repo)
            except GatewayHTTPError:
                listing = None
            if not listing or not listing.get("files"):
                raise GatewayHTTPError(
                    502,
                    f"Could not list .gguf files for '{repo}' "
                    "(Hugging Face unreachable or rate-limited). Specify a file "
                    "name explicitly, or try again shortly.",
                    code="hf_listing_failed")
        filename = pick_default_file(parsed.file, listing, repo)
        if not filename:
            raise GatewayHTTPError(
                404, f"No .gguf files found in '{repo}'.", code="no_gguf_files")
        return _register_hf_model(repo=repo, filename=filename,
                                  listing=listing, download=download,
                                  is_default=False)

    if source == "hf_url":
        parsed = ModelAddHfUrl(**body)
        info = parse_hf_url(parsed.url)
        filename = info["filename"]
        if not filename.lower().endswith(".gguf"):
            raise GatewayHTTPError(400, "URL must point to a .gguf file.",
                                   code="not_gguf")
        return _register_hf_model(repo=info["repo"], filename=filename,
                                  listing=None, download=download,
                                  is_default=False, revision=info["revision"])

    if source == "direct_url":
        parsed = ModelAddDirectUrl(**body)
        url = parsed.url.strip()
        if not url.lower().startswith(("http://", "https://")):
            raise GatewayHTTPError(400, "direct_url must start with http(s)://",
                                   code="bad_url")
        basename = url.split("?")[0].rstrip("/").split("/")[-1] or "model.gguf"
        if not basename.lower().endswith(".gguf"):
            basename += ".gguf"
        display = parsed.display_name or basename
        row = db.upsert_model({
            "api_id": f"direct:{_slugify(display)}",
            "source": "direct_url",
            "source_url": url,
            "filename": basename,
            "display_name": display,
            "size_bytes": _content_length(url),
            "parts": [{"filename": basename, "size": _content_length(url) or 0,
                       "sha256": ""}],
            "status": "registered",
        })
        if download:
            download_manager.enqueue(row["id"])
            db.update_model(row["id"], status="queued", error=None)
        return {"message": "Model registered." + ("" if download else " Download it from the dashboard."),
                "model": _model_payload(db.get_model(row["id"]))}

    if source == "local":
        parsed = ModelAddLocal(**body)
        path = os.path.abspath(os.path.expanduser(parsed.path.strip()))
        if not path.lower().endswith(".gguf"):
            raise GatewayHTTPError(400, "Local model path must be a .gguf file.",
                                   code="not_gguf")
        if not os.path.isfile(path):
            raise not_found(f"File not found on server: {path}", code="file_missing")
        size = os.path.getsize(path)
        display = parsed.display_name or os.path.basename(path)
        row = db.upsert_model({
            "api_id": f"local:{_slugify(os.path.basename(path))}",
            "source": "local",
            "file_path": path,
            "filename": os.path.basename(path),
            "display_name": display,
            "size_bytes": size,
            "parts": [{"filename": os.path.basename(path), "size": size,
                       "sha256": ""}],
            "status": "ready",
        })
        return {"message": "Local model registered and ready.",
                "model": _model_payload(db.get_model(row["id"]))}

    raise GatewayHTTPError(
        400, "source must be one of: hf_repo, hf_url, direct_url, local",
        code="bad_source")


def _register_hf_model(
    repo: str,
    filename: str,
    listing: Optional[Dict[str, Any]],
    download: bool,
    is_default: bool,
    revision: str = "main",
) -> Dict[str, Any]:
    file_entry: Optional[Dict[str, Any]] = None
    files = (listing or {}).get("files") or []
    for f in files:
        if f["filename"] == filename:
            file_entry = f
            break
    if file_entry is None:
        # URL-based adds may not have listing metadata (rate limit, etc.).
        file_entry = {"filename": filename, "size": 0, "sha256": "",
                      "is_split": False, "quant": ""}
    quant = file_entry.get("quant") or ""
    part_names = parts_for(filename, files)
    parts: list = []
    for pname in part_names:
        pentry = next((f for f in files if f["filename"] == pname), None)
        parts.append({
            "filename": pname,
            "size": (pentry or {}).get("size") or 0,
            "sha256": (pentry or {}).get("sha256") or "",
        })
    total_size = sum(p["size"] for p in parts) or file_entry.get("size") or 0

    row = db.upsert_model({
        "api_id": f"{repo}/{filename}",
        "source": "hf_repo",
        "repo": repo,
        "filename": filename,
        "revision": revision,
        "display_name": f"{repo.split('/')[1] if '/' in repo else repo} · {filename}",
        "quant": quant,
        "size_bytes": total_size,
        "sha256": file_entry.get("sha256") or "",
        "parts": parts,
        "status": "registered",
        "is_default": is_default,
    })
    if download:
        download_manager.enqueue(row["id"])
        db.update_model(row["id"], status="queued", error=None)
    return {
        "message": "Model registered." + (" Downloading in background." if download else ""),
        "model": _model_payload(db.get_model(row["id"])),
    }


def _slugify(value: str) -> str:
    import re as _re

    return _re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:80] or "model"


def _content_length(url: str) -> Optional[int]:
    try:
        import requests as _requests

        from .hf_service import hf_headers

        resp = _requests.head(url, headers=hf_headers(), allow_redirects=True,
                              timeout=20)
        if resp.ok:
            length = resp.headers.get("content-length")
            if length and length.isdigit():
                return int(length)
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------
# Model actions
# --------------------------------------------------------------------------

@router.post("/models/{model_id}/download")
def download_model(model_id: str) -> Dict[str, Any]:
    model = db.require_model_or_404(model_id)
    if model["source"] == "local":
        db.update_model(model_id, status="ready", error=None)
        return {"message": "Local model is always ready."}
    if not model.get("parts"):
        raise GatewayHTTPError(
            404, "No .gguf file selected for this model. Re-add it with a file "
                 "name or use the HF inspector.", code="no_file_selected")
    if download_manager.is_busy(model["id"]):
        return {"message": "Already downloading.", "model": _model_payload(model)}
    db.update_model(model["id"], status="queued", error=None)
    download_manager.enqueue(model["id"])
    return {"message": "Download queued (resumes from previous progress).",
            "model": _model_payload(db.get_model(model_id))}


@router.post("/models/{model_id}/cancel")
def cancel_download(model_id: str) -> Dict[str, Any]:
    db.require_model_or_404(model_id)
    if download_manager.cancel(model_id):
        return {"message": "Cancel signal sent; download will pause."}
    return {"message": "Download is not active."}


@router.post("/models/{model_id}/refresh")
def refresh_model(model_id: str) -> Dict[str, Any]:
    model = db.require_model_or_404(model_id)
    if model["source"] not in ("hf_repo", "hf_url"):
        raise GatewayHTTPError(400, "Only Hugging Face models can be refreshed.",
                               code="bad_source")
    if download_manager.is_busy(model["id"]):
        raise conflict("Model is downloading; wait or cancel first.",
                       code="model_downloading")
    listing = list_repo_gguf_files(model["repo"], model.get("revision") or "main")
    filename = model["filename"]
    entry = next((f for f in listing["files"] if f["filename"] == filename), None)
    if entry is None:
        raise not_found(f"File '{filename}' no longer exists in '{model['repo']}'.",
                        code="file_gone")
    part_names = parts_for(filename, listing["files"])
    parts = []
    for pname in part_names:
        pentry = next((f for f in listing["files"] if f["filename"] == pname), None)
        parts.append({"filename": pname, "size": (pentry or {}).get("size") or 0,
                      "sha256": (pentry or {}).get("sha256") or ""})
    total = sum(p["size"] for p in parts)
    db.update_model(model_id, parts=parts, size_bytes=total,
                    quant=entry.get("quant") or "",
                    sha256=entry.get("sha256") or "", status="registered",
                    error=None)
    return {"message": "Metadata refreshed from Hugging Face.",
            "model": _model_payload(db.get_model(model_id))}


@router.post("/models/{model_id}/activate")
def activate_model(model_id: str) -> Dict[str, Any]:
    model = db.require_model_or_404(model_id)
    if download_manager.is_busy(model["id"]):
        raise conflict("Model is still downloading; cancel or wait.",
                       code="model_downloading")
    runtime.load(model)
    return {"message": f"Model '{model['display_name']}' is now active.",
            "model": _model_payload(db.get_model(model_id)),
            "runtime": runtime.state()}


@router.post("/models/{model_id}/unload")
def unload_model(model_id: str) -> Dict[str, Any]:
    model = db.require_model_or_404(model_id)
    if not runtime.is_loaded(model["api_id"]):
        return {"message": "Model was not loaded."}
    runtime.unload()
    return {"message": f"Model '{model['display_name']}' unloaded from memory.",
            "runtime": runtime.state()}


@router.delete("/models/{model_id}")
def delete_model(model_id: str, force: bool = False) -> Dict[str, Any]:
    model = db.require_model_or_404(model_id)
    if download_manager.is_busy(model["id"]):
        if not force:
            raise conflict(
                "Model is downloading. Cancel it first, or delete with "
                "?force=true.", code="model_downloading")
        download_manager.cancel(model_id)
        for _ in range(100):
            if not download_manager.is_busy(model["id"]):
                break
            import time as _time

            _time.sleep(0.1)
    if runtime.is_loaded(model["api_id"]):
        if not force:
            raise conflict(
                "Model is currently loaded in memory. Unload it first, or "
                "delete with ?force=true.", code="model_loaded")
        runtime.unload()
    freed = delete_model_files(model)
    if runtime.loaded_api_id == model["api_id"]:
        runtime.unload()
    db.delete_model_row(model["id"])
    return {"message": "Model deleted.", "freed_bytes": freed}


# --------------------------------------------------------------------------
# Settings + usage
# --------------------------------------------------------------------------

_RUNTIME_SETTING_KEYS = ("n_ctx", "n_threads", "n_gpu_layers", "auto_swap_on_request")


@router.get("/settings")
def get_settings() -> Dict[str, Any]:
    return {
        "n_ctx": settings.n_ctx,
        "n_threads": settings.n_threads,
        "n_gpu_layers": settings.n_gpu_layers,
        "auto_swap_on_request": settings.auto_swap_on_request,
        "loaded_model": runtime.loaded_api_id,
        "restart_required_hint": "Changes to n_ctx / n_threads / n_gpu_layers "
                                 "apply on the next model load: Unload, then "
                                 "Activate.",
    }


@router.put("/settings")
def put_settings(body: RuntimeSettingsPatch) -> Dict[str, Any]:
    changed = []
    if body.n_ctx is not None:
        settings.n_ctx = body.n_ctx
        db.set_setting("n_ctx", str(body.n_ctx))
        changed.append("n_ctx")
    if body.n_threads is not None:
        settings.n_threads = body.n_threads
        db.set_setting("n_threads", str(body.n_threads))
        changed.append("n_threads")
    if body.n_gpu_layers is not None:
        settings.n_gpu_layers = body.n_gpu_layers
        db.set_setting("n_gpu_layers", str(body.n_gpu_layers))
        changed.append("n_gpu_layers")
    if body.auto_swap_on_request is not None:
        settings.auto_swap_on_request = body.auto_swap_on_request
        db.set_setting("auto_swap_on_request", "1" if body.auto_swap_on_request else "0")
        changed.append("auto_swap_on_request")
    return {"message": f"Updated: {', '.join(changed) or 'nothing'}.",
            "settings": get_settings()}


@router.get("/usage/recent")
def usage_recent(limit: int = 50) -> Dict[str, Any]:
    limit = max(1, min(limit, 200))
    return {"requests": db.recent_requests(limit)}


def load_runtime_overrides() -> None:
    """Apply persisted runtime overrides from the settings table at startup."""
    for key in _RUNTIME_SETTING_KEYS:
        value = db.get_setting(key)
        if value is None:
            continue
        try:
            if key == "auto_swap_on_request":
                settings.auto_swap_on_request = value.strip().lower() in ("1", "true")
            else:
                setattr(settings, key, int(value))
        except ValueError:
            continue
