"""OpenAI-compatible endpoints: /v1/models, /v1/chat/completions, /v1/completions."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterable, List, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import database as db
from .config import settings
from .errors import GatewayHTTPError
from .runtime import runtime
from .schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    new_completion_id,
)
from .security import authenticate_api_key

router = APIRouter(prefix="/v1")


# --------------------------------------------------------------------------
# GET /v1/models
# --------------------------------------------------------------------------

@router.get("/models")
def list_models(request: Request) -> Dict[str, Any]:
    authenticate_api_key(request)
    models = db.list_models()
    data = []
    order = {"ready": 0, "downloading": 1, "paused": 2, "error": 3, "registered": 4}
    for m in sorted(models, key=lambda x: (order.get(x["status"], 5), x["display_name"])):
        data.append(
            {
                "id": m["api_id"],
                "object": "model",
                "created": _created_ts(m["created_at"]),
                "owned_by": "gguf-gateway",
                # Extra fields tolerated by OpenAI SDK clients:
                "status": m["status"],
                "quant": m.get("quant") or "",
                "size_bytes": m.get("size_bytes"),
                "is_default": m.get("is_default", False),
            }
        )
    return {"object": "list", "data": data}


# --------------------------------------------------------------------------
# POST /v1/chat/completions
# --------------------------------------------------------------------------

@router.post("/chat/completions")
def chat_completions(
    body: ChatCompletionRequest, request: Request
):
    key_id, key_prefix = authenticate_api_key(request)
    started = time.time()
    model = runtime.ensure_model(body.model)
    api_id = model["api_id"]

    messages = [{"role": m.role, "content": m.text()} for m in body.messages]
    if not any(m["content"] for m in messages):
        raise GatewayHTTPError(400, "All messages have empty content.",
                               err_type="invalid_request_error")

    max_tokens = body.effective_max_tokens
    if max_tokens is not None and max_tokens > settings.max_tokens_cap:
        max_tokens = settings.max_tokens_cap
    stop = body.effective_stop

    prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    if body.stream:
        return _streaming_response(
            request=request,
            endpoint="/v1/chat/completions",
            key_id=key_id,
            key_prefix=key_prefix,
            model=api_id,
            prompt_text=prompt_text,
            started=started,
            chunks=runtime.chat(
                model_api_id=api_id, messages=messages,
                temperature=body.temperature, top_p=body.top_p,
                max_tokens=max_tokens, stop=stop, stream=True),
            kind="chat",
            include_usage=bool(body.stream_options and body.stream_options.include_usage),
        )

    try:
        result = runtime.chat(
            model_api_id=api_id, messages=messages,
            temperature=body.temperature, top_p=body.top_p,
            max_tokens=max_tokens, stop=stop, stream=False)
    except GatewayHTTPError as exc:
        _log_failure(key_id, key_prefix, api_id, started, exc)
        raise
    prompt_tokens = result.get("usage", {}).get("prompt_tokens", 0) or 0
    completion_tokens = result.get("usage", {}).get("completion_tokens", 0) or 0
    result["model"] = api_id  # llama.cpp reports the file path; echo the api id
    db.record_key_usage(key_id, prompt_tokens, completion_tokens)
    db.log_request(key_id, key_prefix, api_id, "/v1/chat/completions",
                   prompt_tokens, completion_tokens,
                   int((time.time() - started) * 1000), 200)
    return JSONResponse(result)


# --------------------------------------------------------------------------
# POST /v1/completions
# --------------------------------------------------------------------------

@router.post("/completions")
def completions(body: CompletionRequest, request: Request):
    key_id, key_prefix = authenticate_api_key(request)
    started = time.time()
    model = runtime.ensure_model(body.model)
    api_id = model["api_id"]

    prompts = body.prompt if isinstance(body.prompt, list) else [body.prompt]
    prompt_text = prompts[0] if prompts else ""
    max_tokens = body.effective_max_tokens
    if max_tokens is not None and max_tokens > settings.max_tokens_cap:
        max_tokens = settings.max_tokens_cap
    stop = body.effective_stop

    if body.stream:
        return _streaming_response(
            request=request,
            endpoint="/v1/completions",
            key_id=key_id,
            key_prefix=key_prefix,
            model=api_id,
            prompt_text=prompt_text,
            started=started,
            chunks=runtime.completion(
                model_api_id=api_id, prompt=prompt_text,
                temperature=body.temperature, top_p=body.top_p,
                max_tokens=max_tokens, stop=stop, stream=True),
            kind="completion",
            include_usage=bool(body.stream_options and body.stream_options.include_usage),
        )

    try:
        result = runtime.completion(
            model_api_id=api_id, prompt=prompt_text,
            temperature=body.temperature, top_p=body.top_p,
            max_tokens=max_tokens, stop=stop, stream=False)
    except GatewayHTTPError as exc:
        _log_failure(key_id, key_prefix, api_id, started, exc)
        raise
    usage = result.get("usage", {}) or {}
    prompt_tokens = usage.get("prompt_tokens", 0) or 0
    completion_tokens = usage.get("completion_tokens", 0) or 0
    result["model"] = api_id  # llama.cpp reports the file path; echo the api id
    db.record_key_usage(key_id, prompt_tokens, completion_tokens)
    db.log_request(key_id, key_prefix, api_id, "/v1/completions",
                   prompt_tokens, completion_tokens,
                   int((time.time() - started) * 1000), 200)
    return JSONResponse(result)


# --------------------------------------------------------------------------
# Streaming helpers
# --------------------------------------------------------------------------

def _sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _streaming_response(
    request: Request,
    endpoint: str,
    key_id: str,
    key_prefix: str,
    model: str,
    prompt_text: str,
    started: float,
    chunks: Iterable[Dict[str, Any]],
    kind: str,
    include_usage: bool,
) -> StreamingResponse:
    completion_id = new_completion_id("chatcmpl" if kind == "chat" else "cmpl")
    created = int(time.time())
    is_chat = kind == "chat"
    object_name = "chat.completion.chunk" if is_chat else "text_completion"

    def event_stream() -> Iterable[str]:
        completion_tokens = 0
        prompt_tokens = 0
        finish_reason: Optional[str] = None
        error_payload: Optional[Dict[str, Any]] = None
        try:
            for chunk in chunks:
                chunk.setdefault("id", completion_id)
                chunk.setdefault("object", object_name)
                chunk.setdefault("created", created)
                chunk["model"] = model  # override llama.cpp's file-path model
                if is_chat:
                    delta = chunk["choices"][0].get("delta") or {}
                    if delta.get("content"):
                        completion_tokens += 1
                    if chunk["choices"][0].get("finish_reason"):
                        finish_reason = chunk["choices"][0]["finish_reason"]
                else:
                    text = (chunk.get("choices") or [{}])[0].get("text") or ""
                    if text:
                        completion_tokens += 1
                    fr = (chunk.get("choices") or [{}])[0].get("finish_reason")
                    if fr:
                        finish_reason = fr
                yield _sse(chunk)
            prompt_tokens = runtime.estimate_prompt_tokens(model, prompt_text)
            if include_usage:
                usage_chunk = {
                    "id": completion_id,
                    "object": object_name,
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
                yield _sse(usage_chunk)
        except GatewayHTTPError as exc:
            error_payload = exc.to_payload()
            yield _sse({"error": exc.to_payload()["error"]})
        except Exception as exc:  # noqa: BLE001 - surface, never crash SSE
            error_payload = {"message": str(exc), "type": "server_error"}
            yield _sse({"error": error_payload})
        finally:
            yield "data: [DONE]\n\n"
            duration_ms = int((time.time() - started) * 1000)
            status = 500 if error_payload else 200
            db.record_key_usage(key_id, prompt_tokens, completion_tokens)
            db.log_request(key_id, key_prefix, model, endpoint,
                           prompt_tokens, completion_tokens, duration_ms,
                           status, (error_payload or {}).get("message"))

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _log_failure(key_id: str, key_prefix: str, model: str, started: float,
                 exc: GatewayHTTPError) -> None:
    db.log_request(key_id, key_prefix, model, "/v1", 0, 0,
                   int((time.time() - started) * 1000), exc.status_code,
                   exc.message)


def _created_ts(iso: str) -> int:
    try:
        from datetime import datetime

        return int(datetime.fromisoformat(iso).timestamp())
    except Exception:
        return int(time.time())
