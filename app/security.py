"""Authentication dependencies.

/v1/* endpoints accept `Authorization: Bearer <key>` or `X-API-Key: <key>`
where <key> is either a key created in the dashboard or the MASTER_API_KEY.
/api/* endpoints are protected by ADMIN_TOKEN when one is configured.
"""
from __future__ import annotations

import hmac
from typing import Optional, Tuple

from fastapi import Request

from . import database as db
from .config import settings
from .errors import unauthorized


def extract_api_key(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    api_key = request.headers.get("x-api-key", "")
    if api_key.strip():
        return api_key.strip()
    return None


def authenticate_api_key(request: Request) -> Tuple[str, str]:
    """Return (key_id, key_prefix) for a valid key, or raise 401."""
    raw = extract_api_key(request)
    if not raw:
        raise unauthorized("Provide an API key via 'Authorization: Bearer <key>' or 'X-API-Key'.")
    if settings.master_api_key and hmac.compare_digest(raw, settings.master_api_key):
        return "master", raw[:14]
    row = db.get_api_key_by_raw(raw)
    if not row:
        raise unauthorized("API key not recognized.")
    if not row.get("enabled"):
        raise unauthorized("This API key is disabled.")
    return row["id"], row["key_prefix"]


def require_admin(request: Request) -> None:
    """Dashboard/admin guard. No-op when ADMIN_TOKEN is unset (local dev)."""
    if not settings.admin_token:
        return
    provided = request.headers.get("x-admin-token", "").strip()
    if not provided or not hmac.compare_digest(provided, settings.admin_token):
        raise unauthorized("Admin token required (X-Admin-Token header).")
