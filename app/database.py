"""SQLite persistence layer: API keys, model registry, request log, settings.

Uses one short-lived connection per operation with WAL mode and a busy
timeout so that FastAPI worker threads and download workers can share the
database safely without a long-lived connection.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from .config import settings
from .errors import GatewayHTTPError

_write_lock = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id                TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    key_hash          TEXT NOT NULL UNIQUE,
    key_prefix        TEXT NOT NULL,
    enabled           INTEGER NOT NULL DEFAULT 1,
    created_at        TEXT NOT NULL,
    last_used_at      TEXT,
    requests          INTEGER NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS models (
    id                TEXT PRIMARY KEY,
    api_id            TEXT NOT NULL UNIQUE,
    source            TEXT NOT NULL,
    repo              TEXT NOT NULL DEFAULT '',
    filename          TEXT NOT NULL DEFAULT '',
    source_url        TEXT NOT NULL DEFAULT '',
    revision          TEXT NOT NULL DEFAULT 'main',
    display_name      TEXT NOT NULL,
    quant             TEXT NOT NULL DEFAULT '',
    size_bytes        INTEGER,
    sha256            TEXT NOT NULL DEFAULT '',
    parts             TEXT NOT NULL DEFAULT '[]',
    file_path         TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'registered',
    downloaded_bytes  INTEGER NOT NULL DEFAULT 0,
    error             TEXT,
    is_default        INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS request_log (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                TEXT NOT NULL,
    key_id            TEXT,
    key_prefix        TEXT,
    model             TEXT,
    endpoint          TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER NOT NULL DEFAULT 0,
    status_code       INTEGER NOT NULL DEFAULT 200,
    error             TEXT
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _write_lock, get_db() as db:
        db.executescript(_SCHEMA)


# --------------------------------------------------------------------------
# API keys
# --------------------------------------------------------------------------

def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def create_api_key(name: str) -> Dict[str, Any]:
    raw_key = "sk-" + secrets.token_hex(24)
    key_id = uuid.uuid4().hex[:12]
    now = utc_now()
    prefix = raw_key[:14]
    with _write_lock, get_db() as db:
        db.execute(
            "INSERT INTO api_keys (id, name, key_hash, key_prefix, enabled, created_at)"
            " VALUES (?, ?, ?, ?, 1, ?)",
            (key_id, name.strip() or "default", _hash_key(raw_key), prefix, now),
        )
    return {"id": key_id, "name": name.strip() or "default", "key": raw_key,
            "prefix": prefix, "created_at": now}


def list_api_keys() -> List[Dict[str, Any]]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM api_keys ORDER BY created_at DESC, id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_api_key_by_raw(raw_key: str) -> Optional[Dict[str, Any]]:
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM api_keys WHERE key_hash = ?", (_hash_key(raw_key),)
        ).fetchone()
    return dict(row) if row else None


def set_api_key_enabled(key_id: str, enabled: bool) -> bool:
    with _write_lock, get_db() as db:
        cur = db.execute(
            "UPDATE api_keys SET enabled = ? WHERE id = ?",
            (1 if enabled else 0, key_id),
        )
        return cur.rowcount > 0


def delete_api_key(key_id: str) -> bool:
    with _write_lock, get_db() as db:
        cur = db.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
        return cur.rowcount > 0


def record_key_usage(key_id: str, prompt_tokens: int, completion_tokens: int) -> None:
    with _write_lock, get_db() as db:
        db.execute(
            "UPDATE api_keys SET requests = requests + 1,"
            " prompt_tokens = prompt_tokens + ?,"
            " completion_tokens = completion_tokens + ?,"
            " total_tokens = total_tokens + ?,"
            " last_used_at = ?"
            " WHERE id = ?",
            (prompt_tokens, completion_tokens,
             prompt_tokens + completion_tokens, utc_now(), key_id),
        )


# --------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------

def upsert_model(row: Dict[str, Any]) -> Dict[str, Any]:
    now = utc_now()
    with _write_lock, get_db() as db:
        existing = db.execute(
            "SELECT id FROM models WHERE api_id = ?", (row["api_id"],)
        ).fetchone()
        if existing:
            db.execute(
                "UPDATE models SET source=?, repo=?, filename=?, source_url=?,"
                " revision=?, display_name=?, quant=?, size_bytes=?, sha256=?,"
                " parts=?, status=?, error=?, is_default=?, updated_at=?"
                " WHERE id=?",
                (
                    row.get("source", "hf_repo"), row.get("repo", ""),
                    row.get("filename", ""), row.get("source_url", ""),
                    row.get("revision", "main"),
                    row.get("display_name", row["api_id"]),
                    row.get("quant", ""), row.get("size_bytes"),
                    row.get("sha256", ""), json.dumps(row.get("parts", [])),
                    row.get("status", "registered"), row.get("error"),
                    1 if row.get("is_default") else 0, now, existing["id"],
                ),
            )
            model_id = existing["id"]
        else:
            model_id = row.get("id") or uuid.uuid4().hex[:12]
            db.execute(
                "INSERT INTO models (id, api_id, source, repo, filename,"
                " source_url, revision, display_name, quant, size_bytes,"
                " sha256, parts, file_path, status, downloaded_bytes, error,"
                " is_default, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    model_id, row["api_id"], row.get("source", "hf_repo"),
                    row.get("repo", ""), row.get("filename", ""),
                    row.get("source_url", ""), row.get("revision", "main"),
                    row.get("display_name", row["api_id"]),
                    row.get("quant", ""), row.get("size_bytes"),
                    row.get("sha256", ""), json.dumps(row.get("parts", [])),
                    row.get("file_path", ""), row.get("status", "registered"),
                    0, row.get("error"),
                    1 if row.get("is_default") else 0, now, now,
                ),
            )
    return get_model(model_id) or {}


def list_models() -> List[Dict[str, Any]]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM models ORDER BY is_default DESC, created_at DESC"
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["parts"] = json.loads(item.get("parts") or "[]")
        item["is_default"] = bool(item.get("is_default"))
        out.append(item)
    return out


def get_model(model_id: str) -> Optional[Dict[str, Any]]:
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM models WHERE id = ? OR api_id = ?", (model_id, model_id)
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["parts"] = json.loads(item.get("parts") or "[]")
    item["is_default"] = bool(item.get("is_default"))
    return item


def update_model(model_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
    if not fields:
        return get_model(model_id)
    if "parts" in fields and not isinstance(fields["parts"], str):
        fields["parts"] = json.dumps(fields["parts"])
    if "is_default" in fields:
        fields["is_default"] = 1 if fields["is_default"] else 0
    cols = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [utc_now(), model_id]
    with _write_lock, get_db() as db:
        db.execute(
            f"UPDATE models SET {cols}, updated_at = ? WHERE id = ?", values
        )
    return get_model(model_id)


def delete_model_row(model_id: str) -> bool:
    with _write_lock, get_db() as db:
        cur = db.execute("DELETE FROM models WHERE id = ?", (model_id,))
        return cur.rowcount > 0


def any_model_ready() -> bool:
    with get_db() as db:
        row = db.execute(
            "SELECT 1 FROM models WHERE status = 'ready' LIMIT 1"
        ).fetchone()
    return row is not None


# --------------------------------------------------------------------------
# Request log
# --------------------------------------------------------------------------

def log_request(
    key_id: Optional[str],
    key_prefix: Optional[str],
    model: Optional[str],
    endpoint: str,
    prompt_tokens: int,
    completion_tokens: int,
    duration_ms: int,
    status_code: int,
    error: Optional[str] = None,
) -> None:
    with _write_lock, get_db() as db:
        db.execute(
            "INSERT INTO request_log (ts, key_id, key_prefix, model, endpoint,"
            " prompt_tokens, completion_tokens, total_tokens, duration_ms,"
            " status_code, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (utc_now(), key_id, key_prefix, model, endpoint, prompt_tokens,
             completion_tokens, prompt_tokens + completion_tokens, duration_ms,
             status_code, error),
        )
        # Keep the log bounded.
        db.execute(
            "DELETE FROM request_log WHERE id NOT IN ("
            "  SELECT id FROM request_log ORDER BY id DESC LIMIT ?)",
            (settings.request_log_limit,),
        )


def recent_requests(limit: int = 50) -> List[Dict[str, Any]]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM request_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def usage_summary() -> Dict[str, int]:
    with get_db() as db:
        row = db.execute(
            "SELECT COUNT(*) AS requests,"
            " COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,"
            " COALESCE(SUM(completion_tokens), 0) AS completion_tokens,"
            " COALESCE(SUM(total_tokens), 0) AS total_tokens"
            " FROM request_log"
        ).fetchone()
    return dict(row)


# --------------------------------------------------------------------------
# Key/value settings (active model id, runtime overrides)
# --------------------------------------------------------------------------

def get_setting(key: str, default: Optional[str] = None) -> Optional[str]:
    with get_db() as db:
        row = db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    with _write_lock, get_db() as db:
        db.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def require_model_or_404(model_id: str) -> Dict[str, Any]:
    model = get_model(model_id)
    if not model:
        raise GatewayHTTPError(
            404, f"Model '{model_id}' is not registered.", code="model_not_found"
        )
    return model
