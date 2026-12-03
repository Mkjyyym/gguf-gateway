"""Hugging Face integration: repo normalization, GGUF listing, sizes, quants.

All network calls are plain HTTPS so they can be pointed at a mirror with
HF_ENDPOINT (huggingface_hub supports the same variable for metadata calls).
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlparse

import requests
from huggingface_hub import HfApi
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from .config import settings
from .errors import GatewayHTTPError, upstream

GGUF_EXT = ".gguf"

# Ordered from "balanced quality/size" to "largest". Q4_K_M is the classic
# balanced pick, so it tops the list.
QUANT_PREFERENCE = [
    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_0", "IQ4_XS", "Q4_K_XL",
    "Q3_K_M", "Q3_K_L", "Q6_K", "Q5_K_S", "Q8_0",
    "IQ3_M", "IQ3_XXS", "Q3_K_S", "IQ2_M", "Q2_K", "Q2_K_S",
    "F16", "BF16", "F32",
]

_QUANT_RE = re.compile(
    r"(?i)(?<![a-z0-9])(IQ[0-9](?:_[A-Z0-9]+)*|Q[0-9](?:_[A-Z0-9]+)*|"
    r"BF16|FP32|FP16|F32|F16|MXFP4(?:_MOE)?|TQ[0-9]_[01])(?![a-z0-9])"
)

_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

_HF_URL_RE = re.compile(
    r"^https?://(?:huggingface\.co|hf-mirror\.com)/"
    r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
    r"(?:/(?:blob|resolve|raw|tree)/([^/]+))?/(.+?)$",
    re.IGNORECASE,
)


def hf_endpoint() -> str:
    return settings.hf_endpoint.rstrip("/")


def hf_headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {"User-Agent": "gguf-gateway/1.0"}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"
    if extra:
        headers.update(extra)
    return headers


def normalize_repo(value: str) -> str:
    """Accept 'owner/repo' or any https://huggingface.co/... repo URL."""
    value = (value or "").strip().rstrip("/")
    if not value:
        raise GatewayHTTPError(400, "Repository must not be empty.")
    if value.startswith("http://") or value.startswith("https://"):
        parsed = urlparse(value)
        path = parsed.path.strip("/")
        parts = [p for p in path.split("/") if p]
        if len(parts) < 2:
            raise GatewayHTTPError(
                400, f"URL does not contain owner/repo: {value}", code="bad_hf_url"
            )
        return f"{parts[0]}/{parts[1]}"
    parts = [p for p in value.split("/") if p]
    if len(parts) != 2:
        raise GatewayHTTPError(
            400,
            "Use 'owner/repo' or a full https://huggingface.co/owner/repo URL.",
            code="bad_hf_repo",
        )
    return f"{parts[0]}/{parts[1]}"


def parse_hf_url(url: str) -> Dict[str, str]:
    """Extract (repo, filename, revision) from a resolve/blob/raw HF file URL."""
    url = (url or "").strip().split("?")[0].split("#")[0]
    match = _HF_URL_RE.match(url)
    if not match:
        raise GatewayHTTPError(
            400,
            "Not a Hugging Face file URL. Use https://huggingface.co/owner/repo/"
            "resolve/main/file.gguf or 'owner/repo'.",
            code="bad_hf_url",
        )
    owner, name, revision, filename = match.groups()
    return {
        "repo": f"{owner}/{name}",
        "filename": filename,
        "revision": revision or "main",
    }


def resolve_url(repo: str, filename: str, revision: str = "main") -> str:
    """Direct (CDN-redirecting) download URL for a repo file."""
    return (
        f"{hf_endpoint()}/{repo}/resolve/{quote(revision, safe='')}/{quote(filename)}"
    )


def _extract_lfs(sibling: Any) -> Dict[str, Any]:
    lfs = getattr(sibling, "lfs", None)
    if isinstance(lfs, dict):
        return lfs
    if lfs is not None:
        try:
            return dict(vars(lfs))
        except TypeError:
            return {}
    return {}


def _classify(filename: str) -> Dict[str, Any]:
    split_match = _SPLIT_RE.search(filename)
    is_split = bool(split_match)
    quant_match = _QUANT_RE.search(filename)
    quant = quant_match.group(1).upper() if quant_match else ""
    return {
        "filename": filename,
        "is_split": is_split,
        "split_index": int(split_match.group(1)) if split_match else None,
        "split_total": int(split_match.group(2)) if split_match else None,
        "quant": quant,
    }


def _split_index(filename: str) -> Optional[int]:
    m = _SPLIT_RE.search(filename)
    return int(m.group(1)) if m else None


def _quant_rank(quant: str) -> int:
    q = (quant or "").upper()
    for i, pref in enumerate(QUANT_PREFERENCE):
        if q.startswith(pref):
            return i
    return len(QUANT_PREFERENCE) + 1


def _recommend(files: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Pick the balanced quantization: prefer Q4_K_M, then smaller ranks,
    tie-break on smaller size."""
    if not files:
        return None
    # Group split files by (group prefix, total), non-split files stand alone.
    # Split status is derived from the filename itself so callers that pass
    # raw metadata dicts still group correctly.
    candidates: List[Dict[str, Any]] = []
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for f in files:
        if f.get("is_split") or _SPLIT_RE.search(f["filename"]):
            key = _SPLIT_RE.sub("", f["filename"], count=1).lower()
            groups.setdefault(key, []).append(f)
        else:
            candidates.append(f)
    for key, group in groups.items():
        group = sorted(group, key=lambda g: g.get("split_index") or _split_index(g["filename"]) or 0)
        total = sum(g.get("size") or 0 for g in group)
        candidates.append(
            {
                "filename": group[0]["filename"],
                "size": total,
                "quant": group[0].get("quant", ""),
                "is_split": True,
                "parts": [g["filename"] for g in group],
            }
        )
    ranked = sorted(
        candidates,
        key=lambda c: (_quant_rank(c.get("quant", "")), c.get("size") or 0),
    )
    return ranked[0] if ranked else None


def list_repo_gguf_files(repo: str, revision: str = "main") -> Dict[str, Any]:
    """Fetch repo metadata and return .gguf siblings with sizes + a recommendation."""
    repo = normalize_repo(repo)
    api = HfApi(endpoint=hf_endpoint(), token=settings.hf_token or None)
    try:
        info = api.model_info(repo, revision=revision, files_metadata=True,
                              timeout=settings.hf_timeout_seconds)
    except RepositoryNotFoundError as exc:
        raise GatewayHTTPError(
            404,
            f"Hugging Face repository '{repo}' does not exist (or requires HF_TOKEN).",
            code="repo_not_found",
        ) from exc
    except RevisionNotFoundError as exc:
        raise GatewayHTTPError(
            404, f"Revision '{revision}' not found on '{repo}'.",
            code="revision_not_found",
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(exc, "response", None)
        code = status.status_code if status is not None else 502
        if code == 429:
            raise GatewayHTTPError(
                429,
                "Hugging Face rate limit reached (HTTP 429). Wait a moment, set "
                "HF_TOKEN, or point HF_ENDPOINT at a mirror and retry.",
                code="hf_rate_limited",
            ) from exc
        if code in (401, 403):
            raise GatewayHTTPError(
                403,
                "Hugging Face rejected the request (gated/private repo?). "
                "Check HF_TOKEN.",
                code="hf_forbidden",
            ) from exc
        raise upstream(f"Hugging Face request failed (HTTP {code}).") from exc
    except (requests.RequestException, OSError) as exc:
        raise upstream(f"Cannot reach {hf_endpoint()}: {exc}") from exc

    files: List[Dict[str, Any]] = []
    for sibling in info.siblings or []:
        name = getattr(sibling, "rfilename", None) or ""
        if not name.lower().endswith(GGUF_EXT):
            continue
        lfs = _extract_lfs(sibling)
        size = getattr(sibling, "size", None)
        if not size:
            size = lfs.get("size") or lfs.get("lfs_size") or 0
        entry = _classify(name)
        entry["size"] = size or 0
        entry["sha256"] = (lfs.get("oid") or lfs.get("sha256") or "") if lfs else ""
        files.append(entry)

    files.sort(key=lambda f: f["filename"].lower())
    recommended = _recommend(files)
    payload = {
        "repo": repo,
        "revision": revision,
        "gated": bool(getattr(info, "gated", False)),
        "endpoint": hf_endpoint(),
        "files": files,
        "recommended": recommended,
        "total_gguf_files": len(files),
    }
    return payload


def parts_for(filename: str, files: List[Dict[str, Any]]) -> List[str]:
    """If the file is shard 1-of-N, return every shard in order."""
    if _SPLIT_RE.search(filename):
        prefix = _SPLIT_RE.sub("", filename, count=1)
        total = _SPLIT_RE.search(filename).group(2)  # type: ignore[union-attr]
        return [
            f"{prefix}-{i:05d}-of-{total}.gguf" for i in range(1, int(total) + 1)
        ]
    return [filename]


def pick_default_file(
    default_file: str, listing: Optional[Dict[str, Any]], repo: str
) -> str:
    """Decide which GGUF to bootstrap from the default repo."""
    if default_file:
        return default_file
    if not listing:
        return ""
    rec = listing.get("recommended")
    if rec:
        return rec["filename"]
    files = listing.get("files") or []
    return files[0]["filename"] if files else ""
