"""Central configuration for the GGUF Gateway.

Every value can be overridden through environment variables (see .env.example).
When DATA_DIR is not set, the gateway tries to use /data (Railway persistent
volume) and falls back to ./data if that path is not writable.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


def _resolve_data_dir() -> str:
    """Pick a writable data directory: explicit DATA_DIR, /data, then ./data."""
    explicit = os.environ.get("DATA_DIR", "").strip()
    if explicit:
        os.makedirs(explicit, exist_ok=True)
        return explicit
    for candidate in ("/data", "./data"):
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_probe")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.remove(probe)
            return candidate
        except OSError:
            continue
    # Last resort: the process working directory itself.
    return os.getcwd()


def _resolve_models_dir(data_dir: str) -> str:
    explicit = os.environ.get("MODELS_DIR", "").strip()
    if explicit:
        os.makedirs(explicit, exist_ok=True)
        return explicit
    path = os.path.join(data_dir, "models")
    os.makedirs(path, exist_ok=True)
    return path


@dataclass
class Settings:
    # Persistence
    data_dir: str = field(default_factory=_resolve_data_dir)
    models_dir: str = ""
    db_path: str = ""

    # Default model bootstrap
    default_hf_repo: str = field(
        default_factory=lambda: _env_str(
            "DEFAULT_HF_REPO",
            "llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF",
        )
    )
    # Empty string means "auto-pick the recommended quantization from the repo".
    default_gguf_file: str = field(
        default_factory=lambda: _env_str("DEFAULT_GGUF_FILE", "")
    )
    auto_download_default: bool = field(
        default_factory=lambda: _env_bool("AUTO_DOWNLOAD_DEFAULT", True)
    )
    auto_load_default: bool = field(
        default_factory=lambda: _env_bool("AUTO_LOAD_DEFAULT", True)
    )

    # Hugging Face
    hf_token: str = field(default_factory=lambda: _env_str("HF_TOKEN", ""))
    hf_endpoint: str = field(
        default_factory=lambda: _env_str("HF_ENDPOINT", "https://huggingface.co")
    )
    hf_timeout_seconds: int = field(
        default_factory=lambda: _env_int("HF_TIMEOUT_SECONDS", 30)
    )

    # Auth
    master_api_key: str = field(default_factory=lambda: _env_str("MASTER_API_KEY", ""))
    admin_token: str = field(default_factory=lambda: _env_str("ADMIN_TOKEN", ""))

    # Inference runtime defaults (adjustable later via /api/settings)
    n_ctx: int = field(default_factory=lambda: _env_int("N_CTX", 4096))
    n_threads: int = field(default_factory=lambda: _env_int("N_THREADS", 0))
    n_gpu_layers: int = field(default_factory=lambda: _env_int("N_GPU_LAYERS", 0))
    auto_swap_on_request: bool = field(
        default_factory=lambda: _env_bool("AUTO_SWAP_ON_REQUEST", True)
    )

    # Guardrails
    max_tokens_cap: int = field(default_factory=lambda: _env_int("MAX_TOKENS_CAP", 16384))
    download_workers: int = field(default_factory=lambda: _env_int("DOWNLOAD_WORKERS", 2))
    request_log_limit: int = field(default_factory=lambda: _env_int("REQUEST_LOG_LIMIT", 5000))

    version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not self.models_dir:
            self.models_dir = _resolve_models_dir(self.data_dir)
        if not self.db_path:
            self.db_path = os.path.join(self.data_dir, "gateway.db")
        os.makedirs(self.models_dir, exist_ok=True)

    # -- helpers ------------------------------------------------------------

    @property
    def effective_threads(self) -> int:
        return self.n_threads if self.n_threads > 0 else (os.cpu_count() or 4)

    def storage_stats(self) -> dict:
        target = self.models_dir if os.path.isdir(self.models_dir) else self.data_dir
        try:
            usage = shutil.disk_usage(target)
            return {
                "models_dir": target,
                "free_gb": round(usage.free / 1024**3, 2),
                "total_gb": round(usage.total / 1024**3, 2),
            }
        except OSError:
            return {"models_dir": target, "free_gb": None, "total_gb": None}


settings = Settings()
