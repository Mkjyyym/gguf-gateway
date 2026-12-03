# 🦙 GGUF Gateway

**An OpenAI-compatible API gateway for GGUF models — OpenRouter-style key management, a live dashboard, and llama.cpp inference, designed to deploy on Railway in one click.**

Pre-configured to download and serve [`llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF`](https://huggingface.co/llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF) as the default model (auto-picking a balanced quantization such as `Q4_K_M` when the repo lists one), with full support for adding, downloading, swapping, unloading and deleting additional GGUF models at runtime.

---

## Feature highlights

| Area | What you get |
| --- | --- |
| **OpenAI-compatible API** | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` — non-streaming **and** SSE streaming (`data: {…}` / `data: [DONE]`) |
| **Auth** | `Authorization: Bearer sk-…` or `X-API-Key`, hashed keys (SHA-256) stored in SQLite, optional `MASTER_API_KEY`, per-key request/token usage tracking |
| **Dashboard** | Base URL + API key manager, Hugging Face repo inspector (lists every `.gguf` with sizes, recommends `Q4_K_M`-style balanced quants), model lifecycle (download / resume / cancel / activate / unload / delete), live playground with streaming, copyable cURL + Python snippets |
| **Model downloads** | Resumable (Range + `.part` files), SHA-256 verified against Hugging Face LFS metadata, supports split GGUFs (`-00001-of-000NN`), gated repos via `HF_TOKEN`, direct `.gguf` URLs and local server paths |
| **Safe swapping** | Loads are serialized and always unload the resident model first — two models are never in memory at once; inference itself is serialized (llama.cpp is not thread-safe) |
| **Hardening** | Clean OpenAI-style errors (`401`, `404`, `409`, `502`, `503`) instead of crashes; DB + disk + HF outages degrade gracefully; health endpoint with storage/runtime info |
| **Railway-ready** | `Dockerfile` (compiles llama.cpp), `railway.toml`, health checks, `/data` volume persistence with automatic `./data` fallback locally |

## Architecture

```
┌──────────────┐   HTTP    ┌─────────────────────────────────────────────┐
│   Browser    ├──────────►│ FastAPI (uvicorn)                           │
│  dashboard   │           │  ├─ /            dashboard (static files)   │
└──────────────┘           │  ├─ /api/*     management + admin token     │
┌──────────────┐           │  ├─ /v1/*      OpenAI API (API keys)        │
│ OpenAI SDK / ├──────────►│  ├─ DownloadManager (resumable, verified)   │
│  curl / app  │           │  └─ ModelRuntime (llama.cpp, serialized)    │
└──────────────┘           └───────────────┬─────────────────────────────┘
                                           │
                     ┌─────────────────────┼──────────────────────┐
                     ▼                     ▼                      ▼
              SQLite (gateway.db)   /data/models/*.gguf     Hugging Face
              keys·models·usage     persistent volume       (list/download)
```

**Stack:** Python 3.12 · FastAPI + Uvicorn · `llama-cpp-python` 0.3.38 · `huggingface_hub` + `requests` (resumable downloads) · SQLite (WAL) · vanilla-JS dashboard (no build step).

---

## Quick start (local)

```bash
# 1. Toolchain for llama.cpp (Linux/macOS)
pip install cmake ninja wheel

# 2. Install
pip install -r requirements.txt          # compiles llama-cpp-python from source

# 3. Configure (optional — sensible defaults ship with the project)
cp .env.example .env                     # edit as needed

# 4. Run
python run.py                            # http://localhost:8080
```

Open **http://localhost:8080** → the dashboard boots. With the default
`AUTO_DOWNLOAD_DEFAULT=true`, the gateway immediately registers the default
repo and starts downloading the recommended quantization in the background;
once downloaded it loads into memory (`AUTO_LOAD_DEFAULT=true`).

> Tip: for a fast smoke test, set `AUTO_DOWNLOAD_DEFAULT=false` and add a small
> model (e.g. `ggml-org/smollm2-360M-instruct-Q8_0-GGUF`, ≈ 390 MB) from the
> dashboard instead.

## Deploy to Railway

1. **Push to GitHub**

   ```bash
   git init && git add . && git commit -m "GGUF Gateway"
   git remote add origin https://github.com/<you>/gguf-gateway.git
   git push -u origin main
   ```

   (`.gitignore` already excludes `data/`, `models/`, `*.gguf`, `*.db`.)

2. **Create the project on Railway**
   - railway.app → **New Project → Deploy from GitHub repo** → pick the repo.
   - Railway auto-detects `railway.toml` (Dockerfile build, `/health` health check).
   - The Docker build compiles llama.cpp — the first build takes **10–20 minutes**; later builds are cached.

3. **Mount a persistent volume** (models must survive redeploys)
   - Service → **Variables / Volumes** → add a Volume mounted at **`/data`**.
   - Size it for your models: a 9B Q4_K_M GGUF is ≈ **5–7 GB**; plus `.part`
     headroom during downloads and the SQLite DB.

4. **Set variables** (Service → Variables)

   | Variable | Why |
   | --- | --- |
   | `ADMIN_TOKEN=<random-secret>` | Protects the dashboard + `/api/*` on your public domain. **Set this.** |
   | `MASTER_API_KEY=sk-…` (optional) | A fixed key that always works, useful for CI before you create dashboard keys |
   | `HF_TOKEN` | Only needed for gated/private repos |
   | `N_CTX=4096` | Context window — see sizing below |
   | `AUTO_DOWNLOAD_DEFAULT` / `AUTO_LOAD_DEFAULT` | `true` to bootstrap the default model on boot |

5. **Open your domain** → generate a key in **API Keys**, download the model in
   **Models**, hit **Activate**, then test it in the **Playground** or with:

   ```bash
   curl -N https://<your-domain>.up.railway.app/v1/chat/completions \
     -H "Authorization: Bearer sk-your-key" \
     -H "Content-Type: application/json" \
     -d '{"model": "llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF/<file>.gguf",
          "messages": [{"role": "user", "content": "Hello!"}],
          "stream": true}'
   ```

> **Memory guidance:** plan **(model file size) + (KV cache ≈ 0.4–1 GB per 4k ctx at Q4 models) + ~0.5 GB overhead**. For a 9B Q4_K_M at `N_CTX=4096`, an 8 GB plan is comfortable; drop to `N_CTX=2048` or a smaller quant if you see `503 model_load_failed` / OOM restarts.

---

## The dashboard

- **Overview** — Base URL (copyable), loaded model, storage free/total, usage counters, runtime settings (`n_ctx`, `n_threads`, `n_gpu_layers`, auto-swap) and a recent-requests log.
- **API Keys** — create (`sk-…`, shown once), enable/disable, delete, per-key usage (requests, prompt/completion/total tokens). Keys are stored hashed; the dashboard never shows them again.
- **Models** — HF repo inspector (`owner/repo` or full URL → file list with sizes + recommended quant badge), add models from an HF file URL, a direct `.gguf` URL, or a local server path; per-model progress bars, resume/pause, activate/unload, delete (with `force`).
- **Playground** — pick a ready model + key, tune temperature/max tokens, stream responses (Stop button aborts cleanly). Keys live in your browser's `localStorage` only.
- **API Snippets** — copy-ready cURL (streaming + non-streaming + `/models`) and Python OpenAI-SDK snippets generated from **your** Base URL, key and model.

## API reference

### OpenAI-compatible (auth: API key)

| Endpoint | Description |
| --- | --- |
| `GET /v1/models` | Registered models in OpenAI `list` format (`status`, `quant`, `size_bytes` as extra fields) |
| `POST /v1/chat/completions` | `model`, `messages`, `temperature`, `top_p`, `max_tokens`/`max_completion_tokens`, `stop`, `stream`, `stream_options.include_usage` |
| `POST /v1/completions` | Legacy text completions, same parameter set + `prompt` |

Notes: omitting `model` uses the active model; requesting a ready-but-inactive model **auto-swaps** (unload → load) when `AUTO_SWAP_ON_REQUEST=true`, otherwise returns `409`. Streaming `usage` is `prompt_tokens` (tokenizer estimate) + `completion_tokens` (one per SSE delta).

### Management (`/api/*`, auth: `X-Admin-Token` when `ADMIN_TOKEN` is set)

| Endpoint | Description |
| --- | --- |
| `GET /api/overview` | Base URL, counts, storage, runtime state |
| `GET/POST /api/keys` · `PATCH/DELETE /api/keys/{id}` | Key lifecycle (POST returns the full key **once**) |
| `GET /api/hf/list?repo=owner/repo` | All `.gguf` siblings + sizes + recommended quant |
| `POST /api/models` | Register a model: `{"source":"hf_repo","repo":"owner/repo","file":"…gguf"}` or `{"source":"hf_url","url":…}` / `{"source":"direct_url","url":…}` / `{"source":"local","path":…}` |
| `GET /api/models` · `GET /api/models/{id}` | Registry + live status (`busy`, `runtime_loaded`) |
| `POST /api/models/{id}/download` | Queue/resume download |
| `POST /api/models/{id}/cancel` | Pause an active download (resumable) |
| `POST /api/models/{id}/refresh` | Re-list HF metadata (sizes/checksums) |
| `POST /api/models/{id}/activate` | Load into memory (unloads previous model first) |
| `POST /api/models/{id}/unload` | Free memory |
| `DELETE /api/models/{id}?force=true` | Remove files + registry row (`force` cancels/unloads first) |
| `GET/PUT /api/settings` | `n_ctx`, `n_threads`, `n_gpu_layers`, `auto_swap_on_request` |
| `GET /api/usage/recent?limit=50` | Request log |
| `GET /health` | Public: status, loaded model, storage, runtime config |

### Error contract

Errors always use the OpenAI shape: `{"error": {"message", "type", "param", "code"}}`.
`401 invalid_api_key` · `404 model_not_found/repo_not_found` · `409 model_downloading / model_not_ready / model_not_active` · `502 upstream_error` (HF unreachable / rate-limited) · `503 model_load_failed` (OOM / corrupt file).

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `/data` (falls back to `./data`) | SQLite + derived state location |
| `MODELS_DIR` | `$DATA_DIR/models` | GGUF storage |
| `DEFAULT_HF_REPO` | `llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF` | Repo registered & downloaded at first boot |
| `DEFAULT_GGUF_FILE` | *(empty)* | Pin a specific file; empty = auto-pick best quant |
| `AUTO_DOWNLOAD_DEFAULT` | `true` | Queue the default download at boot |
| `AUTO_LOAD_DEFAULT` | `true` | Load into memory once downloaded |
| `HF_TOKEN` | *(empty)* | Gated/private repo access |
| `HF_ENDPOINT` | `https://huggingface.co` | Swap to a mirror if rate-limited |
| `HF_TIMEOUT_SECONDS` | `30` | Metadata timeout |
| `MASTER_API_KEY` | *(empty)* | Fixed extra key accepted by `/v1/*` |
| `ADMIN_TOKEN` | *(empty)* | Protects dashboard + `/api/*` (set it on Railway) |
| `N_CTX` | `4096` | Context window (memory!) |
| `N_THREADS` | `0` = auto | CPU threads |
| `N_GPU_LAYERS` | `0` | Offload layers (0 on CPU-only hosts) |
| `AUTO_SWAP_ON_REQUEST` | `true` | Swap models when `/v1` requests name an inactive model |
| `MAX_TOKENS_CAP` | `16384` | Upper bound on `max_tokens` per request |
| `DOWNLOAD_WORKERS` | `2` | Parallel download slots |
| `REQUEST_LOG_LIMIT` | `5000` | Rows kept in `request_log` |

## Design notes & limitations

- **One model resident at a time.** Loads/unloads/generation are serialized with locks; concurrent requests queue on the generation lock. This is deliberate — llama.cpp models are not thread-safe and holding two models doubles memory.
- **Streaming `usage` is estimated** (`prompt_tokens` via the tokenizer, `completion_tokens` per SSE delta); non-streaming responses return exact llama.cpp usage.
- **Split GGUFs** (`-00001-of-000NN.gguf`) are downloaded in full; the first shard is passed to llama.cpp, which auto-loads the remaining shards from the same directory.
- **Concurrent generation** is serialized; for higher throughput run one gateway per model/replica on separate Railway services.
- The dashboard's playground stores chosen keys in **localStorage** (never on the server); created keys are SHA-256 hashed server-side.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `502 hf_rate_limited` / HTTP 429 on listing | Hugging Face is rate-limiting your IP. Wait a few minutes, set `HF_TOKEN`, or set `HF_ENDPOINT=https://hf-mirror.com` and press **Re-list HF files**. |
| `503 model_load_failed` with OOM in logs | Lower `N_CTX` (e.g. 2048), pick a smaller quant (Q4_K_M → Q3_K_M → Q2_K), or upgrade the plan. |
| Download stuck / fails mid-way | Press **Download** again — it resumes from the `.part` file. Check the storage card for free GB. |
| `409 model_file_missing` | The volume was reset or the file was removed externally; press **Download** to re-fetch. |
| Dashboard shows "admin token required" | `ADMIN_TOKEN` is set server-side; enter it once in the dialog (stored in the browser only). |
| Model never becomes `ready` | Check the model card error text; `Re-list HF files` refreshes sizes/checksums, then retry. |

## Project layout

```
gguf-gateway/
├── app/
│   ├── main.py          # FastAPI app, startup bootstrap, error handlers
│   ├── config.py        # env-driven settings + /data fallback
│   ├── database.py      # SQLite: keys, model registry, request log, settings
│   ├── security.py      # API-key + admin-token auth
│   ├── schemas.py       # Pydantic request models
│   ├── hf_service.py    # repo normalization, listing, quant recommendation
│   ├── downloads.py     # resumable, checksummed download manager
│   ├── runtime.py       # llama.cpp load/unload/generate, serialized
│   ├── openai_api.py    # /v1/models, /v1/chat/completions, /v1/completions
│   ├── manage_api.py    # /api/* management endpoints
│   └── static/          # dashboard (index.html, app.js, style.css)
├── run.py               # local dev entrypoint
├── requirements.txt
├── Dockerfile
├── railway.toml
├── .env.example
└── .gitignore
```
