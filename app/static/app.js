/* GGUF Gateway dashboard logic — vanilla JS, no dependencies. */
"use strict";

/* ---------------------------------------------------------------- state */
const state = {
  adminToken: localStorage.getItem("gg_admin_token") || "",
  pgKeys: JSON.parse(localStorage.getItem("gg_keys") || "[]"), // [{id,name,key}]
  models: [],
  keys: [],
  overview: null,
  activeTab: "overview",
  chat: [],            // [{role, content}]
  chatController: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

/* ---------------------------------------------------------------- utils */
function esc(s) {
  return String(s == null ? "" : s)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function fmtBytes(n) {
  if (n == null || isNaN(n)) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = Number(n), i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v >= 100 || i === 0 ? 0 : 1)} ${units[i]}`;
}

function fmtTime(iso) {
  if (!iso) return "—";
  try {
    const d = new Date(iso);
    return d.toLocaleString(undefined, { month: "short", day: "numeric",
      hour: "2-digit", minute: "2-digit" });
  } catch { return iso; }
}

let toastTimer = null;
function toast(msg, isError) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.toggle("error", !!isError);
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 4200);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied to clipboard");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    toast("Copied to clipboard");
  }
}

function baseUrl() {
  return `${window.location.origin}/v1`;
}

/* ---------------------------------------------------------------- API */
class ApiError extends Error {
  constructor(status, payload) {
    const msg = payload && payload.error && payload.error.message
      ? payload.error.message : `HTTP ${status}`;
    super(msg);
    this.status = status;
    this.payload = payload;
  }
}

async function api(path, options = {}) {
  const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
  if (state.adminToken) headers["X-Admin-Token"] = state.adminToken;
  const resp = await fetch(path, { ...options, headers });
  if (resp.status === 401 && !path.startsWith("/v1/")) {
    openAdminModal();
    throw new ApiError(401, await resp.json().catch(() => null));
  }
  if (!resp.ok) {
    throw new ApiError(resp.status, await resp.json().catch(() => null));
  }
  return resp.json();
}

async function apiSend(path, method, body) {
  const headers = { "Content-Type": "application/json" };
  if (state.adminToken) headers["X-Admin-Token"] = state.adminToken;
  const resp = await fetch(path, {
    method, headers, body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (resp.status === 401 && !path.startsWith("/v1/")) {
    openAdminModal();
    throw new ApiError(401, await resp.json().catch(() => null));
  }
  if (!resp.ok) throw new ApiError(resp.status, await resp.json().catch(() => null));
  return resp.json();
}

function openAdminModal() {
  $("#modal-admin").classList.remove("hidden");
  $("#admin-token-input").focus();
}

/* ---------------------------------------------------------------- tabs */
$$("#tabs .tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$("#tabs .tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    state.activeTab = tab;
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    if (tab === "overview") refreshOverview();
    if (tab === "keys") refreshKeys();
    if (tab === "models") refreshModels();
    if (tab === "snippets") renderSnippets();
    if (tab === "playground") renderPlaygroundSelects();
  });
});

/* ---------------------------------------------------------------- overview */
async function refreshOverview() {
  try {
    const ov = await api("/api/overview");
    state.overview = ov;
    $("#base-url").textContent = ov.base_url;

    const svc = {
      "version": ov.version,
      "llama.cpp": ov.llama_cpp_installed ? "installed" : "MISSING",
      "HF endpoint": ov.hf_endpoint,
      "HF token": ov.hf_token_set ? "set" : "not set",
      "Admin protected": ov.admin_protected ? "yes" : "no",
      "Master key": ov.master_key_set ? "set" : "not set",
    };
    $("#ov-service").innerHTML = Object.entries(svc).map(([k, v]) =>
      `<div class="row"><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join("");

    const rs = ov.runtime_state || {};
    const modelHtml = [];
    modelHtml.push(`<div class="row"><span class="k">Loaded in memory</span><span class="v">${esc(ov.loaded_model || "none")}</span></div>`);
    if (rs.loading) modelHtml.push(`<div class="row"><span class="k">State</span><span class="v">loading…</span></div>`);
    if (rs.load_error) modelHtml.push(`<div class="row"><span class="k">Last error</span><span class="v">${esc(rs.load_error)}</span></div>`);
    modelHtml.push(`<div class="row"><span class="k">Swaps this boot</span><span class="v">${esc(rs.swaps ?? 0)}</span></div>`);
    $("#ov-model").innerHTML = modelHtml.join("");

    const st = ov.storage || {};
    const used = st.total_gb && st.free_gb ? st.total_gb - st.free_gb : null;
    if (st.total_gb) {
      $("#ov-storage").innerHTML =
        `<div class="row"><span class="k">Path</span><span class="v">${esc(st.models_dir)}</span></div>` +
        `<div class="row"><span class="k">Free</span><span class="v">${st.free_gb} GB</span></div>` +
        `<div class="row"><span class="k">Total</span><span class="v">${st.total_gb} GB</span></div>`;
      $("#ov-storage-bar").style.width = `${Math.min(100, (used / st.total_gb) * 100)}%`;
      $("#ov-storage-hint").textContent = "Persistent volume should be mounted at /data on Railway.";
    } else {
      $("#ov-storage").innerHTML = `<div class="row"><span class="k">Path</span><span class="v">${esc(st.models_dir)}</span></div>`;
    }

    const c = ov.counts || {};
    $("#ov-usage").innerHTML = [
      ["API keys", c.api_keys], ["Models", c.models], ["Requests", c.requests],
      ["Prompt tokens", c.prompt_tokens], ["Completion tokens", c.completion_tokens],
      ["Total tokens", c.total_tokens],
    ].map(([k, v]) => `<div class="row"><span class="k">${esc(k)}</span><span class="v">${esc(v ?? 0)}</span></div>`).join("");

    $("#set-n-ctx").value = ov.runtime.n_ctx;
    $("#set-n-threads").value = ov.runtime.n_threads;
    $("#set-n-gpu").value = ov.runtime.n_gpu_layers;
    $("#set-autoswap").checked = !!ov.runtime.auto_swap_on_request;

    await refreshUsageTable();
  } catch (e) {
    if (!(e instanceof ApiError) || e.status !== 401) toast(e.message, true);
  }
}

async function refreshUsageTable() {
  try {
    const data = await api("/api/usage/recent?limit=50");
    const tbody = $("#usage-table tbody");
    tbody.innerHTML = (data.requests || []).map((r) => `<tr>
      <td>${esc(fmtTime(r.ts))}</td>
      <td>${esc(r.key_prefix || r.key_id || "—")}</td>
      <td class="wrap">${esc(r.model || "—")}</td>
      <td>${esc(r.endpoint)}</td>
      <td>${esc(r.prompt_tokens)}</td>
      <td>${esc(r.completion_tokens)}</td>
      <td>${esc(r.total_tokens)}</td>
      <td>${esc(r.duration_ms)}</td>
      <td>${r.status_code === 200 ? '<span class="badge ok">200</span>' : `<span class="badge err">${esc(r.status_code)}</span>`}</td>
    </tr>`).join("") || `<tr><td colspan="9" style="color:var(--text-dim)">No requests yet.</td></tr>`;
  } catch (e) { /* silent */ }
}

$("#runtime-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    await apiSend("/api/settings", "PUT", {
      n_ctx: Number($("#set-n-ctx").value),
      n_threads: Number($("#set-n-threads").value),
      n_gpu_layers: Number($("#set-n-gpu").value),
      auto_swap_on_request: $("#set-autoswap").checked,
    });
    toast("Runtime settings saved. Unload + Activate to apply.");
    refreshOverview();
  } catch (e) { toast(e.message, true); }
});

$("#refresh-usage").addEventListener("click", refreshUsageTable);

/* ---------------------------------------------------------------- keys */
async function refreshKeys() {
  try {
    const data = await api("/api/keys");
    state.keys = data.keys || [];
    const tbody = $("#keys-table tbody");
    tbody.innerHTML = state.keys.map((k) => `<tr>
      <td>${esc(k.name)}</td>
      <td><code>${esc(k.key_prefix)}…</code></td>
      <td>${k.enabled ? '<span class="badge ok">enabled</span>' : '<span class="badge idle">disabled</span>'}</td>
      <td>${esc(k.requests)}</td>
      <td>${esc(k.prompt_tokens)}</td>
      <td>${esc(k.completion_tokens)}</td>
      <td>${esc(k.total_tokens)}</td>
      <td>${esc(fmtTime(k.last_used_at))}</td>
      <td>
        <button class="btn btn-sm" data-key-toggle="${esc(k.id)}" data-enabled="${k.enabled ? "1" : "0"}">${k.enabled ? "Disable" : "Enable"}</button>
        <button class="btn btn-sm btn-danger" data-key-delete="${esc(k.id)}">Delete</button>
      </td>
    </tr>`).join("") || `<tr><td colspan="9" style="color:var(--text-dim)">No keys yet — create one above.</td></tr>`;

    $$("[data-key-toggle]").forEach((b) => b.addEventListener("click", async () => {
      try {
        await apiSend(`/api/keys/${b.dataset.keyToggle}`, "PATCH", { enabled: b.dataset.enabled !== "1" });
        refreshKeys();
      } catch (e) { toast(e.message, true); }
    }));
    $$("[data-key-delete]").forEach((b) => b.addEventListener("click", () => {
      confirmAction("Delete API key?", "Requests using this key will start failing immediately. This cannot be undone.", async () => {
        try {
          await apiSend(`/api/keys/${b.dataset.keyDelete}`, "DELETE");
          toast("Key deleted");
          refreshKeys();
        } catch (e) { toast(e.message, true); }
      });
    }));
  } catch (e) {
    if (!(e instanceof ApiError) || e.status !== 401) toast(e.message, true);
  }
}

$("#key-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const name = $("#key-name").value.trim() || "default";
  try {
    const data = await apiSend("/api/keys", "POST", { name });
    $("#new-key-value").textContent = data.key;
    $("#modal-key").classList.remove("hidden");
    $("#key-name").value = "";
    addPlaygroundKey({ id: data.id, name: data.name, key: data.key });
    refreshKeys();
  } catch (e) { toast(e.message, true); }
});

$("#copy-new-key").addEventListener("click", () => copyText($("#new-key-value").textContent));
$("#use-new-key").addEventListener("click", () => {
  $("#modal-key").classList.add("hidden");
  renderPlaygroundSelects();
  switchTab("playground");
  toast("Key added to the playground (stored in this browser only)");
});

/* ---------------------------------------------------------------- models */
function statusBadge(status, busy) {
  if (busy) return '<span class="badge warn">downloading</span>';
  const map = {
    ready: ["ok", "ready"], downloading: ["warn", "downloading"],
    queued: ["warn", "queued"], paused: ["warn", "paused"],
    error: ["err", "error"], registered: ["idle", "registered"],
  };
  const [cls, label] = map[status] || ["idle", status];
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}

async function refreshModels() {
  let data;
  try {
    data = await api("/api/models");
  } catch (e) {
    if (!(e instanceof ApiError) || e.status !== 401) toast(e.message, true);
    return;
  }
  state.models = data.models || [];
  const anyBusy = state.models.some((m) => m.busy);
  const list = $("#models-list");
  list.innerHTML = state.models.map((m) => {
    const size = m.size_bytes ? fmtBytes(m.size_bytes) : "size unknown";
    const progress = (m.status === "downloading" || m.status === "paused") && m.size_bytes
      ? Math.min(100, (m.downloaded_bytes / m.size_bytes) * 100) : 0;
    const progHtml = (m.status === "downloading" || m.status === "paused" || m.busy)
      ? `<div class="model-progress"><div class="progress"><div class="bar ${m.status === "paused" ? "" : ""}" style="width:${progress.toFixed(1)}%"></div></div>
         <p class="hint">${fmtBytes(m.downloaded_bytes)} / ${size} (${progress.toFixed(0)}%)</p></div>`
      : "";
    const errHtml = m.error ? `<p class="model-error">${esc(m.error)}</p>` : "";
    const isHf = m.source === "hf_repo" || m.source === "hf_url";
    const loadedTag = m.runtime_loaded ? ' <span class="badge ok">loaded</span>' : "";
    const defaultTag = m.is_default ? ' <span class="badge idle">default</span>' : "";

    const actions = [];
    if (isHf && !m.busy) actions.push(`<button class="btn btn-sm btn-ghost" data-m-act="refresh" data-id="${esc(m.id)}">Re-list HF files</button>`);
    if (!m.busy && m.status !== "ready") actions.push(`<button class="btn btn-sm btn-primary" data-m-act="download" data-id="${esc(m.id)}">${m.status === "paused" ? "Resume download" : "Download"}</button>`);
    if (m.busy) actions.push(`<button class="btn btn-sm btn-danger" data-m-act="cancel" data-id="${esc(m.id)}">Cancel</button>`);
    if (m.status === "ready" && !m.runtime_loaded) actions.push(`<button class="btn btn-sm btn-primary" data-m-act="activate" data-id="${esc(m.id)}">Activate</button>`);
    if (m.runtime_loaded) actions.push(`<button class="btn btn-sm" data-m-act="unload" data-id="${esc(m.id)}">Unload</button>`);
    actions.push(`<button class="btn btn-sm btn-danger" data-m-act="delete" data-id="${esc(m.id)}">Delete</button>`);

    return `<div class="model-card">
      <div class="model-head">
        <span class="model-name">${esc(m.display_name)}</span>
        <span>${statusBadge(m.status, m.busy)}${loadedTag}${defaultTag}</span>
      </div>
      <div class="model-meta">
        <span>${esc(m.api_id)}</span>
        ${m.quant ? `<span>quant: ${esc(m.quant)}</span>` : ""}
        <span>size: ${size}</span>
        <span>source: ${esc(m.source)}</span>
        ${(m.parts || []).length > 1 ? `<span>split: ${m.parts.length} parts</span>` : ""}
      </div>
      ${progHtml}${errHtml}
      <div class="model-actions">${actions.join("")}</div>
    </div>`;
  }).join("") || `<p class="hint">No models registered yet — inspect a Hugging Face repo above.</p>`;

  $$("[data-m-act]").forEach((b) => b.addEventListener("click", () => modelAction(b.dataset.mAct, b.dataset.id)));
  renderPlaygroundSelects();
  renderSnippetSelects();
  return anyBusy;
}

async function modelAction(action, id) {
  try {
    if (action === "delete") {
      const m = state.models.find((x) => x.id === id);
      confirmAction("Delete model?", `Removes '${m ? m.display_name : id}' from the registry and deletes its .gguf files from disk. If it is downloading or loaded you will be asked to force it.`,
        async () => {
          try {
            const res = await apiSend(`/api/models/${id}?force=true`, "DELETE");
            toast(res.message || "Deleted");
            refreshModels();
          } catch (e) { toast(e.message, true); }
        });
      return;
    }
    if (action === "download") {
      const res = await apiSend(`/api/models/${id}/download`, "POST");
      toast(res.message || "Download queued");
    } else if (action === "cancel") {
      const res = await apiSend(`/api/models/${id}/cancel`, "POST");
      toast(res.message || "Cancel requested");
    } else {
      const res = await apiSend(`/api/models/${id}/${action}`, "POST");
      toast(res.message || "Done");
    }
    refreshModels();
  } catch (e) { toast(e.message, true); }
}

/* HF inspector */
$("#hf-inspect-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const repo = $("#hf-inspect-repo").value.trim();
  if (!repo) return;
  const box = $("#hf-inspect-result");
  box.innerHTML = '<p class="hint">Contacting Hugging Face…</p>';
  try {
    const data = await api(`/api/hf/list?repo=${encodeURIComponent(repo)}`);
    const rec = data.recommended;
    const files = data.files || [];
    box.innerHTML = `
      <p class="hint">${esc(data.total_gguf_files)} .gguf file(s) in <b>${esc(data.repo)}</b>${data.gated ? " · <span class='badge warn'>gated repo</span>" : ""}</p>
      <div class="hf-files">
        ${files.map((f) => {
          const isRec = rec && rec.filename === f.filename;
          const splitPart = f.is_split && f.split_index ? `part ${f.split_index}/${f.split_total}` : "";
          return `<div class="hf-file ${isRec ? "recommended" : ""}">
            <span class="name">${esc(f.filename)}</span>
            ${isRec ? '<span class="badge rec">recommended</span>' : ""}
            ${f.quant ? `<span class="badge idle">${esc(f.quant)}</span>` : ""}
            ${splitPart ? `<span class="badge idle">${esc(splitPart)}</span>` : ""}
            <span class="size">${fmtBytes(f.size)}</span>
            <button class="btn btn-sm btn-primary" data-hf-add="${esc(f.filename)}">Add &amp; download</button>
          </div>`;
        }).join("")}
      </div>`;
    $$("[data-hf-add]").forEach((b) => b.addEventListener("click", () => addHfRepoModel(data.repo, b.dataset.hfAdd)));
  } catch (e) {
    box.innerHTML = `<p class="model-error">${esc(e.message)}</p>`;
  }
});

async function addHfRepoModel(repo, filename) {
  try {
    const res = await apiSend("/api/models", "POST", {
      source: "hf_repo", repo, file: filename, download: true,
    });
    toast(res.message || "Model added");
    switchTab("models");
    refreshModels();
  } catch (e) { toast(e.message, true); }
}

/* Add-model forms */
$("#add-hf-url").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = ev.target;
  try {
    const res = await apiSend("/api/models", "POST", {
      source: "hf_url", url: f.url.value.trim(), download: f.download.checked,
    });
    toast(res.message || "Added");
    f.reset();
    switchTab("models");
    refreshModels();
  } catch (e) { toast(e.message, true); }
});

$("#add-direct-url").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = ev.target;
  try {
    const res = await apiSend("/api/models", "POST", {
      source: "direct_url", url: f.url.value.trim(), download: f.download.checked,
    });
    toast(res.message || "Added");
    f.reset();
    refreshModels();
  } catch (e) { toast(e.message, true); }
});

$("#add-local").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = ev.target;
  try {
    const res = await apiSend("/api/models", "POST", { source: "local", path: f.path.value.trim() });
    toast(res.message || "Registered");
    f.reset();
    refreshModels();
  } catch (e) { toast(e.message, true); }
});

/* ---------------------------------------------------------------- playground keys */
function addPlaygroundKey(entry) {
  const filtered = state.pgKeys.filter((k) => k.id !== entry.id);
  filtered.push(entry);
  state.pgKeys = filtered.slice(-10);
  localStorage.setItem("gg_keys", JSON.stringify(state.pgKeys));
}

function playgroundKeyOptions() {
  const opts = state.pgKeys.map((k) => `<option value="${esc(k.key)}">${esc(k.name)} (${esc(k.key.slice(0, 10))}…)</option>`);
  opts.push('<option value="__paste__">Paste another key…</option>');
  opts.push('<option value="__new__">Create a new key…</option>');
  return opts;
}

function renderPlaygroundSelects() {
  const sel = $("#pg-key");
  const current = sel.value;
  sel.innerHTML = playgroundKeyOptions().join("");
  // keep the current selection only if it is a real stored key (not a
  // special "__paste__"/"__new__" placeholder left over from an empty state)
  if (current && !current.startsWith("__") && Array.from(sel.options).some((o) => o.value === current)) sel.value = current;
  else if (state.pgKeys.length) sel.value = state.pgKeys[state.pgKeys.length - 1].key;

  const msel = $("#pg-model");
  const ready = state.models.filter((m) => m.status === "ready");
  const cur = msel.value;
  msel.innerHTML = ready.map((m) => `<option value="${esc(m.api_id)}">${esc(m.display_name)}</option>`).join("")
    || '<option value="">(no ready model — download one first)</option>';
  if (cur && Array.from(msel.options).some((o) => o.value === cur)) msel.value = cur;
  const loaded = state.models.find((m) => m.runtime_loaded);
  if (loaded && Array.from(msel.options).some((o) => o.value === loaded.api_id)) msel.value = loaded.api_id;
}

/* playground chat */
$("#pg-temp").addEventListener("input", (e) => { $("#pg-temp-val").textContent = e.target.value; });
$("#pg-maxtok").addEventListener("input", (e) => { $("#pg-maxtok-val").textContent = e.target.value; });
$("#pg-clear").addEventListener("click", () => {
  state.chat = [];
  $("#chat-log").innerHTML = '<div class="chat-empty">Send a message to test your gateway.</div>';
});

$("#pg-key").addEventListener("change", (e) => {
  const v = e.target.value;
  if (v === "__new__") { switchTab("keys"); e.target.value = state.pgKeys.length ? state.pgKeys[state.pgKeys.length - 1].key : ""; }
  if (v === "__paste__") {
    const key = window.prompt("Paste an API key (sk-…) created in the API Keys tab:");
    if (key && key.trim().startsWith("sk-")) {
      addPlaygroundKey({ id: "manual-" + Date.now(), name: "manual", key: key.trim() });
      renderPlaygroundSelects();
    } else if (key) toast("Keys start with 'sk-'", true);
    renderPlaygroundSelects();
  }
});

function appendBubble(role, text, cls) {
  const log = $("#chat-log");
  const empty = log.querySelector(".chat-empty");
  if (empty) empty.remove();
  const div = document.createElement("div");
  div.className = `bubble ${cls || role}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

$("#chat-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = $("#chat-text").value.trim();
  if (!text) return;
  const key = $("#pg-key").value;
  const model = $("#pg-model").value;
  if (!key || key.startsWith("__")) { toast("Select an API key first (create one in the API Keys tab)", true); return; }
  if (!model) { toast("No ready model — download one in the Models tab", true); return; }

  $("#chat-text").value = "";
  state.chat.push({ role: "user", content: text });
  appendBubble("user", text);
  const stream = $("#pg-stream").checked;
  const temp = Number($("#pg-temp").value);
  const maxTok = Number($("#pg-maxtok").value);

  const body = {
    model,
    messages: [
      ...( $("#pg-system").value.trim()
        ? [{ role: "system", content: $("#pg-system").value.trim() }] : []),
      ...state.chat,
    ],
    temperature: temp,
    max_tokens: maxTok,
    stream,
  };

  const btnSend = $("#chat-send");
  const btnStop = $("#chat-stop");
  btnSend.disabled = true;
  btnStop.classList.remove("hidden");
  const controller = new AbortController();
  state.chatController = controller;

  const bubble = appendBubble("assistant", "");
  if (stream) bubble.innerHTML = '<span class="cursor"></span>';

  let assistantText = "";
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!resp.ok) {
      const errPayload = await resp.json().catch(() => null);
      const msg = errPayload && errPayload.error ? errPayload.error.message : `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    if (!stream) {
      const data = await resp.json();
      assistantText = data.choices[0].message.content || "";
      bubble.textContent = assistantText;
      state.chat.push({ role: "assistant", content: assistantText });
    } else {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const payload = trimmed.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const chunk = JSON.parse(payload);
            const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
            if (delta && delta.content) {
              assistantText += delta.content;
              bubble.textContent = assistantText;
              const log = $("#chat-log");
              log.scrollTop = log.scrollHeight;
            }
            if (chunk.error) throw new Error(chunk.error.message || "stream error");
          } catch (jsonErr) {
            if (jsonErr instanceof SyntaxError) continue;
            throw jsonErr;
          }
        }
      }
      state.chat.push({ role: "assistant", content: assistantText });
    }
  } catch (e) {
    if (e.name === "AbortError") {
      bubble.textContent = assistantText + "\n\n(stopped)";
      if (assistantText) state.chat.push({ role: "assistant", content: assistantText });
    } else {
      bubble.textContent = `⚠ ${e.message}`;
      bubble.className = "bubble error";
      state.chat.pop(); // remove unanswered user turn
    }
  } finally {
    btnSend.disabled = false;
    btnStop.classList.add("hidden");
    state.chatController = null;
    const log = $("#chat-log");
    log.scrollTop = log.scrollHeight;
  }
});

$("#chat-stop").addEventListener("click", () => {
  if (state.chatController) state.chatController.abort();
});

/* ---------------------------------------------------------------- snippets */
function renderSnippetSelects() {
  const msel = $("#sn-model");
  const ready = state.models.filter((m) => m.status === "ready");
  msel.innerHTML = ready.map((m) => `<option value="${esc(m.api_id)}">${esc(m.display_name)}</option>`).join("")
    || '<option value="MODEL_ID">(no ready model)</option>';

  const ksel = $("#sn-key");
  ksel.innerHTML = playgroundKeyOptions().join("");
  if (state.pgKeys.length) ksel.value = state.pgKeys[state.pgKeys.length - 1].key;
  renderSnippets();
}

function renderSnippets() {
  const model = $("#sn-model").value || "MODEL_ID";
  let key = $("#sn-key").value || "YOUR_API_KEY";
  if (key === "__paste__" || key === "__new__") key = "YOUR_API_KEY";
  const base = baseUrl();
  const curlBody = JSON.stringify({
    model, messages: [{ role: "user", content: "Hello!" }], stream: true,
  }, null, 2).split("\n").map((l, i) => (i === 0 ? l : "  " + l)).join("\n");

  $("#sn-curl-stream").textContent =
    `curl -N ${base}/chat/completions \\\n` +
    `  -H "Authorization: Bearer ${key}" \\\n` +
    `  -H "Content-Type: application/json" \\\n` +
    `  -d '${curlBody.replace(/\n +\]/, "\n]}")}'`;

  $("#sn-curl").textContent =
    `curl ${base}/chat/completions \\\n` +
    `  -H "Authorization: Bearer ${key}" \\\n` +
    `  -H "Content-Type: application/json" \\\n` +
    `  -d '{\n` +
    `    "model": "${model}",\n` +
    `    "messages": [{"role": "user", "content": "Hello!"}]\n` +
    `  }'`;

  $("#sn-curl-models").textContent =
    `curl ${base}/models \\\n  -H "Authorization: Bearer ${key}"`;

  $("#sn-python").textContent =
`from openai import OpenAI

client = OpenAI(
    base_url="${base}",
    api_key="${key}",
)

resp = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)`;

  $("#sn-python-stream").textContent =
`from openai import OpenAI

client = OpenAI(
    base_url="${base}",
    api_key="${key}",
)

stream = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta if chunk.choices else None
    if delta and delta.content:
        print(delta.content, end="", flush=True)`;
}

$("#sn-key").addEventListener("change", () => {
  const v = $("#sn-key").value;
  if (v === "__new__") { switchTab("keys"); return; }
  if (v === "__paste__") {
    const key = window.prompt("Paste an API key (sk-…):");
    if (key && key.trim().startsWith("sk-")) {
      addPlaygroundKey({ id: "manual-" + Date.now(), name: "manual", key: key.trim() });
    }
    renderSnippetSelects();
    return;
  }
  renderSnippets();
});
$("#sn-model").addEventListener("change", renderSnippets);

$$(".copy-snippet").forEach((b) => b.addEventListener("click", () => {
  const el = document.getElementById(b.dataset.copyTarget);
  if (el) copyText(el.textContent);
}));

/* ---------------------------------------------------------------- modals */
$$(".modal-close").forEach((b) => b.addEventListener("click", () => {
  $(`#${b.dataset.modal}`).classList.add("hidden");
}));

$("#admin-token-save").addEventListener("click", () => {
  state.adminToken = $("#admin-token-input").value.trim();
  localStorage.setItem("gg_admin_token", state.adminToken);
  $("#modal-admin").classList.add("hidden");
  toast("Admin token saved in this browser");
  refreshOverview();
});

let confirmCb = null;
function confirmAction(title, text, cb) {
  $("#confirm-title").textContent = title;
  $("#confirm-text").textContent = text;
  confirmCb = cb;
  $("#modal-confirm").classList.remove("hidden");
}
$("#confirm-yes").addEventListener("click", () => {
  $("#modal-confirm").classList.add("hidden");
  if (confirmCb) confirmCb();
  confirmCb = null;
});

/* ---------------------------------------------------------------- misc */
function switchTab(tab) {
  const btn = $(`#tabs .tab[data-tab="${tab}"]`);
  if (btn) btn.click();
}

$$("[data-copy-target]").forEach((b) => {
  if (b.classList.contains("copy-snippet")) return;
  b.addEventListener("click", () => {
    const el = document.getElementById(b.dataset.copyTarget);
    if (el) copyText(el.textContent);
  });
});

$$("[data-refresh]").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.refresh === "keys") refreshKeys();
  if (b.dataset.refresh === "models") refreshModels();
}));

/* ---------------------------------------------------------------- boot + polling */
$("#base-url").textContent = baseUrl();

(async function boot() {
  try {
    const ov = await api("/api/overview");
    $("#base-url").textContent = ov.base_url;
    refreshOverview();
    refreshModels();
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) openAdminModal();
    else toast(e.message, true);
  }
})();

setInterval(async () => {
  // lightweight background polling: keeps progress bars + status fresh
  if (document.hidden) return;
  if (state.activeTab === "models" || state.models.some((m) => m.busy)) {
    const busy = await refreshModels();
    if (busy) refreshOverview();
  } else if (state.activeTab === "overview") {
    refreshUsageTable();
  }
}, 3000);
