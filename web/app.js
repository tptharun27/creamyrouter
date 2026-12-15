const state = {
  overview: null,
  sessionId: null,
  sending: false,
  selectedClientGen: "vscode",
};

const viewTitles = {
  agent: "Agent AI Chat",
  combos: "Combos & Pipelines",
  dashboard: "Router Telemetry",
  security: "Security & Clients",
  config: "Providers & Ollama",
};

function showToast(message, isError = false) {
  const el = document.getElementById("toastBanner");
  el.textContent = message;
  el.className = `toast ${isError ? "err" : "ok"}`;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    el.className = "toast hidden";
  }, 4200);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function switchView(view) {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
  });
  document.querySelectorAll(".view").forEach((s) => {
    s.classList.toggle("active", s.id === `view-${view}`);
  });
  document.getElementById("viewTitle").textContent = viewTitles[view] || "CreamyRouter";
  if (view === "combos") fetchCandidates();
  if (view === "security") renderClientGenerator(state.selectedClientGen);
}

async function fetchOverview() {
  try {
    const res = await fetch("/api/dashboard/overview");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.overview = await res.json();
    renderOverview();
  } catch (err) {
    showToast(`Failed to load overview: ${err.message}`, true);
  }
}

async function fetchCandidates() {
  const channel = document.getElementById("candidateChannelSelect")?.value || "auto";
  try {
    const res = await fetch(`/api/auto-combo/${encodeURIComponent(channel)}/candidates`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderCandidatesTable(data.candidates || []);
  } catch (err) {
    showToast(`Failed to load candidates: ${err.message}`, true);
  }
}

function renderOverview() {
  const ov = state.overview;
  if (!ov) return;

  document.getElementById("globalStrategyBadge").textContent = `Strategy: ${ov.strategy}`;
  document.getElementById("sidebarEndpoint").textContent = `${window.location.origin}/v1`;
  document.getElementById("sidebarVaultStatus").textContent = ov.security?.encrypt_keys_at_rest
    ? "AES-256-GCM Encrypted"
    : "Plaintext Local";

  const ol = ov.ollama;
  const olLabel = ol.reachable
    ? ol.router_model_ready
      ? `Online (${ol.router_model})`
      : `Online (pull ${ol.router_model})`
    : ol.enabled
      ? "Offline (heuristic active)"
      : "Disabled";
  document.getElementById("sidebarOllamaStatus").textContent = olLabel;
  document.getElementById("kpiOllama").textContent = ol.reachable ? "Online" : "Fallback";

  const configuredCount = ov.providers.filter((p) => p.configured).length;
  document.getElementById("kpiProviders").textContent = `${configuredCount} / ${ov.providers.length}`;

  const healthyCount = ov.health.filter(
    (h) => h.circuit_state === "closed" && h.provider_id !== "ollama"
  ).length;
  document.getElementById("kpiHealthy").textContent = String(healthyCount);

  const totalCacheOps = ov.cache.hits + ov.cache.misses;
  const hitPct = totalCacheOps > 0 ? Math.round((ov.cache.hits / totalCacheOps) * 100) : 0;
  document.getElementById("kpiCache").textContent = `${hitPct}% (${ov.cache.semantic_hits || 0} sem)`;

  const savedTotal = (ov.compaction_saved_chars || 0) + (ov.compression_saved_chars || 0);
  document.getElementById("kpiCompaction").textContent =
    savedTotal >= 1000 ? `${(savedTotal / 1000).toFixed(1)}k chars` : `${savedTotal} chars`;

  document.getElementById("kpiSpend").textContent = `$${(ov.total_cost_usd || 0).toFixed(4)} / $${(ov.estimated_savings_usd || 0).toFixed(3)}`;

  populateModelDropdown(ov);
  renderCombosList(ov.combos || []);
  renderHealthGrid(ov);
  renderLogsTable(ov);
  renderSecurityForms(ov);
  renderVirtualKeysTable(ov.virtual_keys || []);
  renderConfigForms(ov);
}

function populateModelDropdown(ov) {
  const select = document.getElementById("agentModelSelect");
  const current = select.value;
  const virtuals = [
    ["auto", "auto (Ollama Smart Route)"],
    ["auto/fast", "auto/fast (Lowest TTFT & Latency)"],
    ["auto/cheap", "auto/cheap (Lowest Cost)"],
    ["auto/coding", "auto/coding (Code Specialist)"],
    ["auto/coding:fast", "auto/coding:fast"],
    ["auto/coding:free", "auto/coding:free"],
    ["auto/reasoning", "auto/reasoning (Deep Logic)"],
    ["auto/lkgp", "auto/lkgp (Sticky Last-Known-Good)"],
    ["auto/chaos", "auto/chaos (Parallel Fusion + Judge)"],
    ["local", `local (Ollama: ${ov.ollama.fallback_model})`],
  ];
  let html = `<optgroup label="auto/* Suffixes">`;
  for (const [val, label] of virtuals) {
    html += `<option value="${escapeHtml(val)}">${escapeHtml(label)}</option>`;
  }
  html += `</optgroup>`;

  if (ov.combos && ov.combos.length > 0) {
    html += `<optgroup label="Combos &amp; Agentic Pipelines">`;
    for (const c of ov.combos) {
      const val = `combo/${c.name}`;
      html += `<option value="${escapeHtml(val)}">${escapeHtml(val)} [${escapeHtml(c.strategy)}]</option>`;
    }
    html += `</optgroup>`;
  }

  for (const p of ov.providers) {
    html += `<optgroup label="${escapeHtml(p.name)}${p.configured ? "" : " (needs key)"}">`;
    for (const m of p.models) {
      const fullId = `${p.id}/${m.id}`;
      html += `<option value="${escapeHtml(fullId)}">${escapeHtml(fullId)} [${escapeHtml(m.tier)}]</option>`;
    }
    html += `</optgroup>`;
  }
  select.innerHTML = html;
  if (current) select.value = current;
}

function renderCombosList(combos) {
  const container = document.getElementById("combosList");
  if (!container) return;
  if (!combos.length) {
    container.innerHTML = `<div class="card provider-card"><div class="muted-empty">No combos configured yet.</div></div>`;
    return;
  }

  container.innerHTML = combos
    .map((c) => {
      const stepLabels = (c.steps || []).map((s) => `<code>${escapeHtml(s.target)}</code>`).join(" → ");
      return `
        <div class="card provider-card">
          <div class="provider-top">
            <div>
              <div class="provider-name">combo/${escapeHtml(c.name)}</div>
              <div class="muted-text">${escapeHtml(c.description || "Custom routing combo")}</div>
            </div>
            <span class="pill pill-ok">${escapeHtml(c.strategy)}</span>
          </div>
          <div class="muted-text" style="word-break:break-word">${stepLabels}</div>
          ${c.judge_model ? `<div class="muted-text">Judge: <code>${escapeHtml(c.judge_model)}</code></div>` : ""}
          <div style="display:flex;gap:8px;margin-top:auto">
            <button class="btn btn-primary btn-sm" type="button" onclick="useComboInChat('${escapeHtml(c.name)}')">Use in Chat</button>
            <button class="btn btn-ghost btn-sm" type="button" onclick="deleteCombo('${escapeHtml(c.name)}')">Delete</button>
          </div>
        </div>
      `;
    })
    .join("");
}

window.useComboInChat = function (name) {
  const select = document.getElementById("agentModelSelect");
  select.value = `combo/${name}`;
  switchView("agent");
  showToast(`Selected combo/${name} in Agent AI Chat`);
};

window.deleteCombo = async function (name) {
  try {
    const res = await fetch(`/api/combos/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    showToast(`Deleted combo '${name}'`);
    fetchOverview();
  } catch (err) {
    showToast(`Delete failed: ${err.message}`, true);
  }
};

async function saveCombo() {
  const name = document.getElementById("comboName").value.trim();
  const strategy = document.getElementById("comboStrategy").value;
  const description = document.getElementById("comboDesc").value.trim();
  const judge_model = document.getElementById("comboJudge").value.trim() || null;
  const lines = document
    .getElementById("comboSteps")
    .value.split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  if (!name || lines.length === 0) {
    showToast("Combo name and at least one target step are required.", true);
    return;
  }

  const steps = lines.map((line) => {
    const [targetPart, ...rest] = line.split("|");
    const prompt = rest.join("|").trim();
    return {
      target: targetPart.trim(),
      prompt: prompt || null,
    };
  });

  try {
    const res = await fetch("/api/combos", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description, strategy, steps, judge_model }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || "Save combo failed");
    showToast(`Saved combo '${name}'!`);
    fetchOverview();
  } catch (err) {
    showToast(`Combo save error: ${err.message}`, true);
  }
}

function renderCandidatesTable(candidates) {
  const tbody = document.getElementById("candidatesTableBody");
  if (!tbody) return;
  if (!candidates.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted-empty">No candidates found.</td></tr>`;
    return;
  }
  tbody.innerHTML = candidates
    .map((c) => {
      const pillClass = c.eligible ? "pill-ok" : "pill-warn";
      return `
        <tr>
          <td><strong>${escapeHtml(c.provider_id)}</strong> / <code>${escapeHtml(c.model_id)}</code></td>
          <td>${escapeHtml(c.tier)}</td>
          <td><span class="pill ${pillClass}">${escapeHtml(c.reason)}</span></td>
          <td>${c.score}</td>
          <td>${Math.round(c.ema_latency_ms)} ms</td>
          <td>$${c.cost_per_1m_tokens.toFixed(4)}</td>
          <td>${(c.context_window / 1000).toFixed(0)}k</td>
        </tr>
      `;
    })
    .join("");
}

function renderHealthGrid(ov) {
  const grid = document.getElementById("providerHealthGrid");
  const healthMap = new Map(ov.health.map((h) => [h.provider_id, h]));

  const cards = ov.providers.map((p) => {
    const h = healthMap.get(p.id) || {
      circuit_state: "closed",
      cooldown_remaining_secs: 0,
      in_flight: 0,
      total_requests: 0,
      total_rate_limits: 0,
      total_tokens: 0,
      total_cost_usd: 0,
      ema_latency_ms: 0,
      ema_ttft_ms: 0,
      ema_tps: 0,
      success_rate: 1,
      current_rpm: 0,
      current_tpm: 0,
      last_error: null,
      locked_models: [],
      cooling_keys: 0,
    };

    let badgeClass = "pill-muted";
    let badgeText = "unconfigured";
    if (p.configured) {
      if (h.circuit_state === "closed") {
        badgeClass = "pill-ok";
        badgeText = "healthy";
      } else if (h.circuit_state === "half_open") {
        badgeClass = "pill-warn";
        badgeText = "half-open";
      } else {
        badgeClass = "pill-err";
        badgeText = `open (${h.cooldown_remaining_secs}s)`;
      }
    }

    const lockoutsHtml = (h.locked_models || [])
      .map(
        (m) =>
          `<div class="trace-failover">Model locked (${m.remaining_secs}s): <code>${escapeHtml(m.model)}</code> — ${escapeHtml(m.reason)}</div>`
      )
      .join("");

    return `
      <div class="card provider-card">
        <div class="provider-top">
          <div>
            <div class="provider-name">${escapeHtml(p.name)}</div>
            <div class="muted-text">${escapeHtml(p.id)} · ${p.models.length} models · ${p.key_count || 0} key(s)${h.cooling_keys ? ` (${h.cooling_keys} cooling)` : ""}</div>
          </div>
          <span class="pill ${badgeClass}">${escapeHtml(badgeText)}</span>
        </div>
        <div class="stat-rows">
          <div class="stat-kv"><span>TTFT / EMA</span><strong>${Math.round(h.ema_ttft_ms || 0)} / ${Math.round(h.ema_latency_ms)} ms</strong></div>
          <div class="stat-kv"><span>Throughput</span><strong>${Math.round(h.ema_tps || 0)} tok/s</strong></div>
          <div class="stat-kv"><span>Success Rate</span><strong>${Math.round(h.success_rate * 100)}%</strong></div>
          <div class="stat-kv"><span>RPM / In-Flight</span><strong>${h.current_rpm}/${p.rpm_limit} · ${h.in_flight || 0}</strong></div>
          <div class="stat-kv"><span>Requests / 429</span><strong>${h.total_requests} / ${h.total_rate_limits}</strong></div>
          <div class="stat-kv"><span>Spend</span><strong>$${(h.total_cost_usd || 0).toFixed(4)}</strong></div>
          ${p.total_token_budget ? `<div class="stat-kv" style="grid-column:span 2"><span>Token Budget</span><strong>${(h.total_tokens || 0).toLocaleString()} / ${p.total_token_budget.toLocaleString()} (${Math.max(0, Math.round((1 - (h.total_tokens || 0) / p.total_token_budget) * 100))}% left)</strong></div>` : ""}
        </div>
        ${lockoutsHtml}
        ${h.last_error ? `<div class="trace-failover">${escapeHtml(h.last_error.slice(0, 140))}</div>` : ""}
        <div style="display:flex;gap:8px">
          <button class="btn btn-ghost btn-sm" type="button" onclick="testProvider('${escapeHtml(p.id)}')">Test Live Ping</button>
          ${p.total_token_budget ? `<button class="btn btn-ghost btn-sm" type="button" onclick="resetProviderUsage('${escapeHtml(p.id)}')">Reset Budget</button>` : ""}
        </div>
      </div>
    `;
  });

  grid.innerHTML = cards.join("");
}

window.resetProviderUsage = async function (providerId) {
  await fetch("/api/providers/reset-usage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider_id: providerId }),
  });
  showToast(`Reset tracked token budget for ${providerId}`);
  fetchOverview();
};

function renderLogsTable(ov) {
  const tbody = document.getElementById("logsTableBody");
  if (!ov.recent_logs || ov.recent_logs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted-empty">No routed requests yet.</td></tr>`;
    return;
  }

  tbody.innerHTML = ov.recent_logs
    .map((l) => {
      const time = new Date(l.timestamp).toLocaleTimeString();
      const pillClass =
        l.status === "ok" || l.status === "cache_hit" || l.status === "semantic_hit"
          ? "pill-ok"
          : l.status === "failover_ok"
            ? "pill-warn"
            : "pill-err";
      const preview = l.request_preview ? l.request_preview.slice(0, 48) : l.route_reason.slice(0, 48);
      return `
        <tr>
          <td>${escapeHtml(time)}</td>
          <td>${escapeHtml(l.kind)}</td>
          <td><code>${escapeHtml(l.requested_model)}</code></td>
          <td><strong>${escapeHtml(l.selected_provider)}</strong> / <code>${escapeHtml(l.selected_model)}</code></td>
          <td>${l.ttft_ms || 0} / ${l.latency_ms} ms</td>
          <td>${l.tokens} <span class="muted-text">($${(l.estimated_cost_usd || 0).toFixed(4)})</span></td>
          <td><span class="pill ${pillClass}">${escapeHtml(l.status)}${l.failover_count ? ` (${l.failover_count} sw)` : ""}</span></td>
          <td class="muted-text" title="${escapeHtml(l.request_preview || "")}">${escapeHtml(preview)}</td>
        </tr>
      `;
    })
    .join("");
}

function renderSecurityForms(ov) {
  const activeEl = document.activeElement;
  if (activeEl && activeEl.closest("#view-security")) return;
  const sec = ov.security || {};
  document.getElementById("secEncryptVault").checked = sec.encrypt_keys_at_rest !== false;
  document.getElementById("secRequireVk").checked = Boolean(sec.require_virtual_key);
  document.getElementById("secInjGuard").checked = sec.enable_injection_guard !== false;
  document.getElementById("secBlockInj").checked = Boolean(sec.block_on_injection);
  document.getElementById("secIpAllow").value = (sec.ip_allowlist || []).join(", ");
  document.getElementById("secIpBlock").value = (sec.ip_blocklist || []).join(", ");
}

function renderVirtualKeysTable(keys) {
  const tbody = document.getElementById("vkTableBody");
  if (!tbody) return;
  if (!keys.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted-empty">No virtual keys issued.</td></tr>`;
    return;
  }
  tbody.innerHTML = keys
    .map(
      (k) => `
      <tr>
        <td><strong>${escapeHtml(k.name)}</strong></td>
        <td><code>${escapeHtml(k.key_prefix)}</code></td>
        <td>${k.rpm_limit}</td>
        <td>${k.requests}</td>
        <td>${k.tokens_used.toLocaleString()} / ${k.token_budget ? k.token_budget.toLocaleString() : "∞"}</td>
        <td><code>${escapeHtml((k.allowed_models || []).join(", ") || "*")}</code></td>
        <td><button class="btn btn-ghost btn-sm" type="button" onclick="revokeVirtualKey('${escapeHtml(k.id)}')">Revoke</button></td>
      </tr>
    `
    )
    .join("");
}

window.revokeVirtualKey = async function (id) {
  await fetch(`/api/keys/${encodeURIComponent(id)}`, { method: "DELETE" });
  showToast("Virtual key revoked.");
  fetchOverview();
};

async function saveSecurityPolicy() {
  const parseList = (v) =>
    v
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  const payload = {
    encrypt_keys_at_rest: document.getElementById("secEncryptVault").checked,
    require_virtual_key: document.getElementById("secRequireVk").checked,
    enable_injection_guard: document.getElementById("secInjGuard").checked,
    block_on_injection: document.getElementById("secBlockInj").checked,
    ip_allowlist: parseList(document.getElementById("secIpAllow").value),
    ip_blocklist: parseList(document.getElementById("secIpBlock").value),
  };
  const res = await fetch("/api/security", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    showToast("Security policy saved!");
    fetchOverview();
  } else {
    showToast("Failed to save security policy", true);
  }
}

async function createVirtualKey() {
  const name = document.getElementById("vkName").value.trim();
  if (!name) {
    showToast("Enter a label for the virtual key.", true);
    return;
  }
  const rpm_limit = parseInt(document.getElementById("vkRpm").value, 10) || 60;
  const budgetRaw = document.getElementById("vkBudget").value.trim();
  const token_budget = budgetRaw ? parseInt(budgetRaw, 10) : null;
  const allowed_models = document
    .getElementById("vkModels")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const res = await fetch("/api/keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, rpm_limit, token_budget, allowed_models }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error?.message || "Failed to issue virtual key", true);
    return;
  }
  const banner = document.getElementById("vkSecretBanner");
  banner.textContent = `Copy key now (shown once): ${data.secret}`;
  banner.className = "toast ok";
  fetchOverview();
}

function renderClientGenerator(client) {
  state.selectedClientGen = client;
  const origin = window.location.origin;
  const snippets = {
    vscode: `// VS Code Copilot chatLanguageModels.json\n[\n  {\n    "name": "CreamyRouter Auto",\n    "vendor": "openai-compatible",\n    "url": "${origin}/v1/chat/completions",\n    "apiKey": "cr_live_your_virtual_key_or_local",\n    "models": ["auto", "auto/coding:fast", "auto/reasoning"]\n  }\n]`,
    cursor: `// Cursor -> Settings -> Models -> OpenAI Base URL\nBase URL: ${origin}/v1\nAPI Key : cr_live_your_virtual_key_or_local\nModels  : auto, auto/coding, combo/council-fusion`,
    cline: `// Cline -> API Provider: OpenAI Compatible\nBase URL : ${origin}/v1\nAPI Key  : cr_live_your_virtual_key_or_local\nModel ID : auto/coding:fast`,
    aider: `# Run Aider with CreamyRouter\nexport OPENAI_API_BASE=${origin}/v1\nexport OPENAI_API_KEY=cr_live_your_virtual_key_or_local\naider --model openai/auto/coding`,
    continue: `# ~/.continue/config.yaml\nmodels:\n  - name: CreamyRouter Smart\n    provider: openai\n    model: auto/coding\n    apiBase: ${origin}/v1\n    apiKey: cr_live_your_virtual_key_or_local`,
  };
  const out = document.getElementById("clientConfigOutput");
  if (out) out.textContent = snippets[client] || snippets.vscode;
}

function renderConfigForms(ov) {
  const activeEl = document.activeElement;
  if (activeEl && activeEl.closest("#view-config")) return;

  document.getElementById("cfgDefaultStrategy").value = ov.strategy;
  document.getElementById("cfgOllamaUrl").value = ov.ollama.base_url;
  document.getElementById("cfgOllamaRouterModel").value = ov.ollama.router_model;
  document.getElementById("cfgOllamaFallbackModel").value = ov.ollama.fallback_model;
  document.getElementById("cfgOllamaTimeout").value = ov.ollama.timeout_ms || 4500;
  document.getElementById("cfgOllamaEnabled").checked = ov.ollama.enabled;
  document.getElementById("cfgOllamaAllowFallback").checked = ov.ollama.allow_local_fallback !== false;

  const list = document.getElementById("providerConfigList");
  list.innerHTML = ov.providers
    .map(
      (p) => `
      <div class="card provider-cfg-card" data-provider-id="${escapeHtml(p.id)}">
        <div class="provider-top">
          <div>
            <div class="provider-name">${escapeHtml(p.name)}</div>
            <div class="muted-text">${escapeHtml(p.kind)} · ${p.configured ? `${p.key_count || 1} key(s) configured` : "Not configured"}</div>
          </div>
          <label class="toggle-chip">
            <input type="checkbox" class="cfg-prov-enabled" ${p.enabled ? "checked" : ""} />
            <span>Enabled</span>
          </label>
        </div>
        <div class="field">
          <label>API Key(s) ${p.masked_key ? `(current: ${escapeHtml(p.masked_key)})` : "(empty)"}</label>
          <input type="password" class="cfg-prov-key" placeholder="${p.masked_key ? "Leave blank to keep existing key(s)" : "Paste key or comma-separated keys..."}" />
        </div>
        <div class="field">
          <label>Base URL</label>
          <input type="text" class="cfg-prov-url" value="${escapeHtml(p.base_url)}" placeholder="https://..." />
        </div>
        <div class="stat-rows">
          <div class="field">
            <label>Priority</label>
            <input type="number" class="cfg-prov-priority" value="${p.priority}" />
          </div>
          <div class="field">
            <label>RPM Limit</label>
            <input type="number" class="cfg-prov-rpm" value="${p.rpm_limit}" />
          </div>
        </div>
      </div>
    `
    )
    .join("");
}

window.testProvider = async function (providerId) {
  showToast(`Testing ${providerId}...`);
  try {
    const res = await fetch("/api/providers/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider_id: providerId }),
    });
    const data = await res.json();
    if (data.ok) {
      showToast(`${providerId} OK (${data.latency_ms} ms): ${data.reply || "responded"}`);
    } else {
      showToast(`${providerId} failed: ${data.error || data.error?.message}`, true);
    }
    fetchOverview();
  } catch (err) {
    showToast(`Test error: ${err.message}`, true);
  }
};

async function saveConfig() {
  const providerCards = [...document.querySelectorAll(".provider-cfg-card")];
  const providers = providerCards.map((card) => {
    const id = card.dataset.providerId;
    const apiKey = card.querySelector(".cfg-prov-key").value.trim();
    const baseUrl = card.querySelector(".cfg-prov-url").value.trim();
    const enabled = card.querySelector(".cfg-prov-enabled").checked;
    const priority = parseInt(card.querySelector(".cfg-prov-priority").value, 10) || 80;
    const rpm_limit = parseInt(card.querySelector(".cfg-prov-rpm").value, 10) || 30;
    const item = { id, base_url: baseUrl, enabled, priority, rpm_limit };
    if (apiKey.length > 0) item.api_key = apiKey;
    return item;
  });

  const ollama_manager = {
    enabled: document.getElementById("cfgOllamaEnabled").checked,
    base_url: document.getElementById("cfgOllamaUrl").value.trim() || "http://127.0.0.1:11434",
    router_model: document.getElementById("cfgOllamaRouterModel").value.trim() || "qwen2.5:0.5b",
    fallback_model: document.getElementById("cfgOllamaFallbackModel").value.trim() || "qwen2.5:0.5b",
    timeout_ms: parseInt(document.getElementById("cfgOllamaTimeout").value, 10) || 4500,
    allow_local_fallback: document.getElementById("cfgOllamaAllowFallback").checked,
  };

  const strategy = document.getElementById("cfgDefaultStrategy").value;

  try {
    const r1 = await fetch("/api/providers/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ providers, ollama_manager }),
    });
    if (!r1.ok) throw new Error(await r1.text());

    const r2 = await fetch("/api/routing/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy }),
    });
    if (!r2.ok) throw new Error(await r2.text());

    showToast("Configuration saved & encrypted at rest!");
    if (document.activeElement) document.activeElement.blur();
    await fetchOverview();
  } catch (err) {
    showToast(`Save failed: ${err.message}`, true);
  }
}

async function pullOllamaModel() {
  const model = document.getElementById("cfgOllamaRouterModel").value.trim() || "qwen2.5:0.5b";
  showToast(`Pulling '${model}' via Ollama (this may take a moment)...`);
  try {
    const res = await fetch("/api/ollama/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || "pull failed");
    showToast(`Ollama model '${model}' is ready!`);
    fetchOverview();
  } catch (err) {
    showToast(`Ollama pull error: ${err.message}`, true);
  }
}

function formatInlineMarkdown(escaped) {
  return escaped
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
    .replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
}

function renderMarkdown(raw) {
  const codeBlocks = [];
  const withPlaceholders = String(raw ?? "").replace(
    /```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g,
    (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(
        `<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`
      );
      return `\n@@CODEBLOCK_${idx}@@\n`;
    }
  );

  const lines = escapeHtml(withPlaceholders).split("\n");
  const out = [];
  let listType = null;

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (cbMatch) {
      closeList();
      out.push(codeBlocks[Number(cbMatch[1])]);
      continue;
    }
    if (
      trimmed.startsWith("|") &&
      trimmed.endsWith("|") &&
      i + 1 < lines.length &&
      /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())
    ) {
      closeList();
      const parseCells = (row) =>
        row
          .trim()
          .slice(1, -1)
          .split("|")
          .map((c) => formatInlineMarkdown(c.trim()));
      const headers = parseCells(trimmed);
      let tableHtml = `<table><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|") && lines[i].trim().endsWith("|")) {
        const cols = parseCells(lines[i]);
        tableHtml += `<tr>${cols.map((c) => `<td>${c}</td>`).join("")}</tr>`;
        i++;
      }
      i--;
      tableHtml += "</tbody></table>";
      out.push(tableHtml);
      continue;
    }
    if (!trimmed) {
      closeList();
      continue;
    }
    const hMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
    if (hMatch) {
      closeList();
      const level = hMatch[1].length;
      out.push(`<h${level}>${formatInlineMarkdown(hMatch[2])}</h${level}>`);
      continue;
    }
    const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
    if (ulMatch) {
      if (listType !== "ul") {
        closeList();
        listType = "ul";
        out.push("<ul>");
      }
      out.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }
    const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (listType !== "ol") {
        closeList();
        listType = "ol";
        out.push("<ol>");
      }
      out.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
  }
  closeList();
  return out.join("");
}

function appendChatMessage(role, text, metaHtml = "") {
  const container = document.getElementById("chatMessages");
  const empty = container.querySelector(".empty-chat");
  if (empty) empty.remove();

  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const bodyHtml = role === "assistant" ? renderMarkdown(text) : escapeHtml(text);
  div.innerHTML = `
    <div class="msg-bubble">${bodyHtml}</div>
    ${metaHtml ? `<div class="msg-meta">${metaHtml}</div>` : ""}
  `;
  container.appendChild(div);
  requestAnimationFrame(() => {
    container.scrollTop = container.scrollHeight;
  });
  return div;
}

function renderTraceStep(trace) {
  const list = document.getElementById("traceList");
  const empty = list.querySelector(".muted-empty");
  if (empty) empty.remove();

  const el = document.createElement("div");
  el.className = "trace-item";
  const badge = trace.provider
    ? `${trace.provider}/${trace.model || ""}`
    : trace.tool_name || trace.kind;
  let failoverHtml = "";
  if (trace.failovers && trace.failovers.length > 0) {
    failoverHtml = trace.failovers
      .map(
        (f) =>
          `<div class="trace-failover">[${escapeHtml(f.resilience_scope || "failover")}] Switched from <strong>${escapeHtml(f.provider)}/${escapeHtml(f.model)}</strong> (${f.status ?? "err"}): ${escapeHtml(f.error.slice(0, 120))}</div>`
      )
      .join("");
  }

  let routeInfo = "";
  if (trace.detail && trace.detail.route_reason) {
    routeInfo = `<div class="muted-text" style="margin-top:4px">${escapeHtml(trace.detail.route_reason)}</div>`;
  } else if (trace.detail && trace.detail.output) {
    routeInfo = `<div class="muted-text" style="margin-top:4px;font-family:var(--font-mono)">${escapeHtml(String(trace.detail.output).slice(0, 180))}</div>`;
  }

  el.innerHTML = `
    <div class="trace-item-head">
      <span>Step ${trace.step} · ${escapeHtml(trace.kind)}</span>
      <span class="trace-badge">${escapeHtml(badge)} · ${trace.latency_ms}ms</span>
    </div>
    <div>${escapeHtml(trace.summary)}</div>
    ${routeInfo}
    ${failoverHtml}
  `;
  list.appendChild(el);
  list.scrollTop = list.scrollHeight;
}

async function sendAgentMessage(text) {
  if (state.sending || !text.trim()) return;
  state.sending = true;
  document.getElementById("btnSendChat").disabled = true;

  appendChatMessage("user", text);
  const traceList = document.getElementById("traceList");
  traceList.innerHTML = `<div class="muted-text">Routing &amp; executing agent...</div>`;

  const payload = {
    session_id: state.sessionId,
    message: text,
    model: document.getElementById("agentModelSelect").value,
    strategy: document.getElementById("agentStrategySelect").value || null,
    enable_tools: document.getElementById("chkEnableTools").checked,
    use_ollama_router: document.getElementById("chkOllamaRouter").checked,
    allow_local_fallback: document.getElementById("chkLocalFallback").checked,
    enable_compression: document.getElementById("chkCompression").checked,
    enable_compaction: document.getElementById("chkCompaction").checked,
    enable_loop_guard: document.getElementById("chkLoopGuard").checked,
    enable_guardrails: document.getElementById("chkGuardrails").checked,
  };

  try {
    const resp = await fetch("/api/agent/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    traceList.innerHTML = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const chunk of parts) {
        const lines = chunk
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trim());
        for (const raw of lines) {
          if (!raw) continue;
          const ev = JSON.parse(raw);
          if (ev.event === "step") {
            renderTraceStep(ev.trace);
          } else if (ev.event === "done") {
            const r = ev.response;
            state.sessionId = r.session_id;
            document.getElementById("traceSessionLabel").textContent = r.session_id.slice(0, 14);
            const extraMeta = [
              `<span>${escapeHtml(r.final_provider)}/${escapeHtml(r.final_model)}</span>`,
              `<span>${r.total_latency_ms} ms</span>`,
              `<span>${r.total_tokens} tok</span>`,
            ];
            if (r.compaction_saved_chars > 0) {
              extraMeta.push(`<span>compacted ${r.compaction_saved_chars} chars</span>`);
            }
            if (r.loop_guard_triggered) {
              extraMeta.push(`<span>loop-guard active</span>`);
            }
            appendChatMessage("assistant", r.reply, extraMeta.join(""));
          } else if (ev.event === "error") {
            appendChatMessage("assistant", `Error: ${ev.message}`);
            const el = document.createElement("div");
            el.className = "trace-item";
            el.innerHTML = `<div class="trace-item-head"><span>Execution Error</span><span class="trace-badge">failed</span></div><div class="trace-failover">${escapeHtml(ev.message)}</div>`;
            traceList.appendChild(el);
            showToast(ev.message, true);
          }
        }
      }
    }
  } catch (err) {
    appendChatMessage("assistant", `Request error: ${err.message}`);
    showToast(err.message, true);
  } finally {
    state.sending = false;
    document.getElementById("btnSendChat").disabled = false;
    fetchOverview();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("btnRefreshOverview").addEventListener("click", fetchOverview);
  document.getElementById("btnRefreshCandidates")?.addEventListener("click", fetchCandidates);
  document.getElementById("candidateChannelSelect")?.addEventListener("change", fetchCandidates);
  document.getElementById("btnSaveCombo")?.addEventListener("click", saveCombo);
  document.getElementById("btnSaveSecurity")?.addEventListener("click", saveSecurityPolicy);
  document.getElementById("btnCreateVk")?.addEventListener("click", createVirtualKey);

  document.querySelectorAll(".client-gen-btn").forEach((btn) => {
    btn.addEventListener("click", () => renderClientGenerator(btn.dataset.client));
  });
  document.getElementById("btnCopyClientCfg")?.addEventListener("click", async () => {
    const txt = document.getElementById("clientConfigOutput")?.textContent || "";
    try {
      await navigator.clipboard.writeText(txt);
      showToast("Client config copied to clipboard!");
    } catch {
      showToast("Copy failed; select the snippet manually.", true);
    }
  });

  document.getElementById("btnClearCache").addEventListener("click", async () => {
    await fetch("/api/cache/clear", { method: "POST" });
    showToast("Response & classification caches cleared.");
    fetchOverview();
  });

  document.getElementById("btnResetCircuits").addEventListener("click", async () => {
    await fetch("/api/circuits/reset", { method: "POST" });
    showToast("All provider circuits, key cooldowns, and model lockouts reset.");
    fetchOverview();
  });

  document.getElementById("btnResetLockouts")?.addEventListener("click", async () => {
    await fetch("/api/lockouts/reset", { method: "POST" });
    showToast("Model lockouts and key cooldowns cleared.");
    fetchOverview();
  });

  document.getElementById("btnSaveAllConfig").addEventListener("click", saveConfig);
  document.getElementById("btnPullOllama").addEventListener("click", pullOllamaModel);

  document.getElementById("btnNewSession").addEventListener("click", async () => {
    if (state.sessionId) {
      await fetch(`/api/agent/sessions/${encodeURIComponent(state.sessionId)}`, { method: "DELETE" });
    }
    state.sessionId = null;
    document.getElementById("traceSessionLabel").textContent = "New session";
    document.getElementById("traceList").innerHTML =
      `<div class="muted-empty">Started a fresh agent session.</div>`;
    document.getElementById("chatMessages").innerHTML = `
      <div class="empty-chat">
        <h2>CreamyAgent AI</h2>
        <p>Fresh session started. Ready to route across your connected providers and local Ollama.</p>
      </div>
    `;
  });

  document.querySelectorAll(".prompt-pill").forEach((pill) => {
    pill.addEventListener("click", () => sendAgentMessage(pill.dataset.prompt));
  });

  const chatInput = document.getElementById("chatInput");
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      document.getElementById("chatForm").requestSubmit();
    }
  });

  document.getElementById("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const val = chatInput.value.trim();
    if (!val) return;
    chatInput.value = "";
    sendAgentMessage(val);
  });

  fetchOverview();
  setInterval(fetchOverview, 10000);
});
