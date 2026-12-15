# CreamyRouter (`v1.01`)

A local-first **Rust (`Axum` + `Tokio`) AI Router Gateway, Protocol Translator, and ReAct Agent AI** that connects any OpenAI-compatible API, GenAI REST endpoint, and optional **local Ollama mini-model** (`qwen2.5:0.5b`) behind a unified API and Web Console.

---

## Key Features

- **Core Routing & Load-Balancing**:
  - **17 Routing Strategies**: `smart`, `fastest` (TTFT + total latency), `resilient`, `cost_saver`, `round_robin`, `weighted`, `strict_random`, `p2c` (Power of Two Choices), `least_connections`, `least_used`, `lkgp` (Last-Known-Good sticky routing), `fill_first`, `context_optimized`, `expiry_first`, `fusion`, `pipeline`, and `agentic_pipeline`.
  - **Zero-Config `auto` Variants**: `auto`, `auto/fast`, `auto/cheap`, `auto/coding`, `auto/coding:fast`, `auto/coding:free`, `auto/reasoning`, `auto/lkgp`, and `auto/chaos` (parallel Fusion panel + anonymized Judge synthesis).
  - **Local Ollama Router Manager**: Classifies prompt intent and complexity under a strict timeout with deterministic heuristic fallback and optional offline local model fallback.
- **3-Layer Resilience & Sticky Sessions**:
  - **Layer 1 (Provider Circuit Breaker)**: `Closed` / `Open` / `HalfOpen` transitions on `408`/`5xx`/timeouts.
  - **Layer 2 (Per-Key Cooldown & Multi-Key Rotation)**: Exponential-backoff cooldown per upstream API key with sticky `session_id` key pinning.
  - **Layer 3 (Per-Model Lockout)**: Isolates `404`/`400` model errors without disabling healthy sibling models.
  - **Transient Retry Budget**: Bounded jittered retries on `502`/`503`/`504` before failing over.
- **Unified Protocol Translation & Agent Ecosystem**:
  - **OpenAI Chat Completions**: `POST /v1/chat/completions`, `GET /v1/models`
  - **OpenAI Responses API**: `POST /v1/responses`
  - **Anthropic Messages API**: `POST /v1/messages` (JSON + SSE streaming)
  - **A2A Protocol**: `GET /.well-known/agent.json`, `POST /a2a` (`message/send`, `tasks/send`)
  - **MCP Server**: `POST /mcp` (`initialize`, `tools/list`, `tools/call`)
  - **ReAct Agent AI**: Loop Guard, Context Compaction, Prompt Compression, and persistent FTS/cosine-similarity memory (`data/memory_store.json`).
- **Token Optimization & Local-First Security**:
  - **AES-256-GCM Encrypted Vault**: Upstream API keys are encrypted at rest in `data/secrets.enc` using `data/master.key`.
  - **Virtual Client API Keys**: Issue revocable `cr_live_...` keys with RPM limits, token budgets, and model allowlists.
  - **Guardrails & Access Control**: Prompt-injection scanning, PII/secret redaction, and IP allowlist/blocklist enforcement.
  - **Exact + Semantic Response Cache**: Persisted locally to `data/cache_store.json` with configurable similarity thresholds.

---

## Prerequisites

Choose whichever runtime path you prefer:

- **Rust toolchain** (for building from source / running locally): [rustup.rs](https://rustup.rs/) (Rust `1.80+`, edition `2021`).
  - *Windows MinGW/GNU note*: `.cargo/config.toml` already configures `-C link-self-contained=yes` for `x86_64-pc-windows-gnu`.
- **Ollama** *(optional, recommended for local smart intent routing & offline fallback)*: [ollama.com](https://ollama.com/)
- **Docker + Docker Compose** *(optional, for containerized deployment)*
- **Node.js 18+** *(optional, for `npm start` / `npx` wrapper)*

---

## Configuration & Secret Safety (Git-Clean by Design)

All personal provider catalogs, endpoints, API keys, and runtime metrics live strictly inside gitignored files so your credentials never touch Git:

| File | Tracked in Git? | Purpose |
| :--- | :---: | :--- |
| `config/router.toml` | Yes | Generic server, routing, circuit-breaker, cache, security defaults & example templates |
| `.env.example` | Yes | Template for environment variables |
| `.env` | **No** (gitignored) | Local port, master key, and optional provider key/URL env vars |
| `data/providers.local.toml` | **No** (gitignored) | Local provider catalog & custom combos that override `config/router.toml` at startup |
| `data/secrets.enc` & `data/master.key` | **No** (gitignored) | AES-256-GCM encrypted upstream provider keys |
| `data/runtime_config.json`, `data/virtual_keys.json`, `data/usage_state.json`, `data/memory_store.json`, `data/cache_store.json` | **No** (gitignored) | Persistent runtime settings, hashed client keys, usage/budgets, memory, and cache |

---

## How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/tptharun27/creamyrouter.git
cd creamyrouter
```

### 2. Configure Your Environment or Local Providers
**Option A — Configure via Web UI (Recommended):**
Start the server first, open `http://127.0.0.1:8080`, go to **Providers & Ollama**, add your OpenAI-compatible or `native_genai` provider endpoints and keys, and save. Keys are encrypted automatically into `data/secrets.enc`.

**Option B — Configure via `.env`:**
```bash
cp .env.example .env
# Edit .env and fill in PRIMARY_API_KEY, PRIMARY_BASE_URL, etc.
```

**Option C — Configure via `data/providers.local.toml`:**
Create `data/providers.local.toml` (gitignored) to define custom `[[providers]]` and `[[combos]]`:
```toml
[[providers]]
id = "my-provider"
name = "My Custom Provider"
kind = "openai_compatible" # or "native_genai"
base_url = "https://api.example.com/v1"
api_key_env = "MY_PROVIDER_API_KEY"
enabled = true
priority = 95
rpm_limit = 60
tpm_limit = 100000
total_token_budget = 0 # 0 = unlimited
models = [
  { id = "example-fast", tier = "fast", capabilities = ["chat", "tools", "fast"], context_window = 128000, cost_per_1m_tokens = 0.05 },
  { id = "example-smart", tier = "heavy", capabilities = ["reasoning", "coding", "tools"], context_window = 128000, cost_per_1m_tokens = 0.50 },
]
```

### 3. Pull the Optional Local Ollama Router Model
```bash
ollama pull qwen2.5:0.5b
```
*(If Ollama is not running, CreamyRouter automatically falls back to deterministic heuristic routing.)*

### 4. Start CreamyRouter

**Windows One-Click Persistent Terminal:**
Double-click or run from terminal (starts Ollama if installed, launches release/debug/Cargo build, and keeps the window open until stopped with `Ctrl+C`):
```powershell
.\start-creamy-router.bat
```

**Cargo (Linux / macOS / Windows):**
```bash
# Build release binary & run
cargo run --release
```
Or build once and run the standalone binary directly:
```bash
cargo build --release
./target/release/creamy-router        # Linux / macOS
.\target\release\creamy-router.exe   # Windows
```

**Node.js / npm:**
```bash
npm start
```

**Docker Compose:**
```bash
docker compose up --build
```

### 5. Open the Web Console & Connect Clients
1. Open **`http://127.0.0.1:8080`** in your browser.
2. Explore the 5 tabs:
   - **Agent AI Chat**: Interactive agent console with `Compression`, `Compaction`, `Loop Guard`, `PII Guardrail`, and live routing trace.
   - **Combos & Pipelines**: Create multi-model Fusion panels and sequential/planner pipelines.
   - **Router Telemetry**: Real-time KPI cards, TTFT/TPS latency, cache savings, spend/savings estimates, token budgets, and routing log.
   - **Security & Clients**: Configure the AES-256-GCM vault, IP allow/block lists, prompt-injection policies, revocable `cr_live_...` Virtual Keys, and **One-Click Client Config Generators** (VS Code Copilot, Cursor, Cline, Aider, Continue).
   - **Providers & Ollama**: Manage endpoints, API key pools, token budgets, and Ollama settings.

---

## API Quickstart

**OpenAI Chat Completions (`POST /v1/chat/completions`)**
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto/coding",
    "messages": [{"role": "user", "content": "Write a thread-safe LRU cache."}]
  }'
```

**Anthropic Messages Translation (`POST /v1/messages`)**
```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto/fast",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Summarize clean architecture in 3 bullets."}]
  }'
```

**Health Check (`GET /health`)**
```bash
curl http://127.0.0.1:8080/health
```

---

## Running Tests

```bash
cargo test
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed internal architecture notes.
