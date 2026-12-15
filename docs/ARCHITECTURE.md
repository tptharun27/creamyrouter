# CreamyRouter Architecture

CreamyRouter is a local-first Rust (`Axum` + `Tokio`) AI gateway, protocol translator, and ReAct Agent runtime designed to separate generic routing code from private provider credentials and catalogs.

## Configuration & Secret Separation

- **`config/router.toml`** (Git-tracked): Generic server, routing, circuit breaker, cache, security, and placeholder provider templates.
- **`data/providers.local.toml`** (Gitignored): Private local `[[providers]]` and `[[combos]]` catalog that overlays `config/router.toml` at startup when present.
- **`data/secrets.enc` + `data/master.key`** (Gitignored): AES-256-GCM encrypted storage for upstream API keys (`src/security.rs`), migrating any plaintext runtime keys automatically on load.

## Request Lifecycle

1. **Access Control & Ingress**:
   - Validates client IP against `ip_allowlist` / `ip_blocklist` and optional virtual client API keys (`cr_live_...`) via `/v1/chat/completions`, `/v1/messages` (Anthropic Messages translation), `/v1/responses` (OpenAI Responses translation), `/a2a`, or `/mcp`.
2. **Guardrails, Compression & Caching**:
   - Scans inputs for prompt-injection patterns (`scan_prompt_injection`), applies optional PII/secret redaction (`redact_sensitive_text`), runs prompt compression (`compress_messages`), and compacts agentic tool histories (`compact_messages_and_tools`).
   - Checks the persistent exact + semantic cosine-similarity response cache (`data/cache_store.json`).
3. **Classification & Strategy Scoring**:
   - Resolves `auto/<category>:<tier>` suffixes, saved combos (`fusion`, `pipeline`, `agentic_pipeline`), or runs the pre-warmed local Ollama mini-model classifier with deterministic heuristic fallback.
   - Scores eligible candidates across healthy providers, active key pools (sticky session key pinning), model lockouts, token budgets, TTFT/EMA latency, cost, and context window size.
4. **3-Layer Resilience & Execution**:
   - Dispatches via `OpenaiCompatible` or `NativeGenAi` adapters with bounded jittered retry on `502/503/504`, Layer-2 per-key exponential cooldown on `429/401/403`, Layer-3 per-model lockout on `400/404`, and Layer-1 provider circuit breaking.
