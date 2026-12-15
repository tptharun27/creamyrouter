use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use async_stream::stream;
use axum::extract::{ConnectInfo, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use futures::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tower_http::services::{ServeDir, ServeFile};

use crate::a2a_mcp::{a2a_rpc_handler, agent_card_handler, mcp_rpc_handler};
use crate::agent::{run_agent, AgentStreamEvent};
use crate::config::{
    runtime_config_path, save_runtime_overrides, OllamaManagerConfig, PublicProviderView,
    SecuritySettings,
};
use crate::error::RouterError;
use crate::ollama_manager::{check_status, OllamaStatus};
use crate::protocols::{anthropic_messages_handler, openai_responses_handler};
use crate::providers::execute_completion;
use crate::router::{preview_candidates, route_completion, AppState};
use crate::security::{check_ip_access, PublicVirtualKeyView};
use crate::telemetry::{ProviderHealthSnapshot, RequestLogEntry};
use crate::types::{
    AgentChatRequest, ChatCompletionRequest, ChatMessage, ComboDefinition, RoutingStrategy,
};

pub fn build_router(state: Arc<AppState>) -> Router {
    let static_service =
        ServeDir::new("web").not_found_service(ServeFile::new("web/index.html"));

    Router::new()
        .route("/health", get(health_handler))
        .route("/.well-known/agent.json", get(agent_card_handler))
        .route("/a2a", post(a2a_rpc_handler))
        .route("/mcp", post(mcp_rpc_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route("/v1/responses", post(openai_responses_handler))
        .route("/api/auto-combo/{channel}/candidates", get(auto_combo_candidates_handler))
        .route("/api/combos", get(list_combos_handler).post(upsert_combo_handler))
        .route("/api/combos/{name}", delete(delete_combo_handler))
        .route("/api/keys", get(list_virtual_keys_handler).post(create_virtual_key_handler))
        .route("/api/keys/{id}", delete(delete_virtual_key_handler))
        .route("/api/security", get(get_security_handler).put(update_security_handler))
        .route("/api/memory", get(list_or_search_memory_handler).post(set_memory_handler))
        .route("/api/memory/{key}", delete(delete_memory_handler))
        .route("/api/agent/chat", post(agent_chat_handler))
        .route("/api/agent/chat/stream", post(agent_chat_stream_handler))
        .route("/api/agent/sessions/{id}", delete(delete_session_handler))
        .route("/api/dashboard/overview", get(dashboard_overview_handler))
        .route("/api/providers", get(list_providers_handler))
        .route("/api/providers/config", put(update_providers_handler))
        .route("/api/providers/test", post(test_provider_handler))
        .route("/api/routing/settings", put(update_routing_settings_handler))
        .route("/api/ollama/pull", post(ollama_pull_handler))
        .route("/api/cache/clear", post(clear_cache_handler))
        .route("/api/circuits/reset", post(reset_circuits_handler))
        .route("/api/lockouts/reset", post(reset_lockouts_handler))
        .route("/api/providers/reset-usage", post(reset_usage_handler))
        .fallback_service(static_service)
        .with_state(state)
}

async fn health_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await;
    let configured_count = cfg.providers.iter().filter(|p| p.is_configured()).count();
    Json(json!({
        "status": "ok",
        "service": "creamy-router",
        "configured_providers": configured_count,
        "total_providers": cfg.providers.len(),
        "combos_count": cfg.combos.len(),
        "default_strategy": cfg.routing.default_strategy,
        "ollama_enabled": cfg.ollama_manager.enabled,
        "encrypted_vault": cfg.security.encrypt_keys_at_rest,
    }))
}

async fn list_models_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await;
    let mut data = Vec::new();

    for alias in [
        "auto",
        "auto/fast",
        "auto/cheap",
        "auto/coding",
        "auto/coding:fast",
        "auto/coding:free",
        "auto/reasoning",
        "auto/reasoning:pro",
        "auto/smart",
        "auto/lkgp",
        "auto/chaos",
        "auto/thrifty",
        "local",
    ] {
        data.push(json!({
            "id": alias,
            "object": "model",
            "owned_by": "creamy-router",
            "virtual": true,
        }));
    }

    for combo in &cfg.combos {
        data.push(json!({
            "id": format!("combo/{}", combo.name),
            "object": "model",
            "owned_by": "creamy-combo",
            "strategy": combo.strategy,
            "description": combo.description,
            "virtual": true,
        }));
    }

    for p in &cfg.providers {
        for m in &p.models {
            data.push(json!({
                "id": format!("{}/{}", p.id, m.id),
                "object": "model",
                "owned_by": p.id,
                "provider_name": p.name,
                "configured": p.is_configured(),
                "tier": m.tier,
                "capabilities": m.capabilities,
                "context_window": m.context_window,
            }));
        }
    }

    if cfg.ollama_manager.enabled {
        data.push(json!({
            "id": format!("ollama/{}", cfg.ollama_manager.fallback_model),
            "object": "model",
            "owned_by": "ollama",
            "provider_name": "Ollama Local",
            "configured": true,
            "tier": "fast",
        }));
    }

    Json(json!({
        "object": "list",
        "data": data
    }))
}

async fn auto_combo_candidates_handler(
    State(state): State<Arc<AppState>>,
    Path(channel): Path<String>,
) -> impl IntoResponse {
    let list = preview_candidates(&state, &channel).await;
    Json(json!({
        "channel": channel,
        "candidates": list
    }))
}

async fn list_combos_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await;
    Json(json!({ "combos": cfg.combos }))
}

async fn upsert_combo_handler(
    State(state): State<Arc<AppState>>,
    Json(combo): Json<ComboDefinition>,
) -> Result<impl IntoResponse, RouterError> {
    let clean_name = combo.name.trim().to_string();
    if clean_name.is_empty() {
        return Err(RouterError::Validation("combo name cannot be empty".to_string()));
    }
    if combo.steps.is_empty() {
        return Err(RouterError::Validation("combo must contain at least one target step".to_string()));
    }
    let mut normalized = combo;
    normalized.name = clean_name.clone();

    let mut cfg = state.config.write().await;
    if let Some(existing) = cfg.combos.iter_mut().find(|c| c.name.eq_ignore_ascii_case(&clean_name)) {
        *existing = normalized;
    } else {
        cfg.combos.push(normalized);
    }
    save_runtime_overrides(&cfg, &runtime_config_path())?;
    Ok(Json(json!({ "saved": true, "combos": cfg.combos })))
}

async fn delete_combo_handler(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Result<impl IntoResponse, RouterError> {
    let mut cfg = state.config.write().await;
    let before = cfg.combos.len();
    cfg.combos.retain(|c| !c.name.eq_ignore_ascii_case(&name));
    let deleted = cfg.combos.len() < before;
    if deleted {
        save_runtime_overrides(&cfg, &runtime_config_path())?;
    }
    Ok(Json(json!({ "deleted": deleted, "combos": cfg.combos })))
}

async fn list_virtual_keys_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let vk = state.virtual_keys.read().await;
    let views: Vec<PublicVirtualKeyView> = vk.keys.iter().map(PublicVirtualKeyView::from).collect();
    Json(json!({ "keys": views }))
}

#[derive(Debug, Deserialize)]
struct CreateVirtualKeyPayload {
    name: String,
    #[serde(default = "default_vk_rpm")]
    rpm_limit: u32,
    #[serde(default)]
    token_budget: Option<u64>,
    #[serde(default)]
    allowed_models: Vec<String>,
}

fn default_vk_rpm() -> u32 {
    60
}

async fn create_virtual_key_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CreateVirtualKeyPayload>,
) -> Result<impl IntoResponse, RouterError> {
    let name = payload.name.trim().to_string();
    if name.is_empty() {
        return Err(RouterError::Validation("virtual key name is required".to_string()));
    }
    let (rec, secret) = state.virtual_keys.write().await.issue_key(
        name,
        payload.rpm_limit,
        payload.token_budget,
        payload.allowed_models,
    );
    Ok(Json(json!({
        "created": true,
        "key": PublicVirtualKeyView::from(&rec),
        "secret": secret
    })))
}

async fn delete_virtual_key_handler(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let deleted = state.virtual_keys.write().await.revoke_key(&id);
    Json(json!({ "deleted": deleted, "id": id }))
}

async fn get_security_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await;
    Json(cfg.security.clone())
}

async fn update_security_handler(
    State(state): State<Arc<AppState>>,
    Json(sec): Json<SecuritySettings>,
) -> Result<impl IntoResponse, RouterError> {
    let mut cfg = state.config.write().await;
    cfg.security = sec;
    save_runtime_overrides(&cfg, &runtime_config_path())?;
    Ok(Json(json!({ "saved": true, "security": cfg.security })))
}

#[derive(Debug, Deserialize)]
struct MemoryQuery {
    #[serde(default)]
    q: Option<String>,
}

async fn list_or_search_memory_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<MemoryQuery>,
) -> impl IntoResponse {
    let mem = state.memory.read().await;
    if let Some(q) = query.q.as_deref().filter(|s| !s.trim().is_empty()) {
        Json(json!({ "hits": mem.search(q, 15) }))
    } else {
        Json(json!({ "items": mem.list() }))
    }
}

#[derive(Debug, Deserialize)]
struct SetMemoryPayload {
    key: String,
    value: String,
    #[serde(default)]
    tags: Vec<String>,
}

async fn set_memory_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SetMemoryPayload>,
) -> Result<impl IntoResponse, RouterError> {
    if payload.key.trim().is_empty() {
        return Err(RouterError::Validation("memory key cannot be empty".to_string()));
    }
    state.memory.write().await.set(
        payload.key.trim().to_string(),
        payload.value,
        payload.tags,
    );
    Ok(Json(json!({ "saved": true })))
}

async fn delete_memory_handler(
    State(state): State<Arc<AppState>>,
    Path(key): Path<String>,
) -> impl IntoResponse {
    let deleted = state.memory.write().await.delete(&key);
    Json(json!({ "deleted": deleted, "key": key }))
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, RouterError> {
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    let vk_id = {
        let cfg = state.config.read().await;
        if !check_ip_access(addr.ip(), &cfg.security.ip_allowlist, &cfg.security.ip_blocklist) {
            return Err(RouterError::Validation(format!(
                "Client IP {} denied by router access policy",
                addr.ip()
            )));
        }
        let mut vk = state.virtual_keys.write().await;
        match vk.validate_request(bearer, &req.model, cfg.security.require_virtual_key) {
            Ok(id) => id,
            Err(msg) => return Err(RouterError::Validation(msg)),
        }
    };

    let want_stream = req.stream.unwrap_or(false);
    let mut non_stream_req = req.clone();
    non_stream_req.stream = Some(false);

    let resp = route_completion(&state, &non_stream_req, "v1_chat").await?;
    if let Some(id) = vk_id {
        state
            .virtual_keys
            .write()
            .await
            .record_tokens(&id, resp.usage.total_tokens as u64);
    }

    let meta = resp.creamy_route.clone();

    if want_stream {
        let id = resp.id.clone();
        let created = resp.created;
        let model = resp.model.clone();
        let text = resp
            .choices
            .first()
            .map(|c| c.message.text_content())
            .unwrap_or_default();
        let tool_calls = resp
            .choices
            .first()
            .and_then(|c| c.message.tool_calls.clone());

        let sse_stream = stream! {
            if let Some(tcs) = tool_calls {
                let chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "tool_calls": tcs },
                        "finish_reason": null
                    }]
                });
                yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
            } else {
                let words: Vec<&str> = text.split_inclusive(char::is_whitespace).collect();
                if words.is_empty() {
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "content": "" },
                            "finish_reason": null
                        }]
                    });
                    yield Ok(Event::default().data(chunk.to_string()));
                } else {
                    for (idx, part) in words.chunks(4).enumerate() {
                        let piece = part.concat();
                        let delta = if idx == 0 {
                            json!({ "role": "assistant", "content": piece })
                        } else {
                            json!({ "content": piece })
                        };
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "finish_reason": null
                            }]
                        });
                        yield Ok(Event::default().data(chunk.to_string()));
                    }
                }
            }
            let done_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }],
                "creamy_route": meta
            });
            yield Ok(Event::default().data(done_chunk.to_string()));
            yield Ok(Event::default().data("[DONE]"));
        };

        return Ok(Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let mut headers = HeaderMap::new();
    if let Some(m) = &meta {
        if let Ok(v) = HeaderValue::from_str(&m.selected_provider) {
            headers.insert("x-creamy-provider", v);
        }
        if let Ok(v) = HeaderValue::from_str(&m.selected_model) {
            headers.insert("x-creamy-model", v);
        }
        if let Ok(v) = HeaderValue::from_str(&m.failover_attempts.len().to_string()) {
            headers.insert("x-creamy-failovers", v);
        }
        if let Ok(v) = HeaderValue::from_str(if m.cache_hit { "HIT" } else { "MISS" }) {
            headers.insert("x-creamy-cache", v);
        }
    }

    Ok((StatusCode::OK, headers, Json(resp)).into_response())
}

async fn agent_chat_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AgentChatRequest>,
) -> Result<impl IntoResponse, RouterError> {
    let resp = run_agent(state, req, None).await?;
    Ok(Json(resp))
}

async fn agent_chat_stream_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AgentChatRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (tx, mut rx) = mpsc::channel::<AgentStreamEvent>(32);
    let state_clone = Arc::clone(&state);

    tokio::spawn(async move {
        if let Err(err) = run_agent(state_clone, req, Some(tx.clone())).await {
            let _ = tx
                .send(AgentStreamEvent::Error {
                    message: err.to_string(),
                })
                .await;
        }
    });

    let sse = stream! {
        while let Some(ev) = rx.recv().await {
            if let Ok(json_str) = serde_json::to_string(&ev) {
                yield Ok(Event::default().data(json_str));
            }
        }
    };

    Sse::new(sse).keep_alive(KeepAlive::default())
}

async fn delete_session_handler(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let mut sessions = state.agent_sessions.write().await;
    let removed = sessions.remove(&id).is_some();
    Json(json!({ "deleted": removed, "session_id": id }))
}

#[derive(Serialize)]
struct DashboardOverview {
    strategy: RoutingStrategy,
    providers: Vec<PublicProviderView>,
    health: Vec<ProviderHealthSnapshot>,
    ollama: OllamaStatus,
    security: SecuritySettings,
    virtual_keys: Vec<PublicVirtualKeyView>,
    cache: CacheStatsView,
    combos: Vec<ComboDefinition>,
    lkgp_channels: HashMap<String, String>,
    compaction_saved_chars: u64,
    compression_saved_chars: u64,
    total_cost_usd: f64,
    estimated_savings_usd: f64,
    pii_redactions: u64,
    recent_logs: Vec<RequestLogEntry>,
}

#[derive(Serialize)]
struct CacheStatsView {
    enabled: bool,
    entries: usize,
    hits: u64,
    semantic_hits: u64,
    misses: u64,
}

async fn dashboard_overview_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await.clone();
    let providers: Vec<PublicProviderView> =
        cfg.providers.iter().map(PublicProviderView::from).collect();

    let (
        health,
        hits,
        sem_hits,
        misses,
        saved_chars,
        comp_chars,
        cost_usd,
        savings_usd,
        pii_count,
        lkgp,
        recent_logs,
    ) = {
        let mut tel = state.telemetry.write().await;
        let snaps = tel.snapshots();
        let logs: Vec<RequestLogEntry> = tel.recent_logs.iter().cloned().collect();
        (
            snaps,
            tel.total_cache_hits,
            tel.total_semantic_cache_hits,
            tel.total_cache_misses,
            tel.total_compaction_saved_chars,
            tel.total_compression_saved_chars,
            tel.total_cost_usd,
            tel.estimated_savings_usd,
            tel.total_pii_redactions,
            tel.lkgp_by_channel.clone(),
            logs,
        )
    };

    let cache_entries = state.response_cache.read().await.len();
    let ollama = check_status(&state.http, &cfg.ollama_manager).await;
    let vk_views: Vec<PublicVirtualKeyView> = state
        .virtual_keys
        .read()
        .await
        .keys
        .iter()
        .map(PublicVirtualKeyView::from)
        .collect();

    Json(DashboardOverview {
        strategy: cfg.routing.default_strategy,
        providers,
        health,
        ollama,
        security: cfg.security,
        virtual_keys: vk_views,
        cache: CacheStatsView {
            enabled: cfg.cache.enabled,
            entries: cache_entries,
            hits,
            semantic_hits: sem_hits,
            misses,
        },
        combos: cfg.combos,
        lkgp_channels: lkgp,
        compaction_saved_chars: saved_chars,
        compression_saved_chars: comp_chars,
        total_cost_usd: (cost_usd * 10000.0).round() / 10000.0,
        estimated_savings_usd: (savings_usd * 10000.0).round() / 10000.0,
        pii_redactions: pii_count,
        recent_logs,
    })
}

async fn list_providers_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await;
    let views: Vec<PublicProviderView> =
        cfg.providers.iter().map(PublicProviderView::from).collect();
    Json(json!({ "providers": views }))
}

#[derive(Debug, Deserialize)]
struct ProviderUpdateItem {
    id: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    priority: Option<i32>,
    #[serde(default)]
    rpm_limit: Option<u32>,
    #[serde(default)]
    tpm_limit: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct UpdateProvidersPayload {
    #[serde(default)]
    providers: Vec<ProviderUpdateItem>,
    #[serde(default)]
    ollama_manager: Option<OllamaManagerConfig>,
}

async fn update_providers_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<UpdateProvidersPayload>,
) -> Result<impl IntoResponse, RouterError> {
    let mut cfg = state.config.write().await;

    for item in payload.providers {
        if let Some(p) = cfg.providers.iter_mut().find(|p| p.id == item.id) {
            if let Some(key) = item.api_key {
                let trimmed = key.trim();
                if !trimmed.contains("••••") {
                    p.api_key = trimmed.to_string();
                }
            }
            if let Some(url) = item.base_url {
                p.base_url = url.trim().trim_end_matches('/').to_string();
            }
            if let Some(en) = item.enabled {
                p.enabled = en;
            }
            if let Some(prio) = item.priority {
                p.priority = prio;
            }
            if let Some(rpm) = item.rpm_limit {
                p.rpm_limit = rpm;
            }
            if let Some(tpm) = item.tpm_limit {
                p.tpm_limit = tpm;
            }
        }
    }

    if let Some(ollama) = payload.ollama_manager {
        cfg.ollama_manager = ollama;
    }

    save_runtime_overrides(&cfg, &runtime_config_path())?;
    let views: Vec<PublicProviderView> =
        cfg.providers.iter().map(PublicProviderView::from).collect();
    Ok(Json(json!({
        "saved": true,
        "providers": views,
        "ollama_manager": cfg.ollama_manager
    })))
}

#[derive(Debug, Deserialize)]
struct UpdateRoutingPayload {
    strategy: RoutingStrategy,
}

async fn update_routing_settings_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<UpdateRoutingPayload>,
) -> Result<impl IntoResponse, RouterError> {
    let mut cfg = state.config.write().await;
    cfg.routing.default_strategy = payload.strategy.clone();
    save_runtime_overrides(&cfg, &runtime_config_path())?;
    Ok(Json(json!({
        "saved": true,
        "strategy": cfg.routing.default_strategy
    })))
}

#[derive(Debug, Deserialize)]
struct TestProviderPayload {
    provider_id: String,
    #[serde(default)]
    model_id: Option<String>,
}

async fn test_provider_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TestProviderPayload>,
) -> Result<impl IntoResponse, RouterError> {
    let cfg = state.config.read().await.clone();
    let provider = cfg
        .providers
        .into_iter()
        .find(|p| p.id == payload.provider_id)
        .ok_or_else(|| RouterError::Validation(format!("Unknown provider '{}'", payload.provider_id)))?;

    let keys = provider.api_keys();
    if !provider.enabled || keys.is_empty() || provider.base_url.trim().is_empty() {
        return Err(RouterError::Validation(format!(
            "Provider '{}' is missing API key or base URL",
            provider.name
        )));
    }

    let mut single_key_prov = provider.clone();
    single_key_prov.api_key = keys[0].clone();

    let model_spec = payload
        .model_id
        .filter(|m| !m.trim().is_empty())
        .and_then(|id| provider.models.iter().find(|m| m.id == id).cloned().or_else(|| {
            Some(crate::config::ModelSpec {
                id,
                tier: crate::types::ModelTier::Fast,
                capabilities: vec![],
                context_window: 32768,
                cost_per_1m_tokens: 0.0,
            })
        }))
        .or_else(|| provider.models.first().cloned())
        .ok_or_else(|| RouterError::Validation("Provider has no configured models".to_string()))?;

    let test_req = ChatCompletionRequest {
        model: model_spec.id.clone(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String("Reply with exactly: OK".to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }],
        temperature: Some(0.0),
        max_tokens: Some(16),
        top_p: None,
        stream: Some(false),
        tools: None,
        tool_choice: None,
        stop: None,
        routing: None,
    };

    let started = Instant::now();
    let res = execute_completion(&state.http, &single_key_prov, &model_spec.id, &test_req, 15000).await;
    let ms = started.elapsed().as_millis() as u64;

    match res {
        Ok((resp, ttft_ms)) => {
            let text = resp
                .choices
                .first()
                .map(|c| c.message.text_content())
                .unwrap_or_default();
            state.telemetry.write().await.record_success(
                &provider.id,
                &model_spec.id,
                0,
                None,
                ms,
                ttft_ms,
                resp.usage.completion_tokens,
                resp.usage.total_tokens,
                model_spec.cost_per_1m_tokens,
                cfg.routing.ema_alpha,
            );
            Ok(Json(json!({
                "ok": true,
                "provider": provider.id,
                "model": model_spec.id,
                "latency_ms": ms,
                "ttft_ms": ttft_ms,
                "reply": text
            })))
        }
        Err(err) => Ok(Json(json!({
            "ok": false,
            "provider": provider.id,
            "model": model_spec.id,
            "latency_ms": ms,
            "error": err.to_string()
        }))),
    }
}

#[derive(Debug, Deserialize)]
struct OllamaPullPayload {
    model: String,
}

async fn ollama_pull_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<OllamaPullPayload>,
) -> Result<impl IntoResponse, RouterError> {
    let model = payload.model.trim().to_string();
    if model.is_empty() {
        return Err(RouterError::Validation("model cannot be empty".to_string()));
    }
    let base_url = {
        let cfg = state.config.read().await;
        cfg.ollama_manager.base_url.trim_end_matches('/').to_string()
    };
    let url = format!("{base_url}/api/pull");
    let resp = state
        .http
        .post(&url)
        .json(&json!({ "name": model, "stream": false }))
        .timeout(std::time::Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| RouterError::Internal(format!("Ollama pull failed: {e}")))?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(RouterError::Internal(format!(
            "Ollama pull returned {status}: {body}"
        )));
    }
    Ok(Json(json!({ "ok": true, "model": model, "result": body })))
}

async fn clear_cache_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.response_cache.write().await.clear();
    state.class_cache.write().await.clear();
    Json(json!({ "cleared": true }))
}

async fn reset_circuits_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.telemetry.write().await.reset_all_circuits();
    Json(json!({ "reset": true }))
}

async fn reset_lockouts_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.telemetry.write().await.reset_lockouts_only();
    Json(json!({ "reset_lockouts": true }))
}

#[derive(Debug, Deserialize, Default)]
struct ResetUsagePayload {
    #[serde(default)]
    provider_id: Option<String>,
}

async fn reset_usage_handler(
    State(state): State<Arc<AppState>>,
    payload: Option<Json<ResetUsagePayload>>,
) -> impl IntoResponse {
    let pid = payload.and_then(|p| p.0.provider_id);
    state.telemetry.write().await.reset_usage(pid.as_deref());
    Json(json!({ "reset_usage": true, "provider_id": pid }))
}
