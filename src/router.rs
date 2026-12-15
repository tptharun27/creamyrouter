use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use futures::future::join_all;
use rand::Rng;
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::RwLock;

use crate::agent_guard::{compact_messages_and_tools, redact_sensitive_text};
use crate::cache::{
    classification_cache_key, completion_cache_key, ClassificationCache, PersistentResponseCache,
};
use crate::combos::{build_fusion_judge_prompt, parse_auto_route, AutoRouteSpec};
use crate::compression::compress_messages;
use crate::config::{AppConfig, ModelSpec, ProviderConfig};
use crate::error::RouterError;
use crate::memory::PersistentMemoryStore;
use crate::ollama_manager::{classify_request, heuristic_classify};
use crate::providers::execute_completion;
use crate::security::{scan_prompt_injection, VirtualKeyStore};
use crate::telemetry::{RequestLogEntry, TelemetryStore};
use crate::types::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ComboDefinition,
    FailoverAttempt, ModelTier, ProviderKind, RouteDecisionMetadata, RouterClassification,
    RoutingHints, RoutingStrategy,
};

pub struct AppState {
    pub http: Client,
    pub config: RwLock<AppConfig>,
    pub telemetry: RwLock<TelemetryStore>,
    pub response_cache: RwLock<PersistentResponseCache>,
    pub class_cache: RwLock<ClassificationCache>,
    pub virtual_keys: RwLock<VirtualKeyStore>,
    pub memory: RwLock<PersistentMemoryStore>,
    pub agent_sessions: RwLock<HashMap<String, Vec<ChatMessage>>>,
}

impl AppState {
    pub fn new(config: AppConfig) -> Arc<Self> {
        let provider_ids: Vec<String> = config.providers.iter().map(|p| p.id.clone()).collect();
        let response_cache = PersistentResponseCache::new(
            config.cache.max_entries,
            config.cache.ttl_secs,
            Some(PathBuf::from("data").join("cache_store.json")),
        );
        let class_cache = ClassificationCache::new(256, 600);
        let http = Client::builder()
            .pool_max_idle_per_host(16)
            .build()
            .expect("reqwest client init");

        let mut tel = TelemetryStore::new(&provider_ids);
        tel.enable_persistence(PathBuf::from("data").join("usage_state.json"));

        let virtual_keys = VirtualKeyStore::new(Some(PathBuf::from("data").join("virtual_keys.json")));
        let memory = PersistentMemoryStore::new(Some(PathBuf::from("data").join("memory_store.json")));

        Arc::new(Self {
            http,
            config: RwLock::new(config),
            telemetry: RwLock::new(tel),
            response_cache: RwLock::new(response_cache),
            class_cache: RwLock::new(class_cache),
            virtual_keys: RwLock::new(virtual_keys),
            memory: RwLock::new(memory),
            agent_sessions: RwLock::new(HashMap::new()),
        })
    }
}

#[derive(Debug, Clone)]
struct Candidate {
    provider: ProviderConfig,
    model: ModelSpec,
    score: f64,
    is_local_fallback: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CandidatePreview {
    pub provider_id: String,
    pub provider_name: String,
    pub model_id: String,
    pub tier: ModelTier,
    pub score: f64,
    pub eligible: bool,
    pub reason: String,
    pub ema_latency_ms: f64,
    pub cost_per_1m_tokens: f64,
    pub context_window: u32,
}

pub async fn route_completion(
    state: &Arc<AppState>,
    req: &ChatCompletionRequest,
    request_kind: &str,
) -> Result<ChatCompletionResponse, RouterError> {
    if req.messages.is_empty() {
        return Err(RouterError::Validation(
            "messages must contain at least one message".to_string(),
        ));
    }

    let started = Instant::now();
    let cfg = state.config.read().await.clone();
    let hints = req.routing.clone().unwrap_or_default();

    let mut working_req = req.clone();
    let mut injection_warnings: Vec<String> = Vec::new();
    if cfg.security.enable_injection_guard {
        for msg in &working_req.messages {
            if matches!(msg.role.as_str(), "user" | "tool") {
                for rule in scan_prompt_injection(&msg.text_content()) {
                    if !injection_warnings.contains(&rule.to_string()) {
                        injection_warnings.push(rule.to_string());
                    }
                }
            }
        }
        if !injection_warnings.is_empty() && cfg.security.block_on_injection {
            return Err(RouterError::Validation(format!(
                "Request blocked by prompt-injection guardrail ({})",
                injection_warnings.join(", ")
            )));
        }
    }

    let mut pii_redactions = 0usize;
    if hints.enable_guardrails.unwrap_or(false) {
        for msg in &mut working_req.messages {
            if matches!(msg.role.as_str(), "user" | "tool") {
                let text = msg.text_content();
                let (sanitized, count) = redact_sensitive_text(&text);
                if count > 0 {
                    pii_redactions += count;
                    msg.content = Some(Value::String(sanitized));
                }
            }
        }
        if pii_redactions > 0 {
            state.telemetry.write().await.total_pii_redactions += pii_redactions as u64;
        }
    }

    let mut compression_saved_chars = 0usize;
    if hints.enable_compression.unwrap_or(true) {
        let (compressed_msgs, saved_comp) = compress_messages(&working_req.messages);
        compression_saved_chars = saved_comp;
        working_req.messages = compressed_msgs;
        if saved_comp > 0 {
            state.telemetry.write().await.total_compression_saved_chars += saved_comp as u64;
        }
    }

    let mut compaction_saved_chars = 0usize;
    if hints.enable_compaction.unwrap_or(true) {
        let (compacted_msgs, deduped_tools, saved) = compact_messages_and_tools(
            &working_req.messages,
            working_req.tools.as_ref(),
            48_000,
            3_500,
        );
        compaction_saved_chars = saved;
        working_req.messages = compacted_msgs;
        if deduped_tools.is_some() {
            working_req.tools = deduped_tools;
        }
        if saved > 0 {
            state.telemetry.write().await.total_compaction_saved_chars += saved as u64;
        }
    }

    let combo_lookup_name = working_req
        .model
        .trim()
        .strip_prefix("combo/")
        .unwrap_or_else(|| working_req.model.trim());
    if let Some(combo) = cfg
        .combos
        .iter()
        .find(|c| c.name.eq_ignore_ascii_case(combo_lookup_name))
        .cloned()
    {
        return execute_combo(
            state,
            &cfg,
            &working_req,
            &combo,
            request_kind,
            compaction_saved_chars,
            compression_saved_chars,
            pii_redactions,
            injection_warnings,
            started,
        )
        .await;
    }

    let auto_spec = parse_auto_route(&working_req.model);
    let strategy = hints
        .strategy
        .clone()
        .or_else(|| auto_spec.as_ref().and_then(|s| s.strategy_override.clone()))
        .unwrap_or_else(|| cfg.routing.default_strategy.clone());

    if matches!(strategy, RoutingStrategy::Fusion)
        || auto_spec.as_ref().is_some_and(|s| s.is_chaos)
    {
        return execute_chaos_fusion(
            state,
            &cfg,
            &working_req,
            request_kind,
            compaction_saved_chars,
            compression_saved_chars,
            pii_redactions,
            injection_warnings,
            started,
        )
        .await;
    }

    execute_standard_route(
        state,
        &cfg,
        &working_req,
        auto_spec.as_ref(),
        &strategy,
        &hints,
        None,
        request_kind,
        compaction_saved_chars,
        compression_saved_chars,
        pii_redactions,
        injection_warnings,
        started,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn execute_standard_route(
    state: &Arc<AppState>,
    cfg: &AppConfig,
    req: &ChatCompletionRequest,
    auto_spec: Option<&AutoRouteSpec>,
    strategy: &RoutingStrategy,
    hints: &RoutingHints,
    combo_filter: Option<&ComboDefinition>,
    request_kind: &str,
    compaction_saved_chars: usize,
    compression_saved_chars: usize,
    pii_redactions: usize,
    injection_warnings: Vec<String>,
    started: Instant,
) -> Result<ChatCompletionResponse, RouterError> {
    let strategy_str = strategy.as_str();
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let prompt_sig = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.text_content())
        .unwrap_or_default();
    let req_preview: String = prompt_sig.chars().take(180).collect();

    let cache_eligible = cfg.cache.enabled
        && !hints.bypass_cache
        && req.temperature.unwrap_or(0.2) <= cfg.cache.max_temperature
        && req.stream != Some(true)
        && !matches!(strategy, RoutingStrategy::Random | RoutingStrategy::StrictRandom);

    let cache_key = completion_cache_key(req, strategy_str);
    if cache_eligible {
        let mut cache = state.response_cache.write().await;
        let exact_hit = cache.get_exact(&cache_key);
        let semantic_hit = if exact_hit.is_none() && req.messages.len() <= 3 {
            cache.get_semantic(
                &prompt_sig,
                req.model.trim(),
                has_tools,
                cfg.cache.semantic_threshold,
            )
        } else {
            None
        };

        if let Some((mut cached, is_semantic, sim_score)) = exact_hit
            .map(|r| (r, false, 1.0))
            .or_else(|| semantic_hit.map(|(r, s)| (r, true, s)))
        {
            drop(cache);
            let mut tel = state.telemetry.write().await;
            tel.total_cache_hits += 1;
            if is_semantic {
                tel.total_semantic_cache_hits += 1;
            }
            let mut meta = cached.creamy_route.clone().unwrap_or(RouteDecisionMetadata {
                selected_provider: "cache".to_string(),
                selected_model: cached.model.clone(),
                strategy: strategy.clone(),
                task_type: "cached".to_string(),
                complexity: "low".to_string(),
                recommended_tier: ModelTier::Fast,
                classifier_source: "cache".to_string(),
                classifier_latency_ms: 0,
                route_reason: "Served from response cache".to_string(),
                failover_attempts: vec![],
                cache_hit: true,
                semantic_cache_hit: is_semantic,
                total_latency_ms: 0,
                ttft_ms: 0,
                tokens_per_sec: 0.0,
                estimated_cost_usd: 0.0,
                compaction_saved_chars,
                compression_saved_chars,
                pii_redactions,
                injection_warnings: injection_warnings.clone(),
                combo_name: combo_filter.map(|c| c.name.clone()),
            });
            meta.cache_hit = true;
            meta.semantic_cache_hit = is_semantic;
            meta.total_latency_ms = started.elapsed().as_millis() as u64;
            meta.compaction_saved_chars = compaction_saved_chars;
            meta.compression_saved_chars = compression_saved_chars;
            meta.pii_redactions = pii_redactions;
            if is_semantic {
                meta.route_reason = format!("Served from semantic cache (similarity {:.2})", sim_score);
            }
            cached.creamy_route = Some(meta.clone());

            let resp_preview: String = cached
                .choices
                .first()
                .map(|c| c.message.text_content())
                .unwrap_or_default()
                .chars()
                .take(180)
                .collect();

            tel.push_log(RequestLogEntry {
                id: uuid::Uuid::new_v4().to_string(),
                timestamp: Utc::now(),
                kind: request_kind.to_string(),
                requested_model: req.model.clone(),
                selected_provider: meta.selected_provider.clone(),
                selected_model: meta.selected_model.clone(),
                strategy: strategy_str.to_string(),
                task_type: meta.task_type.clone(),
                classifier_source: if is_semantic { "semantic_cache" } else { "cache" }.to_string(),
                latency_ms: meta.total_latency_ms,
                ttft_ms: 0,
                tokens_per_sec: 0.0,
                tokens: cached.usage.total_tokens,
                estimated_cost_usd: 0.0,
                cache_hit: true,
                semantic_cache_hit: is_semantic,
                failover_count: 0,
                status: if is_semantic { "semantic_hit" } else { "cache_hit" }.to_string(),
                route_reason: meta.route_reason.clone(),
                request_preview: req_preview,
                response_preview: resp_preview,
            });
            return Ok(cached);
        }
        state.telemetry.write().await.total_cache_misses += 1;
    }

    let use_ollama = hints.use_ollama_router.unwrap_or(cfg.ollama_manager.enabled);
    let classification =
        classify_with_cache(state, cfg, req, auto_spec, has_tools, use_ollama).await;

    let channel_name = auto_spec
        .map(|s| s.channel.as_str())
        .or_else(|| combo_filter.map(|c| c.name.as_str()))
        .unwrap_or("default");

    let candidates = build_ranked_candidates(
        state,
        cfg,
        req,
        auto_spec,
        &classification,
        strategy,
        hints,
        combo_filter,
        channel_name,
    )
    .await;

    if candidates.is_empty() {
        return Err(RouterError::NoProviderAvailable(
            "No configured or healthy providers matched (check API keys, lockouts, budgets, or enable local Ollama fallback).".to_string(),
        ));
    }

    if matches!(strategy, RoutingStrategy::StrictRandom) {
        if let Some(first_cloud) = candidates.iter().find(|c| !c.is_local_fallback) {
            let full = format!("{}/{}", first_cloud.provider.id, first_cloud.model.id);
            let mut tel = state.telemetry.write().await;
            let deck = tel
                .strict_random_seen
                .entry(channel_name.to_string())
                .or_default();
            deck.push(full);
        }
    }

    let max_attempts = cfg.routing.max_failover_attempts.max(1);
    let mut failover_attempts: Vec<FailoverAttempt> = Vec::new();
    let mut skipped_providers: HashSet<String> = HashSet::new();
    let mut skipped_models: HashSet<String> = HashSet::new();
    let mut last_err: Option<RouterError> = None;
    let mut cloud_attempts = 0usize;

    for cand in candidates {
        let full_id = format!("{}/{}", cand.provider.id, cand.model.id);
        if !cand.is_local_fallback {
            if skipped_providers.contains(&cand.provider.id) || skipped_models.contains(&full_id) {
                continue;
            }
            if cloud_attempts >= max_attempts {
                continue;
            }
            cloud_attempts += 1;
        }

        let keys = if cand.is_local_fallback {
            vec!["ollama".to_string()]
        } else {
            cand.provider.api_keys()
        };
        if keys.is_empty() {
            continue;
        }

        let max_key_tries = keys.len().min(3);
        let mut succeeded_resp: Option<(ChatCompletionResponse, u64, u64, u32, f64, f64)> = None;

        for _ in 0..max_key_tries {
            let key_idx = if cand.is_local_fallback {
                0
            } else {
                let mut tel = state.telemetry.write().await;
                match tel.pick_key_with_affinity(
                    &cand.provider.id,
                    keys.len(),
                    hints.session_id.as_deref(),
                ) {
                    Some(i) => i,
                    None => {
                        skipped_providers.insert(cand.provider.id.clone());
                        break;
                    }
                }
            };

            let mut single_key_provider = cand.provider.clone();
            single_key_provider.api_key = keys[key_idx].clone();

            let mut effective_req: Option<ChatCompletionRequest> = None;
            if cand.provider.id == "ollama"
                && !cand.model.capabilities.iter().any(|c| c == "tools")
                && req.tools.is_some()
            {
                let mut stripped = req.clone();
                stripped.tools = None;
                stripped.tool_choice = None;
                effective_req = Some(stripped);
            } else if cand.provider.total_token_budget.is_some() {
                let mut shaped = req.clone();
                let (c_msgs, c_tools, _) = compact_messages_and_tools(
                    &shaped.messages,
                    shaped.tools.as_ref(),
                    16_000,
                    1_500,
                );
                shaped.messages = c_msgs;
                if c_tools.is_some() {
                    shaped.tools = c_tools;
                }
                let tier_cap = match cand.model.tier {
                    ModelTier::Fast => 512,
                    ModelTier::Balanced => 896,
                    ModelTier::Heavy => 1400,
                };
                shaped.max_tokens = Some(shaped.max_tokens.map_or(tier_cap, |m| m.min(tier_cap)));
                effective_req = Some(shaped);
            }
            let req_ref = effective_req.as_ref().unwrap_or(req);

            let max_transient = cfg.routing.max_transient_retries.min(2);
            let mut retry_num = 0usize;

            loop {
                state.telemetry.write().await.inc_in_flight(&cand.provider.id);
                let attempt_started = Instant::now();
                let exec_res = execute_completion(
                    &state.http,
                    &single_key_provider,
                    &cand.model.id,
                    req_ref,
                    cfg.routing.request_timeout_ms,
                )
                .await;
                state.telemetry.write().await.dec_in_flight(&cand.provider.id);

                match exec_res {
                    Ok((resp, ttft_ms)) => {
                        let attempt_ms = attempt_started.elapsed().as_millis() as u64;
                        let tokens = if resp.usage.total_tokens > 0 {
                            resp.usage.total_tokens
                        } else {
                            estimate_tokens(req_ref, &resp)
                        };
                        let comp_tokens = if resp.usage.completion_tokens > 0 {
                            resp.usage.completion_tokens
                        } else {
                            tokens / 3
                        };
                        let (tps, est_cost) = state.telemetry.write().await.record_success(
                            &cand.provider.id,
                            &cand.model.id,
                            key_idx,
                            Some(channel_name),
                            attempt_ms,
                            ttft_ms,
                            comp_tokens,
                            tokens,
                            cand.model.cost_per_1m_tokens,
                            cfg.routing.ema_alpha,
                        );
                        succeeded_resp = Some((resp, attempt_ms, ttft_ms, tokens, tps, est_cost));
                        break;
                    }
                    Err(err) => {
                        let attempt_ms = attempt_started.elapsed().as_millis() as u64;
                        let (status, retry_after, err_msg) = match &err {
                            RouterError::ProviderFailure {
                                status,
                                retry_after_secs,
                                message,
                                ..
                            } => (Some(*status), *retry_after_secs, message.clone()),
                            other => (None, None, other.to_string()),
                        };

                        // Bounded jittered exponential backoff for transient 502/503/504
                        if matches!(status, Some(502 | 503 | 504)) && retry_num < max_transient {
                            retry_num += 1;
                            let jitter: u64 = rand::thread_rng().gen_range(20..120);
                            let wait_ms = cfg.routing.retry_backoff_ms * (retry_num as u64) + jitter;
                            tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                            continue;
                        }

                        let scope = state.telemetry.write().await.record_failure_layered(
                            &cand.provider.id,
                            &cand.model.id,
                            key_idx,
                            keys.len(),
                            status,
                            retry_after,
                            &err_msg,
                            &cfg.circuit_breaker,
                        );

                        failover_attempts.push(FailoverAttempt {
                            provider: cand.provider.id.clone(),
                            model: cand.model.id.clone(),
                            status,
                            error: err_msg,
                            latency_ms: attempt_ms,
                            resilience_scope: Some(scope.to_string()),
                        });
                        last_err = Some(err);

                        if scope == "model_lockout" {
                            skipped_models.insert(full_id.clone());
                        } else if scope != "key_cooldown" {
                            skipped_providers.insert(cand.provider.id.clone());
                        }
                        break;
                    }
                }
            }

            if succeeded_resp.is_some() {
                break;
            }
            // Only continue key loop if last failure was key_cooldown
            if skipped_models.contains(&full_id) || skipped_providers.contains(&cand.provider.id) {
                break;
            }
        }

        if let Some((mut resp, _attempt_ms, ttft_ms, tokens, tps, est_cost)) = succeeded_resp {
            let total_ms = started.elapsed().as_millis() as u64;
            let reason = build_route_reason(&cand, &classification, &failover_attempts, combo_filter);
            let meta = RouteDecisionMetadata {
                selected_provider: cand.provider.id.clone(),
                selected_model: cand.model.id.clone(),
                strategy: strategy.clone(),
                task_type: classification.task_type.clone(),
                complexity: classification.complexity.clone(),
                recommended_tier: classification.recommended_tier.clone(),
                classifier_source: classification.source.clone(),
                classifier_latency_ms: classification.latency_ms,
                route_reason: reason.clone(),
                failover_attempts: failover_attempts.clone(),
                cache_hit: false,
                semantic_cache_hit: false,
                total_latency_ms: total_ms,
                ttft_ms,
                tokens_per_sec: (tps * 10.0).round() / 10.0,
                estimated_cost_usd: (est_cost * 1_000_000.0).round() / 1_000_000.0,
                compaction_saved_chars,
                compression_saved_chars,
                pii_redactions,
                injection_warnings,
                combo_name: combo_filter.map(|c| c.name.clone()),
            };

            resp.model = format!("{}/{}", cand.provider.id, cand.model.id);
            resp.creamy_route = Some(meta.clone());

            if cache_eligible {
                state.response_cache.write().await.insert(
                    cache_key,
                    resp.clone(),
                    prompt_sig.clone(),
                    req.model.trim().to_string(),
                    has_tools,
                );
            }

            let resp_preview: String = resp
                .choices
                .first()
                .map(|c| c.message.text_content())
                .unwrap_or_default()
                .chars()
                .take(180)
                .collect();

            state.telemetry.write().await.push_log(RequestLogEntry {
                id: uuid::Uuid::new_v4().to_string(),
                timestamp: Utc::now(),
                kind: request_kind.to_string(),
                requested_model: req.model.clone(),
                selected_provider: cand.provider.id.clone(),
                selected_model: cand.model.id.clone(),
                strategy: strategy_str.to_string(),
                task_type: classification.task_type.clone(),
                classifier_source: classification.source.clone(),
                latency_ms: total_ms,
                ttft_ms,
                tokens_per_sec: (tps * 10.0).round() / 10.0,
                tokens,
                estimated_cost_usd: meta.estimated_cost_usd,
                cache_hit: false,
                semantic_cache_hit: false,
                failover_count: failover_attempts.len(),
                status: if failover_attempts.is_empty() {
                    "ok".to_string()
                } else {
                    "failover_ok".to_string()
                },
                route_reason: reason,
                request_preview: req_preview,
                response_preview: resp_preview,
            });

            return Ok(resp);
        }
    }

    let err = last_err.unwrap_or_else(|| {
        RouterError::NoProviderAvailable("All candidate attempts failed".to_string())
    });

    state.telemetry.write().await.push_log(RequestLogEntry {
        id: uuid::Uuid::new_v4().to_string(),
        timestamp: Utc::now(),
        kind: request_kind.to_string(),
        requested_model: req.model.clone(),
        selected_provider: "none".to_string(),
        selected_model: "none".to_string(),
        strategy: strategy_str.to_string(),
        task_type: classification.task_type,
        classifier_source: classification.source,
        latency_ms: started.elapsed().as_millis() as u64,
        ttft_ms: 0,
        tokens_per_sec: 0.0,
        tokens: 0,
        estimated_cost_usd: 0.0,
        cache_hit: false,
        semantic_cache_hit: false,
        failover_count: failover_attempts.len(),
        status: "failed".to_string(),
        route_reason: err.to_string(),
        request_preview: req_preview,
        response_preview: String::new(),
    });

    Err(err)
}

#[allow(clippy::too_many_arguments)]
async fn execute_combo(
    state: &Arc<AppState>,
    cfg: &AppConfig,
    req: &ChatCompletionRequest,
    combo: &ComboDefinition,
    request_kind: &str,
    compaction_saved_chars: usize,
    compression_saved_chars: usize,
    pii_redactions: usize,
    injection_warnings: Vec<String>,
    started: Instant,
) -> Result<ChatCompletionResponse, RouterError> {
    if combo.steps.is_empty() {
        return Err(RouterError::Validation(format!(
            "Combo '{}' has no target steps",
            combo.name
        )));
    }

    match combo.strategy {
        RoutingStrategy::Fusion => {
            let targets: Vec<String> = combo.steps.iter().map(|s| s.target.clone()).collect();
            execute_fusion_panel(
                state,
                cfg,
                req,
                &targets,
                combo.judge_model.as_deref(),
                combo.min_panel.unwrap_or(2),
                combo.straggler_grace_ms.unwrap_or(6000),
                Some(&combo.name),
                request_kind,
                compaction_saved_chars,
                compression_saved_chars,
                pii_redactions,
                injection_warnings,
                started,
            )
            .await
        }
        RoutingStrategy::Pipeline => {
            execute_sequential_pipeline(
                state,
                req,
                combo,
                request_kind,
                compaction_saved_chars,
                compression_saved_chars,
                pii_redactions,
                injection_warnings,
                started,
            )
            .await
        }
        _ => {
            let hints = req.routing.clone().unwrap_or_default();
            let strategy = hints
                .strategy
                .clone()
                .unwrap_or_else(|| combo.strategy.clone());
            execute_standard_route(
                state,
                cfg,
                req,
                None,
                &strategy,
                &hints,
                Some(combo),
                request_kind,
                compaction_saved_chars,
                compression_saved_chars,
                pii_redactions,
                injection_warnings,
                started,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_chaos_fusion(
    state: &Arc<AppState>,
    cfg: &AppConfig,
    req: &ChatCompletionRequest,
    request_kind: &str,
    compaction_saved_chars: usize,
    compression_saved_chars: usize,
    pii_redactions: usize,
    injection_warnings: Vec<String>,
    started: Instant,
) -> Result<ChatCompletionResponse, RouterError> {
    let mut targets = Vec::new();
    let mut tel = state.telemetry.write().await;
    for prov in &cfg.providers {
        if !prov.is_configured() {
            continue;
        }
        if !tel.ensure_provider(&prov.id).is_available() {
            continue;
        }
        if let Some(m) = prov
            .models
            .iter()
            .find(|m| !tel.is_model_locked(&prov.id, &m.id))
        {
            targets.push(format!("{}/{}", prov.id, m.id));
        }
        if targets.len() >= 5 {
            break;
        }
    }
    drop(tel);

    if targets.is_empty() {
        return Err(RouterError::NoProviderAvailable(
            "No healthy providers available for Fusion/Chaos panel".to_string(),
        ));
    }

    execute_fusion_panel(
        state,
        cfg,
        req,
        &targets,
        None,
        2,
        6000,
        Some("auto/chaos"),
        request_kind,
        compaction_saved_chars,
        compression_saved_chars,
        pii_redactions,
        injection_warnings,
        started,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn execute_fusion_panel(
    state: &Arc<AppState>,
    cfg: &AppConfig,
    req: &ChatCompletionRequest,
    targets: &[String],
    judge_model: Option<&str>,
    _min_panel: usize,
    straggler_grace_ms: u64,
    combo_name: Option<&str>,
    request_kind: &str,
    compaction_saved_chars: usize,
    compression_saved_chars: usize,
    pii_redactions: usize,
    injection_warnings: Vec<String>,
    started: Instant,
) -> Result<ChatCompletionResponse, RouterError> {
    let futs = targets.iter().take(5).map(|target| {
        let state = Arc::clone(state);
        let mut sub_req = req.clone();
        sub_req.model = target.clone();
        sub_req.stream = Some(false);
        sub_req.tools = None;
        sub_req.tool_choice = None;
        let mut hints = sub_req.routing.unwrap_or_default();
        hints.bypass_cache = true;
        hints.allow_local_fallback = Some(false);
        hints.strategy = Some(RoutingStrategy::Smart);
        sub_req.routing = Some(hints);
        let t_name = target.clone();

        async move {
            let res = tokio::time::timeout(
                Duration::from_millis(straggler_grace_ms.max(8_000) + 12_000),
                route_completion_inner(&state, &sub_req, "fusion_panel"),
            )
            .await;
            (t_name, res)
        }
    });

    let results = join_all(futs).await;
    let mut answers: Vec<(String, ChatCompletionResponse)> = Vec::new();
    let mut total_tokens = 0u32;

    for (target, res) in results {
        if let Ok(Ok(resp)) = res {
            let text = resp
                .choices
                .first()
                .map(|c| c.message.text_content())
                .unwrap_or_default();
            if !text.trim().is_empty() {
                total_tokens += resp.usage.total_tokens;
                answers.push((target, resp));
            }
        }
    }

    if answers.is_empty() {
        return Err(RouterError::NoProviderAvailable(
            "All Fusion panel models failed".to_string(),
        ));
    }

    if answers.len() == 1 {
        let (_t, mut single) = answers.remove(0);
        if let Some(m) = single.creamy_route.as_mut() {
            m.strategy = RoutingStrategy::Fusion;
            m.combo_name = combo_name.map(str::to_string);
            m.route_reason = format!("Fusion degraded to single survivor ({})", single.model);
        }
        return Ok(single);
    }

    let texts: Vec<String> = answers
        .iter()
        .map(|(_, r)| {
            r.choices
                .first()
                .map(|c| c.message.text_content())
                .unwrap_or_default()
        })
        .collect();
    let judge_prompt = build_fusion_judge_prompt(&texts);

    let mut judge_msgs = req.messages.clone();
    judge_msgs.push(ChatMessage {
        role: "user".to_string(),
        content: Some(Value::String(judge_prompt)),
        name: None,
        tool_calls: None,
        tool_call_id: None,
    });

    let judge_target = judge_model
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("auto/reasoning")
        .to_string();

    let judge_req = ChatCompletionRequest {
        model: judge_target,
        messages: judge_msgs,
        temperature: Some(0.2),
        max_tokens: req.max_tokens,
        top_p: req.top_p,
        stream: Some(false),
        tools: None,
        tool_choice: None,
        stop: None,
        routing: Some(RoutingHints {
            strategy: Some(RoutingStrategy::Smart),
            bypass_cache: true,
            allow_local_fallback: Some(true),
            use_ollama_router: Some(false),
            ..Default::default()
        }),
    };

    let mut final_resp = route_completion_inner(state, &judge_req, "fusion_judge").await?;
    total_tokens += final_resp.usage.total_tokens;
    final_resp.usage.total_tokens = total_tokens;

    let panel_names: Vec<String> = answers.iter().map(|(t, _)| t.clone()).collect();
    let total_ms = started.elapsed().as_millis() as u64;
    let judge_model_used = final_resp.model.clone();

    if let Some(m) = final_resp.creamy_route.as_mut() {
        m.strategy = RoutingStrategy::Fusion;
        m.combo_name = combo_name.map(str::to_string);
        m.compaction_saved_chars = compaction_saved_chars;
        m.compression_saved_chars = compression_saved_chars;
        m.pii_redactions = pii_redactions;
        m.injection_warnings = injection_warnings;
        m.total_latency_ms = total_ms;
        m.route_reason = format!(
            "Fusion ({} panel sources: {}) synthesized by judge {}",
            panel_names.len(),
            panel_names.join(", "),
            judge_model_used
        );
    }

    let _ = cfg;
    state.telemetry.write().await.push_log(RequestLogEntry {
        id: uuid::Uuid::new_v4().to_string(),
        timestamp: Utc::now(),
        kind: request_kind.to_string(),
        requested_model: req.model.clone(),
        selected_provider: "fusion".to_string(),
        selected_model: judge_model_used,
        strategy: "fusion".to_string(),
        task_type: "fusion_panel".to_string(),
        classifier_source: "fusion".to_string(),
        latency_ms: total_ms,
        ttft_ms: 0,
        tokens_per_sec: 0.0,
        tokens: total_tokens,
        estimated_cost_usd: 0.0,
        cache_hit: false,
        semantic_cache_hit: false,
        failover_count: 0,
        status: "ok".to_string(),
        route_reason: format!("Synthesized {} panel responses", panel_names.len()),
        request_preview: String::new(),
        response_preview: String::new(),
    });

    Ok(final_resp)
}

#[allow(clippy::too_many_arguments)]
async fn execute_sequential_pipeline(
    state: &Arc<AppState>,
    req: &ChatCompletionRequest,
    combo: &ComboDefinition,
    request_kind: &str,
    compaction_saved_chars: usize,
    compression_saved_chars: usize,
    pii_redactions: usize,
    injection_warnings: Vec<String>,
    started: Instant,
) -> Result<ChatCompletionResponse, RouterError> {
    let mut total_tokens = 0u32;
    let mut prev_output = String::new();
    let mut last_resp: Option<ChatCompletionResponse> = None;
    let total_steps = combo.steps.len();

    for (idx, step) in combo.steps.iter().enumerate() {
        let is_first = idx == 0;
        let is_last = idx + 1 == total_steps;

        let mut step_msgs = if is_first {
            let mut m = req.messages.clone();
            if let Some(p) = step.prompt.as_deref().filter(|s| !s.trim().is_empty()) {
                m.insert(
                    0,
                    ChatMessage {
                        role: "system".to_string(),
                        content: Some(Value::String(p.trim().to_string())),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    },
                );
            }
            m
        } else {
            let mut m = Vec::new();
            if let Some(p) = step.prompt.as_deref().filter(|s| !s.trim().is_empty()) {
                m.push(ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(p.trim().to_string())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
            m.push(ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String(prev_output.clone())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
            m
        };

        let step_req = ChatCompletionRequest {
            model: step.target.clone(),
            messages: std::mem::take(&mut step_msgs),
            temperature: req.temperature,
            max_tokens: req.max_tokens,
            top_p: req.top_p,
            stream: Some(false),
            tools: if is_last { req.tools.clone() } else { None },
            tool_choice: if is_last { req.tool_choice.clone() } else { None },
            stop: req.stop.clone(),
            routing: Some(RoutingHints {
                strategy: Some(RoutingStrategy::Smart),
                bypass_cache: true,
                allow_local_fallback: Some(true),
                use_ollama_router: Some(false),
                ..Default::default()
            }),
        };

        let resp = route_completion_inner(state, &step_req, "pipeline_step").await?;
        total_tokens += resp.usage.total_tokens;
        prev_output = resp
            .choices
            .first()
            .map(|c| c.message.text_content())
            .unwrap_or_default();

        if !is_last && prev_output.trim().is_empty() {
            return Err(RouterError::Internal(format!(
                "Pipeline '{}' step {} ({}) returned empty output",
                combo.name,
                idx + 1,
                step.target
            )));
        }
        last_resp = Some(resp);
    }

    let mut final_resp = last_resp
        .ok_or_else(|| RouterError::Internal("Pipeline produced no response".to_string()))?;
    final_resp.usage.total_tokens = total_tokens;
    let total_ms = started.elapsed().as_millis() as u64;

    if let Some(m) = final_resp.creamy_route.as_mut() {
        m.strategy = RoutingStrategy::Pipeline;
        m.combo_name = Some(combo.name.clone());
        m.compaction_saved_chars = compaction_saved_chars;
        m.compression_saved_chars = compression_saved_chars;
        m.pii_redactions = pii_redactions;
        m.injection_warnings = injection_warnings;
        m.total_latency_ms = total_ms;
        m.route_reason = format!(
            "Sequential pipeline '{}' ({} steps) finished on {}",
            combo.name, total_steps, final_resp.model
        );
    }

    state.telemetry.write().await.push_log(RequestLogEntry {
        id: uuid::Uuid::new_v4().to_string(),
        timestamp: Utc::now(),
        kind: request_kind.to_string(),
        requested_model: req.model.clone(),
        selected_provider: "pipeline".to_string(),
        selected_model: final_resp.model.clone(),
        strategy: "pipeline".to_string(),
        task_type: "pipeline".to_string(),
        classifier_source: "pipeline".to_string(),
        latency_ms: total_ms,
        ttft_ms: 0,
        tokens_per_sec: 0.0,
        tokens: total_tokens,
        estimated_cost_usd: 0.0,
        cache_hit: false,
        semantic_cache_hit: false,
        failover_count: 0,
        status: "ok".to_string(),
        route_reason: format!("Pipeline '{}' ({} steps)", combo.name, total_steps),
        request_preview: String::new(),
        response_preview: String::new(),
    });

    Ok(final_resp)
}

async fn route_completion_inner(
    state: &Arc<AppState>,
    req: &ChatCompletionRequest,
    request_kind: &str,
) -> Result<ChatCompletionResponse, RouterError> {
    let started = Instant::now();
    let cfg = state.config.read().await.clone();
    let hints = req.routing.clone().unwrap_or_default();
    let auto_spec = parse_auto_route(&req.model);
    let strategy = hints
        .strategy
        .clone()
        .or_else(|| auto_spec.as_ref().and_then(|s| s.strategy_override.clone()))
        .unwrap_or_else(|| cfg.routing.default_strategy.clone());

    execute_standard_route(
        state,
        &cfg,
        req,
        auto_spec.as_ref(),
        &strategy,
        &hints,
        None,
        request_kind,
        0,
        0,
        0,
        vec![],
        started,
    )
    .await
}

async fn classify_with_cache(
    state: &Arc<AppState>,
    cfg: &AppConfig,
    req: &ChatCompletionRequest,
    auto_spec: Option<&AutoRouteSpec>,
    has_tools: bool,
    use_ollama: bool,
) -> RouterClassification {
    if let Some(spec) = auto_spec {
        if spec.category.is_some() || spec.tier_pref.is_some() {
            return RouterClassification {
                task_type: spec
                    .category
                    .clone()
                    .unwrap_or_else(|| "fast_chat".to_string()),
                complexity: match spec.tier_pref {
                    Some(ModelTier::Fast) => "low",
                    Some(ModelTier::Heavy) => "high",
                    _ => "medium",
                }
                .to_string(),
                recommended_tier: spec.tier_pref.clone().unwrap_or(ModelTier::Balanced),
                needs_tools: has_tools,
                reason: format!("Auto-prefix '{}'", spec.channel),
                source: "auto_prefix".to_string(),
                latency_ms: 0,
            };
        }
    }

    let prompt_text = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.text_content())
        .unwrap_or_default();

    let target = req.model.trim().to_lowercase();
    if target != "auto" && target.contains('/') {
        return heuristic_classify(&prompt_text, req.messages.len(), has_tools, "explicit_model");
    }

    let ckey = classification_cache_key(&prompt_text, has_tools);
    {
        let mut ccache = state.class_cache.write().await;
        if let Some(hit) = ccache.get(&ckey) {
            return hit;
        }
    }

    let result = classify_request(
        &state.http,
        &cfg.ollama_manager,
        &req.messages,
        has_tools,
        use_ollama,
    )
    .await;

    if !use_ollama || result.source != "heuristic_fallback" {
        state.class_cache.write().await.insert(ckey, result.clone());
    }
    result
}

#[allow(clippy::too_many_arguments)]
async fn build_ranked_candidates(
    state: &Arc<AppState>,
    cfg: &AppConfig,
    req: &ChatCompletionRequest,
    auto_spec: Option<&AutoRouteSpec>,
    classification: &RouterClassification,
    strategy: &RoutingStrategy,
    hints: &RoutingHints,
    combo_filter: Option<&ComboDefinition>,
    channel_name: &str,
) -> Vec<Candidate> {
    let requested = req.model.trim();
    let requested_lower = requested.to_lowercase();
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());

    if requested_lower == "local" || requested_lower.starts_with("ollama/") {
        let model_id = if let Some(rest) = requested.strip_prefix("ollama/") {
            rest.to_string()
        } else {
            cfg.ollama_manager.fallback_model.clone()
        };
        if let Some(local) = make_ollama_candidate(&cfg.ollama_manager, &model_id, 1000.0) {
            return vec![local];
        }
        return vec![];
    }

    let explicit_pair: Option<(&str, &str)> = requested.split_once('/').and_then(|(p, m)| {
        let known = cfg.providers.iter().any(|prov| prov.id == p);
        if known {
            Some((p, m))
        } else {
            None
        }
    });

    let combo_order: Option<HashMap<String, (usize, f64)>> = combo_filter.map(|c| {
        c.steps
            .iter()
            .enumerate()
            .map(|(i, s)| (s.target.clone(), (i, s.weight.unwrap_or(1.0))))
            .collect()
    });

    let mut tel = state.telemetry.write().await;
    let rr_cursor = tel.round_robin_cursor;
    if matches!(strategy, RoutingStrategy::RoundRobin) {
        tel.round_robin_cursor = tel.round_robin_cursor.wrapping_add(1);
    }
    let lkgp_target = tel.lkgp_by_channel.get(channel_name).cloned();
    let strict_seen = tel
        .strict_random_seen
        .get(channel_name)
        .cloned()
        .unwrap_or_default();

    let mut candidates = Vec::new();
    let provider_count = cfg.providers.len().max(1);
    let free_only = auto_spec.is_some_and(|s| s.free_only);
    let mut rng = rand::thread_rng();

    for (idx, prov) in cfg.providers.iter().enumerate() {
        if !prov.is_configured() {
            continue;
        }
        if hints.exclude_providers.iter().any(|ex| ex == &prov.id) {
            continue;
        }

        let keys_len = prov.api_keys().len();
        if tel.pick_available_key_index(&prov.id, keys_len).is_none() {
            continue;
        }

        let budget_ratio = tel.budget_ratio(&prov.id, prov.total_token_budget);
        let explicitly_targeting_prov = explicit_pair.is_some_and(|(ep, _)| ep == prov.id);
        if !explicitly_targeting_prov && prov.total_token_budget.is_some() && budget_ratio >= 1.0 {
            continue;
        }

        let stats = tel.ensure_provider(&prov.id);
        if !stats.is_available() {
            continue;
        }
        let in_flight = stats.in_flight;
        let (rpm, tpm) = stats.current_rpm_tpm();
        if prov.rpm_limit > 0 && rpm >= prov.rpm_limit {
            continue;
        }
        if prov.tpm_limit > 0 && tpm >= prov.tpm_limit {
            continue;
        }

        let ema_provider = stats.ema_latency_ms;
        let ema_ttft = stats.ema_ttft_ms;
        let success_rate = stats.success_rate();
        let rpm_headroom = if prov.rpm_limit > 0 {
            1.0 - (rpm as f64 / prov.rpm_limit as f64)
        } else {
            1.0
        };

        let models_to_consider: Vec<ModelSpec> = if let Some((exp_p, exp_m)) = explicit_pair {
            if exp_p == prov.id {
                if let Some(found) = prov.models.iter().find(|m| m.id == exp_m) {
                    vec![found.clone()]
                } else {
                    vec![ModelSpec {
                        id: exp_m.to_string(),
                        tier: ModelTier::Balanced,
                        capabilities: vec!["chat".to_string(), "tools".to_string()],
                        context_window: 32768,
                        cost_per_1m_tokens: 0.5,
                    }]
                }
            } else {
                prov.models.clone()
            }
        } else {
            prov.models.clone()
        };

        for model in models_to_consider {
            if free_only && model.cost_per_1m_tokens > 0.0 {
                continue;
            }
            if tel.is_model_locked(&prov.id, &model.id) {
                continue;
            }

            let model_key = format!("{}/{}", prov.id, model.id);
            let mut combo_weight = 1.0;
            let mut combo_pos = 999usize;
            if let Some(order_map) = &combo_order {
                if let Some(&(pos, w)) = order_map.get(&model_key) {
                    combo_pos = pos;
                    combo_weight = w.max(0.01);
                } else {
                    continue;
                }
            }

            let ema_ms = *tel.model_ema_ms.get(&model_key).unwrap_or(&ema_provider);
            let req_count = tel.model_requests(&prov.id, &model.id);

            let mut score = 0.0;

            if let Some((exp_p, exp_m)) = explicit_pair {
                if exp_p == prov.id && exp_m == model.id {
                    score += 1000.0;
                }
            }

            if hints.prefer_providers.iter().any(|p| p == &prov.id) {
                score += 60.0;
            }

            let is_lkgp = lkgp_target.as_deref() == Some(model_key.as_str());
            let tier_score = tier_alignment_score(&model.tier, &classification.recommended_tier);
            let task_match = if model
                .capabilities
                .iter()
                .any(|c| c == &classification.task_type)
            {
                28.0
            } else {
                0.0
            };
            let tools_match = if has_tools {
                if model.capabilities.iter().any(|c| c == "tools") {
                    25.0
                } else {
                    -30.0
                }
            } else {
                0.0
            };

            let latency_score = 45.0 * (400.0 / (ema_ms + 200.0));
            let ttft_score = 25.0 * (250.0 / (ema_ttft + 150.0));
            let cost_penalty = model.cost_per_1m_tokens * 35.0;
            let budget_penalty = if budget_ratio >= 0.50 {
                budget_ratio * 65.0
            } else {
                0.0
            };

            match strategy {
                RoutingStrategy::Smart => {
                    let lkgp_bonus = if is_lkgp { 14.0 } else { 0.0 };
                    score += tier_score
                        + task_match
                        + tools_match
                        + (prov.priority as f64) * 0.55
                        + latency_score
                        + success_rate * 25.0
                        + rpm_headroom * 10.0
                        + lkgp_bonus
                        - cost_penalty
                        - budget_penalty;
                }
                RoutingStrategy::Lkgp => {
                    let lkgp_bonus = if is_lkgp { 250.0 } else { 0.0 };
                    score += lkgp_bonus
                        + tier_score
                        + task_match
                        + tools_match
                        + latency_score
                        + success_rate * 25.0;
                }
                RoutingStrategy::FillFirst => {
                    if combo_order.is_some() {
                        score += 500.0 - (combo_pos as f64) * 20.0;
                    } else {
                        score += (prov.priority as f64) * 3.0 + tier_score;
                    }
                }
                RoutingStrategy::Weighted => {
                    let w = if combo_order.is_some() {
                        combo_weight
                    } else {
                        (prov.priority.max(1) as f64) / 50.0
                    };
                    score += rng.gen_range(0.0..100.0) * w + tools_match + success_rate * 15.0;
                }
                RoutingStrategy::StrictRandom => {
                    let unseen_bonus = if strict_seen.contains(&model_key) {
                        0.0
                    } else {
                        500.0
                    };
                    score += unseen_bonus + rng.gen_range(0.0..200.0) + tools_match;
                }
                RoutingStrategy::LeastConnections => {
                    score += (300.0 / ((in_flight as f64) + 1.0))
                        + tier_score * 0.5
                        + tools_match
                        + success_rate * 20.0;
                }
                RoutingStrategy::LeastUsed => {
                    score += (200.0 / ((req_count as f64) + 1.0)) + tier_score * 0.5 + tools_match;
                }
                RoutingStrategy::ExpiryFirst => {
                    let expiry_bonus = match prov.quota_reset_secs {
                        Some(secs) if secs > 0 => 400.0 / ((secs as f64 / 3600.0) + 1.0),
                        _ => 0.0,
                    };
                    score += expiry_bonus + tier_score * 0.5 + tools_match + success_rate * 20.0;
                }
                RoutingStrategy::ContextOptimized => {
                    score += (model.context_window as f64 / 10_000.0)
                        + tools_match
                        + success_rate * 20.0;
                }
                RoutingStrategy::P2c => {
                    let jitter = rng.gen_range(0.0..20.0);
                    score += latency_score * 1.6 + success_rate * 40.0 + tools_match + jitter;
                }
                RoutingStrategy::Random => {
                    score += rng.gen_range(0.0..500.0) + tools_match;
                }
                RoutingStrategy::Fastest => {
                    let fast_bonus = if model.tier == ModelTier::Fast {
                        25.0
                    } else {
                        0.0
                    };
                    score += latency_score * 2.0
                        + ttft_score * 1.5
                        + fast_bonus
                        + tools_match
                        + success_rate * 15.0;
                }
                RoutingStrategy::Resilient => {
                    score += success_rate * 70.0
                        + rpm_headroom * 35.0
                        + tier_score * 0.5
                        + tools_match
                        + (prov.priority as f64) * 0.3;
                }
                RoutingStrategy::CostSaver => {
                    score += (10.0 / (model.cost_per_1m_tokens + 0.05))
                        + tier_score * 0.5
                        + tools_match
                        + success_rate * 20.0;
                }
                RoutingStrategy::RoundRobin => {
                    let rotated =
                        (idx + provider_count - (rr_cursor % provider_count)) % provider_count;
                    let rr_bonus = ((provider_count - rotated) as f64) * 30.0;
                    score += rr_bonus + tier_score * 0.6 + tools_match + success_rate * 15.0;
                }
                RoutingStrategy::Fusion | RoutingStrategy::Pipeline | RoutingStrategy::AgenticPipeline => {
                    score += tier_score + task_match + tools_match + latency_score;
                }
            }

            candidates.push(Candidate {
                provider: prov.clone(),
                model,
                score,
                is_local_fallback: false,
            });
        }
    }

    // Reset strict-random deck if every healthy candidate has been dealt once
    if matches!(strategy, RoutingStrategy::StrictRandom) && !candidates.is_empty() {
        let all_seen = candidates
            .iter()
            .all(|c| strict_seen.contains(&format!("{}/{}", c.provider.id, c.model.id)));
        if all_seen {
            tel.strict_random_seen.remove(channel_name);
        }
    }

    drop(tel);

    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let allow_local = hints
        .allow_local_fallback
        .unwrap_or(cfg.ollama_manager.allow_local_fallback);
    if allow_local && cfg.ollama_manager.enabled && combo_filter.is_none() {
        if let Some(local) = make_ollama_candidate(
            &cfg.ollama_manager,
            &cfg.ollama_manager.fallback_model,
            -100.0,
        ) {
            candidates.push(local);
        }
    }

    candidates
}

pub async fn preview_candidates(state: &Arc<AppState>, channel: &str) -> Vec<CandidatePreview> {
    let cfg = state.config.read().await.clone();
    let spec = parse_auto_route(&format!("auto/{channel}")).or_else(|| parse_auto_route("auto"));
    let strategy = spec
        .as_ref()
        .and_then(|s| s.strategy_override.clone())
        .unwrap_or_else(|| cfg.routing.default_strategy.clone());

    let dummy_req = ChatCompletionRequest {
        model: if channel == "auto" {
            "auto".to_string()
        } else {
            format!("auto/{channel}")
        },
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String("preview".to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }],
        temperature: None,
        max_tokens: None,
        top_p: None,
        stream: None,
        tools: None,
        tool_choice: None,
        stop: None,
        routing: None,
    };

    let classification = RouterClassification {
        task_type: spec
            .as_ref()
            .and_then(|s| s.category.clone())
            .unwrap_or_else(|| "fast_chat".to_string()),
        complexity: "medium".to_string(),
        recommended_tier: spec
            .as_ref()
            .and_then(|s| s.tier_pref.clone())
            .unwrap_or(ModelTier::Balanced),
        needs_tools: false,
        reason: "Candidate preview".to_string(),
        source: "preview".to_string(),
        latency_ms: 0,
    };

    let ranked = build_ranked_candidates(
        state,
        &cfg,
        &dummy_req,
        spec.as_ref(),
        &classification,
        &strategy,
        &RoutingHints::default(),
        None,
        channel,
    )
    .await;

    let ranked_scores: HashMap<String, f64> = ranked
        .iter()
        .filter(|c| !c.is_local_fallback)
        .map(|c| (format!("{}/{}", c.provider.id, c.model.id), c.score))
        .collect();

    let mut tel = state.telemetry.write().await;
    let mut out = Vec::new();
    for prov in &cfg.providers {
        let keys_len = prov.api_keys().len();
        let budget_ratio = tel.budget_ratio(&prov.id, prov.total_token_budget);
        let prov_avail = tel.ensure_provider(&prov.id).is_available();
        let key_ok = tel.pick_available_key_index(&prov.id, keys_len).is_some();
        let ema_p = tel.ensure_provider(&prov.id).ema_latency_ms;

        for m in &prov.models {
            let full = format!("{}/{}", prov.id, m.id);
            let locked = tel.is_model_locked(&prov.id, &m.id);
            let ema_ms = *tel.model_ema_ms.get(&full).unwrap_or(&ema_p);
            let (eligible, reason) = if !prov.is_configured() {
                (false, "unconfigured".to_string())
            } else if prov.total_token_budget.is_some() && budget_ratio >= 1.0 {
                (false, "budget_exhausted".to_string())
            } else if !prov_avail {
                (false, "circuit_open".to_string())
            } else if !key_ok {
                (false, "all_keys_cooling".to_string())
            } else if locked {
                (false, "model_locked".to_string())
            } else if !ranked_scores.contains_key(&full) {
                (false, "filtered_by_channel".to_string())
            } else {
                (true, "ready".to_string())
            };

            out.push(CandidatePreview {
                provider_id: prov.id.clone(),
                provider_name: prov.name.clone(),
                model_id: m.id.clone(),
                tier: m.tier.clone(),
                score: ((*ranked_scores.get(&full).unwrap_or(&0.0)) * 10.0).round() / 10.0,
                eligible,
                reason,
                ema_latency_ms: (ema_ms * 10.0).round() / 10.0,
                cost_per_1m_tokens: m.cost_per_1m_tokens,
                context_window: m.context_window,
            });
        }
    }

    out.sort_by(|a, b| {
        b.eligible
            .cmp(&a.eligible)
            .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
    });
    out
}

fn make_ollama_candidate(
    ollama: &crate::config::OllamaManagerConfig,
    model_id: &str,
    score: f64,
) -> Option<Candidate> {
    if ollama.base_url.trim().is_empty() || model_id.trim().is_empty() {
        return None;
    }
    let base = ollama.base_url.trim_end_matches('/');
    Some(Candidate {
        provider: ProviderConfig {
            id: "ollama".to_string(),
            name: "Ollama Local".to_string(),
            kind: ProviderKind::OpenaiCompatible,
            base_url: format!("{base}/v1"),
            api_key_env: String::new(),
            base_url_env: String::new(),
            api_key: "ollama".to_string(),
            enabled: ollama.enabled,
            priority: 40,
            rpm_limit: 120,
            tpm_limit: 500000,
            total_token_budget: None,
            quota_reset_secs: None,
            custom_headers: HashMap::new(),
            models: vec![],
        },
        model: ModelSpec {
            id: model_id.to_string(),
            tier: ModelTier::Fast,
            capabilities: vec!["chat".to_string(), "fast".to_string()],
            context_window: 32768,
            cost_per_1m_tokens: 0.0,
        },
        score,
        is_local_fallback: true,
    })
}

fn tier_alignment_score(actual: &ModelTier, desired: &ModelTier) -> f64 {
    match (actual, desired) {
        (ModelTier::Fast, ModelTier::Fast)
        | (ModelTier::Balanced, ModelTier::Balanced)
        | (ModelTier::Heavy, ModelTier::Heavy) => 45.0,
        (ModelTier::Balanced, ModelTier::Fast)
        | (ModelTier::Fast, ModelTier::Balanced)
        | (ModelTier::Balanced, ModelTier::Heavy)
        | (ModelTier::Heavy, ModelTier::Balanced) => 18.0,
        _ => 4.0,
    }
}

fn build_route_reason(
    cand: &Candidate,
    class: &RouterClassification,
    failovers: &[FailoverAttempt],
    combo: Option<&ComboDefinition>,
) -> String {
    let base = if cand.is_local_fallback {
        "Local Ollama fallback".to_string()
    } else if let Some(c) = combo {
        format!(
            "Combo '{}' routed to {} ({})",
            c.name, cand.provider.name, cand.model.id
        )
    } else {
        format!(
            "{} ({}) selected for {} [{}]",
            cand.provider.name, cand.model.id, class.task_type, class.source
        )
    };
    if failovers.is_empty() {
        base
    } else {
        format!("{base} after {} failover(s)", failovers.len())
    }
}

fn estimate_tokens(req: &ChatCompletionRequest, resp: &ChatCompletionResponse) -> u32 {
    let in_chars: usize = req.messages.iter().map(|m| m.text_content().len()).sum();
    let out_chars: usize = resp
        .choices
        .iter()
        .map(|c| c.message.text_content().len())
        .sum();
    ((in_chars + out_chars) / 4).max(1) as u32
}
