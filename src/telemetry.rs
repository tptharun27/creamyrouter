use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::config::CircuitBreakerSettings;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone)]
struct UsageTick {
    at: Instant,
    tokens: u32,
}

#[derive(Debug, Clone)]
struct CooldownEntry {
    until: Instant,
    backoff_count: u32,
    reason: String,
}

#[derive(Debug, Clone)]
pub struct ProviderRuntimeStats {
    pub provider_id: String,
    pub circuit_state: CircuitState,
    pub open_until: Option<Instant>,
    pub consecutive_failures: u32,
    pub in_flight: u32,
    pub total_requests: u64,
    pub total_successes: u64,
    pub total_failures: u64,
    pub total_rate_limits: u64,
    pub total_tokens: u64,
    pub total_cost_usd: f64,
    pub ema_latency_ms: f64,
    pub ema_ttft_ms: f64,
    pub ema_tps: f64,
    pub last_error: Option<String>,
    pub last_success_at: Option<DateTime<Utc>>,
    window_ticks: VecDeque<UsageTick>,
}

impl ProviderRuntimeStats {
    pub fn new(provider_id: &str) -> Self {
        Self {
            provider_id: provider_id.to_string(),
            circuit_state: CircuitState::Closed,
            open_until: None,
            consecutive_failures: 0,
            in_flight: 0,
            total_requests: 0,
            total_successes: 0,
            total_failures: 0,
            total_rate_limits: 0,
            total_tokens: 0,
            total_cost_usd: 0.0,
            ema_latency_ms: 450.0,
            ema_ttft_ms: 280.0,
            ema_tps: 45.0,
            last_error: None,
            last_success_at: None,
            window_ticks: VecDeque::new(),
        }
    }

    fn prune_window(&mut self) {
        let cutoff = Instant::now() - Duration::from_secs(60);
        while let Some(front) = self.window_ticks.front() {
            if front.at < cutoff {
                self.window_ticks.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn current_rpm_tpm(&mut self) -> (u32, u32) {
        self.prune_window();
        let rpm = self.window_ticks.len() as u32;
        let tpm = self.window_ticks.iter().map(|t| t.tokens).sum();
        (rpm, tpm)
    }

    pub fn is_available(&mut self) -> bool {
        match self.circuit_state {
            CircuitState::Closed => true,
            CircuitState::HalfOpen => true,
            CircuitState::Open => {
                if let Some(until) = self.open_until {
                    if Instant::now() >= until {
                        self.circuit_state = CircuitState::HalfOpen;
                        self.open_until = None;
                        return true;
                    }
                }
                false
            }
        }
    }

    pub fn cooldown_remaining_secs(&self) -> u64 {
        if self.circuit_state != CircuitState::Open {
            return 0;
        }
        self.open_until
            .map(|until| until.saturating_duration_since(Instant::now()).as_secs())
            .unwrap_or(0)
    }

    pub fn success_rate(&self) -> f64 {
        if self.total_requests == 0 {
            return 1.0;
        }
        self.total_successes as f64 / self.total_requests as f64
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelLockoutView {
    pub model: String,
    pub remaining_secs: u64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderHealthSnapshot {
    pub provider_id: String,
    pub circuit_state: CircuitState,
    pub cooldown_remaining_secs: u64,
    pub consecutive_failures: u32,
    pub in_flight: u32,
    pub total_requests: u64,
    pub total_successes: u64,
    pub total_failures: u64,
    pub total_rate_limits: u64,
    pub total_tokens: u64,
    pub total_cost_usd: f64,
    pub ema_latency_ms: f64,
    pub ema_ttft_ms: f64,
    pub ema_tps: f64,
    pub success_rate: f64,
    pub current_rpm: u32,
    pub current_tpm: u32,
    pub last_error: Option<String>,
    pub last_success_at: Option<DateTime<Utc>>,
    pub locked_models: Vec<ModelLockoutView>,
    pub cooling_keys: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RequestLogEntry {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub kind: String,
    pub requested_model: String,
    pub selected_provider: String,
    pub selected_model: String,
    pub strategy: String,
    pub task_type: String,
    pub classifier_source: String,
    pub latency_ms: u64,
    pub ttft_ms: u64,
    pub tokens_per_sec: f64,
    pub tokens: u32,
    pub estimated_cost_usd: f64,
    pub cache_hit: bool,
    pub semantic_cache_hit: bool,
    pub failover_count: usize,
    pub status: String,
    pub route_reason: String,
    pub request_preview: String,
    pub response_preview: String,
}

pub struct TelemetryStore {
    pub providers: HashMap<String, ProviderRuntimeStats>,
    pub model_ema_ms: HashMap<String, f64>,
    pub model_request_counts: HashMap<String, u64>,
    pub recent_logs: VecDeque<RequestLogEntry>,
    pub total_cache_hits: u64,
    pub total_semantic_cache_hits: u64,
    pub total_cache_misses: u64,
    pub total_compaction_saved_chars: u64,
    pub total_compression_saved_chars: u64,
    pub total_pii_redactions: u64,
    pub total_cost_usd: f64,
    pub estimated_savings_usd: f64,
    pub round_robin_cursor: usize,
    pub strict_random_seen: HashMap<String, Vec<String>>,
    pub session_key_pins: HashMap<(String, String), usize>,
    pub max_logs: usize,
    key_cooldowns: HashMap<(String, usize), CooldownEntry>,
    model_lockouts: HashMap<String, CooldownEntry>,
    pub lkgp_by_channel: HashMap<String, String>,
    pub persist_path: Option<PathBuf>,
}

#[derive(Debug, Serialize, Deserialize, Default)]
struct PersistedUsageState {
    provider_tokens: HashMap<String, u64>,
    #[serde(default)]
    provider_cost_usd: HashMap<String, f64>,
}

impl TelemetryStore {
    pub fn new(provider_ids: &[String]) -> Self {
        let mut providers = HashMap::new();
        for id in provider_ids {
            providers.insert(id.clone(), ProviderRuntimeStats::new(id));
        }
        providers.insert("ollama".to_string(), ProviderRuntimeStats::new("ollama"));
        Self {
            providers,
            model_ema_ms: HashMap::new(),
            model_request_counts: HashMap::new(),
            recent_logs: VecDeque::with_capacity(120),
            total_cache_hits: 0,
            total_semantic_cache_hits: 0,
            total_cache_misses: 0,
            total_compaction_saved_chars: 0,
            total_compression_saved_chars: 0,
            total_pii_redactions: 0,
            total_cost_usd: 0.0,
            estimated_savings_usd: 0.0,
            round_robin_cursor: 0,
            strict_random_seen: HashMap::new(),
            session_key_pins: HashMap::new(),
            max_logs: 100,
            key_cooldowns: HashMap::new(),
            model_lockouts: HashMap::new(),
            lkgp_by_channel: HashMap::new(),
            persist_path: None,
        }
    }

    pub fn enable_persistence(&mut self, path: PathBuf) {
        if path.exists() {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(parsed) = serde_json::from_str::<PersistedUsageState>(&raw) {
                    for (pid, toks) in parsed.provider_tokens {
                        let stats = self.ensure_provider(&pid);
                        stats.total_tokens = toks;
                    }
                    for (pid, cost) in parsed.provider_cost_usd {
                        let stats = self.ensure_provider(&pid);
                        stats.total_cost_usd = cost;
                        self.total_cost_usd += cost;
                    }
                }
            }
        }
        self.persist_path = Some(path);
    }

    pub fn save_persisted_usage(&self) {
        let Some(path) = &self.persist_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut toks = HashMap::new();
        let mut costs = HashMap::new();
        for (k, v) in &self.providers {
            if v.total_tokens > 0 {
                toks.insert(k.clone(), v.total_tokens);
            }
            if v.total_cost_usd > 0.0 {
                costs.insert(k.clone(), v.total_cost_usd);
            }
        }
        if let Ok(json) = serde_json::to_string_pretty(&PersistedUsageState {
            provider_tokens: toks,
            provider_cost_usd: costs,
        }) {
            let _ = std::fs::write(path, json);
        }
    }

    pub fn budget_ratio(&self, provider_id: &str, budget: Option<u64>) -> f64 {
        let Some(cap) = budget.filter(|&b| b > 0) else {
            return 0.0;
        };
        let used = self
            .providers
            .get(provider_id)
            .map(|s| s.total_tokens)
            .unwrap_or(0);
        used as f64 / cap as f64
    }

    pub fn reset_usage(&mut self, provider_id: Option<&str>) {
        if let Some(pid) = provider_id {
            if let Some(stats) = self.providers.get_mut(pid) {
                stats.total_tokens = 0;
                stats.total_cost_usd = 0.0;
            }
        } else {
            for stats in self.providers.values_mut() {
                stats.total_tokens = 0;
                stats.total_cost_usd = 0.0;
            }
            self.total_cost_usd = 0.0;
        }
        self.save_persisted_usage();
    }

    pub fn ensure_provider(&mut self, id: &str) -> &mut ProviderRuntimeStats {
        self.providers
            .entry(id.to_string())
            .or_insert_with(|| ProviderRuntimeStats::new(id))
    }

    pub fn inc_in_flight(&mut self, provider_id: &str) {
        let s = self.ensure_provider(provider_id);
        s.in_flight = s.in_flight.saturating_add(1);
    }

    pub fn dec_in_flight(&mut self, provider_id: &str) {
        let s = self.ensure_provider(provider_id);
        s.in_flight = s.in_flight.saturating_sub(1);
    }

    pub fn pick_available_key_index(&mut self, provider_id: &str, key_count: usize) -> Option<usize> {
        self.pick_key_with_affinity(provider_id, key_count, None)
    }

    pub fn pick_key_with_affinity(
        &mut self,
        provider_id: &str,
        key_count: usize,
        session_id: Option<&str>,
    ) -> Option<usize> {
        if key_count == 0 {
            return None;
        }
        let now = Instant::now();
        self.key_cooldowns.retain(|_, v| v.until > now);

        if let Some(sid) = session_id {
            if let Some(&pinned) = self
                .session_key_pins
                .get(&(sid.to_string(), provider_id.to_string()))
            {
                if pinned < key_count
                    && !self
                        .key_cooldowns
                        .contains_key(&(provider_id.to_string(), pinned))
                {
                    return Some(pinned);
                }
            }
        }

        let chosen = (0..key_count)
            .find(|&idx| !self.key_cooldowns.contains_key(&(provider_id.to_string(), idx)))?;

        if let Some(sid) = session_id {
            self.session_key_pins
                .insert((sid.to_string(), provider_id.to_string()), chosen);
        }
        Some(chosen)
    }

    pub fn is_model_locked(&mut self, provider_id: &str, model_id: &str) -> bool {
        let now = Instant::now();
        self.model_lockouts.retain(|_, v| v.until > now);
        let key = format!("{provider_id}/{model_id}");
        self.model_lockouts.contains_key(&key)
    }

    pub fn model_requests(&self, provider_id: &str, model_id: &str) -> u64 {
        let key = format!("{provider_id}/{model_id}");
        *self.model_request_counts.get(&key).unwrap_or(&0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_success(
        &mut self,
        provider_id: &str,
        model_id: &str,
        key_index: usize,
        channel: Option<&str>,
        latency_ms: u64,
        ttft_ms: u64,
        completion_tokens: u32,
        total_tokens: u32,
        cost_per_1m: f64,
        ema_alpha: f64,
    ) -> (f64, f64) {
        let est_cost = (total_tokens as f64 / 1_000_000.0) * cost_per_1m;
        let tps = if latency_ms > 0 && completion_tokens > 0 {
            (completion_tokens as f64 / (latency_ms as f64 / 1000.0)).min(2000.0)
        } else {
            0.0
        };

        let stats = self.ensure_provider(provider_id);
        stats.total_requests += 1;
        stats.total_successes += 1;
        stats.consecutive_failures = 0;
        stats.circuit_state = CircuitState::Closed;
        stats.open_until = None;
        stats.last_error = None;
        stats.last_success_at = Some(Utc::now());
        stats.total_tokens += total_tokens as u64;
        stats.total_cost_usd += est_cost;
        stats.ema_latency_ms =
            (1.0 - ema_alpha) * stats.ema_latency_ms + ema_alpha * (latency_ms as f64);
        stats.ema_ttft_ms =
            (1.0 - ema_alpha) * stats.ema_ttft_ms + ema_alpha * (ttft_ms as f64);
        if tps > 0.0 {
            stats.ema_tps = (1.0 - ema_alpha) * stats.ema_tps + ema_alpha * tps;
        }
        stats.window_ticks.push_back(UsageTick {
            at: Instant::now(),
            tokens: total_tokens,
        });
        stats.prune_window();

        self.total_cost_usd += est_cost;
        // Baseline comparison ($1.50 / 1M blended rate) for estimated savings metric
        if cost_per_1m < 1.50 {
            self.estimated_savings_usd +=
                (total_tokens as f64 / 1_000_000.0) * (1.50 - cost_per_1m);
        }

        self.key_cooldowns.remove(&(provider_id.to_string(), key_index));
        let full = format!("{provider_id}/{model_id}");
        self.model_lockouts.remove(&full);
        *self.model_request_counts.entry(full.clone()).or_insert(0) += 1;

        let prev = *self.model_ema_ms.get(&full).unwrap_or(&450.0);
        self.model_ema_ms
            .insert(full.clone(), (1.0 - ema_alpha) * prev + ema_alpha * (latency_ms as f64));

        if let Some(ch) = channel {
            if provider_id != "ollama" {
                self.lkgp_by_channel.insert(ch.to_string(), full);
            }
        }
        if total_tokens > 0 {
            self.save_persisted_usage();
        }
        (tps, est_cost)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_failure_layered(
        &mut self,
        provider_id: &str,
        model_id: &str,
        key_index: usize,
        key_count: usize,
        status: Option<u16>,
        retry_after_secs: Option<u64>,
        error_msg: &str,
        cb: &CircuitBreakerSettings,
    ) -> &'static str {
        let stats = self.ensure_provider(provider_id);
        stats.total_requests += 1;
        stats.total_failures += 1;
        stats.last_error = Some(error_msg.to_string());
        if status == Some(429) {
            stats.total_rate_limits += 1;
        }

        let full_model = format!("{provider_id}/{model_id}");
        *self.model_request_counts.entry(full_model.clone()).or_insert(0) += 1;

        if matches!(status, Some(400 | 404)) {
            self.model_lockouts.insert(
                full_model,
                CooldownEntry {
                    until: Instant::now() + Duration::from_secs(cb.model_lockout_secs.max(15)),
                    backoff_count: 1,
                    reason: format!(
                        "HTTP {}: {}",
                        status.unwrap_or(0),
                        error_msg.chars().take(80).collect::<String>()
                    ),
                },
            );
            return "model_lockout";
        }

        if matches!(status, Some(401 | 403 | 429)) {
            let k = (provider_id.to_string(), key_index);
            let prev_count = self.key_cooldowns.get(&k).map(|c| c.backoff_count).unwrap_or(0);
            let exp_mult = 2u64.saturating_pow(prev_count.min(4));
            let base = if status == Some(429) {
                retry_after_secs.unwrap_or(cb.rate_limit_cooldown_secs)
            } else {
                cb.cooldown_secs
            };
            let duration_secs = (base.max(cb.key_cooldown_secs.max(5)) * exp_mult).min(300);
            self.key_cooldowns.insert(
                k,
                CooldownEntry {
                    until: Instant::now() + Duration::from_secs(duration_secs),
                    backoff_count: prev_count + 1,
                    reason: format!("HTTP {}", status.unwrap_or(0)),
                },
            );

            let any_sibling_ready = self
                .pick_available_key_index(provider_id, key_count.max(1))
                .is_some();
            if !any_sibling_ready {
                let stats = self.ensure_provider(provider_id);
                stats.circuit_state = CircuitState::Open;
                stats.open_until =
                    Some(Instant::now() + Duration::from_secs(duration_secs.min(cb.cooldown_secs)));
                return "key_cooldown_all_keys";
            }
            return "key_cooldown";
        }

        let stats = self.ensure_provider(provider_id);
        stats.consecutive_failures += 1;
        if stats.consecutive_failures >= cb.failure_threshold
            || stats.circuit_state == CircuitState::HalfOpen
        {
            stats.circuit_state = CircuitState::Open;
            stats.open_until = Some(Instant::now() + Duration::from_secs(cb.cooldown_secs));
        }
        "provider_circuit"
    }

    pub fn reset_all_circuits(&mut self) {
        for stats in self.providers.values_mut() {
            stats.circuit_state = CircuitState::Closed;
            stats.open_until = None;
            stats.consecutive_failures = 0;
        }
        self.key_cooldowns.clear();
        self.model_lockouts.clear();
    }

    pub fn reset_lockouts_only(&mut self) {
        self.key_cooldowns.clear();
        self.model_lockouts.clear();
    }

    pub fn push_log(&mut self, entry: RequestLogEntry) {
        if self.recent_logs.len() >= self.max_logs {
            self.recent_logs.pop_back();
        }
        self.recent_logs.push_front(entry);
    }

    pub fn snapshots(&mut self) -> Vec<ProviderHealthSnapshot> {
        let now = Instant::now();
        self.key_cooldowns.retain(|_, v| v.until > now);
        self.model_lockouts.retain(|_, v| v.until > now);

        let mut out = Vec::with_capacity(self.providers.len());
        let mut keys: Vec<String> = self.providers.keys().cloned().collect();
        keys.sort();
        for k in keys {
            let prefix = format!("{k}/");
            let locked_models: Vec<ModelLockoutView> = self
                .model_lockouts
                .iter()
                .filter(|(mk, _)| mk.starts_with(&prefix))
                .map(|(mk, entry)| ModelLockoutView {
                    model: mk.strip_prefix(&prefix).unwrap_or(mk).to_string(),
                    remaining_secs: entry.until.saturating_duration_since(now).as_secs(),
                    reason: entry.reason.clone(),
                })
                .collect();

            let cooling_keys = self
                .key_cooldowns
                .keys()
                .filter(|(pk, _)| pk == &k)
                .count();

            if let Some(stats) = self.providers.get_mut(&k) {
                let _ = stats.is_available();
                let (rpm, tpm) = stats.current_rpm_tpm();
                out.push(ProviderHealthSnapshot {
                    provider_id: stats.provider_id.clone(),
                    circuit_state: stats.circuit_state.clone(),
                    cooldown_remaining_secs: stats.cooldown_remaining_secs(),
                    consecutive_failures: stats.consecutive_failures,
                    in_flight: stats.in_flight,
                    total_requests: stats.total_requests,
                    total_successes: stats.total_successes,
                    total_failures: stats.total_failures,
                    total_rate_limits: stats.total_rate_limits,
                    total_tokens: stats.total_tokens,
                    total_cost_usd: (stats.total_cost_usd * 10000.0).round() / 10000.0,
                    ema_latency_ms: (stats.ema_latency_ms * 10.0).round() / 10.0,
                    ema_ttft_ms: (stats.ema_ttft_ms * 10.0).round() / 10.0,
                    ema_tps: (stats.ema_tps * 10.0).round() / 10.0,
                    success_rate: (stats.success_rate() * 1000.0).round() / 1000.0,
                    current_rpm: rpm,
                    current_tpm: tpm,
                    last_error: stats.last_error.clone(),
                    last_success_at: stats.last_success_at,
                    locked_models,
                    cooling_keys,
                });
            }
        }
        out
    }
}
