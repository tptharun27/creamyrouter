use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::RouterError;
use crate::security::{load_encrypted_keys, save_encrypted_keys, vault_paths};
use crate::types::{ComboDefinition, ModelTier, ProviderKind, RoutingStrategy};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingSettings {
    pub default_strategy: RoutingStrategy,
    pub max_failover_attempts: usize,
    #[serde(default = "default_transient_retries")]
    pub max_transient_retries: usize,
    #[serde(default = "default_retry_backoff_ms")]
    pub retry_backoff_ms: u64,
    pub request_timeout_ms: u64,
    pub ema_alpha: f64,
}

fn default_transient_retries() -> usize {
    1
}
fn default_retry_backoff_ms() -> u64 {
    350
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerSettings {
    pub failure_threshold: u32,
    pub cooldown_secs: u64,
    pub rate_limit_cooldown_secs: u64,
    #[serde(default = "default_model_lockout_secs")]
    pub model_lockout_secs: u64,
    #[serde(default = "default_key_cooldown_secs")]
    pub key_cooldown_secs: u64,
}

fn default_model_lockout_secs() -> u64 {
    90
}
fn default_key_cooldown_secs() -> u64 {
    25
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheSettings {
    pub enabled: bool,
    pub max_entries: usize,
    pub ttl_secs: u64,
    pub max_temperature: f32,
    #[serde(default = "default_semantic_threshold")]
    pub semantic_threshold: f64,
}

fn default_semantic_threshold() -> f64 {
    0.88
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecuritySettings {
    #[serde(default)]
    pub require_virtual_key: bool,
    #[serde(default = "default_true")]
    pub encrypt_keys_at_rest: bool,
    #[serde(default = "default_true")]
    pub enable_injection_guard: bool,
    #[serde(default)]
    pub block_on_injection: bool,
    #[serde(default)]
    pub ip_allowlist: Vec<String>,
    #[serde(default)]
    pub ip_blocklist: Vec<String>,
}

impl Default for SecuritySettings {
    fn default() -> Self {
        Self {
            require_virtual_key: false,
            encrypt_keys_at_rest: true,
            enable_injection_guard: true,
            block_on_injection: false,
            ip_allowlist: vec![],
            ip_blocklist: vec![],
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaManagerConfig {
    pub enabled: bool,
    pub base_url: String,
    pub router_model: String,
    pub fallback_model: String,
    pub timeout_ms: u64,
    pub allow_local_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default = "default_context_window")]
    pub context_window: u32,
    #[serde(default)]
    pub cost_per_1m_tokens: f64,
}

fn default_context_window() -> u32 {
    32768
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub id: String,
    pub name: String,
    pub kind: ProviderKind,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key_env: String,
    #[serde(default)]
    pub base_url_env: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_priority")]
    pub priority: i32,
    #[serde(default = "default_rpm")]
    pub rpm_limit: u32,
    #[serde(default = "default_tpm")]
    pub tpm_limit: u32,
    #[serde(default)]
    pub total_token_budget: Option<u64>,
    #[serde(default)]
    pub quota_reset_secs: Option<u64>,
    #[serde(default)]
    pub custom_headers: HashMap<String, String>,
    #[serde(default)]
    pub models: Vec<ModelSpec>,
}

fn default_priority() -> i32 {
    80
}
fn default_rpm() -> u32 {
    30
}
fn default_tpm() -> u32 {
    60000
}

impl ProviderConfig {
    pub fn api_keys(&self) -> Vec<String> {
        self.api_key
            .split([',', '\n', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    }

    pub fn is_configured(&self) -> bool {
        self.enabled && !self.api_keys().is_empty() && !self.base_url.trim().is_empty()
    }

    pub fn masked_key(&self) -> String {
        let keys = self.api_keys();
        if keys.is_empty() {
            return String::new();
        }
        let first = &keys[0];
        let chars: Vec<char> = first.chars().collect();
        let masked_first = if chars.len() <= 8 {
            "••••••••".to_string()
        } else {
            let prefix: String = chars.iter().take(4).collect();
            let suffix: String = chars.iter().skip(chars.len() - 4).collect();
            format!("{prefix}••••{suffix}")
        };
        if keys.len() > 1 {
            format!("{masked_first} (+{} keys)", keys.len() - 1)
        } else {
            masked_first
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub routing: RoutingSettings,
    pub circuit_breaker: CircuitBreakerSettings,
    pub cache: CacheSettings,
    #[serde(default)]
    pub security: SecuritySettings,
    pub ollama_manager: OllamaManagerConfig,
    pub providers: Vec<ProviderConfig>,
    #[serde(default)]
    pub combos: Vec<ComboDefinition>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct LocalProvidersFile {
    #[serde(default)]
    providers: Vec<ProviderConfig>,
    #[serde(default)]
    combos: Vec<ComboDefinition>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RuntimeOverrides {
    #[serde(default)]
    pub default_strategy: Option<RoutingStrategy>,
    #[serde(default)]
    pub ollama_manager: Option<OllamaManagerConfig>,
    #[serde(default)]
    pub security: Option<SecuritySettings>,
    #[serde(default)]
    pub providers: HashMap<String, ProviderRuntimeOverride>,
    #[serde(default)]
    pub combos: Option<Vec<ComboDefinition>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProviderRuntimeOverride {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub rpm_limit: Option<u32>,
    #[serde(default)]
    pub tpm_limit: Option<u32>,
    #[serde(default)]
    pub total_token_budget: Option<u64>,
    #[serde(default)]
    pub quota_reset_secs: Option<u64>,
    #[serde(default)]
    pub custom_headers: Option<HashMap<String, String>>,
    #[serde(default)]
    pub models: Option<Vec<ModelSpec>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PublicProviderView {
    pub id: String,
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    pub configured: bool,
    pub key_count: usize,
    pub masked_key: String,
    pub enabled: bool,
    pub priority: i32,
    pub rpm_limit: u32,
    pub tpm_limit: u32,
    pub total_token_budget: Option<u64>,
    pub quota_reset_secs: Option<u64>,
    pub models: Vec<ModelSpec>,
}

impl From<&ProviderConfig> for PublicProviderView {
    fn from(p: &ProviderConfig) -> Self {
        Self {
            id: p.id.clone(),
            name: p.name.clone(),
            kind: p.kind.clone(),
            base_url: p.base_url.clone(),
            configured: p.is_configured(),
            key_count: p.api_keys().len(),
            masked_key: p.masked_key(),
            enabled: p.enabled,
            priority: p.priority,
            rpm_limit: p.rpm_limit,
            tpm_limit: p.tpm_limit,
            total_token_budget: p.total_token_budget,
            quota_reset_secs: p.quota_reset_secs,
            models: p.models.clone(),
        }
    }
}

pub fn local_providers_path() -> PathBuf {
    PathBuf::from("data").join("providers.local.toml")
}

pub fn runtime_config_path() -> PathBuf {
    PathBuf::from("data").join("runtime_config.json")
}

pub fn load_config(toml_path: &Path, runtime_path: &Path) -> Result<AppConfig, RouterError> {
    let raw = std::fs::read_to_string(toml_path)
        .map_err(|e| RouterError::Config(format!("failed to read {}: {e}", toml_path.display())))?;
    let mut cfg: AppConfig = toml::from_str(&raw)
        .map_err(|e| RouterError::Config(format!("failed to parse {}: {e}", toml_path.display())))?;

    // Overlay gitignored personal provider catalog if present (keeps tracked router.toml clean for GitHub)
    let local_prov_path = local_providers_path();
    if local_prov_path.exists() {
        let lp_raw = std::fs::read_to_string(&local_prov_path).map_err(|e| {
            RouterError::Config(format!("failed to read {}: {e}", local_prov_path.display()))
        })?;
        let local_catalog: LocalProvidersFile = toml::from_str(&lp_raw).map_err(|e| {
            RouterError::Config(format!("failed to parse {}: {e}", local_prov_path.display()))
        })?;
        if !local_catalog.providers.is_empty() {
            cfg.providers = local_catalog.providers;
        }
        if !local_catalog.combos.is_empty() {
            cfg.combos = local_catalog.combos;
        }
    }

    if let Ok(host) = std::env::var("CREAMY_HOST") {
        if !host.trim().is_empty() {
            cfg.server.host = host.trim().to_string();
        }
    }
    if let Ok(port_str) = std::env::var("CREAMY_PORT") {
        if let Ok(port) = port_str.trim().parse::<u16>() {
            cfg.server.port = port;
        }
    }
    if let Ok(val) = std::env::var("OLLAMA_BASE_URL") {
        if !val.trim().is_empty() {
            cfg.ollama_manager.base_url = val.trim().trim_end_matches('/').to_string();
        }
    }
    if let Ok(val) = std::env::var("OLLAMA_ROUTER_MODEL") {
        if !val.trim().is_empty() {
            cfg.ollama_manager.router_model = val.trim().to_string();
        }
    }
    if let Ok(val) = std::env::var("OLLAMA_FALLBACK_MODEL") {
        if !val.trim().is_empty() {
            cfg.ollama_manager.fallback_model = val.trim().to_string();
        }
    }
    if let Ok(val) = std::env::var("OLLAMA_ENABLED") {
        if let Ok(enabled) = val.trim().parse::<bool>() {
            cfg.ollama_manager.enabled = enabled;
        }
    }

    for p in &mut cfg.providers {
        if !p.api_key_env.is_empty() {
            if let Ok(key) = std::env::var(&p.api_key_env) {
                if !key.trim().is_empty() {
                    p.api_key = key.trim().to_string();
                }
            }
        }
        if !p.base_url_env.is_empty() {
            if let Ok(url) = std::env::var(&p.base_url_env) {
                if !url.trim().is_empty() {
                    p.base_url = url.trim().trim_end_matches('/').to_string();
                }
            }
        }
    }

    let mut migrated_plaintext_keys = false;
    if runtime_path.exists() {
        let rt_raw = std::fs::read_to_string(runtime_path).map_err(|e| {
            RouterError::Config(format!("failed to read {}: {e}", runtime_path.display()))
        })?;
        let overrides: RuntimeOverrides = serde_json::from_str(&rt_raw).map_err(|e| {
            RouterError::Config(format!("failed to parse {}: {e}", runtime_path.display()))
        })?;
        migrated_plaintext_keys = overrides
            .providers
            .values()
            .any(|ov| ov.api_key.as_ref().is_some_and(|k| !k.trim().is_empty()));
        apply_overrides(&mut cfg, &overrides);
    }

    // Decrypt AES-256-GCM secrets vault if present
    let (vault_path, master_path) = vault_paths();
    if cfg.security.encrypt_keys_at_rest && vault_path.exists() {
        if let Ok(vault_keys) = load_encrypted_keys(&vault_path, &master_path) {
            for p in &mut cfg.providers {
                if let Some(secret) = vault_keys.get(&p.id) {
                    if !secret.trim().is_empty() {
                        p.api_key = secret.trim().to_string();
                    }
                }
            }
        }
    }

    // One-time migration: move any plaintext keys in runtime_config.json into AES-256-GCM vault
    if cfg.security.encrypt_keys_at_rest && migrated_plaintext_keys {
        let _ = save_runtime_overrides(&cfg, runtime_path);
    }

    Ok(cfg)
}

pub fn apply_overrides(cfg: &mut AppConfig, overrides: &RuntimeOverrides) {
    if let Some(strat) = &overrides.default_strategy {
        cfg.routing.default_strategy = strat.clone();
    }
    if let Some(ollama) = &overrides.ollama_manager {
        cfg.ollama_manager = ollama.clone();
    }
    if let Some(sec) = &overrides.security {
        cfg.security = sec.clone();
    }
    if let Some(combos) = &overrides.combos {
        cfg.combos = combos.clone();
    }
    for p in &mut cfg.providers {
        if let Some(ov) = overrides.providers.get(&p.id) {
            if let Some(k) = &ov.api_key {
                if !k.trim().is_empty() {
                    p.api_key = k.trim().to_string();
                }
            }
            if let Some(u) = &ov.base_url {
                p.base_url = u.trim().trim_end_matches('/').to_string();
            }
            if let Some(en) = ov.enabled {
                p.enabled = en;
            }
            if let Some(prio) = ov.priority {
                p.priority = prio;
            }
            if let Some(rpm) = ov.rpm_limit {
                p.rpm_limit = rpm;
            }
            if let Some(tpm) = ov.tpm_limit {
                p.tpm_limit = tpm;
            }
            if let Some(budget) = ov.total_token_budget {
                p.total_token_budget = Some(budget);
            }
            if let Some(reset_s) = ov.quota_reset_secs {
                p.quota_reset_secs = Some(reset_s);
            }
            if let Some(headers) = &ov.custom_headers {
                p.custom_headers = headers.clone();
            }
            if let Some(models) = &ov.models {
                if !models.is_empty() {
                    p.models = models.clone();
                }
            }
        }
    }
}

pub fn save_runtime_overrides(cfg: &AppConfig, runtime_path: &Path) -> Result<(), RouterError> {
    if let Some(parent) = runtime_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| RouterError::Config(format!("failed to create dir: {e}")))?;
    }

    let mut secret_map: HashMap<String, String> = HashMap::new();
    let mut providers_map = HashMap::new();

    for p in &cfg.providers {
        if !p.api_key.trim().is_empty() {
            secret_map.insert(p.id.clone(), p.api_key.clone());
        }
        providers_map.insert(
            p.id.clone(),
            ProviderRuntimeOverride {
                api_key: if cfg.security.encrypt_keys_at_rest {
                    None
                } else {
                    Some(p.api_key.clone())
                },
                base_url: Some(p.base_url.clone()),
                enabled: Some(p.enabled),
                priority: Some(p.priority),
                rpm_limit: Some(p.rpm_limit),
                tpm_limit: Some(p.tpm_limit),
                total_token_budget: p.total_token_budget,
                quota_reset_secs: p.quota_reset_secs,
                custom_headers: if p.custom_headers.is_empty() {
                    None
                } else {
                    Some(p.custom_headers.clone())
                },
                models: None,
            },
        );
    }

    if cfg.security.encrypt_keys_at_rest {
        let (vault_path, master_path) = vault_paths();
        save_encrypted_keys(&secret_map, &vault_path, &master_path)?;
    }

    let overrides = RuntimeOverrides {
        default_strategy: Some(cfg.routing.default_strategy.clone()),
        ollama_manager: Some(cfg.ollama_manager.clone()),
        security: Some(cfg.security.clone()),
        providers: providers_map,
        combos: Some(cfg.combos.clone()),
    };
    let json = serde_json::to_string_pretty(&overrides)
        .map_err(|e| RouterError::Config(format!("serialize runtime config error: {e}")))?;
    std::fs::write(runtime_path, json)
        .map_err(|e| RouterError::Config(format!("write runtime config error: {e}")))?;
    Ok(())
}
