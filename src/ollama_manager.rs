use std::time::{Duration, Instant};

use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::config::OllamaManagerConfig;
use crate::types::{ChatMessage, ModelTier, RouterClassification};

#[derive(Debug, Clone, Serialize)]
pub struct OllamaStatus {
    pub enabled: bool,
    pub reachable: bool,
    pub base_url: String,
    pub router_model: String,
    pub fallback_model: String,
    pub router_model_ready: bool,
    pub fallback_model_ready: bool,
    pub available_models: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagModel {
    name: String,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: Option<OllamaChatMessage>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct RawClassifierJson {
    #[serde(default)]
    task_type: String,
    #[serde(default)]
    complexity: String,
    #[serde(default)]
    recommended_tier: String,
    #[serde(default)]
    reason: String,
}

pub async fn check_status(client: &Client, cfg: &OllamaManagerConfig) -> OllamaStatus {
    let url = format!("{}/api/tags", cfg.base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .timeout(Duration::from_millis(1200))
        .send()
        .await;

    match resp {
        Ok(r) if r.status().is_success() => match r.json::<OllamaTagsResponse>().await {
            Ok(tags) => {
                let models: Vec<String> = tags.models.into_iter().map(|m| m.name).collect();
                let router_ready = model_matches(&models, &cfg.router_model);
                let fallback_ready = model_matches(&models, &cfg.fallback_model);
                OllamaStatus {
                    enabled: cfg.enabled,
                    reachable: true,
                    base_url: cfg.base_url.clone(),
                    router_model: cfg.router_model.clone(),
                    fallback_model: cfg.fallback_model.clone(),
                    router_model_ready: router_ready,
                    fallback_model_ready: fallback_ready,
                    available_models: models,
                    error: None,
                }
            }
            Err(e) => OllamaStatus {
                enabled: cfg.enabled,
                reachable: false,
                base_url: cfg.base_url.clone(),
                router_model: cfg.router_model.clone(),
                fallback_model: cfg.fallback_model.clone(),
                router_model_ready: false,
                fallback_model_ready: false,
                available_models: vec![],
                error: Some(format!("invalid Ollama /api/tags payload: {e}")),
            },
        },
        Ok(r) => OllamaStatus {
            enabled: cfg.enabled,
            reachable: false,
            base_url: cfg.base_url.clone(),
            router_model: cfg.router_model.clone(),
            fallback_model: cfg.fallback_model.clone(),
            router_model_ready: false,
            fallback_model_ready: false,
            available_models: vec![],
            error: Some(format!("Ollama returned HTTP {}", r.status())),
        },
        Err(e) => OllamaStatus {
            enabled: cfg.enabled,
            reachable: false,
            base_url: cfg.base_url.clone(),
            router_model: cfg.router_model.clone(),
            fallback_model: cfg.fallback_model.clone(),
            router_model_ready: false,
            fallback_model_ready: false,
            available_models: vec![],
            error: Some(format!("Ollama unreachable: {e}")),
        },
    }
}

fn model_matches(available: &[String], target: &str) -> bool {
    let t = target.trim().to_lowercase();
    available.iter().any(|m| {
        let ml = m.to_lowercase();
        ml == t || ml.starts_with(&format!("{t}:")) || (!t.contains(':') && ml == format!("{t}:latest"))
    })
}

pub async fn classify_request(
    client: &Client,
    cfg: &OllamaManagerConfig,
    messages: &[ChatMessage],
    has_tools: bool,
    use_ollama: bool,
) -> RouterClassification {
    let last_user_text = extract_prompt_snippet(messages);
    if !cfg.enabled || !use_ollama {
        return heuristic_classify(&last_user_text, messages.len(), has_tools, "heuristic");
    }

    let started = Instant::now();
    let url = format!("{}/api/chat", cfg.base_url.trim_end_matches('/'));
    let system_prompt = "You are a strict JSON router classifier. Classify the user request into JSON with keys: task_type (one of: fast_chat, coding, reasoning, creative, tool_use), complexity (low, medium, high), recommended_tier (fast, balanced, heavy), reason (under 12 words). Return JSON only.";
    let user_prompt = format!(
        "has_tools={has_tools}, turns={}, prompt={}",
        messages.len(),
        last_user_text
    );

    let payload = serde_json::json!({
        "model": cfg.router_model,
        "stream": false,
        "format": "json",
        "options": {
            "temperature": 0.0,
            "num_predict": 96
        },
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ]
    });

    let res = client
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_millis(cfg.timeout_ms.max(400)))
        .send()
        .await;

    let elapsed = started.elapsed().as_millis() as u64;
    if let Ok(resp) = res {
        if resp.status().is_success() {
            if let Ok(parsed) = resp.json::<OllamaChatResponse>().await {
                if let Some(msg) = parsed.message {
                    if let Some(raw) = parse_classifier_json(&msg.content) {
                        let task_type = normalize_task_type(&raw.task_type, has_tools);
                        let complexity = normalize_complexity(&raw.complexity);
                        let recommended_tier = normalize_tier(&raw.recommended_tier, &complexity);
                        let reason = if raw.reason.trim().is_empty() {
                            format!("Ollama classified as {task_type} ({complexity})")
                        } else {
                            raw.reason.chars().take(120).collect()
                        };
                        return RouterClassification {
                            task_type,
                            complexity,
                            recommended_tier,
                            needs_tools: has_tools,
                            reason,
                            source: format!("ollama:{}", cfg.router_model),
                            latency_ms: elapsed,
                        };
                    }
                }
            }
        }
    }

    heuristic_classify(
        &last_user_text,
        messages.len(),
        has_tools,
        "heuristic_fallback",
    )
}

fn parse_classifier_json(text: &str) -> Option<RawClassifierJson> {
    if let Ok(v) = serde_json::from_str::<RawClassifierJson>(text.trim()) {
        return Some(v);
    }
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<RawClassifierJson>(&text[start..=end]).ok()
}

fn normalize_task_type(raw: &str, has_tools: bool) -> String {
    match raw.trim().to_lowercase().as_str() {
        "fast_chat" | "chat" | "simple" => "fast_chat".to_string(),
        "coding" | "code" | "programming" | "debug" => "coding".to_string(),
        "reasoning" | "math" | "analysis" | "architecture" => "reasoning".to_string(),
        "creative" | "writing" => "creative".to_string(),
        "tool_use" | "tools" | "agent" => "tool_use".to_string(),
        _ if has_tools => "tool_use".to_string(),
        _ => "fast_chat".to_string(),
    }
}

fn normalize_complexity(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "low" | "simple" | "easy" => "low".to_string(),
        "high" | "complex" | "hard" => "high".to_string(),
        _ => "medium".to_string(),
    }
}

fn normalize_tier(raw: &str, complexity: &str) -> ModelTier {
    match raw.trim().to_lowercase().as_str() {
        "fast" | "lite" | "mini" => ModelTier::Fast,
        "heavy" | "pro" | "large" => ModelTier::Heavy,
        "balanced" | "medium" => ModelTier::Balanced,
        _ => match complexity {
            "low" => ModelTier::Fast,
            "high" => ModelTier::Heavy,
            _ => ModelTier::Balanced,
        },
    }
}

fn extract_prompt_snippet(messages: &[ChatMessage]) -> String {
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(ChatMessage::text_content)
        .unwrap_or_default();
    last_user.chars().take(600).collect()
}

pub fn heuristic_classify(
    text: &str,
    turns: usize,
    has_tools: bool,
    source: &str,
) -> RouterClassification {
    let lower = text.to_lowercase();
    let len = text.len();

    let is_code = [
        "```", "fn ", "def ", "class ", "async ", "cargo", "rust", "python", "sql",
        "typescript", "javascript", "bug", "stack trace", "refactor", "compile", "api",
    ]
    .iter()
    .any(|kw| lower.contains(kw));

    let is_reasoning = [
        "prove", "derive", "architecture", "tradeoff", "compare", "step by step",
        "analyze", "strategy", "math", "optimize", "design", "explain why",
    ]
    .iter()
    .any(|kw| lower.contains(kw));

    let (task_type, complexity, recommended_tier, reason) = if is_code {
        let tier = if len > 350 || turns > 4 {
            ModelTier::Heavy
        } else {
            ModelTier::Balanced
        };
        (
            "coding".to_string(),
            if tier == ModelTier::Heavy { "high" } else { "medium" }.to_string(),
            tier,
            "Detected code or engineering keywords".to_string(),
        )
    } else if is_reasoning || len > 500 || turns > 6 {
        (
            "reasoning".to_string(),
            "high".to_string(),
            ModelTier::Heavy,
            "Detected multi-step reasoning or long context".to_string(),
        )
    } else if has_tools && len > 80 {
        (
            "tool_use".to_string(),
            "medium".to_string(),
            ModelTier::Balanced,
            "Agent tool-calling prompt".to_string(),
        )
    } else if len < 110 {
        (
            "fast_chat".to_string(),
            "low".to_string(),
            ModelTier::Fast,
            "Short conversational prompt routed to fast tier".to_string(),
        )
    } else {
        (
            "fast_chat".to_string(),
            "medium".to_string(),
            ModelTier::Balanced,
            "General prompt routed to balanced tier".to_string(),
        )
    };

    RouterClassification {
        task_type,
        complexity,
        recommended_tier,
        needs_tools: has_tools,
        reason,
        source: source.to_string(),
        latency_ms: 0,
    }
}
