use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenaiCompatible,
    #[serde(rename = "native_genai", alias = "native_gen_ai")]
    NativeGenAi,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RoutingStrategy {
    Smart,
    Fastest,
    Resilient,
    CostSaver,
    RoundRobin,
    Weighted,
    StrictRandom,
    LeastConnections,
    ExpiryFirst,
    Lkgp,
    FillFirst,
    LeastUsed,
    P2c,
    ContextOptimized,
    Random,
    Fusion,
    Pipeline,
    AgenticPipeline,
}

impl Default for RoutingStrategy {
    fn default() -> Self {
        Self::Smart
    }
}

impl RoutingStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Smart => "smart",
            Self::Fastest => "fastest",
            Self::Resilient => "resilient",
            Self::CostSaver => "cost_saver",
            Self::RoundRobin => "round_robin",
            Self::Weighted => "weighted",
            Self::StrictRandom => "strict_random",
            Self::LeastConnections => "least_connections",
            Self::ExpiryFirst => "expiry_first",
            Self::Lkgp => "lkgp",
            Self::FillFirst => "fill_first",
            Self::LeastUsed => "least_used",
            Self::P2c => "p2c",
            Self::ContextOptimized => "context_optimized",
            Self::Random => "random",
            Self::Fusion => "fusion",
            Self::Pipeline => "pipeline",
            Self::AgenticPipeline => "agentic_pipeline",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    Fast,
    Balanced,
    Heavy,
}

impl Default for ModelTier {
    fn default() -> Self {
        Self::Balanced
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn text_content(&self) -> String {
        match &self.content {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| {
                    if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                        p.get("text").and_then(|v| v.as_str()).map(str::to_string)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
            Some(other) => other.to_string(),
            None => String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolFunctionDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunctionDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RoutingHints {
    #[serde(default)]
    pub strategy: Option<RoutingStrategy>,
    #[serde(default)]
    pub prefer_providers: Vec<String>,
    #[serde(default)]
    pub exclude_providers: Vec<String>,
    #[serde(default)]
    pub allow_local_fallback: Option<bool>,
    #[serde(default)]
    pub bypass_cache: bool,
    #[serde(default)]
    pub use_ollama_router: Option<bool>,
    #[serde(default)]
    pub enable_compaction: Option<bool>,
    #[serde(default)]
    pub enable_compression: Option<bool>,
    #[serde(default)]
    pub enable_guardrails: Option<bool>,
    #[serde(default)]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default = "default_model_auto")]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub routing: Option<RoutingHints>,
}

fn default_model_auto() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecisionMetadata {
    pub selected_provider: String,
    pub selected_model: String,
    pub strategy: RoutingStrategy,
    pub task_type: String,
    pub complexity: String,
    pub recommended_tier: ModelTier,
    pub classifier_source: String,
    pub classifier_latency_ms: u64,
    pub route_reason: String,
    pub failover_attempts: Vec<FailoverAttempt>,
    pub cache_hit: bool,
    #[serde(default)]
    pub semantic_cache_hit: bool,
    pub total_latency_ms: u64,
    #[serde(default)]
    pub ttft_ms: u64,
    #[serde(default)]
    pub tokens_per_sec: f64,
    #[serde(default)]
    pub estimated_cost_usd: f64,
    #[serde(default)]
    pub compaction_saved_chars: usize,
    #[serde(default)]
    pub compression_saved_chars: usize,
    #[serde(default)]
    pub pii_redactions: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub injection_warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combo_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailoverAttempt {
    pub provider: String,
    pub model: String,
    pub status: Option<u16>,
    pub error: String,
    pub latency_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resilience_scope: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: TokenUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub creamy_route: Option<RouteDecisionMetadata>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterClassification {
    pub task_type: String,
    pub complexity: String,
    pub recommended_tier: ModelTier,
    pub needs_tools: bool,
    pub reason: String,
    pub source: String,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComboTargetStep {
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComboDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub strategy: RoutingStrategy,
    pub steps: Vec<ComboTargetStep>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_model: Option<String>,
    #[serde(default)]
    pub min_panel: Option<usize>,
    #[serde(default)]
    pub straggler_grace_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentChatRequest {
    #[serde(default)]
    pub session_id: Option<String>,
    pub message: String,
    #[serde(default = "default_model_auto")]
    pub model: String,
    #[serde(default)]
    pub strategy: Option<RoutingStrategy>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default = "default_true")]
    pub enable_tools: bool,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub use_ollama_router: Option<bool>,
    #[serde(default)]
    pub allow_local_fallback: Option<bool>,
    #[serde(default)]
    pub enable_compaction: Option<bool>,
    #[serde(default)]
    pub enable_compression: Option<bool>,
    #[serde(default)]
    pub enable_loop_guard: Option<bool>,
    #[serde(default)]
    pub enable_guardrails: Option<bool>,
}

fn default_true() -> bool {
    true
}

fn default_max_steps() -> usize {
    6
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStepTrace {
    pub step: usize,
    pub kind: String,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub tool_name: Option<String>,
    pub summary: String,
    pub detail: Option<Value>,
    pub latency_ms: u64,
    pub failovers: Vec<FailoverAttempt>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentChatResponse {
    pub session_id: String,
    pub reply: String,
    pub steps: Vec<AgentStepTrace>,
    pub final_provider: String,
    pub final_model: String,
    pub total_latency_ms: u64,
    pub total_tokens: u32,
    #[serde(default)]
    pub compaction_saved_chars: usize,
    #[serde(default)]
    pub loop_guard_triggered: bool,
}
