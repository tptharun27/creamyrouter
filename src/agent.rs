use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::agent_guard::stalled_tool_loop_reason;
use crate::error::RouterError;
use crate::router::{route_completion, AppState};
use crate::types::{
    AgentChatRequest, AgentChatResponse, AgentStepTrace, ChatCompletionRequest, ChatMessage,
    RoutingHints, RoutingStrategy, ToolCall, ToolDefinition, ToolFunctionDef,
};

#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AgentStreamEvent {
    Status { message: String },
    Step { trace: AgentStepTrace },
    Done { response: AgentChatResponse },
    Error { message: String },
}

pub fn builtin_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "calculator".to_string(),
                description: Some("Evaluate math (+,-,*,/,%,^,()).".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "expression": { "type": "string" }
                    },
                    "required": ["expression"]
                }),
            },
        },
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "get_current_time".to_string(),
                description: Some("Get UTC and local ISO-8601 time.".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {}
                }),
            },
        },
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "router_diagnostics".to_string(),
                description: Some("Get live provider health, budgets, lockouts, and recent logs.".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {}
                }),
            },
        },
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "list_combos".to_string(),
                description: Some("List saved multi-model combos and pipelines.".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {}
                }),
            },
        },
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "memory_note".to_string(),
                description: Some("Set, get, search, delete, or list persistent FTS/semantic notes.".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["set", "get", "search", "delete", "list"] },
                        "key": { "type": "string" },
                        "value": { "type": "string" },
                        "query": { "type": "string" }
                    },
                    "required": ["action"]
                }),
            },
        },
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "http_fetch".to_string(),
                description: Some("Fetch a public HTTP/HTTPS URL.".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" }
                    },
                    "required": ["url"]
                }),
            },
        },
    ]
}

pub async fn run_agent(
    state: Arc<AppState>,
    req: AgentChatRequest,
    stream_tx: Option<mpsc::Sender<AgentStreamEvent>>,
) -> Result<AgentChatResponse, RouterError> {
    if req.message.trim().is_empty() {
        return Err(RouterError::Validation("message cannot be empty".to_string()));
    }

    let started = Instant::now();
    let session_id = req
        .session_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("sess_{}", uuid::Uuid::new_v4()));

    let mut history = {
        let sessions = state.agent_sessions.read().await;
        sessions.get(&session_id).cloned().unwrap_or_default()
    };

    if history.is_empty() {
        let default_sys = "You are CreamyAgent, an intelligent AI assistant powered by CreamyRouter across your connected model providers and local Ollama. Use available tools whenever helpful for calculations, time, live router diagnostics, combo inspection, persistent memory search, or fetching public URLs. Be accurate, concise, and helpful.";
        let sys = req
            .system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default_sys);
        history.push(ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(sys.to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        });
    }

    history.push(ChatMessage {
        role: "user".to_string(),
        content: Some(Value::String(req.message.clone())),
        name: None,
        tool_calls: None,
        tool_call_id: None,
    });

    // Check if AgenticPipeline (Planner/Executor mode) is requested via strategy or combo
    let cfg = state.config.read().await.clone();
    let combo_lookup = req
        .model
        .trim()
        .strip_prefix("combo/")
        .unwrap_or_else(|| req.model.trim());
    let agentic_combo = cfg
        .combos
        .iter()
        .find(|c| {
            c.name.eq_ignore_ascii_case(combo_lookup)
                && matches!(c.strategy, RoutingStrategy::AgenticPipeline)
        })
        .cloned();
    let is_planner_executor = matches!(req.strategy, Some(RoutingStrategy::AgenticPipeline))
        || agentic_combo.is_some();

    let planner_model = agentic_combo
        .as_ref()
        .and_then(|c| c.steps.first().map(|s| s.target.clone()))
        .unwrap_or_else(|| {
            if is_planner_executor {
                "auto/reasoning".to_string()
            } else {
                req.model.clone()
            }
        });
    let executor_model = agentic_combo
        .as_ref()
        .and_then(|c| c.steps.get(1).map(|s| s.target.clone()))
        .unwrap_or_else(|| "auto/fast".to_string());

    let tools = if req.enable_tools {
        Some(builtin_tools())
    } else {
        None
    };

    let enable_compaction = req.enable_compaction.unwrap_or(true);
    let enable_loop_guard = req.enable_loop_guard.unwrap_or(true);
    let enable_guardrails = req.enable_guardrails.unwrap_or(false);

    let max_steps = req.max_steps.clamp(1, 8);
    let mut steps: Vec<AgentStepTrace> = Vec::new();
    let mut total_tokens: u32 = 0;
    let mut compaction_saved_chars: usize = 0;
    let mut loop_guard_triggered = false;
    let mut final_provider = String::new();
    let mut final_model = String::new();
    let mut final_reply = String::new();

    for step_idx in 1..=max_steps {
        // OmniRoute Agentic Loop Guard: halt stalled/repeating tool rounds cleanly
        let mut tools_for_step = tools.clone();
        if enable_loop_guard && step_idx > 1 {
            if let Some(reason) = stalled_tool_loop_reason(&history) {
                loop_guard_triggered = true;
                let guard_trace = AgentStepTrace {
                    step: step_idx,
                    kind: "loop_guard".to_string(),
                    provider: None,
                    model: None,
                    tool_name: None,
                    summary: format!("Agentic Loop Guard triggered: {reason}"),
                    detail: Some(json!({ "reason": reason })),
                    latency_ms: 0,
                    failovers: vec![],
                };
                emit_event(&stream_tx, AgentStreamEvent::Step { trace: guard_trace.clone() }).await;
                steps.push(guard_trace);

                history.push(ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(format!(
                        "Loop guard triggered ({reason}). Do NOT call more tools; provide your final answer directly based on the evidence already gathered."
                    ))),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
                tools_for_step = None;
            }
        }

        // In Planner/Executor mode: Step 1 plans (or issues tool request via executor if needed)
        let step_target_model = if is_planner_executor {
            if step_idx == 1 && tools_for_step.is_some() {
                emit_event(
                    &stream_tx,
                    AgentStreamEvent::Status {
                        message: format!(
                            "Step {step_idx} (Planner → Executor): Selecting tools with {executor_model}..."
                        ),
                    },
                )
                .await;
                executor_model.clone()
            } else {
                emit_event(
                    &stream_tx,
                    AgentStreamEvent::Status {
                        message: format!(
                            "Step {step_idx} (Planner Synthesis): Reviewing with {planner_model}..."
                        ),
                    },
                )
                .await;
                planner_model.clone()
            }
        } else {
            emit_event(
                &stream_tx,
                AgentStreamEvent::Status {
                    message: format!("Step {step_idx}: Routing prompt across providers..."),
                },
            )
            .await;
            req.model.clone()
        };

        let effective_strategy = if matches!(req.strategy, Some(RoutingStrategy::AgenticPipeline)) {
            Some(RoutingStrategy::Smart)
        } else {
            req.strategy.clone()
        };

        let step_max_tokens = if step_target_model.contains("fast") {
            640
        } else {
            1024
        };

        let completion_req = ChatCompletionRequest {
            model: step_target_model,
            messages: history.clone(),
            temperature: Some(0.25),
            max_tokens: Some(step_max_tokens),
            top_p: None,
            stream: Some(false),
            tools: tools_for_step.clone(),
            tool_choice: if tools_for_step.is_some() {
                Some(json!("auto"))
            } else {
                None
            },
            stop: None,
            routing: Some(RoutingHints {
                strategy: effective_strategy,
                prefer_providers: vec![],
                exclude_providers: vec![],
                allow_local_fallback: req.allow_local_fallback,
                bypass_cache: true,
                use_ollama_router: req.use_ollama_router,
                enable_compaction: Some(enable_compaction),
                enable_compression: req.enable_compression,
                enable_guardrails: Some(enable_guardrails),
                session_id: Some(session_id.clone()),
            }),
        };

        let resp = route_completion(&state, &completion_req, "agent").await?;
        total_tokens += resp.usage.total_tokens;

        let meta = resp.creamy_route.clone();
        if let Some(m) = &meta {
            compaction_saved_chars += m.compaction_saved_chars;
        }

        let step_provider = meta
            .as_ref()
            .map(|m| m.selected_provider.clone())
            .unwrap_or_else(|| "unknown".to_string());
        let step_model = meta
            .as_ref()
            .map(|m| m.selected_model.clone())
            .unwrap_or_else(|| resp.model.clone());
        let failovers = meta
            .as_ref()
            .map(|m| m.failover_attempts.clone())
            .unwrap_or_default();
        let step_latency = meta.as_ref().map(|m| m.total_latency_ms).unwrap_or(0);

        final_provider = step_provider.clone();
        final_model = step_model.clone();

        let choice = resp.choices.into_iter().next().ok_or_else(|| {
            RouterError::Internal("upstream response contained no choices".to_string())
        })?;
        let assistant_msg = choice.message;
        history.push(assistant_msg.clone());

        if let Some(tool_calls) = assistant_msg.tool_calls.clone().filter(|tc| !tc.is_empty()) {
            let role_tag = if is_planner_executor {
                "executor_tool_plan"
            } else {
                "llm_tool_plan"
            };
            let route_trace = AgentStepTrace {
                step: step_idx,
                kind: role_tag.to_string(),
                provider: Some(step_provider),
                model: Some(step_model),
                tool_name: None,
                summary: format!("Planned {} tool call(s)", tool_calls.len()),
                detail: meta.and_then(|m| serde_json::to_value(m).ok()),
                latency_ms: step_latency,
                failovers,
            };
            emit_event(&stream_tx, AgentStreamEvent::Step { trace: route_trace.clone() }).await;
            steps.push(route_trace);

            for tc in tool_calls {
                let t_started = Instant::now();
                emit_event(
                    &stream_tx,
                    AgentStreamEvent::Status {
                        message: format!("Running tool '{}'...", tc.function.name),
                    },
                )
                .await;

                let tool_output = execute_tool(&state, &tc).await;
                let t_ms = t_started.elapsed().as_millis() as u64;

                let tool_trace = AgentStepTrace {
                    step: step_idx,
                    kind: "tool_execution".to_string(),
                    provider: None,
                    model: None,
                    tool_name: Some(tc.function.name.clone()),
                    summary: format!("Executed {}", tc.function.name),
                    detail: Some(json!({
                        "arguments": tc.function.arguments,
                        "output": tool_output
                    })),
                    latency_ms: t_ms,
                    failovers: vec![],
                };
                emit_event(&stream_tx, AgentStreamEvent::Step { trace: tool_trace.clone() }).await;
                steps.push(tool_trace);

                history.push(ChatMessage {
                    role: "tool".to_string(),
                    content: Some(Value::String(tool_output)),
                    name: Some(tc.function.name),
                    tool_calls: None,
                    tool_call_id: Some(tc.id),
                });
            }
            continue;
        }

        final_reply = assistant_msg.text_content();
        let final_kind = if is_planner_executor {
            "planner_response"
        } else {
            "llm_response"
        };
        let final_trace = AgentStepTrace {
            step: step_idx,
            kind: final_kind.to_string(),
            provider: Some(step_provider),
            model: Some(step_model),
            tool_name: None,
            summary: "Generated final response".to_string(),
            detail: meta.and_then(|m| serde_json::to_value(m).ok()),
            latency_ms: step_latency,
            failovers,
        };
        emit_event(&stream_tx, AgentStreamEvent::Step { trace: final_trace.clone() }).await;
        steps.push(final_trace);
        break;
    }

    if final_reply.is_empty() {
        final_reply = "Reached maximum agent reasoning steps before producing a final text answer."
            .to_string();
    }

    if history.len() > 25 {
        let sys = history[0].clone();
        let tail = history[history.len() - 24..].to_vec();
        history = std::iter::once(sys).chain(tail).collect();
    }
    {
        let mut sessions = state.agent_sessions.write().await;
        sessions.insert(session_id.clone(), history);
    }

    let response = AgentChatResponse {
        session_id,
        reply: final_reply,
        steps,
        final_provider,
        final_model,
        total_latency_ms: started.elapsed().as_millis() as u64,
        total_tokens,
        compaction_saved_chars,
        loop_guard_triggered,
    };
    emit_event(
        &stream_tx,
        AgentStreamEvent::Done {
            response: response.clone(),
        },
    )
    .await;
    Ok(response)
}

async fn emit_event(tx: &Option<mpsc::Sender<AgentStreamEvent>>, ev: AgentStreamEvent) {
    if let Some(sender) = tx {
        let _ = sender.send(ev).await;
    }
}

async fn execute_tool(state: &Arc<AppState>, tc: &ToolCall) -> String {
    let args: Value = serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
    match tc.function.name.as_str() {
        "calculator" => {
            let expr = args
                .get("expression")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match eval_math(expr) {
                Ok(val) => json!({ "expression": expr, "result": val }).to_string(),
                Err(e) => json!({ "expression": expr, "error": e }).to_string(),
            }
        }
        "get_current_time" => {
            let utc = Utc::now().to_rfc3339();
            let local = chrono::Local::now().to_rfc3339();
            json!({ "utc": utc, "local": local }).to_string()
        }
        "router_diagnostics" => {
            let cfg = state.config.read().await.clone();
            let mut tel = state.telemetry.write().await;
            let snaps = tel.snapshots();
            let recent_logs: Vec<_> = tel.recent_logs.iter().take(10).cloned().collect();
            let cache_len = state.response_cache.read().await.len();
            let configured_models: Vec<_> = cfg
                .providers
                .iter()
                .map(|p| {
                    json!({
                        "provider_id": p.id,
                        "name": p.name,
                        "configured": p.is_configured(),
                        "key_count": p.api_keys().len(),
                        "models": p.models.iter().map(|m| &m.id).collect::<Vec<_>>()
                    })
                })
                .collect();
            json!({
                "default_strategy": cfg.routing.default_strategy,
                "cache_entries": cache_len,
                "cache_hits": tel.total_cache_hits,
                "cache_misses": tel.total_cache_misses,
                "compaction_saved_chars": tel.total_compaction_saved_chars,
                "lkgp_channels": tel.lkgp_by_channel,
                "providers": snaps,
                "configured_models": configured_models,
                "recent_logs": recent_logs
            })
            .to_string()
        }
        "list_combos" => {
            let cfg = state.config.read().await;
            json!({ "combos": cfg.combos }).to_string()
        }
        "memory_note" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("list");
            let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
            let value = args.get("value").and_then(|v| v.as_str()).unwrap_or("");
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or(key);
            match action {
                "set" if !key.is_empty() => {
                    state
                        .memory
                        .write()
                        .await
                        .set(key.to_string(), value.to_string(), vec![]);
                    json!({ "status": "saved", "key": key }).to_string()
                }
                "get" if !key.is_empty() => {
                    let mem = state.memory.read().await;
                    json!({ "key": key, "item": mem.get(key) }).to_string()
                }
                "search" if !query.is_empty() => {
                    let mem = state.memory.read().await;
                    json!({ "query": query, "hits": mem.search(query, 5) }).to_string()
                }
                "delete" if !key.is_empty() => {
                    let removed = state.memory.write().await.delete(key);
                    json!({ "deleted": removed, "key": key }).to_string()
                }
                _ => {
                    let mem = state.memory.read().await;
                    json!({ "notes": mem.list() }).to_string()
                }
            }
        }
        "http_fetch" => {
            let url_str = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
            safe_http_fetch(&state.http, url_str).await
        }
        other => json!({ "error": format!("Unknown tool: {other}") }).to_string(),
    }
}

async fn safe_http_fetch(client: &reqwest::Client, url_str: &str) -> String {
    let parsed = match url::Url::parse(url_str) {
        Ok(u) => u,
        Err(e) => return json!({ "error": format!("invalid URL: {e}") }).to_string(),
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return json!({ "error": "only http and https schemes are allowed" }).to_string();
    }
    let Some(host) = parsed.host_str() else {
        return json!({ "error": "URL missing host" }).to_string();
    };
    let lower_host = host.to_lowercase();
    if lower_host == "localhost"
        || lower_host == "127.0.0.1"
        || lower_host == "::1"
        || lower_host.ends_with(".local")
    {
        return json!({ "error": "local/private hosts are blocked" }).to_string();
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        let blocked = match ip {
            std::net::IpAddr::V4(v4) => {
                v4.is_private() || v4.is_loopback() || v4.is_link_local() || v4.is_unspecified()
            }
            std::net::IpAddr::V6(v6) => v6.is_loopback() || v6.is_unspecified(),
        };
        if blocked {
            return json!({ "error": "private IP addresses are blocked" }).to_string();
        }
    }

    match client
        .get(parsed)
        .timeout(std::time::Duration::from_secs(8))
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let snippet: String = text.chars().take(4000).collect();
            json!({ "status": status, "body": snippet }).to_string()
        }
        Err(e) => json!({ "error": format!("fetch failed: {e}") }).to_string(),
    }
}

pub fn eval_math(input: &str) -> Result<f64, String> {
    let tokens = tokenize_math(input)?;
    let mut pos = 0;
    let val = parse_expr(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err("unexpected trailing tokens".to_string());
    }
    if !val.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(val)
}

#[derive(Debug, Clone)]
enum MathTok {
    Num(f64),
    Op(char),
    LParen,
    RParen,
}

fn tokenize_math(input: &str) -> Result<Vec<MathTok>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let num_str: String = chars[start..i].iter().collect();
            let num: f64 = num_str
                .parse()
                .map_err(|_| format!("invalid number '{num_str}'"))?;
            tokens.push(MathTok::Num(num));
            continue;
        }
        match c {
            '+' | '-' | '*' | '/' | '%' | '^' => tokens.push(MathTok::Op(c)),
            '(' => tokens.push(MathTok::LParen),
            ')' => tokens.push(MathTok::RParen),
            _ => return Err(format!("unsupported character '{c}'")),
        }
        i += 1;
    }
    Ok(tokens)
}

fn parse_expr(tokens: &[MathTok], pos: &mut usize) -> Result<f64, String> {
    let mut left = parse_term(tokens, pos)?;
    while let Some(MathTok::Op(op @ ('+' | '-'))) = tokens.get(*pos) {
        *pos += 1;
        let right = parse_term(tokens, pos)?;
        left = if *op == '+' { left + right } else { left - right };
    }
    Ok(left)
}

fn parse_term(tokens: &[MathTok], pos: &mut usize) -> Result<f64, String> {
    let mut left = parse_power(tokens, pos)?;
    while let Some(MathTok::Op(op @ ('*' | '/' | '%'))) = tokens.get(*pos) {
        *pos += 1;
        let right = parse_power(tokens, pos)?;
        left = match *op {
            '*' => left * right,
            '/' => {
                if right == 0.0 {
                    return Err("division by zero".to_string());
                }
                left / right
            }
            '%' => {
                if right == 0.0 {
                    return Err("modulo by zero".to_string());
                }
                left % right
            }
            _ => unreachable!(),
        };
    }
    Ok(left)
}

fn parse_power(tokens: &[MathTok], pos: &mut usize) -> Result<f64, String> {
    let base = parse_unary(tokens, pos)?;
    if let Some(MathTok::Op('^')) = tokens.get(*pos) {
        *pos += 1;
        let exp = parse_power(tokens, pos)?;
        return Ok(base.powf(exp));
    }
    Ok(base)
}

fn parse_unary(tokens: &[MathTok], pos: &mut usize) -> Result<f64, String> {
    match tokens.get(*pos) {
        Some(MathTok::Op('-')) => {
            *pos += 1;
            Ok(-parse_unary(tokens, pos)?)
        }
        Some(MathTok::Op('+')) => {
            *pos += 1;
            parse_unary(tokens, pos)
        }
        _ => parse_primary(tokens, pos),
    }
}

fn parse_primary(tokens: &[MathTok], pos: &mut usize) -> Result<f64, String> {
    match tokens.get(*pos) {
        Some(MathTok::Num(n)) => {
            *pos += 1;
            Ok(*n)
        }
        Some(MathTok::LParen) => {
            *pos += 1;
            let val = parse_expr(tokens, pos)?;
            match tokens.get(*pos) {
                Some(MathTok::RParen) => {
                    *pos += 1;
                    Ok(val)
                }
                _ => Err("missing closing ')'".to_string()),
            }
        }
        _ => Err("expected number or '('".to_string()),
    }
}
