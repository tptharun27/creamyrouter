use std::sync::Arc;

use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::agent::run_agent;
use crate::router::{preview_candidates, route_completion, AppState};
use crate::types::{AgentChatRequest, ChatCompletionRequest, ChatMessage};

/// GET /.well-known/agent.json — A2A Agent Card
pub async fn agent_card_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cfg = state.config.read().await;
    let url = format!("http://{}:{}/a2a", cfg.server.host, cfg.server.port);
    Json(json!({
        "name": "CreamyRouter Agent",
        "description": "Multi-provider AI router and ReAct Agent AI connecting configured OpenAI-compatible, GenAI REST, and local Ollama backends with 3-layer resilience, Fusion panels, and context compaction.",
        "url": url,
        "version": env!("CARGO_PKG_VERSION"),
        "capabilities": {
            "streaming": true,
            "pushNotifications": false,
            "stateTransitionHistory": true
        },
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "smart-routing",
                "name": "Smart Multi-Provider Routing",
                "description": "Routes prompts across configured upstream providers and local Ollama using auto/* variants and custom combos."
            },
            {
                "id": "multi-model-fusion",
                "name": "Multi-Model Fusion & Judge Synthesis",
                "description": "Queries a parallel panel of models and synthesizes one authoritative answer."
            },
            {
                "id": "agentic-tools",
                "name": "Tool-Calling Agent with Loop Guard",
                "description": "Executes safe tools (calculator, time, diagnostics, memory notes, public HTTP fetch) with loop guard and context compaction."
            }
        ]
    }))
}

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    pub jsonrpc: Option<String>,
    #[serde(default)]
    pub id: Value,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

fn rpc_ok(id: Value, result: Value) -> Json<Value> {
    Json(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    }))
}

fn rpc_err(id: Value, code: i32, message: impl Into<String>) -> Json<Value> {
    Json(json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into()
        }
    }))
}

/// POST /a2a — A2A JSON-RPC 2.0 handler (`message/send`, `tasks/send`)
pub async fn a2a_rpc_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<JsonRpcRequest>,
) -> impl IntoResponse {
    match req.method.as_str() {
        "message/send" | "tasks/send" => {
            let text = extract_a2a_text(&req.params);
            if text.trim().is_empty() {
                return rpc_err(req.id, -32602, "A2A params.message.parts must include text");
            }
            let session_id = req
                .params
                .get("contextId")
                .or_else(|| req.params.get("sessionId"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let model = req
                .params
                .get("metadata")
                .and_then(|m| m.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
                .to_string();

            let agent_req = AgentChatRequest {
                session_id,
                message: text,
                model,
                strategy: None,
                system_prompt: None,
                enable_tools: true,
                max_steps: 6,
                use_ollama_router: None,
                allow_local_fallback: None,
                enable_compaction: Some(true),
                enable_compression: Some(true),
                enable_loop_guard: Some(true),
                enable_guardrails: Some(false),
            };

            match run_agent(state, agent_req, None).await {
                Ok(resp) => {
                    let task_id = format!("task_{}", uuid::Uuid::new_v4());
                    rpc_ok(
                        req.id,
                        json!({
                            "id": task_id,
                            "contextId": resp.session_id,
                            "status": {
                                "state": "completed",
                                "message": {
                                    "role": "agent",
                                    "parts": [{ "kind": "text", "text": resp.reply }]
                                }
                            },
                            "artifacts": [{
                                "name": "agent-response",
                                "parts": [{ "kind": "text", "text": resp.reply }]
                            }],
                            "metadata": {
                                "provider": resp.final_provider,
                                "model": resp.final_model,
                                "latency_ms": resp.total_latency_ms,
                                "total_tokens": resp.total_tokens,
                                "compaction_saved_chars": resp.compaction_saved_chars,
                                "loop_guard_triggered": resp.loop_guard_triggered
                            }
                        }),
                    )
                }
                Err(e) => rpc_err(req.id, -32000, e.to_string()),
            }
        }
        other => rpc_err(req.id, -32601, format!("Unsupported A2A method '{other}'")),
    }
}

fn extract_a2a_text(params: &Value) -> String {
    if let Some(parts) = params
        .get("message")
        .and_then(|m| m.get("parts"))
        .and_then(|p| p.as_array())
    {
        let joined = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            return joined;
        }
    }
    params
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

/// POST /mcp — Model Context Protocol (MCP) JSON-RPC 2.0 endpoint
pub async fn mcp_rpc_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<JsonRpcRequest>,
) -> impl IntoResponse {
    let _ = &req.jsonrpc;
    match req.method.as_str() {
        "initialize" => rpc_ok(
            req.id,
            json!({
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "creamy-router-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "capabilities": {
                    "tools": {}
                }
            }),
        ),
        "tools/list" => rpc_ok(
            req.id,
            json!({
                "tools": [
                    {
                        "name": "route_chat",
                        "description": "Send a prompt through CreamyRouter across configured providers and local Ollama using auto/*, combo/*, or provider/model.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "prompt": { "type": "string" },
                                "model": { "type": "string", "default": "auto" }
                            },
                            "required": ["prompt"]
                        }
                    },
                    {
                        "name": "run_agent",
                        "description": "Run CreamyAgent (ReAct tool loop + Loop Guard + Context Compaction).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "message": { "type": "string" },
                                "model": { "type": "string", "default": "auto" }
                            },
                            "required": ["message"]
                        }
                    },
                    {
                        "name": "router_diagnostics",
                        "description": "Inspect live 3-layer resilience (circuits, key cooldowns, model lockouts), LKGP channels, and compaction savings.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "list_combos",
                        "description": "List configured Fusion, Pipeline, and Planner/Executor combos.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "preview_candidates",
                        "description": "Preview scored routing candidates for an auto/* channel (e.g. 'auto', 'coding', 'fast', 'cheap').",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "channel": { "type": "string", "default": "auto" }
                            }
                        }
                    }
                ]
            }),
        ),
        "tools/call" => {
            let name = req
                .params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = req
                .params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match name {
                "route_chat" => {
                    let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    let model = args
                        .get("model")
                        .and_then(|v| v.as_str())
                        .unwrap_or("auto")
                        .to_string();
                    let c_req = ChatCompletionRequest {
                        model,
                        messages: vec![ChatMessage {
                            role: "user".to_string(),
                            content: Some(Value::String(prompt.to_string())),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        }],
                        temperature: None,
                        max_tokens: None,
                        top_p: None,
                        stream: Some(false),
                        tools: None,
                        tool_choice: None,
                        stop: None,
                        routing: None,
                    };
                    match route_completion(&state, &c_req, "mcp").await {
                        Ok(resp) => {
                            let text = resp
                                .choices
                                .first()
                                .map(|c| c.message.text_content())
                                .unwrap_or_default();
                            rpc_ok(
                                req.id,
                                json!({
                                    "content": [{ "type": "text", "text": text }],
                                    "creamy_route": resp.creamy_route
                                }),
                            )
                        }
                        Err(e) => rpc_err(req.id, -32000, e.to_string()),
                    }
                }
                "run_agent" => {
                    let message = args.get("message").and_then(|v| v.as_str()).unwrap_or("");
                    let model = args
                        .get("model")
                        .and_then(|v| v.as_str())
                        .unwrap_or("auto")
                        .to_string();
                    let a_req = AgentChatRequest {
                        session_id: None,
                        message: message.to_string(),
                        model,
                        strategy: None,
                        system_prompt: None,
                        enable_tools: true,
                        max_steps: 6,
                        use_ollama_router: None,
                        allow_local_fallback: None,
                        enable_compaction: Some(true),
                        enable_compression: Some(true),
                        enable_loop_guard: Some(true),
                        enable_guardrails: Some(false),
                    };
                    match run_agent(state, a_req, None).await {
                        Ok(resp) => rpc_ok(
                            req.id,
                            json!({
                                "content": [{ "type": "text", "text": resp.reply }],
                                "metadata": resp
                            }),
                        ),
                        Err(e) => rpc_err(req.id, -32000, e.to_string()),
                    }
                }
                "router_diagnostics" => {
                    let mut tel = state.telemetry.write().await;
                    let snaps = tel.snapshots();
                    let out = json!({
                        "providers": snaps,
                        "lkgp_by_channel": tel.lkgp_by_channel,
                        "compaction_saved_chars": tel.total_compaction_saved_chars
                    });
                    rpc_ok(
                        req.id,
                        json!({ "content": [{ "type": "text", "text": out.to_string() }] }),
                    )
                }
                "list_combos" => {
                    let cfg = state.config.read().await;
                    let out = json!({ "combos": cfg.combos });
                    rpc_ok(
                        req.id,
                        json!({ "content": [{ "type": "text", "text": out.to_string() }] }),
                    )
                }
                "preview_candidates" => {
                    let channel = args
                        .get("channel")
                        .and_then(|v| v.as_str())
                        .unwrap_or("auto");
                    let list = preview_candidates(&state, channel).await;
                    rpc_ok(
                        req.id,
                        json!({ "content": [{ "type": "text", "text": serde_json::to_string(&list).unwrap_or_default() }] }),
                    )
                }
                other => rpc_err(req.id, -32602, format!("Unknown MCP tool '{other}'")),
            }
        }
        other => rpc_err(req.id, -32601, format!("Unsupported MCP method '{other}'")),
    }
}
