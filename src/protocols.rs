use std::convert::Infallible;
use std::sync::Arc;

use async_stream::stream;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::RouterError;
use crate::router::{route_completion, AppState};
use crate::types::{
    ChatCompletionRequest, ChatMessage, RoutingHints, ToolCall, ToolCallFunction, ToolDefinition,
    ToolFunctionDef,
};

#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default = "default_auto")]
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Value,
}

fn default_auto() -> String {
    "auto".to_string()
}

/// POST /v1/messages — Anthropic Messages API translation endpoint
pub async fn anthropic_messages_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Result<Response, RouterError> {
    let bearer = headers
        .get("x-api-key")
        .or_else(|| headers.get("authorization"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.strip_prefix("Bearer ").unwrap_or(s).to_string());

    {
        let cfg = state.config.read().await;
        let mut vk = state.virtual_keys.write().await;
        if let Err(msg) = vk.validate_request(
            bearer.as_deref(),
            &req.model,
            cfg.security.require_virtual_key,
        ) {
            return Err(RouterError::Validation(msg));
        }
    }

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = &req.system {
        let sys_text = match sys {
            Value::String(s) => s.clone(),
            Value::Array(blocks) => blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            other => other.to_string(),
        };
        if !sys_text.trim().is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(Value::String(sys_text)),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }
    }

    for msg in req.messages {
        match msg.content {
            Value::String(s) => messages.push(ChatMessage {
                role: msg.role,
                content: Some(Value::String(s)),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }),
            Value::Array(blocks) => {
                let mut texts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                                texts.push(t.to_string());
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_1")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("tool")
                                .to_string();
                            let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                            tool_calls.push(ToolCall {
                                id,
                                kind: "function".to_string(),
                                function: ToolCallFunction {
                                    name,
                                    arguments: input.to_string(),
                                },
                            });
                        }
                        "tool_result" => {
                            let id = block
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_1")
                                .to_string();
                            let content = match block.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(other) => other.to_string(),
                                None => String::new(),
                            };
                            tool_results.push(ChatMessage {
                                role: "tool".to_string(),
                                content: Some(Value::String(content)),
                                name: None,
                                tool_calls: None,
                                tool_call_id: Some(id),
                            });
                        }
                        _ => {}
                    }
                }

                if !texts.is_empty() || !tool_calls.is_empty() {
                    messages.push(ChatMessage {
                        role: msg.role,
                        content: if texts.is_empty() {
                            None
                        } else {
                            Some(Value::String(texts.join("\n")))
                        },
                        name: None,
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        tool_call_id: None,
                    });
                }
                messages.extend(tool_results);
            }
            other => messages.push(ChatMessage {
                role: msg.role,
                content: Some(Value::String(other.to_string())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }),
        }
    }

    let tools = req.tools.map(|ts| {
        ts.into_iter()
            .map(|t| ToolDefinition {
                kind: "function".to_string(),
                function: ToolFunctionDef {
                    name: t.name,
                    description: t.description,
                    parameters: t.input_schema,
                },
            })
            .collect()
    });

    let c_req = ChatCompletionRequest {
        model: req.model,
        messages,
        temperature: req.temperature,
        max_tokens: req.max_tokens,
        top_p: req.top_p,
        stream: Some(false),
        tools,
        tool_choice: None,
        stop: req.stop_sequences.map(|s| json!(s)),
        routing: Some(RoutingHints::default()),
    };

    let resp = route_completion(&state, &c_req, "anthropic_messages").await?;
    let msg_id = format!("msg_{}", uuid::Uuid::new_v4());
    let choice = resp.choices.first();
    let text = choice
        .map(|c| c.message.text_content())
        .unwrap_or_default();
    let tcs = choice.and_then(|c| c.message.tool_calls.clone());

    let mut content_blocks = Vec::new();
    if !text.is_empty() || tcs.is_none() {
        content_blocks.push(json!({ "type": "text", "text": text }));
    }
    if let Some(calls) = &tcs {
        for tc in calls {
            let input_val: Value =
                serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": input_val
            }));
        }
    }

    let stop_reason = if tcs.is_some() {
        "tool_use"
    } else {
        "end_turn"
    };

    if req.stream.unwrap_or(false) {
        let model_name = resp.model.clone();
        let out_tokens = resp.usage.completion_tokens;
        let in_tokens = resp.usage.prompt_tokens;
        let sse = stream! {
            yield Ok::<Event, Infallible>(Event::default().event("message_start").data(json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "usage": { "input_tokens": in_tokens, "output_tokens": 0 }
                }
            }).to_string()));
            yield Ok(Event::default().event("content_block_start").data(json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }).to_string()));
            yield Ok(Event::default().event("content_block_delta").data(json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": text }
            }).to_string()));
            yield Ok(Event::default().event("content_block_stop").data(json!({
                "type": "content_block_stop",
                "index": 0
            }).to_string()));
            yield Ok(Event::default().event("message_delta").data(json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": null },
                "usage": { "output_tokens": out_tokens }
            }).to_string()));
            yield Ok(Event::default().event("message_stop").data(json!({ "type": "message_stop" }).to_string()));
        };
        return Ok(Sse::new(sse).keep_alive(KeepAlive::default()).into_response());
    }

    Ok((
        StatusCode::OK,
        Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": resp.model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": null,
            "usage": {
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens
            },
            "creamy_route": resp.creamy_route
        })),
    )
        .into_response())
}

#[derive(Debug, Deserialize)]
pub struct OpenAiResponsesRequest {
    #[serde(default = "default_auto")]
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
}

/// POST /v1/responses — OpenAI Responses API translation endpoint
pub async fn openai_responses_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<OpenAiResponsesRequest>,
) -> Result<impl IntoResponse, RouterError> {
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    {
        let cfg = state.config.read().await;
        let mut vk = state.virtual_keys.write().await;
        if let Err(msg) = vk.validate_request(bearer, &req.model, cfg.security.require_virtual_key)
        {
            return Err(RouterError::Validation(msg));
        }
    }

    let mut messages = Vec::new();
    if let Some(inst) = req.instructions.as_deref().filter(|s| !s.trim().is_empty()) {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(inst.to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        });
    }

    match req.input {
        Value::String(s) => messages.push(ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(s)),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }),
        Value::Array(items) => {
            for item in items {
                let role = item
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = item
                    .get("content")
                    .cloned()
                    .unwrap_or_else(|| item.clone());
                messages.push(ChatMessage {
                    role,
                    content: Some(content),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
        }
        other => messages.push(ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(other.to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }),
    }

    let c_req = ChatCompletionRequest {
        model: req.model,
        messages,
        temperature: req.temperature,
        max_tokens: req.max_output_tokens,
        top_p: None,
        stream: Some(false),
        tools: req.tools,
        tool_choice: None,
        stop: None,
        routing: Some(RoutingHints::default()),
    };

    let resp = route_completion(&state, &c_req, "v1_responses").await?;
    let text = resp
        .choices
        .first()
        .map(|c| c.message.text_content())
        .unwrap_or_default();

    Ok(Json(json!({
        "id": format!("resp_{}", uuid::Uuid::new_v4()),
        "object": "response",
        "created_at": resp.created,
        "status": "completed",
        "model": resp.model,
        "output": [{
            "id": format!("msg_{}", uuid::Uuid::new_v4()),
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }],
        "output_text": text,
        "usage": {
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens
        },
        "creamy_route": resp.creamy_route
    })))
}
