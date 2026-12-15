use std::collections::HashMap;
use std::time::{Duration, Instant};

use chrono::Utc;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::ProviderConfig;
use crate::error::RouterError;
use crate::types::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, TokenUsage, ToolCall,
    ToolCallFunction,
};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenAiResponse {
    #[serde(default)]
    candidates: Vec<GenAiCandidate>,
    #[serde(default)]
    usage_metadata: Option<GenAiUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenAiCandidate {
    #[serde(default)]
    content: Option<GenAiContent>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GenAiContent {
    #[serde(default)]
    parts: Vec<GenAiPart>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenAiPart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    function_call: Option<GenAiFunctionCall>,
}

#[derive(Debug, Deserialize)]
struct GenAiFunctionCall {
    name: String,
    #[serde(default)]
    args: Value,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenAiUsage {
    #[serde(default)]
    prompt_token_count: u32,
    #[serde(default)]
    candidates_token_count: u32,
    #[serde(default)]
    total_token_count: u32,
}

pub async fn call_genai_rest(
    client: &Client,
    provider: &ProviderConfig,
    model_id: &str,
    req: &ChatCompletionRequest,
    timeout_ms: u64,
) -> Result<(ChatCompletionResponse, u64), RouterError> {
    let base = provider.base_url.trim_end_matches('/');
    let url = format!(
        "{base}/models/{model_id}:generateContent?key={}",
        provider.api_key.trim()
    );

    let mut system_parts: Vec<Value> = Vec::new();
    let mut contents: Vec<Value> = Vec::new();
    let mut tool_call_id_to_name: HashMap<String, String> = HashMap::new();

    for msg in &req.messages {
        match msg.role.as_str() {
            "system" => {
                let text = msg.text_content();
                if !text.is_empty() {
                    system_parts.push(json!({ "text": text }));
                }
            }
            "user" => {
                let text = msg.text_content();
                contents.push(json!({
                    "role": "user",
                    "parts": [{ "text": text }]
                }));
            }
            "assistant" => {
                let mut parts = Vec::new();
                let text = msg.text_content();
                if !text.is_empty() {
                    parts.push(json!({ "text": text }));
                }
                if let Some(tcs) = &msg.tool_calls {
                    for tc in tcs {
                        tool_call_id_to_name.insert(tc.id.clone(), tc.function.name.clone());
                        let args_val: Value =
                            serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
                        parts.push(json!({
                            "functionCall": {
                                "name": tc.function.name,
                                "args": args_val
                            }
                        }));
                    }
                }
                if !parts.is_empty() {
                    contents.push(json!({
                        "role": "model",
                        "parts": parts
                    }));
                }
            }
            "tool" => {
                let fn_name = msg
                    .name
                    .clone()
                    .or_else(|| {
                        msg.tool_call_id
                            .as_ref()
                            .and_then(|id| tool_call_id_to_name.get(id).cloned())
                    })
                    .unwrap_or_else(|| "tool_result".to_string());
                let raw_text = msg.text_content();
                let resp_val = serde_json::from_str::<Value>(&raw_text)
                    .unwrap_or_else(|_| json!({ "result": raw_text }));
                contents.push(json!({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": fn_name,
                            "response": resp_val
                        }
                    }]
                }));
            }
            _ => {}
        }
    }

    if contents.is_empty() {
        contents.push(json!({ "role": "user", "parts": [{ "text": "Hello" }] }));
    }

    let mut body = json!({ "contents": contents });
    if !system_parts.is_empty() {
        body["systemInstruction"] = json!({ "parts": system_parts });
    }

    let mut gen_cfg = serde_json::Map::new();
    if let Some(t) = req.temperature {
        gen_cfg.insert("temperature".to_string(), json!(t));
    }
    if let Some(m) = req.max_tokens {
        gen_cfg.insert("maxOutputTokens".to_string(), json!(m));
    }
    if let Some(p) = req.top_p {
        gen_cfg.insert("topP".to_string(), json!(p));
    }
    if !gen_cfg.is_empty() {
        body["generationConfig"] = Value::Object(gen_cfg);
    }

    if let Some(tools) = &req.tools {
        if !tools.is_empty() {
            let decls: Vec<Value> = tools
                .iter()
                .map(|t| {
                    let params = sanitize_schema(&t.function.parameters);
                    json!({
                        "name": t.function.name,
                        "description": t.function.description.clone().unwrap_or_default(),
                        "parameters": params
                    })
                })
                .collect();
            body["tools"] = json!([{ "functionDeclarations": decls }]);
        }
    }

    let mut builder = client
        .post(&url)
        .header("Content-Type", "application/json")
        .timeout(Duration::from_millis(timeout_ms))
        .json(&body);
    for (hk, hv) in &provider.custom_headers {
        builder = builder.header(hk, hv);
    }

    let started = Instant::now();
    let resp = builder.send().await.map_err(|e| RouterError::ProviderFailure {
        provider: provider.id.clone(),
        model: model_id.to_string(),
        status: 504,
        retryable: true,
        retry_after_secs: None,
        message: format!("network/timeout error: {e}"),
    })?;
    let ttft_ms = started.elapsed().as_millis() as u64;

    let status = resp.status().as_u16();
    let retry_after_secs = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());

    if !resp.status().is_success() {
        let err_text = resp.text().await.unwrap_or_default();
        let snippet: String = err_text.chars().take(400).collect();
        let retryable = matches!(status, 408 | 409 | 425 | 429 | 500 | 502 | 503 | 504);
        return Err(RouterError::ProviderFailure {
            provider: provider.id.clone(),
            model: model_id.to_string(),
            status,
            retryable,
            retry_after_secs,
            message: snippet,
        });
    }

    let parsed: GenAiResponse =
        resp.json()
            .await
            .map_err(|e| RouterError::ProviderFailure {
                provider: provider.id.clone(),
                model: model_id.to_string(),
                status: 502,
                retryable: true,
                retry_after_secs: None,
                message: format!("invalid GenAI REST JSON: {e}"),
            })?;

    let cand = parsed.candidates.into_iter().next();
    let mut text_out = Vec::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = Some("stop".to_string());

    if let Some(c) = cand {
        if let Some(fr) = c.finish_reason {
            finish_reason = Some(fr.to_lowercase());
        }
        if let Some(content) = c.content {
            for part in content.parts {
                if let Some(t) = part.text {
                    if !t.is_empty() {
                        text_out.push(t);
                    }
                }
                if let Some(fc) = part.function_call {
                    tool_calls.push(ToolCall {
                        id: format!("call_{}", uuid::Uuid::new_v4()),
                        kind: "function".to_string(),
                        function: ToolCallFunction {
                            name: fc.name,
                            arguments: fc.args.to_string(),
                        },
                    });
                }
            }
        }
    }

    if !tool_calls.is_empty() {
        finish_reason = Some("tool_calls".to_string());
    }

    let joined_text = text_out.join("\n");
    let usage = parsed
        .usage_metadata
        .map(|u| TokenUsage {
            prompt_tokens: u.prompt_token_count,
            completion_tokens: u.candidates_token_count,
            total_tokens: u.total_token_count,
        })
        .unwrap_or_default();

    Ok((
        ChatCompletionResponse {
            id: format!("genai-{}", uuid::Uuid::new_v4()),
            object: "chat.completion".to_string(),
            created: Utc::now().timestamp(),
            model: model_id.to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: if joined_text.is_empty() && !tool_calls.is_empty() {
                        None
                    } else {
                        Some(Value::String(joined_text))
                    },
                    name: None,
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    tool_call_id: None,
                },
                finish_reason,
            }],
            usage,
            creamy_route: None,
        },
        ttft_ms,
    ))
}

fn sanitize_schema(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if k == "$schema" || k == "additionalProperties" {
                    continue;
                }
                out.insert(k.clone(), sanitize_schema(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_schema).collect()),
        other => other.clone(),
    }
}
