use std::time::{Duration, Instant};

use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::ProviderConfig;
use crate::error::RouterError;
use crate::types::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, TokenUsage,
};

#[derive(Debug, Serialize)]
struct OpenAiPayload<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a Vec<crate::types::ToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<&'a Value>,
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct UpstreamResponse {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    created: Option<i64>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    choices: Vec<UpstreamChoice>,
    #[serde(default)]
    usage: Option<TokenUsage>,
}

#[derive(Debug, Deserialize)]
struct UpstreamChoice {
    #[serde(default)]
    index: u32,
    message: ChatMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

pub async fn call_openai_compat(
    client: &Client,
    provider: &ProviderConfig,
    model_id: &str,
    req: &ChatCompletionRequest,
    timeout_ms: u64,
) -> Result<(ChatCompletionResponse, u64), RouterError> {
    let base = provider.base_url.trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };

    let tools_ref = req.tools.as_ref().filter(|t| !t.is_empty());
    let tool_choice_ref = if tools_ref.is_some() {
        req.tool_choice.as_ref()
    } else {
        None
    };

    let payload = OpenAiPayload {
        model: model_id,
        messages: &req.messages,
        temperature: req.temperature,
        max_tokens: req.max_tokens,
        top_p: req.top_p,
        tools: tools_ref,
        tool_choice: tool_choice_ref,
        stop: req.stop.as_ref(),
        stream: false,
    };

    let mut builder = client
        .post(&url)
        .header("Content-Type", "application/json")
        .timeout(Duration::from_millis(timeout_ms))
        .json(&payload);

    if !provider.api_key.trim().is_empty() && provider.api_key.trim() != "ollama" {
        builder = builder.bearer_auth(provider.api_key.trim());
    }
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
        let body = resp.text().await.unwrap_or_default();
        let snippet: String = body.chars().take(400).collect();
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

    let parsed: UpstreamResponse =
        resp.json()
            .await
            .map_err(|e| RouterError::ProviderFailure {
                provider: provider.id.clone(),
                model: model_id.to_string(),
                status: 502,
                retryable: true,
                retry_after_secs: None,
                message: format!("invalid upstream JSON: {e}"),
            })?;

    let choices = parsed
        .choices
        .into_iter()
        .map(|c| ChatChoice {
            index: c.index,
            message: c.message,
            finish_reason: c.finish_reason,
        })
        .collect();

    Ok((
        ChatCompletionResponse {
            id: parsed
                .id
                .unwrap_or_else(|| format!("chatcmpl-{}", uuid::Uuid::new_v4())),
            object: "chat.completion".to_string(),
            created: parsed.created.unwrap_or_else(|| Utc::now().timestamp()),
            model: parsed.model.unwrap_or_else(|| model_id.to_string()),
            choices,
            usage: parsed.usage.unwrap_or_default(),
            creamy_route: None,
        },
        ttft_ms,
    ))
}
