pub mod genai_rest;
pub mod openai_compat;

use reqwest::Client;

use crate::config::ProviderConfig;
use crate::error::RouterError;
use crate::types::{ChatCompletionRequest, ChatCompletionResponse, ProviderKind};

pub async fn execute_completion(
    client: &Client,
    provider: &ProviderConfig,
    model_id: &str,
    req: &ChatCompletionRequest,
    timeout_ms: u64,
) -> Result<(ChatCompletionResponse, u64), RouterError> {
    match provider.kind {
        ProviderKind::OpenaiCompatible => {
            openai_compat::call_openai_compat(client, provider, model_id, req, timeout_ms).await
        }
        ProviderKind::NativeGenAi => {
            genai_rest::call_genai_rest(client, provider, model_id, req, timeout_ms).await
        }
    }
}
