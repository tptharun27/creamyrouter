use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("validation error: {0}")]
    Validation(String),

    #[error("provider '{provider}' failed ({status}): {message}")]
    ProviderFailure {
        provider: String,
        model: String,
        status: u16,
        retryable: bool,
        retry_after_secs: Option<u64>,
        message: String,
    },

    #[error("no healthy provider available: {0}")]
    NoProviderAvailable(String),

    #[error("config error: {0}")]
    Config(String),

    #[error("internal error: {0}")]
    Internal(String),
}

#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    code: String,
    message: String,
    #[serde(rename = "type")]
    err_type: String,
}

impl IntoResponse for RouterError {
    fn into_response(self) -> Response {
        let (status, code, err_type) = match &self {
            RouterError::Validation(_) => (
                StatusCode::BAD_REQUEST,
                "VALIDATION_ERROR",
                "invalid_request_error",
            ),
            RouterError::ProviderFailure { status, .. } => (
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY),
                "PROVIDER_ERROR",
                "upstream_error",
            ),
            RouterError::NoProviderAvailable(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "NO_PROVIDER_AVAILABLE",
                "service_unavailable",
            ),
            RouterError::Config(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "CONFIG_ERROR",
                "server_error",
            ),
            RouterError::Internal(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL_ERROR",
                "server_error",
            ),
        };

        let body = ErrorEnvelope {
            error: ErrorBody {
                code: code.to_string(),
                message: self.to_string(),
                err_type: err_type.to_string(),
            },
        };
        (status, Json(body)).into_response()
    }
}
