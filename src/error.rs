// Copyright 2026 Andre Cipriani Bandarra
// SPDX-License-Identifier: Apache-2.0

//! Error types for the Cetologia client.

use thiserror::Error;

/// Errors returned by the Cetologia client.
#[derive(Debug, Error)]
pub enum CetologiaError {
    /// Network or HTTP transport error.
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Error returned by the DeepSeek API endpoint.
    #[error("API error (status {status}): {message}")]
    Api {
        status: reqwest::StatusCode,
        message: String,
        error_type: Option<String>,
        code: Option<String>,
    },

    /// The SSE body read failed in transport (connection reset, truncated
    /// chunk, or body decode error).
    ///
    /// This error is transient: the caller may retry the request if it has not
    /// acted on earlier output from the stream.
    #[error("Stream error: {0}")]
    StreamTransport(String),

    /// The SSE stream could not be decoded: a line was not valid UTF-8, or
    /// exceeded the codec's maximum line length (none is configured today).
    ///
    /// This error is not transient: retrying would hit the same bytes.
    #[error("Stream error: {0}")]
    StreamProtocol(String),

    /// Invalid request error before sending.
    #[error("Invalid request: {0}")]
    InvalidRequest(String),
}

impl CetologiaError {
    /// Returns `true` only for [`CetologiaError::StreamTransport`].
    ///
    /// Non-UTF-8 lines and over-long lines are [`CetologiaError::StreamProtocol`]
    /// and return `false`.
    ///
    /// This does not cover [`CetologiaError::Http`] connect/timeout errors or
    /// [`CetologiaError::Api`] 429/5xx responses, which callers classify
    /// themselves.
    pub fn is_transient_stream_error(&self) -> bool {
        matches!(self, Self::StreamTransport(_))
    }
}

/// Convenience type alias for [`Result<T, CetologiaError>`].
pub type Result<T> = std::result::Result<T, CetologiaError>;
