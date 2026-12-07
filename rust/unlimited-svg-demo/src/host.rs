//! The host boundary: the one request a queued job makes.
//!
//! The host is `unlimited-svg-server` (or its engine), which serves one render
//! at a time. This process owns the queue, so it sends exactly one request per
//! job and never retries: a retry would silently double a render.

use std::sync::Arc;

use serde_json::Value;

use crate::config::Config;

/// What the host answered for a successful render.
#[derive(Debug, Clone)]
pub struct Rendered {
    pub svg: String,
    pub bytes: Option<u64>,
    pub seconds: Option<f64>,
}

/// Why a render did not produce an SVG.
#[derive(Debug, Clone)]
pub enum HostError {
    /// A non-2xx answer; the text is the host's own `error`.
    Status(String),
    /// Nothing answered (refused, reset, timed out).
    Transport(String),
    /// A 2xx answer without an `svg` string.
    Shape(String),
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status(why) => write!(f, "{why}"),
            Self::Transport(why) => write!(f, "host_unreachable: {why}"),
            Self::Shape(why) => write!(f, "host_bad_answer: {why}"),
        }
    }
}

pub struct Host {
    cfg: Arc<Config>,
    client: reqwest::Client,
}

impl Host {
    pub fn new(cfg: Arc<Config>) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("a reqwest client with no TLS and no proxy cannot fail to build");
        Self { cfg, client }
    }

    /// `POST {host}/api/svg?max_tokens=…` with the raw image bytes.
    ///
    /// The image is never logged here; the caller must not log it either.
    pub async fn render(&self, image: Vec<u8>) -> Result<Rendered, HostError> {
        let response = self
            .client
            .post(self.cfg.render_url())
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .timeout(self.cfg.request_timeout)
            .body(image)
            .send()
            .await
            .map_err(|err| HostError::Transport(err.to_string()))?;

        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .map_err(|err| HostError::Transport(err.to_string()))?;
        let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);

        if status.is_success() {
            let svg = body
                .get("svg")
                .and_then(Value::as_str)
                .ok_or_else(|| HostError::Shape("answer has no svg string".to_owned()))?;
            let seconds = body.get("seconds").and_then(Value::as_f64);
            let bytes = body.get("bytes").and_then(Value::as_u64);
            return Ok(Rendered {
                svg: svg.to_owned(),
                bytes,
                seconds,
            });
        }

        // The host's own error text is what a caller debugs; fall back to the
        // status and a trimmed body when the answer is not JSON.
        let error = body
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| {
                let text = String::from_utf8_lossy(&bytes);
                let text = text.trim();
                if text.is_empty() {
                    format!("host_status_{}", status.as_u16())
                } else {
                    text.to_owned()
                }
            });
        Err(HostError::Status(error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_errors_carry_the_hosts_words() {
        assert_eq!(
            HostError::Status("engine exploded".to_owned()).to_string(),
            "engine exploded"
        );
        assert!(
            HostError::Transport("connection refused".to_owned())
                .to_string()
                .starts_with("host_unreachable")
        );
    }
}
