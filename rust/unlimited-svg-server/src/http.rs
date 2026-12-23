//! The HTTP surface.
//!
//! Three contracts, deliberately small:
//!   * `GET /health` → `{"status":"ok","loaded":bool}` — unchanged from the
//!     Python server that has been answering on this port, so the launchd
//!     liveness check and the readme stay true.
//!   * `POST /api/svg` → raw image bytes in, the engine's JSON out. The body is
//!     accepted BOTH as raw bytes and as `multipart/form-data`; the latter is
//!     what an action engine with an upload slot can actually send.
//!   * `/health/live` and `/health/ready` — the mlx-inference-server pair.
//!     Ready is 200 for a loaded engine AND for an idle/reloading one (the
//!     engine reloads on demand inside the POST); 503 only for initial loading,
//!     a failed initial load, or an unreachable engine.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Query, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::time::{Instant, timeout};

use crate::config::{MAX_MAX_TOKENS, render_reserve};
use crate::engine::{Engine, EngineError, EngineState};

/// The default the host has always used for a full diagram.
const DEFAULT_MAX_TOKENS: u32 = 30_000;
/// Bounded hint for callers when the queue refuses a request. The engine uses
/// the same 30 s hint for a busy shared GPU lock.
const QUEUE_RETRY_AFTER_SECS: &str = "30";

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Engine>,
    /// One slot: the engine serves one SVG at a time and holds the whole
    /// quantised weight set. Callers queue here instead of inside Python.
    pub queue: Arc<Semaphore>,
    pub max_upload: usize,
    pub queue_timeout: Duration,
    /// End-to-end ceiling measured from request arrival: queue wait plus the
    /// engine's lock wait, reload and render.
    pub request_timeout: Duration,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/health/live", get(live))
        .route("/health/ready", get(ready))
        .route("/api/svg", post(svg))
        .layer(DefaultBodyLimit::max(state.max_upload))
        .with_state(state)
}

/// The committed contract. 200 always: `loaded` is the signal, and a probe that
/// reads only the status code must not confuse "starting", "idle" or "dead".
/// `loaded` stays truthful when the model is unloaded for idleness.
async fn health(State(app): State<AppState>) -> Json<Value> {
    Json(json!({ "status": "ok", "loaded": app.engine.is_loaded() }))
}

async fn live() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

/// Ready means the engine can serve a render: loaded, or idle/reloading and
/// reloading on demand. `loaded` remains truthful (false while idle). A 503
/// here is the initial weight load, a failed initial load (`error`, with the
/// engine's `loading_error`), or an unreachable engine, and is what keeps a
/// caller from paying the queue wait and getting `engine_not_loaded`.
async fn ready(State(app): State<AppState>) -> Response {
    let state = app.engine.state();
    let (code, status) = match state {
        EngineState::Loaded | EngineState::Idle | EngineState::Reloading => {
            (StatusCode::OK, "ready")
        }
        EngineState::InitialLoading => (StatusCode::SERVICE_UNAVAILABLE, "loading"),
        EngineState::Error => (StatusCode::SERVICE_UNAVAILABLE, "error"),
        EngineState::Unreachable => (StatusCode::SERVICE_UNAVAILABLE, "unreachable"),
    };
    let mut body = json!({
        "status": status,
        "loaded": state == EngineState::Loaded,
        "state": state.as_str(),
    });
    if state == EngineState::Error
        && let Some(error) = app.engine.loading_error()
    {
        body["loading_error"] = Value::String(error);
    }
    (code, Json(body)).into_response()
}

#[derive(Debug, Deserialize)]
struct SvgParams {
    max_tokens: Option<u32>,
    temperature: Option<f64>,
}

async fn svg(
    State(app): State<AppState>,
    Query(params): Query<SvgParams>,
    req: Request,
) -> Response {
    // The end-to-end budget starts at request arrival, not after the queue.
    let arrived = Instant::now();
    let max_tokens = params.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    let temperature = params.temperature.unwrap_or(0.0);

    if !(1..=MAX_MAX_TOKENS).contains(&max_tokens) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": format!("max_tokens must be between 1 and {MAX_MAX_TOKENS}")
            })),
        )
            .into_response();
    }
    let reserve = render_reserve(max_tokens);
    if reserve > app.request_timeout {
        return render_budget_exceeded(max_tokens, reserve, app.request_timeout);
    }

    let multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        });

    let image = if multipart {
        match image_part(req, app.max_upload).await {
            Ok(bytes) => bytes,
            Err(response) => return response,
        }
    } else {
        match axum::body::to_bytes(req.into_body(), app.max_upload).await {
            Ok(bytes) => bytes,
            Err(err) => {
                return (
                    StatusCode::PAYLOAD_TOO_LARGE,
                    Json(json!({ "error": format!("image body required (max {} bytes): {err}", app.max_upload) })),
                )
                    .into_response();
            }
        }
    };

    if image.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "image body required" })),
        )
            .into_response();
    }

    // Queue first, then call. The wait is bounded both by the configured queue
    // timeout and by what remains of the end-to-end budget after reserving the
    // estimated render, so a request that cannot fit never starts a render
    // behind its caller's timeout.
    let elapsed = arrived.elapsed();
    let remaining_total = app.request_timeout.saturating_sub(elapsed);
    if remaining_total < reserve {
        return render_budget_exceeded(max_tokens, reserve, remaining_total);
    }
    let queue_wait = app.queue_timeout.min(remaining_total - reserve);
    let permit = if queue_wait.is_zero() {
        match app.queue.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(tokio::sync::TryAcquireError::Closed) => return queue_error("queue_closed"),
            Err(tokio::sync::TryAcquireError::NoPermits) => {
                return queue_error("queue_timeout");
            }
        }
    } else {
        match timeout(queue_wait, app.queue.clone().acquire_owned()).await {
            Ok(Ok(permit)) => permit,
            Ok(Err(_)) => return queue_error("queue_closed"),
            Err(_) => return queue_error("queue_timeout"),
        }
    };

    let engine_budget = app.request_timeout.saturating_sub(arrived.elapsed());
    if engine_budget < reserve {
        drop(permit);
        return queue_error("queue_timeout");
    }
    let answer = app
        .engine
        .generate(image.to_vec(), max_tokens, temperature, engine_budget)
        .await;
    drop(permit);
    match answer {
        Ok((status, body)) => (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        )
            .into_response(),
        Err(err) => engine_error_response(err),
    }
}

/// The engine's own failure (a partial generation, a bad image) passes through
/// with its message intact: that text is what a caller debugs. `Retry-After`
/// from a busy engine is preserved for the caller instead of being dropped.
fn engine_error_response(err: EngineError) -> Response {
    match err {
        EngineError::NotLoaded => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "engine_not_loaded" })),
        )
            .into_response(),
        EngineError::Unreachable(detail) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": "engine_unreachable", "detail": detail })),
        )
            .into_response(),
        EngineError::Timeout(detail) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(json!({ "error": "engine_timeout", "detail": detail })),
        )
            .into_response(),
        EngineError::Upstream {
            status,
            body: detail,
            retry_after,
        } => {
            let body =
                serde_json::from_str(&detail).unwrap_or_else(|_| json!({ "error": detail.trim() }));
            let mut response = (
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(body),
            )
                .into_response();
            if let Some(value) = retry_after
                && let Ok(header_value) = HeaderValue::from_str(&value)
            {
                response
                    .headers_mut()
                    .insert(header::RETRY_AFTER, header_value);
            }
            response
        }
    }
}

fn queue_error(code: &'static str) -> Response {
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "error": code })),
    )
        .into_response();
    response.headers_mut().insert(
        header::RETRY_AFTER,
        HeaderValue::from_static(QUEUE_RETRY_AFTER_SECS),
    );
    response
}

fn render_budget_exceeded(max_tokens: u32, reserve: Duration, budget: Duration) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": "render_budget_exceeded",
            "detail": format!(
                "max_tokens={max_tokens} reserves {:.1}s but only {:.1}s of request budget remains",
                reserve.as_secs_f64(),
                budget.as_secs_f64()
            ),
        })),
    )
        .into_response()
}

/// The first byte-carrying part, preferring the one named `file`.
async fn image_part(req: Request, max_upload: usize) -> Result<Bytes, Response> {
    let mut multipart = Multipart::from_request(req, &()).await.map_err(|err| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("multipart: {err}") })),
        )
            .into_response()
    })?;
    let mut candidate: Option<Bytes> = None;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(err) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("multipart: {err}") })),
                )
                    .into_response());
            }
        };
        let name = field.name().map(str::to_owned);
        let bytes = match field.bytes().await {
            Ok(bytes) => bytes,
            Err(err) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("multipart: {err}") })),
                )
                    .into_response());
            }
        };
        if name.as_deref() == Some("file") {
            candidate = Some(bytes);
            break;
        }
        if candidate.is_none() {
            candidate = Some(bytes);
        }
    }
    let image = candidate.ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "multipart body has no file part" })),
        )
            .into_response()
    })?;
    if image.len() > max_upload {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "error": format!("image exceeds {max_upload} bytes") })),
        )
            .into_response());
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn engine_timeout_maps_to_504_and_upstream_preserves_retry_after() {
        let timeout = engine_error_response(EngineError::Timeout("slow".into()));
        assert_eq!(timeout.status(), StatusCode::GATEWAY_TIMEOUT);

        let busy = engine_error_response(EngineError::Upstream {
            status: 503,
            body: r#"{"error":"gpu busy"}"#.into(),
            retry_after: Some("30".into()),
        });
        assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            busy.headers()
                .get(header::RETRY_AFTER)
                .unwrap()
                .to_str()
                .unwrap(),
            "30"
        );
    }

    #[test]
    fn queue_error_is_bounded_503_with_retry_after() {
        let response = queue_error("queue_timeout");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response
                .headers()
                .get(header::RETRY_AFTER)
                .unwrap()
                .to_str()
                .unwrap(),
            "30"
        );
    }
}
