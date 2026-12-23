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
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::time::timeout;

use crate::engine::{Engine, EngineError, EngineState};

/// The default the host has always used for a full diagram.
const DEFAULT_MAX_TOKENS: u32 = 30_000;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Engine>,
    /// One slot: the engine serves one SVG at a time and holds the whole
    /// quantised weight set. Callers queue here instead of inside Python.
    pub queue: Arc<Semaphore>,
    pub max_upload: usize,
    pub queue_timeout: Duration,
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
    let max_tokens = params.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    let temperature = params.temperature.unwrap_or(0.0);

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

    // Queue first, then call: a request that cannot get the slot in time must
    // not start a 900-second render behind it.
    let permit = match timeout(app.queue_timeout, app.queue.clone().acquire_owned()).await {
        Ok(Ok(permit)) => permit,
        Ok(Err(_)) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "error": "queue_closed" })),
            )
                .into_response();
        }
        Err(_) => {
            return (
                StatusCode::GATEWAY_TIMEOUT,
                Json(json!({ "error": "queue_timeout" })),
            )
                .into_response();
        }
    };

    let answer = app
        .engine
        .generate(image.to_vec(), max_tokens, temperature)
        .await;
    drop(permit);
    match answer {
        Ok((status, body)) => (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(body),
        )
            .into_response(),
        Err(EngineError::NotLoaded) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "engine_not_loaded" })),
        )
            .into_response(),
        Err(EngineError::Unreachable(detail)) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": "engine_unreachable", "detail": detail })),
        )
            .into_response(),
        Err(EngineError::Timeout(detail)) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(json!({ "error": "engine_timeout", "detail": detail })),
        )
            .into_response(),
        // The engine's own failure (a partial generation, a bad image) passes
        // through with its message intact: that text is what a caller debugs.
        Err(EngineError::Upstream(status, detail)) => {
            let body =
                serde_json::from_str(&detail).unwrap_or_else(|_| json!({ "error": detail.trim() }));
            (
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(body),
            )
                .into_response()
        }
    }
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
