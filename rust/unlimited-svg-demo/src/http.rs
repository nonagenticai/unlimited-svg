//! The HTTP surface.
//!
//! Three contracts, all unversioned like the rest of the estate:
//!   * `POST /api/demo/svg` — image in (multipart `file` part or raw body),
//!     202 with the job's id and queue position. The render happens in the
//!     background; the caller polls.
//!   * `GET /api/demo/jobs/{id}` — the job's status and, when done, its SVG.
//!   * `DELETE /api/demo/jobs/{id}` — cancel a job that has not started.
//!   * `GET /health` — `{"status":"ok","queued":n,"in_flight":bool,
//!     "enabled":bool}`, 200 in every state; the fields are the signal.
//!
//! The client IP is `X-Forwarded-For`'s first entry (the ingress sets it) and
//! the socket address otherwise; see `config` for the trust boundary.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{ConnectInfo, DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use crate::config::Config;
use crate::jobs::{Cancelled, Demo, Refused};

#[derive(Clone)]
pub struct AppState {
    pub demo: Arc<Demo>,
    pub cfg: Arc<Config>,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/api/demo/svg", post(submit))
        .route("/api/demo/jobs/{id}", get(job).delete(cancel))
        .layer(DefaultBodyLimit::max(state.cfg.max_upload))
        .with_state(state)
}

async fn health(State(app): State<AppState>) -> Json<serde_json::Value> {
    let (queued, in_flight) = app.demo.snapshot();
    Json(json!({
        "status": "ok",
        "queued": queued,
        "in_flight": in_flight,
        "enabled": app.cfg.enabled,
    }))
}

async fn submit(State(app): State<AppState>, req: Request) -> Response {
    if !app.cfg.enabled {
        return error(StatusCode::SERVICE_UNAVAILABLE, "disabled");
    }
    let ip = client_ip(&req);
    let image = match image_body(req, app.cfg.max_upload).await {
        Ok(image) => image,
        Err(response) => return response,
    };
    if image.is_empty() {
        return error(StatusCode::BAD_REQUEST, "image body required");
    }
    match app.demo.submit(&ip, image.to_vec()) {
        Ok((id, accepted)) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "job_id": id,
                "position": accepted.position,
                "queue_depth": accepted.queue_depth,
            })),
        )
            .into_response(),
        Err(Refused::QueueFull) => error(StatusCode::TOO_MANY_REQUESTS, "queue_full"),
        Err(Refused::RateLimited) => error(StatusCode::TOO_MANY_REQUESTS, "rate_limited"),
    }
}

async fn job(
    State(app): State<AppState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !app.cfg.enabled {
        return error(StatusCode::SERVICE_UNAVAILABLE, "disabled");
    }
    match app.demo.view(&id) {
        Some(view) => Json(json!({
            "status": view.status,
            "position": view.position,
            "svg": view.svg,
            "seconds": view.seconds,
            "error": view.error,
        }))
        .into_response(),
        None => error(StatusCode::NOT_FOUND, "not_found"),
    }
}

async fn cancel(
    State(app): State<AppState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if !app.cfg.enabled {
        return error(StatusCode::SERVICE_UNAVAILABLE, "disabled");
    }
    match app.demo.cancel(&id) {
        Cancelled::Cancelled => Json(json!({ "status": "cancelled" })).into_response(),
        Cancelled::Rendering => error(StatusCode::CONFLICT, "rendering"),
        Cancelled::Finished => error(StatusCode::CONFLICT, "finished"),
        Cancelled::Missing => error(StatusCode::NOT_FOUND, "not_found"),
    }
}

/// The client address the rate limits are keyed on.
///
/// `X-Forwarded-For` is trusted because the only listener that can reach this
/// socket is the estate ingress, which overwrites the header. The socket
/// address is the fallback for a direct call in development.
fn client_ip(req: &Request) -> String {
    if let Some(first) = req
        .headers()
        .get("x-forwarded-for")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(',').next())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return first.to_owned();
    }
    req.extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|info| info.0.ip().to_string())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// The first byte-carrying part, preferring the one named `file`; the raw
/// body when the request is not multipart. The same two shapes the host
/// accepts, because the demo page is filled by the same kind of upload slot.
async fn image_body(req: Request, max_upload: usize) -> Result<axum::body::Bytes, Response> {
    let multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        });

    if !multipart {
        return match axum::body::to_bytes(req.into_body(), max_upload).await {
            Ok(bytes) => Ok(bytes),
            Err(err) => Err(error(
                StatusCode::PAYLOAD_TOO_LARGE,
                &format!("image body required (max {max_upload} bytes): {err}"),
            )),
        };
    }

    let mut multipart = Multipart::from_request(req, &())
        .await
        .map_err(|err| error(StatusCode::BAD_REQUEST, &format!("multipart: {err}")))?;
    let mut candidate = None;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(err) => return Err(error(StatusCode::BAD_REQUEST, &format!("multipart: {err}"))),
        };
        let name = field.name().map(str::to_owned);
        let bytes = match field.bytes().await {
            Ok(bytes) => bytes,
            Err(err) => return Err(error(StatusCode::BAD_REQUEST, &format!("multipart: {err}"))),
        };
        if name.as_deref() == Some("file") {
            candidate = Some(bytes);
            break;
        }
        if candidate.is_none() {
            candidate = Some(bytes);
        }
    }
    let image = candidate
        .ok_or_else(|| error(StatusCode::BAD_REQUEST, "multipart body has no file part"))?;
    if image.len() > max_upload {
        return Err(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("image exceeds {max_upload} bytes"),
        ));
    }
    Ok(image)
}

/// Every refusal is `{"error":"<code>"}` with the code as the whole story,
/// so the demo page can branch on it without parsing prose.
fn error(status: StatusCode, code: &str) -> Response {
    (status, Json(json!({ "error": code }))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;

    fn request_with(headers: &[(&str, &str)]) -> Request {
        let mut builder = Request::builder().uri("/api/demo/svg");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        builder.body(Body::empty()).unwrap()
    }

    #[test]
    fn forwarded_for_wins_and_the_first_entry_is_used() {
        let req = request_with(&[("x-forwarded-for", "203.0.113.9, 198.51.100.1")]);
        assert_eq!(client_ip(&req), "203.0.113.9");
    }

    #[test]
    fn no_forwarded_for_falls_back_to_unknown_without_a_socket() {
        assert_eq!(client_ip(&request_with(&[])), "unknown");
    }
}
