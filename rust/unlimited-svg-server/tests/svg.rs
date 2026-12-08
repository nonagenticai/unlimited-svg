//! The front's contract, against a stub engine on a real loopback socket.
//!
//! No MLX, no model, no child process: the engine boundary is the seam.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::Query;
use axum::http::{Request, StatusCode, header};
use axum::routing::{get, post};
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use unlimited_svg_server::config::Config;
use unlimited_svg_server::engine::Engine;
use unlimited_svg_server::http::{AppState, router};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nnot-really-a-png-but-bytes-are-bytes";

fn config(engine_url: String) -> Arc<Config> {
    Arc::new(Config {
        port: 0,
        engine_url,
        engine_bin: "/bin/true".into(),
        engine_script: "engine".into(),
        // No child: the stub is already listening.
        engine_spawn: false,
        ready_timeout: Duration::from_secs(2),
        request_timeout: Duration::from_secs(5),
        queue_timeout: Duration::from_secs(5),
        max_upload: 1024 * 1024,
    })
}

/// A stub engine that echoes back what it was asked, so the test can see the
/// query and the body the front forwarded.
async fn stub_engine() -> String {
    async fn health() -> Json<Value> {
        Json(json!({ "status": "ok", "loaded": true }))
    }
    async fn svg(Query(query): Query<BTreeMap<String, String>>, body: Bytes) -> Json<Value> {
        Json(json!({
            "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\"/>",
            "bytes": body.len(),
            "seconds": 0.1,
            "query": query,
            "content_type": "seen",
        }))
    }
    let app = Router::new()
        .route("/health", get(health))
        .route("/api/svg", post(svg));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

async fn app_against(engine_url: String) -> (axum::Router, Arc<Engine>) {
    let cfg = config(engine_url);
    let engine = Arc::new(Engine::new(Arc::clone(&cfg)));
    let state = AppState {
        engine: Arc::clone(&engine),
        queue: Arc::new(tokio::sync::Semaphore::new(1)),
        max_upload: cfg.max_upload,
        queue_timeout: cfg.queue_timeout,
    };
    (router(state), engine)
}

async fn body_json(response: axum::response::Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn health_reports_the_contract_before_and_after_the_engine_is_loaded() {
    let (app, engine) = app_against(stub_engine().await).await;

    let (status, body) = body_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({ "status": "ok", "loaded": false }));

    // Readiness is the half a probe must read: the front answers `/health` with
    // 200 before the weights are resident, so only 503 -> 200 distinguishes a
    // loading engine from a loaded one.
    let (status, body) = body_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, json!({ "status": "loading", "loaded": false }));

    engine.refresh().await;

    let (status, body) = body_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({ "status": "ok", "loaded": true }));

    let (status, _) = body_json(
        app.oneshot(
            Request::builder()
                .uri("/health/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn a_raw_body_is_forwarded_with_the_query_intact() {
    let (app, engine) = app_against(stub_engine().await).await;
    engine.refresh().await;

    let (status, body) = body_json(
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/svg?max_tokens=64&temperature=0.25")
                .header(header::CONTENT_TYPE, "image/png")
                .body(Body::from(PNG))
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["bytes"], PNG.len());
    assert_eq!(body["query"]["max_tokens"], "64");
    assert_eq!(body["query"]["temperature"], "0.25");
}

#[tokio::test]
async fn a_multipart_upload_is_unwrapped_to_the_same_raw_body() {
    let (app, engine) = app_against(stub_engine().await).await;
    engine.refresh().await;

    let boundary = "----unlimited-svg-test";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"in.png\"\r\n\
             Content-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(PNG);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let (status, answer) = body_json(
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/svg")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        answer["bytes"],
        PNG.len(),
        "the part is forwarded unencoded"
    );
}

#[tokio::test]
async fn a_multipart_upload_prefers_the_part_named_file() {
    let (app, engine) = app_against(stub_engine().await).await;
    engine.refresh().await;

    // A form can carry several parts; an action engine's upload slot is the
    // part named `file`, so an earlier, unrelated part must not be rendered.
    let boundary = "----unlimited-svg-preference";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"note\"\r\n\r\n\
             not an image\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"in.png\"\r\n\
             Content-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(PNG);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let (status, answer) = body_json(
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/svg")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["bytes"], PNG.len(), "the file part is the image");
}

#[tokio::test]
async fn a_large_document_is_refused_without_reaching_the_engine() {
    let (app, _engine) = app_against(stub_engine().await).await;
    let oversized = vec![0u8; 2 * 1024 * 1024];

    let (status, body) = body_json(
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/svg")
                .body(Body::from(oversized))
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("image body required")
    );
}

#[tokio::test]
async fn an_unloaded_engine_is_503_and_never_a_false_success() {
    // A URL nothing listens on: the engine was never started.
    let (app, _engine) = app_against("http://127.0.0.1:1".to_owned()).await;

    let (status, body) = body_json(
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/svg")
                .body(Body::from(PNG))
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "engine_not_loaded");
}
