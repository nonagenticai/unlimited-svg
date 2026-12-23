//! The front's contract, against a stub engine on a real loopback socket.
//!
//! No MLX, no model, no child process: the engine boundary is the seam.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use unlimited_svg_server::config::{Config, MAX_MAX_TOKENS, render_reserve};
use unlimited_svg_server::engine::{Engine, EngineError, EngineState};
use unlimited_svg_server::http::{AppState, router};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nnot-really-a-png-but-bytes-are-bytes";

fn config(engine_url: String) -> Arc<Config> {
    config_with_limits(engine_url, Duration::from_secs(900), Duration::from_secs(5))
}

fn config_with_limits(
    engine_url: String,
    request_timeout: Duration,
    queue_timeout: Duration,
) -> Arc<Config> {
    Arc::new(Config {
        port: 0,
        engine_url,
        engine_bin: "/bin/true".into(),
        engine_script: "engine".into(),
        // No child: the stub is already listening.
        engine_spawn: false,
        ready_timeout: Duration::from_secs(2),
        request_timeout,
        queue_timeout,
        max_upload: 1024 * 1024,
    })
}

type SvgFailure = Option<(u16, Option<String>, Value)>;

#[derive(Clone)]
struct StubState {
    health: Arc<Mutex<Value>>,
    posts: Arc<AtomicUsize>,
    health_delay: Arc<Mutex<Option<Duration>>>,
    svg_delay: Arc<Mutex<Option<Duration>>>,
    svg_failure: Arc<Mutex<SvgFailure>>,
}

struct StubEngine {
    url: String,
    health: Arc<Mutex<Value>>,
    posts: Arc<AtomicUsize>,
    health_delay: Arc<Mutex<Option<Duration>>>,
    svg_delay: Arc<Mutex<Option<Duration>>>,
    svg_failure: Arc<Mutex<SvgFailure>>,
}

/// A stub engine whose `/health` body a test can change between probes, and
/// which counts POSTs so forwarding can be asserted.
async fn spawn_stub(health_body: Value) -> StubEngine {
    let health_state = Arc::new(Mutex::new(health_body));
    let post_count = Arc::new(AtomicUsize::new(0));
    let health_delay = Arc::new(Mutex::new(None));
    let svg_delay = Arc::new(Mutex::new(None));
    let svg_failure = Arc::new(Mutex::new(None));

    async fn health_handler(State(stub): State<StubState>) -> Json<Value> {
        let body = stub.health.lock().unwrap().clone();
        let delay = *stub.health_delay.lock().unwrap();
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
        Json(body)
    }
    async fn svg_handler(
        State(stub): State<StubState>,
        Query(query): Query<BTreeMap<String, String>>,
        body: Bytes,
    ) -> Response {
        stub.posts.fetch_add(1, Ordering::SeqCst);
        let delay = *stub.svg_delay.lock().unwrap();
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
        if let Some((status, retry_after, body)) = stub.svg_failure.lock().unwrap().clone() {
            let mut response = (
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(body),
            )
                .into_response();
            if let Some(value) = retry_after {
                response
                    .headers_mut()
                    .insert(header::RETRY_AFTER, HeaderValue::from_str(&value).unwrap());
            }
            return response;
        }
        Json(json!({
            "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\"/>",
            "bytes": body.len(),
            "seconds": 0.1,
            "query": query,
            "content_type": "seen",
        }))
        .into_response()
    }
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/api/svg", post(svg_handler))
        .with_state(StubState {
            health: Arc::clone(&health_state),
            posts: Arc::clone(&post_count),
            health_delay: Arc::clone(&health_delay),
            svg_delay: Arc::clone(&svg_delay),
            svg_failure: Arc::clone(&svg_failure),
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    StubEngine {
        url: format!("http://{addr}"),
        health: health_state,
        posts: post_count,
        health_delay,
        svg_delay,
        svg_failure,
    }
}

impl StubEngine {
    fn set_health(&self, body: Value) {
        *self.health.lock().unwrap() = body;
    }

    fn set_health_delay(&self, delay: Option<Duration>) {
        *self.health_delay.lock().unwrap() = delay;
    }

    fn set_svg_delay(&self, delay: Option<Duration>) {
        *self.svg_delay.lock().unwrap() = delay;
    }

    fn fail_with(&self, status: StatusCode, retry_after: Option<&str>, body: Value) {
        *self.svg_failure.lock().unwrap() =
            Some((status.as_u16(), retry_after.map(str::to_owned), body));
    }

    fn posts(&self) -> usize {
        self.posts.load(Ordering::SeqCst)
    }
}

/// A stub engine that echoes back what it was asked, so the test can see the
/// query and the body the front forwarded.
async fn stub_engine() -> String {
    spawn_stub(json!({ "status": "ok", "loaded": true }))
        .await
        .url
}

async fn app_against(engine_url: String) -> (axum::Router, Arc<Engine>) {
    app_against_config(config(engine_url)).await
}

async fn app_against_config(cfg: Arc<Config>) -> (axum::Router, Arc<Engine>) {
    let engine = Arc::new(Engine::new(Arc::clone(&cfg)));
    let state = AppState {
        engine: Arc::clone(&engine),
        queue: Arc::new(tokio::sync::Semaphore::new(1)),
        max_upload: cfg.max_upload,
        queue_timeout: cfg.queue_timeout,
        request_timeout: cfg.request_timeout,
    };
    (router(state), engine)
}

async fn body_json(response: axum::response::Response) -> (StatusCode, Value) {
    let (status, _, body) = response_json(response).await;
    (status, body)
}

async fn response_json(response: axum::response::Response) -> (StatusCode, HeaderMap, Value) {
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, headers, serde_json::from_slice(&bytes).unwrap())
}

async fn get_json(app: &axum::Router, uri: &str) -> (StatusCode, Value) {
    body_json(
        app.clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await
}

async fn post_uri(app: &axum::Router, uri: &str) -> (StatusCode, HeaderMap, Value) {
    response_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header(header::CONTENT_TYPE, "image/png")
                    .body(Body::from(PNG))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await
}

async fn post_svg(app: &axum::Router) -> (StatusCode, Value) {
    let (status, _, body) = post_uri(app, "/api/svg?max_tokens=64&temperature=0").await;
    (status, body)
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
    let (status, body) = get_json(&app, "/health/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body,
        json!({ "status": "loading", "loaded": false, "state": "loading" })
    );

    engine.refresh().await;

    let (status, body) = get_json(&app, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({ "status": "ok", "loaded": true }));

    let (status, body) = get_json(&app, "/health/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({ "status": "ready", "loaded": true, "state": "loaded" })
    );
}

#[tokio::test]
async fn loading_to_loaded_to_idle_transitions_and_idle_posts_are_forwarded() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": false, "state": "loading" })).await;
    let (app, engine) = app_against(stub.url.clone()).await;

    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::InitialLoading);
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "status": "loading", "loaded": false, "state": "loading" })
        )
    );
    let (status, body) = post_svg(&app).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "engine_not_loaded");
    assert_eq!(stub.posts(), 0, "initial loading must not forward the POST");

    stub.set_health(json!({ "status": "ok", "loaded": true, "state": "loaded" }));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": true, "state": "loaded" })
        )
    );

    stub.set_health(json!({ "status": "ok", "loaded": false, "state": "idle" }));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Idle);
    assert_eq!(
        get_json(&app, "/health").await,
        (StatusCode::OK, json!({ "status": "ok", "loaded": false }))
    );
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": false, "state": "idle" })
        )
    );

    let (status, body) = post_svg(&app).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["bytes"], PNG.len());
    assert_eq!(
        stub.posts(),
        1,
        "a POST while idle reaches the engine to reload"
    );
}

#[tokio::test]
async fn reloading_is_ready_and_forwards_posts() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let (app, engine) = app_against(stub.url.clone()).await;
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);

    stub.set_health(json!({ "status": "ok", "loaded": false, "state": "loading" }));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Reloading);
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": false, "state": "reloading" })
        )
    );

    let (status, body) = post_svg(&app).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["bytes"], PNG.len());
    assert_eq!(stub.posts(), 1);
}

#[tokio::test]
async fn a_failed_idle_reload_is_still_ready_and_retries_on_the_next_post() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let (app, engine) = app_against(stub.url.clone()).await;
    engine.refresh().await;

    stub.set_health(json!({ "status": "ok", "loaded": false, "state": "error" }));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Idle);
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": false, "state": "idle" })
        )
    );
    let (status, body) = post_svg(&app).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["bytes"], PNG.len());
    assert_eq!(stub.posts(), 1);
}

#[tokio::test]
async fn an_engine_without_a_state_field_still_drives_readiness() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": false })).await;
    let (app, engine) = app_against(stub.url.clone()).await;
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::InitialLoading);
    let (status, _) = get_json(&app, "/health/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

    stub.set_health(json!({ "status": "ok", "loaded": true }));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": true, "state": "loaded" })
        )
    );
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
    let budget: f64 = body["query"]["request_timeout_s"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(budget > 0.0 && budget <= 900.0);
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
    let (app, engine) = app_against("http://127.0.0.1:1".to_owned()).await;
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Unreachable);

    assert_eq!(
        get_json(&app, "/health").await,
        (StatusCode::OK, json!({ "status": "ok", "loaded": false }))
    );
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "status": "unreachable", "loaded": false, "state": "unreachable" })
        )
    );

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

#[test]
fn an_idle_engine_is_the_only_new_state_that_accepts_requests() {
    assert!(EngineState::Loaded.can_forward());
    assert!(EngineState::Idle.can_forward());
    assert!(EngineState::Reloading.can_forward());
    assert!(!EngineState::InitialLoading.can_forward());
    assert!(!EngineState::Unreachable.can_forward());
    assert!(!EngineState::Error.can_forward());
    // `EngineError::NotLoaded` remains the contract string for the two
    // non-forwardable states.
    assert_eq!(EngineError::NotLoaded.to_string(), "engine_not_loaded");
}

#[tokio::test]
async fn an_initial_load_error_surfaces_loading_error_and_503_until_recovered() {
    let stub = spawn_stub(json!({
        "status": "ok",
        "loaded": false,
        "state": "error",
        "loading_error": "weights missing",
    }))
    .await;
    let (app, engine) = app_against(stub.url.clone()).await;

    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Error);
    assert_eq!(engine.loading_error().as_deref(), Some("weights missing"));
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "status": "error",
                "loaded": false,
                "state": "error",
                "loading_error": "weights missing",
            })
        )
    );
    // An engine whose first load failed is not a forwardable idle engine.
    let (status, body) = post_svg(&app).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "engine_not_loaded");
    assert_eq!(stub.posts(), 0);

    // A later successful load clears the error and becomes ready.
    stub.set_health(json!({ "status": "ok", "loaded": true, "state": "loaded" }));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);
    assert!(engine.loading_error().is_none());
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": true, "state": "loaded" })
        )
    );
}

#[tokio::test]
async fn a_probe_timeout_keeps_the_previous_state() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let (app, engine) = app_against(stub.url.clone()).await;
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);

    // Longer than the front's 2s probe budget: the probe times out and must
    // keep the state instead of demoting a loaded engine.
    stub.set_health_delay(Some(Duration::from_secs(5)));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);
    assert_eq!(
        get_json(&app, "/health/ready").await,
        (
            StatusCode::OK,
            json!({ "status": "ready", "loaded": true, "state": "loaded" })
        )
    );
}

#[tokio::test]
async fn an_engine_request_timeout_is_engine_timeout_not_unreachable() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    stub.set_svg_delay(Some(Duration::from_millis(500)));
    let cfg = config(stub.url.clone());
    let engine = Engine::new(Arc::clone(&cfg));
    engine.refresh().await;
    assert_eq!(engine.state(), EngineState::Loaded);

    let err = engine
        .generate(PNG.to_vec(), 64, 0.0, Duration::from_millis(100))
        .await
        .unwrap_err();
    assert!(matches!(err, EngineError::Timeout(_)));
    assert_eq!(
        stub.posts(),
        1,
        "the request reached the engine before timing out"
    );
}

#[tokio::test]
async fn how_many_tokens_cannot_exceed_the_limit() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let (app, engine) = app_against(stub.url.clone()).await;
    engine.refresh().await;

    let uri = format!("/api/svg?max_tokens={}&temperature=0", MAX_MAX_TOKENS + 1);
    let (status, _, body) = post_uri(&app, &uri).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("max_tokens"));
    assert_eq!(
        stub.posts(),
        0,
        "an oversized request never reaches the engine"
    );
}

#[tokio::test]
async fn a_render_estimate_that_exceeds_the_request_timeout_is_refused() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let cfg = config_with_limits(
        stub.url.clone(),
        Duration::from_secs(600),
        Duration::from_secs(5),
    );
    let (app, engine) = app_against_config(cfg).await;
    engine.refresh().await;

    assert!(render_reserve(MAX_MAX_TOKENS) > Duration::from_secs(600));
    let uri = format!("/api/svg?max_tokens={MAX_MAX_TOKENS}&temperature=0");
    let (status, _, body) = post_uri(&app, &uri).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "render_budget_exceeded");
    assert_eq!(stub.posts(), 0, "no orphan render is started");
}

#[tokio::test]
async fn queue_timeout_is_503_with_retry_after() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let cfg = config_with_limits(
        stub.url.clone(),
        Duration::from_secs(900),
        Duration::from_millis(50),
    );
    let engine = Arc::new(Engine::new(Arc::clone(&cfg)));
    let queue = Arc::new(tokio::sync::Semaphore::new(1));
    let _held = queue.clone().acquire_owned().await.unwrap();
    let state = AppState {
        engine: Arc::clone(&engine),
        queue,
        max_upload: cfg.max_upload,
        queue_timeout: cfg.queue_timeout,
        request_timeout: cfg.request_timeout,
    };
    let app = router(state);
    engine.refresh().await;

    let (status, headers, body) = post_uri(&app, "/api/svg?max_tokens=64&temperature=0").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        headers.get(header::RETRY_AFTER).unwrap().to_str().unwrap(),
        "30"
    );
    assert_eq!(body["error"], "queue_timeout");
    assert_eq!(stub.posts(), 0);
}

#[tokio::test]
async fn queue_closed_is_503_with_retry_after() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let cfg = config(stub.url.clone());
    let engine = Arc::new(Engine::new(Arc::clone(&cfg)));
    let queue = Arc::new(tokio::sync::Semaphore::new(1));
    queue.close();
    let state = AppState {
        engine: Arc::clone(&engine),
        queue,
        max_upload: cfg.max_upload,
        queue_timeout: cfg.queue_timeout,
        request_timeout: cfg.request_timeout,
    };
    let app = router(state);
    engine.refresh().await;

    let (status, headers, body) = post_uri(&app, "/api/svg?max_tokens=64&temperature=0").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        headers.get(header::RETRY_AFTER).unwrap().to_str().unwrap(),
        "30"
    );
    assert_eq!(body["error"], "queue_closed");
}

#[tokio::test]
async fn queue_wait_is_subtracted_from_the_budget_sent_to_the_engine() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let cfg = config_with_limits(
        stub.url.clone(),
        Duration::from_secs(900),
        Duration::from_secs(300),
    );
    let engine = Arc::new(Engine::new(Arc::clone(&cfg)));
    let queue = Arc::new(tokio::sync::Semaphore::new(1));
    let held = queue.clone().acquire_owned().await.unwrap();
    let state = AppState {
        engine: Arc::clone(&engine),
        queue,
        max_upload: cfg.max_upload,
        queue_timeout: cfg.queue_timeout,
        request_timeout: cfg.request_timeout,
    };
    let app = router(state);
    engine.refresh().await;

    let handle =
        tokio::spawn(async move { post_uri(&app, "/api/svg?max_tokens=64&temperature=0").await });
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(held);
    let (status, _, body) = handle.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let budget: f64 = body["query"]["request_timeout_s"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(budget <= 900.0);
    assert!(
        budget <= 899.95,
        "the queue wait must reduce the remaining engine budget, got {budget}"
    );
}

#[tokio::test]
async fn engine_retry_after_passes_through_the_front() {
    let stub = spawn_stub(json!({ "status": "ok", "loaded": true, "state": "loaded" })).await;
    let (app, engine) = app_against(stub.url.clone()).await;
    engine.refresh().await;
    stub.fail_with(
        StatusCode::SERVICE_UNAVAILABLE,
        Some("30"),
        json!({ "error": "gpu busy" }),
    );

    let (status, headers, body) = post_uri(&app, "/api/svg?max_tokens=64&temperature=0").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        headers.get(header::RETRY_AFTER).unwrap().to_str().unwrap(),
        "30"
    );
    assert_eq!(body["error"], "gpu busy");
}
