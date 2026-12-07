//! The demo contract, through the router, against a stub host on a real
//! loopback socket. No host weights, no cluster: the host boundary is the
//! seam, exactly as in the server's own suite.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use axum::routing::post;
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use unlimited_svg_demo::config::Config;
use unlimited_svg_demo::host::Host;
use unlimited_svg_demo::http::{AppState, router};
use unlimited_svg_demo::jobs::Demo;

const SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\"><rect/></svg>";
const PNG: &[u8] = b"\x89PNG\r\n\x1a\nnot-really-a-png-but-bytes-are-bytes";

#[derive(Clone)]
struct StubHandle {
    delay: Arc<AtomicU64>,
    fail: Arc<AtomicBool>,
}

impl StubHandle {
    fn set_delay(&self, millis: u64) {
        self.delay.store(millis, Ordering::SeqCst);
    }

    fn fail(&self) {
        self.fail.store(true, Ordering::SeqCst);
    }
}

/// A stub host answering `POST /api/svg`. It can be slow (so a second job is
/// observably queued) and it can fail with the host's own `error` text.
async fn stub_host() -> (String, StubHandle) {
    #[derive(Clone)]
    struct Stub {
        delay: Arc<AtomicU64>,
        fail: Arc<AtomicBool>,
    }

    async fn svg(
        axum::extract::State(stub): axum::extract::State<Stub>,
        body: axum::body::Bytes,
    ) -> (StatusCode, Json<Value>) {
        let millis = stub.delay.load(Ordering::SeqCst);
        if millis > 0 {
            tokio::time::sleep(Duration::from_millis(millis)).await;
        }
        if stub.fail.load(Ordering::SeqCst) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "engine exploded" })),
            );
        }
        (
            StatusCode::OK,
            Json(json!({ "svg": SVG, "bytes": body.len(), "seconds": 0.25 })),
        )
    }

    let handle = StubHandle {
        delay: Arc::new(AtomicU64::new(0)),
        fail: Arc::new(AtomicBool::new(false)),
    };
    let app = Router::new().route("/api/svg", post(svg)).with_state(Stub {
        delay: Arc::clone(&handle.delay),
        fail: Arc::clone(&handle.fail),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), handle)
}

fn config(host_url: String, queue_depth: usize, per_ip: u32, ttl: Duration) -> Arc<Config> {
    Arc::new(Config {
        port: 0,
        enabled: true,
        queue_depth,
        jobs_per_ip_hour: per_ip,
        result_ttl: ttl,
        host_url,
        max_tokens: 30_000,
        request_timeout: Duration::from_secs(5),
        max_upload: 1024 * 1024,
    })
}

fn app_with(cfg: Arc<Config>) -> Router {
    let host = Arc::new(Host::new(Arc::clone(&cfg)));
    let (demo, rx) = Demo::new(Arc::clone(&cfg), host);
    demo.start(rx);
    router(AppState { demo, cfg })
}

fn with_ip(builder: axum::http::request::Builder, ip: &str) -> axum::http::request::Builder {
    builder.header("x-forwarded-for", ip)
}

async fn body_json(response: axum::response::Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, value)
}

async fn submit_raw(app: &Router, ip: &str, body: &[u8]) -> (StatusCode, Value) {
    let request = with_ip(
        Request::builder()
            .method("POST")
            .uri("/api/demo/svg")
            .header(header::CONTENT_TYPE, "application/octet-stream"),
        ip,
    )
    .body(Body::from(body.to_vec()))
    .unwrap();
    body_json(app.clone().oneshot(request).await.unwrap()).await
}

async fn submit_multipart(app: &Router, ip: &str, body: &[u8]) -> (StatusCode, Value) {
    let boundary = "----demo-test-boundary";
    let mut payload = Vec::new();
    payload.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    payload.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"image.png\"\r\n",
    );
    payload.extend_from_slice(b"Content-Type: image/png\r\n\r\n");
    payload.extend_from_slice(body);
    payload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let request = with_ip(
        Request::builder()
            .method("POST")
            .uri("/api/demo/svg")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            ),
        ip,
    )
    .body(Body::from(payload))
    .unwrap();
    body_json(app.clone().oneshot(request).await.unwrap()).await
}

async fn get_job(app: &Router, ip: &str, id: &str) -> (StatusCode, Value) {
    let request = with_ip(Request::builder().uri(format!("/api/demo/jobs/{id}")), ip)
        .body(Body::empty())
        .unwrap();
    body_json(app.clone().oneshot(request).await.unwrap()).await
}

async fn delete_job(app: &Router, ip: &str, id: &str) -> (StatusCode, Value) {
    let request = with_ip(
        Request::builder()
            .method("DELETE")
            .uri(format!("/api/demo/jobs/{id}")),
        ip,
    )
    .body(Body::empty())
    .unwrap();
    body_json(app.clone().oneshot(request).await.unwrap()).await
}

/// Poll until the job reaches `wanted`; fails the test with the last answer
/// after ~5 s.
async fn wait_for(app: &Router, ip: &str, id: &str, wanted: &str) -> Value {
    let mut last = Value::Null;
    for _ in 0..250 {
        let (status, body) = get_job(app, ip, id).await;
        assert_eq!(status, StatusCode::OK, "poll failed: {body}");
        if body["status"] == wanted {
            return body;
        }
        last = body;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("job {id} never reached {wanted}; last answer {last}");
}

#[tokio::test]
async fn multipart_submit_then_poll_answers_the_svg() {
    let (host_url, _stub) = stub_host().await;
    let app = app_with(config(host_url, 4, 3, Duration::from_secs(900)));

    let (status, body) = submit_multipart(&app, "198.51.100.7", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    assert!(body["job_id"].as_str().is_some_and(|id| id.len() >= 32));
    assert_eq!(body["position"], json!(1));
    assert_eq!(body["queue_depth"], json!(1));

    let id = body["job_id"].as_str().unwrap();
    let done = wait_for(&app, "198.51.100.7", id, "done").await;
    assert_eq!(done["svg"], json!(SVG));
    assert_eq!(done["seconds"], json!(0.25));
    assert_eq!(done["position"], Value::Null);
    assert_eq!(done["error"], Value::Null);
}

#[tokio::test]
async fn raw_body_is_accepted_and_a_second_submit_while_rendering_is_later() {
    let (host_url, stub) = stub_host().await;
    stub.set_delay(500);
    let app = app_with(config(host_url, 4, 10, Duration::from_secs(900)));

    let (status, first) = submit_raw(&app, "203.0.113.10", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{first}");
    assert_eq!(first["position"], json!(1));
    let first_id = first["job_id"].as_str().unwrap().to_owned();
    wait_for(&app, "203.0.113.10", &first_id, "rendering").await;

    // One open job per IP: a second submission from the same page is
    // rate-limited, so the queued position is observed from another client.
    let (status, second) = submit_raw(&app, "203.0.113.11", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{second}");
    assert_eq!(second["position"], json!(2));
    assert_eq!(second["queue_depth"], json!(1));

    let second_id = second["job_id"].as_str().unwrap().to_owned();
    let view = wait_for(&app, "203.0.113.10", &first_id, "done").await;
    assert_eq!(view["svg"], json!(SVG));
    let queued = get_job(&app, "203.0.113.11", &second_id).await.1;
    assert!(queued["position"] == json!(1) || queued["status"] == json!("rendering"));
}

#[tokio::test]
async fn the_queue_refuses_the_submission_beyond_its_depth() {
    let (host_url, stub) = stub_host().await;
    stub.set_delay(1_000);
    let app = app_with(config(host_url, 1, 100, Duration::from_secs(900)));

    let (status, first) = submit_raw(&app, "192.0.2.1", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{first}");
    let first_id = first["job_id"].as_str().unwrap().to_owned();
    wait_for(&app, "192.0.2.1", &first_id, "rendering").await;

    let (status, second) = submit_raw(&app, "192.0.2.2", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{second}");

    let (status, third) = submit_raw(&app, "192.0.2.3", PNG).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(third, json!({ "error": "queue_full" }));
}

#[tokio::test]
async fn the_fourth_job_from_one_ip_in_an_hour_is_rate_limited() {
    let (host_url, _stub) = stub_host().await;
    let app = app_with(config(host_url, 4, 3, Duration::from_secs(900)));

    for _ in 0..3 {
        let (status, body) = submit_raw(&app, "203.0.113.99", PNG).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let id = body["job_id"].as_str().unwrap().to_owned();
        wait_for(&app, "203.0.113.99", &id, "done").await;
    }

    let (status, body) = submit_raw(&app, "203.0.113.99", PNG).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(body, json!({ "error": "rate_limited" }));

    // Another IP is unaffected: the limit is per client, not global.
    let (status, _) = submit_raw(&app, "203.0.113.100", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED);
}

#[tokio::test]
async fn the_kill_switch_answers_503_everywhere_and_health_says_disabled() {
    let (host_url, _stub) = stub_host().await;
    let cfg = Arc::new(Config {
        enabled: false,
        ..(*config(host_url, 4, 3, Duration::from_secs(900))).clone()
    });
    let app = app_with(cfg);

    let (status, body) = submit_raw(&app, "198.51.100.1", PNG).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, json!({ "error": "disabled" }));

    let (status, body) = get_job(&app, "198.51.100.1", "whatever").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, json!({ "error": "disabled" }));

    let (status, body) = delete_job(&app, "198.51.100.1", "whatever").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, json!({ "error": "disabled" }));

    let request = Request::builder()
        .uri("/health")
        .body(Body::empty())
        .unwrap();
    let (status, body) = body_json(app.oneshot(request).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({ "status": "ok", "queued": 0, "in_flight": false, "enabled": false })
    );
}

#[tokio::test]
async fn a_finished_job_is_gone_after_its_ttl() {
    let (host_url, _stub) = stub_host().await;
    let app = app_with(config(host_url, 4, 3, Duration::from_millis(100)));

    let (status, body) = submit_raw(&app, "198.51.100.2", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let id = body["job_id"].as_str().unwrap().to_owned();
    wait_for(&app, "198.51.100.2", &id, "done").await;

    tokio::time::sleep(Duration::from_millis(250)).await;
    let (status, body) = get_job(&app, "198.51.100.2", &id).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({ "error": "not_found" }));
}

#[tokio::test]
async fn an_unknown_id_is_404() {
    let (host_url, _stub) = stub_host().await;
    let app = app_with(config(host_url, 4, 3, Duration::from_secs(900)));
    let (status, body) =
        get_job(&app, "198.51.100.3", "00000000-0000-4000-8000-000000000000").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({ "error": "not_found" }));
    let (status, _) = delete_job(&app, "198.51.100.3", "nope").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_host_error_becomes_a_failed_job_carrying_the_hosts_words() {
    let (host_url, stub) = stub_host().await;
    stub.fail();
    let app = app_with(config(host_url, 4, 3, Duration::from_secs(900)));

    let (status, body) = submit_raw(&app, "198.51.100.4", PNG).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let id = body["job_id"].as_str().unwrap().to_owned();

    let failed = wait_for(&app, "198.51.100.4", &id, "failed").await;
    assert_eq!(failed["error"], json!("engine exploded"));
    assert_eq!(failed["svg"], Value::Null);
}

#[tokio::test]
async fn a_queued_job_can_be_cancelled_and_a_rendering_one_cannot() {
    let (host_url, stub) = stub_host().await;
    stub.set_delay(400);
    let app = app_with(config(host_url, 4, 10, Duration::from_secs(900)));

    let (_, first) = submit_raw(&app, "198.51.100.5", PNG).await;
    let first_id = first["job_id"].as_str().unwrap().to_owned();
    wait_for(&app, "198.51.100.5", &first_id, "rendering").await;

    let (status, rendering) = delete_job(&app, "198.51.100.5", &first_id).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(rendering, json!({ "error": "rendering" }));

    let (_, second) = submit_raw(&app, "198.51.100.6", PNG).await;
    let second_id = second["job_id"].as_str().unwrap().to_owned();
    assert_eq!(second["position"], json!(2));

    let (status, body) = delete_job(&app, "198.51.100.6", &second_id).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({ "status": "cancelled" }));
    let (status, _) = get_job(&app, "198.51.100.6", &second_id).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn health_reports_the_queue_state() {
    let (host_url, stub) = stub_host().await;
    stub.set_delay(300);
    let app = app_with(config(host_url, 4, 10, Duration::from_secs(900)));

    let request = Request::builder()
        .uri("/health")
        .body(Body::empty())
        .unwrap();
    let (status, body) = body_json(app.clone().oneshot(request).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({ "status": "ok", "queued": 0, "in_flight": false, "enabled": true })
    );

    let (_, first) = submit_raw(&app, "198.51.100.8", PNG).await;
    let first_id = first["job_id"].as_str().unwrap().to_owned();
    wait_for(&app, "198.51.100.8", &first_id, "rendering").await;
    let _ = submit_raw(&app, "198.51.100.9", PNG).await;

    let request = Request::builder()
        .uri("/health")
        .body(Body::empty())
        .unwrap();
    let (_, body) = body_json(app.oneshot(request).await.unwrap()).await;
    assert_eq!(body["queued"], json!(1));
    assert_eq!(body["in_flight"], json!(true));
    assert_eq!(body["enabled"], json!(true));
}
