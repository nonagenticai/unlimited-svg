//! The engine boundary: a supervised child process on loopback, and the one
//! request shape the front forwards to it.
//!
//! Modelled on `mlx-inference-server`'s `mlxcel` worker: the front owns the
//! public socket and the process lifecycle; the engine owns the weights and the
//! Metal work. The engine never binds a public interface, so the tailnet ACL has
//! nothing to open on its port.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::time::Instant;

use crate::config::Config;

/// Health probes are cheap and must not hold the queue.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// How often the supervisor asks the engine whether it is loaded.
const SUPERVISE_INTERVAL: Duration = Duration::from_secs(1);

/// What the front knows about the engine's model.
///
/// The engine's `/health` reports `loaded` plus (newer engines) `state`
/// (`loaded|idle|loading|error`). The front folds that into a small state
/// machine so readiness and request forwarding agree:
///   * `InitialLoading`, `Error` and `Unreachable` are the only states that
///     answer `engine_not_loaded` when a render is requested.
///   * `Loaded` has the weights resident.
///   * `Idle` is warm-but-unloaded and `Reloading` is an on-demand reload in
///     flight; both accept a POST because the engine reloads inside it.
///   * `Error` is a failed initial load; `/health/ready` surfaces the engine's
///     `loading_error` and the supervisor restarts the child with backoff.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineState {
    InitialLoading = 0,
    Loaded = 1,
    Idle = 2,
    Reloading = 3,
    Unreachable = 4,
    Error = 5,
}

impl EngineState {
    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Loaded,
            2 => Self::Idle,
            3 => Self::Reloading,
            4 => Self::Unreachable,
            5 => Self::Error,
            _ => Self::InitialLoading,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::InitialLoading => "loading",
            Self::Loaded => "loaded",
            Self::Idle => "idle",
            Self::Reloading => "reloading",
            Self::Unreachable => "unreachable",
            Self::Error => "error",
        }
    }

    /// A POST may be forwarded when the weights are resident, or when the
    /// engine was loaded before and reloads on demand (`Idle` / `Reloading`).
    pub fn can_forward(self) -> bool {
        matches!(self, Self::Loaded | Self::Idle | Self::Reloading)
    }
}

#[derive(Debug)]
pub enum EngineError {
    /// The engine is still initial-loading, its initial load failed, or it is
    /// unreachable. Idle/reloading engines accept the POST instead.
    NotLoaded,
    /// The engine process answered nothing at all.
    Unreachable(String),
    /// The engine did not answer within the request ceiling.
    Timeout(String),
    /// The engine answered with a non-2xx status; the body is the engine's own
    /// and any `Retry-After` header is preserved for the public caller.
    Upstream {
        status: u16,
        body: String,
        retry_after: Option<String>,
    },
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotLoaded => write!(f, "engine_not_loaded"),
            Self::Unreachable(why) => write!(f, "engine_unreachable: {why}"),
            Self::Timeout(why) => write!(f, "engine_timeout: {why}"),
            Self::Upstream { status, body, .. } => write!(f, "engine_status_{status}: {body}"),
        }
    }
}

/// Restart backoff for the supervised child: 1s doubling to 30s, reset once
/// the child has reported a healthy run.
struct RestartBackoff {
    next: Duration,
}

impl RestartBackoff {
    fn new() -> Self {
        Self {
            next: Duration::from_secs(1),
        }
    }

    fn delay(&self) -> Duration {
        self.next
    }

    fn advance(&mut self) {
        self.next = (self.next * 2).min(Duration::from_secs(30));
    }

    fn reset(&mut self) {
        self.next = Duration::from_secs(1);
    }
}

/// Fires once when a child misses its ready deadline, so the supervisor logs
/// and restarts a wedged startup instead of spamming every tick.
struct ReadyDeadline {
    at: Instant,
    fired: bool,
}

impl ReadyDeadline {
    fn new(at: Instant) -> Self {
        Self { at, fired: false }
    }

    fn expired(&mut self, now: Instant) -> bool {
        if !self.fired && now >= self.at {
            self.fired = true;
            return true;
        }
        false
    }
}

pub struct Engine {
    cfg: Arc<Config>,
    client: reqwest::Client,
    state: AtomicU8,
    /// Set once the engine has answered loaded/idle; lets a `loading` report
    /// after that be recognised as an on-demand reload rather than startup.
    ever_loaded: AtomicBool,
    /// The engine's `loading_error` when it reported an initial-load failure.
    loading_error: Mutex<Option<String>>,
}

impl Engine {
    pub fn new(cfg: Arc<Config>) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("a reqwest client with no TLS and no proxy cannot fail to build");
        Self {
            cfg,
            client,
            state: AtomicU8::new(EngineState::InitialLoading as u8),
            ever_loaded: AtomicBool::new(false),
            loading_error: Mutex::new(None),
        }
    }

    /// The current engine state, as last observed by a probe.
    pub fn state(&self) -> EngineState {
        EngineState::from_u8(self.state.load(Ordering::Relaxed))
    }

    /// The engine's last reported initial-load failure, if it is in `Error`.
    pub fn loading_error(&self) -> Option<String> {
        self.loading_error.lock().ok().and_then(|err| err.clone())
    }

    fn set_loading_error(&self, error: Option<String>) {
        if let Ok(mut slot) = self.loading_error.lock() {
            *slot = error;
        }
    }

    /// `true` while the weights are resident. The committed `/health` contract
    /// keeps this field truthful even while the engine is idle/unloaded.
    pub fn is_loaded(&self) -> bool {
        self.state() == EngineState::Loaded
    }

    /// `true` when a render can be forwarded: loaded, or idle/reloading with
    /// an engine that reloads on demand.
    pub fn is_available(&self) -> bool {
        self.state().can_forward()
    }

    /// The child is gone; readiness must drop and a future child starts from
    /// initial loading again.
    fn mark_unavailable(&self) {
        let previous = EngineState::from_u8(
            self.state
                .swap(EngineState::Unreachable as u8, Ordering::Relaxed),
        );
        self.ever_loaded.store(false, Ordering::Relaxed);
        if previous != EngineState::Unreachable {
            tracing::info!(state = "unreachable", "engine readiness changed");
        }
    }

    /// Start the supervisor, unless the front was told not to own the process.
    pub fn supervise(self: &Arc<Self>) {
        let engine = Arc::clone(self);
        tokio::spawn(async move {
            if engine.cfg.engine_spawn {
                engine.run_supervised().await;
            } else {
                engine.track_foreign_engine().await;
            }
        });
    }

    /// Restart loop: one engine process at a time, exponential backoff on exit.
    /// A healthy child always gets the minimum backoff if it later exits. An
    /// initial load that reports `error` or misses `ready_timeout` is restarted
    /// (the failed state is surfaced on `/health/ready` in between); a
    /// wedged-but-loaded engine is not restarted here — its request timeout is
    /// the request's own.
    async fn run_supervised(self: Arc<Self>) {
        let mut backoff = RestartBackoff::new();
        loop {
            match self.spawn_child().await {
                Ok(mut child) => {
                    tracing::info!(pid = child.id(), "unlimited-svg engine started");
                    let mut deadline = ReadyDeadline::new(Instant::now() + self.cfg.ready_timeout);
                    let mut healthy = false;
                    loop {
                        self.probe().await;
                        if !healthy && self.state() == EngineState::Error {
                            tracing::error!(
                                error = self.loading_error().as_deref().unwrap_or("unknown"),
                                "engine initial load failed; restarting"
                            );
                            let _ = child.kill().await;
                            break;
                        }
                        if !healthy && self.state().can_forward() {
                            healthy = true;
                            backoff.reset();
                        }
                        match child.try_wait() {
                            Ok(Some(status)) => {
                                tracing::error!(%status, "engine exited");
                                self.mark_unavailable();
                                break;
                            }
                            Ok(None) => {}
                            Err(err) => {
                                tracing::error!(error = %err, "engine wait failed");
                                self.mark_unavailable();
                                break;
                            }
                        }
                        if !healthy && deadline.expired(Instant::now()) {
                            tracing::error!(
                                "engine did not report loaded within {:?}; restarting",
                                self.cfg.ready_timeout
                            );
                            let _ = child.kill().await;
                            break;
                        }
                        tokio::time::sleep(SUPERVISE_INTERVAL).await;
                    }
                }
                Err(err) => {
                    tracing::error!(error = %err, "failed to spawn the engine");
                }
            }
            tokio::time::sleep(backoff.delay()).await;
            backoff.advance();
        }
    }

    /// No process ownership: only follow the health of an engine started by a
    /// deployment or a test.
    async fn track_foreign_engine(self: Arc<Self>) {
        loop {
            self.probe().await;
            tokio::time::sleep(SUPERVISE_INTERVAL).await;
        }
    }

    async fn spawn_child(&self) -> Result<Child, EngineError> {
        let mut command = Command::new(&self.cfg.engine_bin);
        command.arg(&self.cfg.engine_script);
        for (key, value) in engine_child_env(&self.cfg) {
            command.env(key, value);
        }
        command.kill_on_drop(true);
        command
            .spawn()
            .map_err(|err| EngineError::Unreachable(format!("spawn: {err}")))
    }

    /// Ask the engine once. Public so a caller (and a test) can pin readiness
    /// without waiting for the supervisor's tick.
    pub async fn refresh(&self) {
        self.probe().await;
    }

    /// Map an engine `/health` body onto the front's state machine. An older
    /// engine without a `state` field still works: `loaded` is the only signal.
    fn classify_health(&self, body: &serde_json::Value) -> EngineState {
        let loaded = body
            .get("loaded")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let reported = body.get("state").and_then(serde_json::Value::as_str);
        let ever_loaded = self.ever_loaded.load(Ordering::Relaxed);
        if loaded || reported == Some("loaded") {
            return EngineState::Loaded;
        }
        match reported {
            Some("idle") => EngineState::Idle,
            // `loading` is startup on a cold process or a reload on a warm one.
            Some("loading") | Some("reloading") => {
                if ever_loaded {
                    EngineState::Reloading
                } else {
                    EngineState::InitialLoading
                }
            }
            // A failed idle reload reports `error`; the engine is still up and
            // retries on the next cache miss, so keep forwarding. A failed
            // INITIAL load has no warm cache to fall back on: surface it as a
            // distinct state instead of pretending it is still loading.
            Some("error") if ever_loaded => EngineState::Idle,
            Some("error") => EngineState::Error,
            // Older engines have no `state`; `loaded: false` is startup.
            _ => EngineState::InitialLoading,
        }
    }

    /// Ask the engine whether the model is loaded. Never fails the caller: a
    /// down engine is `Unreachable`, and readiness answers from it.
    async fn probe(&self) {
        let url = format!("{}/health", self.cfg.engine_url.trim_end_matches('/'));
        let attempt = tokio::time::timeout(PROBE_TIMEOUT, async {
            let resp = self.client.get(&url).send().await?;
            if !resp.status().is_success() {
                tracing::debug!(status = %resp.status(), "engine health not successful");
                return Ok::<_, reqwest::Error>(None);
            }
            Ok(resp.json::<serde_json::Value>().await.ok())
        })
        .await;
        let (next, next_error) = match attempt {
            Ok(Ok(Some(body))) => {
                let state = self.classify_health(&body);
                let error = if state == EngineState::Error {
                    body.get("loading_error")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned)
                } else {
                    None
                };
                (state, Some(error))
            }
            Ok(Ok(None)) => (EngineState::Unreachable, Some(None)),
            Ok(Err(err)) => {
                tracing::debug!(error = %err, "engine health unreachable");
                (EngineState::Unreachable, Some(None))
            }
            Err(_) => {
                // A cold load or a long render can hold the Python GIL past
                // the probe budget; a timeout is not proof the engine is gone.
                // Keep the previous state (and any loading_error) instead of
                // demoting a loaded or idle engine and rejecting its next
                // request.
                let current = self.state();
                tracing::debug!(state = current.as_str(), "engine health timed out");
                (current, None)
            }
        };
        if let Some(error) = next_error {
            self.set_loading_error(error);
        }
        let previous = EngineState::from_u8(self.state.swap(next as u8, Ordering::Relaxed));
        self.ever_loaded
            .store(next.can_forward(), Ordering::Relaxed);
        if previous != next {
            tracing::info!(state = next.as_str(), "engine readiness changed");
        }
    }

    /// `POST /api/svg` — raw image bytes in, the engine's JSON out.
    ///
    /// `request_timeout` is the end-to-end budget left after queue wait; the
    /// front both sends it to the engine (so the engine caps its shared-GPU-lock
    /// wait against it) and bounds its own HTTP wait by it, so a request cannot
    /// outlive its caller and leave an orphan render.
    pub async fn generate(
        &self,
        image: Vec<u8>,
        max_tokens: u32,
        temperature: f64,
        request_timeout: Duration,
    ) -> Result<(u16, serde_json::Value), EngineError> {
        if !self.is_available() {
            return Err(EngineError::NotLoaded);
        }
        let budget_secs = request_timeout.as_secs_f64();
        let url = format!(
            "{}/api/svg?max_tokens={max_tokens}&temperature={temperature}&request_timeout_s={budget_secs:.6}",
            self.cfg.engine_url.trim_end_matches('/')
        );
        let answer = self
            .client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .timeout(request_timeout)
            .body(image)
            .send()
            .await
            .map_err(request_error)?;
        let status = answer.status().as_u16();
        let retry_after = answer
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let text = answer.text().await.map_err(request_error)?;
        let body = serde_json::from_str(&text)
            .unwrap_or_else(|_| serde_json::json!({ "error": text.trim() }));
        if (200..300).contains(&status) {
            Ok((status, body))
        } else {
            Err(EngineError::Upstream {
                status,
                body: text,
                retry_after,
            })
        }
    }
}

/// The environment the front passes explicitly to the engine child, so the two
/// processes cannot disagree about the loopback socket or the request/ready
/// budgets when the front is configured through the environment.
fn engine_child_env(cfg: &Config) -> Vec<(&'static str, String)> {
    vec![
        ("UNLIMITED_SVG_ENGINE_PORT", loopback_port(&cfg.engine_url)),
        (
            "UNLIMITED_SVG_REQUEST_TIMEOUT_S",
            cfg.request_timeout.as_secs().to_string(),
        ),
        (
            "UNLIMITED_SVG_READY_TIMEOUT_S",
            cfg.ready_timeout.as_secs().to_string(),
        ),
    ]
}

/// A request timeout is a 504 (`Timeout`), not a 502 (`Unreachable`): the
/// engine may still be working through a reload + render under its own
/// ceiling, and the caller should know the difference.
fn request_error(err: reqwest::Error) -> EngineError {
    if err.is_timeout() {
        EngineError::Timeout(err.to_string())
    } else {
        EngineError::Unreachable(err.to_string())
    }
}

/// `http://127.0.0.1:19213` → `"19213"`. A URL the front cannot parse is a
/// configuration error the caller sees at the first probe, not a panic.
fn loopback_port(url: &str) -> String {
    url.rsplit(':')
        .next()
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_caps_and_resets_after_a_healthy_run() {
        let mut backoff = RestartBackoff::new();
        assert_eq!(backoff.delay(), Duration::from_secs(1));
        backoff.advance();
        assert_eq!(backoff.delay(), Duration::from_secs(2));
        backoff.advance();
        assert_eq!(backoff.delay(), Duration::from_secs(4));
        for _ in 0..10 {
            backoff.advance();
        }
        assert_eq!(backoff.delay(), Duration::from_secs(30));
        // A healthy run drops the next restart back to one second.
        backoff.reset();
        assert_eq!(backoff.delay(), Duration::from_secs(1));
    }

    #[test]
    fn ready_deadline_fires_once_not_every_tick() {
        let deadline_at = Instant::now() + Duration::from_secs(10);
        let mut deadline = ReadyDeadline::new(deadline_at);
        assert!(!deadline.expired(deadline_at - Duration::from_secs(1)));
        assert!(deadline.expired(deadline_at));
        assert!(!deadline.expired(deadline_at + Duration::from_secs(5)));
    }

    #[test]
    fn engine_child_env_carries_port_and_budgets() {
        let cfg = Config {
            port: 0,
            engine_url: "http://127.0.0.1:19213".into(),
            engine_bin: "/bin/true".into(),
            engine_script: "engine".into(),
            engine_spawn: true,
            ready_timeout: Duration::from_secs(300),
            request_timeout: Duration::from_secs(600),
            queue_timeout: Duration::from_secs(120),
            max_upload: 1024,
        };
        let env = engine_child_env(&cfg);
        assert!(env.contains(&("UNLIMITED_SVG_ENGINE_PORT", "19213".to_owned())));
        assert!(env.contains(&("UNLIMITED_SVG_REQUEST_TIMEOUT_S", "600".to_owned())));
        assert!(env.contains(&("UNLIMITED_SVG_READY_TIMEOUT_S", "300".to_owned())));
    }

    #[test]
    fn timeout_errors_are_distinct_from_unreachable() {
        assert_eq!(
            EngineError::Timeout("slow".into()).to_string(),
            "engine_timeout: slow"
        );
        assert_eq!(
            EngineError::Unreachable("gone".into()).to_string(),
            "engine_unreachable: gone"
        );
    }
}
