//! The engine boundary: a supervised child process on loopback, and the one
//! request shape the front forwards to it.
//!
//! Modelled on `mlx-inference-server`'s `mlxcel` worker: the front owns the
//! public socket and the process lifecycle; the engine owns the weights and the
//! Metal work. The engine never binds a public interface, so the tailnet ACL has
//! nothing to open on its port.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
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
///   * `InitialLoading` and `Unreachable` are the only states that answer
///     `engine_not_loaded` when a render is requested.
///   * `Loaded` has the weights resident.
///   * `Idle` is warm-but-unloaded and `Reloading` is an on-demand reload in
///     flight; both accept a POST because the engine reloads inside it.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineState {
    InitialLoading = 0,
    Loaded = 1,
    Idle = 2,
    Reloading = 3,
    Unreachable = 4,
}

impl EngineState {
    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Loaded,
            2 => Self::Idle,
            3 => Self::Reloading,
            4 => Self::Unreachable,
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
    /// The engine is up but the model has not finished its first load, or it
    /// is unreachable. Idle/reloading engines accept the POST instead.
    NotLoaded,
    /// The engine process answered nothing at all.
    Unreachable(String),
    /// The engine answered with a non-2xx status; the body is the engine's own.
    Upstream(u16, String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotLoaded => write!(f, "engine_not_loaded"),
            Self::Unreachable(why) => write!(f, "engine_unreachable: {why}"),
            Self::Upstream(code, why) => write!(f, "engine_status_{code}: {why}"),
        }
    }
}

pub struct Engine {
    cfg: Arc<Config>,
    client: reqwest::Client,
    state: AtomicU8,
    /// Set once the engine has answered loaded/idle; lets a `loading` report
    /// after that be recognised as an on-demand reload rather than startup.
    ever_loaded: AtomicBool,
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
        }
    }

    /// The current engine state, as last observed by a probe.
    pub fn state(&self) -> EngineState {
        EngineState::from_u8(self.state.load(Ordering::Relaxed))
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
    /// A wedged-but-alive engine is not restarted here — its request timeout is
    /// the request's own; only an exit restarts it.
    async fn run_supervised(self: Arc<Self>) {
        let mut backoff = Duration::from_secs(1);
        loop {
            match self.spawn_child().await {
                Ok(mut child) => {
                    tracing::info!(pid = child.id(), "unlimited-svg engine started");
                    let healthy_at = Instant::now() + self.cfg.ready_timeout;
                    loop {
                        self.probe().await;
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
                        if !self.ever_loaded.load(Ordering::Relaxed) && Instant::now() >= healthy_at
                        {
                            tracing::error!(
                                "engine did not report loaded within {:?}; keeping it running",
                                self.cfg.ready_timeout
                            );
                        }
                        tokio::time::sleep(SUPERVISE_INTERVAL).await;
                    }
                }
                Err(err) => {
                    tracing::error!(error = %err, "failed to spawn the engine");
                }
            }
            tokio::time::sleep(backoff).await;
            backoff = (backoff * 2).min(Duration::from_secs(30));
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
        command
            .arg(&self.cfg.engine_script)
            // The engine reads its own port; the front passes it explicitly so
            // the two can never disagree about the loopback socket.
            .env(
                "UNLIMITED_SVG_ENGINE_PORT",
                loopback_port(&self.cfg.engine_url),
            )
            .kill_on_drop(true);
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
            // retries on the next cache miss, so keep forwarding.
            Some("error") if ever_loaded => EngineState::Idle,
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
        let next = match attempt {
            Ok(Ok(Some(body))) => self.classify_health(&body),
            Ok(Ok(None)) => EngineState::Unreachable,
            Ok(Err(err)) => {
                tracing::debug!(error = %err, "engine health unreachable");
                EngineState::Unreachable
            }
            Err(_) => {
                // A cold load or a long render can hold the Python GIL past
                // the probe budget; a timeout is not proof the engine is gone.
                // Keep the previous state instead of demoting a loaded or idle
                // engine and rejecting its next request.
                let current = self.state();
                tracing::debug!(state = current.as_str(), "engine health timed out");
                current
            }
        };
        let previous = EngineState::from_u8(self.state.swap(next as u8, Ordering::Relaxed));
        self.ever_loaded
            .store(next.can_forward(), Ordering::Relaxed);
        if previous != next {
            tracing::info!(state = next.as_str(), "engine readiness changed");
        }
    }

    /// `POST /api/svg` — raw image bytes in, the engine's JSON out.
    pub async fn generate(
        &self,
        image: Vec<u8>,
        max_tokens: u32,
        temperature: f64,
    ) -> Result<(u16, serde_json::Value), EngineError> {
        if !self.is_available() {
            return Err(EngineError::NotLoaded);
        }
        let url = format!(
            "{}/api/svg?max_tokens={max_tokens}&temperature={temperature}",
            self.cfg.engine_url.trim_end_matches('/')
        );
        let answer = self
            .client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .timeout(self.cfg.request_timeout)
            .body(image)
            .send()
            .await
            .map_err(|err| EngineError::Unreachable(err.to_string()))?;
        let status = answer.status().as_u16();
        let text = answer
            .text()
            .await
            .map_err(|err| EngineError::Unreachable(err.to_string()))?;
        let body = serde_json::from_str(&text)
            .unwrap_or_else(|_| serde_json::json!({ "error": text.trim() }));
        if (200..300).contains(&status) {
            Ok((status, body))
        } else {
            Err(EngineError::Upstream(status, text))
        }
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
