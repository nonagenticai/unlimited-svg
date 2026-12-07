//! The engine boundary: a supervised child process on loopback, and the one
//! request shape the front forwards to it.
//!
//! Modelled on `mlx-inference-server`'s `mlxcel` worker: the front owns the
//! public socket and the process lifecycle; the engine owns the weights and the
//! Metal work. The engine never binds a public interface, so the tailnet ACL has
//! nothing to open on its port.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::time::Instant;

use crate::config::Config;

/// Health probes are cheap and must not hold the queue.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// How often the supervisor asks the engine whether it is loaded.
const SUPERVISE_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug)]
pub enum EngineError {
    /// The engine is up but the model has not finished loading.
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
    loaded: AtomicBool,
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
            loaded: AtomicBool::new(false),
        }
    }

    /// `true` once the engine has answered `loaded: true` at least once and has
    /// not since been reaped. The committed health contract keeps this field.
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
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
                                self.loaded.store(false, Ordering::Relaxed);
                                break;
                            }
                            Ok(None) => {}
                            Err(err) => {
                                tracing::error!(error = %err, "engine wait failed");
                                self.loaded.store(false, Ordering::Relaxed);
                                break;
                            }
                        }
                        if !self.is_loaded() && Instant::now() >= healthy_at {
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

    /// Ask the engine whether the model is loaded. Never fails the caller: a
    /// down engine is a `false`, and readiness answers from it.
    async fn probe(&self) {
        let url = format!("{}/health", self.cfg.engine_url.trim_end_matches('/'));
        let answer = tokio::time::timeout(PROBE_TIMEOUT, self.client.get(&url).send()).await;
        let loaded = match answer {
            Ok(Ok(resp)) if resp.status().is_success() => resp
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|body| body.get("loaded").and_then(serde_json::Value::as_bool))
                .unwrap_or(false),
            Ok(Ok(resp)) => {
                tracing::debug!(status = %resp.status(), "engine health not successful");
                false
            }
            Ok(Err(err)) => {
                tracing::debug!(error = %err, "engine health unreachable");
                false
            }
            Err(_) => {
                tracing::debug!("engine health timed out");
                false
            }
        };
        let was = self.loaded.swap(loaded, Ordering::Relaxed);
        if was != loaded {
            tracing::info!(loaded, "engine readiness changed");
        }
    }

    /// `POST /api/svg` — raw image bytes in, the engine's JSON out.
    pub async fn generate(
        &self,
        image: Vec<u8>,
        max_tokens: u32,
        temperature: f64,
    ) -> Result<(u16, serde_json::Value), EngineError> {
        if !self.is_loaded() {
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
