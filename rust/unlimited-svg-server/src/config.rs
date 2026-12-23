//! Configuration, read once from the environment.
//!
//! Every value has a working default so the binary starts on a host with no
//! environment at all; the deployment sets only the engine paths.

use std::path::PathBuf;
use std::time::Duration;

/// The public port the service has always answered on.
pub const DEFAULT_PORT: u16 = 9213;
/// Loopback port for the engine. Deliberately not 9213: the engine must never
/// be reachable from the tailnet, and the front is the only listener on the
/// service port.
pub const DEFAULT_ENGINE_PORT: u16 = 19213;
/// The host has always accepted a 32 MiB image.
pub const DEFAULT_MAX_UPLOAD: usize = 32 * 1024 * 1024;
/// A cold model load is minutes on a 16 GB mini, not seconds.
pub const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(900);
/// The end-to-end ceiling for one public request, measured from arrival at the
/// front: queue wait + engine lock wait + reload + render. A cache miss on an
/// idle-unloaded engine reloads inside this same budget.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(900);
/// How long a second request waits for the one slot before giving up with 503.
/// The effective wait is also capped by what remains of the end-to-end request
/// budget after reserving an estimated render.
pub const DEFAULT_QUEUE_TIMEOUT: Duration = Duration::from_secs(300);

/// The model's useful context is ~31.7k tokens; larger requests cannot produce
/// a valid SVG and could outrun the request timeout. Same bound as the engine.
pub const MAX_MAX_TOKENS: u32 = 30_000;
/// Conservative reload/render reserve shared with the engine: 15 s overhead
/// plus max_tokens / 50 tok/s decode floor plus a 10 s safety margin. The front
/// uses it to bound queue wait; the engine uses it to bound GPU-lock wait.
pub const RENDER_OVERHEAD_SECS: f64 = 15.0;
pub const MIN_DECODE_TOKENS_PER_SECOND: f64 = 50.0;
pub const REQUEST_SAFETY_MARGIN_SECS: f64 = 10.0;

/// Estimated reload+render time for a token budget.
pub fn render_estimate(max_tokens: u32) -> Duration {
    Duration::from_secs_f64(
        RENDER_OVERHEAD_SECS + f64::from(max_tokens) / MIN_DECODE_TOKENS_PER_SECOND,
    )
}

/// Estimated reload+render time plus the safety margin that must remain in the
/// request budget before the engine starts any work.
pub fn render_reserve(max_tokens: u32) -> Duration {
    render_estimate(max_tokens) + Duration::from_secs_f64(REQUEST_SAFETY_MARGIN_SECS)
}

#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    pub engine_url: String,
    pub engine_bin: PathBuf,
    pub engine_script: PathBuf,
    pub engine_spawn: bool,
    pub ready_timeout: Duration,
    pub request_timeout: Duration,
    pub queue_timeout: Duration,
    pub max_upload: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let engine_port = env_u16("UNLIMITED_SVG_ENGINE_PORT", DEFAULT_ENGINE_PORT)?;
        Ok(Self {
            port: env_u16("UNLIMITED_SVG_PORT", DEFAULT_PORT)?,
            engine_url: std::env::var("UNLIMITED_SVG_ENGINE_URL")
                .unwrap_or_else(|_| format!("http://127.0.0.1:{engine_port}")),
            engine_bin: PathBuf::from(
                std::env::var("UNLIMITED_SVG_ENGINE_BIN")
                    .unwrap_or_else(|_| "/usr/bin/python3".to_owned()),
            ),
            engine_script: PathBuf::from(
                std::env::var("UNLIMITED_SVG_ENGINE_SCRIPT")
                    .unwrap_or_else(|_| "engine".to_owned()),
            ),
            // 0 turns supervision off: the front then trusts an engine somebody
            // else started (the shape every test uses), and never reaps a pid it
            // does not own.
            engine_spawn: env_bool("UNLIMITED_SVG_ENGINE_SPAWN", true)?,
            ready_timeout: Duration::from_secs(env_u64(
                "UNLIMITED_SVG_READY_TIMEOUT_S",
                DEFAULT_READY_TIMEOUT.as_secs(),
            )?),
            request_timeout: Duration::from_secs(env_u64(
                "UNLIMITED_SVG_REQUEST_TIMEOUT_S",
                DEFAULT_REQUEST_TIMEOUT.as_secs(),
            )?),
            queue_timeout: Duration::from_secs(env_u64(
                "UNLIMITED_SVG_QUEUE_TIMEOUT_S",
                DEFAULT_QUEUE_TIMEOUT.as_secs(),
            )?),
            max_upload: env_usize("UNLIMITED_SVG_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD)?,
        })
    }
}

fn env_u16(key: &str, default: u16) -> Result<u16, String> {
    match std::env::var(key) {
        Ok(raw) => raw
            .parse()
            .map_err(|_| format!("{key} is not a port number: {raw}")),
        Err(_) => Ok(default),
    }
}

fn env_u64(key: &str, default: u64) -> Result<u64, String> {
    match std::env::var(key) {
        Ok(raw) => raw
            .parse()
            .map_err(|_| format!("{key} is not a whole number of seconds: {raw}")),
        Err(_) => Ok(default),
    }
}

fn env_usize(key: &str, default: usize) -> Result<usize, String> {
    match std::env::var(key) {
        Ok(raw) => raw
            .parse()
            .map_err(|_| format!("{key} is not a byte count: {raw}")),
        Err(_) => Ok(default),
    }
}

fn env_bool(key: &str, default: bool) -> Result<bool, String> {
    match std::env::var(key) {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Ok(true),
            "0" | "false" | "no" => Ok(false),
            _ => Err(format!("{key} is not a boolean: {raw}")),
        },
        Err(_) => Ok(default),
    }
}
