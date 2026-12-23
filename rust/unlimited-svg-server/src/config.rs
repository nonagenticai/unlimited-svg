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
/// The engine's own ceiling for one render; the front never outlives it. A
/// cache miss on an idle-unloaded engine reloads the weights inside this same
/// budget, so leave room for a cold load plus the render.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(900);
/// How long a second request waits for the one slot before giving up with 504.
/// One SVG is served at a time; the queue is the engine's lock, restated here.
pub const DEFAULT_QUEUE_TIMEOUT: Duration = Duration::from_secs(1800);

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
            ready_timeout: Duration::from_secs(env_u64("UNLIMITED_SVG_READY_TIMEOUT_S", 900)?),
            request_timeout: Duration::from_secs(env_u64("UNLIMITED_SVG_REQUEST_TIMEOUT_S", 900)?),
            queue_timeout: Duration::from_secs(env_u64("UNLIMITED_SVG_QUEUE_TIMEOUT_S", 1800)?),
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
