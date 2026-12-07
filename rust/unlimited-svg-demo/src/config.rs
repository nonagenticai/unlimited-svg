//! Configuration, read once from the environment.
//!
//! Every value has a working default, so the binary starts on a host with no
//! environment at all.
//!
//! ## Trust boundary
//!
//! The client IP used for rate limiting is the first entry of
//! `X-Forwarded-For`, falling back to the socket address. The demo deployment
//! sits behind the estate's istio ingress, which is the only thing that can
//! reach this socket and which rewrites `X-Forwarded-For`; a client-supplied
//! header on the public side is therefore replaced, not forwarded. If this
//! service is ever exposed without that ingress, the header is attacker
//! controlled and the per-IP limits become advisory: bind it to a private
//! network instead.

use std::time::Duration;

/// Public listen port. Not the host's 9213: the host serves one render at a
/// time and this process is the queue in front of it.
pub const DEFAULT_PORT: u16 = 9214;
/// Waiting jobs accepted before `queue_full`. The renderer is extra: at most
/// one job is rendering while this many wait.
pub const DEFAULT_QUEUE_DEPTH: usize = 4;
/// Submissions allowed per client IP in one sliding hour.
pub const DEFAULT_JOBS_PER_IP_HOUR: u32 = 3;
/// How long a finished (or abandoned queued) job is readable.
pub const DEFAULT_RESULT_TTL: Duration = Duration::from_secs(15 * 60);
/// The demo host: the Rust front from `unlimited-svg-server`, in-cluster.
pub const DEFAULT_HOST_URL: &str = "http://unlimited-svg.internal:9213";
/// A full diagram at the host's default budget.
pub const DEFAULT_MAX_TOKENS: u32 = 30_000;
/// The host's own ceiling for one render; the queue worker never outlives it.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(900);
/// The public page's upload limit.
pub const DEFAULT_MAX_UPLOAD: usize = 10 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    /// `DEMO_ENABLED=0` is the kill switch: every demo route answers 503.
    pub enabled: bool,
    pub queue_depth: usize,
    pub jobs_per_ip_hour: u32,
    pub result_ttl: Duration,
    pub host_url: String,
    pub max_tokens: u32,
    pub request_timeout: Duration,
    pub max_upload: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        Ok(Self {
            port: env_u16("DEMO_PORT", DEFAULT_PORT)?,
            enabled: env_bool("DEMO_ENABLED", true)?,
            queue_depth: env_usize("DEMO_QUEUE_DEPTH", DEFAULT_QUEUE_DEPTH)?,
            jobs_per_ip_hour: env_u32("DEMO_JOBS_PER_IP_HOUR", DEFAULT_JOBS_PER_IP_HOUR)?,
            result_ttl: Duration::from_secs(env_u64(
                "DEMO_RESULT_TTL_S",
                DEFAULT_RESULT_TTL.as_secs(),
            )?),
            host_url: std::env::var("DEMO_HOST_URL")
                .unwrap_or_else(|_| DEFAULT_HOST_URL.to_owned()),
            max_tokens: env_u32("DEMO_MAX_TOKENS", DEFAULT_MAX_TOKENS)?,
            request_timeout: Duration::from_secs(env_u64(
                "DEMO_REQUEST_TIMEOUT_S",
                DEFAULT_REQUEST_TIMEOUT.as_secs(),
            )?),
            max_upload: env_usize("DEMO_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD)?,
        })
    }

    /// The one URL the queue worker calls, with the token budget in the query.
    pub fn render_url(&self) -> String {
        format!(
            "{}/api/svg?max_tokens={}",
            self.host_url.trim_end_matches('/'),
            self.max_tokens
        )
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

fn env_u32(key: &str, default: u32) -> Result<u32, String> {
    match std::env::var(key) {
        Ok(raw) => raw
            .parse()
            .map_err(|_| format!("{key} is not a whole number: {raw}")),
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
            .map_err(|_| format!("{key} is not a byte or item count: {raw}")),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_url_drops_a_trailing_slash_and_carries_the_budget() {
        let mut cfg = Config {
            port: 0,
            enabled: true,
            queue_depth: 1,
            jobs_per_ip_hour: 1,
            result_ttl: Duration::from_secs(1),
            host_url: "http://host:9213/".to_owned(),
            max_tokens: 123,
            request_timeout: Duration::from_secs(1),
            max_upload: 1,
        };
        assert_eq!(cfg.render_url(), "http://host:9213/api/svg?max_tokens=123");
        cfg.max_tokens = 7;
        assert!(cfg.render_url().ends_with("max_tokens=7"));
    }
}
