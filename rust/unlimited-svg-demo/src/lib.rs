//! Unlimited-SVG demo: an async job API in front of the one-render host.
//!
//! The public demo page uploads an image and polls for the SVG; this process
//! holds the queue, the rate limits and the result TTL, and calls the host
//! exactly once per job. The host serves one render at a time, so the single
//! worker here is the whole concurrency story.

pub mod config;
pub mod host;
pub mod http;
pub mod jobs;
