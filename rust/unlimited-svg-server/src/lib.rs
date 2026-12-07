//! Unlimited-SVG front: a Rust HTTP surface in front of the MLX engine.
//!
//! The split is inherited from `mlx-inference-server`: this process owns the
//! public socket and the engine's lifecycle; the engine is a supervised
//! loopback child that holds the weights and does the Metal work.

pub mod config;
pub mod engine;
pub mod http;
