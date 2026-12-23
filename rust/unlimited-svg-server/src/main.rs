use std::sync::Arc;

use tokio::sync::Semaphore;
use tracing_subscriber::EnvFilter;

use unlimited_svg_server::config::Config;
use unlimited_svg_server::engine::Engine;
use unlimited_svg_server::http::{AppState, router};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = Arc::new(Config::from_env()?);
    let engine = Arc::new(Engine::new(Arc::clone(&cfg)));
    engine.supervise();

    let state = AppState {
        engine,
        queue: Arc::new(Semaphore::new(1)),
        max_upload: cfg.max_upload,
        queue_timeout: cfg.queue_timeout,
        request_timeout: cfg.request_timeout,
    };

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", cfg.port)).await?;
    tracing::info!(
        port = cfg.port,
        engine = %cfg.engine_url,
        spawn = cfg.engine_spawn,
        "unlimited-svg listening"
    );
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown())
        .await?;
    Ok(())
}

/// SIGTERM from launchd, Ctrl-C from a shell. Either ends the server loop; the
/// engine child is `kill_on_drop` and goes with it.
async fn shutdown() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutting down");
}
