use std::sync::Arc;

use tracing_subscriber::EnvFilter;

use unlimited_svg_demo::config::Config;
use unlimited_svg_demo::host::Host;
use unlimited_svg_demo::http::{AppState, router};
use unlimited_svg_demo::jobs::Demo;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = Arc::new(Config::from_env()?);
    let host = Arc::new(Host::new(Arc::clone(&cfg)));
    let (demo, rx) = Demo::new(Arc::clone(&cfg), host);
    demo.start(rx);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", cfg.port)).await?;
    tracing::info!(
        port = cfg.port,
        host = %cfg.host_url,
        enabled = cfg.enabled,
        queue_depth = cfg.queue_depth,
        "unlimited-svg-demo listening"
    );
    axum::serve(
        listener,
        router(AppState {
            demo,
            cfg: Arc::clone(&cfg),
        })
        .into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown())
    .await?;
    Ok(())
}

/// SIGTERM from the container runtime, Ctrl-C from a shell.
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
