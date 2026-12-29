//! Tracing and Prometheus metrics initialization helpers.

use metrics_exporter_prometheus::PrometheusBuilder;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

/// Initializes tracing and the Prometheus HTTP exporter on the default port (`9000`).
pub fn init_telemetry() {
    init_telemetry_with_port(9000);
}

/// Initializes tracing and the Prometheus HTTP exporter on the specified `port`.
pub fn init_telemetry_with_port(port: u16) {
    // ========================================================================
    // 1. Initialize Tracing Subscriber (Logs & Spans)
    // ========================================================================
    // EnvFilter allows you to control log levels via the RUST_LOG environment 
    // variable (e.g., `RUST_LOG=info` or `RUST_LOG=ferro_rag=debug`).
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| {
            EnvFilter::new("info,lancedb=warn,hyper=warn,reqwest=warn,h2=warn,rustls=warn,ort=error,fastembed=warn,pdf-inspector=error,pdf=error,lopdf=error,lance=warn,lance_core=warn,lance_index=warn,lance_table=warn")
        });
    tracing_subscriber::registry()
        .with(env_filter)
        .with(tracing_subscriber::fmt::layer().with_target(false))
        .init();

    tracing::info!("Tracing initialized.");

    // ========================================================================
    // 2. Initialize Metrics Recorder (Counters, Gauges, Histograms)
    // ========================================================================
    // This spawns a background thread listening on the configured port.
    // When you visit http://localhost:<port>/metrics, it will yield all your 
    // chunker gauges and throughput counters in Prometheus text format.
    let builder = PrometheusBuilder::new();
    
    builder
        .with_http_listener(([0, 0, 0, 0], port))
        .install()
        .expect("Failed to install Prometheus recorder");

    tracing::info!("Metrics exporter running at http://localhost:{}/metrics", port);
}