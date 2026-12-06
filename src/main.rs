//! tonic-metal: the tonic-studio server and Studio, native on Apple Silicon with speech on
//! CoreML (GPU / Neural Engine). Everything but the backend comes from tonic-studio.
mod coreml;

use std::io::IsTerminal;

use coreml::{CoreMlBackend, Precision};
use tonic_studio::config::Config;

/// Default port, next to tonic-studio's 7788 so both can run while migrating; `PORT` overrides.
const DEFAULT_PORT: u16 = 7789;

/// Why `host:port` can't be served, if it can't.
fn port_taken(host: &str, port: u16) -> Option<String> {
    use std::net::{TcpListener, TcpStream, ToSocketAddrs};
    if let Err(e) = TcpListener::bind((host, port)) {
        return Some(e.to_string());
    }
    // std and tokio set SO_REUSEADDR, so on macOS a specific address still binds over another
    // process's wildcard listener and silently shadows it: a listener that answers counts too.
    let probe = match host {
        "" | "0.0.0.0" => "127.0.0.1",
        "::" => "::1",
        h => h,
    };
    let timeout = std::time::Duration::from_millis(300);
    (probe, port)
        .to_socket_addrs()
        .ok()?
        .any(|a| TcpStream::connect_timeout(&a, timeout).is_ok())
        .then(|| "another server is listening on it".into())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .with_ansi(std::io::stdout().is_terminal())
        .init();
    let mut config = Config::from_env();
    if std::env::var_os("PORT").is_none() {
        config.port = DEFAULT_PORT;
    }
    // Turbo: speech runs on the GPU / Neural Engine, so documents need no pause between chunks to
    // leave the CPU free (Tonic Studio's Balanced default is 1500 ms); `DEFAULT_THROTTLE_MS` overrides.
    if std::env::var_os("DEFAULT_THROTTLE_MS").is_none() {
        config.default_throttle_ms = 0;
    }
    // Fail fast with a clear message (and exit code 2, which the menu bar app reads) instead of
    // the bare `bind` error, which comes only after the slow model load.
    if let Some(e) = port_taken(&config.host, config.port) {
        tracing::error!(
            "port {} on {} is not available ({e}): set PORT to another port or stop the process using it (lsof -nP -iTCP:{} -sTCP:LISTEN)",
            config.port,
            config.host,
            config.port
        );
        std::process::exit(2);
    }
    let precision = match std::env::var("COREML_PRECISION").as_deref() {
        Ok("fp16") => Precision::Fp16,
        Ok("fp32") | Err(_) => Precision::Fp32,
        Ok(v) => {
            tracing::warn!("COREML_PRECISION={v:?} is not fp32 or fp16, using fp32");
            Precision::Fp32
        }
    };
    tonic_studio::api::serve_with(config, move |cfg| {
        Ok(Box::new(CoreMlBackend::load(
            &cfg.models_dir,
            cfg.ort_threads,
            precision,
        )?))
    })
    .await
}
