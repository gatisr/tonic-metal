//! tonic-metal: the tonic-studio server and Studio, native on Apple Silicon with three engines:
//! Supertonic on CoreML (GPU / Neural Engine), OmniVoice voice cloning (Metal, in a `--worker`
//! child process of this same binary) and VoXtream (MLX, a Python bridge process).
//! Everything else comes from tonic-studio.
mod coreml;
mod engines;

use std::io::IsTerminal;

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

/// `--worker` (the OmniVoice model process, this same executable) runs before any runtime or config.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--worker") {
        return tonic_metal::omnivoice::worker::run(&args[1..]);
    }
    tokio::runtime::Runtime::new()?.block_on(serve())
}

async fn serve() -> anyhow::Result<()> {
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
    tonic_studio::api::serve_with(config, engines::engines()).await
}
