//! Voice cloning for VoXtream: a profile exporter that runs in its own PyTorch venv (~0.7 GB,
//! built on the first clone; Mimi and speaker-encoder checkpoints ~0.4 GB are cached beside it).
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

use anyhow::{Context, bail};
use tokio_util::sync::CancellationToken;

use super::backend::MAX_REF_SECONDS;
use super::python::{
    build_venv_with, launched, preflight, search_dirs, tail, venv_is_usable, venv_python,
    write_launcher,
};

pub const CLONE_SCRIPT: &str = include_str!("clone.py");
const CONSTRAINTS: &str = include_str!("clone-constraints.txt");
/// What is installed; everything else in the constraints is a transitive pin.
const SPECS: [&str; 6] = [
    "torch==2.8.0",
    "torchaudio==2.8.0",
    "moshi==0.2.13",
    "pyloudnorm==0.2.0",
    "soundfile==0.13.1",
    "numpy==2.2.6",
];
const VENV: &str = "clone-venv";
const CACHE: &str = "clone-cache";
const MARKER: &str = "clone-venv/.ready";
/// The error of an export stopped by its token.
pub const CANCELLED: &str = "cancelled";
pub const SCRIPT_NAME: &str = "clone.py";

/// How a profile is made from a WAV.
pub enum Cloner {
    /// Models dir: the real exporter, its venv built on first use.
    Real(PathBuf),
    /// Any interpreter and script, run as `python -I script --mock in out` (tests).
    Mock { python: PathBuf, script: PathBuf },
}

/// The clone venv is current when it was built from these pins and its Python still runs.
fn env_is_current(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(MARKER)).is_ok_and(|m| m == CONSTRAINTS)
        && venv_is_usable(&dir.join(VENV))
}

/// Builds the clone venv when missing or stale; returns its interpreter. Takes minutes the
/// first time (no progress is reported: the engine's `prepare` does not cover it).
pub fn ensure_clone_env(dir: &Path) -> anyhow::Result<PathBuf> {
    let venv = dir.join(VENV);
    if !env_is_current(dir) {
        let python = preflight(&search_dirs())?;
        let constraints = dir.join("clone-constraints.txt");
        std::fs::write(&constraints, CONSTRAINTS)?;
        let _ = std::fs::remove_file(dir.join(MARKER));
        let specs: Vec<String> = SPECS.iter().map(|s| s.to_string()).collect();
        build_venv_with(&python, &venv, &specs, &constraints)?;
        std::fs::write(dir.join(MARKER), CONSTRAINTS)?;
    }
    Ok(venv_python(&venv))
}

/// The clone venv cannot import what it needs: it is rebuilt on the next clone.
#[derive(Debug)]
struct Damaged(String);

impl std::fmt::Display for Damaged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Damaged {}

const CANCEL_POLL: Duration = Duration::from_millis(20);

/// `Command::output`, but the child is killed when `cancel` fires (`None` then).
fn output_or_cancel(
    cmd: &mut Command,
    cancel: &CancellationToken,
) -> std::io::Result<Option<Output>> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    fn drain(p: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut buf = vec![];
            let _ = p.map(|mut p| p.read_to_end(&mut buf));
            buf
        })
    }
    let (out, err) = (drain(child.stdout.take()), drain(child.stderr.take()));
    let status = loop {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        if let Some(s) = child.try_wait()? {
            break s;
        }
        std::thread::sleep(CANCEL_POLL);
    };
    let (stdout, stderr) = (
        out.join().unwrap_or_default(),
        err.join().unwrap_or_default(),
    );
    Ok(Some(Output {
        status,
        stdout,
        stderr,
    }))
}

/// Runs the script (through the launcher: it ends with the app); its last stdout line is the
/// JSON verdict.
fn run_script(
    python: &Path,
    args: &[&OsStr],
    mock: bool,
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    // The launcher goes beside the output: a private temp dir, never the source tree.
    let out_dir = Path::new(args[args.len() - 1])
        .parent()
        .unwrap_or(Path::new("."));
    let launcher = write_launcher(out_dir)?;
    let mut cmd = launched(python, &launcher);
    cmd.arg(args[0]);
    if mock {
        cmd.arg("--mock");
    }
    let out = output_or_cancel(cmd.args(&args[1..]), cancel).context("running clone.py")?;
    let Some(out) = out else { bail!(CANCELLED) };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let verdict: serde_json::Value = stdout
        .lines()
        .last()
        .and_then(|l| serde_json::from_str(l).ok())
        .with_context(|| format!("clone.py gave no result: {}", tail(&out.stderr)))?;
    if verdict["ok"] != true {
        let msg = verdict["error"]
            .as_str()
            .unwrap_or("clone failed")
            .to_string();
        if verdict["damaged"] == true {
            return Err(Damaged(msg).into());
        }
        bail!("{msg}");
    }
    Ok(())
}

impl Cloner {
    /// Writes the profile of the 24 kHz mono `wav` to `out`.
    pub fn export(&self, wav: &Path, out: &Path, cancel: &CancellationToken) -> anyhow::Result<()> {
        match self {
            Self::Real(dir) => {
                let python = ensure_clone_env(dir)?;
                std::fs::write(dir.join(SCRIPT_NAME), CLONE_SCRIPT)?;
                let (script, cache) = (dir.join(SCRIPT_NAME), dir.join(CACHE));
                let max = MAX_REF_SECONDS.to_string();
                let args: [&OsStr; 5] = [
                    script.as_ref(),
                    cache.as_ref(),
                    max.as_ref(),
                    wav.as_ref(),
                    out.as_ref(),
                ];
                let done = run_script(&python, &args, false, cancel);
                if done.as_ref().is_err_and(|e| e.is::<Damaged>()) {
                    let _ = std::fs::remove_file(dir.join(MARKER)); // rebuilt next time
                }
                done
            }
            Self::Mock { python, script } => run_script(
                python,
                &[script, wav, out].map(|p| p.as_os_str()),
                true,
                cancel,
            ),
        }
    }
}

#[cfg(test)]
mod tests;
