//! Finding a suitable Python and building the venv the bridge runs in.
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};

/// The MLX wheel needs 3.12+; numpy 2.2.6 has binary wheels up to 3.13 (newer ones would build
/// from source and need a C toolchain).
pub const MIN_PYTHON: (u32, u32) = (3, 12);
pub const MAX_PYTHON: (u32, u32) = (3, 13);
/// Oldest first. Never a bare `python3`: that may be the Xcode stub (a dialog, 3.9).
const CANDIDATES: [&str; 2] = ["python3.12", "python3.13"];
const EXTRA_DIRS: [&str; 3] = ["/opt/homebrew/bin", "/usr/local/bin", ".local/bin"];

/// `Python 3.12.4` -> (3, 12).
fn parse_version(out: &str) -> Option<(u32, u32)> {
    let v = out.trim().strip_prefix("Python ")?;
    let mut it = v.split('.');
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

fn version_of(exe: &Path) -> Option<(u32, u32)> {
    let out = Command::new(exe).arg("--version").output().ok()?;
    parse_version(&String::from_utf8_lossy(&out.stdout))
}

/// PATH first (a Finder-launched app has a minimal one), then the usual install places.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> =
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).collect();
    dirs.extend(EXTRA_DIRS.iter().map(|d| match std::env::var_os("HOME") {
        Some(h) if !d.starts_with('/') => Path::new(&h).join(d),
        _ => PathBuf::from(d),
    }));
    dirs
}

fn in_window(v: (u32, u32)) -> bool {
    (MIN_PYTHON..=MAX_PYTHON).contains(&v)
}

/// A venv whose interpreter still runs and is in the supported window.
pub fn venv_is_usable(venv: &Path) -> bool {
    version_of(&venv_python(venv)).is_some_and(in_window)
}

/// The first candidate in `dirs` (3.12 before 3.13) whose `--version` is in the window.
pub fn find_python(dirs: &[PathBuf]) -> Option<PathBuf> {
    CANDIDATES
        .iter()
        .flat_map(|name| dirs.iter().map(move |d| d.join(name)))
        .find(|p| p.is_file() && version_of(p).is_some_and(in_window))
}

/// Every Python child is started through this launcher: it exits when the app does.
pub const LAUNCH_SCRIPT: &str = include_str!("launch.py");
const LAUNCH_NAME: &str = "launch.py";
/// How much of a child's stderr an error text carries (the end is where the cause is).
pub const STDERR_TAIL_BYTES: usize = 2000;

/// Writes the launcher into `dir`; returns its path.
pub fn write_launcher(dir: &Path) -> std::io::Result<PathBuf> {
    let path = dir.join(LAUNCH_NAME);
    std::fs::write(&path, LAUNCH_SCRIPT)?;
    Ok(path)
}

/// The last [`STDERR_TAIL_BYTES`] of a child's output as text.
pub fn tail(bytes: &[u8]) -> String {
    let from = bytes.len().saturating_sub(STDERR_TAIL_BYTES);
    String::from_utf8_lossy(&bytes[from..]).trim().to_string()
}

/// `python -I launch.py`: isolated (nothing in the cwd or `PYTHON*` can be imported) and
/// parent-bound; the caller adds `-m module ...` or `script ...`.
pub fn launched(python: &Path, launcher: &Path) -> Command {
    let mut cmd = Command::new(python);
    cmd.arg("-I").arg(launcher);
    cmd
}

fn run(cmd: &mut Command, what: &str) -> anyhow::Result<()> {
    let out = cmd.output().with_context(|| what.to_string())?;
    if !out.status.success() {
        bail!("{what} failed: {}", tail(&out.stderr));
    }
    Ok(())
}

/// Oldest macOS the MLX wheels (`macosx_14_0_arm64`) install on.
pub const MIN_MACOS: u32 = 14;

/// `14.5.1` -> 14.
fn parse_macos_major(v: &str) -> Option<u32> {
    v.trim().split('.').next()?.parse().ok()
}

/// Errors on a macOS the MLX wheels do not install on; a version we cannot read passes.
fn macos_ok(version: &str) -> anyhow::Result<()> {
    match parse_macos_major(version) {
        Some(m) if m < MIN_MACOS => {
            bail!("VoXtream needs macOS {MIN_MACOS} or newer (this is {version:?})")
        }
        _ => Ok(()),
    }
}

/// What a venv build needs, checked before anything big is downloaded: macOS and a Python.
pub fn preflight(dirs: &[PathBuf]) -> anyhow::Result<PathBuf> {
    let out = Command::new("sysctl")
        .args(["-n", "kern.osproductversion"])
        .output();
    macos_ok(
        &out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default(),
    )?;
    find_python(dirs).with_context(|| {
        format!(
            "VoXtream needs Python {}.{} or {}.{} (e.g. `brew install python@3.12`)",
            MIN_PYTHON.0, MIN_PYTHON.1, MAX_PYTHON.0, MAX_PYTHON.1
        )
    })
}

/// Creates `venv` and installs `wheel` with its `tts` extra, the transitive deps pinned by
/// `constraints`.
pub fn build_venv(
    python: &Path,
    venv: &Path,
    wheel: &Path,
    constraints: &Path,
) -> anyhow::Result<()> {
    let spec = format!("{}[tts]", wheel.display());
    build_venv_with(python, venv, &[spec], constraints)
}

/// Removes the leftovers of killed builds of `venv` and returns a fresh sibling to build in.
fn fresh_build_dir(venv: &Path) -> anyhow::Result<PathBuf> {
    let (parent, name) = (venv.parent().unwrap_or(Path::new(".")), venv.file_name());
    let prefix = format!("{}.tmp-", name.unwrap_or_default().to_string_lossy());
    for e in std::fs::read_dir(parent)?.flatten() {
        if e.file_name().to_string_lossy().starts_with(&prefix) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
    Ok(parent.join(format!("{prefix}{}", std::process::id())))
}

/// Creates `venv` and installs `specs`, every version pinned by `constraints`. Built in a
/// sibling temp dir and renamed into place only when everything succeeded: a failed or killed
/// build leaves the old venv as it was, never a half one.
pub fn build_venv_with(
    python: &Path,
    venv: &Path,
    specs: &[String],
    constraints: &Path,
) -> anyhow::Result<()> {
    let cwd = venv.parent().unwrap_or(Path::new("."));
    let launcher = write_launcher(cwd)?;
    let build = fresh_build_dir(venv)?;
    let built = create_and_install(python, &launcher, &build, specs, constraints, cwd);
    if built.is_ok() {
        let _ = std::fs::remove_dir_all(venv); // the old, stale one
        if let Err(e) = std::fs::rename(&build, venv) {
            let _ = std::fs::remove_dir_all(&build);
            return Err(e).context("moving the new venv into place");
        }
    } else {
        let _ = std::fs::remove_dir_all(&build);
    }
    built
}

fn create_and_install(
    python: &Path,
    launcher: &Path,
    build: &Path,
    specs: &[String],
    constraints: &Path,
    cwd: &Path,
) -> anyhow::Result<()> {
    run(
        launched(python, launcher)
            .args(["-m", "venv"])
            .arg(build)
            .current_dir(cwd),
        "creating the Python venv",
    )?;
    run(
        launched(&venv_python(build), launcher)
            // Binary wheels only: nothing is built from source on the user's machine.
            .args(["-m", "pip", "install", "--disable-pip-version-check"])
            .args(["--only-binary=:all:", "-c"])
            .arg(constraints)
            .args(specs)
            .current_dir(cwd),
        "pip install",
    )
}

pub fn venv_python(venv: &Path) -> PathBuf {
    venv.join("bin/python")
}

#[cfg(test)]
mod tests;
