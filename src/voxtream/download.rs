//! First-run setup of VoXtream: pinned weights and voice profiles, the Python venv, the bridge.
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use tonic_studio::engine_spec::Progress;

use super::clone_env::{CLONE_SCRIPT, SCRIPT_NAME};
use super::profile::validate_profile;
use super::python::{build_venv, preflight, search_dirs, venv_is_usable};
use crate::omnivoice::download::{ensure_models_from, files_present};

const REPO: &str = "dilit/VoXtream3-MLX";
const REVISION: &str = "49da70495d7c4fbc472d2f21b3afb64a1031788f";
pub const SAMPLE_RATE: u32 = 24_000;
pub const WHEEL: &str = "voxtream3_mlx-0.3.0-py3-none-any.whl";
/// (file name, exact size in bytes).
pub const FILES: [(&str, u64); 5] = [
    ("config.json", 2_181),
    ("phoneme_vocab.json", 2_565),
    ("model-kquants.safetensors", 420_512_031),
    ("mimi-decoder-fp16.safetensors", 81_425_576),
    (WHEEL, 111_861),
];
/// The 80 languages of the model (`config.json`), also the voice-profile prefixes.
pub const VOICE_LANGUAGES: [&str; 80] = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bs", "ca", "cmn", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "ga", "gn", "gu", "he", "hi", "hr", "hu",
    "hy", "id", "is", "it", "ja", "ka", "kk", "kn", "ko", "ku", "ky", "lt", "lv", "mi", "mk", "ml",
    "mn", "mr", "ms", "mt", "nb", "ne", "nl", "om", "or", "pa", "pl", "pt", "ro", "ru", "sd", "sk",
    "sl", "sq", "sr", "sv", "sw", "ta", "te", "th", "ti", "tr", "tt", "ug", "uk", "ur", "uz", "vi",
    "yue",
];
/// Their frontends are in the `all-languages` extra (with torch, ~2 GB): not installed, so not offered.
pub const SPECIALIST_LANGUAGES: [&str; 8] = ["ar", "cmn", "he", "ja", "mn", "mt", "th", "yue"];
const PROFILE_EXT: &str = ".safetensors";
const VOICES_README: &str = "README.md";
const BRIDGE: &str = include_str!("bridge.py");
/// Exact versions of every transitive dependency, as resolved when the wheel was pinned.
const CONSTRAINTS: &str = include_str!("constraints.txt");
const MARKER: &str = "venv/.ready";

/// The weights are in `dir` (the engine counts as installed; the venv is built on enabling).
pub fn installed(dir: &Path) -> bool {
    files_present(&FILES, dir)
}

/// What the venv was built from: the wheel and every pin (a changed pin rebuilds it).
fn venv_stamp() -> String {
    format!("{WHEEL}\n{CONSTRAINTS}")
}
/// Percent of the progress bar the big files take; the rest is the voices.
const FILES_PERCENT: u32 = 95;
const PERCENT: u32 = 100;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const READ_TIMEOUT: Duration = Duration::from_secs(60);

fn base_url() -> String {
    format!("https://huggingface.co/{REPO}/resolve/{REVISION}")
}

/// Downloads what is missing, builds the venv once, writes the bridge. Idempotent.
pub fn ensure_ready(dir: &Path, progress: &Progress) -> anyhow::Result<()> {
    ensure_ready_in(&search_dirs(), &base_url(), dir, progress)
}

/// [`ensure_ready`] with the Python search dirs and download base given (test seam).
fn ensure_ready_in(
    dirs: &[PathBuf],
    base: &str,
    dir: &Path,
    progress: &Progress,
) -> anyhow::Result<()> {
    // A missing Python or an old macOS must fail now, not after ~0.5 GB of downloads.
    let python = (!venv_is_current(dir))
        .then(|| preflight(dirs))
        .transpose()?;
    ensure_models_from(base, &FILES, dir, &|p| {
        progress(((p as u32 * FILES_PERCENT) / PERCENT) as u8)
    })?;
    ensure_voices(base, dir)?;
    std::fs::write(dir.join("bridge.py"), BRIDGE)?;
    std::fs::write(dir.join(SCRIPT_NAME), CLONE_SCRIPT)?;
    if let Some(python) = python {
        let (venv, marker) = (dir.join("venv"), dir.join(MARKER));
        let constraints = dir.join("constraints.txt");
        std::fs::write(&constraints, CONSTRAINTS)?;
        let _ = std::fs::remove_file(&marker);
        build_venv(&python, &venv, &dir.join(WHEEL), &constraints)?;
        std::fs::write(&marker, venv_stamp())?;
    }
    progress(PERCENT as u8);
    Ok(())
}

/// The venv was built for this wheel and its Python still runs, in the supported window.
fn venv_is_current(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(MARKER)).is_ok_and(|m| m == venv_stamp())
        && venv_is_usable(&dir.join("venv"))
}

/// The 160 profiles plus their licence note (CC-BY attribution).
pub fn ensure_voices(base: &str, dir: &Path) -> anyhow::Result<()> {
    let voices = dir.join("voices");
    std::fs::create_dir_all(&voices)?;
    let missing: Vec<String> = super::spec::voice_names()
        .into_iter()
        .map(|v| format!("{v}.safetensors"))
        .chain([VOICES_README.to_string()])
        .filter(|f| !voices.join(f).is_file())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()?;
    for f in missing {
        let url = format!("{base}/voices/{f}");
        rt.block_on(fetch_voice(&client, &url, &voices, &f))
            .with_context(|| format!("download {url}"))?;
    }
    Ok(())
}

/// One voice file, checked (a profile must be a valid one) and complete only once renamed.
async fn fetch_voice(
    client: &reqwest::Client,
    url: &str,
    voices: &Path,
    f: &str,
) -> anyhow::Result<()> {
    let bytes = client
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    anyhow::ensure!(!bytes.is_empty(), "empty file");
    if f.ends_with(PROFILE_EXT) {
        validate_profile(&bytes).map_err(anyhow::Error::msg)?;
    }
    let part = voices.join(format!("{f}.part"));
    std::fs::write(&part, &bytes)?;
    std::fs::rename(&part, voices.join(f))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_setup_is_not_redone() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        for (name, size) in FILES {
            std::fs::write(d.join(name), vec![0; size as usize]).unwrap();
        }
        std::fs::create_dir_all(d.join("voices")).unwrap();
        for v in super::super::spec::voice_names() {
            std::fs::write(d.join(format!("voices/{v}.safetensors")), b"x").unwrap();
        }
        std::fs::write(d.join("voices").join(VOICES_README), b"x").unwrap();
        fake_venv(d, "3.12.4", &venv_stamp());
        // No network and no Python are touched: everything is present.
        ensure_ready(d, &|_| {}).unwrap();
        assert!(d.join("bridge.py").is_file());
    }

    #[test]
    fn missing_python_fails_before_any_download() {
        let (tmp, no_python) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        // Nothing listens there: reaching the download would give a connection error instead.
        let err = ensure_ready_in(
            &[no_python.path().into()],
            "http://127.0.0.1:1",
            tmp.path(),
            &|_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("needs Python"), "{err:#}");
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
    }

    fn fake_venv(dir: &Path, version: &str, marker: &str) {
        let bin = dir.join("venv/bin");
        std::fs::create_dir_all(&bin).unwrap();
        let python = bin.join("python");
        std::fs::write(&python, format!("#!/bin/sh\necho Python {version}\n")).unwrap();
        std::fs::set_permissions(&python, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
        std::fs::write(dir.join(MARKER), marker).unwrap();
    }

    #[test]
    fn venv_is_rebuilt_for_another_wheel_a_missing_or_too_new_python() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        assert!(!venv_is_current(d), "nothing there");
        fake_venv(d, "3.12.4", &venv_stamp());
        assert!(venv_is_current(d));
        fake_venv(d, "3.12.4", "voxtream3_mlx-0.2.0-py3-none-any.whl");
        assert!(!venv_is_current(d), "another wheel");
        fake_venv(d, "3.12.4", WHEEL);
        assert!(!venv_is_current(d), "the wheel name alone, other pins");
        fake_venv(d, "3.14.0", WHEEL);
        assert!(!venv_is_current(d), "python outside the window");
        std::fs::remove_file(d.join("venv/bin/python")).unwrap();
        assert!(!venv_is_current(d), "base python vanished");
    }

    #[test]
    fn language_list_is_the_models_80() {
        assert_eq!(VOICE_LANGUAGES.len(), 80);
        assert!(
            VOICE_LANGUAGES.windows(2).all(|w| w[0] < w[1]),
            "sorted, unique"
        );
        assert!(
            SPECIALIST_LANGUAGES
                .iter()
                .all(|l| VOICE_LANGUAGES.contains(l))
        );
    }
}
