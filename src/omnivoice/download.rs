//! First-run download of the two GGUF files (pinned revision, size-checked).
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, bail};
use tonic_studio::engine_spec::Progress;

const REPO: &str = "Serveurperso/OmniVoice-GGUF";
const REVISION: &str = "017094167b5c9ed565a5076ac9b3b93c5ecf5c73";
/// (file name, exact size in bytes).
pub(crate) const FILES: [(&str, u64); 2] = [
    ("omnivoice-base-Q4_K_M.gguf", 407_485_216),
    ("omnivoice-tokenizer-Q8_0.gguf", 288_889_600),
];
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const PERCENT: u64 = 100;
const READ_TIMEOUT: Duration = Duration::from_secs(60);

/// (model, codec) paths under `dir`.
pub fn model_paths(dir: &Path) -> (PathBuf, PathBuf) {
    (dir.join(FILES[0].0), dir.join(FILES[1].0))
}

fn present(path: &Path, size: u64) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.len() == size)
}

/// Every file of `files` is in `dir` with its exact size.
pub fn files_present(files: &[(&str, u64)], dir: &Path) -> bool {
    files
        .iter()
        .all(|(name, size)| present(&dir.join(name), *size))
}

/// The two OmniVoice files are in `dir`.
pub fn installed(dir: &Path) -> bool {
    files_present(&FILES, dir)
}

/// Downloads what is missing; `progress` gets percent over both files.
pub fn ensure_models(dir: &Path, progress: &Progress) -> anyhow::Result<()> {
    let base = format!("https://huggingface.co/{REPO}/resolve/{REVISION}");
    ensure_models_from(&base, &FILES, dir, progress)
}

/// Same as `ensure_models` with another base URL and file list (test seam).
pub fn ensure_models_from(
    base_url: &str,
    files: &[(&str, u64)],
    dir: &Path,
    progress: &dyn Fn(u8),
) -> anyhow::Result<()> {
    if files_present(files, dir) {
        return Ok(());
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let total: u64 = files.iter().map(|f| f.1).sum();
    let mut done = 0;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()?;
    for &(name, size) in files {
        let dest = dir.join(name);
        if !present(&dest, size) {
            let url = format!("{base_url}/{name}");
            tracing::info!("downloading {url}");
            rt.block_on(fetch(&client, &url, &dest, size, &mut |n| {
                progress((((done + n) * PERCENT) / total) as u8)
            }))
            .with_context(|| format!("download {url}"))?;
        }
        done += size;
        progress(((done * PERCENT) / total) as u8);
    }
    Ok(())
}

/// Streams `url` to `<file name>.part` next to `dest`, checks the size, renames. `on_bytes` gets bytes so far.
async fn fetch(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    size: u64,
    on_bytes: &mut dyn FnMut(u64),
) -> anyhow::Result<()> {
    let resp = client.get(url).send().await?.error_for_status()?;
    if resp.content_length().is_some_and(|n| n != size) {
        bail!(
            "server announced {:?} bytes, expected {size}",
            resp.content_length()
        );
    }
    let part = part_path(dest);
    // Always restarts from zero (no resume): a partial file is overwritten.
    let res = write_part(resp, &part, size, on_bytes).await;
    if res.is_err() {
        let _ = tokio::fs::remove_file(&part).await;
    }
    res?;
    tokio::fs::rename(&part, dest).await?;
    Ok(())
}

/// `dir/a.gguf` -> `dir/a.gguf.part`, whatever the file name or extension.
fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

async fn write_part(
    mut resp: reqwest::Response,
    part: &Path,
    size: u64,
    on_bytes: &mut dyn FnMut(u64),
) -> anyhow::Result<()> {
    use tokio::io::AsyncWriteExt;
    let mut file = tokio::fs::File::create(part).await?;
    let mut got = 0;
    while let Some(chunk) = resp.chunk().await? {
        file.write_all(&chunk).await?;
        got += chunk.len() as u64;
        if got > size {
            bail!("more than the expected {size} bytes");
        }
        on_bytes(got);
    }
    file.flush().await?;
    file.sync_all().await?;
    if got != size {
        bail!("got {got} bytes, expected {size}");
    }
    Ok(())
}
