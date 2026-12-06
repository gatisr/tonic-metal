<p align="center">
  <img src="img/logo.svg" width="128" alt="Tonic Metal logo">
</p>

<h1 align="center">Tonic Metal</h1>

<p align="center">
  <a href="https://github.com/gatisr/tonic-studio">Tonic Studio</a> for Apple Silicon Macs — text-to-speech on the GPU or Neural Engine via CoreML.
</p>

---

## What it is

- **Same server:** the Home Assistant / OpenAI-compatible `/v1/*` API.
- **Same Studio:** the web UI and audiobook conversion to MP3.
- **Different engine:** diffusion and vocoder run through CoreML instead of the CPU — **~8–17x faster**.
- **Native macOS binary** on port **7789**, so it can run next to a Tonic Studio container (7788).
- **Menu bar app** to start, stop and watch the server, in English and Latvian.

## Menu bar app

<p>
  <img src="img/app-running.png" width="340" alt="Menu bar popover: server running, model, address, folder, CPU and memory">
  <img src="img/app-port-busy.png" width="340" alt="Menu bar popover: port in use by another process, with fixes">
</p>

- **Easy start:** on first start it downloads the models by itself, with progress.
- **Status at a glance:** the menu bar icon shows the server state: running, loading, stopped or error.
- **Details:** model and precision, voice count, app version, address, working folder, CPU, memory and uptime.
- **Updates:** once a day it checks the latest GitHub release and shows "Update available" with a link to it.
- **Errors you can fix with one click:**
  - Port in use: shows which process holds it, and offers the next free port or stopping that process.
  - Crash: shows the last error line and restarts the server, with a back-off (1 s, 5 s, 15 s).
  - Missing or failed models: shows which file, with "Download again", "Choose models folder" and switching to the other precision.
  - Engine error: shows the reason from the server.
- **Already running:** if a `tonic-metal` started from a terminal already holds the port, the app watches that one instead of starting a second.
- **Logs** like `docker logs -f`: live, filterable, warnings and errors in colour. Saved in `~/Library/Logs/Tonic Metal/` (rotated at 5 MB).
- **Settings:** port, network access, precision, working folder, models folder, language (System / English / Latviešu), open at login, auto-start, auto-restart.
- **Light on resources:** native SwiftUI, ~18 MB of memory and no CPU use while idle. It checks the server every 2 s only while its window is open or the server is starting up, otherwise once a minute.

<img src="img/app-logs.png" width="820" alt="Logs window">
<img src="img/app-settings.png" width="480" alt="Settings window">

## Speed

Apple M4 Pro, `/v1/tts`, voice M3, 8 steps, median of 5 requests:

| Engine | 5.3 s audio | 25.7 s audio | Memory |
|---|---:|---:|---:|
| Tonic Studio, Docker (6 CPU) | 1.04 s | 4.46 s | 616 MB |
| Tonic Studio, native ONNX CPU | 0.86 s | 3.82 s | 598 MB |
| **Tonic Metal fp32** (GPU) | **0.110 s** | **0.463 s** | 825 MB |
| **Tonic Metal fp16** (Neural Engine) | **0.050 s** | **0.298 s** | 157 MB |

| Precision | Quality vs ONNX | Use when |
|---|---|---|
| `fp32` (default) | identical (SNR ~87 dB) | no compromises |
| `fp16` | slightly lossy (SNR ~28 dB) | 2x faster, 5x less memory |

## Install

### The app (easy start)

Apple Silicon Mac, macOS 13 or later.

1. Download `Tonic-Metal-<version>.dmg` from [Releases](https://github.com/gatisr/tonic-metal/releases) and drag **Tonic Metal** into Applications. Or use one command:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/gatisr/tonic-metal/main/install.sh | bash
   ```
2. Open it. The waveform icon appears in the menu bar. On first start it downloads the models by itself (once, with progress):
   - the CoreML models, ~170 MB for fp16 or ~335 MB for fp32;
   - the ONNX models, ~400 MB.
3. Click **Open Studio**: the web UI opens in the browser.

Run the command again to update. The models stay in `~/Library/Application Support/Tonic Metal/models`, or in another folder set in **Settings → Models folder**.

> [!IMPORTANT]
> The app is ad-hoc signed, not notarized. If macOS blocks the `.dmg` copy, run `xattr -dr com.apple.quarantine "/Applications/Tonic Metal.app"`.

### From source

**Requirements:** Apple Silicon Mac, Rust ≥ 1.92, Python 3.12 (only for model conversion).

1. Build the server:
   ```bash
   cargo build --release
   ```
2. Run it once to download the ONNX models (~400 MB into `models/`), then `Ctrl+C`:
   ```bash
   ./target/release/tonic-metal
   ```
3. Convert the models to CoreML (~1–2 min):
   ```bash
   python3.12 -m venv .venv && .venv/bin/pip install -r convert/requirements.txt
   cd convert && ../.venv/bin/python build_models.py
   ```
4. Start it and open <http://127.0.0.1:7789>:
   ```bash
   ./target/release/tonic-metal
   ```

5. Optional: build the menu bar app into `build/Tonic Metal.app` (add `dmg` for a disk image):
   ```bash
   macos/build.sh
   ```

> [!NOTE]
> On first start the CoreML models are compiled once: fp32 ~3 s, fp16 ~20 s.

### Releases

- **App:** add the version to [CHANGELOG.md](CHANGELOG.md), then push a tag such as `v0.2.0`. GitHub Actions runs the checks (fmt, clippy, tests, shellcheck, app build and tests), then publishes the `.dmg`, the `.zip` and `SHA256SUMS.txt`.
- **Models:** run **Actions → Models** by hand once, and again only when the conversion changes. It builds the CoreML models on a Mac runner and uploads `coreml-fp16.zip` and `coreml-fp32.zip` to the `models-v1` release. The app downloads them from there.

## Environment variables

All [Tonic Studio environment variables](https://github.com/gatisr/tonic-studio#readme) work. Differences:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `7789` | Set `7788` to replace Tonic Studio |
| `HOST` | `127.0.0.1` | Use `0.0.0.0` for access from other machines |
| `COREML_PRECISION` | `fp32` | `fp32` = GPU, `fp16` = Neural Engine |
| `DEFAULT_THROTTLE_MS` | `0` | Turbo: no pause between document chunks (Tonic Studio: `1500`, Balanced) |
| `MODELS_DIR` / `DATA_DIR` / `OUTPUT_DIR` | `./models` / `./data` / `./output` | Kept separate from the Tonic Studio container |

## How it works

```mermaid
flowchart LR
    T[Text] --> DP[duration_predictor]
    T --> TE[text_encoder]
    DP --> VE
    TE --> VE["vector_estimator<br/>8 diffusion steps"]
    VE --> VO[vocoder] --> W[Audio]

    classDef onnx fill:#e8eaed,stroke:#9aa0aa,color:#222
    classDef coreml fill:#7b6cff,stroke:#5a4bd6,color:#fff
    class DP,TE onnx
    class VE,VO coreml
```

| Stage | Share of time | Runs on |
|---|---:|---|
| `duration_predictor` + `text_encoder` | ~2 % | ONNX Runtime (CPU, exact length) |
| `vector_estimator` | ~89 % | CoreML |
| `vocoder` | ~8 % | CoreML |

- **Server** — Tonic Studio used as a library (`tonic_studio::api::serve_with`); Tonic Metal only adds `CoreMlBackend`.
- **Fixed shapes** — CoreML models come in buckets of 64 / 128 / 256 / 512 frames (up to ~35 s of speech per chunk), all in one multifunction package with shared weights.
- **Longer chunks** fall back to the regular ONNX path automatically (loaded on first use, a few seconds).
- **Padding fix** — the `vector_estimator` graph is patched so bucket padding does not corrupt the output.

Details: [CONVERSION.md](CONVERSION.md).

### Why not Docker

CoreML and the Neural Engine exist only on macOS itself. Docker on a Mac runs a Linux VM with CPU only.

## Layout

| Path | Contents |
|---|---|
| `src/` | Rust: CoreML backend and `main` |
| `macos/` | Swift: the menu bar app, `build.sh` for the `.app` / `.dmg` |
| `.github/workflows/` | CI checks; release on `v*` tags |
| `convert/` | Python: ONNX → CoreML conversion and measurements |
| `models/` | ONNX and CoreML models (not in git) |
| `CONVERSION.md` | Conversion path, quality and speed measurements |
| `CHANGELOG.md` | Changes in each version |

## License

Code — [MIT](LICENSE). Model weights — [Supertonic 3](https://huggingface.co/supertone-oss-archive/supertonic-3), BigScience OpenRAIL-M.
