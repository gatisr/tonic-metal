<p align="center">
  <img src="img/logo.svg" width="128" alt="Tonic Metal logo">
</p>

<h1 align="center">Tonic Metal</h1>

<p align="center">
  <a href="https://github.com/gatisr/tonic-studio">Tonic Studio</a> for Apple Silicon Macs — text-to-speech on the GPU or Neural Engine via CoreML, plus cloned voices on Metal (OmniVoice) and on MLX (VoXtream).
</p>

---

## What it is

- **Same server:** the Home Assistant / OpenAI-compatible `/v1/*` API.
- **Same Studio:** the web UI and audiobook conversion to MP3.
- **Three engines in one app:** Supertonic on CoreML (fast), OmniVoice on Metal (cloned voices) and VoXtream on MLX (72 languages, built-in and cloned voices). The voice decides which one runs.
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
- **Engines:** per engine, Load / Unload, CPU and RAM of its worker, and the last RTF.
- **Updates:** once a day it checks the latest GitHub release and shows "Update available" with a link to it.
- **Errors you can fix with one click:**
  - Port in use: shows which process holds it, and offers the next free port or stopping that process.
  - Crash: shows the last error line and restarts the server, with a back-off (1 s, 5 s, 15 s).
  - Missing or failed models: shows which file, with "Download again", "Choose models folder" and switching to the other precision.
  - Engine error: shows the reason from the server.
- **Already running:** if a `tonic-metal` started from a terminal already holds the port, the app watches that one instead of starting a second.
- **Logs** like `docker logs -f`: live, filterable, warnings and errors in colour. Saved in `~/Library/Logs/Tonic Metal/` (rotated at 5 MB).
- **Settings:** port, network access, precision, working folder, models folder, language (System / English / Latviešu), open at login, auto-start, auto-restart. The model mode of each engine is set in the popover (and in the Studio settings, with the idle minutes and the text rules switch).
- **Light on resources:** native SwiftUI, ~18 MB of memory and no CPU use while idle. It checks the server every 2 s only while its window is open or the server is starting up, otherwise once a minute.

<img src="img/app-logs.png" width="820" alt="Logs window">
<img src="img/app-settings.png" width="480" alt="Settings window">

## Engines and voices

| Engine | Runs on | Voices | Best for |
|---|---|---|---|
| **Supertonic** | CoreML (GPU or Neural Engine) | Built-in `M1`–`M5`, `F1`–`F5`, imported `.json` styles | Home Assistant, long documents |
| **OmniVoice** | Metal, via [omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) | Cloned voices (made from a short recording) | Your own voice, other voices you may use |
| **VoXtream** | MLX, Python worker ([VoXtream3-MLX](https://huggingface.co/dilit/VoXtream3-MLX)) | Built-in `<lang>-female` / `<lang>-male` (160), and cloned voices (no transcript needed) | Many languages (72, incl. Latvian) |

- **The voice decides the engine.** Supertonic styles and imported voices go to Supertonic; a cloned voice goes to the engine that cloned it (OmniVoice or VoXtream); VoXtream built-in voices go to VoXtream. Voice names are unique across all engines.
- **Supertonic stays the default:** `/v1/health` reports it, and requests without `voice` use the `default_voice` setting if set (its engine decides), else Supertonic.
- **Engines run in parallel.** A Home Assistant request to a Supertonic voice does not wait for an OmniVoice document. They share the GPU, so each is somewhat slower while several run.
- **Model mode per engine** (Studio → Settings, and the menu bar):

| Mode | Behavior |
|---|---|
| `pinned` | Always loaded (default for Supertonic) |
| `idle` | Unloaded after N idle minutes (default for OmniVoice and VoXtream: 3 min) |
| `on_demand` | Unloaded after each job |

- **OmniVoice options:** steps default 16 (range 8–32; Supertonic as before). **Speed** is not supported by OmniVoice and is ignored.
- **VoXtream options:** no steps or speed control (both are disabled in the form). Any voice can speak any of the 72 languages. The model says at most about 20 s per call, so the backend cuts longer text (after the text rules) into pieces of at most 150 characters at sentence, clause or word boundaries and joins the audio; a piece the model still refuses is halved. Text with nothing to pronounce (`* * *`, emoji) becomes a short silence. Arabic, Mandarin, Hebrew, Japanese, Mongolian, Maltese, Thai and Cantonese are not offered: their frontends need the heavy `all-languages` extra (torch, ~2 GB), which is not installed.
- **VoXtream setup:** the first use downloads ~0.5 GB into `MODELS_DIR/voxtream/` and builds a Python virtual environment there. It needs **Python 3.12 or 3.13** on the Mac (newer versions have no binary wheels for the dependencies; only binary wheels are installed) (for example `brew install python@3.12`) and **macOS 14 or newer** (the MLX wheels do not install on 13; this is checked before anything is downloaded). Without it only VoXtream is unavailable, with a clear error; the other engines work.
- **VoXtream speed:** about 12× faster than real time on Apple Silicon after warm-up; the first synthesis is slower.
- **Text rules** (numbers, abbreviations…) apply to every engine and can be switched off per engine in Settings. Supertonic can run without them too, but then it reads numbers and abbreviations poorly. The Text rules page has **Apply to** switches for each engine.
- **Supertonic style mixer:** Voices → Supertonic → **Mix a style** combines 2–4 styles with weights into a new custom style, saved under its name. API: `POST /v1/styles/mix` with `{name, parts:[{style, weight}], overwrite}`.

## Voice cloning (OmniVoice and VoXtream)

1. Studio → **Voices** → **New voice**.
2. Upload or record a clip, and trim it.
3. Pick the engine (OmniVoice or VoXtream), and for OmniVoice enter what is said in the clip or let Whisper transcribe it (see below). VoXtream needs no transcript.
4. Save.

Or over the API:

```sh
curl -X POST http://127.0.0.1:7789/api/voices -F audio=@clip.wav -F name="My voice" -F language=lv -F engine=omnivoice --form-string ref_text="…"
```

`engine` (`omnivoice` or `voxtream`) is optional: the default is the first engine that clones; an unknown one is 400. VoXtream takes no `ref_text`.

The answer contains the voice `id`. Use it as `voice` in `/v1/tts`, `/v1/audio/speech` and documents.

- **First clone:** downloads the OmniVoice weights (~700 MB: `omnivoice-base-Q4_K_M.gguf` and `omnivoice-tokenizer-Q8_0.gguf`) into `MODELS_DIR/omnivoice/`. Progress shows in the Studio and the menu bar. The weights are downloaded only when a clone, a load, or a `pinned` mode needs them; if none does, they are never downloaded.
- **VoXtream cloning:** the clip must be at least 3 s; only its first 20 s are used (after loudness normalisation). The first clone builds a separate PyTorch environment in `MODELS_DIR/voxtream/clone-venv` (~0.7 GB, minutes; Python 3.12 or 3.13 and macOS 14+ as for VoXtream) and downloads the Mimi and ReDimNet2 checkpoints (~0.4 GB) into `clone-cache`. Later clones take a few seconds. VoXtream itself uses ~0.8 GB on disk (weights ~480 MB, venv ~320 MB). The clone environment is created only when you clone, in a temporary folder that is renamed into place when complete.
- **Licenses:** OmniVoice weights are **CC-BY-NC-4.0 (non-commercial)**. The audio tokenizer is under the Boson Higgs Audio 2 Community License. omnivoice.cpp is MIT.

> [!WARNING]
> Clone only your own voice, or a voice you have permission to use.

### Speech recognition (optional)

Whisper transcribes the reference clip. Studio → Settings → Speech recognition:

- a Wyoming server, for example `wyoming-faster-whisper` at `tcp://<host>:10300`; or
- an OpenAI-compatible `/v1/audio/transcriptions` URL.

Nothing is bundled or started. Without it, type the reference text yourself.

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

OmniVoice (cloned voices), same machine:

| Case | Result |
|---|---|
| ~15 s of speech, 16 steps | ~7.5 s (RTF ~0.5); 32 steps: RTF ~1.0 |
| Short texts | fixed cost of ~2–3 s |
| Model load | ~2.3 s each time the worker starts |
| Worker memory | ~0.83–1.0 GB while loaded (Q4_K_M + Q8_0), all freed on unload |
| 10 h audiobook | ~5 h with OmniVoice vs ~7 min with Supertonic |

The model runs in a `--worker` child process of the same binary, so unloading returns all its memory.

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

Run the command again to update. The models stay in `~/Library/Application Support/Tonic Metal/models`, or in another folder set in **Settings → Models folder**. OmniVoice weights are downloaded only when you first clone a voice, load the model, or use a pinned mode.

> [!IMPORTANT]
> The app is ad-hoc signed, not notarized. If macOS blocks the `.dmg` copy, run `xattr -dr com.apple.quarantine "/Applications/Tonic Metal.app"`.

### From source

**Requirements:** Apple Silicon Mac, Rust ≥ 1.92, `cmake` and `ninja` (`brew install cmake ninja`, for the OmniVoice build), Python 3.12 (model conversion; also needed by `cargo test`, and at runtime by VoXtream, which accepts 3.12 or 3.13 and macOS 14 or newer).

1. Clone with the submodule (`vendor/omnivoice.cpp`):
   ```bash
   git clone --recurse-submodules https://github.com/gatisr/tonic-metal
   ```
   In an existing clone: `git submodule update --init --recursive`.
2. Build the server (`build.rs` builds `vendor/omnivoice.cpp`):
   ```bash
   cargo build --release
   ```
3. Run it once to download the ONNX models (~400 MB into `models/`), then `Ctrl+C`:
   ```bash
   ./target/release/tonic-metal
   ```
4. Convert the models to CoreML (~1–2 min):
   ```bash
   python3.12 -m venv .venv && .venv/bin/pip install -r convert/requirements.txt
   cd convert && ../.venv/bin/python build_models.py
   ```
5. Start it and open <http://127.0.0.1:7789>:
   ```bash
   ./target/release/tonic-metal
   ```

6. Optional: build the menu bar app into `build/Tonic Metal.app` (add `dmg` for a disk image):
   ```bash
   macos/build.sh
   ```

> [!NOTE]
> On first start the CoreML models are compiled once: fp32 ~3 s, fp16 ~20 s.

### Releases

- **App:** add the version to [CHANGELOG.md](CHANGELOG.md), then push a tag such as `v0.2.0`. GitHub Actions runs the checks (fmt, clippy, tests, shellcheck, app build and tests), then publishes the `.dmg`, the `.zip` and `SHA256SUMS.txt`. A release created by hand on GitHub works too (but it is not recommended): its text stays, and the files are added when the build is done.
- **Models:** run **Actions → Models** by hand once, and again only when the conversion changes. It builds the CoreML models on a Mac runner and uploads `coreml-fp16.zip` and `coreml-fp32.zip` to the `models-v1` release. The app downloads them from there.

## Environment variables

All [Tonic Studio environment variables](https://github.com/gatisr/tonic-studio#readme) work. Differences:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `7789` | Set `7788` to replace Tonic Studio |
| `HOST` | `127.0.0.1` | Use `0.0.0.0` for access from other machines |
| `COREML_PRECISION` | `fp32` | `fp32` = GPU, `fp16` = Neural Engine |
| `DEFAULT_THROTTLE_MS` | `0` | Turbo: no pause between document chunks (Tonic Studio: `1500`, Balanced) |
| `DEFAULT_LANG` | `en` | Default language; the Studio setting "Default language" (`default_lang` in `/api/settings`) overrides it in the Studio only; `/v1` (Home Assistant) always uses `DEFAULT_LANG` |
| `MODELS_DIR` / `DATA_DIR` / `OUTPUT_DIR` | `./models` / `./data` / `./output` | Kept separate from the Tonic Studio container. OmniVoice weights go to `MODELS_DIR/omnivoice/`, VoXtream to `MODELS_DIR/voxtream/` |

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

- **Server** — Tonic Studio used as a library (`tonic_studio::api::serve_with`); Tonic Metal adds the `CoreMlBackend`, the OmniVoice and the VoXtream engines.
- **OmniVoice** — `src/omnivoice/`: FFI to `vendor/omnivoice.cpp` (Metal), a worker process that loads and unloads the model, and the weight download.
- **VoXtream** — `src/voxtream/`: a Python bridge in the same worker process pattern, with the venv and weight download on first use.
- **Fixed shapes** — CoreML models come in buckets of 64 / 128 / 256 / 512 frames (up to ~35 s of speech per chunk), all in one multifunction package with shared weights.
- **Longer chunks** fall back to the regular ONNX path automatically (loaded on first use, a few seconds).
- **Padding fix** — the `vector_estimator` graph is patched so bucket padding does not corrupt the output.

Details: [CONVERSION.md](CONVERSION.md).

### Why not Docker

CoreML, the Neural Engine and Metal exist only on macOS itself. Docker on a Mac runs a Linux VM with CPU only. OmniVoice on CPU is about 8x slower (RTF ~4), so it is unusable without a GPU; there is no Docker or Linux build.

## Known limits

- The speed numbers above are measured on an Apple M4 Pro; other Macs differ.
- Cancelling an OmniVoice job takes effect between its internal pieces. After a grace period the worker is killed, and it restarts on the next job.
- A worker that dies on its own counts as a lost model: the server unloads it, loads it again and re-runs the request once (so an idle death or a single crash is invisible); only if that load fails (the usual failure and retry backoff) or the model is lost twice in a row does the request get 503 `model_lost`.
- The VoXtream clone environment checks the speaker-encoder source (a GitHub `codeload` tar.gz of a pinned commit) against a SHA-256; GitHub does not guarantee those archives are byte-stable, so a failed check after a GitHub change means the pin must be updated (per-file raw URLs would be the alternative). Python output written natively (not through `sys.stdout`) is not redirected from the bridge and clone scripts' frames.
- Several engines at once share the GPU and Neural Engine, so each runs slower.

## Layout

| Path | Contents |
|---|---|
| `src/` | Rust: CoreML backend, `src/omnivoice/` (OmniVoice engine: FFI, download), `src/voxtream/` (VoXtream engine: Python bridge, venv, download), `src/worker_proc.rs` (worker process shared by both) and `main` |
| `vendor/omnivoice.cpp` | Submodule: omnivoice.cpp, built by `build.rs` |
| `macos/` | Swift: the menu bar app, `build.sh` for the `.app` / `.dmg` |
| `tests/` | Tests; `tests/fixtures/`: a CC0 reference clip and a small EPUB |
| `.github/workflows/` | CI checks; release on `v*` tags |
| `convert/` | Python: ONNX → CoreML conversion and measurements |
| `models/` | ONNX and CoreML models (not in git) |
| `CONVERSION.md` | Conversion path, quality and speed measurements |
| `CHANGELOG.md` | Changes in each version |

## License

Code — [MIT](LICENSE). Model weights:

- Supertonic 3 — [BigScience OpenRAIL-M](https://huggingface.co/supertone-oss-archive/supertonic-3).
- OmniVoice — **CC-BY-NC-4.0 (non-commercial)**; its audio tokenizer — Boson Higgs Audio 2 Community License; omnivoice.cpp — MIT.
- VoXtream3 — **CC-BY-NC-4.0 (non-commercial)**; MLX port by [dilit/VoXtream3-MLX](https://huggingface.co/dilit/VoXtream3-MLX). Built-in voice profiles are derived from FLEURS-R and Common Voice; attribution is in the downloaded `voices/README.md`. Cloning downloads the Mimi (`kyutai/moshiko-pytorch-bf16`) and ReDimNet2 (PalabraAI `redimnet2`) checkpoints, each under its own licence (see their model cards and repositories) in addition to VoXtream's CC-BY-NC-4.0.
