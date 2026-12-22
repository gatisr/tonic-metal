# Changelog

All notable changes to Tonic Metal. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-22

### Added

- **OmniVoice** (Metal): clone a voice from a short recording in Studio → Voices → New voice, then use it in documents, the API and Home Assistant. The first use downloads ~700 MB.
- **VoXtream3** (MLX): 72 languages with a female and a male voice each, and voice cloning without a transcript. About 12× faster than real time after warm-up. Needs Python 3.12 or 3.13. The first use downloads ~0.5 GB; the first clone adds about 1 GB and needs macOS 14.
- The voice decides the engine, and the engines run in parallel: a Home Assistant message does not wait for a long document on another engine.
- Only Supertonic is on at first. Turn the others on in Studio → Settings, where their files can also be deleted.
- Load, unload and memory mode for each engine, in the menu bar and in Studio. OmniVoice and VoXtream free their memory after 3 idle minutes.
- From Tonic Studio 1.5.0: the style mixer, text rules per engine, Whisper transcription and the new Voices page. See its [changelog](https://github.com/gatisr/tonic-studio/blob/main/CHANGELOG.md).

The OmniVoice and VoXtream weights are CC-BY-NC-4.0: **non-commercial use only**.

### Changed

- Building from source needs `cmake`, `ninja` and the submodule `vendor/omnivoice.cpp` (`git clone --recurse-submodules`).

## [0.1.2] - 2026-12-06

### Changed

- Documents convert in Turbo by default (`DEFAULT_THROTTLE_MS=0`): speech runs on the GPU / Neural Engine, so no pause between chunks is needed. Balanced and the other speeds stay available in Studio and the API.

## [0.1.1] - 2026-12-06

### Fixed

- Settings: typing a port is no longer changed to 1024 after the first digit. The port is put into the 1024–65535 range once you press Return, leave the field or close the window.

## [0.1.0] - 2026-12-06

First release.

### Server

- The Tonic Studio server and Studio as a native Apple Silicon binary: the Home Assistant / OpenAI-compatible `/v1/*` API, the web UI and audiobook conversion to MP3. Port 7789 by default, so it runs next to a Tonic Studio container.
- Diffusion and vocoder on CoreML, ~8–17x faster than Tonic Studio on the CPU:
  - `fp32` on the GPU, identical to ONNX (SNR ~87 dB);
  - `fp16` on the Neural Engine, 2x faster again with 5x less memory, slightly lossy.
- Fixed-shape buckets of 64 / 128 / 256 / 512 frames in one multifunction package; longer chunks fall back to ONNX.
- A taken port fails at once with a clear message and exit code 2.

### Menu bar app

- Starts, stops and restarts the server; the menu bar icon shows its state.
- Shows model and precision, voice count, app version, address, working folder, CPU, memory and uptime.
- Downloads the CoreML models on first start, with progress.
- One-click fixes:
  - port in use: the next free port, or stop the process holding it;
  - crash: automatic restart after 1 s, 5 s and 15 s;
  - missing models: download again, choose a models folder or switch precision;
  - engine error: the reason from the server.
- Watches a `tonic-metal` started from a terminal instead of starting a second one.
- Live, filterable logs, saved in `~/Library/Logs/Tonic Metal/` and rotated at 5 MB.
- Settings: port, network access, precision, working folder, models folder, language (English / Latviešu), open at login, auto-start and auto-restart. Changes save at once; server settings offer a restart to apply them.
- Checks GitHub once a day and shows when a newer version is available.

### Install

- `.dmg` and `.zip` on GitHub Releases, with `SHA256SUMS.txt`.
- `install.sh`: one command to install or update.
- CoreML models published as the `models-v1` release.

[0.2.0]: https://github.com/gatisr/tonic-metal/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/gatisr/tonic-metal/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/gatisr/tonic-metal/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/gatisr/tonic-metal/releases/tag/v0.1.0
