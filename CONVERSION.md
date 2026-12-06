<p align="center">
  <img src="img/logo.svg" width="96" alt="Tonic Metal logo">
</p>

# Conversion: Supertonic 3 ONNX → CoreML

How the four Supertonic 3 ONNX graphs become CoreML models, why this path was chosen, and what the measurements show. All numbers were measured on an Apple M4 Pro.

**Contents**

1. [Where the time goes](#1-where-the-time-goes)
2. [Source models](#2-source-models)
3. [Choosing a path](#3-choosing-a-path)
4. [Vocoder](#4-vocoder)
5. [vector_estimator and padding](#5-vector_estimator-and-padding)
6. [Final models](#6-final-models)
7. [Limitations](#7-limitations)
8. [Reproducing](#8-reproducing)

---

## 1. Where the time goes

One `synth()` call on the CPU, 5.34 s of audio, 8 diffusion steps:

| Stage | ms | Share | |
|---|---:|---:|---|
| `duration_predictor` | 3.0 | 0.6 % | |
| `text_encoder` | 8.5 | 1.8 % | |
| **`vector_estimator`** (8 steps) | **423.9** | **89.2 %** | ████████████████████ |
| `vocoder` | 39.8 | 8.4 % | ██ |

**Takeaway:** `vector_estimator` is the only stage called repeatedly (8x), so it is priority #1. More steps only grow its share.

> [!NOTE]
> On macOS `ort` uses the CoreML EP by default, so these "CPU" numbers partly go through it. With `PreferCPU`: dp 1.2 ms, text_enc 4.4 ms, vector_est 103 ms/step, vocoder 20 ms. Tonic Metal runs dp and text_encoder with `PreferCPU`.

## 2. Source models

The weights are upstream [supertonic-3](https://huggingface.co/supertone-oss-archive/supertonic-3) v1.7.3 (SHA-256 matches the HF LFS metadata).

| Model | Opset | Nodes | Dtype |
|---|---:|---:|---|
| `duration_predictor` | 19 | 1086 | FLOAT |
| `text_encoder` | 19 | 1934 | FLOAT |
| `vector_estimator` | 19 | 1004 | FLOAT + INT64 constants |
| `vocoder` | 19 | 401 | FLOAT |

Two facts drive everything else:

1. **Opset 19** — newer than most converters handle.
2. **All inputs have dynamic length** (`text_length`, `latent_length`).

## 3. Choosing a path

| Path | Result | Reason |
|---|---|---|
| ONNX → PyTorch → coremltools | ❌ | `onnx2torch` stops at opset ~16; downgrading the opset fails on `Pad` (no adapter below 19) |
| `coremltools.converters.onnx` | ❌ | removed in coremltools 9 |
| Ready-made community bundle ([FluidInference/supertonic-3-coreml](https://huggingface.co/FluidInference/supertonic-3-coreml)) | ⚠️ reference | same weights, but slower and lossier (see below); a black box |
| ONNX Runtime CoreML EP | ❌ | graph splits into 15 partitions, 3.1x **slower** than the CPU EP |
| **[`onnx2coreml`](https://github.com/devin-lai/onnx2coreml) → MIL** | ✅ | 100 % op coverage for all 4 graphs |

```mermaid
flowchart LR
    A[ONNX graph] --> P["patch_vest.py<br/>(vector_estimator only)"]
    P --> C["onnx2coreml<br/>fixed shapes"]
    A --> C
    C --> M["MIL → .mlpackage<br/>fp16 / fp32"]
    M --> F["multifunction package<br/>b64 · b128 · b256 · b512"]
```

**Limitation:** `onnx2coreml` does not support dynamic shapes, so fixed-length buckets are required. The measurements show this is an advantage — CoreML plans fixed shapes ahead of time.

**Risk:** `onnx2coreml` is a new, single-author project. Acceptable because conversion is a one-off offline step with a numerically verifiable result; production runs Apple's CoreML.

## 4. Vocoder

A real latent (1×144×72) from a spoken sentence, reference is ONNX CPU fp32. 3 warm-ups + 12 runs, median.

| Path | ms | SNR dB |
|---|---:|---:|
| ONNX CPU EP fp32 (baseline) | 17.10 | — |
| ONNX CoreML EP | 53.72 | 101.8 |
| CoreML fp32 / CPU | 16.40 | 112.2 |
| CoreML fp32 / GPU | 6.11 | 102.0 |
| CoreML fp16 / GPU | 5.38 | 40.2 |
| **CoreML fp16 / Neural Engine** | **2.49** | **36.1** |
| Community bundle (Neural Engine) | 7.57 | 27.7 |

**What it means:**

- ✅ **Conversion is lossless** — fp32 gives 112 dB, i.e. fp32 rounding level.
- ⚡ **fp16 + Neural Engine is 6.9x faster** than ONNX CPU.
- 🔍 **The Neural Engine is really used** — compute plan: 109/110 ops, 99.6 % of cost on the ANE.
- ⚠️ **fp32 does not run on the ANE** — `CPU_AND_NE` fp32 falls back to the CPU.
- 🔇 **fp16 error is proportional to the signal** — masked by speech, not hiss in pauses.

Mixed precision is not worth it:

| fp32 ops | ms | SNR dB | Size |
|---|---:|---:|---:|
| none (pure fp16) | **2.49** | 36.1 | 50.8 MB |
| `layer_norm` | 7.55 | 36.1 | 50.8 MB |
| `layer_norm` + `batch_norm` + `conv` | 23.77 | 42.0 | 101.5 MB |

## 5. vector_estimator and padding

A fixed shape means each request must be padded up to the next bucket.

| Model | Convolutions pad | Zero-padded bucket |
|---|---|---|
| `vocoder` | left only | ✅ valid region unchanged (50.5 dB); the tail **must be trimmed** |
| `vector_estimator` | both sides, `Pad mode=edge` | ❌ SNR 3.1 dB after 8 steps |

**Problem:** all 28 ConvNeXt `dwconv` layers repeat the last frame. At exact length the boundary sees frame L-1; in a bucket it sees zeros. The error accumulates over steps.

**Fix** (`convert/patch_vest.py`, applied automatically):

1. Before each edge `Pad`, replace the input `x` with `x + last · (1 − mask)`.
2. `last` = frame L-1, selected with a one-hot from `latent_mask`.
3. Elementwise + ReduceSum only — stays on the ANE, graph inputs unchanged.

| Bucket 128, 8 steps, vs exact ONNX | ms/step | SNR dB |
|---|---:|---:|
| ORT fp32, original graph | — | 3.1 |
| ORT fp32, patched graph | — | 106.0 |
| CoreML fp32 / GPU | 11.78 | 86.9 |
| CoreML fp16 / Neural Engine | 4.72 | 27.9 |

## 6. Final models

`convert/build_models.py` builds four multifunction packages — weights are stored once for all buckets:

| Package | Functions | Runs on |
|---|---|---|
| `VectorEstimator_fp16` | `b64` … `b512` | Neural Engine |
| `VectorEstimator_fp32` | `b64` … `b512` | GPU |
| `Vocoder_fp16` | `b64` … `b512` | Neural Engine |
| `Vocoder_fp32` | `b64` … `b512` | GPU |

`vector_estimator` time per bucket (ms/step):

| Bucket (frames) | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| fp16 / Neural Engine | 2.30 | 4.75 | 10.96 | 26.14 |
| fp32 / GPU | 8.73 | 11.55 | 20.28 | 37.49 |

## 7. Limitations

- **Fixed shapes** — chunks over 512 frames (~35 s) go through ONNX.
- **fp16 quality** — SNR is an argument, not proof; listen for yourself.
- **`onnx2coreml` 1.1.0** — a young project; the generated `.mlpackage` files stay valid without it.

## 8. Reproducing

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r convert/requirements.txt
cd convert
```

| Script | What it does |
|---|---|
| `build_models.py` | **Final models** for the server |
| `inspect_onnx.py` | Graph opset, nodes, inputs |
| `make_fixture.py` | Real reference latent + ONNX output |
| `convert_vocoder.py`, `verify_vocoder.py` | Vocoder conversion and table |
| `bucket_test.py`, `padding_test.py` | Bucket and mixed-precision experiments |
| `computeplan.py` | Proof that it runs on the Neural Engine |
| `convert_model.py` | Any of the 4 models with fixed dimensions |
| `check_vest.py` | `vector_estimator` check |
| `compare_community.py` | Comparison with the community bundle (download it to `/tmp/fluid` first) |
| `try_onnx2torch.py`, `try_downgrade.py` | Evidence for the rejected paths (`try_onnx2torch.py` also needs `pip install torch onnx2torch`) |

The experiment scripts read single-bucket packages that `build_models.py` does not make. Build them first (after `make_fixture.py`):

```bash
../.venv/bin/python convert_vocoder.py --length 128                          # computeplan, padding_test
../.venv/bin/python convert_vocoder.py --length 72 --precision fp32          # verify_vocoder (L of the fixture)
../.venv/bin/python convert_vocoder.py --length 72                           # verify_vocoder, bucket_test
../.venv/bin/python convert_model.py vector_estimator --dims text_length=128 latent_length=128 --suffix _T128L128   # check_vest
```

Source ONNX models are read from the server's `models/` folder, or from `STUDIO_DIR` if it has none (see `convert/common.py`).
