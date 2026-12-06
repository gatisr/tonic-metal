"""Shared helpers: load tonic-studio Supertonic 3 assets and run the ONNX pipeline.

Source models are READ-ONLY; nothing here ever writes into tonic-studio.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

METAL = Path(__file__).resolve().parent.parent
# The server's own model folder (it downloads them on first start), else $STUDIO_DIR/models.
_MODELS = METAL / "models"
if not (_MODELS / "onnx/tts.json").exists() and "STUDIO_DIR" in os.environ:
    _MODELS = Path(os.environ["STUDIO_DIR"]) / "models"
ONNX_DIR = _MODELS / "onnx"
STYLE_DIR = _MODELS / "voice_styles"
FIX_DIR = METAL / "fixtures"

# Same sentence as the stage baseline in CONVERSION.md, so stage numbers stay comparable.
TEXT = "Virtuvē konstatēta ūdens noplūde. Lūdzu, nekavējoties pārbaudiet!"
LANG = "lv"
VOICE = "M3"
STEPS = 8
SEED = 1234


def cfg() -> dict:
    return json.loads((ONNX_DIR / "tts.json").read_text())


def encode(text: str) -> np.ndarray:
    """Port of tonic_text::preprocess::encode minus normalize_text.

    normalize_text only rewrites numbers/abbreviations/symbols into words; TEXT above has
    none, so the wrapped-and-indexed step alone reproduces what the Rust engine feeds the
    model for this sentence.
    """
    idx = json.loads((ONNX_DIR / "unicode_indexer.json").read_text())
    wrapped = f"<{LANG}>{text}</{LANG}>"
    ids = [idx[ord(c)] for c in wrapped if ord(c) < len(idx) and idx[ord(c)] >= 0]
    return np.array([ids], dtype=np.int64)


def style(name: str = VOICE) -> dict[str, np.ndarray]:
    d = json.loads((STYLE_DIR / f"{name}.json").read_text())
    out = {}
    for k in ("style_ttl", "style_dp"):
        t = d[k]
        out[k] = np.array(t["data"], dtype=np.float32).reshape(t["dims"])
    return out


def sessions(names):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4  # the server's ONNX default on this machine
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return {
        n: ort.InferenceSession(str(ONNX_DIR / f"{n}.onnx"), so, providers=["CPUExecutionProvider"])
        for n in names
    }


def make_latent():
    """Run dp -> text_encoder -> vector_estimator exactly as engine.rs does.

    Returns (latent, dur) where latent is the (1, 144, L) tensor the vocoder consumes.
    """
    c = cfg()
    sr = float(c["ae"]["sample_rate"])
    chunk = float(c["ae"]["base_chunk_size"] * c["ttl"]["chunk_compress_factor"])
    latent_ch = c["ttl"]["latent_dim"] * c["ttl"]["chunk_compress_factor"]

    s = sessions(["duration_predictor", "text_encoder", "vector_estimator"])
    st = style()
    text_ids = encode(TEXT)
    t = text_ids.shape[1]
    text_mask = np.ones((1, 1, t), dtype=np.float32)

    dur = s["duration_predictor"].run(
        None, {"text_ids": text_ids, "style_dp": st["style_dp"], "text_mask": text_mask}
    )[0]
    dur = min(float(np.ravel(dur)[0]), 300.0)

    text_emb = s["text_encoder"].run(
        None, {"text_ids": text_ids, "style_ttl": st["style_ttl"], "text_mask": text_mask}
    )[0]

    latent_len = max(int((dur * sr + chunk - 1.0) // chunk), 1)
    rng = np.random.default_rng(SEED)
    xt = rng.standard_normal((1, latent_ch, latent_len)).astype(np.float32)
    latent_mask = np.ones((1, 1, latent_len), dtype=np.float32)
    total_step = np.array([STEPS], dtype=np.float32)

    for step in range(STEPS):
        xt = s["vector_estimator"].run(
            None,
            {
                "noisy_latent": xt,
                "text_emb": text_emb,
                "style_ttl": st["style_ttl"],
                "text_mask": text_mask,
                "latent_mask": latent_mask,
                "current_step": np.array([step], dtype=np.float32),
                "total_step": total_step,
            },
        )[0]
    return xt.astype(np.float32), dur


def diff(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    d = a - b
    rms_ref = float(np.sqrt(np.mean(a**2)))
    rms_err = float(np.sqrt(np.mean(d**2)))
    return {
        "n": n,
        "max_abs_diff": float(np.max(np.abs(d))),
        "rms_diff": rms_err,
        "rms_ref": rms_ref,
        "rel_rms": rms_err / rms_ref if rms_ref else float("nan"),
        "snr_db": 20.0 * np.log10(rms_ref / rms_err) if rms_err > 0 else float("inf"),
        "corr": float(np.corrcoef(a, b)[0, 1]),
    }


def write_wav(path, samples, sr: int = 44100):
    import wave

    x = np.clip(np.asarray(samples, dtype=np.float32).ravel(), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
