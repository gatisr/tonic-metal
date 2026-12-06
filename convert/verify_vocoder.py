"""Numerical parity + timing: CoreML vocoder vs the ONNX fp32 reference.

Same input latent for every path; the ONNX CPU fp32 output is the ground truth.
"""
import argparse
import json
import time

import numpy as np
import coremltools as ct
from common import FIX_DIR, METAL, ONNX_DIR, cfg, diff, sessions, write_wav

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--warmup", type=int, default=3)
a = ap.parse_args()

latent = np.load(FIX_DIR / "vocoder_input_latent.npy")
ref = np.load(FIX_DIR / "vocoder_onnx_wav.npy")
L = latent.shape[2]
sr = cfg()["ae"]["sample_rate"]
audio_s = ref.size / sr
print(f"input latent {latent.shape}, reference wav {ref.shape} ({audio_s:.2f}s audio)\n")


def bench(fn, reps=a.reps, warmup=a.warmup):
    out = None
    for _ in range(warmup):
        out = fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.array(ts)
    return out, {
        "median_ms": float(np.median(ts)),
        "min_ms": float(ts.min()),
        "max_ms": float(ts.max()),
        "mean_ms": float(ts.mean()),
    }


rows = []

# --- ONNX Runtime, CPU EP: what engine.rs uses today (intra_threads=4).
voc = sessions(["vocoder"])["vocoder"]
out, t = bench(lambda: voc.run(None, {"latent": latent})[0])
rows.append(("ONNX CPU EP fp32 (baseline)", t, diff(out, ref)))

# --- ONNX Runtime, CoreML EP: no conversion at all, same .onnx file.
try:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s = ort.InferenceSession(
        str(ONNX_DIR / "vocoder.onnx"),
        so,
        providers=[
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
            "CPUExecutionProvider",
        ],
    )
    out, t = bench(lambda: s.run(None, {"latent": latent})[0])
    rows.append(("ONNX CoreML EP (MLProgram, ALL)", t, diff(out, ref)))
except Exception as e:
    rows.append((f"ONNX CoreML EP FAILED: {type(e).__name__}: {str(e)[:120]}", None, None))

# --- Converted CoreML models.
units = {
    "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
    "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
    "ALL": ct.ComputeUnit.ALL,
}
saved = {}
for prec in ("fp32", "fp16"):
    p = METAL / f"models/coreml/Vocoder_L{L}_{prec}.mlpackage"
    if not p.exists():
        rows.append((f"CoreML {prec}: MISSING {p.name}", None, None))
        continue
    for uname, u in units.items():
        try:
            m = ct.models.MLModel(str(p), compute_units=u)
            out, t = bench(lambda: m.predict({"latent": latent})["wav_tts"])
            d = diff(out, ref)
            rows.append((f"CoreML {prec} / {uname}", t, d))
            saved.setdefault(prec, np.ravel(out).copy())
        except Exception as e:
            rows.append(
                (f"CoreML {prec} / {uname} FAILED: {type(e).__name__}: {str(e)[:120]}", None, None)
            )

hdr = "path".ljust(36) + "median ms".rjust(10) + "min".rjust(9) + "max_abs".rjust(11)
hdr += "rms_diff".rjust(11) + "SNR dB".rjust(9) + "corr".rjust(10)
print(hdr)
print("-" * len(hdr))
res = []
for name, t, d in rows:
    if t is None:
        print(name)
        continue
    line = name.ljust(36) + f"{t['median_ms']:10.2f}" + f"{t['min_ms']:9.2f}"
    line += f"{d['max_abs_diff']:11.2e}" + f"{d['rms_diff']:11.2e}"
    line += f"{d['snr_db']:9.1f}" + f"{d['corr']:10.6f}"
    print(line)
    res.append({"path": name, "timing": t, "diff": d})

print(f"\nreference wav RMS = {rows[0][2]['rms_ref']:.6f} (max_abs / rms_diff are in wav units)")
for prec, w in saved.items():
    write_wav(FIX_DIR / f"vocoder_coreml_{prec}.wav", w[: int(audio_s * sr)], sr)
    print("wrote", FIX_DIR / f"vocoder_coreml_{prec}.wav")
(METAL / "docs").mkdir(exist_ok=True)
(METAL / "docs/vocoder_results.json").write_text(json.dumps(res, indent=2))
print("wrote docs/vocoder_results.json")
