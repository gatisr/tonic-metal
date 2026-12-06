"""Spot-check the vector_estimator bucket build: does masked zero-padding stay faithful?

This is the stage that is 89 % of synth() time (CONVERSION.md, section 1) and the one where the
community found a v1 padding leak, so it is worth one honest measurement now rather than
an assumption carried into the next card.
"""
import time

import numpy as np
import coremltools as ct
from common import FIX_DIR, METAL, STEPS, TEXT, cfg, diff, encode, sessions, style

c = cfg()
LC = c["ttl"]["latent_dim"] * c["ttl"]["chunk_compress_factor"]
T_BUCKET = L_BUCKET = 128

st = style()
text_ids = encode(TEXT)
T = text_ids.shape[1]
text_mask = np.ones((1, 1, T), dtype=np.float32)
s = sessions(["text_encoder"])
text_emb = s["text_encoder"].run(
    None, {"text_ids": text_ids, "style_ttl": st["style_ttl"], "text_mask": text_mask}
)[0]

latent = np.load(FIX_DIR / "vocoder_input_latent.npy")  # final latent, used only for its shape
L = latent.shape[2]
print(f"real shapes: T={T}, L={L}; buckets T={T_BUCKET}, L={L_BUCKET}")
if T > T_BUCKET or L > L_BUCKET:
    raise SystemExit("sentence does not fit the 128 bucket; pick a bigger bucket")

rng = np.random.default_rng(99)
xt = rng.standard_normal((1, LC, L)).astype(np.float32)
latent_mask = np.ones((1, 1, L), dtype=np.float32)
step = np.array([3], dtype=np.float32)
total = np.array([STEPS], dtype=np.float32)

ve = sessions(["vector_estimator"])["vector_estimator"]
feed = {"noisy_latent": xt, "text_emb": text_emb, "style_ttl": st["style_ttl"],
        "text_mask": text_mask, "latent_mask": latent_mask,
        "current_step": step, "total_step": total}
ref = ve.run(None, feed)[0]

for _ in range(2):
    ve.run(None, feed)
ts = []
for _ in range(8):
    t0 = time.perf_counter()
    ve.run(None, feed)
    ts.append((time.perf_counter() - t0) * 1000)
onnx_ms = float(np.median(ts))
print(f"ONNX CPU vector_estimator (exact T={T}, L={L}): {onnx_ms:.2f} ms/step")


def pad(a, axis, n):
    w = [(0, 0)] * a.ndim
    w[axis] = (0, n - a.shape[axis])
    return np.pad(a, w).astype(np.float32)


pf = {
    "noisy_latent": pad(xt, 2, L_BUCKET),
    "text_emb": pad(text_emb, 2, T_BUCKET),
    "style_ttl": st["style_ttl"],
    "text_mask": pad(text_mask, 2, T_BUCKET),      # zeros in the pad = "not real text"
    "latent_mask": pad(latent_mask, 2, L_BUCKET),
    "current_step": step,
    "total_step": total,
}
m = ct.models.MLModel(str(METAL / "models/coreml/VectorEstimator_T128L128_fp16.mlpackage"),
                      compute_units=ct.ComputeUnit.CPU_AND_NE)
out = m.predict(pf)
key = next(iter(out))
got = np.asarray(out[key])[:, :, :L]
d = diff(got, ref)
print(f"CoreML fp16 ANE (bucket T=L=128) valid region vs ONNX: SNR {d['snr_db']:.1f} dB  "
      f"max_abs {d['max_abs_diff']:.2e}  corr {d['corr']:.6f}")

err = np.abs(got - ref)[0]
per_frame = err.max(axis=0)
print(f"  per-latent-frame max err: median {np.median(per_frame):.5f}, "
      f"last frame {per_frame[-1]:.5f} ({per_frame[-1] / np.median(per_frame):.2f}x median)")
print(f"  first frame {per_frame[0]:.5f} ({per_frame[0] / np.median(per_frame):.2f}x median)")

for _ in range(3):
    m.predict(pf)
ts = []
for _ in range(10):
    t0 = time.perf_counter()
    m.predict(pf)
    ts.append((time.perf_counter() - t0) * 1000)
ml_ms = float(np.median(ts))
print(f"CoreML fp16 ANE vector_estimator (bucket 128): {ml_ms:.2f} ms/step  "
      f"-> {onnx_ms / ml_ms:.2f}x vs ONNX CPU")
