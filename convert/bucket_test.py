"""Two questions that decide whether a fixed-shape CoreML vocoder is usable:

1. Buckets: CoreML needs a static latent_length, so a real request must be padded up to the
   next bucket. Does the valid (unpadded) region still match the ONNX reference?
2. fp16 precision: does keeping layer_norm / instance_norm in fp32 recover accuracy, and at
   what cost in speed?
"""
import time

import numpy as np
import coremltools as ct
import onnx
import onnx2coreml as o2c
from common import FIX_DIR, METAL, ONNX_DIR, diff

latent = np.load(FIX_DIR / "vocoder_input_latent.npy")
ref = np.load(FIX_DIR / "vocoder_onnx_wav.npy")
L = latent.shape[2]
UPS = ref.size // L  # samples produced per latent frame
print(f"L={L}, upsample factor = {UPS} samples/frame, ref {ref.size} samples")

OUT = METAL / "models/coreml"


def build(length, precision, fp32_ops=None, tag=None):
    m = onnx.load(str(ONNX_DIR / "vocoder.onnx"))
    d = m.graph.input[0].type.tensor_type.shape.dim
    d[0].ClearField("dim_param")
    d[0].dim_value = 1
    d[2].ClearField("dim_param")
    d[2].dim_value = length
    name = tag or f"Vocoder_L{length}_{precision}"
    p = OUT / f"{name}.mlpackage"
    ml = o2c.convert(
        m,
        format="mlpackage",
        minimum_deployment_target="iOS17",
        compute_precision=precision,
        compute_units="all",
        fp32_op_types=fp32_ops,
    )
    ml.save(str(p))
    return p


def bench(m, feed, reps=10, warmup=3):
    out = None
    for _ in range(warmup):
        out = m.predict(feed)["wav_tts"]
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = m.predict(feed)["wav_tts"]
        ts.append((time.perf_counter() - t0) * 1000)
    return out, float(np.median(ts))


print("\n=== 1. Bucket padding: pin L=128, zero-pad the 72-frame latent up to it")
p128 = build(128, "fp16")
pad = np.zeros((1, 144, 128), dtype=np.float32)
pad[:, :, :L] = latent
m = ct.models.MLModel(str(p128), compute_units=ct.ComputeUnit.CPU_AND_NE)
out128, ms = bench(m, {"latent": pad})
valid = np.ravel(out128)[: L * UPS]
d = diff(valid, ref)
print(f"  L128 fp16 ANE  {ms:6.2f} ms   valid-region SNR {d['snr_db']:.1f} dB  "
      f"max_abs {d['max_abs_diff']:.2e}  corr {d['corr']:.6f}")

# Where does the error live? Tail leak would show up only near the padding boundary.
err = np.abs(np.ravel(valid) - np.ravel(ref)[: valid.size])
seg = err.reshape(L, UPS).max(axis=1)
print(f"  per-frame max error: first 5 {np.round(seg[:5], 5)}")
print(f"                        last 5 {np.round(seg[-5:], 5)}")
print(f"  median frame err {np.median(seg):.5f}, last-frame err {seg[-1]:.5f}, "
      f"ratio {seg[-1] / np.median(seg):.2f}x")

# Compare against the same model with the exact length, to separate padding from fp16.
m72 = ct.models.MLModel(str(OUT / f"Vocoder_L{L}_fp16.mlpackage"),
                        compute_units=ct.ComputeUnit.CPU_AND_NE)
out72 = m72.predict({"latent": latent})["wav_tts"]
d72 = diff(np.ravel(out72)[: L * UPS], ref)
dpad = diff(valid, np.ravel(out72)[: L * UPS])
print(f"  exact-length L72 fp16 ANE SNR {d72['snr_db']:.1f} dB")
print(f"  padded-vs-exact (isolates the padding effect): SNR {dpad['snr_db']:.1f} dB, "
      f"max_abs {dpad['max_abs_diff']:.2e}")

print("\n=== 2. fp16 with sensitive ops kept in fp32")
for ops, tag in (
    ({"layer_norm"}, f"Vocoder_L{L}_fp16_lnfp32"),
    ({"layer_norm", "batch_norm", "conv"}, f"Vocoder_L{L}_fp16_lnconvfp32"),
):
    try:
        p = build(L, "fp16", fp32_ops=ops, tag=tag)
        mm = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE)
        o, ms = bench(mm, {"latent": latent})
        dd = diff(o, ref)
        sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
        print(f"  fp32_ops={sorted(ops)}: {ms:6.2f} ms  SNR {dd['snr_db']:.1f} dB  "
              f"max_abs {dd['max_abs_diff']:.2e}  size {sz:.1f} MB")
    except Exception as e:
        print(f"  fp32_ops={sorted(ops)}: FAILED {type(e).__name__}: {str(e)[:160]}")

print("\n=== 3. model sizes on disk")
for p in sorted(OUT.glob("*.mlpackage")):
    sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    print(f"  {p.name:<36} {sz:7.1f} MB")
print(f"  {'vocoder.onnx (source fp32)':<36} "
      f"{(ONNX_DIR / 'vocoder.onnx').stat().st_size / 1e6:7.1f} MB")
