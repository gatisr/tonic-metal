"""Option (a) check: does the community CoreML Vocoder reproduce OUR ONNX vocoder?

If the weights are the same build tonic-studio uses, feeding it our reference latent must
give (fp16-noise aside) our reference waveform.
"""
import time

import numpy as np
import coremltools as ct
from common import FIX_DIR, diff

P = "/tmp/fluid/Vocoder.mlpackage"
latent = np.load(FIX_DIR / "vocoder_input_latent.npy")
ref = np.load(FIX_DIR / "vocoder_onnx_wav.npy")

m = ct.models.MLModel(P, compute_units=ct.ComputeUnit.CPU_AND_NE)
spec = m.get_spec()
print("inputs:")
for i in spec.description.input:
    mt = i.type.multiArrayType
    print(f"  {i.name} shape={list(mt.shape)} dtype={mt.dataType} "
          f"range={[(s.lowerBound, s.upperBound) for s in mt.shapeRange.sizeRanges]}")
print("outputs:")
for o in spec.description.output:
    print(f"  {o.name} shape={list(o.type.multiArrayType.shape)}")
print("metadata:", dict(spec.description.metadata.userDefined))

name = spec.description.input[0].name
out_name = spec.description.output[0].name
out = m.predict({name: latent})[out_name]
print(f"\noutput {np.shape(out)} vs reference {ref.shape}")
d = diff(out, ref)
print(f"community CoreML vs our ONNX: SNR {d['snr_db']:.1f} dB  max_abs {d['max_abs_diff']:.2e}  "
      f"rms_diff {d['rms_diff']:.2e}  corr {d['corr']:.6f}  (n={d['n']})")

for _ in range(3):
    m.predict({name: latent})
ts = []
for _ in range(10):
    t0 = time.perf_counter()
    m.predict({name: latent})
    ts.append((time.perf_counter() - t0) * 1000)
print(f"community vocoder median {np.median(ts):.2f} ms at L={latent.shape[2]}")
