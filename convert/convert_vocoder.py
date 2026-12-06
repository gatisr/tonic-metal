"""Convert vocoder.onnx -> CoreML .mlpackage via the MIL frontend (onnx2coreml).

Usage: python convert_vocoder.py [--length N] [--precision fp16|fp32]

--length N pins latent_length to N (fixed-shape build, the ANE-friendly form).
Omit it for a dynamic-length build. Source ONNX is never modified.
"""
import argparse, time
from pathlib import Path

import onnx
import onnx2coreml as o2c
from common import METAL, ONNX_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--length", type=int, default=None)
ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
ap.add_argument("--target", default="iOS17")
a = ap.parse_args()

m = onnx.load(str(ONNX_DIR / "vocoder.onnx"))
if a.length:
    # Pin the symbolic dims on the graph input; CoreML plans a static tensor, which is what
    # the Neural Engine needs. Batch is always 1 in engine.rs (`synth` is one text at a time).
    d = m.graph.input[0].type.tensor_type.shape.dim
    d[0].ClearField("dim_param"); d[0].dim_value = 1
    d[2].ClearField("dim_param"); d[2].dim_value = a.length

out = METAL / "models/coreml"
out.mkdir(parents=True, exist_ok=True)
tag = f"L{a.length}" if a.length else "dyn"
path = out / f"Vocoder_{tag}_{a.precision}.mlpackage"

t0 = time.perf_counter()
ml = o2c.convert(m, format="mlpackage", minimum_deployment_target=a.target,
                 compute_precision=a.precision, compute_units="all")
ml.save(str(path))
print(f"saved {path}  ({time.perf_counter()-t0:.1f}s)")
spec = ml.get_spec()
for i in spec.description.input:
    print("  in :", i.name, i.type.multiArrayType.shape, i.type.multiArrayType.dataType)
for i in spec.description.output:
    print("  out:", i.name, i.type.multiArrayType.shape)
