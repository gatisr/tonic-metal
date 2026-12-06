"""Build the CoreML models the tonic-metal server loads (one-time, offline).

    ../.venv/bin/python build_models.py            # fp32 (GPU) and fp16 (ANE)
    ../.venv/bin/python build_models.py --precision fp32

Writes models/coreml/{VectorEstimator,Vocoder}_{fp16,fp32}.mlpackage. Each is a multifunction
package with one function per bucket (b64 ... b512) sharing one copy of the weights.
duration_predictor and text_encoder stay on ONNX Runtime (exact shapes, ~2 % of the time).
"""
import argparse
import shutil
import tempfile
from pathlib import Path

import coremltools as ct

import convert_model
from common import METAL

BUCKETS = [64, 128, 256, 512]  # keep in sync with BUCKETS in src/coreml.rs
OUT = METAL / "models/coreml"


def build(name: str, precision: str):
    out = OUT / f"{convert_model.NAMES[name]}_{precision}.mlpackage"
    with tempfile.TemporaryDirectory(prefix="tonic-metal-") as tmp:
        tmp = Path(tmp)
        desc = ct.utils.MultiFunctionDescriptor()
        for n in BUCKETS:
            pkg = convert_model.convert(name, {"batch_size": 1, "text_length": n, "latent_length": n},
                                        precision, "iOS18", f"_B{n}", tmp)
            if not pkg:
                raise SystemExit(1)
            desc.add_function(str(pkg), "main", f"b{n}")
        desc.default_function_name = f"b{BUCKETS[0]}"
        new = tmp / out.name
        ct.utils.save_multifunction(desc, str(new))
        # Replace only after a good save; the server caches the compiled .mlmodelc, drop the stale one.
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out.with_suffix(".mlmodelc"), ignore_errors=True)
        OUT.mkdir(parents=True, exist_ok=True)
        shutil.move(new, out)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp16", "fp32", "both"], default="both")
    a = ap.parse_args()
    for p in (["fp32", "fp16"] if a.precision == "both" else [a.precision]):
        for m in ("vector_estimator", "vocoder"):
            build(m, p)
