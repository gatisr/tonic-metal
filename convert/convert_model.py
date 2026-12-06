"""Convert any of the four Supertonic 3 ONNX graphs to a fixed-shape CoreML .mlpackage.

    python convert_model.py vocoder --dims latent_length=128
    python convert_model.py vector_estimator --dims text_length=96 latent_length=128
    python convert_model.py all --dims text_length=96 latent_length=128

onnx2coreml needs every input dimension static, so symbolic dims (batch_size, text_length,
latent_length) must be pinned here. batch_size defaults to 1: engine.rs synthesises one text
per call. The source ONNX files are loaded read-only and never written back.
"""
import argparse
import time

import onnx
import onnx2coreml as o2c
from common import METAL, ONNX_DIR
from patch_vest import patch

MODELS = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]
NAMES = {"duration_predictor": "DurationPredictor", "text_encoder": "TextEncoder",
         "vector_estimator": "VectorEstimator", "vocoder": "Vocoder"}


def pin(model: onnx.ModelProto, dims: dict[str, int]) -> list[str]:
    """Replace symbolic input dims by fixed values. Returns a human-readable shape list."""
    shapes = []
    for vi in model.graph.input:
        dd = vi.type.tensor_type.shape.dim
        for d in dd:
            if d.HasField("dim_param"):
                key = d.dim_param
                if key not in dims:
                    raise SystemExit(
                        f"input '{vi.name}' has unpinned dim '{key}'; pass --dims {key}=N"
                    )
                d.ClearField("dim_param")
                d.dim_value = dims[key]
        shapes.append(f"{vi.name}{[d.dim_value for d in dd]}")
    return shapes


def convert(name: str, dims: dict[str, int], precision: str, target: str, suffix: str,
            out=METAL / "models/coreml"):
    """Returns the saved package path, or None if conversion failed."""
    m = onnx.load(str(ONNX_DIR / f"{name}.onnx"))
    if name == "vector_estimator":
        patch(m)  # bucket-safe edge padding, see patch_vest.py
    shapes = pin(m, dims)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{NAMES[name]}{suffix}_{precision}.mlpackage"
    t0 = time.perf_counter()
    try:
        ml = o2c.convert(m, format="mlpackage", minimum_deployment_target=target,
                         compute_precision=precision, compute_units="all")
    except Exception as e:
        print(f"{name:<20} FAILED  {type(e).__name__}: {str(e)[:220]}")
        return None
    ml.save(str(path))
    sz = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    print(f"{name:<20} OK  {time.perf_counter() - t0:5.1f}s  {sz:6.1f} MB  {path.name}")
    print(f"{'':20}  in: {', '.join(shapes)}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS + ["all"])
    ap.add_argument("--dims", nargs="*", default=[], help="name=value, e.g. latent_length=128")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--target", default="iOS17")
    ap.add_argument("--suffix", default="", help="appended to the model name, e.g. _L128")
    a = ap.parse_args()

    dims = {"batch_size": 1}
    for kv in a.dims:
        k, v = kv.split("=")
        dims[k] = int(v)

    todo = MODELS if a.model == "all" else [a.model]
    ok = all(convert(n, dict(dims), a.precision, a.target, a.suffix) for n in todo)
    raise SystemExit(0 if ok else 1)
