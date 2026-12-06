"""Rejected path evidence. Needs extras: pip install torch onnx2torch"""
import traceback, numpy as np, torch, onnx
from common import ONNX_DIR, FIX_DIR, diff
import onnx2torch
print("onnx2torch", onnx2torch.__version__ if hasattr(onnx2torch,"__version__") else "?")
latent = np.load(FIX_DIR/"vocoder_input_latent.npy")
ref    = np.load(FIX_DIR/"vocoder_onnx_wav.npy")
try:
    m = onnx2torch.convert(str(ONNX_DIR/"vocoder.onnx"))
except Exception:
    traceback.print_exc(); raise SystemExit("CONVERT_FAILED")
m.eval()
with torch.no_grad():
    out = m(torch.from_numpy(latent)).numpy()
print("torch out", out.shape)
print("torch vs onnx:", diff(out, ref))
torch.save(m, FIX_DIR/"vocoder_torch.pt")
print("OK")
