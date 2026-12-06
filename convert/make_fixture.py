"""Build the reference fixture: a realistic vocoder input latent + its ONNX fp32 output."""
import time
import numpy as np
from common import FIX_DIR, ONNX_DIR, cfg, diff, make_latent, sessions, write_wav

FIX_DIR.mkdir(exist_ok=True)
t0 = time.perf_counter()
latent, dur = make_latent()
print(f"latent {latent.shape} dtype={latent.dtype} dur={dur:.3f}s  ({time.perf_counter()-t0:.1f}s)")
print(f"latent stats: min={latent.min():.3f} max={latent.max():.3f} mean={latent.mean():.4f} std={latent.std():.3f}")

voc = sessions(["vocoder"])["vocoder"]
wav = voc.run(None, {"latent": latent})[0]
print(f"wav {wav.shape} min={wav.min():.4f} max={wav.max():.4f} rms={np.sqrt((wav.astype(np.float64)**2).mean()):.5f}")

np.save(FIX_DIR / "vocoder_input_latent.npy", latent)
np.save(FIX_DIR / "vocoder_onnx_wav.npy", wav)
sr = cfg()["ae"]["sample_rate"]
n = min(int(dur * sr), wav.size)
write_wav(FIX_DIR / "vocoder_onnx.wav", np.ravel(wav)[:n], sr)
print("wrote fixtures to", FIX_DIR)
