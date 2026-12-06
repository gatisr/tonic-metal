"""Harder padding test for the vocoder (device proof: computeplan.py).

The bucket test padded a latent whose tail is near-silent, so it could not really show a
padding leak. Here the latent is truncated mid-sentence, where there IS signal at the
boundary, then padded to the bucket. A leak shows up as a spike in the last frames.
"""
import sys

import numpy as np
import coremltools as ct
from common import FIX_DIR, METAL, diff, sessions, write_wav


def say(*a):
    print(*a)
    sys.stdout.flush()


latent = np.load(FIX_DIR / "vocoder_input_latent.npy")
UPS = 3072
CUT = 40  # mid-sentence: 40 * 3072 / 44100 = 2.79 s in
OUT = METAL / "models/coreml"

cut = latent[:, :, :CUT].copy()
voc = sessions(["vocoder"])["vocoder"]
ref_cut = np.ravel(voc.run(None, {"latent": cut})[0])  # ONNX, exact length = ground truth
say(f"cut latent {cut.shape} -> ref {ref_cut.shape}")
tail_rms = float(np.sqrt((ref_cut[-3 * UPS:].astype(np.float64) ** 2).mean()))
ref_rms = float(np.sqrt((ref_cut.astype(np.float64) ** 2).mean()))
say(f"reference RMS overall {ref_rms:.5f}, last 3 frames {tail_rms:.5f}  "
    f"(non-silent tail: {tail_rms > 1e-3})")

pad = np.zeros((1, 144, 128), dtype=np.float32)
pad[:, :, :CUT] = cut
m = ct.models.MLModel(str(OUT / "Vocoder_L128_fp16.mlpackage"),
                      compute_units=ct.ComputeUnit.CPU_AND_NE)
full = np.ravel(m.predict({"latent": pad})["wav_tts"])
got = full[: CUT * UPS]
d = diff(got, ref_cut)
say(f"padded L128 fp16 ANE vs exact-length ONNX: SNR {d['snr_db']:.1f} dB  "
    f"max_abs {d['max_abs_diff']:.2e}  corr {d['corr']:.6f}")

err = np.abs(got - ref_cut)
sig = np.abs(ref_cut)
fe = err.reshape(CUT, UPS).max(axis=1)
fs = sig.reshape(CUT, UPS).max(axis=1)
say("per-frame max |err| (last 8 frames, padding boundary at the right):")
say("  err " + np.array2string(fe[-8:], precision=5))
say("  sig " + np.array2string(fs[-8:], precision=5))
say(f"  median frame err {np.median(fe):.5f}; boundary frame err {fe[-1]:.5f} "
    f"({fe[-1] / np.median(fe):.2f}x median)")

ratio = fe / np.maximum(fs, 1e-9)
say(f"  err/sig per frame: median {np.median(ratio):.5f}, max {ratio.max():.5f} -> "
    f"{'signal-proportional (fp16 rounding)' if ratio.max() < 0.05 else 'NOT proportional'}")

leak = full[CUT * UPS:]
leak_rms = float(np.sqrt((leak.astype(np.float64) ** 2).mean()))
say(f"padded-region RMS {leak_rms:.6f} = "
    f"{20 * np.log10(max(leak_rms, 1e-12) / ref_rms):.1f} dB relative to speech")
write_wav(FIX_DIR / "vocoder_pad_test.wav", full, 44100)

