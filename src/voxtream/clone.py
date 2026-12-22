"""Voice-profile exporter for the VoXtream engine (what the MLX port can play, made from a WAV).

Usage: clone.py <cache_dir> <max_seconds> <in.wav> <out.safetensors> | clone.py --mock <in.wav> <out.safetensors>
In: a 24 kHz mono WAV (loudness-normalised whole, then cut to its first 20 s). Out: a profile safetensors with the Mimi codes
and the ReDimNet2 speaker embedding. stdout carries one JSON line only: {"ok":true} or
{"ok":false,"error":...}; progress goes to stderr. --mock needs no torch (a tiny valid profile).

Adapted from scripts/export_reference.py of voxtream3-mlx 0.3.0 (Apache-2.0, Sebastian Maciaszek)
and VoXtream 0.3.0 `encode_prompt_audio` (MIT, Nikita Torgashov et al.): same pinned checkpoints,
same prompt loudness normalization (-23 LUFS), same encoders, CPU float32.
"""
import glob
import hashlib
import json
import os
import ssl
import struct
import sys
import tarfile
import tempfile
import urllib.request

SAMPLE_RATE = 24000
USAGE_ARGS = (4, 5)  # --mock <in> <out>, or the real five
SPEAKER_RATE = 16000
CODEBOOKS = 32
SPEAKER_DIM = 192
MOCK_FRAMES = 2
TARGET_LUFS = -23.0
LOUDNESS_BLOCK_SECONDS = 0.4
DB_PER_GAIN_DECADE = 20.0
ALIGN = 8
CHUNK = 1 << 20
HTTP_TIMEOUT_SECONDS = 60
MODEL_SHA = "3f28537619b3356c561407e9871a8b28caf67b50ea0c147673c5604168d865bb"
MIMI_REPO = "kyutai/moshiko-pytorch-bf16"
MIMI_REVISION = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
MIMI_NAME = "tokenizer-e351c8d8-checkpoint125.safetensors"
MIMI_SHA = "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50"
SPEAKER_COMMIT = "c5bbe0b76e37df698c403f8844e41304ceab6307"
SPEAKER_SOURCE_SHA = "dcd287948a327e9432357045485b11f2b2c787603d8fbe30b8b02dc7a927ff77"
SPEAKER_SHA = "b64989536ef8822447d72517ad9019b870a951e85a3f176f0ed42d2a4c3d811d"
SPEAKER_SOURCE = f"https://codeload.github.com/PalabraAI/redimnet2/tar.gz/{SPEAKER_COMMIT}"
SPEAKER_URL = ("https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/"
               "b3-vb2%2Bvox2%2Bcnc2_v0-lm.pt")
MIMI_URL = f"https://huggingface.co/{MIMI_REPO}/resolve/{MIMI_REVISION}/{MIMI_NAME}"
METADATA = {"schema_version": "1", "model_sha256": MODEL_SHA, "mimi_sha256": MIMI_SHA,
            "mimi_repo": MIMI_REPO, "mimi_revision": MIMI_REVISION,
            "speaker_commit": SPEAKER_COMMIT, "speaker_sha256": SPEAKER_SHA,
            "prompt_kind": "user_supplied", "normalize_prompt_loudness": "true",
            "prompt_loudness_lufs": str(TARGET_LUFS), "apply_vad": "false",
            "enhance_prompt": "false"}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def tls_context():
    """certifi's CA bundle: python.org Pythons have no system store (the pin is in the constraints)."""
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def fetch(url, target, expected):
    """`target` once it has the expected sha256 (downloaded atomically when it does not)."""
    if os.path.isfile(target) and sha256(target) == expected:
        return target
    log(f"downloading {os.path.basename(target)}")
    for stale in glob.glob(f"{glob.escape(target)}.*.part"):  # a killed earlier download
        os.remove(stale)
    part = f"{target}.{os.getpid()}.part"
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS, context=tls_context()) as r, \
                open(part, "wb") as f:
            while block := r.read(CHUNK):
                f.write(block)
        if sha256(part) != expected:
            raise RuntimeError(f"{os.path.basename(target)}: unexpected sha256")
        os.replace(part, target)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return target


def write_profile(path, codes, frames, speaker):
    """A safetensors file by hand: `codes` int32 LE bytes [1,32,frames], `speaker` f32 LE [1,192]."""
    header = {"__metadata__": METADATA,
              "mimi_codes": {"dtype": "I32", "shape": [1, CODEBOOKS, frames],
                             "data_offsets": [0, len(codes)]},
              "speaker_embedding": {"dtype": "F32", "shape": [1, SPEAKER_DIM],
                                    "data_offsets": [len(codes), len(codes) + len(speaker)]}}
    raw = json.dumps(header, sort_keys=True).encode()
    raw += b" " * (-len(raw) % ALIGN)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + codes + speaker)


def mock_profile(out):
    codes = struct.pack(f"<{CODEBOOKS * MOCK_FRAMES}i", *range(CODEBOOKS * MOCK_FRAMES))
    unit = struct.pack(f"<{SPEAKER_DIM}f", *([SPEAKER_DIM ** -0.5] * SPEAKER_DIM))
    write_profile(out, codes, MOCK_FRAMES, unit)


def normalize_loudness(signal):
    """-23 LUFS integrated loudness (ITU-R BS.1770); unmeasurable audio is left as it is."""
    import numpy as np
    import pyloudnorm

    meter = pyloudnorm.Meter(SAMPLE_RATE, block_size=LOUDNESS_BLOCK_SECONDS)
    try:
        loudness = meter.integrated_loudness(signal.astype(np.float64))
    except ValueError:  # shorter than one block
        return signal
    if not np.isfinite(loudness):
        return signal
    out = signal * np.float32(10.0 ** ((TARGET_LUFS - loudness) / DB_PER_GAIN_DECADE))
    peak = float(np.max(np.abs(out)))
    return out / peak if peak > 1.0 else out


def load_speaker_encoder(cache, work):
    import torch

    src = fetch(SPEAKER_SOURCE, os.path.join(cache, f"redimnet2-{SPEAKER_COMMIT}.tar.gz"),
                SPEAKER_SOURCE_SHA)
    weights = fetch(SPEAKER_URL, os.path.join(cache, "redimnet2-b3.pt"), SPEAKER_SHA)
    with tarfile.open(src, "r:gz") as archive:
        archive.extractall(work, filter="data")
    sys.path.insert(0, os.path.join(work, f"redimnet2-{SPEAKER_COMMIT}"))
    try:
        from redimnet2.redimnet2 import ReDimNet2Wrap
    finally:
        sys.path.pop(0)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = ReDimNet2Wrap(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device="cpu", dtype=torch.float32)


def encode(cache, max_seconds, wav, out):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from moshi.models import loaders

    data, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or data.shape[1] != 1:
        raise ValueError(f"expected a {SAMPLE_RATE} Hz mono WAV, got {rate} Hz x {data.shape[1]}")
    os.makedirs(cache, exist_ok=True)
    signal = normalize_loudness(np.ascontiguousarray(data[:, 0]))[:max_seconds * SAMPLE_RATE]
    wave = torch.from_numpy(signal).unsqueeze(0)
    mimi_file = fetch(MIMI_URL, os.path.join(cache, MIMI_NAME), MIMI_SHA)
    with tempfile.TemporaryDirectory(prefix="voxtream-clone-") as work, torch.inference_mode():
        speaker = load_speaker_encoder(cache, work)
        mimi = loaders.get_mimi(filename=mimi_file, device="cpu", num_codebooks=CODEBOOKS)
        mimi = mimi.eval().to(dtype=torch.float32)
        codes = mimi.encode(wave.unsqueeze(0)).to(torch.int32).numpy()
        small = torchaudio.functional.resample(wave, SAMPLE_RATE, SPEAKER_RATE)
        emb = speaker(small)
        emb = (emb / emb.norm(keepdim=True)).to(torch.float32).numpy()
    if codes.shape[:2] != (1, CODEBOOKS) or emb.shape != (1, SPEAKER_DIM):
        raise RuntimeError(f"unexpected encoder output {codes.shape} / {emb.shape}")
    write_profile(out, codes.astype("<i4").tobytes(), codes.shape[2], emb.astype("<f4").tobytes())


def main(argv):
    out = sys.stdout
    sys.stdout = sys.stderr  # only the final JSON line may reach stdout
    try:
        if argv[0] == "--mock":
            mock_profile(argv[2])
        else:
            encode(argv[0], int(argv[1]), argv[2], argv[3])
        result = {"ok": True}
    except Exception as e:
        result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        if isinstance(e, ImportError):  # a damaged venv: have the app rebuild it
            result["damaged"] = True
    print(json.dumps(result), file=out, flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in USAGE_ARGS:
        sys.exit("usage: clone.py <cache_dir> <max_seconds> <in.wav> <out.safetensors> | --mock <in.wav> <out>")
    main(sys.argv[1:])
