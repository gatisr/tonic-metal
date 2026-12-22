"""Bridge between tonic-metal and VoXtream3-MLX; same protocol as the OmniVoice worker.

Usage: bridge.py <model_dir> | bridge.py --mock [max_chars]
       | bridge.py --mock-fail-load <model_dir> [runtime]
(--mock: no MLX, a sine per character; text over max_chars fails like the model's 20 s limit;
--mock-fail-load: the load fails, with an ImportError unless "runtime")
In: one JSON line {op,text,lang,voice,payload_len} + payload. Out: one JSON line
{ok,len,error,cancelled} + len raw f32 LE bytes. stdout carries frames only.
"""
import hashlib
import json
import math
import os
import re
import signal
import tempfile
import struct
import sys
import threading
import time

SAMPLE_RATE = 24000
MOCK_SAMPLES_PER_CHAR = 1200
MOCK_CHAR_SECONDS = 0.005
MOCK_HZ = 440.0
MOCK_AMPLITUDE = 0.3
PARENT_POLL_SECONDS = 0.25
# espeak-ng copies its data path into a 160-byte buffer and silently falls back to a
# compiled-in CI path when it does not fit (long models dirs).
ESPEAK_MAX_PATH = 100
LINK_HASH_CHARS = 12
PRIVATE_DIR_MODE = 0o700
# The `tts` extra has no frontends for these (they need `all-languages`, with torch).
SPECIALIST_LANGUAGES = frozenset({"ar", "cmn", "he", "ja", "mn", "mt", "th", "yue"})
SILENCE_SECONDS = 0.1  # as in speakable.rs
BARE_ERROR_TEXT = "__bare__"  # mock: an exception whose str() is empty
F32_BYTES = 4
MOCK_DEFAULT_MAX_CHARS = 10**6
READY_MARKER = os.path.join("venv", ".ready")  # written by the app when the venv was built
FAIL_LOAD = "--mock-fail-load"
USAGE_ARGS = range(1, 4)
LIMIT_ERROR = "The utterance exceeded the short-generation limit before EOS."
VOICE_RE = re.compile(r"[a-z]{2,3}-(female|male)")
MAX_PROFILE_BYTES = 64 * 1024  # a profile is ~35 KB
PROFILE_CACHE = 8
HEADER_BYTES = 8
LANG_RE = re.compile(r"[a-z]{2,3}")

cancel = threading.Event()
signal.signal(signal.SIGUSR1, lambda *_: cancel.set())


class Cancelled(Exception):
    pass


def watch_parent():
    parent = os.getppid()
    while os.getppid() == parent and parent != 1:
        time.sleep(PARENT_POLL_SECONDS)
    os._exit(0)  # not exit(): never wait for a synthesis in progress


def silence():
    return bytes(F32_BYTES * int(SILENCE_SECONDS * SAMPLE_RATE))


def mock_synth(max_chars):
    def synth(text, lang, voice):
        if isinstance(voice, bytes):
            check_mock_profile(voice)
        if text == BARE_ERROR_TEXT:
            raise NotImplementedError
        if len(text) > max_chars:
            raise RuntimeError(LIMIT_ERROR)
        if not any(c.isalnum() for c in text):
            return silence()  # nothing to pronounce
        return mock_samples(text)

    return synth


def check_mock_profile(profile):
    """The mock's stand-in for `load_voice_profile` (the Rust side validates in full)."""
    (size,) = struct.unpack("<Q", profile[:HEADER_BYTES])
    names = set(json.loads(profile[HEADER_BYTES:HEADER_BYTES + size])) - {"__metadata__"}
    if names != {"mimi_codes", "speaker_embedding"}:
        raise ValueError("bad voice profile")


def mock_samples(text):
    out = []
    for i in range(len(text)):
        if cancel.is_set():
            raise Cancelled()
        time.sleep(MOCK_CHAR_SECONDS)
        base = i * MOCK_SAMPLES_PER_CHAR
        out += [MOCK_AMPLITUDE * math.sin(2 * math.pi * MOCK_HZ * (base + n) / SAMPLE_RATE)
                for n in range(MOCK_SAMPLES_PER_CHAR)]
    return struct.pack(f"<{len(out)}f", *out)


def espeak_link(model_dir):
    """A per-user, per-models-dir place for the short link (never a shared /tmp name)."""
    digest = hashlib.sha256(os.path.abspath(model_dir).encode()).hexdigest()[:LINK_HASH_CHARS]
    root = os.path.join(os.path.expanduser("~"), "Library", "Caches", "tonic-metal")
    return os.path.join(root, f"espeak-{digest}")


def shorten_espeak_path(model_dir):
    import espeakng_loader

    data = espeakng_loader.get_data_path()
    if len(data.encode()) <= ESPEAK_MAX_PATH:
        return
    link = espeak_link(model_dir)
    if len(link.encode()) > ESPEAK_MAX_PATH:
        raise RuntimeError(f"cannot shorten the espeak data path: {link!r} is too long")
    os.makedirs(os.path.dirname(link), mode=PRIVATE_DIR_MODE, exist_ok=True)
    os.chmod(os.path.dirname(link), PRIVATE_DIR_MODE)
    tmp = f"{link}.{os.getpid()}"
    try:
        os.symlink(data, tmp)
        os.replace(tmp, link)  # atomic: concurrent bridges do not trip over each other
    except OSError:
        if os.path.lexists(tmp):
            os.remove(tmp)
        raise
    espeakng_loader.get_data_path = lambda: link


def load_model(model_dir):
    """The model, its Mimi decoder and the Mimi hashes the voice profiles are checked against."""
    import mlx.core as mx
    from voxtream3_mlx.cli import find_mimi
    from voxtream3_mlx.core import VoXtream3
    from voxtream3_mlx.mimi import MimiDecoder, latent_scale, mimi_hashes

    shorten_espeak_path(model_dir)
    mx.set_default_device(mx.gpu)
    model = VoXtream3(os.path.join(model_dir, "model-kquants.safetensors"),
                      os.path.join(model_dir, "config.json"))
    mimi = find_mimi(model_dir)
    decoder = MimiDecoder(mimi, latent_scale=latent_scale(mimi, model.codebooks))
    return model, decoder, mimi_hashes(mimi)


def profile_loader(model_dir, hashes):
    """`profile_of(voice)`: a built-in voice by name, or profile bytes (cached by content)."""
    from voxtream3_mlx.cli import load_voice_profile

    profiles = {}

    def profile_of(voice):
        key = voice if isinstance(voice, str) else hashlib.sha256(voice).hexdigest()
        if key not in profiles:
            if len(profiles) >= PROFILE_CACHE:
                profiles.pop(next(iter(profiles)))
            with tempfile.TemporaryDirectory(prefix="voxtream-profile-") as tmp:
                path = os.path.join(tmp, "profile.safetensors")
                if isinstance(voice, str):
                    path = os.path.join(model_dir, "voices", voice + ".safetensors")
                else:
                    with open(path, "wb") as f:
                        f.write(voice)
                profiles[key] = load_voice_profile(path, hashes)
        return profiles[key]

    return profile_of


def load_real(model_dir):
    import numpy as np
    from voxtream3_mlx.frontends import Frontend
    from voxtream3_mlx.synthesis import synthesize

    model, decoder, hashes = load_model(model_dir)
    profile_of = profile_loader(model_dir, hashes)
    frontends = {}

    def synth(text, lang, voice):
        if lang not in frontends:
            frontends[lang] = Frontend(os.path.join(model_dir, "phoneme_vocab.json"), lang)
        codes, speaker = profile_of(voice)
        tokens = frontends[lang].tokenize(text)
        if tokens.shape[0] == 0:
            return silence()  # "* * *", emoji: nothing to pronounce
        pcm = synthesize(model, decoder, tokens, codes, speaker, language=lang)
        pcm = np.asarray(pcm).reshape(-1).astype("<f4")
        if pcm.size == 0 or not np.isfinite(pcm).all():
            raise RuntimeError("the model returned empty or invalid audio")
        return pcm.tobytes()

    return synth


def reply(out, body=None, error=None, cancelled=False):
    """`error` is None for a success: an error with an empty message is still an error."""
    head = {"ok": error is None and not cancelled, "len": len(body or b""),
            "error": error or "", "cancelled": cancelled}
    out.write(json.dumps(head).encode() + b"\n" + (body or b""))
    out.flush()


def handle(synth, req, payload=b""):
    voice, lang = req.get("voice", ""), req.get("lang", "")
    if req.get("codes_len", 0):  # a stored voice profile instead of a built-in voice name
        if req["codes_len"] > MAX_PROFILE_BYTES or req["codes_len"] != len(payload):
            raise ValueError("bad voice profile size")
        voice = payload
    elif not VOICE_RE.fullmatch(voice):
        raise ValueError(f"bad voice name {voice!r}")
    if not LANG_RE.fullmatch(lang):
        raise ValueError(f"bad language {lang!r}")
    if lang in SPECIALIST_LANGUAGES:
        raise ValueError(f"language {lang!r} needs the all-languages extra, which is not installed")
    if cancel.is_set():
        raise Cancelled()
    body = synth(req.get("text", ""), lang, voice)
    if cancel.is_set():
        raise Cancelled()
    return body


def build_synth(argv):
    if argv[0] == "--mock":
        return mock_synth(int(argv[1]) if len(argv) > 1 else MOCK_DEFAULT_MAX_CHARS)
    if argv[0] == FAIL_LOAD:
        if len(argv) > 2:
            raise RuntimeError("simulated load failure")
        import module_that_does_not_exist  # noqa: F401
    return load_real(argv[0])


def load_or_report(out, argv):
    """The synth function, or the load error as a frame (the app shows it) and exit."""
    try:
        return build_synth(argv)
    except Exception as e:
        if isinstance(e, ImportError):  # a damaged venv: have the app rebuild it
            model_dir = argv[1] if argv[0] == FAIL_LOAD else argv[0]
            try:
                os.remove(os.path.join(model_dir, READY_MARKER))
            except OSError:
                pass
        reply(out, error=f"{type(e).__name__}: {e}")
        sys.exit(1)


def main(argv):
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # stray prints must not corrupt the frames
    threading.Thread(target=watch_parent, daemon=True).start()
    synth = load_or_report(out, argv)
    reply(out)  # ready
    inp = sys.stdin.buffer
    while True:
        line = inp.readline()
        if not line:
            return
        req = json.loads(line)
        payload = inp.read(req.get("payload_len", 0))
        cancel.clear()
        try:
            reply(out, handle(synth, req, payload))
        except Cancelled:
            reply(out, error="cancelled", cancelled=True)
        except Exception as e:  # reported to the caller, the bridge keeps serving
            reply(out, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    if len(sys.argv) - 1 not in USAGE_ARGS or sys.argv[1] == FAIL_LOAD and len(sys.argv) < 3:
        sys.exit("usage: bridge.py <model_dir> | --mock [max_chars] | --mock-fail-load <model_dir>")
    main(sys.argv[1:])
