//! `--worker`: owns the model; serves one request at a time over stdin/stdout (see `proto`).
//! stdout carries protocol frames only (library logs go to stderr). `--mock` loads no model.
use std::f32::consts::TAU;
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::ffi::{CANCEL, Engine, Job, Reference};
use super::proto::{self, Failure, Kind, Op, Request};

pub const SAMPLE_RATE: u32 = 24_000;
const MOCK_CODEBOOKS: i32 = 8;
const MOCK_HOP: usize = 1920;
const MOCK_SAMPLES_PER_CHAR: usize = 1200;
const MOCK_CHAR_MS: u64 = 5;
const MOCK_DEAF_TEXT: &str = "__deaf__";
const MOCK_LANG_TEXT: &str = "__lang__";
const MOCK_SLOW_START_TEXT: &str = "__slow_start__";
const MOCK_START_DELAY: Duration = Duration::from_millis(400);
const MOCK_DIE_TEXT: &str = "__die__";
const MOCK_DEAF_SECS: u64 = 60;
const MOCK_DIE_CODE: i32 = 3;
const INIT_PID: libc::pid_t = 1;
const PARENT_POLL: Duration = Duration::from_millis(250);
const MOCK_HZ: f32 = 440.0;
const MOCK_AMPLITUDE: f32 = 0.3;

extern "C" fn on_sigusr1(_: libc::c_int) {
    CANCEL.store(true, Ordering::Relaxed); // async-signal-safe
}

/// A server that dies (even by SIGKILL) reparents us: stop instead of finishing a synth.
fn exit_with_parent() {
    // SAFETY: getppid has no preconditions.
    let parent = unsafe { libc::getppid() };
    std::thread::spawn(move || {
        // SAFETY: as above.
        // (init as parent covers a server that died before we recorded it.)
        while parent != INIT_PID && unsafe { libc::getppid() } == parent {
            std::thread::sleep(PARENT_POLL);
        }
        // _exit, not exit: C++ static destructors (ggml-metal's device list) would abort while the
        // main thread is still inside a synthesis.
        // SAFETY: _exit only ends the process; nothing in this thread needs unwinding.
        unsafe { libc::_exit(0) }
    });
}

/// `None` for `--mock`.
fn open_engine(args: &[String]) -> Result<Option<Engine>, String> {
    match args {
        [flag] if flag == "--mock" => Ok(None),
        [model, codec] => Engine::new(Path::new(model), Path::new(codec)).map(Some),
        _ => Err("usage: --worker --mock | --worker <model.gguf> <codec.gguf>".into()),
    }
}

/// `args`: `--mock`, or `<model.gguf> <codec.gguf>`.
pub fn run(args: &[String]) -> anyhow::Result<()> {
    // SAFETY: the handler only does an atomic store; installed before the ready frame is sent.
    unsafe { libc::signal(libc::SIGUSR1, on_sigusr1 as *const () as libc::sighandler_t) };
    exit_with_parent();
    let mut out = io::stdout().lock();
    // A worker always answers: a failed start is an error frame, not a silent exit.
    let engine = match open_engine(args) {
        Ok(e) => e,
        Err(m) => {
            proto::write_response(&mut out, Err((&m, Kind::Failed)))?;
            anyhow::bail!(m);
        }
    };
    let mut input = BufReader::new(io::stdin().lock());
    proto::write_response(&mut out, Ok(&[]))?; // ready
    while let Some((req, payload)) = proto::read_request(&mut input)? {
        if engine.is_none() && req.text.starts_with(MOCK_SLOW_START_TEXT) {
            std::thread::sleep(MOCK_START_DELAY); // a signal arriving now is lost to the reset below
        }
        CANCEL.store(false, Ordering::Relaxed);
        match handle(engine.as_ref(), &req, &payload) {
            Ok(body) => proto::write_response(&mut out, Ok(&body))?,
            Err(f) => {
                let kind = match (CANCEL.load(Ordering::Relaxed), f.invalid) {
                    (true, _) => Kind::Cancelled,
                    (_, true) => Kind::InvalidInput,
                    _ => Kind::Failed,
                };
                proto::write_response(&mut out, Err((&f.message, kind)))?
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn handle(engine: Option<&Engine>, req: &Request, payload: &[u8]) -> Result<Vec<u8>, Failure> {
    match req.op {
        Op::Encode => {
            let pcm = proto::bytes_to_f32s(payload);
            let (k, t, codes) = match engine {
                Some(e) => e.encode(&pcm)?,
                None => mock_encode(&pcm)?,
            };
            Ok(proto::pack_codes(k, t, &codes))
        }
        Op::Synth => {
            let (codes, pcm);
            let reference = if req.codes_len > 0 {
                let (_, t, c) =
                    proto::unpack_codes(payload.get(..req.codes_len).ok_or("short payload")?)?;
                codes = c;
                Reference::Codes(&codes, t)
            } else {
                pcm = proto::bytes_to_f32s(payload);
                Reference::Pcm(&pcm)
            };
            let job = Job {
                text: &req.text,
                lang: &req.lang,
                steps: req.steps,
                ref_text: &req.ref_text,
                reference,
            };
            let samples = match engine {
                Some(e) => e.synth(&job)?,
                None => mock_synth(&req.text, &req.lang, &req.ref_text)?,
            };
            Ok(proto::f32s_to_bytes(&samples))
        }
    }
}

/// Like the real encoder, which rejects a silent recording.
fn mock_encode(pcm: &[f32]) -> Result<(i32, i32, Vec<i32>), Failure> {
    if pcm.iter().all(|s| *s == 0.0) {
        return Err(Failure {
            message: "silent reference audio".into(),
            invalid: true,
        });
    }
    let t = (pcm.len() / MOCK_HOP + 1) as i32;
    Ok((MOCK_CODEBOOKS, t, (0..MOCK_CODEBOOKS * t).collect()))
}

/// A sine whose length is proportional to the text; slow enough to be cancelled.
fn mock_synth(text: &str, lang: &str, ref_text: &str) -> Result<Vec<f32>, String> {
    // Like the real engine, whose C string cannot hold a NUL.
    if ref_text.contains('\0') {
        return Err("NUL in ref_text".into());
    }
    match text {
        MOCK_LANG_TEXT => return Err(format!("lang={lang}")), // echoes the request language
        MOCK_DIE_TEXT => std::process::exit(MOCK_DIE_CODE),
        // Ignores cancel, like a real chunk in flight; the parent must kill it.
        MOCK_DEAF_TEXT => std::thread::sleep(Duration::from_secs(MOCK_DEAF_SECS)),
        _ => {}
    }
    let mut out = Vec::new();
    for _ in text.chars() {
        if CANCEL.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let n = out.len();
        out.extend(
            (n..n + MOCK_SAMPLES_PER_CHAR)
                .map(|i| MOCK_AMPLITUDE * (TAU * MOCK_HZ * i as f32 / SAMPLE_RATE as f32).sin()),
        );
        std::thread::sleep(Duration::from_millis(MOCK_CHAR_MS));
    }
    Ok(out)
}
