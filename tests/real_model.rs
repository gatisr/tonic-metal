//! Needs the weights: `OMNIVOICE_TEST_MODELS=<dir with the two .gguf> cargo test --release -- --ignored --nocapture`
mod common;
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Instant;

use common::EXE;
use tokio_util::sync::CancellationToken;
use tonic_metal::omnivoice::backend::OmniBackend;
use tonic_metal::omnivoice::download::model_paths;
use tonic_studio::engine::{SynthBackend, SynthError};

const SENTENCE: &str = "Labdien, šodien Rīgā ir silts un saulains laiks.";
const STEPS: u32 = 16;
const MAX_FOOTPRINT_MB: f64 = 1100.0;
const MB: f64 = 1_048_576.0;
const MIN_RMS: f32 = 0.01;
const MAX_SECS: f64 = 15.0;
const I16_SCALE: f32 = 32768.0;
const SILENCE_MAX_SECS: f32 = 0.5;

fn footprint_mb(pid: u32) -> f64 {
    // SAFETY: zeroed POD filled by the kernel for a live pid.
    let mut ri: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    let p = &mut ri as *mut _ as *mut libc::rusage_info_t;
    // SAFETY: p points at a writable rusage_info_v2, matching the flavor.
    assert_eq!(
        unsafe { libc::proc_pid_rusage(pid as i32, libc::RUSAGE_INFO_V2, p) },
        0
    );
    ri.ri_phys_footprint as f64 / MB
}

#[test]
#[ignore]
fn clone_and_speak_latvian() {
    let dir = PathBuf::from(std::env::var("OMNIVOICE_TEST_MODELS").expect("OMNIVOICE_TEST_MODELS"));
    let (m, c) = model_paths(&dir);
    let t = Instant::now();
    let mut b = OmniBackend::new(EXE.as_ref(), [m, c].map(OsString::from).to_vec()).unwrap();
    println!("load {:.2}s", t.elapsed().as_secs_f64());
    let fx = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let pcm: Vec<f32> = hound::WavReader::open(fx.join("ref.wav"))
        .unwrap()
        .into_samples::<i16>()
        .map(|s| s.unwrap() as f32 / I16_SCALE)
        .collect();
    let ref_text = std::fs::read_to_string(fx.join("ref.txt"))
        .unwrap()
        .trim()
        .to_string();
    let t = Instant::now();
    let codes = b.clone_voice(&pcm).unwrap();
    println!(
        "clone {:.2}s, {} bytes",
        t.elapsed().as_secs_f64(),
        codes.len()
    );
    let v: tonic_studio::engine::VoiceData =
        std::sync::Arc::new(tonic_studio::voices::ClonedVoice {
            ref_text,
            codes,
            pcm: vec![],
        });
    let t = Instant::now();
    let out = b
        .synth(SENTENCE, "lv", &v, STEPS, 1.0, &CancellationToken::new())
        .unwrap();
    let dt = t.elapsed().as_secs_f64();
    let secs = out.len() as f64 / b.sample_rate() as f64;
    let rms = (out.iter().map(|s| s * s).sum::<f32>() / out.len() as f32).sqrt();
    let fp = footprint_mb(b.child_pid().unwrap());
    println!(
        "synth {dt:.2}s audio {secs:.2}s RTF {:.2} rms {rms:.3} footprint {fp:.0} MB",
        dt / secs
    );
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: b.sample_rate(),
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let tmp = tempfile::tempdir().unwrap(); // removed with the test
    let path = tmp.path().join("tonic-metal-test.wav");
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    out.iter().for_each(|s| w.write_sample(*s).unwrap());
    w.finalize().unwrap();
    assert!(
        secs > 1.0 && secs < MAX_SECS && rms > MIN_RMS,
        "{secs} {rms}"
    );
    assert!(fp <= MAX_FOOTPRINT_MB, "{fp} MB");
}

#[test]
#[ignore]
fn mismatched_codes_error_not_crash() {
    use tonic_metal::omnivoice::ffi::{Engine, Job, Reference};
    let dir = PathBuf::from(std::env::var("OMNIVOICE_TEST_MODELS").expect("OMNIVOICE_TEST_MODELS"));
    let (m, c) = model_paths(&dir);
    let e = Engine::new(&m, &c).unwrap();
    // 3 values cannot be K * T for any real codebook count.
    let codes = [1, 2, 3];
    let job = Job {
        text: SENTENCE,
        lang: "lv",
        steps: STEPS as i32,
        ref_text: "x",
        reference: Reference::Codes(&codes, 1),
    };
    let err = e.synth(&job).unwrap_err();
    assert!(err.contains("do not match"), "{err}");
}

/// Long Latvian text at many steps, so the synthesis is still running when the parent dies.
const LONG_STEPS: u32 = 32;
/// The worker logs its diffusion steps to stderr once the synthesis runs.
const SYNTH_MARK: &str = "MaskGIT";
const START_LIMIT_S: u64 = 60;
/// How long the stdin feeder lingers (an orphan if the test is killed); the worker has its
/// request at once, so only the pipe staying open matters.
const FEEDER_S: u64 = 10;
const EXIT_LIMIT_S: u64 = 3;

/// A server that dies mid-synthesis: the orphaned worker exits at once and cleanly (no abort from
/// C++ static destructors while Metal is busy).
#[test]
#[ignore]
fn orphaned_worker_exits_cleanly_mid_synthesis() {
    let dir = PathBuf::from(std::env::var("OMNIVOICE_TEST_MODELS").expect("OMNIVOICE_TEST_MODELS"));
    let (model, codec) = model_paths(&dir);
    let tmp = std::env::temp_dir().join(format!("tm-orphan-real-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let (pidfile, errfile) = (tmp.join("pid"), tmp.join("err"));
    let req = serde_json::json!({"op": "synth", "text": SENTENCE.repeat(6), "lang": "lv",
        "steps": LONG_STEPS, "ref_text": "", "codes_len": 0, "payload_len": 0});
    // The `sh` we spawn is the worker's parent (the inner sh execs the worker).
    // Paths go through the environment, so spaces in them (Application Support) are safe.
    let script = format!(
        "(printf '%s\\n' '{req}'; sleep {FEEDER_S}) | sh -c 'echo $$ > \"$PIDF\"; exec \"$EXE\" --worker \"$MODEL\" \"$CODEC\"' 2>\"$ERRF\""
    );
    let mut parent = std::process::Command::new("sh")
        .env("PIDF", &pidfile)
        .env("EXE", EXE)
        .env("MODEL", &model)
        .env("CODEC", &codec)
        .env("ERRF", &errfile)
        .arg("-c")
        .arg(script)
        .spawn()
        .unwrap();
    let t = Instant::now();
    while !std::fs::read_to_string(&errfile)
        .unwrap_or_default()
        .contains(SYNTH_MARK)
    {
        assert!(
            t.elapsed().as_secs() < START_LIMIT_S,
            "synthesis did not start"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let pid: i32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    parent.kill().unwrap();
    let _ = parent.wait();
    let t = Instant::now();
    // SAFETY: signal 0 only checks that the process exists.
    while unsafe { libc::kill(pid, 0) } == 0 && t.elapsed().as_secs() < EXIT_LIMIT_S {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let err = std::fs::read_to_string(&errfile).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&tmp);
    // SAFETY: signal 0 only checks that the process exists.
    assert_ne!(
        unsafe { libc::kill(pid, 0) },
        0,
        "worker outlived its parent"
    );
    assert!(
        !err.contains("GGML_ASSERT"),
        "worker aborted on exit:\n{err}"
    );
}

/// The real model never sees text with nothing to say: it is short silence, not an error.
#[test]
#[ignore]
fn a_dash_is_short_silence_not_an_error() {
    let dir = PathBuf::from(std::env::var("OMNIVOICE_TEST_MODELS").expect("OMNIVOICE_TEST_MODELS"));
    let (m, c) = model_paths(&dir);
    let mut b = OmniBackend::new(EXE.as_ref(), [m, c].map(OsString::from).to_vec()).unwrap();
    let v = common::voice(vec![], vec![]);
    let out = b
        .synth("—", "lv", &v, STEPS, 1.0, &CancellationToken::new())
        .unwrap();
    let secs = out.len() as f32 / b.sample_rate() as f32;
    assert!(secs > 0.0 && secs <= SILENCE_MAX_SECS && out.iter().all(|&s| s == 0.0));
}

const CLONE_SECS: usize = 4;
const CLONE_RATE: usize = 24_000;
const SINE_HZ: f32 = 220.0;
const SINE_AMPLITUDE: f32 = 0.3;

/// A silent recording is the caller's fault (400), a tone is accepted.
#[test]
#[ignore]
fn a_silent_recording_is_invalid_input_a_tone_is_cloned() {
    let dir = PathBuf::from(std::env::var("OMNIVOICE_TEST_MODELS").expect("OMNIVOICE_TEST_MODELS"));
    let (m, c) = model_paths(&dir);
    let mut b = OmniBackend::new(EXE.as_ref(), [m, c].map(OsString::from).to_vec()).unwrap();
    let r = b.clone_voice(&vec![0.0; CLONE_SECS * CLONE_RATE]);
    assert!(matches!(r, Err(SynthError::InvalidInput(_))), "{r:?}");
    let tone = (0..CLONE_SECS * CLONE_RATE)
        .map(|i| {
            SINE_AMPLITUDE * (std::f32::consts::TAU * SINE_HZ * i as f32 / CLONE_RATE as f32).sin()
        })
        .collect::<Vec<_>>();
    assert!(b.clone_voice(&tone).is_ok());
}
