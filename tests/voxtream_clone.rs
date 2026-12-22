//! VoXtream cloning: the mock exporter and bridge (always), the real PyTorch exporter (`#[ignore]`,
//! `VOXTREAM_CLONE_TEST=1 VOXTREAM_TEST_MODELS=<dir>`).
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use tokio_util::sync::CancellationToken;
use tonic_metal::voxtream::backend::VoxBackend;
use tonic_metal::voxtream::clone_env::Cloner;
use tonic_metal::voxtream::python::{find_python, search_dirs};
use tonic_studio::engine::{SynthBackend, SynthError, VoiceData};
use tonic_studio::voices::ClonedVoice;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const RATE: usize = 24_000;
const REF_SECONDS: usize = 5;

fn python() -> PathBuf {
    find_python(&search_dirs()).expect("a Python >= 3.12 for the mock bridge")
}

fn mock() -> VoxBackend {
    let bridge: std::ffi::OsString = format!("{ROOT}/src/voxtream/bridge.py").into();
    let cloner = Cloner::Mock {
        python: python(),
        script: format!("{ROOT}/src/voxtream/clone.py").into(),
    };
    VoxBackend::with_program(&python(), vec![bridge, "--mock".into()])
        .unwrap()
        .with_cloner(cloner)
}

fn cloned(codes: Vec<u8>) -> VoiceData {
    Arc::new(ClonedVoice {
        ref_text: String::new(),
        codes,
        pcm: vec![],
    })
}

fn say(b: &mut VoxBackend, v: &VoiceData) -> Result<Vec<f32>, SynthError> {
    b.synth("sveiki", "lv", v, 1, 1.0, &CancellationToken::new())
}

#[test]
fn a_cloned_profile_is_cloned_then_spoken() {
    let mut b = mock();
    let profile = b.clone_voice(&vec![0.1; REF_SECONDS * RATE]).unwrap();
    assert!(!profile.is_empty());
    assert!(say(&mut b, &cloned(profile)).unwrap().len() > 100);
}

#[test]
fn a_short_reference_is_refused() {
    let err = mock().clone_voice(&vec![0.1; RATE]).unwrap_err();
    assert!(err.to_string().contains("at least"), "{err}");
}

#[test]
fn a_clone_without_a_profile_is_an_error_not_a_reencode() {
    let err = say(&mut mock(), &cloned(vec![])).unwrap_err();
    assert!(err.to_string().contains("voice profile missing"), "{err}");
}

#[test]
fn a_garbage_profile_is_refused_by_the_bridge_and_the_next_request_works() {
    let mut b = mock();
    assert!(say(&mut b, &cloned(vec![1; 40])).is_err());
    assert!(say(&mut b, &(Arc::new("lv-female".to_string()) as VoiceData)).is_ok());
}

#[test]
fn a_backend_without_an_exporter_does_not_clone() {
    let bridge: std::ffi::OsString = format!("{ROOT}/src/voxtream/bridge.py").into();
    let mut b = VoxBackend::with_program(&python(), vec![bridge, "--mock".into()]).unwrap();
    assert!(matches!(
        b.clone_voice(&vec![0.1; REF_SECONDS * RATE]),
        Err(SynthError::Unsupported)
    ));
}

/// A backend whose exporter is this Python snippet (it runs as `launch.py script --mock in out`).
fn exporter(body: &str) -> (VoxBackend, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let script = tmp.path().join("exporter.py");
    std::fs::write(&script, format!("import sys\nout = sys.argv[-1]\n{body}\n")).unwrap();
    let bridge: std::ffi::OsString = format!("{ROOT}/src/voxtream/bridge.py").into();
    let cloner = Cloner::Mock {
        python: python(),
        script,
    };
    let b = VoxBackend::with_program(&python(), vec![bridge, "--mock".into()]).unwrap();
    (b.with_cloner(cloner), tmp)
}

fn clone_error(body: &str) -> String {
    let (mut b, _keep) = exporter(body);
    b.clone_voice(&vec![0.1; REF_SECONDS * RATE])
        .unwrap_err()
        .to_string()
}

#[test]
fn an_exporter_that_says_it_failed_is_an_error_with_its_text() {
    let e = clone_error("print('{\"ok\": false, \"error\": \"boom\"}')");
    assert!(e.contains("boom"), "{e}");
}

#[test]
fn an_exporter_that_crashes_without_a_verdict_is_an_error_with_its_stderr() {
    let e = clone_error("raise SystemExit('it crashed')");
    assert!(e.contains("no result") && e.contains("it crashed"), "{e}");
}

#[test]
fn a_garbage_or_oversized_profile_from_the_exporter_is_refused() {
    let ok = "print('{\"ok\": true}')";
    let e = clone_error(&format!("open(out, 'wb').write(b'not a profile')\n{ok}"));
    assert!(
        e.to_lowercase().contains("profile") || e.contains("header"),
        "{e}"
    );
    let big = tonic_metal::voxtream::profile::MAX_PROFILE_BYTES + 1;
    let e = clone_error(&format!("open(out, 'wb').write(bytes({big}))\n{ok}"));
    assert!(e.contains("too large"), "{e}");
}

#[test]
fn a_reference_shorter_than_the_minimum_is_invalid_input_not_a_backend_error() {
    let err = mock().clone_voice(&vec![0.1; RATE]).unwrap_err();
    assert!(matches!(err, SynthError::InvalidInput(_)), "{err:?}");
}

#[test]
fn the_exporter_gets_the_whole_clip_it_trims_after_normalising() {
    const CLIP_SECONDS: usize = 25;
    let tmp = tempfile::tempdir().unwrap();
    let seen = tmp.path().join("size");
    let (mut b, _keep) = exporter(&format!(
        "import os, runpy\nopen({seen:?}, 'w').write(str(os.path.getsize(sys.argv[-2])))\n\
         runpy.run_path({ROOT:?} + '/src/voxtream/clone.py')['mock_profile'](out)\n\
         print('{{\"ok\": true}}')"
    ));
    b.clone_voice(&vec![0.1; CLIP_SECONDS * RATE]).unwrap();
    let bytes: usize = std::fs::read_to_string(&seen).unwrap().parse().unwrap();
    assert!(bytes >= CLIP_SECONDS * RATE * 4, "{bytes}");
}

#[test]
fn a_stored_voice_without_a_profile_is_remade_from_its_audio() {
    let mut b = mock();
    let v: VoiceData = Arc::new(ClonedVoice {
        ref_text: String::new(),
        codes: vec![],
        pcm: vec![0.1; REF_SECONDS * RATE],
    });
    assert!(say(&mut b, &v).unwrap().len() > 100);
}

/// An exporter that counts its runs (one line per run in the returned file) and, with `sleep`,
/// takes that many seconds.
fn counting_exporter(sleep: u32) -> (VoxBackend, [tempfile::TempDir; 2], PathBuf) {
    let runs_dir = tempfile::tempdir().unwrap();
    let runs = runs_dir.path().join("runs");
    let (b, keep) = exporter(&format!(
        "import time, runpy\nopen({runs:?}, 'a').write('x\\n')\ntime.sleep({sleep})\n\
         runpy.run_path({ROOT:?} + '/src/voxtream/clone.py')['mock_profile'](out)\n\
         print('{{\"ok\": true}}')"
    ));
    (b, [keep, runs_dir], runs)
}

#[test]
fn a_voice_without_a_profile_is_exported_once_for_all_its_chunks() {
    let (mut b, _tmp, runs) = counting_exporter(0);
    let v: VoiceData = Arc::new(ClonedVoice {
        ref_text: String::new(),
        codes: vec![],
        pcm: vec![0.1; REF_SECONDS * RATE],
    });
    say(&mut b, &v).unwrap();
    say(&mut b, &v).unwrap();
    assert_eq!(std::fs::read_to_string(runs).unwrap().lines().count(), 1);
}

const CANCEL_AFTER: std::time::Duration = std::time::Duration::from_millis(300);
const SLOW_EXPORT_S: u32 = 30;

#[test]
fn cancelling_stops_a_running_exporter() {
    let (mut b, _tmp, _runs) = counting_exporter(SLOW_EXPORT_S);
    let v: VoiceData = Arc::new(ClonedVoice {
        ref_text: String::new(),
        codes: vec![],
        pcm: vec![0.1; REF_SECONDS * RATE],
    });
    let cancel = CancellationToken::new();
    let c = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(CANCEL_AFTER);
        c.cancel();
    });
    let t = Instant::now();
    let r = b.synth("sveiki", "lv", &v, 1, 1.0, &cancel);
    assert!(matches!(r, Err(SynthError::Cancelled)), "{r:?}");
    assert!(t.elapsed().as_secs() < 10, "{:?}", t.elapsed());
}

/// Downloads verify TLS against certifi's bundle (python.org Pythons have no system store),
/// whatever SSL_CERT_FILE says. certifi is faked: the test needs no network and no torch.
#[test]
fn downloads_use_the_certifi_bundle() {
    const SNIPPET: &str = "
import sys, types, ssl, runpy, urllib.request
seen = {}
fake = types.ModuleType('certifi'); fake.where = lambda: '/fake/ca.pem'
sys.modules['certifi'] = fake
ssl.create_default_context = lambda **kw: seen.update(kw) or 'ctx'
def fake_open(url, timeout, context):
    seen['ctx'] = context
    raise OSError('stop')
urllib.request.urlopen = fake_open
m = runpy.run_path(sys.argv[1])
try:
    m['fetch']('https://x.invalid/f', '/nonexistent-dir/f', 'abc')
except OSError:
    pass
assert seen == {'cafile': '/fake/ca.pem', 'ctx': 'ctx'}, seen
";
    let out = std::process::Command::new(python())
        .env("SSL_CERT_FILE", "/nonexistent")
        .args(["-I", "-c", SNIPPET])
        .arg(format!("{ROOT}/src/voxtream/clone.py"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn dir_size(p: &std::path::Path) -> u64 {
    let out = std::process::Command::new("du")
        .arg("-sk")
        .arg(p)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .and_then(|k| k.parse::<u64>().ok())
        .unwrap_or(0)
        * 1024
}

#[test]
#[ignore = "needs VOXTREAM_CLONE_TEST=1 VOXTREAM_TEST_MODELS=<dir>; builds a ~0.7 GB PyTorch env"]
fn real_latvian_clone_and_speech() {
    assert_eq!(std::env::var("VOXTREAM_CLONE_TEST").as_deref(), Ok("1"));
    let dir = PathBuf::from(std::env::var("VOXTREAM_TEST_MODELS").expect("VOXTREAM_TEST_MODELS"));
    let t = Instant::now();
    tonic_metal::voxtream::download::ensure_ready(&dir, &|_| {}).unwrap();
    tonic_metal::voxtream::clone_env::ensure_clone_env(&dir).unwrap();
    eprintln!("prepare + clone env: {:.1} s", t.elapsed().as_secs_f32());
    let wav = hound::WavReader::open(format!("{ROOT}/tests/fixtures/ref.wav")).unwrap();
    assert_eq!(wav.spec().sample_rate, RATE as u32);
    let pcm: Vec<f32> = match wav.spec().sample_format {
        hound::SampleFormat::Float => wav.into_samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => wav
            .into_samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect(),
    };
    let mut b = VoxBackend::new(&dir).unwrap();
    let t = Instant::now();
    let profile = b.clone_voice(&pcm).unwrap();
    eprintln!(
        "clone (first, with checkpoint downloads): {:.1} s, {} bytes",
        t.elapsed().as_secs_f32(),
        profile.len()
    );
    let t = Instant::now();
    b.clone_voice(&pcm).unwrap();
    eprintln!(
        "clone (cached checkpoints): {:.1} s",
        t.elapsed().as_secs_f32()
    );
    let t = Instant::now();
    let out = b
        .synth(
            "Labdien, šī ir latviešu valodas pārbaude ar klonētu balsi.",
            "lv",
            &cloned(profile),
            1,
            1.0,
            &CancellationToken::new(),
        )
        .unwrap();
    eprintln!(
        "synth: {:.1} s for {:.1} s audio",
        t.elapsed().as_secs_f32(),
        out.len() as f32 / RATE as f32
    );
    assert!(out.iter().any(|s| s.abs() > 0.01), "silent audio");
    eprintln!(
        "clone env: {} MB, cache: {} MB",
        dir_size(&dir.join("clone-venv")) >> 20,
        dir_size(&dir.join("clone-cache")) >> 20
    );
}
