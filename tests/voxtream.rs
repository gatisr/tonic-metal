//! The Python bridge (`--mock`, no model) through the shared worker code, plus spec checks.
//! The `#[ignore]` test needs `VOXTREAM_TEST_MODELS=<dir>` and downloads the real model there.
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;
use tonic_metal::voxtream::backend::VoxBackend;
use tonic_metal::voxtream::download::SPECIALIST_LANGUAGES;
use tonic_metal::voxtream::python::{find_python, search_dirs};
use tonic_metal::voxtream::spec::{voice_names, voxtream_spec};
use tonic_studio::engine::{SynthBackend, SynthError, VoiceData};

const BRIDGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/voxtream/bridge.py");
const SAMPLES_PER_CHAR: usize = 1200;
const SLOW_TEXT_CHARS: usize = 4000;
const FEEDER_S: u64 = 4;
const DEADLINE_S: u64 = 3;
const SILENCE_SAMPLES: usize = 2_400; // 0.1 s at 24 kHz

fn python() -> PathBuf {
    find_python(&search_dirs()).expect("a Python >= 3.12 for the mock bridge")
}

fn mock() -> VoxBackend {
    let mut b = mock_with_rules();
    b.set_text_rules(false);
    b
}

fn mock_with_rules() -> VoxBackend {
    VoxBackend::with_program(&python(), vec![BRIDGE.into(), "--mock".into()]).unwrap()
}

/// A mock whose "model" refuses text over `limit` chars (like the real 20 s limit).
fn mock_limited(limit: usize) -> VoxBackend {
    let args = vec![BRIDGE.into(), "--mock".into(), limit.to_string().into()];
    let mut b = VoxBackend::with_program(&python(), args).unwrap();
    b.set_text_rules(false);
    b
}

fn say_text(b: &mut VoxBackend, text: &str, lang: &str) -> Result<Vec<f32>, SynthError> {
    b.synth(
        text,
        lang,
        &voice("lv-female"),
        1,
        1.0,
        &CancellationToken::new(),
    )
}

fn voice(name: &str) -> VoiceData {
    Arc::new(name.to_string())
}

fn say(b: &mut VoxBackend, voice_name: &str) -> Result<Vec<f32>, SynthError> {
    b.synth(
        "hello",
        "lv",
        &voice(voice_name),
        1,
        1.0,
        &CancellationToken::new(),
    )
}

#[test]
fn spec_has_160_unique_voices() {
    let names = voice_names();
    assert_eq!(names.len(), 160);
    assert_eq!(names.iter().collect::<HashSet<_>>().len(), 160);
    assert!(names.contains(&"lv-female".to_string()));
    let spec = voxtream_spec();
    assert_eq!(spec.fixed_voices, names);
    assert_eq!(
        spec.languages.len(),
        72,
        "the 8 specialist languages are not offered"
    );
    for l in SPECIALIST_LANGUAGES {
        assert!(!spec.languages.iter().any(|(k, _)| k == l), "{l}");
        assert!(names.contains(&format!("{l}-female")), "voices stay: {l}");
    }
}

#[test]
fn specialist_language_is_rejected_clearly() {
    let mut b = mock();
    let err = say_text(&mut b, "hello", "ja").unwrap_err().to_string();
    assert!(err.contains("all-languages"), "{err}");
    assert!(say_text(&mut b, "hello", "lv").is_ok());
}

#[test]
fn text_rules_are_applied_when_on() {
    let mut on = mock_with_rules();
    let mut off = mock();
    // The rules spell "@" out ("a at b"): more characters, more audio.
    let (a, b) = (
        say_text(&mut on, "a@b", "en").unwrap(),
        say_text(&mut off, "a@b", "en").unwrap(),
    );
    assert_eq!(b.len(), 3 * SAMPLES_PER_CHAR);
    assert!(a.len() > b.len(), "{} vs {}", a.len(), b.len());
}

#[test]
fn long_text_is_split_below_the_models_limit() {
    let mut b = mock_limited(200);
    let text = "Šis ir garš teikums bez beigām, kas tiek runāts. ".repeat(12);
    assert!(text.chars().count() > 500);
    let pcm = say_text(&mut b, &text, "lv").unwrap();
    assert!(pcm.len() > 400 * SAMPLES_PER_CHAR);
}

#[test]
fn a_piece_the_model_still_refuses_is_halved_until_it_fits() {
    let mut b = mock_limited(40);
    let text = "abcdefghij ".repeat(13); // 143 chars: one piece of 142, refused at 40
    assert!(say_text(&mut b, &text, "lv").is_ok());
    let mut stuck = mock_limited(5);
    let err = say_text(&mut stuck, &text, "lv").unwrap_err().to_string();
    assert!(err.contains("short-generation limit"), "{err}");
}

#[test]
fn text_with_nothing_to_say_is_a_short_silence() {
    let mut b = mock();
    for text in ["* * *", "...", "—", "🙂"] {
        let pcm = say_text(&mut b, text, "lv").unwrap();
        assert_eq!(pcm.len(), SILENCE_SAMPLES, "{text}");
        assert!(pcm.iter().all(|s| *s == 0.0));
    }
}

#[test]
fn espeak_link_is_private_per_models_dir_and_cleans_up() {
    // A short HOME: the link path has a 100-byte budget.
    let home = tempfile::Builder::new().tempdir_in("/tmp").unwrap();
    let models = tempfile::tempdir().unwrap();
    let long = models.path().join("x".repeat(120));
    std::fs::create_dir_all(&long).unwrap();
    let code = r#"
import importlib.util, os, sys, types
spec = importlib.util.spec_from_file_location("bridge", sys.argv[1])
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
fake = types.ModuleType("espeakng_loader"); fake.get_data_path = lambda: sys.argv[3]
sys.modules["espeakng_loader"] = fake
b.shorten_espeak_path(sys.argv[2])
print(fake.get_data_path())
"#;
    let run = |model_dir: &std::path::Path| {
        let out = Command::new(python())
            .args(["-B", "-I", "-c", code, BRIDGE])
            .arg(model_dir)
            .arg(&long)
            .env("HOME", home.path())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    };
    let (a, a2, c) = (run(models.path()), run(models.path()), run(&long));
    assert_eq!(a, a2, "same models dir, same link");
    assert_ne!(a, c, "another models dir, another link");
    assert!(a.starts_with(home.path()), "not a shared /tmp name: {a:?}");
    assert!(a.to_string_lossy().len() <= 100);
    assert_eq!(std::fs::read_link(&a).unwrap(), long);
    let mode = std::os::unix::fs::PermissionsExt::mode(
        &std::fs::metadata(a.parent().unwrap())
            .unwrap()
            .permissions(),
    );
    assert_eq!(mode & 0o777, 0o700);
    let leftovers = std::fs::read_dir(a.parent().unwrap()).unwrap().count();
    assert_eq!(leftovers, 2, "only the two links, no temp files");
}

fn failing_start(extra: &[&str]) -> (String, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("venv")).unwrap();
    std::fs::write(dir.path().join("venv/.ready"), "w").unwrap();
    let mut args = vec![BRIDGE.into(), "--mock-fail-load".into(), dir.path().into()];
    args.extend(extra.iter().map(Into::into));
    let err = VoxBackend::with_program(&python(), args)
        .err()
        .expect("must not start");
    (err.to_string(), dir)
}

#[test]
fn a_failed_load_is_reported_and_a_damaged_venv_is_marked_for_rebuild() {
    let (msg, dir) = failing_start(&[]);
    assert!(msg.contains("No module named"), "{msg}");
    assert!(!dir.path().join("venv/.ready").exists(), "marker kept");
    let (msg, dir) = failing_start(&["runtime"]);
    assert!(msg.contains("simulated load failure"), "{msg}");
    assert!(
        dir.path().join("venv/.ready").exists(),
        "not a venv problem"
    );
}

#[test]
fn synth_and_bad_names() {
    let mut b = mock();
    let out = say(&mut b, "lv-female").unwrap();
    assert_eq!(out.len(), "hello".len() * SAMPLES_PER_CHAR);
    assert!(out.iter().any(|s| s.abs() > 0.1));
    let err = say(&mut b, "../etc/passwd").unwrap_err();
    assert!(err.to_string().contains("bad voice name"), "{err}");
    let r = b.synth(
        "x",
        "LV!",
        &voice("lv-male"),
        1,
        1.0,
        &CancellationToken::new(),
    );
    assert!(r.unwrap_err().to_string().contains("bad language"));
    assert!(say(&mut b, "lv-male").is_ok(), "usable after errors");
    let not_a_voice: VoiceData = Arc::new(1u8);
    let r = b.synth("x", "lv", &not_a_voice, 1, 1.0, &CancellationToken::new());
    assert!(matches!(r, Err(SynthError::UnknownVoice(_))));
}

#[test]
fn cancel_then_respawn_but_an_own_death_is_a_lost_model() {
    let mut b = mock();
    let token = CancellationToken::new();
    let t = token.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        t.cancel();
    });
    let start = Instant::now();
    let r = b.synth(
        &"x".repeat(SLOW_TEXT_CHARS),
        "lv",
        &voice("lv-male"),
        1,
        1.0,
        &token,
    );
    assert!(matches!(r, Err(SynthError::Cancelled)), "{r:?}");
    assert!(start.elapsed() < Duration::from_secs(5));
    assert!(say(&mut b, "lv-male").is_ok(), "usable after cancel");
    let pid = b.child_pid().unwrap();
    // SAFETY: kills our own mock bridge.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    std::thread::sleep(Duration::from_millis(200));
    for _ in 0..2 {
        let r = say(&mut b, "lv-male");
        assert!(matches!(r, Err(SynthError::ModelLost(_))), "{r:?}");
        assert_eq!(
            b.child_pid(),
            None,
            "a dead bridge is a lost model, no respawn"
        );
    }
}

#[test]
fn bridge_exits_when_its_parent_dies() {
    // The shell starts the bridge (stdin kept open by `sleep`, longer than the deadline below)
    // and exits at once: it is reparented. Only the bridge's own watcher can end it in time.
    let script = format!(
        "sleep {FEEDER_S} 2>/dev/null | {} {BRIDGE} --mock >/dev/null 2>&1 & echo $!",
        python().display()
    );
    let out = Command::new("sh")
        .arg("-c")
        .arg(script)
        .stdout(Stdio::piped())
        .output()
        .unwrap();
    let pid: libc::pid_t = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    let deadline = Instant::now() + Duration::from_secs(DEADLINE_S);
    // SAFETY: signal 0 only checks existence.
    while unsafe { libc::kill(pid, 0) } == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(unsafe { libc::kill(pid, 0) } != 0, "bridge still alive");
}

#[test]
#[ignore = "needs VOXTREAM_TEST_MODELS=<dir>; downloads ~0.5 GB and PyPI packages"]
fn real_latvian_synthesis() {
    let dir = PathBuf::from(std::env::var("VOXTREAM_TEST_MODELS").expect("VOXTREAM_TEST_MODELS"));
    let t = Instant::now();
    tonic_metal::voxtream::download::ensure_ready(&dir, &|_| {}).unwrap();
    eprintln!("prepare: {:.1} s", t.elapsed().as_secs_f32());
    let t = Instant::now();
    let mut b = VoxBackend::new(&dir).unwrap();
    eprintln!("load: {:.1} s", t.elapsed().as_secs_f32());
    let pid = b.child_pid().unwrap();
    for run in ["first", "second"] {
        let t = Instant::now();
        let text = "Labdien, šī ir latviešu valodas pārbaude ar VoXtream modeli.";
        let pcm = b
            .synth(
                text,
                "lv",
                &voice("lv-female"),
                1,
                1.0,
                &CancellationToken::new(),
            )
            .unwrap();
        let secs = t.elapsed().as_secs_f32();
        let audio = pcm.len() as f32 / b.sample_rate() as f32;
        eprintln!(
            "{run}: {secs:.2} s for {audio:.2} s audio, RTF {:.3}",
            secs / audio
        );
        assert_eq!(b.sample_rate(), 24_000);
        assert!(pcm.iter().any(|s| s.abs() > 0.01), "silent audio");
    }
    real_edge_cases(&mut b);
    let rss = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    eprintln!(
        "worker RSS: {} KB",
        String::from_utf8_lossy(&rss.stdout).trim()
    );
}

const INVOICE_LV: &str = "Rēķins Nr. 2024/0187 no 2024. gada 15. marta: SIA Rīgas Pakalpojumi, reģ. Nr. 40003123456, \
summa apmaksai 1 234,56 EUR (t. sk. PVN 21 % - 214,29 EUR), apmaksas termiņš 30.03.2024.; \
pozīcijas: 12 gab. x 45,00 EUR, 3 kompl. x 199,99 EUR, piegāde 15,50 EUR. Tālrunis +371 2912 3456, e-pasts info@example.lv.";
const KOREAN_190: &str = "오늘은 날씨가 정말 좋아서 우리는 공원에 산책을 나가기로 했습니다 그곳에서 오랜 친구를 우연히 만나 함께 커피를 마시며 지난 몇 년 동안의 이야기를 나누었고 해가 질 때까지 웃으며 시간을 보냈습니다 저녁에는 집으로 돌아와 가족과 함께 맛있는 음식을 먹으며 하루를 마무리했습니다 정말 행복한 하루였습니다.";

/// Long, number-heavy and unspeakable inputs, with the text rules on.
fn real_edge_cases(b: &mut VoxBackend) {
    let rate = b.sample_rate() as f32;
    let loud = |pcm: &[f32]| pcm.iter().any(|s| s.abs() > 0.01);
    for (text, lang, voice_name) in [
        (INVOICE_LV, "lv", "lv-female"),
        (KOREAN_190, "ko", "ko-female"),
    ] {
        let t = Instant::now();
        let pcm = b
            .synth(
                text,
                lang,
                &voice(voice_name),
                1,
                1.0,
                &CancellationToken::new(),
            )
            .unwrap_or_else(|e| panic!("{lang}: {e}"));
        eprintln!(
            "{lang}: {} chars -> {:.1} s audio in {:.1} s",
            text.chars().count(),
            pcm.len() as f32 / rate,
            t.elapsed().as_secs_f32()
        );
        assert!(loud(&pcm), "{lang}: silent audio");
    }
    let pcm = say_text(b, "* * *", "lv").unwrap();
    assert!(
        !pcm.is_empty() && pcm.len() as f32 / rate < 1.0 && !loud(&pcm),
        "silence expected"
    );
    let err = say_text(b, "テスト", "ja").unwrap_err().to_string();
    assert!(err.contains("all-languages"), "{err}");
}

#[test]
fn an_exception_with_an_empty_message_is_an_error_not_silence() {
    let mut b = mock();
    let err = say_text(&mut b, "__bare__", "lv").unwrap_err();
    assert!(err.to_string().contains("NotImplementedError"), "{err}");
}
