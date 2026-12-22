mod common;
use std::time::{Duration, Instant};

use common::{alive, mock, mock_with_rules, voice};
use tokio_util::sync::CancellationToken;
use tonic_metal::omnivoice::proto::unpack_codes;
use tonic_studio::engine::{SynthBackend, SynthError};

const TEXT: &str = "hello world";
const SAMPLES_PER_CHAR: usize = 1200;
const SLOW_TEXT_CHARS: usize = 4000;
const REF_SAMPLES: usize = 100;
const REF_RATE: usize = 24_000;
/// Waits for a kill or a cancel to take effect.
const EVENT_MS: u64 = 200;
const CANCEL_MS: u64 = 100;
const CANCEL_AT_MS: u64 = 100; // before the worker's MOCK_START_DELAY ends

fn say(
    b: &mut impl SynthBackend,
    v: &tonic_studio::engine::VoiceData,
) -> Result<Vec<f32>, SynthError> {
    b.synth(TEXT, "lv", v, 16, 1.0, &CancellationToken::new())
}

#[test]
fn synth_then_drop_kills_worker() {
    let mut b = mock();
    let pid = b.child_pid().unwrap();
    let out = say(&mut b, &voice(vec![], vec![0.0; REF_SAMPLES])).unwrap();
    assert_eq!(out.len(), TEXT.len() * SAMPLES_PER_CHAR);
    assert!(out.iter().any(|s| s.abs() > 0.1));
    drop(b);
    assert!(!alive(pid));
}

#[test]
fn worker_death_is_a_lost_model_not_a_respawn() {
    let mut b = mock();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    let pid = b.child_pid().unwrap();
    // SAFETY: kills our own mock worker.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    std::thread::sleep(Duration::from_millis(EVENT_MS));
    for _ in 0..2 {
        let r = say(&mut b, &v);
        assert!(matches!(r, Err(SynthError::ModelLost(_))), "{r:?}");
        assert_eq!(b.child_pid(), None, "no respawn inside synth");
    }
}

#[test]
fn silent_reference_is_invalid_input() {
    let mut b = mock();
    let r = b.clone_voice(&vec![0.0; REF_RATE]);
    assert!(matches!(r, Err(SynthError::InvalidInput(_))), "{r:?}");
    assert!(b.clone_voice(&vec![0.1; REF_RATE]).is_ok());
}

#[test]
fn clone_voice_round_trip() {
    let mut b = mock();
    let codes = b.clone_voice(&vec![0.1; REF_RATE]).unwrap();
    let (k, t, c) = unpack_codes(&codes).unwrap();
    assert_eq!((k, c.len() as i32), (8, 8 * t));
    assert!(say(&mut b, &voice(codes, vec![])).is_ok());
    assert!(say(&mut b, &voice(vec![1, 2, 3], vec![])).is_err());
}

#[test]
fn wrong_voice_type_is_unknown_voice() {
    let mut b = mock();
    let v: tonic_studio::engine::VoiceData = std::sync::Arc::new(1u8);
    assert!(matches!(say(&mut b, &v), Err(SynthError::UnknownVoice(_))));
}

#[test]
fn cancel_via_token() {
    let mut b = mock();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    let token = CancellationToken::new();
    let t = token.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(EVENT_MS));
        t.cancel();
    });
    let start = Instant::now();
    let r = b.synth(&"x".repeat(SLOW_TEXT_CHARS), "lv", &v, 16, 1.0, &token);
    assert!(matches!(r, Err(SynthError::Cancelled)), "{r:?}");
    assert!(start.elapsed() < Duration::from_secs(5));
    assert!(say(&mut b, &v).is_ok(), "worker usable after cancel");
}

fn cancel_after(ms: u64) -> CancellationToken {
    let token = CancellationToken::new();
    let t = token.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(ms));
        t.cancel();
    });
    token
}

#[test]
fn bad_codes_are_errors_not_crashes() {
    let mut b = mock();
    let bad = [(0, 4, 0), (4, 0, 0), (-2, -2, 4), (8, 2, 3)]; // (k, t, n codes)
    for (k, t, n) in bad {
        let codes = tonic_metal::omnivoice::proto::pack_codes(k, t, &vec![0; n]);
        assert!(unpack_codes(&codes).is_err(), "{k} {t} {n}");
        assert!(say(&mut b, &voice(codes, vec![])).is_err());
    }
    assert!(unpack_codes(&[]).is_err());
    assert!(
        say(&mut b, &voice(vec![], vec![0.0; REF_SAMPLES])).is_ok(),
        "worker still alive"
    );
}

#[test]
fn cancel_signal_lost_at_request_start_is_resent() {
    let mut b = mock();
    let pid = b.child_pid().unwrap();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    // The worker sits in its start-of-request reset for MOCK_START_DELAY: the first signal is lost.
    let text = format!("__slow_start__{}", "x".repeat(SLOW_TEXT_CHARS));
    let r = b.synth(&text, "lv", &v, 16, 1.0, &cancel_after(CANCEL_AT_MS));
    assert!(matches!(r, Err(SynthError::Cancelled)), "{r:?}");
    assert_eq!(b.child_pid(), Some(pid), "cancelled by signal, not killed");
    assert!(say(&mut b, &v).is_ok());
}

#[test]
fn deaf_worker_is_killed_after_grace() {
    let mut b = mock();
    let pid = b.child_pid().unwrap();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    let start = Instant::now();
    let r = b.synth("__deaf__", "lv", &v, 16, 1.0, &cancel_after(CANCEL_MS));
    assert!(matches!(r, Err(SynthError::Cancelled)), "{r:?}");
    assert!(start.elapsed() < Duration::from_secs(10));
    assert!(!alive(pid));
    assert!(say(&mut b, &v).is_ok(), "respawned");
}

#[test]
fn child_pid_none_after_worker_death() {
    let mut b = mock();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    let r = b.synth("__die__", "lv", &v, 16, 1.0, &CancellationToken::new());
    assert!(matches!(r, Err(SynthError::ModelLost(_))), "{r:?}");
    assert_eq!(b.child_pid(), None);
    assert!(matches!(say(&mut b, &v), Err(SynthError::ModelLost(_))));
}

/// Keeps the orphaned worker's stdin open just past the 3 s the test waits (then it exits by itself).
const FEEDER_S: u64 = 4;

#[test]
fn worker_exits_when_parent_dies() {
    // The outer sh starts the worker (stdin stays open on a pipe) and exits: the worker is reparented.
    let pidfile = std::env::temp_dir().join(format!("tm-orphan-{}", std::process::id()));
    let script = format!(
        "sleep {FEEDER_S} | sh -c 'echo $$ > {}; exec {} --worker --mock' >/dev/null 2>&1 &",
        pidfile.display(),
        common::EXE
    );
    assert!(
        std::process::Command::new("sh")
            .arg("-c")
            .arg(script)
            .status()
            .unwrap()
            .success()
    );
    let t = Instant::now();
    let pid = loop {
        if let Ok(p) = std::fs::read_to_string(&pidfile)
            .unwrap_or_default()
            .trim()
            .parse()
        {
            break p;
        }
        assert!(t.elapsed() < Duration::from_secs(3), "worker did not start");
        std::thread::sleep(Duration::from_millis(20));
    };
    std::thread::sleep(Duration::from_millis(CANCEL_MS)); // let exec happen
    let t = Instant::now();
    while alive(pid) && t.elapsed() < Duration::from_secs(3) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let dead = !alive(pid);
    if !dead {
        // SAFETY: the worker we started is still alive (the test is failing): stop it.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    }
    let _ = std::fs::remove_file(&pidfile);
    assert!(dead, "worker survived its parent");
}

#[test]
fn auto_language_is_sent_as_empty() {
    let mut b = mock();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    for (lang, want) in [("na", "lang="), ("lv", "lang=lv")] {
        let r = b.synth("__lang__", lang, &v, 16, 1.0, &CancellationToken::new());
        assert!(
            matches!(&r, Err(SynthError::Backend(m)) if m == want),
            "{r:?}"
        );
    }
}

#[test]
fn text_rules_switch_decides_whether_the_backend_applies_them() {
    let mut b = mock_with_rules();
    let v = voice(vec![], vec![0.0; REF_SAMPLES]);
    let len = |b: &mut tonic_metal::omnivoice::backend::OmniBackend| {
        b.synth("a@b", "en", &v, 16, 1.0, &CancellationToken::new())
            .unwrap()
            .len()
    };
    // The rules spell "@" out ("a at b"); the switch off leaves the text as is.
    assert_eq!(len(&mut b), "a at b".len() * SAMPLES_PER_CHAR);
    b.set_text_rules(false);
    assert_eq!(len(&mut b), "a@b".len() * SAMPLES_PER_CHAR);
    b.set_text_rules(true);
    assert_eq!(len(&mut b), "a at b".len() * SAMPLES_PER_CHAR);
}

#[test]
fn a_model_that_fails_to_load_reaches_the_caller_as_the_reason() {
    let args = vec!["/nonexistent/m.gguf".into(), "/nonexistent/c.gguf".into()];
    let err = tonic_metal::omnivoice::backend::OmniBackend::new(common::EXE.as_ref(), args)
        .err()
        .expect("the worker cannot load");
    let msg = err.to_string();
    assert!(
        msg.contains("failed to start") && !msg.contains("UnexpectedEof"),
        "{msg}"
    );
}

#[test]
fn a_nul_in_the_reference_text_does_not_break_the_voice() {
    let mut b = mock();
    let v: tonic_studio::engine::VoiceData =
        std::sync::Arc::new(tonic_studio::voices::ClonedVoice {
            ref_text: "a\0b".into(),
            codes: vec![],
            pcm: vec![0.0; REF_SAMPLES],
        });
    assert!(say(&mut b, &v).is_ok());
}
