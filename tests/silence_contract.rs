//! The contract of `SynthBackend::synth`: text with nothing pronounceable is short silence, never
//! an error, and a NUL byte in the text is no failure. Every backend that can run without
//! weights (OmniVoice and VoXtream mocks) is checked here; Supertonic's is in tonic-studio.
mod common;
use std::sync::Arc;

use common::{mock_with_rules, voice};
use tokio_util::sync::CancellationToken;
use tonic_metal::voxtream::backend::VoxBackend;
use tonic_metal::voxtream::python::{find_python, search_dirs};
use tonic_studio::engine::{SynthBackend, VoiceData};

const BRIDGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/voxtream/bridge.py");
const NOTHING_TO_SAY: [&str; 7] = ["—", "-", "§", "\"", "~", "", "\0"];
const MAX_SILENCE_S: f32 = 0.5;

fn backends() -> Vec<(&'static str, Box<dyn SynthBackend>, VoiceData)> {
    let python = find_python(&search_dirs()).expect("a Python >= 3.12 for the mock bridge");
    let vox = VoxBackend::with_program(&python, vec![BRIDGE.into(), "--mock".into()]).unwrap();
    vec![
        (
            "omnivoice",
            Box::new(mock_with_rules()),
            voice(vec![], vec![0.0; 100]),
        ),
        ("voxtream", Box::new(vox), Arc::new("lv-female".to_string())),
    ]
}

#[test]
fn nothing_pronounceable_is_short_silence_in_every_backend() {
    for (name, mut b, v) in backends() {
        for text in NOTHING_TO_SAY {
            let out = b
                .synth(text, "lv", &v, 1, 1.0, &CancellationToken::new())
                .unwrap_or_else(|e| panic!("{name} {text:?}: {e}"));
            let secs = out.len() as f32 / b.sample_rate() as f32;
            assert!(
                secs > 0.0 && secs <= MAX_SILENCE_S,
                "{name} {text:?}: {secs}"
            );
            assert!(out.iter().all(|&s| s == 0.0), "{name} {text:?}");
        }
    }
}

#[test]
fn a_nul_byte_in_the_text_is_not_an_error_in_any_backend() {
    for (name, mut b, v) in backends() {
        let r = b.synth("a\0b", "lv", &v, 1, 1.0, &CancellationToken::new());
        assert!(r.is_ok_and(|o| !o.is_empty()), "{name}");
    }
}
