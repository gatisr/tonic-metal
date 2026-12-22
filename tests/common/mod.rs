#![allow(dead_code)]
use std::sync::Arc;

use tonic_metal::omnivoice::backend::OmniBackend;
use tonic_studio::engine::{SynthBackend, VoiceData};
use tonic_studio::voices::ClonedVoice;

pub const EXE: &str = env!("CARGO_BIN_EXE_tonic-metal");

/// A mock worker backend with the default text rules (on).
pub fn mock_with_rules() -> OmniBackend {
    OmniBackend::new(EXE.as_ref(), vec!["--mock".into()]).unwrap()
}

/// Rules off: the mock's magic texts (`__die__`...) must reach the worker unchanged.
pub fn mock() -> OmniBackend {
    let mut b = mock_with_rules();
    b.set_text_rules(false);
    b
}

pub fn voice(codes: Vec<u8>, pcm: Vec<f32>) -> VoiceData {
    Arc::new(ClonedVoice {
        ref_text: "ref".into(),
        codes,
        pcm,
    })
}

pub fn alive(pid: u32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}
