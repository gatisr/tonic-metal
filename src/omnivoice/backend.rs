//! `OmniBackend`: a tonic-studio `SynthBackend` that talks to a `--worker` child process.
use std::ffi::OsString;
use std::path::Path;

use tokio_util::sync::CancellationToken;
use tonic_studio::engine::{SynthBackend, SynthError, VoiceData};
use tonic_studio::voices::cloned_of;

use super::proto::{self, Op, Request};
use super::spec::AUTO_LANG;
use super::worker::SAMPLE_RATE;
use crate::speakable::{silence, speakable};
use crate::worker_proc::Proc;

pub struct OmniBackend {
    proc: Proc,
    /// The text-rules switch (see `SynthBackend::set_text_rules`).
    rules: bool,
}

impl OmniBackend {
    /// `exe` is this program's binary; `args` follow `--worker` (`--mock`, or the two model paths).
    pub fn new(exe: &Path, mut args: Vec<OsString>) -> anyhow::Result<Self> {
        args.insert(0, "--worker".into());
        Ok(Self {
            proc: Proc::new("omnivoice", exe, args)?,
            rules: true,
        })
    }
}

impl SynthBackend for OmniBackend {
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn synth(
        &mut self,
        text: &str,
        lang: &str,
        voice: &VoiceData,
        steps: u32,
        _speed: f32,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, SynthError> {
        let v = cloned_of(voice)?;
        let text = tonic_studio::text_rules::apply(self.rules, text, lang);
        let Some(text) = speakable(&text) else {
            return Ok(silence(SAMPLE_RATE));
        };
        let payload = if v.codes.is_empty() {
            proto::f32s_to_bytes(&v.pcm)
        } else {
            v.codes.clone()
        };
        let req = Request {
            op: Op::Synth,
            text,
            lang: if lang == AUTO_LANG {
                String::new()
            } else {
                lang.to_string()
            },
            steps: steps as i32,
            // A NUL cannot cross the C string boundary; stored voices may hold one.
            ref_text: v.ref_text.replace('\0', " "),
            codes_len: if v.codes.is_empty() { 0 } else { payload.len() },
            voice: String::new(),
            payload_len: payload.len(),
        };
        self.proc
            .request(&req, &payload, cancel)
            .map(|b| proto::bytes_to_f32s(&b))
    }

    fn set_text_rules(&mut self, on: bool) {
        self.rules = on;
    }

    fn clone_voice(&mut self, pcm: &[f32]) -> Result<Vec<u8>, SynthError> {
        let payload = proto::f32s_to_bytes(pcm);
        let req = Request {
            op: Op::Encode,
            text: String::new(),
            lang: String::new(),
            steps: 0,
            ref_text: String::new(),
            codes_len: 0,
            voice: String::new(),
            payload_len: payload.len(),
        };
        self.proc.request(&req, &payload, &CancellationToken::new())
    }

    fn child_pid(&self) -> Option<u32> {
        self.proc.child_pid()
    }
}
