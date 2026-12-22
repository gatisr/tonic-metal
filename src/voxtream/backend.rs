//! `VoxBackend`: a tonic-studio `SynthBackend` that talks to the Python bridge process.
use std::ffi::OsString;
use std::path::Path;
use std::sync::Arc;

use tokio_util::sync::CancellationToken;
use tonic_studio::chunker::split_for_tts;
use tonic_studio::engine::{SynthBackend, SynthError, VoiceData};
use tonic_studio::voices::cloned_of;

use super::clone_env::{CANCELLED, Cloner};
use super::download::SAMPLE_RATE;
use super::profile::{MAX_PROFILE_BYTES, validate_profile};
use super::python::venv_python;
use crate::omnivoice::proto::{self, Op, Request};
use crate::speakable::{silence, speakable};
use crate::worker_proc::Proc;

pub struct VoxBackend {
    proc: Proc,
    rules: bool,
    cloner: Option<Cloner>,
    /// The profile made from the audio of the last voice without one (see `remade_profile`).
    remade: Option<(VoiceData, Vec<u8>)>,
}

/// Who says the text: a built-in voice by name, or a stored profile (safetensors bytes).
#[derive(Clone, Copy)]
enum Voice<'a> {
    Name(&'a str),
    Profile(&'a [u8]),
}

/// Shorter clips give a poor voice (the exporter itself uses at most the first 20 s, after
/// loudness normalisation).
pub const MIN_REF_SECONDS: usize = 3;
/// The model's prompt limit: the exporter uses the first this many seconds.
pub const MAX_REF_SECONDS: usize = 20;

impl VoxBackend {
    /// Starts `venv/bin/python bridge.py <model_dir>` from a prepared `dir`.
    pub fn new(dir: &Path) -> anyhow::Result<Self> {
        // -I: no user site, no PYTHONPATH, no script-dir imports.
        let args = vec!["-I".into(), dir.join("bridge.py").into(), dir.into()];
        let mut b = Self::with_program(&venv_python(&dir.join("venv")), args)?;
        b.cloner = Some(Cloner::Real(dir.to_path_buf()));
        Ok(b)
    }

    /// Any interpreter and arguments (tests run the bridge with `--mock`).
    pub fn with_program(program: &Path, args: Vec<OsString>) -> anyhow::Result<Self> {
        Ok(Self {
            proc: Proc::new("voxtream", program, args)?,
            rules: true,
            cloner: None,
            remade: None,
        })
    }

    /// Replaces how profiles are made (tests use the mock exporter).
    pub fn with_cloner(mut self, cloner: Cloner) -> Self {
        self.cloner = Some(cloner);
        self
    }
}

/// A piece this long is far below the limit even for slow, expanded text.
const MAX_PIECE_CHARS: usize = 150;
/// Below this the model's limit is not about length: the error is reported as it is.
const MIN_PIECE_CHARS: usize = 20;

/// What the bridge says when the 20 s generation limit is hit.
const LIMIT_ERROR: &str = "exceeded the short-generation limit";

impl VoxBackend {
    fn request(
        &mut self,
        text: &str,
        lang: &str,
        voice: Voice,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, SynthError> {
        let (name, payload) = match voice {
            Voice::Name(n) => (n, &[][..]),
            Voice::Profile(p) => ("", p),
        };
        let req = Request {
            op: Op::Synth,
            text: text.to_string(),
            lang: lang.to_string(),
            steps: 0,
            ref_text: String::new(),
            codes_len: payload.len(),
            voice: name.to_string(),
            payload_len: payload.len(),
        };
        let bytes = self.proc.request(&req, payload, cancel)?;
        Ok(proto::bytes_to_f32s(&bytes))
    }

    /// One piece; if the model's limit still stops it, its halves are said one by one.
    fn say(
        &mut self,
        piece: &str,
        lang: &str,
        voice: Voice,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, SynthError> {
        let chars = piece.chars().count();
        match self.request(piece, lang, voice, cancel) {
            Err(SynthError::Backend(m)) if m.contains(LIMIT_ERROR) && chars > MIN_PIECE_CHARS => {
                let mut pcm = vec![];
                for half in split_for_tts(piece, lang, chars / 2) {
                    pcm.extend(self.say(&half, lang, voice, cancel)?);
                }
                Ok(pcm)
            }
            r => r,
        }
    }
}

impl VoxBackend {
    /// A stored voice without a profile (stale after an engine change) is made again from its
    /// audio, once per voice (kept for the next chunks); the store persists the re-code itself.
    fn remade_profile(
        &mut self,
        v: &VoiceData,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<u8>>, SynthError> {
        if let Some((k, profile)) = &self.remade
            && Arc::ptr_eq(k, v)
        {
            return Ok(Some(profile.clone()));
        }
        let Ok(c) = cloned_of(v) else { return Ok(None) };
        if !c.codes.is_empty() || c.pcm.is_empty() {
            return Ok(None);
        }
        let profile = self.make_profile(&c.pcm, cancel)?;
        self.remade = Some((v.clone(), profile.clone()));
        Ok(Some(profile))
    }

    fn make_profile(&self, pcm: &[f32], cancel: &CancellationToken) -> Result<Vec<u8>, SynthError> {
        let cloner = self.cloner.as_ref().ok_or(SynthError::Unsupported)?;
        if pcm.len() < MIN_REF_SECONDS * SAMPLE_RATE as usize {
            return Err(SynthError::InvalidInput(format!(
                "the reference audio must be at least {MIN_REF_SECONDS} s"
            )));
        }
        profile_of(cloner, pcm, cancel).map_err(|e| match e.to_string() == CANCELLED {
            true => SynthError::Cancelled,
            false => SynthError::Backend(format!("{e:#}")),
        })
    }
}

fn voice_of(v: &VoiceData) -> Result<Voice<'_>, SynthError> {
    if let Some(name) = v.downcast_ref::<String>() {
        return Ok(Voice::Name(name));
    }
    let cloned = cloned_of(v)?;
    if cloned.codes.is_empty() {
        return Err(SynthError::Backend("voice profile missing".into()));
    }
    Ok(Voice::Profile(&cloned.codes))
}

/// Sentence-aware pieces the model can say in one go; blank text is one (silent) piece.
fn pieces(text: &str, lang: &str) -> Vec<String> {
    let mut p = split_for_tts(text, lang, MAX_PIECE_CHARS);
    if p.is_empty() {
        p.push(String::new());
    }
    p
}

impl SynthBackend for VoxBackend {
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn synth(
        &mut self,
        text: &str,
        lang: &str,
        voice: &VoiceData,
        _steps: u32,
        _speed: f32,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, SynthError> {
        let text = tonic_studio::text_rules::apply(self.rules, text, lang);
        let Some(text) = speakable(&text) else {
            return Ok(silence(SAMPLE_RATE));
        };
        let remade = self.remade_profile(voice, cancel)?;
        let voice = match &remade {
            Some(profile) => Voice::Profile(profile),
            None => voice_of(voice)?,
        };
        let mut pcm = vec![];
        for piece in pieces(&text, lang) {
            pcm.extend(self.say(&piece, lang, voice, cancel)?);
        }
        Ok(pcm)
    }

    fn set_text_rules(&mut self, on: bool) {
        self.rules = on;
    }

    /// The profile (safetensors bytes) of a 3 s+ 24 kHz mono clip; the first call on a fresh
    /// install builds the clone environment, which takes minutes.
    fn clone_voice(&mut self, pcm: &[f32]) -> Result<Vec<u8>, SynthError> {
        self.make_profile(pcm, &CancellationToken::new())
    }

    fn child_pid(&self) -> Option<u32> {
        self.proc.child_pid()
    }
}

/// WAV in a private temp dir -> exporter -> validated profile bytes.
fn profile_of(cloner: &Cloner, pcm: &[f32], cancel: &CancellationToken) -> anyhow::Result<Vec<u8>> {
    let dir = tempfile::tempdir()?;
    let (wav, out) = (
        dir.path().join("ref.wav"),
        dir.path().join("profile.safetensors"),
    );
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(&wav, spec)?;
    pcm.iter().try_for_each(|s| w.write_sample(*s))?;
    w.finalize()?;
    cloner.export(&wav, &out, cancel)?;
    let size = std::fs::metadata(&out)?.len();
    anyhow::ensure!(size <= MAX_PROFILE_BYTES as u64, "profile is too large");
    let bytes = std::fs::read(&out)?;
    validate_profile(&bytes).map_err(anyhow::Error::msg)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests;
