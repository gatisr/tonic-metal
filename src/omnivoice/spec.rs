//! What the OmniVoice engine tells the server about itself.
use std::ffi::OsString;

use tonic_studio::engine_spec::{EngineSpec, ModelMode, StepRange, VoiceKind};

use super::download::{ensure_models, installed, model_paths};
use super::worker::SAMPLE_RATE;
use super::{backend::OmniBackend, ffi};

const STEPS: StepRange = StepRange {
    default: 16,
    min: 8,
    max: 32,
};
/// About 15 s of speech.
const CHUNK_CHARS: std::ops::RangeInclusive<usize> = 20..=250;
/// Weights live in this subdirectory of the models dir.
const MODELS_SUBDIR: &str = "omnivoice";
const IDLE_MINUTES: u32 = 3;
/// The engine name (`/api/engines`, per-engine settings).
pub const NAME: &str = "omnivoice";
/// The language code the server uses for "let the model detect it".
pub const AUTO_LANG: &str = "na";
const AUTO: (&str, &str) = (AUTO_LANG, "auto");

pub fn omnivoice_spec() -> EngineSpec {
    let mut languages = vec![(AUTO.0.to_string(), AUTO.1.to_string())];
    languages.extend(ffi::languages());
    EngineSpec {
        name: NAME,
        display: "OmniVoice",
        sample_rate: SAMPLE_RATE,
        languages,
        steps: STEPS,
        supports_speed: false,
        chunk_chars: CHUNK_CHARS,
        builtin_rules: true,
        rules_optional: true,
        voices: VoiceKind::Cloned,
        clones: true,
        clone_needs_text: true,
        clone_secs: tonic_studio::engine_spec::DEFAULT_CLONE_SECS,
        fixed_voices: Vec::new(),
        default_mode: ModelMode::Idle(IDLE_MINUTES),
        prepare: Box::new(|cfg, progress| {
            ensure_models(&cfg.models_dir.join(MODELS_SUBDIR), progress)
        }),
        load: Box::new(|cfg| {
            let (model, codec) = model_paths(&cfg.models_dir.join(MODELS_SUBDIR));
            let args = [model, codec].map(OsString::from).to_vec();
            Ok(Box::new(OmniBackend::new(&std::env::current_exe()?, args)?))
        }),
        installed: Some(Box::new(|cfg| {
            installed(&cfg.models_dir.join(MODELS_SUBDIR))
        })),
        files: Some(Box::new(|cfg| vec![cfg.models_dir.join(MODELS_SUBDIR)])),
        fixed_voice_label: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::omnivoice::download::FILES;

    #[test]
    fn installed_needs_both_files_in_full_size() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tonic_studio::config::Config {
            models_dir: tmp.path().to_path_buf(),
            ..tonic_studio::config::Config::from_env()
        };
        let spec = omnivoice_spec();
        let dir = tmp.path().join(MODELS_SUBDIR);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!spec.is_installed(&cfg));
        for (name, size) in FILES {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            f.set_len(size - 1).unwrap();
        }
        assert!(!spec.is_installed(&cfg), "short files");
        for (name, size) in FILES {
            std::fs::File::options()
                .write(true)
                .open(dir.join(name))
                .unwrap()
                .set_len(size)
                .unwrap();
        }
        assert!(spec.is_installed(&cfg));
        assert_eq!((spec.files.unwrap())(&cfg), vec![dir]);
    }
}
