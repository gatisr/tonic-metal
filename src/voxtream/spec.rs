//! What the VoXtream engine tells the server about itself.
use tonic_studio::engine_spec::{EngineSpec, ModelMode, StepRange, VoiceKind};

use super::backend::{MAX_REF_SECONDS, MIN_REF_SECONDS, VoxBackend};
use super::download::{
    SAMPLE_RATE, SPECIALIST_LANGUAGES, VOICE_LANGUAGES, ensure_ready, installed,
};
use super::languages::language_name;

/// The engine name (`/api/engines`, per-engine settings).
pub const NAME: &str = "voxtream";
/// The model has no step count: the range is a single value.
const STEPS: StepRange = StepRange {
    default: 1,
    min: 1,
    max: 1,
};
/// Studio's chunks; the backend cuts them further to stay within the model's 20 s per call.
const CHUNK_CHARS: std::ops::RangeInclusive<usize> = 20..=200;
const IDLE_MINUTES: u32 = 3;
const GENDERS: [&str; 2] = ["female", "male"];
/// Weights, venv and bridge live in this subdirectory of the models dir.
pub const MODELS_SUBDIR: &str = "voxtream";

/// `<lang>-female` / `<lang>-male` for every language of the model (any voice speaks any language).
pub fn voice_names() -> Vec<String> {
    VOICE_LANGUAGES
        .iter()
        .flat_map(|l| GENDERS.iter().map(move |g| format!("{l}-{g}")))
        .collect()
}

/// `lv-female` -> `Latvian \u{b7} female` (the voice name itself when it does not parse).
fn voice_label(voice: &str) -> String {
    let named = voice.split_once('-').and_then(|(l, g)| {
        let known = GENDERS.contains(&g) && VOICE_LANGUAGES.contains(&l);
        known.then(|| format!("{} \u{b7} {g}", language_name(l)))
    });
    named.unwrap_or_else(|| voice.to_string())
}

pub fn voxtream_spec() -> EngineSpec {
    EngineSpec {
        name: NAME,
        display: "VoXtream",
        sample_rate: SAMPLE_RATE,
        languages: VOICE_LANGUAGES
            .iter()
            .filter(|l| !SPECIALIST_LANGUAGES.contains(l))
            .map(|l| (l.to_string(), language_name(l).to_string()))
            .collect(),
        steps: STEPS,
        supports_speed: false,
        chunk_chars: CHUNK_CHARS,
        builtin_rules: true,
        rules_optional: true,
        voices: VoiceKind::Builtin,
        clones: true,
        clone_needs_text: false,
        clone_secs: (MIN_REF_SECONDS, MAX_REF_SECONDS),
        fixed_voices: voice_names(),
        default_mode: ModelMode::Idle(IDLE_MINUTES),
        prepare: Box::new(|cfg, progress| {
            ensure_ready(&cfg.models_dir.join(MODELS_SUBDIR), progress)
        }),
        load: Box::new(|cfg| {
            Ok(Box::new(VoxBackend::new(
                &cfg.models_dir.join(MODELS_SUBDIR),
            )?))
        }),
        installed: Some(Box::new(|cfg| {
            installed(&cfg.models_dir.join(MODELS_SUBDIR))
        })),
        // Weights, voices, both venvs, the clone cache and the bridge files: all inside this dir.
        // (The espeak link lives in ~/Library/Caches, outside MODELS_DIR: not ours to delete here.)
        files: Some(Box::new(|cfg| vec![cfg.models_dir.join(MODELS_SUBDIR)])),
        fixed_voice_label: Some(Box::new(voice_label)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxtream::download::FILES;

    #[test]
    fn labels_use_the_studios_language_names() {
        let spec = voxtream_spec();
        assert_eq!(spec.voice_label("lv-female"), "Latvian \u{b7} female");
        assert_eq!(spec.voice_label("en-male"), "English \u{b7} male");
        assert_eq!(spec.voice_label("zz-female"), "zz-female");
        assert_eq!(spec.voice_label("lv-other"), "lv-other");
        assert!(spec.languages.contains(&("lv".into(), "Latvian".into())));
    }

    #[test]
    fn installed_when_the_weights_are_there_and_files_are_the_whole_subdir() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tonic_studio::config::Config {
            models_dir: tmp.path().to_path_buf(),
            ..tonic_studio::config::Config::from_env()
        };
        let spec = voxtream_spec();
        let dir = tmp.path().join(MODELS_SUBDIR);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!spec.is_installed(&cfg));
        for (name, size) in FILES {
            std::fs::File::create(dir.join(name))
                .unwrap()
                .set_len(size)
                .unwrap();
        }
        assert!(spec.is_installed(&cfg));
        assert_eq!((spec.files.unwrap())(&cfg), vec![dir]);
    }
}
