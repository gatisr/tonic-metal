//! The engines this app serves: Supertonic on CoreML (the default), OmniVoice and VoXtream.
use tonic_metal::omnivoice::spec::omnivoice_spec;
use tonic_metal::voxtream::spec::voxtream_spec;
use tonic_studio::engine_spec::{EngineSpec, supertonic_spec};

use crate::coreml::{CoreMlBackend, Precision};

/// Supertonic first: it stays the default engine (`/v1/health`, clients that name no voice).
pub fn engines() -> Vec<EngineSpec> {
    vec![
        supertonic_coreml_spec(precision()),
        omnivoice_spec(),
        voxtream_spec(),
    ]
}

/// `COREML_PRECISION`: `fp32` (default) or `fp16`.
fn precision() -> Precision {
    match std::env::var("COREML_PRECISION").as_deref() {
        Ok("fp16") => Precision::Fp16,
        Ok("fp32") | Err(_) => Precision::Fp32,
        Ok(v) => {
            tracing::warn!("COREML_PRECISION={v:?} is not fp32 or fp16, using fp32");
            Precision::Fp32
        }
    }
}

fn supertonic_coreml_spec(precision: Precision) -> EngineSpec {
    EngineSpec {
        load: Box::new(move |cfg| {
            Ok(Box::new(CoreMlBackend::load(
                &cfg.models_dir,
                cfg.ort_threads,
                precision,
            )?))
        }),
        installed: Some(Box::new(|cfg| {
            tonic_studio::download::model_files()
                .iter()
                .all(|f| cfg.models_dir.join(f).is_file())
        })),
        // Not removable: only the menu bar app downloads its CoreML packages.
        files: None,
        ..supertonic_spec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_pass_the_studio_checks_and_supertonic_is_first() {
        let specs = engines();
        tonic_studio::engines::check_specs(&specs).unwrap();
        assert_eq!(specs[0].name, supertonic_spec().name);
    }

    fn cfg(dir: &std::path::Path) -> tonic_studio::config::Config {
        tonic_studio::config::Config {
            models_dir: dir.to_path_buf(),
            ..tonic_studio::config::Config::from_env()
        }
    }

    #[test]
    fn every_engine_lists_its_files_inside_the_models_dir_and_reports_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let c = cfg(tmp.path());
        let names = ["OmniVoice", "VoXtream"];
        for (spec, display) in engines().iter().skip(1).zip(names) {
            assert_eq!(spec.display, display);
            let files = (spec.files.as_ref().expect("removable"))(&c);
            assert!(!files.is_empty());
            assert!(files.iter().all(|p| p.starts_with(tmp.path())), "{files:?}");
            assert!(!spec.is_installed(&c), "{} on an empty dir", spec.name);
        }
    }

    #[test]
    fn supertonic_is_managed_by_the_app_so_it_cannot_be_removed() {
        let spec = &engines()[0];
        assert_eq!(spec.display, "Supertonic");
        assert!(spec.files.is_none());
    }

    #[test]
    fn supertonic_is_installed_once_all_its_model_files_are_there() {
        let tmp = tempfile::tempdir().unwrap();
        let c = cfg(tmp.path());
        let spec = &engines()[0];
        let all = tonic_studio::download::model_files();
        for f in &all {
            let p = tmp.path().join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "x").unwrap();
        }
        assert!(spec.is_installed(&c));
        std::fs::remove_file(tmp.path().join(&all[0])).unwrap();
        assert!(!spec.is_installed(&c));
    }
}
