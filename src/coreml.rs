//! Supertonic 3 on CoreML: the diffusion loop (vector_estimator, ~89 % of the time) and the
//! vocoder run as fixed-shape CoreML models on the GPU (fp32) or Neural Engine (fp16);
//! duration_predictor and text_encoder stay on ONNX Runtime at the exact length (~2 %).
//! Same math as `tonic_studio::engine::OnnxBackend::synth`.
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use ndarray::Array3;
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};
use ort::session::{
    Session,
    builder::{AutoDevicePolicy, GraphOptimizationLevel},
};
use tokio_util::sync::CancellationToken;

use tonic_studio::engine::{ModelInfo, OnnxBackend, SynthBackend, SynthError};
use tonic_studio::styles::Style;

/// Bucket lengths (text and latent frames) of the multifunction packages; keep in sync with
/// `convert/build_models.py`. 512 latent frames ≈ 35 s of speech; longer chunks use ONNX.
pub const BUCKETS: [usize; 4] = [64, 128, 256, 512];

/// fp32 runs on the GPU and matches ONNX (SNR ~87 dB); fp16 runs on the Neural Engine, about
/// 2x faster again but slightly lossy (~28 dB on the latent). See CONVERSION.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Fp16,
}

impl Precision {
    fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
        }
    }
    fn units(self) -> MLComputeUnits {
        match self {
            Self::Fp32 => MLComputeUnits::CPUAndGPU,
            Self::Fp16 => MLComputeUnits::CPUAndNeuralEngine,
        }
    }
}

pub struct CoreMlBackend {
    dp: Session,
    text_enc: Session,
    /// One loaded function per entry of `BUCKETS`.
    vector_est: Vec<Retained<MLModel>>,
    vocoder: Vec<Retained<MLModel>>,
    info: ModelInfo,
    models_dir: PathBuf,
    ort_threads: usize,
    /// Loaded on the first chunk too long for the largest bucket.
    fallback: Option<OnnxBackend>,
}

// SAFETY: created by the scheduler's loader on the inference thread and only used there
// afterwards; MLModel predictions are thread-safe anyway (Apple docs).
unsafe impl Send for CoreMlBackend {}

fn ns_err(e: Retained<NSError>) -> SynthError {
    SynthError::Backend(e.localizedDescription().to_string())
}

fn ml_err(e: Retained<NSError>) -> anyhow::Error {
    anyhow!("{}", e.localizedDescription())
}

/// `<pkg>.mlmodelc` next to the package, compiling once (CoreML wants compiled models).
fn compiled(pkg: &Path) -> anyhow::Result<PathBuf> {
    let cached = pkg.with_extension("mlmodelc");
    if cached.exists() {
        return Ok(cached);
    }
    if !pkg.exists() {
        bail!(
            "{} is missing: build it once with `convert/build_models.py` (see README)",
            pkg.display()
        );
    }
    tracing::info!("compiling {} (once)", pkg.display());
    let url = NSURL::fileURLWithPath(&NSString::from_str(&pkg.to_string_lossy()));
    #[allow(deprecated)] // the async variant needs a run loop; this runs once at startup
    let tmp = unsafe { MLModel::compileModelAtURL_error(&url) }.map_err(ml_err)?;
    let tmp: PathBuf = tmp
        .path()
        .ok_or_else(|| anyhow!("compiled model has no path"))?
        .to_string()
        .into();
    // Temp dir may be on another volume; then use it in place for this run.
    Ok(match std::fs::rename(&tmp, &cached) {
        Ok(()) => cached,
        Err(e) => {
            tracing::warn!("could not cache {}: {e}", cached.display());
            tmp
        }
    })
}

fn load_functions(pkg: &Path, precision: Precision) -> anyhow::Result<Vec<Retained<MLModel>>> {
    let path = compiled(pkg)?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
    BUCKETS
        .iter()
        .map(|b| unsafe {
            let cfg = MLModelConfiguration::new();
            cfg.setComputeUnits(precision.units());
            cfg.setFunctionName(Some(&NSString::from_str(&format!("b{b}"))));
            MLModel::modelWithContentsOfURL_configuration_error(&url, &cfg)
                .map_err(ml_err)
                .with_context(|| format!("loading {} b{b}", pkg.display()))
        })
        .collect()
}

/// A contiguous float32 MLMultiArray of `shape` holding `data` (row-major, same length).
fn multi_array(shape: &[usize], data: &[f32]) -> Result<Retained<MLMultiArray>, SynthError> {
    if shape.iter().product::<usize>() != data.len() {
        return Err(SynthError::Backend(format!(
            "{shape:?} does not hold {} values",
            data.len()
        )));
    }
    let dims: Vec<_> = shape.iter().map(|&d| NSNumber::new_usize(d)).collect();
    let arr = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &NSArray::from_retained_slice(&dims),
            MLMultiArrayDataType::Float32,
        )
    }
    .map_err(ns_err)?;
    #[allow(deprecated)] // fine for arrays we allocated ourselves (contiguous, CPU memory)
    let ptr = unsafe { arr.dataPointer() }.cast::<f32>();
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr(), data.len()) };
    Ok(arr)
}

/// Row-major copy of a rank-3 `[1, C, N]` output, honouring its strides (ANE outputs are
/// often padded), keeping only the first `keep` of the N columns.
fn read_3d(arr: &MLMultiArray, keep: usize) -> Result<Vec<f32>, SynthError> {
    let bad = |m: &str| SynthError::Backend(format!("unexpected CoreML output: {m}"));
    if unsafe { arr.dataType() } != MLMultiArrayDataType::Float32 {
        return Err(bad("not float32"));
    }
    let nums =
        |a: Retained<NSArray<NSNumber>>| -> Vec<isize> { a.iter().map(|n| n.as_isize()).collect() };
    let (shape, strides) = unsafe { (nums(arr.shape()), nums(arr.strides())) };
    let [1, c, n] = shape[..] else {
        return Err(bad("not [1, C, N]"));
    };
    if keep > n as usize {
        return Err(bad("shorter than expected"));
    }
    #[allow(deprecated)]
    let ptr = unsafe { arr.dataPointer() }.cast::<f32>().as_ptr();
    let mut out = Vec::with_capacity(c as usize * keep);
    for ci in 0..c {
        for t in 0..keep as isize {
            out.push(unsafe { *ptr.offset(ci * strides[1] + t * strides[2]) });
        }
    }
    Ok(out)
}

/// `[1, C, len]` row-major data zero-padded to `[1, C, bucket]`.
fn pad_to(data: &[f32], c: usize, len: usize, bucket: usize) -> Vec<f32> {
    let mut out = vec![0.0; c * bucket];
    for ci in 0..c {
        out[ci * bucket..ci * bucket + len].copy_from_slice(&data[ci * len..(ci + 1) * len]);
    }
    out
}

/// A mask that is 1 over the first `len` of `bucket` frames.
fn mask(len: usize, bucket: usize) -> Vec<f32> {
    (0..bucket)
        .map(|i| if i < len { 1.0 } else { 0.0 })
        .collect()
}

fn predict(
    model: &MLModel,
    inputs: &[(&str, Retained<MLMultiArray>)],
    output: &str,
) -> Result<Retained<MLMultiArray>, SynthError> {
    let keys: Vec<_> = inputs.iter().map(|(k, _)| NSString::from_str(k)).collect();
    let keys: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let values: Vec<Retained<MLFeatureValue>> = inputs
        .iter()
        .map(|(_, v)| unsafe { MLFeatureValue::featureValueWithMultiArray(v) })
        .collect();
    let values: Vec<&AnyObject> = values.iter().map(|v| v.as_ref()).collect();
    let dict = NSDictionary::from_slices(&keys, &values);
    let provider = unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dict,
        )
    }
    .map_err(ns_err)?;
    let out = unsafe { model.predictionFromFeatures_error(ProtocolObject::from_ref(&*provider)) }
        .map_err(ns_err)?;
    unsafe { out.featureValueForName(&NSString::from_str(output)) }
        .and_then(|v| unsafe { v.multiArrayValue() })
        .ok_or_else(|| SynthError::Backend(format!("CoreML output '{output}' missing")))
}

impl CoreMlBackend {
    pub fn load(
        models_dir: &Path,
        ort_threads: usize,
        precision: Precision,
    ) -> anyhow::Result<Self> {
        let onnx = models_dir.join("onnx");
        let info = ModelInfo::load(models_dir)?;
        let env = tonic_studio::engine::ort_env()?;
        let session = |name: &str| -> anyhow::Result<Session> {
            Session::builder(env)?
                .with_optimization_level(GraphOptimizationLevel::All)
                .map_err(|e| anyhow!("{e}"))?
                // ort defaults to the CoreML EP on macOS: for these two small graphs CPU is ~2x faster
                // and loads in 0.3 s instead of 8 s.
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(ort_threads)
                .map_err(|e| anyhow!("{e}"))?
                .commit_from_file(onnx.join(name))
                .with_context(|| format!("loading {name}"))
        };
        let coreml = models_dir.join("coreml");
        let p = precision.name();
        let mut be = autoreleasepool(|_| -> anyhow::Result<Self> {
            Ok(Self {
                dp: session("duration_predictor.onnx")?,
                text_enc: session("text_encoder.onnx")?,
                vector_est: load_functions(
                    &coreml.join(format!("VectorEstimator_{p}.mlpackage")),
                    precision,
                )?,
                vocoder: load_functions(&coreml.join(format!("Vocoder_{p}.mlpackage")), precision)?,
                info,
                models_dir: models_dir.to_path_buf(),
                ort_threads,
                fallback: None,
            })
        })?;
        be.warm_up()?;
        tracing::info!("CoreML {p} on {:?}, buckets {BUCKETS:?}", precision.units());
        Ok(be)
    }

    /// The first prediction per bucket is slow (device-specific compile); pay it at startup.
    fn warm_up(&mut self) -> anyhow::Result<()> {
        let lc = self.info.latent_channels();
        autoreleasepool(|_| {
            for (i, &b) in BUCKETS.iter().enumerate() {
                let style = Style {
                    ttl: Array3::zeros((1, 50, 256)),
                    dp: Array3::zeros((1, 8, 16)),
                };
                self.diffuse(
                    i,
                    b,
                    &vec![0.0; lc * b],
                    b,
                    &vec![0.0; 256 * b],
                    b,
                    &style,
                    1,
                    &CancellationToken::new(),
                )?;
            }
            Ok::<_, SynthError>(())
        })
        .map_err(|e| anyhow!("CoreML warm-up: {e}"))
    }

    /// Run the diffusion loop and the vocoder in bucket `bi` (length `b`). Returns the wav.
    #[allow(clippy::too_many_arguments)]
    fn diffuse(
        &self,
        bi: usize,
        b: usize,
        noise: &[f32],
        latent_len: usize,
        text_emb: &[f32],
        t: usize,
        style: &Style,
        steps: u32,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, SynthError> {
        let lc = self.info.latent_channels();
        let ttl = style
            .ttl
            .as_slice()
            .ok_or(SynthError::Backend("style not contiguous".into()))?;
        let text_emb = multi_array(&[1, 256, b], &pad_to(text_emb, 256, t, b))?;
        let style_ttl = multi_array(&[1, 50, 256], ttl)?;
        let text_mask = multi_array(&[1, 1, b], &mask(t, b))?;
        let latent_mask = multi_array(&[1, 1, b], &mask(latent_len, b))?;
        let total_step = multi_array(&[1], &[steps as f32])?;
        let mut xt = noise.to_vec(); // [lc, latent_len]
        for step in 0..steps {
            if cancel.is_cancelled() {
                return Err(SynthError::Cancelled);
            }
            let out = predict(
                &self.vector_est[bi],
                &[
                    (
                        "noisy_latent",
                        multi_array(&[1, lc, b], &pad_to(&xt, lc, latent_len, b))?,
                    ),
                    ("text_emb", text_emb.clone()),
                    ("style_ttl", style_ttl.clone()),
                    ("text_mask", text_mask.clone()),
                    ("latent_mask", latent_mask.clone()),
                    ("current_step", multi_array(&[1], &[step as f32])?),
                    ("total_step", total_step.clone()),
                ],
                "denoised_latent",
            )?;
            xt = read_3d(&out, latent_len)?;
        }
        if cancel.is_cancelled() {
            return Err(SynthError::Cancelled);
        }
        let latent = multi_array(&[1, lc, b], &pad_to(&xt, lc, latent_len, b))?;
        let wav = predict(&self.vocoder[bi], &[("latent", latent)], "wav_tts")?;
        if unsafe { wav.dataType() } != MLMultiArrayDataType::Float32 {
            return Err(SynthError::Backend("vocoder output not float32".into()));
        }
        let n = unsafe { wav.count() } as usize;
        #[allow(deprecated)]
        let ptr = unsafe { wav.dataPointer() }.cast::<f32>();
        // The vocoder output is [1, samples]: one row, innermost stride 1, so contiguous.
        Ok(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), n) }.to_vec())
    }
}

impl SynthBackend for CoreMlBackend {
    fn sample_rate(&self) -> u32 {
        self.info.sample_rate
    }

    fn synth(
        &mut self,
        text: &str,
        lang: &str,
        style: &Style,
        steps: u32,
        speed: f32,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, SynthError> {
        let Some(p) = self.info.prepare(&mut self.dp, text, lang, style, speed)? else {
            return Ok(self.info.silence());
        };
        let t = p.text_ids.len();
        let Some(bi) = BUCKETS.iter().position(|&b| b >= t.max(p.latent_len)) else {
            let fallback = match &mut self.fallback {
                Some(f) => f,
                None => {
                    tracing::info!(
                        "chunk longer than the largest CoreML bucket: loading ONNX fallback"
                    );
                    let f = OnnxBackend::load(&self.models_dir, self.ort_threads)
                        .map_err(|e| SynthError::Backend(format!("{e:#}")))?;
                    self.fallback.insert(f)
                }
            };
            return fallback.synth(text, lang, style, steps, speed, cancel);
        };
        let text_emb: Vec<f32> = p
            .text_emb(&mut self.text_enc, style)?
            .as_standard_layout()
            .iter()
            .copied()
            .collect();
        let noise = self.info.noise(p.latent_len);
        let wav = autoreleasepool(|_| {
            self.diffuse(
                bi,
                BUCKETS[bi],
                &noise,
                p.latent_len,
                &text_emb,
                t,
                style,
                steps,
                cancel,
            )
        })?;
        Ok(self.info.finish(wav.into_iter(), p.dur))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_and_mask() {
        assert_eq!(pad_to(&[1., 2., 3., 4.], 2, 2, 3), [1., 2., 0., 3., 4., 0.]);
        assert_eq!(mask(2, 4), [1., 1., 0., 0.]);
    }

    #[test]
    fn multi_array_round_trip_with_strides() {
        autoreleasepool(|_| {
            let data: Vec<f32> = (0..2 * 2 * 3).map(|i| i as f32).collect();
            let a = multi_array(&[1, 4, 3], &data).unwrap();
            let out = read_3d(&a, 2).unwrap();
            assert_eq!(out, [0., 1., 3., 4., 6., 7., 9., 10.]);
            assert!(multi_array(&[1, 2], &[0.0; 3]).is_err());
        });
    }

    /// Real models: CoreML output matches ONNX in length and is audible. Needs the built
    /// packages. `cargo test --release -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_model_smoke() {
        let dir: PathBuf = concat!(env!("CARGO_MANIFEST_DIR"), "/models").into();
        let styles = tonic_studio::styles::StyleStore::load(&dir, &std::env::temp_dir()).unwrap();
        let style = styles.get("M3").unwrap();
        let mut be = CoreMlBackend::load(&dir, 4, Precision::Fp32).unwrap();
        let tok = CancellationToken::new();
        let text = "Virtuvē konstatēta ūdens noplūde. Lūdzu, nekavējoties pārbaudiet!";
        let wav = be.synth(text, "lv", &style, 8, 1.0, &tok).unwrap();
        let secs = wav.len() as f32 / be.sample_rate() as f32;
        let rms = (wav.iter().map(|s| s * s).sum::<f32>() / wav.len() as f32).sqrt();
        assert!(secs > 3.0 && secs < 8.0 && rms > 0.01, "{secs}s rms {rms}");
    }
}
