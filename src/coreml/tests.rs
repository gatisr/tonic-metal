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
    let style: VoiceData = styles.get("M3").unwrap();
    let mut be = CoreMlBackend::load(&dir, 4, Precision::Fp32).unwrap();
    let tok = CancellationToken::new();
    let text = "Virtuvē konstatēta ūdens noplūde. Lūdzu, nekavējoties pārbaudiet!";
    let wav = be.synth(text, "lv", &style, 8, 1.0, &tok).unwrap();
    let secs = wav.len() as f32 / be.sample_rate() as f32;
    let rms = (wav.iter().map(|s| s * s).sum::<f32>() / wav.len() as f32).sqrt();
    assert!(secs > 3.0 && secs < 8.0 && rms > 0.01, "{secs}s rms {rms}");
}

/// Real models: the text-rules switch reaches CoreML and the lazily loaded ONNX fallback.
/// Needs `models/` (not present in every checkout): `cargo test --release -- --ignored`
#[test]
#[ignore]
fn real_model_text_rules_switch_reaches_the_fallback() {
    // Short, and long enough to reach the fallback without exceeding the dp sequence limit.
    const LONG_REPEATS: usize = 140;
    const TEXT: &str = "a@b";
    let dir: PathBuf = concat!(env!("CARGO_MANIFEST_DIR"), "/models").into();
    let styles = tonic_studio::styles::StyleStore::load(&dir, &std::env::temp_dir()).unwrap();
    let style: VoiceData = styles.get("M3").unwrap();
    let mut be = CoreMlBackend::load(&dir, 4, Precision::Fp32).unwrap();
    let tok = CancellationToken::new();
    let len = |be: &mut CoreMlBackend, text: &str| {
        be.synth(text, "en", &style, 8, 1.0, &tok).unwrap().len()
    };
    be.set_text_rules(true);
    let on = len(&mut be, TEXT);
    be.set_text_rules(false);
    let off = len(&mut be, TEXT);
    assert_ne!(on, off, "the switch must change what is said");
    // Long text goes through the ONNX fallback, which is created with the switch's current value.
    let long = format!("{TEXT} ").repeat(LONG_REPEATS);
    let off_long = len(&mut be, &long);
    assert!(
        be.fallback.is_some(),
        "the long chunk should load the fallback"
    );
    be.set_text_rules(true);
    let on_long = len(&mut be, &long);
    assert_ne!(on_long, off_long, "the flag reaches the running fallback");
}
