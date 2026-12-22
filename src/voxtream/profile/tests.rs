use super::*;
use serde_json::json;

const FRAMES: usize = 2;

/// A valid profile with `edit` applied to its header before it is written.
fn make(edit: impl Fn(&mut Value), codes: &[i32], speaker: &[f32]) -> Vec<u8> {
    let c: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s: Vec<u8> = speaker.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut h = json!({
        "__metadata__": {"schema_version": "1", "model_sha256": MODEL_SHA256, "mimi_sha256": MIMI_SHA256},
        "mimi_codes": {"dtype": "I32", "shape": [1, 32, FRAMES], "data_offsets": [0, c.len()]},
        "speaker_embedding": {"dtype": "F32", "shape": [1, 192], "data_offsets": [c.len(), c.len() + s.len()]},
    });
    edit(&mut h);
    let raw = serde_json::to_vec(&h).unwrap();
    [&(raw.len() as u64).to_le_bytes()[..], &raw, &c, &s].concat()
}

fn good(edit: impl Fn(&mut Value)) -> Vec<u8> {
    let unit = vec![(192f32).powf(-0.5); 192];
    make(edit, &vec![7; 32 * FRAMES], &unit)
}

#[test]
fn a_valid_profile_passes() {
    validate_profile(&good(|_| {})).unwrap();
}

#[test]
fn the_python_mock_profile_passes() {
    let py = super::super::python::find_python(&super::super::python::search_dirs()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("p.safetensors");
    let r = std::process::Command::new(py)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/voxtream/clone.py"
        ))
        .args(["--mock", "in.wav"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&r.stdout).contains("\"ok\": true"));
    validate_profile(&std::fs::read(out).unwrap()).unwrap();
}

#[test]
fn wrong_hashes_shapes_ranges_and_norms_are_refused() {
    let bad = |edit: &dyn Fn(&mut Value)| validate_profile(&good(edit)).unwrap_err();
    assert!(bad(&|h| h["__metadata__"]["mimi_sha256"] = json!("0")).contains("checkpoints"));
    assert!(bad(&|h| h["__metadata__"]["schema_version"] = json!("2")).contains("checkpoints"));
    assert!(bad(&|h| h["mimi_codes"]["shape"] = json!([1, 31, 2])).contains("shape"));
    assert!(bad(&|h| h["mimi_codes"]["shape"] = json!([1, 32, 251])).contains("shape"));
    assert!(bad(&|h| h["mimi_codes"]["dtype"] = json!("I64")).contains("dtype"));
    assert!(bad(&|h| h["mimi_codes"]["data_offsets"] = json!([99999, 100255])).contains("range"));
    assert!(bad(&|h| h["extra"] = json!({})).contains("must hold"));
    let unit = vec![(192f32).powf(-0.5); 192];
    let mut codes = vec![7; 32 * FRAMES];
    codes[3] = 2048;
    assert!(
        validate_profile(&make(|_| {}, &codes, &unit))
            .unwrap_err()
            .contains("range")
    );
    assert!(
        validate_profile(&make(|_| {}, &vec![7; 32 * FRAMES], &vec![1.0; 192]))
            .unwrap_err()
            .contains("unit")
    );
}

#[test]
fn garbage_and_oversize_are_refused() {
    assert!(validate_profile(b"").is_err());
    assert!(validate_profile(&[255; 64]).is_err());
    assert!(validate_profile(&vec![0; MAX_PROFILE_BYTES + 1]).is_err());
}

#[test]
fn a_dim_that_is_not_a_whole_number_or_overlapping_tensors_are_refused() {
    let bad = |edit: &dyn Fn(&mut Value)| validate_profile(&good(edit)).unwrap_err();
    assert!(bad(&|h| h["mimi_codes"]["shape"] = json!([1, 32, "x", 2])).contains("shape"));
    assert!(bad(&|h| h["speaker_embedding"]["shape"] = json!([1, 192, 1.5])).contains("shape"));
    let both_at_start = |h: &mut Value| h["speaker_embedding"]["data_offsets"] = json!([0, 768]);
    assert!(bad(&both_at_start).contains("overlap"));
}
