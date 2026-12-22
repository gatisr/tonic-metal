//! A voice profile (safetensors: Mimi codes + speaker embedding) checked like the MLX package's
//! `load_voice_profile` does, before it is stored or sent to the bridge.
use std::collections::HashSet;

use serde_json::Value;

/// 32 codebooks x 250 frames x 4 bytes, the speaker embedding and a header, with room to spare.
pub const MAX_PROFILE_BYTES: usize = 64 * 1024;
const MAX_HEADER_BYTES: usize = 8 * 1024;
const HEADER_LEN_BYTES: usize = 8;
const CODEBOOKS: u64 = 32;
const MAX_FRAMES: u64 = 250;
const CODE_RANGE: i32 = 2048;
const SPEAKER_DIM: u64 = 192;
const UNIT_NORM_TOLERANCE: f64 = 1e-4;
const WORD: usize = 4;
pub const SCHEMA_VERSION: &str = "1";
pub const MODEL_SHA256: &str = "3f28537619b3356c561407e9871a8b28caf67b50ea0c147673c5604168d865bb";
pub const MIMI_SHA256: &str = "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50";

fn tensor<'a>(header: &'a Value, name: &str, dtype: &str) -> Result<&'a Value, String> {
    let t = &header[name];
    if t["dtype"] != dtype {
        return Err(format!("{name}: expected dtype {dtype}"));
    }
    Ok(t)
}

/// The dims; a missing list or a dim that is not a whole number is an error, not dropped.
fn shape(t: &Value) -> Result<Vec<u64>, String> {
    t["shape"]
        .as_array()
        .and_then(|a| a.iter().map(Value::as_u64).collect())
        .ok_or_else(|| "invalid tensor shape".to_string())
}

fn offsets(t: &Value) -> Option<(u64, u64)> {
    Some((
        t["data_offsets"][0].as_u64()?,
        t["data_offsets"][1].as_u64()?,
    ))
}

/// The two tensors must not share bytes.
fn check_disjoint(header: &Value) -> Result<(), String> {
    let (a, b) = (
        offsets(&header["mimi_codes"]),
        offsets(&header["speaker_embedding"]),
    );
    match (a, b) {
        (Some(a), Some(b)) if a.1 <= b.0 || b.1 <= a.0 => Ok(()),
        (Some(_), Some(_)) => Err("voice profile tensors overlap".into()),
        _ => Err("missing data_offsets".into()),
    }
}

/// The tensor's bytes, if its offsets are inside `data` and match its element count.
fn bytes<'a>(t: &Value, data: &'a [u8], elements: u64) -> Result<&'a [u8], String> {
    let off = |i: usize| t["data_offsets"][i].as_u64().map(|v| v as usize);
    let (Some(a), Some(b)) = (off(0), off(1)) else {
        return Err("missing data_offsets".into());
    };
    if a > b || b > data.len() || (b - a) as u64 != elements * WORD as u64 {
        return Err("tensor data out of range".into());
    }
    Ok(&data[a..b])
}

fn words(b: &[u8]) -> impl Iterator<Item = [u8; WORD]> + '_ {
    b.as_chunks::<WORD>().0.iter().copied()
}

fn check_metadata(header: &Value) -> Result<(), String> {
    let m = &header["__metadata__"];
    let ok = m["schema_version"] == SCHEMA_VERSION
        && m["model_sha256"] == MODEL_SHA256
        && m["mimi_sha256"] == MIMI_SHA256;
    ok.then_some(())
        .ok_or_else(|| "profile does not match the VoXtream3 and Mimi checkpoints".into())
}

fn check_codes(header: &Value, data: &[u8]) -> Result<(), String> {
    let t = tensor(header, "mimi_codes", "I32")?;
    let s = shape(t)?;
    if s.len() != 3 || s[..2] != [1, CODEBOOKS] || !(1..=MAX_FRAMES).contains(&s[2]) {
        return Err(format!("invalid Mimi code shape {s:?}"));
    }
    let raw = bytes(t, data, s.iter().product())?;
    if words(raw).any(|w| !(0..CODE_RANGE).contains(&i32::from_le_bytes(w))) {
        return Err("Mimi code out of range".into());
    }
    Ok(())
}

fn check_speaker(header: &Value, data: &[u8]) -> Result<(), String> {
    let t = tensor(header, "speaker_embedding", "F32")?;
    if shape(t)? != [1, SPEAKER_DIM] {
        return Err("invalid speaker embedding shape".into());
    }
    let v: Vec<f64> = words(bytes(t, data, SPEAKER_DIM)?)
        .map(|w| f64::from(f32::from_le_bytes(w)))
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !v.iter().all(|x| x.is_finite()) || (norm - 1.0).abs() > UNIT_NORM_TOLERANCE {
        return Err("speaker embedding is not a unit vector".into());
    }
    Ok(())
}

/// `Ok` when `profile` is a safetensors file with exactly the two valid tensors and the right
/// checkpoint hashes.
pub fn validate_profile(profile: &[u8]) -> Result<(), String> {
    if profile.len() > MAX_PROFILE_BYTES || profile.len() < HEADER_LEN_BYTES {
        return Err("voice profile has an invalid size".into());
    }
    let n = u64::from_le_bytes(profile[..HEADER_LEN_BYTES].try_into().expect("8 bytes")) as usize;
    let end = HEADER_LEN_BYTES.saturating_add(n);
    if n > MAX_HEADER_BYTES || end > profile.len() {
        return Err("voice profile header is invalid".into());
    }
    let header: Value = serde_json::from_slice(&profile[HEADER_LEN_BYTES..end])
        .map_err(|e| format!("voice profile header: {e}"))?;
    let names: HashSet<&str> = header
        .as_object()
        .ok_or("voice profile header is not an object")?
        .keys()
        .map(String::as_str)
        .filter(|k| *k != "__metadata__")
        .collect();
    if names != HashSet::from(["mimi_codes", "speaker_embedding"]) {
        return Err("voice profile must hold the Mimi codes and the speaker embedding".into());
    }
    check_metadata(&header)?;
    check_disjoint(&header)?;
    check_codes(&header, &profile[end..])?;
    check_speaker(&header, &profile[end..])
}

#[cfg(test)]
mod tests;
