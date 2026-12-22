//! Parent <-> worker protocol. Request: one JSON line, then `payload_len` raw bytes on stdin.
//! Response: one JSON line, then `len` raw bytes on stdout (f32 LE samples for synth, codes for
//! encode; see [`pack_codes`]). A synth payload is codes, or 24 kHz f32 LE samples when no codes.
use std::io::{self, BufRead, Read, Write};

use serde::{Deserialize, Serialize};

const CODES_HEADER: usize = 8;
const WORD: usize = 4;

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Op {
    Synth,
    Encode,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Request {
    pub op: Op,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub steps: i32,
    #[serde(default)]
    pub ref_text: String,
    /// Synth: how many leading payload bytes are codes (0: the payload is samples).
    #[serde(default)]
    pub codes_len: usize,
    /// VoXtream: the voice profile name.
    #[serde(default)]
    pub voice: String,
    pub payload_len: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct Response {
    ok: bool,
    len: usize,
    #[serde(default)]
    error: String,
    #[serde(default)]
    cancelled: bool,
    /// The request itself is unusable (e.g. a silent recording): the caller's fault, not ours.
    #[serde(default)]
    invalid: bool,
}

/// Why a worker answered with an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Failed,
    Cancelled,
    InvalidInput,
}

#[derive(Debug)]
pub enum ProtoError {
    /// The pipe broke or the worker spoke nonsense: it is gone or unusable.
    Io(io::Error),
    /// The worker answered with an error.
    Worker { message: String, kind: Kind },
}

impl From<io::Error> for ProtoError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

fn bad(e: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

fn read_json_line<T: for<'a> Deserialize<'a>>(r: &mut impl BufRead) -> io::Result<Option<T>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    serde_json::from_str(&line).map(Some).map_err(bad)
}

fn read_bytes(r: &mut impl Read, n: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0; n];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

pub fn write_request(w: &mut impl Write, req: &Request, payload: &[u8]) -> io::Result<()> {
    debug_assert_eq!(req.payload_len, payload.len());
    serde_json::to_writer(&mut *w, req)?;
    w.write_all(b"\n")?;
    w.write_all(payload)?;
    w.flush()
}

/// `None` at end of input (the parent is gone).
pub fn read_request(r: &mut impl BufRead) -> io::Result<Option<(Request, Vec<u8>)>> {
    let Some(req) = read_json_line::<Request>(r)? else {
        return Ok(None);
    };
    let payload = read_bytes(r, req.payload_len)?;
    Ok(Some((req, payload)))
}

pub fn write_response(w: &mut impl Write, result: Result<&[u8], (&str, Kind)>) -> io::Result<()> {
    let (head, body) = match result {
        Ok(b) => (
            Response {
                ok: true,
                len: b.len(),
                error: String::new(),
                cancelled: false,
                invalid: false,
            },
            b,
        ),
        Err((m, kind)) => (
            Response {
                ok: false,
                len: 0,
                error: m.into(),
                cancelled: kind == Kind::Cancelled,
                invalid: kind == Kind::InvalidInput,
            },
            &[][..],
        ),
    };
    serde_json::to_writer(&mut *w, &head)?;
    w.write_all(b"\n")?;
    w.write_all(body)?;
    w.flush()
}

pub fn read_response(r: &mut impl BufRead) -> Result<Vec<u8>, ProtoError> {
    let head = read_json_line::<Response>(r)?
        .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
    if !head.ok {
        let kind = match (head.cancelled, head.invalid) {
            (true, _) => Kind::Cancelled,
            (_, true) => Kind::InvalidInput,
            _ => Kind::Failed,
        };
        return Err(ProtoError::Worker {
            message: head.error,
            kind,
        });
    }
    Ok(read_bytes(r, head.len)?)
}

pub fn f32s_to_bytes(s: &[f32]) -> Vec<u8> {
    s.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<WORD>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Codes as stored in `codes.bin`: K and T (u32 LE), then K*T i32 LE.
pub fn pack_codes(k: i32, t: i32, codes: &[i32]) -> Vec<u8> {
    [k, t]
        .iter()
        .chain(codes)
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// (K, T, codes); rejects a size that does not match K*T.
pub fn unpack_codes(b: &[u8]) -> Result<(i32, i32, Vec<i32>), String> {
    let words: Vec<i32> = b
        .as_chunks::<WORD>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    let (k, t) = (
        words.first().copied().unwrap_or(0),
        words.get(1).copied().unwrap_or(0),
    );
    let n = (k.max(0) as usize).checked_mul(t.max(0) as usize);
    let sane = k > 0 && t > 0 && n == Some(words.len().saturating_sub(2));
    if !b.len().is_multiple_of(WORD) || b.len() < CODES_HEADER || !sane {
        return Err("corrupt voice codes".into());
    }
    Ok((k, t, words[2..].to_vec()))
}

/// A worker-side failure: the message and whether the request itself was invalid.
pub struct Failure {
    pub message: String,
    pub invalid: bool,
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self {
            message,
            invalid: false,
        }
    }
}

impl From<&str> for Failure {
    fn from(m: &str) -> Self {
        m.to_string().into()
    }
}
