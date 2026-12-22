//! Download logic against a local 127.0.0.1 stub (no external network).
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use tonic_metal::omnivoice::download::ensure_models_from;
use tonic_metal::voxtream::download::ensure_voices;
use tonic_metal::voxtream::profile::{MIMI_SHA256, MODEL_SHA256};
use tonic_metal::voxtream::spec::voice_names;

const A: &[u8] = b"aaaa";
/// Announce value meaning "no Content-Length, chunked body".
const CHUNKED: usize = usize::MAX;
const B: &[u8] = b"bbbbbbbb";

/// Serves GET /<name> from `routes` (body, announced length); one thread, ends when dropped listener errors.
fn stub(routes: Vec<(&'static str, Vec<u8>, usize)>) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let hit = routes
                .iter()
                .find(|r| req.contains(&format!("GET /{} ", r.0)));
            let Some((_, body, announce)) = hit else {
                let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                continue;
            };
            if *announce == CHUNKED {
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
                    body.len()
                );
                let _ = s.write_all(body);
                let _ = s.write_all(b"\r\n0\r\n\r\n");
            } else {
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Length: {announce}\r\nConnection: close\r\n\r\n"
                );
                let _ = s.write_all(body);
            }
        }
    });
    url
}

fn files() -> [(&'static str, u64); 2] {
    [("a.gguf", A.len() as u64), ("b.gguf", B.len() as u64)]
}

fn run(url: &str, dir: &std::path::Path) -> (anyhow::Result<()>, Vec<u8>) {
    let seen = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let r = ensure_models_from(url, &files(), dir, &move |p| s2.lock().unwrap().push(p));
    let v = seen.lock().unwrap().clone();
    (r, v)
}

#[test]
fn downloads_both_with_monotonic_progress_to_100() {
    let url = stub(vec![
        ("a.gguf", A.to_vec(), A.len()),
        ("b.gguf", B.to_vec(), B.len()),
    ]);
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let (r, p) = run(&url, d);
    r.unwrap();
    assert_eq!(std::fs::read(d.join("b.gguf")).unwrap(), B);
    assert!(p.windows(2).all(|w| w[0] <= w[1]), "{p:?}");
    assert_eq!(*p.last().unwrap(), 100);
    assert!(p.iter().any(|&x| x > 0 && x < 100), "{p:?}");
}

#[test]
fn present_files_with_right_size_are_skipped() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    std::fs::write(d.join("a.gguf"), A).unwrap();
    // The stub does not serve b.gguf with a: a request for a.gguf would 404.
    let url = stub(vec![("b.gguf", B.to_vec(), B.len())]);
    run(&url, d).0.unwrap();
    assert!(d.join("b.gguf").exists());
}

#[test]
fn wrong_content_length_is_rejected() {
    let url = stub(vec![("a.gguf", A.to_vec(), A.len() + 1)]);
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    assert!(run(&url, d).0.is_err());
    assert!(!d.join("a.gguf").exists());
}

#[test]
fn short_body_errors_and_removes_part() {
    // Announced length is right, body is shorter: connection closes early.
    let url = stub(vec![("a.gguf", A[..2].to_vec(), A.len())]);
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    assert!(run(&url, d).0.is_err());
    assert!(!d.join("a.gguf").exists() && !d.join("a.gguf.part").exists());
}

#[test]
fn longer_body_errors_and_removes_part() {
    let url = stub(vec![("a.gguf", b"aaaaaaaa".to_vec(), CHUNKED)]);
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let err = format!("{:#}", run(&url, d).0.unwrap_err());
    assert!(err.contains("more than the expected"), "{err}");
    assert!(!d.join("a.gguf").exists() && !d.join("a.gguf.part").exists());
}

const FRAMES: usize = 2;
const CODEBOOKS: usize = 32;
const SPEAKER_DIM: usize = 192;
const WORD: usize = 4;

/// A valid voice profile (what the real files look like, tiny).
fn profile() -> Vec<u8> {
    let codes = vec![7i32; CODEBOOKS * FRAMES];
    let c: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let unit = (SPEAKER_DIM as f32).powf(-0.5);
    let s: Vec<u8> = vec![unit; SPEAKER_DIM]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let header = serde_json::json!({
        "__metadata__": {"schema_version": "1", "model_sha256": MODEL_SHA256, "mimi_sha256": MIMI_SHA256},
        "mimi_codes": {"dtype": "I32", "shape": [1, CODEBOOKS, FRAMES], "data_offsets": [0, c.len()]},
        "speaker_embedding": {"dtype": "F32", "shape": [1, SPEAKER_DIM], "data_offsets": [c.len(), c.len() + SPEAKER_DIM * WORD]},
    });
    let raw = serde_json::to_vec(&header).unwrap();
    [&(raw.len() as u64).to_le_bytes()[..], &raw, &c, &s].concat()
}

fn voice_routes(skip: &str, empty: &str) -> Vec<(&'static str, Vec<u8>, usize)> {
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let mut files: Vec<String> = voice_names()
        .into_iter()
        .map(|v| format!("{v}.safetensors"))
        .collect();
    files.push("README.md".into());
    files
        .into_iter()
        .filter(|f| f != skip)
        .map(|f| {
            let body = match f {
                _ if f == empty => vec![],
                _ if f.ends_with(".safetensors") => profile(),
                _ => f.clone().into_bytes(),
            };
            let len = body.len();
            (leak(format!("voices/{f}")), body, len)
        })
        .collect()
}

#[test]
fn voice_profiles_and_their_licence_note_are_downloaded() {
    let url = stub(voice_routes("", ""));
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    ensure_voices(&url, d).unwrap();
    assert_eq!(
        std::fs::read(d.join("voices/README.md")).unwrap(),
        b"README.md"
    );
    assert_eq!(
        std::fs::read(d.join("voices/lv-female.safetensors")).unwrap(),
        profile()
    );
    let parts = std::fs::read_dir(d.join("voices"))
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".part"))
        .count();
    assert_eq!(parts, 0);
    ensure_voices("http://127.0.0.1:1", d).unwrap(); // all present: no request
}

#[test]
fn a_missing_or_empty_voice_file_is_an_error_and_leaves_no_file() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let err = ensure_voices(&stub(voice_routes("lv-male.safetensors", "")), d).unwrap_err();
    assert!(
        format!("{err:#}").contains("lv-male.safetensors"),
        "{err:#}"
    );
    assert!(!d.join("voices/lv-male.safetensors").exists());
    let err = ensure_voices(&stub(voice_routes("", "lv-male.safetensors")), d).unwrap_err();
    assert!(format!("{err:#}").contains("empty file"), "{err:#}");
    assert!(!d.join("voices/lv-male.safetensors").exists());
    assert!(!d.join("voices/lv-male.safetensors.part").exists());
}

#[test]
fn a_voice_profile_that_is_not_one_is_refused_and_leaves_no_file() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let mut routes = voice_routes("lv-male.safetensors", "");
    routes.push(("voices/lv-male.safetensors", b"not a profile".to_vec(), 13));
    let err = ensure_voices(&stub(routes), d).unwrap_err();
    assert!(
        format!("{err:#}").contains("invalid size") || format!("{err:#}").contains("header"),
        "{err:#}"
    );
    assert!(!d.join("voices/lv-male.safetensors").exists());
}
