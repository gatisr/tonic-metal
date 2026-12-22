//! omnivoice.cpp C API (verified layouts, see `omnivoice.h`) and small safe wrappers.
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

use super::proto::Failure;

#[repr(C)]
struct InitParams {
    abi_version: i32,
    model_path: *const c_char,
    codec_path: *const c_char,
    use_fa: bool,
    clamp_fp16: bool,
    device: *const c_char,
}
#[repr(C)]
struct Audio {
    samples: *mut f32,
    n_samples: i32,
    sample_rate: i32,
    channels: i32,
}
#[repr(C)]
struct VoiceRef {
    ref_codes: *mut i32,
    ref_t: i32,
    num_codebooks: i32,
}
type CancelCb = Option<unsafe extern "C" fn(*mut c_void) -> bool>;
type ChunkCb = Option<unsafe extern "C" fn(*const f32, i32, *mut c_void) -> bool>;
#[repr(C)]
struct TtsParams {
    abi_version: i32,
    text: *const c_char,
    lang: *const c_char,
    instruct: *const c_char,
    t_override: i32,
    chunk_duration_sec: f32,
    chunk_threshold_sec: f32,
    denoise: bool,
    preprocess_prompt: bool,
    mg_num_step: i32,
    mg_guidance_scale: f32,
    mg_t_shift: f32,
    mg_layer_penalty_factor: f32,
    mg_position_temperature: f32,
    mg_class_temperature: f32,
    mg_seed: u64,
    ref_audio_tokens: *const i32,
    ref_t: i32,
    ref_audio_24k: *const f32,
    ref_n_samples: i32,
    ref_text: *const c_char,
    dump_dir: *const c_char,
    cancel: CancelCb,
    cancel_user_data: *mut c_void,
    on_chunk: ChunkCb,
    on_chunk_user_data: *mut c_void,
    postproc: bool,
}
enum Ctx {}
/// `OV_STATUS_INVALID_PARAMS` of `omnivoice.h`.
const OV_STATUS_INVALID_PARAMS: i32 = -1;

unsafe extern "C" {
    fn ov_init_default_params(p: *mut InitParams);
    fn ov_init(p: *const InitParams) -> *mut Ctx;
    fn ov_free(c: *mut Ctx);
    fn ov_tts_default_params(p: *mut TtsParams);
    fn ov_synthesize(c: *mut Ctx, p: *const TtsParams, out: *mut Audio) -> i32;
    fn ov_audio_free(a: *mut Audio);
    fn ov_extract_voice_ref(c: *mut Ctx, s: *const f32, n: i32, out: *mut VoiceRef) -> i32;
    fn ov_voice_ref_free(r: *mut VoiceRef);
    fn ov_num_codebooks(c: *const Ctx) -> i32;
    fn ov_last_error() -> *const c_char;
    fn ov_n_languages() -> i32;
    fn ov_language_id(i: i32) -> *const c_char;
    fn ov_language_name(i: i32) -> *const c_char;
}

/// Set by the worker's SIGUSR1 handler; polled by the library between chunks.
pub static CANCEL: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn cancel_cb(_: *mut c_void) -> bool {
    CANCEL.load(Ordering::Relaxed)
}

fn last_error() -> String {
    // SAFETY: returns a NUL-terminated string owned by the library (or NULL).
    let p = unsafe { ov_last_error() };
    if p.is_null() {
        return "unknown error".into();
    }
    // SAFETY: non-null, NUL-terminated, valid until the next library call.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn cstr(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| "text contains a NUL byte".to_string())
}

/// (ISO id, display name) of every language hint; static tables, no context needed.
pub fn languages() -> Vec<(String, String)> {
    let text = |p: *const c_char| {
        // SAFETY: the library returns static NUL-terminated strings for valid indexes.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    };
    // SAFETY: static getters without preconditions; indexes are below ov_n_languages().
    (0..unsafe { ov_n_languages() })
        .map(|i| unsafe { (text(ov_language_id(i)), text(ov_language_name(i))) })
        .collect()
}

/// The voice a synthesis speaks with.
pub enum Reference<'a> {
    /// Codes laid out [K, T] row-major, and T.
    Codes(&'a [i32], i32),
    /// 24 kHz mono samples.
    Pcm(&'a [f32]),
}

pub struct Job<'a> {
    pub text: &'a str,
    pub lang: &'a str,
    pub steps: i32,
    pub ref_text: &'a str,
    pub reference: Reference<'a>,
}

/// A loaded model + codec; freed on drop.
pub struct Engine(NonNull<Ctx>);

impl Engine {
    pub fn new(model: &Path, codec: &Path) -> Result<Self, String> {
        let (m, c) = (
            CString::new(model.as_os_str().as_bytes()).map_err(|e| e.to_string())?,
            CString::new(codec.as_os_str().as_bytes()).map_err(|e| e.to_string())?,
        );
        // SAFETY: zeroed POD (null pointers, false), then the library fills its defaults.
        let mut p: InitParams = unsafe { std::mem::zeroed() };
        // SAFETY: p is a valid, writable InitParams.
        unsafe { ov_init_default_params(&mut p) };
        p.model_path = m.as_ptr();
        p.codec_path = c.as_ptr();
        // SAFETY: p and the paths it points to outlive the call.
        NonNull::new(unsafe { ov_init(&p) })
            .map(Self)
            .ok_or_else(last_error)
    }

    pub fn synth(&self, job: &Job) -> Result<Vec<f32>, String> {
        let (text, lang, ref_text) = (cstr(job.text)?, cstr(job.lang)?, cstr(job.ref_text)?);
        if let Reference::Codes(c, t) = job.reference {
            // SAFETY: self.0 is a live context.
            let k = unsafe { ov_num_codebooks(self.0.as_ptr()) };
            // Codes are already known to be k_file * t long (unpack_codes), so this checks K.
            if t <= 0 || i64::from(k) * i64::from(t) != c.len() as i64 {
                return Err(format!(
                    "voice codes do not match the model ({k} codebooks)"
                ));
            }
        }
        // SAFETY: zeroed POD, then the library fills its defaults.
        let mut p: TtsParams = unsafe { std::mem::zeroed() };
        // SAFETY: p is a valid, writable TtsParams.
        unsafe { ov_tts_default_params(&mut p) };
        (p.text, p.lang, p.ref_text) = (text.as_ptr(), lang.as_ptr(), ref_text.as_ptr());
        p.mg_num_step = job.steps;
        p.cancel = Some(cancel_cb);
        match job.reference {
            Reference::Codes(c, t) => (p.ref_audio_tokens, p.ref_t) = (c.as_ptr(), t),
            Reference::Pcm(s) => (p.ref_audio_24k, p.ref_n_samples) = (s.as_ptr(), s.len() as i32),
        }
        // SAFETY: zeroed POD output; the library fills or leaves it empty.
        let mut a: Audio = unsafe { std::mem::zeroed() };
        // SAFETY: self.0 is a live context; p's pointers outlive the call; a is writable.
        let rc = unsafe { ov_synthesize(self.0.as_ptr(), &p, &mut a) };
        let out = (rc == 0).then(|| {
            // SAFETY: on success samples points at n_samples floats owned by `a`.
            unsafe { std::slice::from_raw_parts(a.samples, a.n_samples as usize) }.to_vec()
        });
        // SAFETY: frees a's buffer once (safe on an empty struct).
        unsafe { ov_audio_free(&mut a) };
        out.ok_or_else(last_error)
    }

    /// Reference audio -> (K, T, codes [K, T] row-major).
    pub fn encode(&self, pcm: &[f32]) -> Result<(i32, i32, Vec<i32>), Failure> {
        // SAFETY: zeroed POD, as the header requires before first use.
        let mut r: VoiceRef = unsafe { std::mem::zeroed() };
        // SAFETY: live context, valid pcm slice, writable r.
        let rc = unsafe {
            ov_extract_voice_ref(self.0.as_ptr(), pcm.as_ptr(), pcm.len() as i32, &mut r)
        };
        let out = (rc == 0).then(|| {
            let n = (r.num_codebooks * r.ref_t) as usize;
            // SAFETY: on success ref_codes points at K*T malloc-owned i32 values.
            let codes = unsafe { std::slice::from_raw_parts(r.ref_codes, n) }.to_vec();
            (r.num_codebooks, r.ref_t, codes)
        });
        // SAFETY: frees r's buffer once (safe on an empty struct).
        unsafe { ov_voice_ref_free(&mut r) };
        out.ok_or_else(|| Failure {
            message: last_error(),
            invalid: rc == OV_STATUS_INVALID_PARAMS,
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the context is live and freed exactly once, here.
        unsafe { ov_free(self.0.as_ptr()) };
    }
}
