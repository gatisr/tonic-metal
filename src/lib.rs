//! Tonic Metal engines beyond the tonic-studio library: OmniVoice (omnivoice.cpp, Metal) and VoXtream3 (MLX, Python worker), sharing one worker-process layer.
pub mod omnivoice;
pub mod speakable;
pub mod voxtream;
pub mod worker_proc;
