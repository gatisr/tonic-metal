//! A worker killed while idle is invisible to the caller: the scheduler reloads and re-runs.
mod common;
use std::sync::Arc;
use std::time::Duration;

use common::{alive, mock};
use tonic_studio::engine_spec::{ModelMode, VoiceKind};
use tonic_studio::mock::{mock_cloned, mock_spec};
use tonic_studio::scheduler::{EngineStatus, Priority, Scheduler, SynthJob};

const WAIT_STEP: Duration = Duration::from_millis(20);
const WAIT_STEPS: usize = 250;

fn job() -> SynthJob {
    SynthJob {
        chunks: vec!["hello world".into()],
        lang: "lv".into(),
        voice: "v".into(),
        steps: 16,
        speed: 1.0,
        silence_s: 0.0,
    }
}

#[tokio::test]
async fn killing_the_idle_worker_gives_no_error_on_the_next_request() {
    let spec = Arc::new(mock_spec(VoiceKind::Cloned));
    let load = Box::new(|| Ok(Box::new(mock()) as _));
    let s = Scheduler::spawn_with(
        spec,
        mock_cloned(&["v"]),
        ModelMode::Pinned,
        Box::new(|_| Ok(())),
        load,
    );
    for _ in 0..WAIT_STEPS {
        if s.status() == EngineStatus::Ready && s.child_pid().is_some() {
            break;
        }
        tokio::time::sleep(WAIT_STEP).await;
    }
    let pid = s.child_pid().expect("worker running");
    // SAFETY: kills our own mock worker.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    for _ in 0..WAIT_STEPS {
        if !alive(pid) {
            break;
        }
        tokio::time::sleep(WAIT_STEP).await;
    }
    let out = s.synth(Priority::Realtime, job(), Default::default()).await;
    assert!(out.is_ok_and(|a| !a.is_empty()));
    assert_ne!(s.child_pid(), Some(pid), "a fresh worker");
}
