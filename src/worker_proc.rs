//! A worker child process shared by the engines: spawn, protocol exchange, cancel signals
//! (SIGUSR1, then SIGKILL after a grace period), respawn after a cancel kill, a worker that
//! died on its own is a lost model (`SynthError::ModelLost`), kill on drop.
use std::ffi::OsString;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;
use tonic_studio::engine::SynthError;

use crate::omnivoice::proto::{self, Kind, ProtoError, Request};

const CANCEL_POLL: Duration = Duration::from_millis(20);
/// After a cancel the model only notices between chunks; past this the worker is killed.
const CANCEL_GRACE: Duration = Duration::from_secs(2);

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Worker {
    /// Starts the child and waits for its ready frame (model loaded, signal handler set).
    fn start(label: &str, exe: &Path, args: &[OsString]) -> anyhow::Result<Self> {
        let mut child = Command::new(exe)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| anyhow::anyhow!("{label} worker failed to start: {e}"))?;
        let (stdin, stdout) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        let mut w = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        };
        proto::read_response(&mut w.stdout).map_err(|e| match e {
            // The worker said why (e.g. a missing package); anything else is a broken pipe.
            ProtoError::Worker { message, .. } => {
                anyhow::anyhow!("{label} worker failed to start: {message}")
            }
            e => anyhow::anyhow!("{label} worker failed to start: {e:?}"),
        })?;
        Ok(w)
    }

    fn exchange(&mut self, req: &Request, payload: &[u8]) -> Result<Vec<u8>, ProtoError> {
        proto::write_request(&mut self.stdin, req, payload)?;
        proto::read_response(&mut self.stdout)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A worker child process that is respawned on demand, with cancel handling.
pub struct Proc {
    exe: PathBuf,
    args: Vec<OsString>,
    /// Names the engine in error messages.
    label: &'static str,
    /// `None` after the worker died or was killed.
    worker: Option<Worker>,
    /// Set when this process killed the worker to cancel: the next request respawns it. Any
    /// other death is reported as a lost model, for the scheduler to reload with its backoff.
    killed: bool,
}

impl Proc {
    /// Spawns `program args` and waits for its ready frame.
    pub fn new(label: &'static str, program: &Path, args: Vec<OsString>) -> anyhow::Result<Self> {
        let worker = Some(Worker::start(label, program, &args)?);
        Ok(Self {
            exe: program.to_path_buf(),
            args,
            label,
            worker,
            killed: false,
        })
    }

    /// The live worker; respawned only after our own cancel kill, else a lost model.
    fn ensure_alive(&mut self) -> Result<&mut Worker, SynthError> {
        let exited = match self.worker.as_mut() {
            Some(w) => w
                .child
                .try_wait()
                .map_err(|e| SynthError::Backend(e.to_string()))?,
            None => None,
        };
        if self.worker.is_none() || exited.is_some() {
            // Drop the reaped child first: if the respawn fails, child_pid must not report it.
            self.worker = None;
            if !std::mem::take(&mut self.killed) {
                return Err(self.lost("worker is gone"));
            }
            let w = Worker::start(self.label, &self.exe, &self.args)
                .map_err(|e| SynthError::ModelLost(e.to_string()))?;
            self.worker = Some(w);
        }
        Ok(self.worker.as_mut().expect("just ensured"))
    }

    fn lost(&self, why: impl std::fmt::Display) -> SynthError {
        SynthError::ModelLost(format!("{} {why}", self.label))
    }

    pub fn request(
        &mut self,
        req: &Request,
        payload: &[u8],
        cancel: &CancellationToken,
    ) -> Result<Vec<u8>, SynthError> {
        if cancel.is_cancelled() {
            return Err(SynthError::Cancelled);
        }
        let worker = self.ensure_alive()?;
        let done = Arc::new(AtomicBool::new(false));
        let watcher = spawn_watcher(
            worker.child.id() as libc::pid_t,
            done.clone(),
            cancel.clone(),
        );
        let res = worker.exchange(req, payload);
        done.store(true, Ordering::Relaxed);
        let killed = watcher.join().unwrap_or(false);
        self.finish(res, killed, cancel)
    }

    /// Maps the reply. When the watcher SIGKILLed the worker (even if its reply still arrived
    /// first) the worker is gone by our own hand: the next request respawns it quietly.
    fn finish(
        &mut self,
        res: Result<Vec<u8>, ProtoError>,
        watcher_killed: bool,
        cancel: &CancellationToken,
    ) -> Result<Vec<u8>, SynthError> {
        if watcher_killed {
            (self.worker, self.killed) = (None, true); // Drop reaps it
        }
        res.map_err(|e| match e {
            ProtoError::Worker {
                kind: Kind::Cancelled,
                ..
            } => SynthError::Cancelled,
            ProtoError::Worker {
                message,
                kind: Kind::InvalidInput,
            } => SynthError::InvalidInput(message),
            ProtoError::Worker { message, .. } => SynthError::Backend(message),
            ProtoError::Io(_) if cancel.is_cancelled() => {
                (self.worker, self.killed) = (None, true); // killed by the watcher; Drop reaps it
                SynthError::Cancelled
            }
            ProtoError::Io(e) => {
                self.worker = None; // unusable: the scheduler reloads it
                self.lost(format!("worker stopped: {e}"))
            }
        })
    }

    pub fn child_pid(&self) -> Option<u32> {
        self.worker.as_ref().map(|w| w.child.id())
    }
}

/// Once cancelled, re-sends SIGUSR1 until the request ends (the worker clears its flag when it
/// starts reading a request, so one early signal can be lost); SIGKILLs after [`CANCEL_GRACE`]
/// and returns whether it did.
fn spawn_watcher(
    pid: libc::pid_t,
    done: Arc<AtomicBool>,
    cancel: CancellationToken,
) -> std::thread::JoinHandle<bool> {
    std::thread::spawn(move || {
        let (mut cancelled_at, mut killed) = (None, false);
        while !done.load(Ordering::Relaxed) {
            if cancel.is_cancelled() {
                let since = *cancelled_at.get_or_insert_with(Instant::now);
                killed = since.elapsed() > CANCEL_GRACE;
                let sig = if killed { libc::SIGKILL } else { libc::SIGUSR1 };
                // SAFETY: signal to our own child, which is reaped only after this thread is
                // joined, so the pid cannot have been reused.
                unsafe { libc::kill(pid, sig) };
            }
            std::thread::sleep(CANCEL_POLL);
        }
        killed
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The watcher killed the worker just as its reply arrived: still no `model_lost` later.
    #[test]
    fn a_reply_that_beat_the_watchers_kill_leaves_a_quiet_respawn() {
        let mut p = Proc {
            exe: PathBuf::new(),
            args: vec![],
            label: "test",
            worker: None,
            killed: false,
        };
        let r = p.finish(Ok(vec![1]), true, &CancellationToken::new());
        assert_eq!(r.unwrap(), vec![1]);
        assert!(p.killed && p.worker.is_none());
    }
}
