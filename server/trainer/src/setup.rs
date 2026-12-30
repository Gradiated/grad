//! Cancellation for blocking runtime setup, before a trainer owns the job.
use std::{
    io::{self, Read, Seek, SeekFrom},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

#[derive(Default)]
pub struct Setup {
    cancelled: AtomicBool,
}

impl Setup {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn check(&self) -> io::Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        Ok(())
    }

    pub(super) fn pause(&self) -> io::Result<()> {
        self.check()?;
        std::thread::sleep(Duration::from_millis(50));
        Ok(())
    }

    pub(super) fn output(&self, cmd: &mut Command) -> io::Result<Vec<u8>> {
        self.check()?;
        // Never block on a full pipe while waiting for an installer to exit.
        let mut stdout = tempfile::tempfile()?;
        let mut stderr = tempfile::tempfile()?;
        cmd.stdin(Stdio::null())
            .stdout(stdout.try_clone()?)
            .stderr(stderr.try_clone()?);
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(cmd, 0);
        let mut child = cmd.spawn()?;
        loop {
            if let Some(status) = child.try_wait()? {
                if !status.success() {
                    return Err(io::Error::other(installer_hint(&mut stderr)));
                }
                stdout.rewind()?;
                let mut bytes = Vec::new();
                stdout.read_to_end(&mut bytes)?;
                return Ok(bytes);
            }
            if let Err(cancelled) = self.pause() {
                #[cfg(unix)]
                {
                    use rustix::process::{kill_process_group, Pid, Signal};
                    let _ = kill_process_group(Pid::from_child(&child), Signal::KILL);
                }
                let _ = child.kill();
                child.wait()?;
                return Err(cancelled);
            }
        }
    }
}

// uv may print authenticated URLs. Use its last diagnostic only to choose
// a fixed message, never include the installer output in a CLI error.
fn installer_hint(stderr: &mut std::fs::File) -> &'static str {
    const LIMIT: u64 = 16 * 1024;
    let len = stderr.metadata().map_or(0, |m| m.len());
    let mut tail = Vec::new();
    let _ = stderr
        .seek(SeekFrom::Start(len.saturating_sub(LIMIT)))
        .and_then(|_| stderr.take(LIMIT).read_to_end(&mut tail));
    let text = String::from_utf8_lossy(&tail).to_ascii_lowercase();
    if text.contains("no space left on device") || text.contains("disk quota exceeded") {
        "Free disk space or move UV_CACHE_DIR and GRAD_WORKER_ENV_DIR to a larger disk."
    } else if text.contains("hash mismatch") || text.contains("hashes do not match") {
        "Package verification failed. Check your package mirror and uv cache."
    } else if text.contains("401 unauthorized") || text.contains("403 forbidden") {
        "Access denied. Check your package index or mirror credentials and permissions."
    } else if text.contains("no matching distribution") || text.contains("no wheels") {
        "No compatible package found. Check the Python version, platform and package mirror."
    } else if text.contains("certificate") {
        "Check the TLS certificate for your package mirror and your trusted CA settings."
    } else {
        "Check uv's Python and package index settings, offline cache and disk space, or set GRAD_TRAINER_PYTHON."
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn installer_errors_only_expose_a_hint_from_the_tail() {
        for (detail, hint) in [
            ("Disk quota exceeded", "Free disk space"),
            ("Hash mismatch for package", "Package verification failed"),
            ("invalid peer certificate", "TLS certificate"),
            ("HTTP 401 Unauthorized", "credentials"),
            ("HTTP 403 Forbidden", "permissions"),
            ("no wheels for this platform", "No compatible package"),
            ("unknown failure", "Check uv"),
        ] {
            let mut file = tempfile::tempfile().unwrap();
            writeln!(file, "No space left on device{:20000}", "").unwrap();
            writeln!(file, "private diagnostic: {detail}").unwrap();
            let message = installer_hint(&mut file);
            assert!(message.contains(hint), "{message}");
            assert!(!message.contains("private diagnostic"));
        }
    }
}
