//! Cancellation for blocking runtime setup, before a trainer owns the job.
use std::{
    io::{self, Read, Seek},
    process::{Command, ExitStatus, Stdio},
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

    pub(super) fn output(&self, cmd: &mut Command) -> io::Result<(ExitStatus, Vec<u8>)> {
        self.check()?;
        // Never block on a full pipe while waiting for an installer to exit.
        let mut stdout = tempfile::tempfile()?;
        cmd.stdin(Stdio::null())
            .stdout(stdout.try_clone()?)
            .stderr(Stdio::null());
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(cmd, 0);
        let mut child = cmd.spawn()?;
        loop {
            if let Some(status) = child.try_wait()? {
                stdout.rewind()?;
                let mut bytes = Vec::new();
                stdout.read_to_end(&mut bytes)?;
                return Ok((status, bytes));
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
