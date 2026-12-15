//! Version-matched Python runtime shared by the CLI and the local job executor.
//! A system Python override is optional. uv installs only the selected backend's lock.
mod uv;
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

static TRAINER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/trainer.tar.gz"));

fn install(cache: &Path) -> io::Result<PathBuf> {
    let path = cache.join(hex::encode(Sha256::digest(TRAINER)));
    if !path.is_dir() {
        std::fs::create_dir_all(cache)?;
        let tmp = tempfile::tempdir_in(cache)?;
        tar::Archive::new(GzDecoder::new(TRAINER)).unpack(tmp.path())?;
        if let Err(e) = std::fs::rename(tmp.path(), &path) {
            if !path.is_dir() {
                return Err(e);
            }
        }
    }
    path.canonicalize()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Runtime {
    Preview,
    Standard,
    Nf4,
}

fn isolate(cmd: &mut Command) -> &mut Command {
    for name in [
        "DATABASE_URL",
        "GRAD_DATABASE_URL",
        "ADMIN_API_KEY_HASH",
        "GRAD_SECRETS_KEY",
        "TRAINER_API_KEY",
        "TRAINER_API_KEY_HASH",
        "CLOUD_SERVICE_TOKEN",
        "GRAD_CLOUD_AUTH_DATABASE_URL",
        "GRAD_CLOUD_GATEWAY_TOKEN",
        "GRAD_INFERENCE_API_KEY",
        "TRAINER_KEYS_JSON",
        "GRAD_ORCHESTRATOR_KEYS_JSON",
    ] {
        cmd.env_remove(name);
    }
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
}

/// Resolve just the standard library for lightweight evaluation helpers.
pub fn python(cache: &Path) -> io::Result<Command> {
    let mut cmd = if let Some(python) = std::env::var_os("GRAD_TRAINER_PYTHON") {
        Command::new(python)
    } else {
        let mut uv = Command::new(uv::resolve(cache)?);
        uv.args([
            "run",
            "--no-project",
            "--no-config",
            "--python",
            "3.13",
            "python",
        ]);
        uv
    };
    isolate(&mut cmd);
    Ok(cmd)
}

/// Start Python isolated from the working directory. Credentials and data travel on stdin.
pub fn command(cache: &Path, device: Option<&str>, runtime: Runtime) -> io::Result<Command> {
    let trainer = install(cache)?;
    let inherited = std::env::var("GRAD_TRAINER_DEVICE").ok();
    let mut device = device
        .or(inherited.as_deref())
        .filter(|s| !s.is_empty())
        .unwrap_or("auto");
    let mut cmd = if let Some(python) = std::env::var_os("GRAD_TRAINER_PYTHON") {
        Command::new(python)
    } else {
        let lock = match device.split(':').next().unwrap_or_default() {
            "cuda" => "gpu",
            "rocm" => "rocm",
            "mps" => "mps",
            "auto" if cfg!(all(target_os = "macos", target_arch = "aarch64")) => "mps",
            "auto"
                if Path::new("/dev/nvidiactl").exists() || Path::new("/dev/nvidia0").exists() =>
            {
                "gpu"
            }
            "auto" if Path::new("/dev/kfd").exists() => "rocm",
            "auto" => {
                device = "cpu";
                "cpu"
            }
            _ => "cpu",
        };
        // The Darwin arm64 wheel supports both CPU and Metal execution.
        // Device selection still controls the actual PyTorch backend.
        let lock = if cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && lock == "cpu"
            && runtime != Runtime::Preview
        {
            "mps"
        } else {
            lock
        };
        if cfg!(all(target_os = "macos", target_arch = "x86_64")) && runtime != Runtime::Preview {
            return Err(io::Error::new(io::ErrorKind::Unsupported,"The managed training environment requires Apple silicon on macOS. Use Cloud training or set GRAD_TRAINER_PYTHON to a compatible environment."));
        }
        let python = if matches!(lock, "gpu" | "rocm") {
            "3.12"
        } else {
            "3.13"
        };
        let mut uv = Command::new(uv::resolve(cache)?);
        uv.args(["run", "--no-project", "--no-config", "--python", python]);
        if runtime == Runtime::Nf4 && lock != "gpu" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "QLoRA needs a CUDA GPU. Use --device cuda or omit --qlora.",
            ));
        }
        if !(runtime == Runtime::Preview && device == "cpu") {
            uv.arg("--with-requirements")
                .arg(trainer.join(format!("requirements-{lock}.lock")));
        }
        if runtime == Runtime::Nf4 {
            uv.arg("--with-requirements")
                .arg(trainer.join("requirements-nf4.lock"));
        }
        uv.arg("python");
        uv
    };
    const ENTRY_POINT: &str =
        "import sys; sys.path.insert(0, sys.argv[1]); from grad_trainer.direct import main; main()";
    isolate(&mut cmd)
        .env("GRAD_TRAINER_DEVICE", device)
        .args(["-I", "-B", "-c", ENTRY_POINT])
        .arg(trainer);
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn versioned_cache_contains_only_trainer_sources_and_locks() {
        let temp = tempfile::tempdir().unwrap();
        let root = install(temp.path()).unwrap();
        assert_eq!(install(temp.path()).unwrap(), root);
        assert!(root.join("grad_trainer/direct.py").is_file());
        assert!(root.join("grad_trainer/record.schema.json").is_file());
        assert!(root
            .join("grad_trainer/dev_models/qwen3_chat_template.jinja")
            .is_file());
        assert!(!root.join("grad_trainer/__pycache__").exists());
        for lock in ["cpu", "gpu", "mps", "rocm", "nf4"] {
            assert!(root.join(format!("requirements-{lock}.lock")).is_file());
        }
    }
}
