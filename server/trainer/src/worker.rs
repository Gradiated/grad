//! Registered workers run with a restricted environment. Only their short-lived
//! installer receives private package index credentials.
use super::Setup;
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, io, path::Path, process::Command};

fn inherit(cmd: &mut Command, keys: &[&str]) {
    for key in keys {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
}

pub(super) fn command(program: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(program);
    cmd.env_clear();
    inherit(
        &mut cmd,
        &[
            "PATH",
            "HOME",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "REQUESTS_CA_BUNDLE",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
            "HF_HOME",
            "HF_HUB_CACHE",
            "GRAD_OFFLINE",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "GRAD_MODEL_PATHS",
            "GRAD_MODELS_MIRROR",
            "GRAD_MODELS_CACHE",
            "OMP_NUM_THREADS",
            "TRITON_CACHE_DIR",
            "TRITON_HOME",
            "GRAD_KERNEL_PREWARM",
        ],
    );
    // Private workers default to completed mirror copies. An explicit 0
    // permits S3 via the host's credential chain, without forwarding AWS keys.
    let download = std::env::var("GRAD_MIRROR_CACHE_ONLY").as_deref() == Ok("0");
    cmd.env("GRAD_MIRROR_CACHE_ONLY", if download { "0" } else { "1" });
    let endpoint = std::env::var("HF_ENDPOINT").ok();
    let policy = std::env::var("HF_HUB_DISABLE_IMPLICIT_TOKEN").ok();
    if let Some(url) = &endpoint {
        cmd.env("HF_ENDPOINT", url);
    }
    if let Some(value) = hub_policy(endpoint.as_deref(), policy.as_deref()) {
        cmd.env("HF_HUB_DISABLE_IMPLICIT_TOKEN", value);
    }
    cmd
}

// The Hub reads saved credentials from HF_HOME even without HF_TOKEN.
// Set its policy before Python imports huggingface_hub.
fn hub_policy<'a>(endpoint: Option<&str>, policy: Option<&'a str>) -> Option<&'a str> {
    match endpoint {
        None => policy,
        Some(url) if url.trim_end_matches('/') == "https://huggingface.co" => policy,
        Some(url) if url.starts_with("https://") && policy == Some("0") => policy,
        Some(_) => Some("1"),
    }
}

// Private package indexes are for uv, never a custom Python executable.
pub(super) fn installer(program: impl AsRef<OsStr>) -> Command {
    let mut cmd = command(program);
    inherit(
        &mut cmd,
        &[
            "UV_CACHE_DIR",
            "UV_OFFLINE",
            "UV_PYTHON_INSTALL_DIR",
            "UV_PYTHON",
            "UV_PYTHON_PREFERENCE",
            "UV_PYTHON_INSTALL_MIRROR",
            "UV_PYTHON_DOWNLOADS",
            "UV_INDEX",
            "UV_DEFAULT_INDEX",
            "UV_INDEX_URL",
            "UV_EXTRA_INDEX_URL",
            "UV_KEYRING_PROVIDER",
            "UV_NO_INDEX",
            "UV_FIND_LINKS",
            "UV_SYSTEM_CERTS",
            "UV_NATIVE_TLS",
        ],
    );
    // Only forward credentials for named indexes in this invocation.
    let indexes = std::env::var("UV_INDEX").unwrap_or_default();
    let default = std::env::var("UV_DEFAULT_INDEX").unwrap_or_default();
    for index in indexes
        .split_whitespace()
        .chain(std::iter::once(default.trim()))
    {
        let Some((name, _)) = index.split_once('=') else {
            continue;
        };
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            continue;
        }
        let name = name.to_ascii_uppercase().replace(['-', '.'], "_");
        for field in ["USERNAME", "PASSWORD"] {
            let key = format!("UV_INDEX_{name}_{field}");
            inherit(&mut cmd, &[&key]);
        }
    }
    cmd
}

// A long-lived uv run supervisor would retain installer credentials in
// its initial environment. Finish setup before starting the private worker.
pub(super) fn provision(
    setup: &Setup,
    mut uv: Command,
    cache: &Path,
    requirements: &Path,
    offline: bool,
) -> io::Result<Command> {
    let run = |cmd: &mut Command, step: &str| -> io::Result<Vec<u8>> {
        if offline {
            cmd.env("UV_OFFLINE", "1");
        }
        setup.output(cmd).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Could not {step} for the training worker. {error}"),
            )
        })
    };
    let program = uv.get_program().to_owned();
    let resolved = run(
        uv.args([
            "python",
            "-I",
            "-S",
            "-c",
            "import sys; print(sys.executable)",
        ]),
        "resolve Python",
    )?;
    let python = Path::new(
        std::str::from_utf8(&resolved)
            .map_err(io::Error::other)?
            .trim_end(),
    );
    if !python.is_absolute() || !python.is_file() {
        return Err(io::Error::other(
            "uv did not return a usable Python interpreter.",
        ));
    }
    // Never update a running worker's packages when its backend or lock changes.
    let mut hash = Sha256::new();
    hash.update(python.canonicalize()?.as_os_str().as_encoded_bytes());
    hash.update(std::fs::read(requirements)?);
    // uv owns its cache and can remove it while the worker is running.
    // Allow a separate directory on the same volume for hard-linked wheels.
    let environments = match std::env::var_os("GRAD_WORKER_ENV_DIR").filter(|dir| !dir.is_empty()) {
        Some(dir) => std::path::absolute(dir)?,
        None => cache.join("workers"),
    };
    let root = environments.join(hex::encode(hash.finalize()));
    std::fs::create_dir_all(&root)?;
    #[cfg(unix)]
    let _guard = {
        let file = std::fs::File::create(root.join("install.lock"))?;
        loop {
            match rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive) {
                Ok(()) => break,
                Err(rustix::io::Errno::WOULDBLOCK) => setup.pause()?,
                Err(error) => return Err(error.into()),
            }
        }
        file
    };
    let env = root.join("venv");
    let bin = env.join("bin");
    let exe = bin.join("python");
    if !exe.is_file() || !env.join("pyvenv.cfg").is_file() {
        // An interrupted uv venv can leave a nonempty directory, even a
        // Python symlink without its config. Retire only this managed venv
        // under the install lock. Never install into the base interpreter.
        if env.try_exists()? {
            let partial = tempfile::tempdir_in(&root)?;
            std::fs::rename(&env, partial.path().join("venv"))?;
        }
        run(
            installer(&program)
                .args(["venv", "--no-config", "--python"])
                .arg(python)
                .arg(&env),
            "create the Python environment",
        )?;
    }
    // The lock already identifies a dedicated venv. Unlike sync, install
    // can verify a satisfied environment offline after uv cache clean.
    run(
        installer(&program)
            .args([
                "pip",
                "install",
                "--no-config",
                "--require-hashes",
                "--python",
            ])
            .arg(&exe)
            .arg("-r")
            .arg(requirements),
        "install training packages",
    )?;
    let mut cmd = command(exe);
    let path = std::env::var_os("PATH").unwrap_or_default();
    cmd.env("VIRTUAL_ENV", env).env(
        "PATH",
        std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path)))
            .map_err(io::Error::other)?,
    );
    Ok(cmd)
}

#[test]
fn workers_require_opt_in_to_share_a_saved_login_with_https_mirrors() {
    for hub in [None, Some("https://huggingface.co/")] {
        assert_eq!(hub_policy(hub, None), None);
        assert_eq!(hub_policy(hub, Some("1")), Some("1"));
    }
    let mirror = Some("https://huggingface.co.example.org");
    for policy in [None, Some(""), Some("1"), Some("invalid")] {
        assert_eq!(hub_policy(mirror, policy), Some("1"));
    }
    assert_eq!(hub_policy(mirror, Some("0")), Some("0"));
    assert_eq!(hub_policy(Some("http://mirror"), Some("0")), Some("1"));
}
