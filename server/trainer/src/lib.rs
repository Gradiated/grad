//! Version-matched Python runtime shared by the CLI and the local job executor.
//! A system Python override is optional. uv installs only the selected backend's lock.
mod setup;
mod uv;
use flate2::read::GzDecoder;
pub use setup::Setup;
use sha2::{Digest, Sha256};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The inference releases bundled with the Python runtime.
pub const INFERENCE_CATALOG: &str = include_str!("../grad_trainer/inference.json");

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
    /// Standard library only, compatible with either managed Python version.
    Cache,
    Preview,
    Probe,
    Standard,
    Training,
    /// A registered machine runs with an allowlisted environment.
    Worker,
    Nf4,
    Mlx,
}

fn isolate(cmd: &mut Command) -> &mut Command {
    for name in [
        "DATABASE_URL",
        "GRAD_DATABASE_URL",
        "ADMIN_API_KEY_HASH",
        "GRAD_SECRETS_KEY",
        "TRAINER_API_KEY",
        "TRAINER_API_KEY_HASH",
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

// The installer and worker share paths and device masks, but only uv needs index access.
fn launcher(program: impl AsRef<std::ffi::OsStr>, runtime: Runtime) -> Command {
    let mut cmd = Command::new(program);
    if runtime != Runtime::Worker {
        return cmd;
    }
    cmd.env_clear();
    for k in [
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
    ] {
        if let Some(v) = std::env::var_os(k) {
            cmd.env(k, v);
        }
    }
    // Private workers default to completed mirror copies. An explicit 0
    // permits S3 via the host's credential chain, without forwarding AWS keys.
    let download = std::env::var("GRAD_MIRROR_CACHE_ONLY").as_deref() == Ok("0");
    cmd.env("GRAD_MIRROR_CACHE_ONLY", if download { "0" } else { "1" });
    let endpoint = std::env::var("HF_ENDPOINT").ok();
    let policy = std::env::var("HF_HUB_DISABLE_IMPLICIT_TOKEN").ok();
    if let Some(url) = &endpoint {
        cmd.env("HF_ENDPOINT", url);
    }
    if let Some(value) = worker_hub_policy(endpoint.as_deref(), policy.as_deref()) {
        cmd.env("HF_HUB_DISABLE_IMPLICIT_TOKEN", value);
    }
    cmd
}

// The Hub reads saved credentials from HF_HOME even without HF_TOKEN.
// Set its policy before Python imports huggingface_hub.
fn worker_hub_policy<'a>(endpoint: Option<&str>, policy: Option<&'a str>) -> Option<&'a str> {
    match endpoint {
        None => policy,
        Some(url) if url.trim_end_matches('/') == "https://huggingface.co" => policy,
        Some(url) if url.starts_with("https://") && policy == Some("0") => policy,
        Some(_) => Some("1"),
    }
}

fn uv_launcher(program: impl AsRef<std::ffi::OsStr>, runtime: Runtime) -> Command {
    let mut cmd = launcher(program, runtime);
    // Private package indexes are for uv, never a custom Python executable.
    if runtime == Runtime::Worker {
        for key in [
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
        ] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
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
                if let Some(value) = std::env::var_os(&key) {
                    cmd.env(key, value);
                }
            }
        }
    }
    cmd
}

/// Resolve just the standard library for lightweight evaluation helpers.
pub fn python(cache: &Path) -> io::Result<Command> {
    let mut cmd = if let Some(python) = std::env::var_os("GRAD_TRAINER_PYTHON") {
        Command::new(python)
    } else {
        let mut uv = Command::new(uv::resolve(cache, false, &Setup::default())?);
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

// Keep the selector grammar aligned with grad_trainer.devices. The exact
// visible ordinal is a runtime property (CUDA_VISIBLE_DEVICES can remap it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Auto,
    Cpu,
    Mps,
    Cuda,
    Rocm,
    Xpu,
}

fn hidden(mask: Option<&str>) -> bool {
    mask.is_some_and(|v| matches!(v.trim(), "" | "-1"))
}

fn rocm_hidden(hip: Option<&str>, rocr: Option<&str>, cuda: Option<&str>) -> bool {
    // PyTorch uses the CUDA mask on ROCm only in the absence of ROCm masks.
    hidden(hip) || hidden(rocr) || (hip.is_none() && rocr.is_none() && hidden(cuda))
}

impl Backend {
    fn parse(selector: &str) -> io::Result<Self> {
        let (kind, index) = selector
            .split_once(':')
            .map_or((selector, None), |(kind, n)| (kind, Some(n)));
        let indexed =
            index.is_none_or(|n| n.bytes().all(|c| c.is_ascii_digit()) && n.parse::<u32>().is_ok());
        match kind {
            "auto" if index.is_none() => Ok(Self::Auto),
            "cpu" if index.is_none() => Ok(Self::Cpu),
            "mps" if index.is_none() => Ok(Self::Mps),
            "cuda" if indexed => Ok(Self::Cuda),
            "rocm" if indexed => Ok(Self::Rocm),
            "xpu" if indexed => Ok(Self::Xpu),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid training device '{selector}'. Choose auto, cpu, mps, cuda[:N], rocm[:N] or xpu[:N]."
                ),
            )),
        }
    }

    fn cuda_visible(self, hidden: bool, present: impl Fn(&str) -> bool) -> bool {
        // On headless Linux the first CUDA call may create the device nodes.
        // Driver files alone can also be visible in CPU-only containers, so
        // accept them for explicit CUDA requests only. PyTorch checks access.
        !hidden
            && (present("/dev/nvidiactl")
                || present("/dev/nvidia0")
                || (self == Self::Cuda
                    && (present("/dev/dxg")
                        || present("/proc/driver/nvidia/version")
                        || present("/sys/module/nvidia"))))
    }

    fn managed_lock(
        self,
        os: &str,
        arch: &str,
        runtime: Runtime,
    ) -> Result<&'static str, &'static str> {
        let apple = os == "macos" && arch == "aarch64";
        // A runtime can remap ordinals. Only rule out an entire backend here,
        // before uv downloads several GiB. PyTorch verifies actual devices.
        let cuda_mask = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let present = |file: &str| Path::new(file).try_exists().unwrap_or(true);
        let cuda = || self.cuda_visible(hidden(cuda_mask.as_deref()), present);
        let rocm = || {
            !rocm_hidden(
                std::env::var("HIP_VISIBLE_DEVICES").ok().as_deref(),
                std::env::var("ROCR_VISIBLE_DEVICES").ok().as_deref(),
                cuda_mask.as_deref(),
            ) && (present("/dev/kfd") || (self == Self::Rocm && present("/dev/dxg")))
        };
        let lock = match self {
            Self::Cuda | Self::Rocm if os != "linux" => {
                return Err("Managed CUDA and ROCm training require Linux. Use --device auto or --device cpu.");
            }
            Self::Mps if !apple => {
                return Err(
                    "MPS requires Apple silicon on macOS. Use --device auto or --device cpu.",
                );
            }
            Self::Xpu => {
                return Err("Set GRAD_TRAINER_PYTHON to a Python with XPU-enabled PyTorch.");
            }
            // The Darwin arm64 wheel supports both CPU and Metal execution.
            Self::Cpu if apple && !matches!(runtime, Runtime::Preview | Runtime::Probe) => "mps",
            Self::Cpu => "cpu",
            Self::Mps => "mps",
            Self::Cuda if !cuda() => {
                return Err("No NVIDIA GPU is visible. Check the driver, container GPU access and CUDA_VISIBLE_DEVICES, or use --device cpu.");
            }
            Self::Rocm if !rocm() => {
                return Err("No AMD GPU is visible. Check the driver, container GPU access and HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES, or use --device cpu.");
            }
            Self::Cuda => "gpu",
            Self::Rocm => "rocm",
            Self::Auto if apple => "mps",
            Self::Auto if os == "linux" && cuda() => "gpu",
            Self::Auto if os == "linux" && rocm() => "rocm",
            Self::Auto => "cpu",
        };
        if runtime == Runtime::Mlx && apple && !matches!(self, Self::Mps | Self::Auto) {
            return Err("MLX training requires --device mps or auto. Check GRAD_TRAINER_DEVICE.");
        }
        if runtime == Runtime::Mlx && !apple {
            return Err("Managed MLX training requires Apple Silicon and macOS 15 or newer.");
        }
        if runtime == Runtime::Nf4 && lock != "gpu" {
            return Err("QLoRA needs a CUDA GPU. Use --device cuda or omit --qlora.");
        }
        if os == "macos" && !apple && !matches!(runtime, Runtime::Preview | Runtime::Probe) {
            return Err("Managed training requires Apple silicon on macOS. Use Cloud training or set GRAD_TRAINER_PYTHON to a compatible environment.");
        }
        Ok(lock)
    }
}

fn keep_installed_python(get: impl Fn(&str) -> Option<String>) -> bool {
    // Hub offline mode controls model downloads independently of Python.
    get("UV_PYTHON_PREFERENCE").is_some()
        || matches!(
            get("UV_PYTHON_DOWNLOADS").as_deref(),
            Some("never" | "manual")
        )
        || ["UV_OFFLINE", "GRAD_OFFLINE"].iter().any(|key| {
            get(key).is_some_and(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "true" | "1" | "yes" | "on"
                )
            })
        })
}

// Triton compiles extensions on the first training step. A distro Python
// can import torch and pass device discovery yet ship without Python.h.
fn configure_python(setup: &Setup, uv: &mut Command, lock: &str, runtime: Runtime, offline: bool) {
    let gpu = matches!(lock, "gpu" | "rocm");
    uv.args(["--python", if gpu { "3.12" } else { "3.13" }]);
    // Offline training and calibration must use what's already installed.
    if !gpu || offline || !matches!(runtime, Runtime::Training | Runtime::Worker | Runtime::Nf4) {
        return;
    }
    let ready = setup.output(isolate(&mut uv_launcher(uv.get_program(), runtime))
        .args([
            "run", "--offline", "--no-project", "--no-config", "--python", "3.12",
            "python", "-I", "-S", "-c",
            "import sysconfig, pathlib; raise SystemExit(not (pathlib.Path(sysconfig.get_path('include')) / 'Python.h').is_file())",
        ]))
        .is_ok();
    if !ready {
        // Older uv releases don't recognize the --managed-python flag.
        uv.env("UV_PYTHON_PREFERENCE", "only-managed");
    }
}

// A long-lived uv run supervisor would retain installer credentials in
// its initial environment. Finish setup before starting the private worker.
fn worker_python(
    setup: &Setup,
    mut uv: Command,
    cache: &Path,
    requirements: &Path,
    offline: bool,
) -> io::Result<Command> {
    let installer = |cmd: &mut Command, step: &str| -> io::Result<Vec<u8>> {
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
    let resolved = installer(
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
        installer(
            uv_launcher(&program, Runtime::Worker)
                .args(["venv", "--no-config", "--python"])
                .arg(python)
                .arg(&env),
            "create the Python environment",
        )?;
    }
    // The lock already identifies a dedicated venv. Unlike sync, install
    // can verify a satisfied environment offline after uv cache clean.
    installer(
        uv_launcher(&program, Runtime::Worker)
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
    let mut cmd = launcher(exe, Runtime::Worker);
    let path = std::env::var_os("PATH").unwrap_or_default();
    cmd.env("VIRTUAL_ENV", env).env(
        "PATH",
        std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path)))
            .map_err(io::Error::other)?,
    );
    Ok(cmd)
}

fn device_selector<'a>(requested: Option<&'a str>, inherited: Option<&'a str>) -> &'a str {
    requested
        .into_iter()
        .chain(inherited)
        .find(|s| !s.trim().is_empty())
        .unwrap_or("auto")
}

/// Start Python isolated from the working directory. Credentials and data travel on stdin.
pub fn command(cache: &Path, device: Option<&str>, runtime: Runtime) -> io::Result<Command> {
    command_with_offline(cache, device, runtime, false)
}

pub fn command_with_offline(
    cache: &Path,
    device: Option<&str>,
    runtime: Runtime,
    offline: bool,
) -> io::Result<Command> {
    Setup::default().command(cache, device, runtime, offline)
}

impl Setup {
    pub fn command(
        &self,
        cache: &Path,
        device: Option<&str>,
        runtime: Runtime,
        offline: bool,
    ) -> io::Result<Command> {
        let inherited = std::env::var("GRAD_TRAINER_DEVICE").ok();
        let mut device = if runtime == Runtime::Cache {
            "cpu"
        } else {
            device_selector(device, inherited.as_deref())
        };
        let backend = Backend::parse(device)?;
        // A caller-supplied PyTorch build owns accelerator discovery. Only managed
        // environments need a dependency lock for this host.
        let mut metal_preview = false;
        let (mut cmd, trainer) = if let Some(python) = std::env::var_os("GRAD_TRAINER_PYTHON") {
            (launcher(python, runtime), install(cache)?)
        } else if runtime == Runtime::Cache {
            // Cache operations need no torch, device discovery or platform-specific lock.
            let mut uv = Command::new(uv::resolve(cache, offline, self)?);
            uv.args([
                "run",
                "--no-project",
                "--no-config",
                "--python",
                ">=3.12,<3.14",
                "python",
            ]);
            (uv, install(cache)?)
        } else {
            let lock = backend
                .managed_lock(std::env::consts::OS, std::env::consts::ARCH, runtime)
                .map_err(|why| {
                    io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("Cannot use training device '{device}'. {why}"),
                    )
                })?;
            let trainer = install(cache)?;
            if backend == Backend::Auto && lock == "cpu" {
                device = "cpu";
            }
            let mut uv = uv_launcher(uv::resolve(cache, offline, self)?, runtime);
            uv.args(["run", "--no-project", "--no-config"]);
            configure_python(
                self,
                &mut uv,
                lock,
                runtime,
                offline || keep_installed_python(|k| std::env::var(k).ok()),
            );
            // Preview can ask Metal directly. A worker probe still needs to
            // exercise PyTorch and its optimizer before advertising GPU support.
            metal_preview = runtime == Runtime::Preview && lock == "mps";
            let cpu_probe = matches!(runtime, Runtime::Preview | Runtime::Probe) && device == "cpu";
            let requirements = trainer.join(format!("requirements-{lock}.lock"));
            let cmd = if runtime == Runtime::Worker {
                worker_python(self, uv, cache, &requirements, offline)?
            } else {
                if !metal_preview && !cpu_probe {
                    uv.arg("--with-requirements").arg(requirements);
                }
                if runtime == Runtime::Mlx {
                    uv.arg("--with-requirements")
                        .arg(trainer.join("requirements-mlx.lock"));
                }
                if runtime == Runtime::Nf4 {
                    uv.arg("--with-requirements")
                        .arg(trainer.join("requirements-nf4.lock"));
                }
                uv.arg("python");
                uv
            };
            (cmd, trainer)
        };
        const ENTRY_POINT: &str =
        "import sys; sys.path.insert(0, sys.argv[1]); from grad_trainer.direct import main; main()";
        isolate(&mut cmd)
            .env("GRAD_TRAINER_DEVICE", device)
            .args(["-I", "-B", "-c", ENTRY_POINT])
            .arg(trainer);
        if offline {
            cmd.env("UV_OFFLINE", "1")
                .env("HF_HUB_OFFLINE", "1")
                .env("GRAD_OFFLINE", "1");
        }
        if metal_preview {
            cmd.arg("--metal-preview");
        }
        Ok(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workers_require_opt_in_to_share_a_saved_login_with_https_mirrors() {
        for hub in [None, Some("https://huggingface.co/")] {
            assert_eq!(worker_hub_policy(hub, None), None);
            assert_eq!(worker_hub_policy(hub, Some("1")), Some("1"));
        }
        let mirror = Some("https://huggingface.co.example.org");
        for policy in [None, Some(""), Some("1"), Some("invalid")] {
            assert_eq!(worker_hub_policy(mirror, policy), Some("1"));
        }
        assert_eq!(worker_hub_policy(mirror, Some("0")), Some("0"));
        assert_eq!(
            worker_hub_policy(Some("http://mirror"), Some("0")),
            Some("1")
        );
    }

    #[test]
    fn blank_device_selectors_use_the_next_default() {
        assert_eq!(device_selector(Some(""), None), "auto");
        assert_eq!(device_selector(Some(" "), Some("cpu")), "cpu");
        assert_eq!(device_selector(Some("cuda:1"), Some("cpu")), "cuda:1");
        assert_eq!(device_selector(None, Some(" ")), "auto");
    }

    #[test]
    fn device_ordinals_are_only_valid_on_indexed_backends() {
        for selector in [
            "bogus",
            "",
            "auto:0",
            "cpu:0",
            "mps:0",
            "cuda:",
            "cuda:+1",
            "cuda:-1",
            "cuda:0:1",
            "rocm:one",
            "xpu:4294967296",
        ] {
            assert_eq!(
                Backend::parse(selector).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "{selector}"
            );
        }
        for selector in [
            "auto", "cpu", "mps", "cuda", "cuda:1", "rocm", "rocm:2", "xpu:0",
        ] {
            assert!(Backend::parse(selector).is_ok(), "{selector}");
        }
    }

    #[test]
    fn only_installer_policy_or_grad_offline_prevents_python_provisioning() {
        let keep = |key: &str, value: &str| {
            keep_installed_python(|k| (k == key).then(|| value.to_owned()))
        };
        for key in ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"] {
            assert!(!keep(key, "1"));
        }
        for key in ["GRAD_OFFLINE", "UV_OFFLINE"] {
            assert!(keep(key, "true"));
            assert!(!keep(key, "0"));
        }
        assert!(keep("UV_PYTHON_DOWNLOADS", "never"));
        assert!(keep("UV_PYTHON_PREFERENCE", "only-system"));
    }

    #[cfg(unix)]
    #[test]
    fn triton_requires_an_interpreter_with_headers() {
        let managed = |lock, runtime, offline, probe: &str| {
            let mut uv = Command::new(probe);
            configure_python(&Setup::default(), &mut uv, lock, runtime, offline);
            assert!(!uv.get_args().any(|arg| arg == "--managed-python"));
            let forced = uv.get_envs().any(|(key, value)| {
                key == "UV_PYTHON_PREFERENCE" && value == Some("only-managed".as_ref())
            });
            forced
        };
        for lock in ["gpu", "rocm"] {
            for runtime in [Runtime::Training, Runtime::Worker, Runtime::Nf4] {
                assert!(managed(lock, runtime, false, "false"));
                assert!(!managed(lock, runtime, false, "true"));
                assert!(!managed(lock, runtime, true, "false"));
            }
            for runtime in [Runtime::Standard, Runtime::Probe, Runtime::Preview] {
                assert!(!managed(lock, runtime, false, "false"));
            }
        }
        for lock in ["cpu", "mps"] {
            assert!(!managed(lock, Runtime::Training, false, "false"));
        }
    }

    #[test]
    fn explicit_cuda_allows_driver_initialization_before_device_nodes_exist() {
        for path in [
            "/proc/driver/nvidia/version",
            "/sys/module/nvidia",
            "/dev/dxg",
        ] {
            let present = |file: &str| file == path;
            assert!(Backend::Cuda.cuda_visible(false, present));
            assert!(!Backend::Auto.cuda_visible(false, present));
            assert!(!Backend::Cuda.cuda_visible(true, present));
        }
        for backend in [Backend::Cuda, Backend::Auto] {
            assert!(backend.cuda_visible(false, |file| file == "/dev/nvidiactl"));
            assert!(!backend.cuda_visible(true, |_| true));
            assert!(!backend.cuda_visible(false, |_| false));
        }
    }

    #[test]
    fn rocm_respects_explicit_masks_before_the_cuda_fallback() {
        for mask in [Some(""), Some("-1")] {
            assert!(rocm_hidden(None, None, mask));
            assert!(rocm_hidden(mask, None, Some("0")));
            assert!(rocm_hidden(Some("0"), mask, None));
            assert!(!rocm_hidden(Some("0"), None, mask));
            assert!(!rocm_hidden(None, Some("0"), mask));
        }
        assert!(!rocm_hidden(None, None, None));
    }

    #[test]
    fn managed_locks_match_the_host_before_uv_is_needed() {
        for selector in ["cuda", "cuda:99", "rocm", "rocm:0", "xpu:0"] {
            let backend = Backend::parse(selector).unwrap();
            for runtime in [
                Runtime::Preview,
                Runtime::Probe,
                Runtime::Standard,
                Runtime::Nf4,
            ] {
                for arch in ["aarch64", "x86_64"] {
                    assert!(
                        backend.managed_lock("macos", arch, runtime).is_err(),
                        "{selector}"
                    );
                }
            }
        }
        let mac =
            |device: Backend, runtime| device.managed_lock("macos", "aarch64", runtime).unwrap();
        assert_eq!(mac(Backend::Cpu, Runtime::Preview), "cpu");
        assert_eq!(mac(Backend::Cpu, Runtime::Probe), "cpu");
        assert_eq!(mac(Backend::Auto, Runtime::Probe), "mps");
        assert_eq!(mac(Backend::Cpu, Runtime::Standard), "mps");
        assert_eq!(mac(Backend::Mps, Runtime::Preview), "mps");
        assert_eq!(mac(Backend::Auto, Runtime::Standard), "mps");
        assert_eq!(mac(Backend::Auto, Runtime::Mlx), "mps");
        assert!(Backend::Cpu
            .managed_lock("macos", "aarch64", Runtime::Mlx)
            .is_err());
        assert!(Backend::Auto
            .managed_lock("linux", "aarch64", Runtime::Mlx)
            .is_err());
        assert!(Backend::Mps
            .managed_lock("linux", "aarch64", Runtime::Preview)
            .is_err());
        assert!(Backend::Mps
            .managed_lock("macos", "x86_64", Runtime::Preview)
            .is_err());
    }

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
        for lock in ["cpu", "gpu", "mps", "rocm", "nf4", "mlx"] {
            assert!(root.join(format!("requirements-{lock}.lock")).is_file());
        }
    }
}
