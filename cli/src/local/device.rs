use super::*;
use std::fs;

#[derive(Debug, PartialEq)]
pub(super) enum Device {
    Cpu,
    Metal,
    Docker { backend: &'static str, index: u32 },
}

impl Device {
    pub(super) fn label(&self) -> String {
        match self {
            Self::Cpu => "CPU".into(),
            Self::Metal => "Metal".into(),
            Self::Docker {
                backend: "rocm",
                index,
            } => format!("ROCm:{index}"),
            Self::Docker { index, .. } => format!("CUDA:{index}"),
        }
    }

    pub(super) fn requested(value: &str) -> CliResult<Self> {
        let (kind, index) = value.split_once(':').unwrap_or((value, "0"));
        match value {
            "auto" if cfg!(all(target_os = "macos", target_arch = "aarch64")) => Ok(Self::Metal),
            "auto" if Path::new("/dev/nvidia0").exists() => Self::requested("cuda"),
            "auto" if Path::new("/dev/kfd").exists() => Self::requested("rocm"),
            "auto" | "cpu" => Ok(Self::Cpu),
            "mps" if cfg!(all(target_os = "macos", target_arch = "aarch64")) => Ok(Self::Metal),
            "mps" => Err(CliError::usage("MPS requires native Apple Silicon macOS")),
            _ if kind == "xpu" => {
                let index = index
                    .parse::<u32>()
                    .map_err(|_| CliError::usage("Invalid GPU index"))?;
                Err(CliError::usage(format!(
                    "For Intel XPU, set GRAD_TRAINER_PYTHON to a Python with XPU-enabled PyTorch and use `grad local up --native-trainer --device xpu:{index}`."
                )))
            }
            _ if matches!(kind, "cuda" | "rocm") => Ok(Self::Docker {
                backend: if kind == "cuda" { "cuda" } else { "rocm" },
                index: index
                    .parse()
                    .map_err(|_| CliError::usage("Invalid GPU index"))?,
            }),
            _ => Err(CliError::usage(
                "GRAD_TRAINER_DEVICE accepts auto, cpu, mps, cuda[:index] or rocm[:index]",
            )),
        }
    }
}

pub(super) fn directory(args: &ComposeArgs) -> CliResult<PathBuf> {
    project_directory(&args.project_name)
}

pub(super) fn project_directory(project: &str) -> CliResult<PathBuf> {
    Ok(data_dir()?.join(format!(
        "trainer-{}",
        grad_sdk::sha256_hex(project.as_bytes())
    )))
}

// A process-held lock disappears on every exit, including watchdog exits.
#[cfg(unix)]
pub(super) fn alive(dir: &Path) -> bool {
    use rustix::fs::{flock, FlockOperation};
    let Ok(file) = fs::File::open(dir.join("active")) else {
        return false;
    };
    flock(file, FlockOperation::NonBlockingLockShared) == Err(rustix::io::Errno::WOULDBLOCK)
}

#[cfg(not(unix))]
pub(super) fn alive(_: &Path) -> bool {
    false
}

#[derive(Debug, PartialEq)]
pub(crate) enum NativeTrainer {
    Metal,
    Foreground(String),
}

impl NativeTrainer {
    fn from_marker(marker: &str) -> Self {
        match marker.strip_prefix("foreground-") {
            // Previous foreground generations did not record the device.
            Some(rest) => Self::Foreground(
                rest.split_once('/')
                    .map_or("unknown", |(id, _)| id)
                    .to_owned(),
            ),
            None => Self::Metal,
        }
    }
}

pub(crate) async fn native_trainer(project: &str) -> CliResult<Option<NativeTrainer>> {
    let dir = project_directory(project)?;
    if alive(&dir) || legacy_worker(&dir).await {
        let marker = fs::read_to_string(dir.join("generation")).unwrap_or_default();
        return Ok(Some(NativeTrainer::from_marker(&marker)));
    }
    Ok(None)
}

pub(super) async fn stop_native(args: &ComposeArgs) -> CliResult {
    drain(&directory(args)?).await
}

// Pre-lock builds wrote a PID. Only wait for this project's worker,
// since a stale PID can belong to a different process after a reboot.
async fn legacy_worker(dir: &Path) -> bool {
    let Some(pid) = fs::read_to_string(dir.join("active"))
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|id| *id > 1)
    else {
        return false;
    };
    // Framework Python can change its executable path. Match the module
    // and the project directory independently. Never signal a saved PID.
    if !tokio::process::Command::new("/bin/ps")
        .args(["-ww", "-p", &pid.to_string(), "-o", "args="])
        .output()
        .await
        .is_ok_and(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout)
                    .trim_end()
                    .ends_with(" -m grad_trainer.worker")
        })
    {
        return false;
    }
    let source = dir.join("source");
    #[cfg(target_os = "macos")]
    return tokio::process::Command::new("/usr/sbin/lsof")
        .args(["-a", "-p", &pid.to_string(), "-d", "cwd", "-t", "--"])
        .arg(source)
        .output()
        .await
        .is_ok_and(|out| out.status.success() && !out.stdout.is_empty());

    #[cfg(not(target_os = "macos"))]
    fs::canonicalize(source)
        .is_ok_and(|cwd| fs::read_link(format!("/proc/{pid}/cwd")).is_ok_and(|path| path == cwd))
}

async fn drain(dir: &Path) -> CliResult {
    let path = dir.join("generation");
    // A changed generation stops a worker. Keep foreground ownership visible
    // until it releases the lock, so concurrent status and logs stay accurate.
    let retiring = match fs::read_to_string(&path) {
        Ok(value) if value.starts_with("foreground-") => {
            use std::io::Write;
            fs::OpenOptions::new()
                .append(true)
                .open(&path)?
                .write_all(b"-stopping")?;
            Some(format!("{value}-stopping"))
        }
        Ok(_) => {
            fs::remove_file(&path)?;
            None
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    let deadline = Instant::now() + Duration::from_secs(40);
    while alive(dir) || legacy_worker(dir).await {
        if Instant::now() >= deadline {
            return Err(CliError::general("trainer_drain", "Native trainer did not drain within 40 seconds. Grad did not stop the stack. Let the worker finish before retrying."));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    if let Some(value) = retiring {
        if fs::read_to_string(&path).is_ok_and(|v| v == value) {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

pub(super) async fn stop_docker(ctx: &Ctx, args: &ComposeArgs, files: &[PathBuf]) -> CliResult {
    let path = directory(args)?.join("device.yaml");
    if path.exists() {
        let mut stop = compose_all(args, files);
        stop.args(["stop", "grad-trainer-gpu"]);
        run_with(ctx, stop, "stop", true).await?;
        fs::remove_file(path)?;
    }
    Ok(())
}

pub(super) async fn metal(
    args: &ComposeArgs,
    files: &[PathBuf],
    ports: Ports,
    keys: &LocalKeys,
    attached: bool,
) -> CliResult {
    let uv = on_path("uv")
        .ok_or_else(|| CliError::usage("Install uv to run the native Metal trainer"))?;
    let dir = directory(args)?;
    let output = compose(args, files)
        .args(["ps", "-q", "grad-trainer"])
        .output()
        .await?;
    if !output.status.success() || output.stdout.is_empty() {
        return Err(CliError::general(
            "mps_source",
            "Could not identify the running trainer image",
        ));
    }
    let parent = if attached { std::process::id() } else { 0 };
    let kinds = std::env::var("GRAD_WORKER_KINDS")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| "train,trainer".into());
    let identity = format!(
        "{}-{}-{}-{}-{parent}:",
        grad_sdk::sha256_hex(&output.stdout),
        grad_sdk::sha256_hex(kinds.as_bytes()),
        ports.api,
        ports.s3
    );
    let marker = dir.join("generation");
    if alive(&dir) && fs::read_to_string(&marker).is_ok_and(|value| value.starts_with(&identity)) {
        return Ok(());
    }
    drain(&dir).await?;
    let mut copy = compose(args, files);
    copy.args(["cp", "grad-trainer:/app/."]);
    prepare_metal(&dir, copy, &uv).await?;
    let generation = new_key(&identity);
    fs::write(&marker, &generation)?;
    let log = fs::File::create(dir.join("trainer.log"))?;
    let mut child = std::process::Command::new(dir.join("venv/bin/python"))
        .current_dir(dir.join("source"))
        .env("GRAD_LOCAL_PARENT_PID", parent.to_string())
        .args(["-m", "grad_trainer.worker"])
        .env("GRAD_SERVER_URL", url(ports.api))
        .env_remove("GRAD_WORKER_TOKEN")
        .env_remove("GRAD_WORKER_TOKEN_FILE")
        .env_remove("PYTHONPATH")
        .env("TRAINER_API_KEY", &keys.trainer)
        .env("GRAD_LOCAL_STORAGE_PORT", ports.s3.to_string())
        .env("GRAD_DATASET_REMOTE_READS", "0")
        .env("GRAD_TRAINER_DEVICE", "mps")
        .env("GRAD_DEV_MODELS", "1")
        .env("GRAD_WORKER_KINDS", kinds)
        .env("GRAD_LOCAL_WORKER_MARKER", &marker)
        .env("GRAD_LOCAL_WORKER_GENERATION", &generation)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?;
    let deadline = Instant::now() + Duration::from_secs(120);
    while !alive(&dir) {
        let exited = child.try_wait()?.is_some();
        if exited || Instant::now() >= deadline {
            if !exited {
                // Only this unready child belongs to this startup attempt.
                let _ = child.kill();
                child.wait()?;
            }
            if fs::read_to_string(&marker).is_ok_and(|value| value == generation) {
                fs::remove_file(&marker)?;
            }
            return Err(CliError::general(
                "mps_start",
                format!(
                    "Native trainer failed to start. Check {}",
                    dir.join("trainer.log").display()
                ),
            ));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    if attached {
        std::thread::spawn(move || {
            let _ = child.wait();
        });
    }
    Ok(())
}

async fn prepare_metal(dir: &Path, mut copy: tokio::process::Command, uv: &Path) -> CliResult {
    let source = dir.join("source");
    if source.exists() {
        fs::remove_dir_all(&source)?;
    }
    fs::create_dir_all(&source)?;
    // The CPU image carries matching trainer sources and the hashed macOS lock.
    copy.arg(&source);
    if !copy.stdout(Stdio::null()).status().await?.success()
        || !source.join("requirements-mps.lock").is_file()
        || !source.join("grad_trainer/devices.py").is_file()
    {
        return Err(CliError::general(
            "mps_source",
            "Trainer image lacks native Metal support",
        ));
    }
    // Protocol 1 requires both a readiness lock and bounded shutdown.
    if !fs::read_to_string(source.join("grad_trainer/LOCAL_WORKER_PROTOCOL"))
        .is_ok_and(|version| version.trim() == "1")
    {
        return Err(CliError::general("mps_protocol",
            "Incompatible Metal worker. Use a trainer image matching this CLI (local worker protocol 1)."));
    }
    let python = dir.join("venv/bin/python");
    let mut setup = Vec::new();
    if !python.exists() {
        let mut venv = tokio::process::Command::new(uv);
        venv.args(["venv", "--python", "3.13"])
            .arg(dir.join("venv"));
        setup.push(venv);
    }
    let lock = source.join("requirements-mps.lock");
    let digest = grad_sdk::sha256_hex(&fs::read(&lock)?);
    let stamp = dir.join("venv/.grad-mps-lock");
    let install = !python.exists() || fs::read_to_string(&stamp).ok().as_ref() != Some(&digest);
    if install {
        if stamp.exists() {
            fs::remove_file(&stamp)?;
        }
        let mut sync = tokio::process::Command::new(uv);
        sync.args(["pip", "sync", "--require-hashes", "--python"])
            .arg(&python)
            .arg(lock);
        setup.push(sync);
    }
    let mut probe = tokio::process::Command::new(&python);
    probe
        .current_dir(&source)
        .env_remove("PYTHONPATH")
        .args(["-m", "grad_trainer.devices", "mps"]);
    setup.push(probe);
    for mut cmd in setup {
        let output = cmd.output().await?;
        if !output.status.success() {
            let _ = fs::remove_file(&stamp);
            return Err(CliError::general(
                "mps_setup",
                format!(
                    "Native trainer setup or Metal probe failed: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                ),
            ));
        }
    }
    if install {
        fs::write(stamp, digest)?;
    }
    Ok(())
}

// Compose ps also returns temporary probes. Only manage the project service.
pub(super) async fn gpu_containers(args: &ComposeArgs) -> Option<Vec<(String, String)>> {
    let output = tokio::process::Command::new(docker_bin())
        .args([
            "ps",
            "--format",
            r#"{{.ID}} {{.State}} {{.Label "com.docker.compose.config-hash"}}"#,
            "--filter",
            &format!("label=com.docker.compose.project={}", args.project_name),
            "--filter",
            "label=com.docker.compose.service=grad-trainer-gpu",
            "--filter",
            "label=com.docker.compose.oneoff=False",
            "--filter",
            "status=running",
            "--filter",
            "status=restarting",
        ])
        .output()
        .await
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|row| {
                let mut fields = row.split_whitespace();
                let id = fields.next()?;
                // Restarting containers still need stop controls, but cannot
                // prove that a reservation works.
                let hash = match fields.next() {
                    Some("running") => fields.next().unwrap_or_default(),
                    _ => "",
                };
                Some((id.to_owned(), hash.to_owned()))
            })
            .collect(),
    )
}

// A mutable tag can point at new local bytes without changing the Compose hash.
async fn same_local_image(id: &str) -> bool {
    let inspect = async |args: &[&str]| {
        let out = tokio::process::Command::new(docker_bin())
            .args(args)
            .output()
            .await
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };
    let Some(container) = inspect(&[
        "container",
        "inspect",
        "--format",
        "{{.Image}} {{.Config.Image}}",
        id,
    ])
    .await
    else {
        return false;
    };
    let Some((digest, image)) = container.split_once(' ') else {
        return false;
    };
    inspect(&["image", "inspect", "--format", "{{.Id}}", image])
        .await
        .as_deref()
        == Some(digest)
}

// Exercise Docker's allocation with the already-local CPU trainer before
// pulling or building a GPU image. Presence of /dev/kfd alone includes APUs.
async fn check_runtime(
    args: &ComposeArgs,
    files: &[PathBuf],
    env: &[(&str, String)],
    backend: &str,
    index: u32,
) -> CliResult {
    let images = compose_all(args, files)
        .envs(env.iter().cloned())
        .args(["images", "-q", "grad-trainer"])
        .output()
        .await?;
    let image = String::from_utf8_lossy(&images.stdout);
    if !images.status.success() || image.trim().is_empty() {
        return Err(CliError::general(
            "trainer_image",
            "Could not identify the local CPU trainer image for the GPU runtime check",
        ));
    }
    let mut run = tokio::process::Command::new(docker_bin());
    run.args([
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--entrypoint",
        "python",
    ]);
    if backend == "rocm" {
        run.arg("--device").arg(format!("amd.com/gpu={index}"));
    } else {
        run.arg("--gpus").arg(format!("device={index}"));
    }
    if !run
        .args([image.trim(), "-V"])
        .stdout(Stdio::null())
        .status()
        .await?
        .success()
    {
        return Err(CliError::general(
            "gpu_runtime",
            format!("Docker could not allocate {backend}:{index}"),
        ));
    }
    Ok(())
}

pub(super) async fn docker(
    args: &ComposeArgs,
    files: &[PathBuf],
    env: &[(&str, String)],
    gpu: (&str, u32),
    auto: bool,
    build: bool,
    tag: &str,
) -> CliResult {
    let dir = directory(args)?;
    fs::create_dir_all(&dir)?;
    let path = dir.join("device.yaml");
    let (backend, index) = gpu;
    if !valid_tag(tag) {
        return Err(CliError::usage("Invalid trainer image tag"));
    }
    let allocation = if backend == "rocm" {
        #[cfg(unix)]
        let group = {
            use std::os::unix::fs::MetadataExt;
            let mut groups = std::collections::BTreeSet::new();
            if let Ok(meta) = fs::metadata("/dev/kfd") {
                groups.insert(meta.gid());
            }
            if let Ok(nodes) = fs::read_dir("/dev/dri") {
                for node in nodes
                    .flatten()
                    .filter(|n| n.file_name().to_string_lossy().starts_with("renderD"))
                {
                    if let Ok(meta) = node.metadata() {
                        groups.insert(meta.gid());
                    }
                }
            }
            if groups.is_empty() {
                String::new()
            } else {
                let gids: Vec<_> = groups.iter().map(u32::to_string).collect();
                format!("group_add: {}\n    ", json!(gids))
            }
        };
        #[cfg(not(unix))]
        let group = "";
        let image = if build {
            "build:\n      target: rocm".to_string()
        } else {
            format!("image: docker.io/gradiated/grad-trainer:{tag}-rocm")
        };
        format!("{group}{image}\n    deploy: !reset null\n    devices: [\"amd.com/gpu={index}\"]")
    } else {
        format!("deploy:\n      resources:\n        reservations:\n          devices: !override [{{driver: nvidia, device_ids: ['{index}'], capabilities: [gpu]}}]")
    };
    // The base service owns worker kinds. Keep custom Compose restrictions intact.
    let staged = dir.join("device.next.yaml");
    let overlay = format!("# trainer {tag}\nservices:\n  grad-trainer-gpu:\n    {allocation}\n    environment:\n      GRAD_DEV_MODELS: '1'\n      GRAD_TRAINER_DEVICE: {backend}\n");
    let previous = gpu_containers(args).await;
    let result = async {
        fs::write(&staged, &overlay)?;
        let mut candidate = files.to_vec();
        candidate.push(staged.clone());
        // Compose hashes the resolved service, including image overrides.
        // An unavailable hash must never authorize reuse or partial recovery.
        let config = compose_all(args, &candidate)
            .envs(env.iter().cloned())
            .args(["config", "--hash", "grad-trainer-gpu"])
            .output().await?;
        let hash = String::from_utf8_lossy(&config.stdout);
        let expected = hash.lines().find_map(|line| line.strip_prefix("grad-trainer-gpu "))
            .filter(|value| config.status.success() && !value.is_empty());
        let reuse = match previous.as_deref() {
            Some([(id, label)]) if auto && !build && Some(label.as_str()) == expected
                && fs::read_to_string(&path).is_ok_and(|saved| saved == overlay) => same_local_image(id).await,
            _ => false,
        };
        if auto && !reuse {
            check_runtime(args, files, env, backend, index).await?;
        }
        if !reuse {
            let mut probe = compose(args, &candidate);
            probe
                .envs(env.iter().cloned())
                .args(["run", "--rm", "--no-deps"]);
            if build {
                probe.arg("--build");
            }
            probe.args([
                "grad-trainer-gpu",
                "python",
                "-m",
                "grad_trainer.devices",
                backend,
            ]);
            if !probe.stdout(Stdio::null()).status().await?.success() {
                return Err(CliError::general("gpu_probe", "GPU container probe failed"));
            }
        }
        let mut up = compose(args, &candidate);
        up.envs(env.iter().cloned())
            .args(["up", "-d", "--no-deps", "grad-trainer-gpu"]);
        let started = up.stdout(Stdio::null()).status().await?.success();
        if !started {
            // Compose can fail after replacing the service. Only publish the
            // candidate if a new container actually survived that failure.
            let current = gpu_containers(args).await;
            if !matches!((previous.as_deref(), current.as_deref()),
                (Some(old), Some([(id, label)])) if old.len() <= 1 && !old.iter().any(|(before, _)| before == id) && Some(label.as_str()) == expected)
            {
                return Err(CliError::general(
                    "gpu_start",
                    "GPU trainer failed to start",
                ));
            }
        }
        if let Err(error) = fs::rename(&staged, &path) {
            // Do not leave an untracked worker after a successful Compose up.
            let _ = compose(args, &candidate)
                .envs(env.iter().cloned())
                .args(["stop", "grad-trainer-gpu"])
                .status()
                .await;
            return Err(error.into());
        }
        if !started {
            return Err(CliError::general(
                "gpu_start",
                "Compose reported an error after replacing the GPU container",
            ));
        }
        Ok(())
    }
    .await;
    if result.is_err() {
        let _ = fs::remove_file(staged);
    }
    result
}

#[test]
fn explicit_devices() {
    for (name, label) in [("cpu", "CPU"), ("cuda", "CUDA:0"), ("rocm:2", "ROCm:2")] {
        assert_eq!(Device::requested(name).unwrap().label(), label);
    }
    assert_eq!(Device::Metal.label(), "Metal");
    assert_eq!(Device::requested("cpu").unwrap(), Device::Cpu);
    assert_eq!(
        Device::requested("rocm:2").unwrap(),
        Device::Docker {
            backend: "rocm",
            index: 2
        }
    );
    for bad in ["mps:1", "cuda:-1", "cuda:all", "bad"] {
        assert!(Device::requested(bad).is_err());
    }
}

#[cfg(unix)]
#[tokio::test]
async fn native_setup_is_clean_and_waits_for_drain() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(new_key("grad-native-"));
    let source = dir.join("source");
    fs::create_dir_all(source.join("grad_trainer")).unwrap();
    fs::write(source.join("requirements-mps.lock"), "old").unwrap();
    fs::write(source.join("grad_trainer/devices.py"), "old").unwrap();
    let uv = dir.join("uv");
    fs::write(
        &uv,
        r#"#!/bin/sh
set -e
if [ "$1" = venv ]; then
  mkdir -p "$4/bin"
  ln -s /bin/true "$4/bin/python"
else
  test "$1 $2 $3" = "pip sync --require-hashes"
fi
"#,
    )
    .unwrap();
    fs::set_permissions(&uv, fs::Permissions::from_mode(0o755)).unwrap();
    let old = tokio::process::Command::new("/bin/true");
    assert!(prepare_metal(&dir, old, &uv).await.is_err());
    let mut copy = tokio::process::Command::new("sh");
    copy.args(["-c", r#"mkdir -p "$1/grad_trainer" && touch "$1/requirements-mps.lock" "$1/grad_trainer/devices.py""#, "copy"]);
    assert!(prepare_metal(&dir, copy, &uv).await.is_err());
    assert!(!dir.join("venv").exists());
    let compatible = || {
        let mut compatible = tokio::process::Command::new("sh");
        compatible.args(["-c", r#"mkdir -p "$1/grad_trainer" && touch "$1/requirements-mps.lock" "$1/grad_trainer/devices.py" && echo 1 > "$1/grad_trainer/LOCAL_WORKER_PROTOCOL""#, "copy"]);
        compatible
    };
    prepare_metal(&dir, compatible(), &uv).await.unwrap();
    // A cached install still runs the probe, without invoking uv.
    prepare_metal(&dir, compatible(), Path::new("/bin/false"))
        .await
        .unwrap();
    fs::write(dir.join("venv/.grad-mps-lock"), "outdated").unwrap();
    assert!(prepare_metal(&dir, compatible(), Path::new("/bin/false"))
        .await
        .is_err());
    assert!(!dir.join("venv/.grad-mps-lock").exists());
    let marker = dir.join("generation");
    fs::write(&marker, "active").unwrap();
    let active = dir.join("active");
    fs::write(&active, std::process::id().to_string()).unwrap();
    assert!(!alive(&dir));
    assert!(!legacy_worker(&dir).await);
    // A reused PID in the same project is insufficient.
    let mut unrelated = std::process::Command::new("/bin/cat")
        .current_dir(&source)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    fs::write(&active, unrelated.id().to_string()).unwrap();
    assert!(!legacy_worker(&dir).await);
    unrelated.wait().unwrap();
    // Even an identical command in another project's directory must not block shutdown.
    let mut old = std::process::Command::new("/bin/sh")
        .args(["-c", "read line", "python", "-m", "grad_trainer.worker"])
        .current_dir(&source)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    fs::write(&active, old.id().to_string()).unwrap();
    assert!(legacy_worker(&dir).await);
    let other = dir.join("other");
    fs::create_dir_all(other.join("source")).unwrap();
    fs::copy(&active, other.join("active")).unwrap();
    assert!(!legacy_worker(&other).await);
    old.wait().unwrap();
    assert!(!legacy_worker(&dir).await);
    let lock = fs::File::open(&active).unwrap();
    rustix::fs::flock(&lock, rustix::fs::FlockOperation::LockExclusive).unwrap();
    assert!(alive(&dir));
    let finished = tokio::spawn(async move {
        while marker.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        drop(lock);
    });
    drain(&dir).await.unwrap();
    assert!(!alive(&dir));
    finished.await.unwrap();
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn auto_checks_runtime_before_probe_and_reuses_running_gpu() {
    use std::os::unix::fs::PermissionsExt;
    if std::env::var_os("GRAD_TEST_GPU_CHILD").is_none() {
        let root = std::env::temp_dir().join(new_key("gpu-runtime-"));
        fs::create_dir_all(&root).unwrap();
        let shim = root.join("docker");
        fs::write(
            &shim,
            r#"#!/bin/sh
case "$*" in
  "ps --format"*) if test -f "$HOME/running"; then echo abc123 "$(cat "$HOME/running")" original; fi ;;
  "container inspect "*) echo "sha256:old trainer:main" ;;
  "image inspect "*) if test -f "$HOME/updated"; then echo sha256:new; else echo sha256:old; fi ;;
  *"config --hash grad-trainer-gpu") echo grad-trainer-gpu "${GRAD_TRAINER_GPU_IMAGE:-original}" ;;
  *"images -q grad-trainer") if ! test -f "$HOME/missing"; then echo cpu-image; fi ;;
  "run --rm --pull=never"*"--device amd.com/gpu=0 cpu-image -V") test -f "$HOME/ready" ;;
  "run --rm --pull=never"*"--gpus device=0 cpu-image -V") test -f "$HOME/ready" ;;
  *"grad_trainer.devices cuda") echo probe >> "$HOME/probes" ;;
  *"up -d --no-deps grad-trainer-gpu") echo running > "$HOME/running" ;;
  *) exit 1 ;;
esac
"#,
        )
        .unwrap();
        fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("auto_checks_runtime_before_probe_and_reuses_running_gpu")
            .env("GRAD_TEST_GPU_CHILD", "1")
            .env_remove("GRAD_TRAINER_GPU_IMAGE")
            .env("HOME", &root)
            .env("XDG_DATA_HOME", &root)
            .env("GRAD_DOCKER", shim)
            .status()
            .unwrap();
        fs::remove_dir_all(root).unwrap();
        assert!(status.success());
        return;
    }
    let root = PathBuf::from(std::env::var_os("HOME").unwrap());
    let args = ComposeArgs {
        project_name: "test".into(),
        file: vec![],
    };
    assert!(docker(&args, &[], &[], ("rocm", 0), true, false, "main")
        .await
        .is_err());
    let up = || docker(&args, &[], &[], ("cuda", 0), true, false, "main");
    fs::write(root.join("missing"), "").unwrap();
    assert_eq!(up().await.unwrap_err().code, "trainer_image");
    fs::remove_file(root.join("missing")).unwrap();
    assert_eq!(up().await.unwrap_err().code, "gpu_runtime");
    assert!(!root.join("probes").exists());
    fs::write(root.join("ready"), "").unwrap();
    up().await.unwrap();
    fs::remove_file(root.join("ready")).unwrap();
    up().await.unwrap();
    fs::write(root.join("running"), "restarting").unwrap();
    assert!(up().await.is_err());
    fs::write(root.join("running"), "running").unwrap();
    fs::write(root.join("updated"), "").unwrap();
    assert!(up().await.is_err());
    fs::remove_file(root.join("updated")).unwrap();
    fs::write(root.join("ready"), "").unwrap();
    docker(
        &args,
        &[],
        &[("GRAD_TRAINER_GPU_IMAGE", "changed".into())],
        ("cuda", 0),
        true,
        false,
        "main",
    )
    .await
    .unwrap();
    assert_eq!(
        fs::read_to_string(root.join("probes")).unwrap(),
        "probe\nprobe\n"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn native_worker_reuses_generation_and_drains_on_shutdown() {
    use std::os::unix::fs::PermissionsExt;
    // Isolate PATH, Docker and the data directory from concurrent tests.
    if std::env::var_os("GRAD_TEST_NATIVE_CHILD").is_none() {
        let root = std::env::temp_dir().join(new_key("native-worker-"));
        fs::create_dir_all(&root).unwrap();
        for (name, script) in [
            (
                "docker",
                r#"case "$*" in
              *"ps -q"*) echo container ;;
              *"cp "*) for dest do :; done
                mkdir -p "$dest/grad_trainer"
                touch "$dest/requirements-mps.lock" "$dest/grad_trainer/devices.py"
                echo 1 > "$dest/grad_trainer/LOCAL_WORKER_PROTOCOL" ;;
              *) exit 1 ;;
            esac"#,
            ),
            (
                "uv",
                r#"if [ "$1" = venv ]; then
              mkdir -p "$4/bin"
              cp "$HOME/worker" "$4/bin/python"
            fi"#,
            ),
            (
                "worker",
                r#"[ "$2" = grad_trainer.devices ] && exit 0
            test "$2" = grad_trainer.worker
            test "$GRAD_TRAINER_DEVICE" = mps
            test "$GRAD_WORKER_KINDS" = "${EXPECTED_KINDS:-train,trainer}"
            test "$GRAD_LOCAL_STORAGE_PORT" = 18786
            test "$(cat "$GRAD_LOCAL_WORKER_MARKER")" = "$GRAD_LOCAL_WORKER_GENERATION"
            exec python3 -c '
import fcntl, os, pathlib, time
marker = pathlib.Path(os.environ["GRAD_LOCAL_WORKER_MARKER"])
with marker.with_name("active").open("w") as f:
    marker.with_name("test-pid").write_text(str(os.getpid()))
    fcntl.flock(f, fcntl.LOCK_EX)
    for _ in range(200):
        if not marker.exists(): break
        time.sleep(0.05)
' "#,
            ),
        ] {
            let path = root.join(name);
            fs::write(&path, format!("#!/bin/sh\nset -e\n{script}\n")).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("native_worker_reuses_generation_and_drains_on_shutdown")
            .env("GRAD_TEST_NATIVE_CHILD", "1")
            .env_remove("GRAD_WORKER_KINDS")
            .env_remove("EXPECTED_KINDS")
            .env("XDG_CONFIG_HOME", &root)
            .env("HOME", &root)
            .env("XDG_DATA_HOME", &root)
            .env("GRAD_DOCKER", root.join("docker"))
            .env("PATH", format!("{}:/usr/bin:/bin", root.display()))
            .status()
            .unwrap();
        fs::remove_dir_all(root).unwrap();
        assert!(status.success());
        return;
    }
    let args = ComposeArgs {
        file: vec![],
        project_name: "test".into(),
    };
    let keys = ensure_keys("local", "http://localhost").unwrap();
    let pid = directory(&args).unwrap().join("test-pid");
    metal(&args, &[], DEFAULT_PORTS, &keys, true).await.unwrap();
    let first = fs::read_to_string(&pid).unwrap();
    metal(&args, &[], DEFAULT_PORTS, &keys, true).await.unwrap();
    assert_eq!(fs::read_to_string(&pid).unwrap(), first);
    // A narrower scope must replace the worker even with the same container.
    std::env::set_var("GRAD_WORKER_KINDS", "train");
    std::env::set_var("EXPECTED_KINDS", "train");
    metal(&args, &[], DEFAULT_PORTS, &keys, true).await.unwrap();
    assert_ne!(fs::read_to_string(&pid).unwrap(), first);
    // A failed second lookup must still leave the first worker visible to mprocs.
    fs::remove_file(std::env::var_os("GRAD_DOCKER").unwrap()).unwrap();
    assert!(metal(&args, &[], DEFAULT_PORTS, &keys, true).await.is_err());
    assert_eq!(
        native_trainer(&args.project_name).await.unwrap(),
        Some(NativeTrainer::Metal)
    );
    stop_native(&args).await.unwrap();
    assert!(native_trainer(&args.project_name).await.unwrap().is_none());
}
