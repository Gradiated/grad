use super::*;
use std::fs;

#[derive(Debug, PartialEq)]
pub(super) enum Device {
    Cpu,
    Metal,
    Docker { backend: &'static str, index: u32 },
}

impl Device {
    pub(super) fn requested(value: &str) -> CliResult<Self> {
        let (kind, index) = value.split_once(':').unwrap_or((value, "0"));
        match value {
            "auto" if cfg!(all(target_os = "macos", target_arch = "aarch64")) => Ok(Self::Metal),
            "auto" if Path::new("/dev/nvidia0").exists() => Self::requested("cuda"),
            "auto" if Path::new("/dev/kfd").exists() => Self::requested("rocm"),
            "auto" | "cpu" => Ok(Self::Cpu),
            "mps" => Ok(Self::Metal),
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

fn directory(args: &ComposeArgs) -> CliResult<PathBuf> {
    Ok(data_dir()?.join(format!(
        "trainer-{}",
        grad_sdk::sha256_hex(args.project_name.as_bytes())
    )))
}

pub(super) fn stop_native(args: &ComposeArgs) -> CliResult {
    let path = directory(args)?.join("generation");
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

pub(super) async fn stop_previous(ctx: &Ctx, args: &ComposeArgs, files: &[PathBuf]) -> CliResult {
    stop_native(args)?;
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
) -> CliResult {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err(CliError::usage("MPS requires native Apple Silicon macOS"));
    }
    let uv = on_path("uv")
        .ok_or_else(|| CliError::usage("Install uv to run the native Metal trainer"))?;
    let dir = directory(args)?;
    let source = dir.join("source");
    fs::create_dir_all(&source)?;
    // The CPU image carries matching trainer sources and the hashed macOS lock.
    let mut copy = compose(args, files);
    copy.args(["cp", "grad-trainer:/app/."]).arg(&source);
    let python = dir.join("venv/bin/python");
    let mut setup = vec![copy];
    if !python.exists() {
        let mut venv = tokio::process::Command::new(&uv);
        venv.args(["venv", "--python", "3.13"])
            .arg(dir.join("venv"));
        setup.push(venv);
    }
    let mut sync = tokio::process::Command::new(uv);
    sync.args(["pip", "sync", "--require-hashes", "--python"])
        .arg(&python)
        .arg(source.join("requirements-mps.lock"));
    setup.push(sync);
    let mut probe = tokio::process::Command::new(&python);
    probe
        .current_dir(&source)
        .args(["-m", "grad_trainer.devices", "mps"]);
    setup.push(probe);
    for mut cmd in setup {
        if !cmd.stdout(Stdio::null()).status().await?.success() {
            return Err(CliError::general(
                "mps_setup",
                "Native trainer setup or Metal probe failed",
            ));
        }
    }
    let marker = dir.join("generation");
    let generation = new_key("worker-");
    fs::write(&marker, &generation)?;
    let log = fs::File::create(dir.join("trainer.log"))?;
    std::process::Command::new(python)
        .current_dir(source)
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
        .env("GRAD_WORKER_KINDS", "train")
        .env("GRAD_LOCAL_WORKER_MARKER", marker)
        .env("GRAD_LOCAL_WORKER_GENERATION", generation)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?;
    Ok(())
}

pub(super) async fn docker(
    args: &ComposeArgs,
    files: &mut Vec<PathBuf>,
    env: &[(&str, String)],
    backend: &str,
    index: u32,
    build: bool,
    tag: &str,
) -> CliResult {
    let dir = directory(args)?;
    fs::create_dir_all(&dir)?;
    let path = dir.join("device.yaml");
    let allocation = if backend == "rocm" {
        if !valid_tag(tag) {
            return Err(CliError::usage("Invalid trainer image tag"));
        }
        #[cfg(unix)]
        let group = {
            use std::os::unix::fs::MetadataExt;
            fs::metadata("/dev/kfd")
                .map(|m| format!("group_add: ['{}']\n    ", m.gid()))
                .unwrap_or_default()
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
    fs::write(&path, format!("services:\n  grad-trainer-gpu:\n    {allocation}\n    environment:\n      GRAD_DEV_MODELS: '1'\n      GRAD_WORKER_KINDS: train\n      GRAD_TRAINER_DEVICE: {backend}\n"))?;
    files.push(path.clone());
    let mut probe = compose(args, files);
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
        files.pop();
        fs::remove_file(&path)?;
        return Err(CliError::general("gpu_probe", "GPU container probe failed"));
    }
    let mut up = compose(args, files);
    up.envs(env.iter().cloned())
        .args(["up", "-d", "--no-deps", "grad-trainer-gpu"]);
    if !up.stdout(Stdio::null()).status().await?.success() {
        files.pop();
        fs::remove_file(&path)?;
        return Err(CliError::general(
            "gpu_start",
            "GPU trainer failed to start",
        ));
    }
    Ok(())
}

#[test]
fn explicit_devices() {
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
