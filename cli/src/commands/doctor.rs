//! `grad doctor`: fast diagnostics for config, credentials, server reachability,
//! Docker/local stack, host resources (disk, /dev/shm, GPU) and Python SDK parity.

use grad_sdk::config::{self, ConfigFile, Profile, Source, DEFAULT_BASE_URL};
use grad_sdk::{Client, Error as SdkError};
use serde::Serialize;
use serde_json::json;
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime};

use super::{auth, Ctx};
use crate::local::NativeTrainer;
use crate::oauth;
use crate::output::{mask, CliError, CliResult, EXIT_ERROR};

const CLI_VERSION: &str = env!("CARGO_PKG_VERSION");
const CMD_TIMEOUT: Duration = Duration::from_secs(5);
const MIN_DISK_GIB: f64 = 5.0;
const MIN_GPU_SHM_GIB: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Pass,
    Warn,
    Fail,
}

impl Status {
    fn icon(self) -> &'static str {
        match self {
            Status::Pass => "✓",
            Status::Warn => "!",
            Status::Fail => "✗",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub name: &'static str,
    pub status: Status,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl Check {
    fn pass(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            status: Status::Pass,
            detail: detail.into(),
            hint: None,
        }
    }

    fn warn(name: &'static str, detail: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            name,
            status: Status::Warn,
            detail: detail.into(),
            hint: Some(hint.into()),
        }
    }

    fn fail(name: &'static str, detail: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            name,
            status: Status::Fail,
            detail: detail.into(),
            hint: Some(hint.into()),
        }
    }
}

fn build_doctor_client(ctx: &Ctx) -> Result<Client, SdkError> {
    let mut b = Client::builder()
        .timeout(CMD_TIMEOUT)
        .connect_timeout(Duration::from_secs(3))
        .max_retries(0);
    if let Some(u) = &ctx.global.base_url {
        b = b.base_url(u);
    }
    if let Some(k) = &ctx.global.api_key {
        b = b.api_key(k);
    }
    if let Some(p) = &ctx.global.profile {
        b = b.profile(p);
    }
    if ctx.global.api_key.is_none() {
        if let Ok(Some(token)) = ctx.login_token() {
            b = b.cli_login_token(token);
        }
    }
    b.build()
}

fn oauth_profile_for(cfg: &config::ResolvedConfig) -> Option<Profile> {
    match &cfg.api_key_source {
        Source::Profile(pname) => cfg
            .config_path
            .as_deref()
            .and_then(|p| ConfigFile::load(p).ok())
            .and_then(|f| f.profiles.get(pname).cloned())
            .filter(|p| p.api_key.is_none() && p.has_oauth()),
        // Unset: no token yet (it will refresh); Argument: the login's token,
        // which the CLI passes itself (the SDK sends API keys only).
        Source::Unset | Source::Argument => cfg
            .config_path
            .as_deref()
            .and_then(|p| ConfigFile::load(p).ok())
            .and_then(|f| f.profiles.get(&cfg.profile).cloned())
            .filter(|p| {
                let owner =
                    config::normalize_base_url(p.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL));
                let ours = cfg.api_key.is_none() || cfg.api_key == p.access_token;
                p.api_key.is_none() && p.has_oauth() && owner == cfg.base_url && ours
            }),
        _ => None,
    }
}

fn check_config(
    client_res: &Result<Client, SdkError>,
    refresh_res: &Result<oauth::RefreshOutcome, CliError>,
) -> Check {
    let client = match client_res {
        Ok(c) => c,
        Err(e) => {
            return Check::fail(
                "config",
                e.to_string(),
                "Fix the config file (`grad config path`) or run `grad login`.",
            );
        }
    };
    let cfg = client.resolved_config();
    let oauth_profile = oauth_profile_for(cfg);
    let key_part = if let Some(ref p) = oauth_profile {
        let tok = cfg
            .api_key
            .as_deref()
            .map(mask)
            .unwrap_or_else(|| "none".into());
        let exp = oauth::expiry_summary(p, SystemTime::now());
        format!("oauth token {} ({}, {})", tok, cfg.api_key_source, exp)
    } else {
        match &cfg.api_key {
            Some(k) => format!("key {} ({})", mask(k), cfg.api_key_source),
            None => "no API key".to_string(),
        }
    };
    let path_part = cfg
        .config_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "-".into());
    let detail = format!(
        "profile '{}' · {} ({}) · {} · {}",
        cfg.profile, cfg.base_url, cfg.base_url_source, key_part, path_part
    );

    if let Err(ref e) = refresh_res {
        return Check::fail(
            "config",
            format!("{} · OAuth refresh failed: {}", detail, e.message),
            e.hint
                .clone()
                .unwrap_or_else(|| "Run `grad login` to sign in again.".into()),
        );
    }

    if let Some(path) = cfg.config_path.as_deref() {
        if let Some(warn) = auth::config_perm_warning(path) {
            return Check::warn(
                "config",
                format!("{} ({})", detail, warn),
                format!("chmod 600 {}", path.display()),
            );
        }
    }
    if cfg.api_key.is_none() && !grad_sdk::config::is_loopback(&cfg.base_url) {
        return Check::warn(
            "config",
            detail,
            "Run `grad login`, set GRADIATED_API_KEY, or `export GRADIATED_PROFILE=local`.",
        );
    }
    Check::pass("config", detail)
}

async fn check_server(client_res: &Result<Client, SdkError>) -> Check {
    let Ok(client) = client_res else {
        return Check::fail(
            "server",
            "skipped (invalid configuration)",
            "Resolve the config check above first.",
        );
    };
    let cfg = client.resolved_config();
    let is_local = grad_sdk::config::is_loopback(&cfg.base_url);

    let start = Instant::now();
    let health = match client.health().await {
        Ok(v) => v,
        Err(e) => {
            let hint = if is_local {
                "Start the local stack with `grad local up` (or check `grad local status`)."
            } else {
                "Verify --base-url / GRADIATED_BASE_URL and server reachability."
            };
            return Check::fail(
                "server",
                format!("{} unreachable: {}", cfg.base_url, e),
                hint,
            );
        }
    };
    let ms = start.elapsed().as_millis();
    let ver = health
        .get("version")
        .and_then(|v| v.as_str())
        .map(|v| format!(" (v{})", v))
        .unwrap_or_default();

    if cfg.api_key.is_none() && !is_local {
        return Check::warn(
            "server",
            format!("ready in {} ms{} (auth not checked: no API key)", ms, ver),
            "Run `grad login` or set GRADIATED_API_KEY to verify authentication.",
        );
    }

    match client.models().list().await {
        Ok(models) => {
            let mm = models
                .iter()
                .filter(|m| m.modalities.iter().any(|x| x.as_str() != "text"))
                .count();
            Check::pass(
                "server",
                format!(
                    "ready in {} ms{} · auth ok · {} models ({} multimodal)",
                    ms,
                    ver,
                    models.len(),
                    mm
                ),
            )
        }
        Err(e @ (SdkError::Authentication(_) | SdkError::PermissionDenied(_))) => Check::fail(
            "server",
            format!("ready in {} ms{}, but auth failed: {}", ms, ver, e),
            if is_local {
                "Run `export GRADIATED_PROFILE=local` or `grad local reset`."
            } else {
                "Run `grad login` or create a new key with `grad keys create`."
            },
        ),
        Err(e) if e.code() == "cloud_training_unavailable" => Check::warn(
            "server",
            format!("{} does not serve training yet", cfg.base_url),
            "Run `grad local up && export GRADIATED_PROFILE=local` for a local stack.",
        ),
        Err(e) => Check::fail(
            "server",
            format!(
                "ready in {} ms{}, but /v1/base-models failed: {}",
                ms, ver, e
            ),
            "Check server logs (`grad local logs grad-server`).",
        ),
    }
}

async fn run_cmd(bin: &str, args: &[&str]) -> Option<(bool, String)> {
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let out = tokio::time::timeout(CMD_TIMEOUT, cmd.output())
        .await
        .ok()?
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Some((out.status.success(), text))
}

async fn check_docker(targeting_local: bool, project: &str) -> Check {
    let docker = std::env::var("GRAD_DOCKER")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "docker".into());

    let Some((ok, server_ver)) =
        run_cmd(&docker, &["info", "--format", "{{.ServerVersion}}"]).await
    else {
        return Check::warn(
            "docker",
            format!("'{}' not found", docker),
            "Install Docker with Compose v2 to run `grad local up` (optional for remote servers).",
        );
    };
    if !ok || server_ver.is_empty() {
        return Check::warn(
            "docker",
            "Docker daemon is not reachable",
            "Start the Docker daemon to use `grad local up` (optional for remote servers).",
        );
    }

    let compose_ver =
        match run_cmd(&docker, &["compose", "version", "--short"]).await {
            Some((true, v)) if !v.is_empty() => v,
            _ => {
                return Check::warn(
                "docker",
                format!("Docker {} reachable, but `docker compose` v2 is missing", server_ver),
                "Install the Docker Compose v2 plugin (https://docs.docker.com/compose/install/).",
            );
            }
        };

    let running = match run_cmd(
        &docker,
        &[
            "ps",
            "--filter",
            &format!("label=com.docker.compose.project={project}"),
            "--format",
            "{{.Names}}",
        ],
    )
    .await
    {
        Some((true, out)) => out.lines().filter(|l| !l.trim().is_empty()).count(),
        _ => 0,
    };

    if running > 0 {
        Check::pass(
            "docker",
            format!(
                "Docker {} · Compose {} · {} {project} container{} running",
                server_ver,
                compose_ver,
                running,
                if running == 1 { "" } else { "s" }
            ),
        )
    } else if targeting_local {
        Check::warn(
            "docker",
            format!(
                "Docker {} · Compose {} · local stack stopped",
                server_ver, compose_ver
            ),
            "Run `grad local up` to start the local stack.",
        )
    } else {
        Check::pass(
            "docker",
            format!(
                "Docker {} · Compose {} · local stack stopped (optional)",
                server_ver, compose_ver
            ),
        )
    }
}

/// Parse `df -Pk <path>` output into `(total_kib, avail_kib)`.
fn parse_df_kib(output: &str) -> Option<(u64, u64)> {
    let line = output.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    // Filesystem 1024-blocks Used Available Capacity Mounted-on
    if cols.len() < 4 {
        return None;
    }
    let total = cols[1].parse::<u64>().ok()?;
    let avail = cols[3].parse::<u64>().ok()?;
    Some((total, avail))
}

/// Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`.
fn parse_nvidia_smi(output: &str) -> Vec<String> {
    output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let mut parts = l.splitn(2, ',').map(str::trim);
            match (parts.next(), parts.next()) {
                (Some(name), Some(mem)) if !mem.is_empty() => format!("{} ({})", name, mem),
                (Some(name), _) => name.to_string(),
                _ => l.to_string(),
            }
        })
        .collect()
}

fn evaluate_host(
    disk_avail_kib: Option<u64>,
    shm_total_kib: Option<u64>,
    gpus: &[String],
    nvidia: bool,
) -> Check {
    let mut parts = Vec::new();
    let mut hints = Vec::new();

    if let Some(kib) = disk_avail_kib {
        let gib = kib as f64 / (1024.0 * 1024.0);
        parts.push(format!("disk {:.1} GiB free", gib));
        if gib < MIN_DISK_GIB {
            hints.push(format!(
                "Free disk space (under {:.0} GiB available; model weights and checkpoints need room).",
                MIN_DISK_GIB
            ));
        }
    }

    if gpus.is_empty() {
        parts.push("GPU: CPU-only mode".into());
    } else {
        parts.push(format!("GPU: {}", gpus.join(", ")));
    }

    if let Some(kib) = shm_total_kib {
        let gib = kib as f64 / (1024.0 * 1024.0);
        parts.push(format!("/dev/shm {:.1} GiB", gib));
        if nvidia && gib < MIN_GPU_SHM_GIB {
            hints.push(
                "Colocated VLLMSampler needs >= 2 GiB /dev/shm; set `GRAD_TRAINER_SHM_SIZE=2g` (or `--shm-size=2g`).".into(),
            );
        }
    }

    let detail = if parts.is_empty() {
        "host stats unavailable".into()
    } else {
        parts.join(" · ")
    };

    if hints.is_empty() {
        Check::pass("host", detail)
    } else {
        Check::warn("host", detail, hints.join(" "))
    }
}

async fn check_host(project: &str) -> Check {
    let disk = run_cmd("df", &["-Pk", "."])
        .await
        .filter(|(ok, _)| *ok)
        .and_then(|(_, out)| parse_df_kib(&out))
        .map(|(_, avail)| avail);

    let shm = if std::path::Path::new("/dev/shm").exists() {
        run_cmd("df", &["-Pk", "/dev/shm"])
            .await
            .filter(|(ok, _)| *ok)
            .and_then(|(_, out)| parse_df_kib(&out))
            .map(|(total, _)| total)
    } else {
        None
    };

    let nvidia_bin = std::env::var("GRAD_NVIDIA_SMI")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "nvidia-smi".into());
    let mut gpus = run_cmd(
        &nvidia_bin,
        &["--query-gpu=name,memory.total", "--format=csv,noheader"],
    )
    .await
    .filter(|(ok, _)| *ok)
    .map(|(_, out)| parse_nvidia_smi(&out))
    .unwrap_or_default();

    let nvidia = !gpus.is_empty();
    let native = crate::local::native_trainer(project).await.ok().flatten();
    let mut trainer_note = "";
    match native {
        Some(NativeTrainer::Metal) => gpus.push("Apple Metal (native trainer running)".into()),
        Some(NativeTrainer::Foreground(id)) => match id.as_str() {
            "cpu" => trainer_note = " · Native trainer running on CPU",
            "unknown" => trainer_note = " · Native trainer running",
            _ => gpus.push(format!("{id} (native trainer running)")),
        },
        None if cfg!(all(target_os = "macos", target_arch = "aarch64")) => {
            gpus.push("Apple Silicon (native Metal trainer stopped)".into());
        }
        _ => {}
    }
    if std::path::Path::new("/dev/kfd").exists() {
        gpus.push("AMD /dev/kfd detected (ROCm requires CDI)".into());
    }
    let mut check = evaluate_host(disk, shm, &gpus, nvidia);
    check.detail.push_str(trainer_note);
    check
}

fn evaluate_python_sdk(found_version: Option<&str>, cli_version: &str) -> Check {
    match found_version.map(str::trim).filter(|s| !s.is_empty()) {
        None => Check::pass(
            "python_sdk",
            "not installed (optional: pip install grad-sdk)",
        ),
        Some(v) if v == cli_version => Check::pass(
            "python_sdk",
            format!("grad-sdk {} matches CLI {}", v, cli_version),
        ),
        Some(v) => Check::warn(
            "python_sdk",
            format!("grad-sdk {} differs from CLI {}", v, cli_version),
            format!("pip install --upgrade grad-sdk=={}", cli_version),
        ),
    }
}

async fn check_python_sdk() -> Check {
    let python = std::env::var("GRAD_PYTHON")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "python3".into());
    let ver = run_cmd(&python, &["-c", "import grad; print(grad.__version__)"])
        .await
        .filter(|(ok, _)| *ok)
        .map(|(_, out)| out);
    evaluate_python_sdk(ver.as_deref(), CLI_VERSION)
}

pub async fn doctor(ctx: &Ctx, project: &str) -> CliResult {
    let refresh_res = oauth::ensure_fresh_token(ctx).await;
    let client_res = build_doctor_client(ctx);
    let targeting_local = client_res
        .as_ref()
        .is_ok_and(|c| grad_sdk::config::is_loopback(&c.resolved_config().base_url));

    let cfg_check = check_config(&client_res, &refresh_res);
    let (srv_check, docker_check, host_check, py_check) = tokio::join!(
        check_server(&client_res),
        check_docker(targeting_local, project),
        check_host(project),
        check_python_sdk(),
    );
    let checks = vec![cfg_check, srv_check, docker_check, host_check, py_check];

    let pass = checks.iter().filter(|c| c.status == Status::Pass).count();
    let warn = checks.iter().filter(|c| c.status == Status::Warn).count();
    let fail = checks.iter().filter(|c| c.status == Status::Fail).count();
    let ok = fail == 0;

    let out = &ctx.out;
    out.line(format!("grad doctor (CLI v{})", CLI_VERSION));
    for c in &checks {
        out.line(format!("  {} {:<11} {}", c.status.icon(), c.name, c.detail));
        if let Some(h) = &c.hint {
            out.line(format!("      fix: {}", h));
        }
    }
    out.line(format!(
        "Summary: {} passed, {} warning{}, {} failed",
        pass,
        warn,
        if warn == 1 { "" } else { "s" },
        fail
    ));

    let payload = json!({
        "ok": ok,
        "cli_version": CLI_VERSION,
        "summary": { "pass": pass, "warn": warn, "fail": fail },
        "checks": checks,
    });

    if !ok {
        let mut err = CliError::new(
            EXIT_ERROR,
            "doctor_failed",
            format!(
                "{} diagnostic check{} failed",
                fail,
                if fail == 1 { "" } else { "s" }
            ),
        );
        err.data = Some(payload);
        return Err(err);
    }

    out.done(&payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_df_and_nvidia_smi() {
        let df = "Filesystem     1024-blocks      Used Available Capacity Mounted on\n/dev/sda1        104857600  41943040  62914560      40% /\n";
        assert_eq!(parse_df_kib(df), Some((104_857_600, 62_914_560)));
        assert_eq!(parse_df_kib("bad"), None);

        let smi = "NVIDIA H100 80GB HBM3, 81559 MiB\nNVIDIA H100 80GB HBM3, 81559 MiB\n";
        assert_eq!(
            parse_nvidia_smi(smi),
            vec![
                "NVIDIA H100 80GB HBM3 (81559 MiB)",
                "NVIDIA H100 80GB HBM3 (81559 MiB)",
            ]
        );
        assert!(parse_nvidia_smi("").is_empty());
    }

    #[test]
    fn host_warns_on_small_shm_with_gpu_and_low_disk() {
        let ok = evaluate_host(Some(20 * 1024 * 1024), Some(64 * 1024), &[], false);
        assert_eq!(ok.status, Status::Pass);
        assert!(ok.detail.contains("CPU-only mode"));

        let small_shm = evaluate_host(
            Some(20 * 1024 * 1024),
            Some(512 * 1024),
            &["NVIDIA L4 (23034 MiB)".into()],
            true,
        );
        assert_eq!(small_shm.status, Status::Warn);
        assert!(small_shm
            .hint
            .as_deref()
            .unwrap()
            .contains("GRAD_TRAINER_SHM_SIZE=2g"));

        let low_disk = evaluate_host(Some(2 * 1024 * 1024), Some(4 * 1024 * 1024), &[], false);
        assert_eq!(low_disk.status, Status::Warn);
        assert!(low_disk
            .hint
            .as_deref()
            .unwrap()
            .contains("Free disk space"));
    }

    #[test]
    fn python_sdk_parity_check() {
        assert_eq!(evaluate_python_sdk(None, "0.2.0").status, Status::Pass);
        assert_eq!(
            evaluate_python_sdk(Some("0.2.0"), "0.2.0").status,
            Status::Pass
        );
        let mismatch = evaluate_python_sdk(Some("0.1.9"), "0.2.0");
        assert_eq!(mismatch.status, Status::Warn);
        assert_eq!(
            mismatch.hint.as_deref(),
            Some("pip install --upgrade grad-sdk==0.2.0")
        );
    }
}
