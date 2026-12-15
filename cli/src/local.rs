//! One native server owns the local database, trainer and dashboard.
mod control;

use crate::cli::LocalCmd;
use crate::commands::auth::{config_path, save_profile, set_default_profile_if_unset};
use crate::commands::Ctx;
use crate::output::{CliError, CliResult};
use grad_sdk::ConfigFile;
use serde_json::json;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::time::Duration;

pub(crate) use control::running;

const LOCAL_PROFILE: &str = "local";
const DEFAULT_PORT: u16 = 18787;

pub(crate) fn data_dir() -> CliResult<PathBuf> {
    if let Some(x) = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Ok(x.join("gradiated").join("local"));
    }
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .ok_or_else(|| {
            CliError::usage("cannot find a data directory: set HOME or XDG_DATA_HOME")
        })?;
    Ok(PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("gradiated")
        .join("local"))
}

/// The profile `grad local up` and `reset` write: always `local`, whatever
/// `--profile` or GRADIATED_PROFILE selects, so they never rewrite another
/// profile's key or URL. They refuse when the selected profile, or `local`
/// itself, points at a server that isn't on this machine.
fn local_profile(ctx: &Ctx) -> CliResult<&'static str> {
    let path = crate::commands::auth::config_path()?;
    let file = grad_sdk::ConfigFile::load(&path)?;
    let selected = ctx
        .global
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty());
    for name in selected.into_iter().chain([LOCAL_PROFILE]) {
        let url = file.profiles.get(name).and_then(|p| p.base_url.as_deref());
        if let Some(url) = url.filter(|u| !grad_sdk::config::is_loopback(u)) {
            return Err(CliError::usage(format!(
                "profile '{}' points at {}, not a local stack; `grad local` only writes the '{}' profile, for a server on this machine",
                name, url, LOCAL_PROFILE
            ))
            .hint(if name == LOCAL_PROFILE {
                "Point the 'local' profile back at this machine (`grad login --profile local --base-url http://127.0.0.1:18787`) or remove it (`grad --profile local logout`)."
            } else {
                "Unset GRADIATED_PROFILE or pass --profile local."
            }));
        }
    }
    if let Some(name) = selected.filter(|n| *n != LOCAL_PROFILE) {
        ctx.out.note(format!(
            "grad local uses the '{}' profile, not '{}'",
            LOCAL_PROFILE, name
        ));
    }
    Ok(LOCAL_PROFILE)
}

fn new_key(prefix: &str) -> String {
    let mut buf = [0u8; 24];
    getrandom::getrandom(&mut buf).expect("OS random number generator unavailable");
    format!("{}{}", prefix, hex::encode(buf))
}

fn new_secrets_key() -> String {
    use base64::Engine;
    let mut buf = [0u8; 32];
    getrandom::getrandom(&mut buf).expect("OS random number generator unavailable");
    base64::engine::general_purpose::STANDARD.encode(buf)
}

fn root() -> CliResult<PathBuf> {
    Ok(data_dir()?.join("native"))
}

fn requested_port(requested: Option<u16>) -> CliResult<Option<u16>> {
    Ok(match (requested, std::env::var("GRAD_PORT")) {
        (None, Ok(raw)) if !raw.trim().is_empty() => Some(
            raw.trim()
                .parse::<u16>()
                .map_err(|_| CliError::usage("GRAD_PORT must be a port number (1-65535)"))?,
        ),
        (value, _) => value,
    })
}

fn available_port(pinned: Option<u16>) -> CliResult<u16> {
    let config = ConfigFile::load(&config_path()?)?;
    let saved = config
        .profiles
        .get(LOCAL_PROFILE)
        .and_then(|p| p.base_url.as_deref())
        .and_then(|u| url::Url::parse(u).ok())
        .and_then(|u| u.port());
    let preferred = pinned.or(saved).unwrap_or(DEFAULT_PORT);
    let bind = |p| std::net::TcpListener::bind(("127.0.0.1", p));
    if preferred != 0 && bind(preferred).is_ok() {
        return Ok(preferred);
    }
    if pinned.is_some() {
        return Err(CliError::usage(format!(
            "Cannot bind 127.0.0.1:{preferred}. Choose a free port with --port or GRAD_PORT."
        )));
    }
    Ok(bind(0)?.local_addr()?.port())
}

fn server_binary() -> CliResult<PathBuf> {
    let path = std::env::var_os("GRAD_SERVER_BIN")
        .map(PathBuf::from)
        .unwrap_or(
            std::env::current_exe()?
                .with_file_name(format!("grad-server{}", std::env::consts::EXE_SUFFIX)),
        );
    if !path.is_file() {
        return Err(CliError::usage("Install grad-server alongside grad or set GRAD_SERVER_BIN. From a checkout run cargo build -p grad-server."));
    }
    Ok(path)
}

pub async fn native(ctx: &Ctx, port: Option<u16>, device: Option<String>) -> CliResult {
    start(ctx, port, device, false, false, 180).await
}

async fn start(
    ctx: &Ctx,
    requested: Option<u16>,
    device: Option<String>,
    detach: bool,
    no_wait: bool,
    timeout: u64,
) -> CliResult {
    let profile = local_profile(ctx)?;
    let _guard = control::command_lock()?;
    let detached = detach || no_wait || ctx.out.json;
    let timeout = Duration::from_secs(timeout);
    let requested = requested_port(requested)?;
    let device = device.or_else(|| {
        std::env::var("GRAD_TRAINER_DEVICE")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    if let Some(active) = running()? {
        if !detached
            || requested.is_some_and(|p| p != active.port)
            || device
                .as_deref()
                .is_some_and(|d| d != "auto" && d != active.device)
        {
            return Err(CliError::usage(format!(
                "Grad is already running at {} on {}. Stop it with `grad local down` before restarting.",
                active.url(), active.device
            )));
        }
        return control::wait_for_start(
            ctx,
            active.pid,
            None,
            no_wait,
            timeout,
            control::startup_log(),
        )
        .await;
    }
    let executable = server_binary()?;
    let port = available_port(requested)?;
    let info = crate::direct::device_info(ctx, device.as_deref()).await?;
    let base = format!("http://127.0.0.1:{port}");
    let dir = data_dir()?;
    let root = root()?;
    // Previous installations can still need their original URL and storage
    // credentials to export data. Never modify their files or volumes.
    let legacy = !root.join("server.json").exists()
        && (dir.join("ports.json").exists() || dir.join("docker-compose.yml").exists());
    let (admin, secrets) = save_profile(profile, legacy, |p| {
        let admin = p
            .api_key
            .clone()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| new_key("grad_local_"));
        let secrets = p
            .extra
            .get("secrets_key")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(new_secrets_key);
        p.api_key = Some(admin.clone());
        p.base_url = Some(base.clone());
        p.extra.insert("secrets_key".into(), json!(secrets));
        (grad_sdk::sha256_hex(admin.as_bytes()), secrets)
    })?;
    set_default_profile_if_unset(profile)?;
    let mut cmd = std::process::Command::new(executable);
    cmd.arg("local")
        .env("HOST", "127.0.0.1")
        .env("PORT", port.to_string())
        .env_remove("DATABASE_URL")
        .env_remove("GRAD_LOCAL_DETACHED")
        .env("AUTH_MODE", "api_key")
        .env("ADMIN_API_KEY_HASH", admin)
        .env("GRAD_STORAGE_DIR", root)
        .env("GRAD_LOCAL_POSTGRES_CACHE", dir.join("postgres"))
        .env("GRAD_LOCAL_WORKER", "1")
        .env("GRAD_SECRETS_KEY", secrets)
        .env("GRAD_DEV_MODELS", "1")
        .env("MIGRATE_ON_BOOT", "true")
        .env("DEFAULT_WORKSPACE_ID", "local")
        .env("GRAD_TRAINER_DEVICE", info["id"].as_str().unwrap())
        .env("GRAD_LOCAL_DEVICE_INFO", info.to_string());
    if detached {
        return control::launch(ctx, cmd, no_wait, timeout).await;
    }
    ctx.out.note(format!(
        "Starting Grad at {base} on {} (profile local). Ctrl-C stops the server.",
        info["id"].as_str().unwrap()
    ));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cmd.exec().into())
    }
    #[cfg(not(unix))]
    if cmd.status()?.success() {
        Ok(())
    } else {
        Err(CliError::silent_exit(1))
    }
}

pub async fn local(ctx: &Ctx, action: LocalCmd) -> CliResult {
    match action {
        LocalCmd::Up {
            detach,
            device,
            port,
            no_wait,
            timeout,
        } => start(ctx, port, device, detach, no_wait, timeout).await,
        LocalCmd::Status => control::status(ctx, running()?).await,
        LocalCmd::Logs { follow, tail } => control::logs(ctx, follow, tail).await,
        LocalCmd::Down => {
            let _guard = control::command_lock()?;
            control::stop().await?;
            ctx.out.line("Grad is stopped. Local data was kept.");
            ctx.out
                .done(&json!({"running":false, "profile":LOCAL_PROFILE}))
        }
        LocalCmd::Reset { yes } => {
            local_profile(ctx)?;
            let _guard = control::command_lock()?;
            if !yes {
                if ctx.global.is_non_interactive() || !std::io::stdin().is_terminal() {
                    return Err(CliError::usage(
                        "`grad local reset` deletes local data. Pass --yes to confirm.",
                    ));
                }
                write!(
                    std::io::stderr().lock(),
                    "Delete the local database and artifacts? [y/N] "
                )?;
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                if !matches!(answer.trim(), "y" | "Y" | "yes") {
                    return Err(CliError::usage("aborted"));
                }
            }
            control::reset().await?;
            ctx.out.line(
                "Deleted the managed local database and files. Run `grad local up` to start fresh.",
            );
            ctx.out
                .done(&json!({"running":false,"profile":LOCAL_PROFILE}))
        }
    }
}
