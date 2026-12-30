//! Resolve the local workspace at the SDK boundary. File-only operations never
//! need the loopback API, a Python interpreter or a configured profile.
mod control;
use crate::{
    cli::{Command, Global},
    commands::{auth::config_path, Ctx},
    output::{CliError, CliResult},
};
pub(crate) use control::running;
use grad_sdk::{
    config::{self, Profile},
    Client, ConfigFile,
};
use serde_json::json;
use std::path::PathBuf;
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

fn new_key(prefix: &str) -> String {
    let mut buf = [0u8; 24];
    getrandom::getrandom(&mut buf).expect("OS random number generator unavailable");
    format!("{}{}", prefix, hex::encode(buf))
}

fn root() -> CliResult<PathBuf> {
    Ok(data_dir()?.join("workspace"))
}

/// Read just the schema of a stopped workspace. Never initialize or migrate it.
pub(crate) fn check_database() -> CliResult {
    let path = root()?.join("workspace.sqlite3");
    if !path.try_exists()? {
        return Ok(());
    }
    if !path.is_file() {
        return Err(CliError::usage(format!(
            "Expected a SQLite file at {}.",
            path.display()
        )));
    }
    let check = || -> rusqlite::Result<()> {
        let db = rusqlite::Connection::open_with_flags(
            &path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        db.busy_timeout(std::time::Duration::from_millis(250))?;
        db.query_row("SELECT count(*) FROM sqlite_schema", [], |_| Ok(()))
    };
    check().map_err(|e| match e.sqlite_error_code() {
        Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked) => {
            CliError::general(
                "workspace_busy",
                format!(
                    "The local database at {} is busy. Retry shortly.",
                    path.display()
                ),
            )
        }
        _ => CliError::usage(format!("Cannot read {} ({e}).", path.display())),
    })
}

fn available_port(previous: Option<&Profile>) -> CliResult<u16> {
    let pinned = std::env::var("GRAD_PORT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<u16>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| CliError::usage("GRAD_PORT must be a port number (1-65535)"))
        })
        .transpose()?;
    let saved = previous
        .and_then(|p| p.base_url.as_deref())
        .and_then(|u| url::Url::parse(u).ok())
        .and_then(|u| u.port());
    // Keep the archived profile usable with the previous server binary.
    let legacy = saved.filter(|_| previous.is_some_and(is_legacy));
    if pinned.is_some() && pinned == legacy {
        return Err(CliError::usage("GRAD_PORT selects the port reserved for the previous local PostgreSQL profile. Unset GRAD_PORT or choose another port."));
    }
    let preferred = pinned.or(saved).unwrap_or(DEFAULT_PORT);
    let bind = |p| std::net::TcpListener::bind(("127.0.0.1", p));
    if Some(preferred) != legacy && bind(preferred).is_ok() {
        return Ok(preferred);
    }
    if pinned.is_some() {
        return Err(CliError::usage(format!(
            "Cannot bind 127.0.0.1:{preferred}. Choose a free port with GRAD_PORT."
        )));
    }
    let candidate = bind(0)?;
    let port = candidate.local_addr()?.port();
    if Some(port) == legacy {
        return Ok(bind(0)?.local_addr()?.port());
    }
    Ok(port)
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

/// Only commands with a local workspace implementation may default to it.
/// Actual startup is lazy, when the command asks for an SDK client.
pub(crate) fn uses_workspace(cmd: &Command) -> bool {
    if let Some(args) = cmd.training_submission() {
        return args.compute().is_none();
    }
    matches!(
        cmd,
        // Only training catalog lookups ask for a client. Inference reads its bundled catalog.
        Command::Models { .. }
            | Command::Datasets { .. }
            | Command::Projects { .. }
            | Command::Runs { .. }
            | Command::Artifacts { .. }
            | Command::Ui(_)
            | Command::Whoami
    )
}

pub(crate) fn managed(profile: &Profile) -> bool {
    (profile.extra.get("workspace").and_then(|v| v.as_str()) == Some("sqlite")
        || is_legacy(profile))
        && profile.base_url.as_deref().is_some_and(config::is_loopback)
        && profile
            .api_key
            .as_deref()
            .is_some_and(|key| !key.trim().is_empty())
        && profile.access_token.is_none()
}

pub(crate) fn selected(global: &Global) -> CliResult<bool> {
    if global.base_url.is_some() || global.api_key.is_some() {
        return Ok(false);
    }
    let file = ConfigFile::load(&config_path()?)?;
    let available = file.profiles.get(LOCAL_PROFILE).is_none_or(managed);
    if let Some(profile) = &global.profile {
        return Ok(profile == LOCAL_PROFILE && available);
    }
    if [
        config::ENV_BASE_URL,
        config::ENV_API_KEY,
        config::ENV_API_KEY_ALT,
    ]
    .iter()
    .any(|k| std::env::var(k).is_ok_and(|s| !s.trim().is_empty()))
    {
        return Ok(false);
    }
    Ok(available && defaults_to_local(&file))
}

// A saved inference target has no bearing on the training profile.
fn defaults_to_local(file: &ConfigFile) -> bool {
    let name = file
        .default_profile
        .as_deref()
        .unwrap_or(config::DEFAULT_PROFILE);
    if name == LOCAL_PROFILE {
        return true;
    }
    file.profiles.get(name).is_none_or(|profile| {
        !profile.has_credentials()
            && profile
                .base_url
                .as_deref()
                .is_none_or(|url| config::normalize_base_url(url) == config::DEFAULT_BASE_URL)
    })
}

fn is_legacy(profile: &Profile) -> bool {
    profile.extra.contains_key("secrets_key")
}

// An export can use a separate config while sharing the same data directory.
// Always connect to and stop the server belonging to this config.
fn profile_root(profile: Option<&Profile>) -> CliResult<PathBuf> {
    if profile.is_some_and(is_legacy) {
        Ok(data_dir()?.join("native"))
    } else {
        root()
    }
}

/// Before the workspace marker, the SQLite readiness endpoint returned
/// "ok" while the PostgreSQL server returned "ready". Ask the same client
/// so explicit URLs work even when the caller uses a different data root.
pub(crate) async fn legacy_workspace(client: &Client) -> bool {
    config::is_loopback(client.base_url())
        && client
            .clone()
            .with_max_retries(0)
            .with_timeout(std::time::Duration::from_secs(1))
            .health()
            .await
            .is_ok_and(|health| health["status"] == "ok")
}

pub(crate) async fn client() -> CliResult<Client> {
    let _guard = control::command_lock().await?;
    let path = config_path()?;
    let previous = ConfigFile::load(&path)?
        .profiles
        .get(LOCAL_PROFILE)
        .cloned();
    if previous.as_ref().is_some_and(|p| !managed(p)) {
        return Err(CliError::usage(
            "The local profile points to another server.",
        ));
    }
    let old = previous.as_ref().is_some_and(is_legacy);
    let active = control::running_at(&profile_root(previous.as_ref())?)?;
    let key = previous
        .as_ref()
        .filter(|_| !old || active.is_some())
        .and_then(|p| p.api_key.clone())
        .unwrap_or_else(|| new_key("grad_local_"));
    let server = if let Some(active) = active {
        if previous.as_ref().and_then(|p| p.base_url.as_deref()) != Some(&active.url()) {
            return Err(CliError::usage(
                "Local workspace profile changed. Run `grad ui --stop` to reconnect.",
            ));
        }
        active
    } else {
        let port = available_port(previous.as_ref())?;
        let mut cmd = std::process::Command::new(server_binary()?);
        cmd.arg("local")
            .env("TOKIO_WORKER_THREADS", "2")
            .env("PORT", port.to_string())
            .env("GRAD_STORAGE_DIR", root()?)
            .env("ADMIN_API_KEY_HASH", grad_sdk::sha256_hex(key.as_bytes()))
            .env("GRAD_DEV_MODELS", "1");
        for name in [
            config::ENV_API_KEY,
            config::ENV_API_KEY_ALT,
            config::ENV_BASE_URL,
            "DATABASE_URL",
            "GRAD_DATABASE_URL",
            "REDIS_URL",
            "GRAD_SECRETS_KEY",
        ] {
            cmd.env_remove(name);
        }
        let server = control::launch(cmd).await?;
        if let Err(err) = publish(&path, &server.url(), &key, previous, old) {
            control::stop_at(&root()?, true).await?;
            return Err(err);
        }
        server
    };
    Ok(Client::builder()
        .profile(LOCAL_PROFILE)
        .base_url(server.url())
        .api_key(key)
        .build()?)
}

/// Publish only after readiness, under the same config lock as login. A prior
/// native installation keeps both its profile and its untouched data tree.
fn publish(
    path: &std::path::Path,
    url: &str,
    key: &str,
    previous: Option<Profile>,
    old: bool,
) -> CliResult {
    let _lock = ConfigFile::lock(path)?;
    let mut file = ConfigFile::load(path)?;
    if file.profiles.get(LOCAL_PROFILE) != previous.as_ref() {
        return Err(CliError::usage(
            "Profile changed during startup. Retry the command.",
        ));
    }
    if old {
        let mut name = "local-postgres".to_string();
        let mut n = 1;
        while file.profiles.contains_key(&name) {
            n += 1;
            name = format!("local-postgres-{n}")
        }
        file.profiles.insert(name, previous.unwrap());
        eprintln!("Previous Grad data preserved in the native directory. The SQLite workspace starts empty.");
    }
    file.profiles.insert(
        LOCAL_PROFILE.into(),
        Profile {
            base_url: Some(url.into()),
            api_key: Some(key.into()),
            extra: [("workspace".into(), json!("sqlite"))]
                .into_iter()
                .collect(),
            ..Default::default()
        },
    );
    file.save(path)?;
    Ok(())
}

pub(crate) async fn stop(ctx: &Ctx, force: bool) -> CliResult {
    let _guard = control::command_lock().await?;
    let config = match ConfigFile::load(&config_path()?) {
        Ok(file) => file,
        Err(_)
            if control::running()?.is_some()
                && control::running_at(&data_dir()?.join("native"))?.is_none() =>
        {
            ConfigFile::default()
        }
        Err(err) => return Err(err.into()),
    };
    let profile = config.profiles.get(LOCAL_PROFILE).filter(|p| managed(p));
    control::stop_at(&profile_root(profile)?, force).await?;
    ctx.out.line("Local workspace stopped.");
    ctx.out.done(&json!({"running":false}))
}

pub(crate) fn private_dir(dir: &std::path::Path) -> CliResult {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = dir.symlink_metadata()?;
        if !meta.is_dir() || meta.permissions().mode() & 0o077 != 0 {
            return Err(CliError::usage(
                "Grad credentials require a private directory (0700)",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::uses_workspace;
    use crate::cli::Cli;
    use clap::Parser;

    #[test]
    fn inference_target_does_not_redirect_workspace_commands() {
        let mut config: super::ConfigFile = serde_json::from_value(serde_json::json!({
            "inference_target":"local",
            "profiles":{"default":{"api_key":"test-key","base_url":"https://api.gradiated.com"}}
        }))
        .unwrap();
        assert!(!super::defaults_to_local(&config));
        config
            .extra
            .insert("inference_target".into(), "cloud".into());
        config.default_profile = Some("local".into());
        assert!(super::defaults_to_local(&config));
        config.default_profile = None;
        config.profiles.clear();
        assert!(super::defaults_to_local(&config));
    }

    #[test]
    fn cloud_submissions_bypass_workspace_even_when_local_is_the_default() {
        for args in [&["grad", "train"][..], &["grad", "runs", "create"]] {
            let implicit = Cli::try_parse_from(args).unwrap();
            assert!(uses_workspace(&implicit.command));
            let cloud = Cli::try_parse_from(args.iter().copied().chain(["--cloud"])).unwrap();
            assert_eq!(
                cloud.command.training_submission().unwrap().compute(),
                Some(crate::cli::TrainingCompute::Cloud)
            );
            assert!(!uses_workspace(&cloud.command));
            let machine =
                Cli::try_parse_from(args.iter().copied().chain(["--compute", "lab"])).unwrap();
            assert!(!uses_workspace(&machine.command));
            assert_eq!(
                machine.command.training_submission().unwrap().compute(),
                Some(crate::cli::TrainingCompute::Worker("lab"))
            );
            assert!(Cli::try_parse_from(args.iter().copied().chain([
                "--compute",
                "lab",
                "--local"
            ]))
            .is_err());
        }
    }
}
