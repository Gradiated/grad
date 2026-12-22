//! Client configuration: explicit arguments, then the environment
//! (`GRADIATED_API_KEY`, `GRADIATED_BASE_URL`), then the `grad login` config
//! file (`$XDG_CONFIG_HOME/gradiated/config.json`, default
//! `~/.config/gradiated/config.json`).
//!
//! The config file holds named profiles:
//! `{"profiles": {"default": {"base_url": "...", "api_key": "..."}}}`.
//! Selecting a profile explicitly (`with_profile`, `--profile` or
//! `GRADIATED_PROFILE`) makes that profile win over the two environment
//! variables, because the caller asked for it by name.
//!
//! A key read from a profile is only ever sent to that profile's own base URL,
//! so overriding the URL never leaks a saved key to another server. Every SDK
//! and the CLI share this precedence. Without a key or matching CLI login for a non-loopback server,
//! requests fail before anything is sent ([`missing_key_message`]); an
//! explicitly empty key talks to a server without authentication.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// Default API endpoint (Gradiated Cloud).
pub const DEFAULT_BASE_URL: &str = "https://api.gradiated.com";
/// Environment variable holding the API key.
pub const ENV_API_KEY: &str = "GRADIATED_API_KEY";
/// Alternate environment variable holding the API key.
pub const ENV_API_KEY_ALT: &str = "GRAD_API_KEY";
/// Environment variable holding the base URL.
pub const ENV_BASE_URL: &str = "GRADIATED_BASE_URL";
/// Environment variable selecting a config-file profile.
pub const ENV_PROFILE: &str = "GRADIATED_PROFILE";
/// Name of the profile used when none is selected.
pub const DEFAULT_PROFILE: &str = "default";

/// One saved profile. The SDK can use a session identifier to request a training grant.
/// Only the CLI sends the original OAuth tokens.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Profile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revocation_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth_client_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth_resource: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth_scope: Option<String>,
    /// Fields written by other tools (for example `grad local up`'s trainer key).
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Profile {
    /// Remove all OAuth session fields from this profile.
    pub fn clear_oauth(&mut self) {
        self.access_token = None;
        self.refresh_token = None;
        self.expires_at = None;
        self.token_endpoint = None;
        self.revocation_endpoint = None;
        self.oauth_client_id = None;
        self.oauth_resource = None;
        self.oauth_scope = None;
        self.extra.remove("oauth_session_id");
        self.extra.remove("oauth_inference_session_id");
    }

    /// True if this profile holds an OAuth access or refresh token.
    pub fn has_oauth(&self) -> bool {
        non_empty(self.access_token.clone()).is_some()
            || non_empty(self.refresh_token.clone()).is_some()
    }

    /// True if this profile holds an API key or OAuth session.
    pub fn has_credentials(&self) -> bool {
        non_empty(self.api_key.clone()).is_some() || self.has_oauth()
    }
}

impl std::fmt::Debug for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Profile")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field(
                "access_token",
                &self.access_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("expires_at", &self.expires_at)
            .field("token_endpoint", &self.token_endpoint)
            .field("revocation_endpoint", &self.revocation_endpoint)
            .field("oauth_client_id", &self.oauth_client_id)
            .field("oauth_resource", &self.oauth_resource)
            .field("oauth_scope", &self.oauth_scope)
            .field("extra_keys", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// The parsed config file.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ConfigFile {
    /// Profile used when no `--profile` / `GRADIATED_PROFILE` is set (defaults to `"default"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_profile: Option<String>,
    #[serde(default)]
    pub profiles: BTreeMap<String, Profile>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ConfigFile {
    /// Default location of the config file.
    pub fn default_path() -> Option<PathBuf> {
        config_path_from(
            std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from),
            home_dir(),
        )
    }

    /// Read a config file; a missing file is an empty config.
    pub fn load(path: &Path) -> Result<Self> {
        match fs::read_to_string(path) {
            Ok(raw) => {
                if raw.trim().is_empty() {
                    return Ok(ConfigFile::default());
                }
                serde_json::from_str(&raw).map_err(|e| {
                    Error::Config(format!(
                        "config file {} is not valid JSON ({}); fix it or run `grad login` again",
                        path.display(),
                        e
                    ))
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => Err(Error::Config(format!(
                "config file {} is not valid UTF-8; fix it or run `grad login` again",
                path.display()
            ))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ConfigFile::default()),
            Err(e) => Err(Error::io(path, e)),
        }
    }

    /// Atomically write the config file with mode 0600 (directory 0700).
    pub fn save(&self, path: &Path) -> Result<()> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        create_private_dir(dir)?;
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| Error::Config(format!("could not encode config: {}", e)))?;
        let tmp = dir.join(format!(
            ".config.json.{}.{}.tmp",
            std::process::id(),
            crate::util::random_hex(6)
        ));
        let write = (|| -> std::io::Result<()> {
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp)?;
            f.write_all(&body)?;
            f.write_all(b"\n")?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write {
            let _ = fs::remove_file(&tmp);
            return Err(Error::io(&tmp, e));
        }
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(Error::io(path, e));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o600))
                .map_err(|e| Error::io(path, e))?;
        }
        Ok(())
    }

    /// Sibling lockfile path used to serialize cross-process OAuth refreshes (`<path>.lock`).
    pub fn lock_path(path: &Path) -> PathBuf {
        let mut os = path.as_os_str().to_os_string();
        os.push(".lock");
        PathBuf::from(os)
    }

    /// Acquire an exclusive cross-process OS file lock on `<path>.lock`.
    ///
    /// The lockfile is intentionally never unlinked so concurrent processes always
    /// synchronize on the same inode.
    pub fn lock(path: &Path) -> Result<ConfigLock> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        create_private_dir(dir)?;
        let lock_path = Self::lock_path(path);
        let mut opts = fs::OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(&lock_path)
            .map_err(|e| Error::io(&lock_path, e))?;
        flock_exclusive(&file).map_err(|e| Error::io(&lock_path, e))?;
        Ok(ConfigLock { file })
    }
}

/// Exclusive cross-process OS file lock guard for [`ConfigFile::lock`].
#[derive(Debug)]
pub struct ConfigLock {
    file: fs::File,
}

impl Drop for ConfigLock {
    fn drop(&mut self) {
        let _ = flock_unlock(&self.file);
    }
}

#[cfg(unix)]
fn flock_exclusive(file: &fs::File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    loop {
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX) };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

#[cfg(unix)]
fn flock_unlock(file: &fs::File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
mod win_lock {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut c_void,
    }

    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;

    #[link(name = "kernel32")]
    extern "system" {
        fn LockFileEx(
            file: *mut c_void,
            flags: u32,
            reserved: u32,
            len_low: u32,
            len_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
        fn UnlockFileEx(
            file: *mut c_void,
            reserved: u32,
            len_low: u32,
            len_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }

    pub fn lock(file: &File) -> std::io::Result<()> {
        let mut ol = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            event: std::ptr::null_mut(),
        };
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle() as *mut c_void,
                LOCKFILE_EXCLUSIVE_LOCK,
                0,
                1,
                0,
                &mut ol,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }

    pub fn unlock(file: &File) -> std::io::Result<()> {
        let mut ol = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            event: std::ptr::null_mut(),
        };
        let ok = unsafe { UnlockFileEx(file.as_raw_handle() as *mut c_void, 0, 1, 0, &mut ol) };
        if ok != 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

#[cfg(windows)]
fn flock_exclusive(file: &fs::File) -> std::io::Result<()> {
    win_lock::lock(file)
}

#[cfg(windows)]
fn flock_unlock(file: &fs::File) -> std::io::Result<()> {
    win_lock::unlock(file)
}

#[cfg(not(any(unix, windows)))]
fn flock_exclusive(_file: &fs::File) -> std::io::Result<()> {
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn flock_unlock(_file: &fs::File) -> std::io::Result<()> {
    Ok(())
}

fn create_private_dir(dir: &Path) -> Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| Error::io(dir, e))
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

fn config_path_from(xdg: Option<PathBuf>, home: Option<PathBuf>) -> Option<PathBuf> {
    match xdg.filter(|p| p.is_absolute()) {
        Some(x) => Some(x.join("gradiated").join("config.json")),
        None => home.map(|h| h.join(".config").join("gradiated").join("config.json")),
    }
}

/// Where a resolved value came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// Passed explicitly (builder method or CLI flag).
    Argument,
    /// `GRADIATED_API_KEY` / `GRADIATED_BASE_URL`.
    Environment,
    /// A config-file profile.
    Profile(String),
    /// Built-in default.
    Default,
    /// Not set.
    Unset,
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::Argument => f.write_str("argument"),
            Source::Environment => f.write_str("environment"),
            Source::Profile(p) => write!(f, "profile '{}'", p),
            Source::Default => f.write_str("default"),
            Source::Unset => f.write_str("unset"),
        }
    }
}

/// Inputs to configuration resolution.
#[derive(Clone, Default)]
pub struct ConfigInputs {
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    /// Explicitly selected profile.
    pub profile: Option<String>,
    /// Config file path override (defaults to [`ConfigFile::default_path`]).
    pub config_path: Option<PathBuf>,
    /// Ignore the environment (used by tests).
    pub ignore_env: bool,
    /// Ignore the config file.
    pub ignore_file: bool,
}

impl std::fmt::Debug for ConfigInputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfigInputs")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("profile", &self.profile)
            .field("config_path", &self.config_path)
            .field("ignore_env", &self.ignore_env)
            .field("ignore_file", &self.ignore_file)
            .finish()
    }
}

/// Fully resolved configuration.
#[derive(Clone, PartialEq)]
pub struct ResolvedConfig {
    pub base_url: String,
    pub base_url_source: Source,
    pub api_key: Option<String>,
    pub api_key_source: Source,
    pub profile: String,
    pub config_path: Option<PathBuf>,
    /// Why a saved key was not used, if one was skipped.
    pub note: Option<String>,
}

impl std::fmt::Debug for ResolvedConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedConfig")
            .field("base_url", &self.base_url)
            .field("base_url_source", &self.base_url_source)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("api_key_source", &self.api_key_source)
            .field("profile", &self.profile)
            .field("config_path", &self.config_path)
            .finish()
    }
}

fn non_empty(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Normalize a base URL for comparisons and requests (`http://h:1/x/` -> `http://h:1/x`).
/// A trailing `/v1` is dropped: the client adds it to every path.
pub fn normalize_base_url(url: &str) -> String {
    let u = url.trim().trim_end_matches('/');
    let mut normalized = u.strip_suffix("/v1").unwrap_or(u).to_string();
    // SDK URL parsers can lowercase the scheme. Preserve the exact server
    // and path when matching a credential to its owner.
    if let Some(end) = normalized.find(':') {
        normalized[..end].make_ascii_lowercase();
    }
    normalized
}

/// The error every SDK and the CLI give when no API key is configured for a remote server.
/// An SDK's credential is an API key: a `grad login` access (`grada_`) or
/// refresh (`gradr_`) token passed as one is refused before any request.
pub fn refuse_login_tokens(api_key: Option<&str>) -> Result<()> {
    match api_key {
        Some(key) if key.starts_with("grada_") || key.starts_with("gradr_") => {
            Err(Error::Config(format!(
                "the API key is a `grad login` token ({}…), not an API key: create a key (`grad keys create`, or in the console) and pass it with .api_key(…) or {}",
                &key[..6],
                ENV_API_KEY
            )))
        }
        _ => Ok(()),
    }
}

pub fn missing_key_message(base_url: &str) -> String {
    format!(
        "No API key for {}: run grad login, pass an API key, set {}, or export {}=local to use a `grad local up` stack.",
        base_url, ENV_API_KEY, ENV_PROFILE
    )
}

/// True when the URL points at this machine (local stacks often run without auth).
pub fn is_loopback(base_url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let host = url.host_str().unwrap_or("");
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Validate a base URL: absolute `http`/`https` with a host.
pub fn validate_base_url(url: &str) -> Result<reqwest::Url> {
    parse_base_url(url.trim(), url.trim())
}

// Parse the same separator used by requests (including after dot segments),
// but quote the user's base URL in errors and suggestions.
pub(crate) fn request_base_url(url: &str) -> Result<reqwest::Url> {
    parse_base_url(&format!("{url}/"), url)
}

fn parse_base_url(input: &str, trimmed: &str) -> Result<reqwest::Url> {
    let parsed = reqwest::Url::parse(input).map_err(|e| {
        let hint = if !trimmed.contains("://") {
            format!(" (did you mean http://{}?)", trimmed)
        } else {
            String::new()
        };
        Error::Config(format!("invalid base URL '{}': {}{}", trimmed, e, hint))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        let hint = if trimmed.contains("://") {
            "for example http://127.0.0.1:18787".to_string()
        } else {
            format!("did you mean http://{}?", trimmed)
        };
        return Err(Error::Config(format!(
            "invalid base URL '{}': use an http:// or https:// URL with a host ({})",
            trimmed, hint
        )));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(Error::Config(format!(
            "invalid base URL '{}': it must not contain a query or fragment",
            trimmed
        )));
    }
    Ok(parsed)
}

/// Resolve the configuration from arguments, environment and config file.
pub fn resolve(inputs: &ConfigInputs) -> Result<ResolvedConfig> {
    Ok(resolve_with_login(inputs)?.0)
}

fn is_cli_config(path: &Path) -> bool {
    let Some(cli) = ConfigFile::default_path() else {
        return false;
    };
    path == cli || matches!((path.canonicalize(), cli.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

pub(crate) fn resolve_with_login(
    inputs: &ConfigInputs,
) -> Result<(ResolvedConfig, Option<String>)> {
    let env = |name: &str| -> Option<String> {
        if inputs.ignore_env {
            None
        } else {
            non_empty(std::env::var(name).ok())
        }
    };
    let explicit_profile = non_empty(inputs.profile.clone()).or_else(|| env(ENV_PROFILE));
    let config_path = if inputs.ignore_file {
        None
    } else {
        inputs.config_path.clone().or_else(ConfigFile::default_path)
    };
    let file = match &config_path {
        Some(p) => ConfigFile::load(p)?,
        None => ConfigFile::default(),
    };
    let profile_name = explicit_profile
        .clone()
        .or_else(|| non_empty(file.default_profile.clone()))
        .unwrap_or_else(|| DEFAULT_PROFILE.to_string());
    let profile = file.profiles.get(&profile_name).cloned();
    if explicit_profile.is_some() && profile.is_none() {
        let path = config_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<none>".into());
        let command = if profile_name == "local" {
            "grad local".to_owned()
        } else {
            format!("grad login --profile {profile_name}")
        };
        return Err(Error::Config(format!(
            "profile '{profile_name}' not found in {path}; create it with `{command}`"
        )));
    }
    let profile_url = profile.as_ref().and_then(|p| non_empty(p.base_url.clone()));
    let profile_api_key = profile.as_ref().and_then(|p| non_empty(p.api_key.clone()));
    // API keys only: a profile's OAuth tokens are the `grad` CLI's, which
    // sends them itself; the SDK never does.
    let profile_token = profile_api_key.clone();
    let psrc = Source::Profile(profile_name.clone());

    // Base URL: argument > explicit profile > env > default profile > default.
    let (base_url, base_url_source) = if let Some(u) = non_empty(inputs.base_url.clone()) {
        (u, Source::Argument)
    } else if let (true, Some(u)) = (explicit_profile.is_some(), profile_url.clone()) {
        (u, psrc.clone())
    } else if let Some(u) = env(ENV_BASE_URL) {
        (u, Source::Environment)
    } else if let Some(u) = profile_url.clone() {
        (u, psrc.clone())
    } else {
        (DEFAULT_BASE_URL.to_string(), Source::Default)
    };
    let base_url = normalize_base_url(&base_url);

    // API key: argument > explicit profile api_key > env (GRADIATED_API_KEY / GRAD_API_KEY)
    // > profile api_key (bound to profile base_url).
    let mut note = None;
    let profile_key_usable = |key: &Option<String>| -> Option<String> {
        let key = key.clone()?;
        let owner = normalize_base_url(profile_url.as_deref().unwrap_or(DEFAULT_BASE_URL));
        if owner == base_url {
            Some(key)
        } else {
            None
        }
    };
    let env_key = env(ENV_API_KEY).or_else(|| env(ENV_API_KEY_ALT));
    let (api_key, api_key_source) = if let Some(k) = inputs.api_key.clone() {
        // An explicitly empty key talks to a server without authentication.
        (non_empty(Some(k)), Source::Argument)
    } else if let (true, Some(k)) = (
        explicit_profile.is_some(),
        profile_key_usable(&profile_api_key),
    ) {
        (Some(k), psrc.clone())
    } else if let Some(k) = env_key {
        (Some(k), Source::Environment)
    } else if let Some(k) = profile_key_usable(&profile_token) {
        (Some(k), psrc.clone())
    } else {
        if profile_token.is_some() {
            note = Some(format!(
                "the key saved in profile '{}' belongs to {}, not {}, so it was not sent",
                profile_name,
                profile_url.as_deref().unwrap_or(DEFAULT_BASE_URL),
                base_url
            ));
        }
        (None, Source::Unset)
    };

    // Only the CLI's own config can designate a login. Never borrow a
    // session across servers or override an explicitly anonymous client.
    let login = if api_key_source == Source::Unset
        && config_path.as_deref().is_some_and(is_cli_config)
        && normalize_base_url(profile_url.as_deref().unwrap_or(DEFAULT_BASE_URL)) == base_url
    {
        profile.and_then(|p| {
            p.extra
                .get("oauth_session_id")?
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
    } else {
        None
    };
    Ok((
        ResolvedConfig {
            base_url,
            base_url_source,
            api_key,
            api_key_source,
            profile: profile_name,
            config_path,
            note,
        },
        login,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xdg_path_precedence() {
        assert_eq!(
            config_path_from(Some("/x".into()), Some("/home/u".into())),
            Some(PathBuf::from("/x/gradiated/config.json"))
        );
        assert_eq!(
            config_path_from(Some("relative".into()), Some("/home/u".into())),
            Some(PathBuf::from("/home/u/.config/gradiated/config.json"))
        );
        assert_eq!(config_path_from(None, None), None);
    }

    #[test]
    fn base_url_validation_names_the_problem() {
        let err = validate_base_url("localhost:18787")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("http") && err.contains("localhost:18787"),
            "{}",
            err
        );
        assert!(validate_base_url("ftp://x").is_err());
        assert!(validate_base_url("http://x?y=1").is_err());
        assert!(validate_base_url("https://api.gradiated.com").is_ok());
        assert_eq!(normalize_base_url("http://a:1/b/ "), "http://a:1/b");
        assert_eq!(normalize_base_url("http://a:1/v1/"), "http://a:1");
        assert_eq!(
            normalize_base_url("HtTpS://Example.com/TeamA/v1/"),
            "https://Example.com/TeamA"
        );
        assert_eq!(
            normalize_base_url("HTTP:/localhost/TeamA/Ref://B"),
            "http:/localhost/TeamA/Ref://B"
        );
    }

    #[test]
    fn loopback_and_missing_key_message() {
        assert!(is_loopback("http://127.0.0.1:18787"));
        assert!(is_loopback("http://[::1]:18787"));
        assert!(is_loopback("http://app.localhost"));
        assert!(!is_loopback("https://api.gradiated.com"));
        assert_eq!(
            missing_key_message("https://x"),
            "No API key for https://x: run grad login, pass an API key, set GRADIATED_API_KEY, or export GRADIATED_PROFILE=local to use a `grad local up` stack."
        );
    }

    #[test]
    fn default_profile_is_used_when_no_explicit_profile() {
        let dir = std::env::temp_dir().join(format!("grad-cfg-default-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let mut cfg = ConfigFile {
            default_profile: Some("local".into()),
            ..Default::default()
        };
        cfg.profiles.insert(
            "local".into(),
            Profile {
                base_url: Some("http://127.0.0.1:18787".into()),
                api_key: Some("grad_local_abc".into()),
                ..Default::default()
            },
        );
        cfg.save(&path).unwrap();

        let resolved = resolve(&ConfigInputs {
            config_path: Some(path.clone()),
            ignore_env: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(resolved.profile, "local");
        assert_eq!(resolved.base_url, "http://127.0.0.1:18787");
        assert_eq!(resolved.api_key.as_deref(), Some("grad_local_abc"));

        let _ = fs::remove_dir_all(&dir);
    }
}
