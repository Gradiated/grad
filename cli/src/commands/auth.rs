//! `grad login`, `grad logout`, `grad whoami`, `grad config`, `grad keys`.

use grad_sdk::config::{self, ConfigFile, Profile, Source, DEFAULT_BASE_URL, DEFAULT_PROFILE};
use grad_sdk::{Client, Error as SdkError};
use serde_json::json;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::{page, Ctx};
use crate::cli::{ConfigCmd, KeysCmd, LoginArgs};
use crate::oauth::{self, DiscoveryResult, OAuthFlow};
use crate::output::{join, mask, when, CliError, CliResult, EXIT_AUTH};

pub fn config_path() -> CliResult<PathBuf> {
    ConfigFile::default_path().ok_or_else(|| {
        CliError::usage("cannot find a config directory: set HOME or XDG_CONFIG_HOME")
    })
}

/// On Unix, warn if an existing credentials file is readable/writable by group or others.
pub fn config_perm_warning(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path).ok()?.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Some(format!(
                "config file {} has overly permissive mode {:04o}; run `chmod 600 {}`",
                path.display(),
                mode,
                path.display()
            ));
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// On Unix, ensure an existing config directory is restricted to owner-only (0700).
fn tighten_config_dir(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(dir) = path.parent().filter(|p| p.is_dir()) {
            if let Ok(meta) = std::fs::metadata(dir) {
                if meta.permissions().mode() & 0o077 != 0 {
                    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn profile_name(ctx: &Ctx) -> String {
    ctx.global
        .profile
        .clone()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PROFILE.to_string())
}

fn read_key(args: &LoginArgs, ctx: &Ctx, base_url: &str) -> CliResult<String> {
    if let Some(k) = &ctx.global.api_key {
        return Ok(k.trim().to_string());
    }
    let stdin = std::io::stdin();
    if args.api_key_stdin || !stdin.is_terminal() {
        let mut line = String::new();
        stdin.lock().read_line(&mut line)?;
        return Ok(line.trim().to_string());
    }
    if ctx.global.non_interactive {
        return Err(CliError::usage("API key required in non-interactive mode")
            .hint("Pass --api-key KEY, set GRADIATED_API_KEY, or pipe it with --api-key-stdin."));
    }
    eprintln!("Logging in to {}", base_url);
    if base_url == DEFAULT_BASE_URL {
        eprintln!("Create an API key in the Gradiated console (Settings -> API keys), or run `grad login` without --api-key and then `grad keys create`.");
    }
    let _ = std::io::stderr().flush();
    let key = rpassword::prompt_password("API key: ")
        .map_err(|e| CliError::general("io_error", format!("could not read the key: {}", e)))?;
    Ok(key.trim().to_string())
}

pub async fn login(ctx: &Ctx, args: LoginArgs) -> CliResult {
    if ctx.global.api_key.is_some() && (args.oauth || args.device) {
        return Err(CliError::usage(
            "cannot combine --api-key with --oauth or --device",
        ));
    }

    let path = config_path()?;
    let file = ConfigFile::load(&path)?;
    let name = profile_name(ctx);
    let existing = file.profiles.get(&name).cloned().unwrap_or_default();
    let base_url = config::normalize_base_url(
        &ctx.global
            .base_url
            .clone()
            .or_else(|| {
                std::env::var(config::ENV_BASE_URL)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .or(existing.base_url.clone())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
    );
    config::validate_base_url(&base_url)?;

    if ctx.global.api_key.is_some() || args.api_key_stdin {
        return login_api_key(ctx, args, path, name, existing, base_url).await;
    }

    if ctx.global.non_interactive {
        return Err(
            CliError::usage("interactive login is disabled in non-interactive mode").hint(
                "Pass --api-key KEY, set GRADIATED_API_KEY, or pipe a key with --api-key-stdin.",
            ),
        );
    }

    match oauth::discover(&base_url).await {
        DiscoveryResult::Supported(metadata) => {
            login_oauth(ctx, args, path, name, existing, base_url, metadata).await
        }
        DiscoveryResult::Unavailable(reason) => {
            if args.oauth || args.device {
                return Err(CliError::general(
                    "oauth_not_supported",
                    format!("{} does not advertise OAuth metadata ({})", base_url, reason),
                )
                .hint("Self-hosted grad-server uses API keys: run `grad login --api-key KEY` or `grad login` without --oauth/--device."));
            }
            login_api_key(ctx, args, path, name, existing, base_url).await
        }
    }
}

async fn verify_bearer(base_url: &str, token: &str, label: &str) -> CliResult<()> {
    let builder = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(base_url);
    // A login's access token goes as the CLI's own bearer; anything else is an API key,
    // and a `grad login` token passed with --api-key is refused.
    let builder = if label == "OAuth token" {
        builder.cli_login_token(token)
    } else {
        builder.api_key(token)
    };
    let client = builder.build()?;
    match client.models().list().await {
        Ok(_) => Ok(()),
        Err(e @ (SdkError::Authentication(_) | SdkError::PermissionDenied(_))) => {
            let mut err = CliError::from(e);
            err.exit = EXIT_AUTH;
            err.message = format!("{} rejected the {}: {}", base_url, label, err.message);
            if let Some((text, _)) = err.human.as_mut() {
                *text = format!("{} rejected the {}: {}", base_url, label, text);
            }
            Err(err.hint(format!(
                "Check the {}, or create a new one; nothing was saved.",
                label
            )))
        }
        Err(e) if e.code() == "cloud_training_unavailable" => {
            Err(CliError::from(e).hint("Nothing was saved."))
        }
        Err(e) => Err(CliError::from(e).hint(
            "Nothing was saved. Pass --no-verify to save the credentials without checking them.",
        )),
    }
}

async fn login_api_key(
    ctx: &Ctx,
    args: LoginArgs,
    path: PathBuf,
    name: String,
    existing: Profile,
    base_url: String,
) -> CliResult {
    let key = read_key(&args, ctx, &base_url)?;
    if key.is_empty() {
        return Err(CliError::usage("no API key given").hint(
            "Pass --api-key KEY, pipe it with --api-key-stdin, or run `grad login` in a terminal.",
        ));
    }
    if key.chars().any(|c| c.is_control() || c == ' ') {
        return Err(CliError::usage(
            "the API key contains spaces or control characters",
        ));
    }
    let mut verified = false;
    if !args.no_verify {
        verify_bearer(&base_url, &key, "API key").await?;
        verified = true;
    }
    let lock_target = path.clone();
    let _lock = tokio::task::spawn_blocking(move || ConfigFile::lock(&lock_target))
        .await
        .map_err(|e| {
            CliError::general(
                "oauth_lock_failed",
                format!("could not acquire OAuth config lock: {}", e),
            )
        })??;
    let mut file = ConfigFile::load(&path)?;
    let mut profile = file.profiles.get(&name).cloned().unwrap_or(existing);
    profile.base_url = Some(base_url.clone());
    profile.clear_oauth();
    profile.api_key = Some(key.clone());
    file.profiles.insert(name.clone(), profile);
    if name == DEFAULT_PROFILE {
        file.default_profile = None;
        if base_url == DEFAULT_BASE_URL {
            file.extra.insert("inference_target".into(), "cloud".into());
        }
    }
    file.save(&path)?;
    if name == DEFAULT_PROFILE && base_url == DEFAULT_BASE_URL {
        ctx.out
            .line("Inference target: cloud (use grad target local to switch back)");
    }
    tighten_config_dir(&path);
    let out = &ctx.out;
    out.line(format!(
        "✓ Logged in to {} as profile '{}' (key {}{})",
        base_url,
        name,
        mask(&key),
        if verified { "" } else { ", not verified" }
    ));
    out.line(format!("  Saved to {}", path.display()));
    if (std::env::var_os(config::ENV_API_KEY).is_some()
        || std::env::var_os(config::ENV_API_KEY_ALT).is_some())
        && name == DEFAULT_PROFILE
    {
        out.note(
            "note: GRADIATED_API_KEY is set in this shell and takes precedence over the saved key.",
        );
    }
    if name != DEFAULT_PROFILE {
        out.line(format!(
            "  Use it with --profile {} or export GRADIATED_PROFILE={}",
            name, name
        ));
    }
    out.done(&json!({
        "profile": name,
        "base_url": base_url,
        "auth_method": "api_key",
        "config_path": path,
        "verified": verified,
        "key": mask(&key),
    }))
}

// RFC 6749 §5.1 allows omission when the grant equals the request.
// A training JWT describes only its own resource. The separate inference
// exchange must succeed before chat can use the requested inference scope.
fn granted_scope<'a>(requested: &'a str, returned: Option<&'a str>) -> &'a str {
    returned
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(requested)
}

async fn login_oauth(
    ctx: &Ctx,
    args: LoginArgs,
    path: PathBuf,
    name: String,
    existing: Profile,
    base_url: String,
    metadata: oauth::OAuthMetadata,
) -> CliResult {
    let flow = oauth::select_flow(&args, &metadata, oauth::is_headless())?;
    let mut scope = oauth::resolve_scope(args.scope.as_deref(), &metadata);
    if matches!(flow, OAuthFlow::DeviceCode { .. })
        && args.scope.is_none()
        && args
            .client_id
            .as_deref()
            .unwrap_or(oauth::DEFAULT_CLIENT_ID)
            == oauth::DEFAULT_CLIENT_ID
        && metadata
            .scopes_supported
            .as_ref()
            .is_some_and(|s| s.iter().any(|v| v == "inference"))
    {
        scope.push_str(" inference");
    }
    let outcome = match flow {
        OAuthFlow::PkceLoopback { open_browser } => {
            oauth::run_pkce_flow(
                &metadata,
                &base_url,
                &scope,
                args.client_id.as_deref(),
                open_browser,
            )
            .await?
        }
        OAuthFlow::DeviceCode { open_browser } => {
            oauth::run_device_flow(
                &metadata,
                &base_url,
                &scope,
                args.client_id.as_deref(),
                open_browser,
            )
            .await?
        }
    };

    let mut verified = false;
    if !args.no_verify {
        verify_bearer(&base_url, &outcome.tokens.access_token, "OAuth token").await?;
        verified = true;
    }

    let saved_scope = granted_scope(&outcome.scope, outcome.tokens.scope.as_deref()).to_owned();
    let masked_token = mask(&outcome.tokens.access_token);
    let has_refresh = outcome
        .tokens
        .refresh_token
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());

    let lock_target = path.clone();
    let _lock = tokio::task::spawn_blocking(move || ConfigFile::lock(&lock_target))
        .await
        .map_err(|e| {
            CliError::general(
                "oauth_lock_failed",
                format!("could not acquire OAuth config lock: {}", e),
            )
        })??;
    let mut file = ConfigFile::load(&path)?;
    let mut profile = file.profiles.get(&name).cloned().unwrap_or(existing);
    profile.base_url = Some(base_url.clone());
    profile.api_key = None;
    profile.access_token = Some(outcome.tokens.access_token);
    profile.refresh_token = outcome.tokens.refresh_token;
    profile.expires_at = outcome.expires_at.clone();
    profile.token_endpoint = Some(metadata.token_endpoint);
    profile.revocation_endpoint = metadata.revocation_endpoint;
    profile.oauth_client_id = Some(outcome.client_id);
    profile.oauth_resource = Some(outcome.resource);
    profile.oauth_scope = Some(saved_scope.clone());
    profile.extra.insert(
        crate::oauth::OAUTH_SESSION_ID_KEY.to_string(),
        serde_json::Value::String(crate::oauth::random_base64url(16)),
    );
    // A missing scope means the requested scopes were granted (RFC 6749 §5.1).
    // An explicit narrower grant must still use the legacy credential.
    profile.extra.remove(crate::oauth::INFERENCE_SESSION_KEY);
    if matches!(flow, OAuthFlow::DeviceCode { .. })
        && has_refresh
        && outcome
            .scope
            .split_whitespace()
            .any(|scope| scope == "inference")
        && saved_scope.split_whitespace().any(|s| s == "inference")
    {
        profile.extra.insert(
            crate::oauth::INFERENCE_SESSION_KEY.into(),
            profile.extra[crate::oauth::OAUTH_SESSION_ID_KEY].clone(),
        );
    }
    file.profiles.insert(name.clone(), profile);
    if name == DEFAULT_PROFILE {
        file.default_profile = None;
        if base_url == DEFAULT_BASE_URL {
            file.extra.insert("inference_target".into(), "cloud".into());
        }
    }
    file.save(&path)?;
    if name == DEFAULT_PROFILE && base_url == DEFAULT_BASE_URL {
        ctx.out
            .line("Inference target: cloud (use grad target local to switch back)");
    }
    tighten_config_dir(&path);

    let out = &ctx.out;
    out.line(format!(
        "✓ Logged in to {} as profile '{}' via OAuth (token {}{})",
        base_url,
        name,
        masked_token,
        if verified { "" } else { ", not verified" }
    ));
    out.line(format!("  Saved to {}", path.display()));
    if std::env::var_os(config::ENV_API_KEY).is_some()
        || std::env::var_os(config::ENV_API_KEY_ALT).is_some()
    {
        out.note(
            "note: GRADIATED_API_KEY/GRAD_API_KEY is set in this shell and takes precedence over saved OAuth tokens.",
        );
    }
    if name != DEFAULT_PROFILE {
        out.line(format!(
            "  Use it with --profile {} or export GRADIATED_PROFILE={}",
            name, name
        ));
    }
    out.done(&json!({
        "profile": name,
        "base_url": base_url,
        "auth_method": "oauth",
        "config_path": path,
        "verified": verified,
        "token": masked_token,
        "expires_at": outcome.expires_at,
        "has_refresh_token": has_refresh,
        "scope": saved_scope,
    }))
}

pub async fn logout(ctx: &Ctx) -> CliResult {
    let path = config_path()?;
    let lock_target = path.clone();
    let _lock = tokio::task::spawn_blocking(move || ConfigFile::lock(&lock_target))
        .await
        .map_err(|e| {
            CliError::general(
                "oauth_lock_failed",
                format!("could not acquire OAuth config lock: {}", e),
            )
        })??;
    let mut file = ConfigFile::load(&path)?;
    let name = ctx
        .global
        .profile
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var(config::ENV_PROFILE)
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            file.default_profile
                .clone()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| DEFAULT_PROFILE.to_string());
    let mut revoked = false;
    let mut was_oauth = false;

    if let Some(p) = file.profiles.get(&name).cloned() {
        if p.has_oauth() {
            was_oauth = true;
            if let Some(rev_ep) = p
                .revocation_endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let cid = p
                    .oauth_client_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(oauth::DEFAULT_CLIENT_ID);
                let token_and_hint = p
                    .refresh_token
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|t| (t, "refresh_token"))
                    .or_else(|| {
                        p.access_token
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|t| (t, "access_token"))
                    });
                if let Some((tok, hint)) = token_and_hint {
                    match oauth::revoke_token(rev_ep, tok, hint, cid).await {
                        Ok(()) => revoked = true,
                        Err(e) => ctx.out.warn(format!(
                            "could not revoke OAuth token at server ({}); removing local credentials anyway",
                            e
                        )),
                    }
                }
            }
        }
    }

    let removed = match file.profiles.get_mut(&name) {
        Some(p) if p.has_credentials() => {
            p.api_key = None;
            p.clear_oauth();
            if file.default_profile.as_deref() == Some(name.as_str()) {
                file.default_profile = None;
            }
            true
        }
        _ => false,
    };
    if removed {
        if name == DEFAULT_PROFILE {
            file.extra.insert("inference_target".into(), "local".into());
        }
        let empty = file
            .profiles
            .get(&name)
            .map(|p| p.extra.is_empty() && !p.has_credentials())
            .unwrap_or(true);
        if empty {
            file.profiles.remove(&name);
        }
        file.save(&path)?;
        if was_oauth {
            ctx.out.line(format!(
                "✓ Logged out of profile '{}'{}",
                name,
                if revoked {
                    " (OAuth session revoked)"
                } else {
                    ""
                }
            ));
        } else {
            ctx.out
                .line(format!("✓ Removed the saved key of profile '{}'", name));
        }
    } else {
        ctx.out.line(format!("Profile '{}' has no saved key", name));
    }
    ctx.out
        .done(&json!({ "profile": name, "removed": removed, "revoked": revoked }))
}

pub async fn whoami(ctx: &Ctx) -> CliResult {
    let client = ctx.client().await?;
    let me = client.whoami().await?;
    let workspace = match &me.workspace_name {
        Some(name) if !name.is_empty() => format!("{} ({})", name, me.workspace_id),
        _ => me.workspace_id.clone(),
    };
    ctx.out.kv(&[
        ("workspace", workspace),
        ("auth", me.auth_kind.clone()),
        ("api", client.base_url().to_string()),
        ("mode", me.deployment_mode.as_str().to_string()),
    ]);
    ctx.out.done(&json!({
        "base_url": client.base_url(),
        "workspace_id": me.workspace_id,
        "workspace_name": me.workspace_name,
        "auth_kind": me.auth_kind,
        "deployment_mode": me.deployment_mode,
    }))
}

pub fn config(ctx: &Ctx, action: ConfigCmd) -> CliResult {
    match action {
        ConfigCmd::Path => {
            let p = config_path()?;
            ctx.out.line(p.display().to_string());
            ctx.out.done(&json!({ "config_path": p }))
        }
        ConfigCmd::Show => {
            let client = ctx.client_sync()?;
            let r = client.resolved_config();
            let key = r.api_key.as_deref().map(mask);

            // Detect whether the resolved credential is an OAuth session from the profile.
            let oauth_profile: Option<Profile> = match &r.api_key_source {
                Source::Profile(pname) => r
                    .config_path
                    .as_deref()
                    .and_then(|p| ConfigFile::load(p).ok())
                    .and_then(|f| f.profiles.get(pname).cloned())
                    .filter(|p| p.api_key.is_none() && p.has_oauth()),
                // Unset: no token yet (it will refresh); Argument: the
                // login's token, which the CLI passes itself.
                Source::Unset | Source::Argument => r
                    .config_path
                    .as_deref()
                    .and_then(|p| ConfigFile::load(p).ok())
                    .and_then(|f| f.profiles.get(&r.profile).cloned())
                    .filter(|p| {
                        let owner = config::normalize_base_url(
                            p.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL),
                        );
                        let ours = r.api_key.is_none() || r.api_key == p.access_token;
                        p.api_key.is_none() && p.has_oauth() && owner == r.base_url && ours
                    }),
                _ => None,
            };

            let auth_method = if oauth_profile.is_some() {
                "oauth"
            } else if r.api_key.is_some() {
                "api_key"
            } else {
                "none"
            };

            let mut pairs = vec![(
                "base_url",
                format!("{}  ({})", r.base_url, r.base_url_source),
            )];
            if let Some(ref p) = oauth_profile {
                pairs.push(("auth", format!("oauth  ({})", r.api_key_source)));
                pairs.push((
                    "token",
                    key.clone().unwrap_or_else(|| "none (will refresh)".into()),
                ));
                pairs.push(("expires_at", oauth::expiry_summary(p, SystemTime::now())));
                if let Some(sc) = &p.oauth_scope {
                    pairs.push(("scope", sc.clone()));
                }
            } else {
                pairs.push((
                    "api_key",
                    match &key {
                        Some(k) => format!("{}  ({})", k, r.api_key_source),
                        None => "not set (run `grad login` or set GRADIATED_API_KEY)".into(),
                    },
                ));
            }
            pairs.push(("profile", r.profile.clone()));
            pairs.push((
                "config_file",
                r.config_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "-".into()),
            ));
            ctx.out.kv(&pairs);

            if let Some(n) = &r.note {
                ctx.out.note(format!("note: {}", n));
            }
            if let Some(w) = r.config_path.as_deref().and_then(config_perm_warning) {
                ctx.out.warn(w);
            }

            let mut payload = json!({
                "base_url": r.base_url,
                "base_url_source": r.base_url_source.to_string(),
                "auth_method": auth_method,
                "api_key": key,
                "api_key_source": r.api_key_source.to_string(),
                "profile": r.profile,
                "config_path": r.config_path,
                "note": r.note,
            });
            if let Some(ref p) = oauth_profile {
                let expired = oauth::needs_refresh(p, SystemTime::now());
                payload["oauth"] = json!({
                    "token": key,
                    "expires_at": p.expires_at,
                    "expired": expired,
                    "has_refresh_token": p.refresh_token.as_deref().is_some_and(|s| !s.trim().is_empty()),
                    "scope": p.oauth_scope,
                });
            }
            ctx.out.done(&payload)
        }
    }
}

pub async fn keys(ctx: &Ctx, action: KeysCmd) -> CliResult {
    let c = ctx.client().await?;
    let out = &ctx.out;
    match action {
        KeysCmd::List { page: p } => {
            let res = c.keys().list(&page(&p)).await?;
            out.table(
                &["id", "name", "prefix", "scopes", "created", "revoked"],
                res.data
                    .iter()
                    .map(|k| {
                        vec![
                            k.id.clone(),
                            k.name.clone(),
                            k.prefix.clone(),
                            scopes(&k.scopes),
                            when(&k.created_at),
                            k.revoked_at
                                .as_deref()
                                .map(when)
                                .unwrap_or_else(|| "-".into()),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        KeysCmd::Get { id } => {
            let k = c.keys().get(&id).await?;
            out.kv(&[
                ("id", k.id.clone()),
                ("name", k.name.clone()),
                ("prefix", k.prefix.clone()),
                ("scopes", scopes(&k.scopes)),
                ("created", when(&k.created_at)),
                (
                    "revoked",
                    k.revoked_at
                        .as_deref()
                        .map(when)
                        .unwrap_or_else(|| "-".into()),
                ),
            ]);
            out.done(&k)
        }
        KeysCmd::Create { name, expires_in } => {
            let expires_at = expires_in.as_deref().map(expiry).transpose()?;
            let created = c
                .keys()
                .create_unscoped(&name, expires_at.as_deref())
                .await?;
            out.note(format!(
                "✓ Created key {}. Store the secret now: it is shown only once.",
                created.key.id
            ));
            out.line(&created.secret);
            out.done(&json!({ "key": created.key, "secret": created.secret }))
        }
        KeysCmd::Revoke { id } => {
            let k = c.keys().revoke(&id).await?;
            out.line(format!("✓ Revoked key {}", k.id));
            out.done(&k)
        }
    }
}

/// Cloud keys have no scopes: they carry their creator's role.
fn scopes<T: std::fmt::Display>(scopes: &[T]) -> String {
    if scopes.is_empty() {
        "creator's role".into()
    } else {
        join(scopes)
    }
}

/// `--expires-in`: a whole number of hours (`12h`) or days (`30d`) from now.
fn expiry(raw: &str) -> CliResult<String> {
    let invalid = || {
        CliError::usage(format!("invalid --expires-in '{raw}'"))
            .hint("Use a whole number of hours or days, like 12h, 30d or 90d.")
    };
    let raw = raw.trim();
    let unit = match raw.chars().last() {
        Some('h') => 3600,
        Some('d') => 86_400,
        _ => return Err(invalid()),
    };
    let count: u64 = raw[..raw.len() - 1].parse().map_err(|_| invalid())?;
    if count == 0 || count > 3650 * 24 {
        return Err(invalid());
    }
    let at = std::time::SystemTime::now() + std::time::Duration::from_secs(count * unit);
    Ok(oauth::format_rfc3339_utc(at))
}

/// Update a local profile and preserve its previous settings on a backend change.
pub fn save_profile<T>(
    name: &str,
    backup: bool,
    update: impl FnOnce(&mut Profile) -> T,
) -> CliResult<T> {
    let path = config_path()?;
    let _lock = ConfigFile::lock(&path)?;
    let mut file = ConfigFile::load(&path)?;
    if let Some(previous) = file.profiles.get(name).filter(|_| backup) {
        let mut archive = format!("{name}-compose");
        let mut suffix = 1;
        while file.profiles.get(&archive).is_some_and(|p| p != previous) {
            suffix += 1;
            archive = format!("{name}-compose-{suffix}");
        }
        let previous = previous.clone();
        file.profiles.entry(archive).or_insert(previous);
    }
    let value = update(file.profiles.entry(name.to_string()).or_default());
    file.save(&path)?;
    tighten_config_dir(&path);
    Ok(value)
}

/// Set `default_profile` to `name` when no default profile is configured yet
/// and no `GRADIATED_API_KEY` / `GRAD_API_KEY` / `GRADIATED_BASE_URL` env vars
/// are active in this shell. Returns `(is_default, made_default)`.
pub fn set_default_profile_if_unset(name: &str) -> CliResult<(bool, bool)> {
    let path = config_path()?;
    let _lock = ConfigFile::lock(&path)?;
    let mut file = ConfigFile::load(&path)?;
    let mut made_default = false;
    let has_env_auth = [
        config::ENV_API_KEY,
        config::ENV_API_KEY_ALT,
        config::ENV_BASE_URL,
    ]
    .iter()
    .any(|v| std::env::var(v).ok().is_some_and(|s| !s.trim().is_empty()));
    let has_explicit_default = file
        .default_profile
        .as_deref()
        .is_some_and(|p| !p.trim().is_empty());
    let has_default_profile = file.profiles.get(DEFAULT_PROFILE).is_some_and(|p| {
        p.has_credentials() || p.base_url.as_deref().is_some_and(|u| !u.trim().is_empty())
    });
    if !has_env_auth && !has_explicit_default && !has_default_profile {
        file.default_profile = Some(name.to_string());
        made_default = true;
        file.save(&path)?;
        tighten_config_dir(&path);
    }
    let is_default = file.default_profile.as_deref() == Some(name);
    Ok((is_default, made_default))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn omitted_scope_retains_inference_but_explicit_reduction_does_not() {
        let requested = "training inference offline_access";
        assert_eq!(granted_scope(requested, None), requested);
        assert_eq!(granted_scope(requested, Some(" ")), requested);
        assert_eq!(granted_scope(requested, Some("training")), "training");
    }

    #[test]
    fn warns_on_permissive_config_and_tightens_dir() {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("grad-auth-perms-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = dir.join("config.json");
        std::fs::write(&cfg, "{}\n").unwrap();
        std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o644)).unwrap();

        let warn = config_perm_warning(&cfg).expect("0644 should warn");
        assert!(
            warn.contains("0644") && warn.contains("chmod 600"),
            "{warn}"
        );

        std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(config_perm_warning(&cfg).is_none());

        tighten_config_dir(&cfg);
        let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_profile_set_when_missing_and_preserved_when_present() {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("grad-default-prof-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");

        // Fresh config: setting local sets default_profile = "local".
        let mut file = ConfigFile::load(&cfg_path).unwrap();
        file.profiles.insert(
            "local".into(),
            Profile {
                base_url: Some("http://127.0.0.1:18787".into()),
                api_key: Some("grad_local_1".into()),
                ..Default::default()
            },
        );
        let has_default = file.profiles.get(DEFAULT_PROFILE).is_some_and(|p| {
            p.has_credentials() || p.base_url.as_deref().is_some_and(|u| !u.trim().is_empty())
        });
        assert!(!has_default);
        file.default_profile = Some("local".into());
        file.save(&cfg_path).unwrap();

        let reloaded = ConfigFile::load(&cfg_path).unwrap();
        assert_eq!(reloaded.default_profile.as_deref(), Some("local"));

        // Existing default profile: should be detected as present.
        let mut with_cloud = reloaded;
        with_cloud.default_profile = None;
        with_cloud.profiles.insert(
            DEFAULT_PROFILE.into(),
            Profile {
                base_url: Some("https://api.gradiated.com".into()),
                api_key: Some("grad_cloud_1".into()),
                ..Default::default()
            },
        );
        assert!(with_cloud
            .profiles
            .get(DEFAULT_PROFILE)
            .is_some_and(|p| p.has_credentials()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
