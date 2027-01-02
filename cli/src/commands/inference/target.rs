//! Resolve inference independently of the workspace API and training queue.
use super::{auth, CliError, CliResult, ComputeArgs, Ctx};
use crate::cli::Compute;
use grad_sdk::{
    config::{self, DEFAULT_BASE_URL, DEFAULT_PROFILE},
    ConfigFile,
};
use serde::Serialize;

const SETTING: &str = "inference_target";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Target {
    Local,
    Cloud,
    Server,
}

impl Target {
    pub fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Cloud => "cloud",
            Self::Server => "server",
        }
    }
    pub fn generation(self) -> CliResult<Self> {
        if self == Self::Server {
            return Err(CliError::usage("Server profiles do not support direct inference. Use --local for the direct runtime."));
        }
        Ok(self)
    }
}

#[derive(Serialize)]
pub(super) struct Selection {
    pub target: Target,
    source: &'static str,
}

pub(super) fn key_present(ctx: &Ctx) -> bool {
    ctx.global.api_key.is_some()
        || [config::ENV_API_KEY, config::ENV_API_KEY_ALT]
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| !v.trim().is_empty()))
}

pub(super) fn explicit_endpoint(ctx: &Ctx) -> bool {
    ctx.global.base_url.is_some()
        || std::env::var(config::ENV_BASE_URL).is_ok_and(|u| !u.trim().is_empty())
}

pub(super) fn cloud_context(ctx: &Ctx, file: &ConfigFile) -> Ctx {
    let mut global = ctx.global.clone();
    // An implicit queue is for training. Let the SDK keep explicit credentials
    // and endpoint overrides ahead of any saved Cloud login.
    if global.profile.is_none()
        && !explicit_endpoint(ctx)
        && file
            .default_profile
            .as_deref()
            .and_then(|name| file.profiles.get(name))
            .and_then(|p| p.base_url.as_deref())
            .is_some_and(|url| endpoint(url) == Target::Server)
    {
        if key_present(ctx) {
            global.base_url = Some(DEFAULT_BASE_URL.into());
        } else if file.profiles.contains_key(DEFAULT_PROFILE) {
            global.profile = Some(DEFAULT_PROFILE.into());
        }
    }
    Ctx::new(global, crate::output::Out::new(ctx.out.json))
}

fn endpoint(url: &str) -> Target {
    if crate::commands::cloud_endpoint(url) {
        Target::Cloud
    } else {
        Target::Server
    }
}

fn resolve(ctx: &Ctx, args: &ComputeArgs, file: &ConfigFile) -> CliResult<Selection> {
    let selected = |target, source| Ok(Selection { target, source });
    match args.selected() {
        Some(Compute::Local) => return selected(Target::Local, "flag"),
        Some(Compute::Cloud) => return selected(Target::Cloud, "flag"),
        None => (),
    }
    if ctx.global.profile.as_deref() == Some("local")
        && !explicit_endpoint(ctx)
        && file.profiles.get("local").is_none_or(crate::local::managed)
    {
        return selected(Target::Local, "profile");
    }
    match file.extra.get(SETTING).and_then(|v| v.as_str()) {
        Some("local") => return selected(Target::Local, "saved"),
        Some("cloud") => return selected(Target::Cloud, "saved"),
        Some(_) => {
            return Err(CliError::usage(
                "Invalid saved target. Run grad target local or grad target cloud.",
            ))
        }
        None => {}
    }
    if ctx.global.profile.is_some() || explicit_endpoint(ctx) {
        let source = if ctx.global.profile.is_some() {
            "profile"
        } else {
            "endpoint"
        };
        let (client, login) = ctx.client_with_login()?;
        let target = endpoint(client.base_url());
        if target == Target::Cloud
            && client.resolved_config().api_key.is_none()
            && !login.is_some_and(|binding| binding.request_inference)
        {
            return selected(Target::Local, "default");
        }
        return selected(target, source);
    }
    let default = file.default_profile.as_deref().unwrap_or(DEFAULT_PROFILE);
    if default != "local" {
        if let Some(target) = login_target(file, default) {
            return selected(target, "login");
        }
    }
    if key_present(ctx) {
        return selected(Target::Cloud, "api_key");
    }
    selected(Target::Local, "default")
}

pub(super) fn current(ctx: &Ctx, args: &ComputeArgs) -> CliResult<Target> {
    Ok(resolve(ctx, args, &ConfigFile::load(&auth::config_path()?)?)?.target)
}

fn save(file: &mut ConfigFile, target: Target) {
    file.extra.insert(SETTING.into(), target.name().into());
}

fn inference_access(profile: &grad_sdk::config::Profile) -> bool {
    profile
        .api_key
        .as_deref()
        .is_some_and(|key| !key.trim().is_empty())
        || (profile.has_credentials() && crate::oauth::has_inference_grant(profile))
}

fn login_target(file: &ConfigFile, name: &str) -> Option<Target> {
    let p = file.profiles.get(name)?;
    let target = endpoint(p.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL));
    (target == Target::Server || inference_access(p)).then_some(target)
}

pub(crate) fn defaults_to_cloud(file: &ConfigFile, name: &str) -> bool {
    name != "local"
        && name == file.default_profile.as_deref().unwrap_or(DEFAULT_PROFILE)
        && !file.extra.contains_key(SETTING)
        && login_target(file, name) == Some(Target::Cloud)
}

pub(crate) fn logout(file: &mut ConfigFile, name: &str) {
    // Fall back to the signed-out default without inventing a local preference.
    if name == DEFAULT_PROFILE && file.extra.get(SETTING).and_then(|v| v.as_str()) == Some("cloud")
    {
        file.extra.remove(SETTING);
    }
}

pub fn command(ctx: &Ctx, selected: Option<Compute>) -> CliResult {
    let path = auth::config_path()?;
    let _lock = selected.map(|_| ConfigFile::lock(&path)).transpose()?;
    let mut file = ConfigFile::load(&path)?;
    if let Some(t) = selected {
        let target = match t {
            Compute::Local => Target::Local,
            Compute::Cloud => {
                super::cloud::check_login(ctx, &file)?;
                Target::Cloud
            }
        };
        save(&mut file, target);
    }
    let selection = resolve(ctx, &ComputeArgs::default(), &file)?;
    if selected.is_some() {
        file.save(&path)?
    }
    ctx.out.line(format!(
        "{} ({})",
        selection.target.name(),
        selection.source
    ));
    ctx.out.done(&serde_json::json!({"target":selection.target,"source":selection.source,"saved":file.extra.get(SETTING)}))
}

#[test]
fn cloud_login_notice_follows_the_selected_default_profile() {
    let mut file = ConfigFile::default();
    for name in ["work", "local", DEFAULT_PROFILE] {
        file.profiles.entry(name.into()).or_default().api_key = Some("test".into());
    }
    assert!(defaults_to_cloud(&file, DEFAULT_PROFILE));
    file.default_profile = Some("work".into());
    assert!(defaults_to_cloud(&file, "work"));
    assert!(!defaults_to_cloud(&file, DEFAULT_PROFILE));
    file.default_profile = Some("local".into());
    assert!(!defaults_to_cloud(&file, "local"));
    file.default_profile = Some("work".into());
    save(&mut file, Target::Local);
    assert!(!defaults_to_cloud(&file, "work"));
}
