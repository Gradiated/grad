//! Command implementations.

pub mod artifacts;
pub mod auth;
pub mod check;
pub mod data;
pub mod deploy;
pub mod doctor;
pub mod envs;
pub mod envs_scaffold;
pub mod envs_shell;
pub mod envs_verify;
pub mod eval;
pub mod feedback;
pub mod inference;
pub mod integrations;
pub mod library;
pub(crate) mod local_model;
pub mod projects;
pub mod proxy;
pub mod run;
pub mod sources;
pub mod train;
pub mod trainers;
pub mod ui;
pub mod usage;
pub mod worker;

use grad_sdk::{
    Client, CursorTrail, Error as SdkError, EvalFilter, ListParams, Run, RunFilter, Trainer,
};
use std::sync::Mutex;

use crate::cli::{Global, PageArgs};
use crate::output::{
    trainer_status_label, CliError, CliResult, Out, EXIT_CONFLICT, EXIT_NOT_FOUND,
};

static INTERRUPT: Mutex<Option<String>> = Mutex::new(None);

/// Set what to tell the user if they press Ctrl-C now.
pub fn on_interrupt(msg: impl Into<String>) {
    if let Ok(mut g) = INTERRUPT.lock() {
        *g = Some(msg.into());
    }
}

pub fn interrupt_message() -> Option<String> {
    INTERRUPT.lock().ok().and_then(|g| g.clone())
}

/// Shared command context.
pub struct Ctx {
    pub workspace: bool,
    pub global: Global,
    pub out: Out,
    #[cfg(unix)]
    pub shutdown: tokio::sync::broadcast::Sender<rustix::process::Signal>,
    #[cfg(unix)]
    terminal: tokio::sync::Mutex<()>,
}

impl Ctx {
    pub fn new(global: Global, out: Out) -> Self {
        Ctx {
            workspace: false,
            global,
            out,
            #[cfg(unix)]
            shutdown: tokio::sync::broadcast::Sender::new(2),
            #[cfg(unix)]
            terminal: Default::default(),
        }
    }

    #[cfg(unix)]
    pub fn child_handles_interrupt(&self) -> bool {
        self.terminal.try_lock().is_err()
    }

    /// The terminal sends SIGINT to the entire foreground process group.
    /// Let an interactive child decide whether that cancels a turn or exits.
    pub async fn run_foreground(
        &self,
        cmd: &mut tokio::process::Command,
    ) -> std::io::Result<std::process::ExitStatus> {
        #[cfg(unix)]
        let _terminal = if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
            Some(self.terminal.lock().await)
        } else {
            None
        };
        cmd.kill_on_drop(true).status().await
    }

    /// Build an API client from flags, env and the config file without refreshing OAuth tokens.
    pub fn client_sync(&self) -> CliResult<Client> {
        Ok(self.client_with_login()?.0)
    }

    fn client_with_login(
        &self,
    ) -> CliResult<(
        Client,
        Option<std::sync::Arc<crate::oauth::LoginSessionBinding>>,
    )> {
        let mut login = None;
        let mut b = Client::builder();
        if let Some(u) = &self.global.base_url {
            b = b.base_url(u);
        }
        if let Some(k) = &self.global.api_key {
            b = b.api_key(k);
        }
        if let Some(p) = &self.global.profile {
            b = b.profile(p);
        }
        // The SDK sends API keys only; a `grad login` session is the CLI's to send.
        if self.global.api_key.is_none() {
            if let Some((token, binding)) = self.login_session()? {
                let global = self.global.clone();
                let binding = std::sync::Arc::new(binding);
                login = Some(binding.clone());
                b = b.cli_login_token(token).cli_login_token_refresher(
                    move |force, current_token| {
                        let g = global.clone();
                        let b = binding.clone();
                        async move {
                            crate::oauth::refresh_login_token(g, b, force, current_token)
                                .await
                                .map_err(|e| e.message)
                        }
                    },
                );
            }
        }
        // Test-only knob: shortens retry backoff in the CLI suite.
        if let Some(ms) = std::env::var("GRAD_RETRY_BASE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
        {
            b = b.retry_base_delay(std::time::Duration::from_millis(ms));
        }
        let client = b.build().map_err(CliError::from)?;
        if login
            .as_ref()
            .is_some_and(|binding| binding.base_url != client.resolved_config().base_url)
        {
            return Err(CliError::general(
                "login_changed",
                "Login changed while building the client. Retry the command.",
            ));
        }
        Ok((client, login))
    }

    /// The access token of the selected profile's `grad login` session, when
    /// no API key applies (flag, profile key or environment) and the profile
    /// belongs to the server being called; never sent anywhere else.
    pub fn login_token(&self) -> CliResult<Option<String>> {
        Ok(self.login_session()?.map(|(token, _)| token))
    }

    /// The `(access_token, binding)` of the selected profile's `grad login` session.
    fn login_session(&self) -> CliResult<Option<(String, crate::oauth::LoginSessionBinding)>> {
        let resolved = grad_sdk::config::resolve(&grad_sdk::config::ConfigInputs {
            base_url: self.global.base_url.clone(),
            profile: self.global.profile.clone(),
            ..Default::default()
        })?;
        if resolved.api_key.is_some() {
            return Ok(None);
        }
        let Some(path) = resolved.config_path.as_ref() else {
            return Ok(None);
        };
        let file = grad_sdk::ConfigFile::load(path)?;
        let Some(profile) = file.profiles.get(&resolved.profile) else {
            return Ok(None);
        };
        let owner = grad_sdk::config::normalize_base_url(
            profile
                .base_url
                .as_deref()
                .filter(|u| !u.trim().is_empty())
                .unwrap_or(grad_sdk::config::DEFAULT_BASE_URL),
        );
        Ok(profile
            .access_token
            .clone()
            .filter(|t| !t.trim().is_empty() && owner == resolved.base_url)
            .map(|token| {
                let binding = crate::oauth::LoginSessionBinding::from_profile(
                    resolved.base_url,
                    resolved.profile,
                    profile,
                    &token,
                );
                (token, binding)
            }))
    }

    /// Build an API client, transparently refreshing an expiring OAuth profile first.
    pub async fn client(&self) -> CliResult<Client> {
        if self.workspace && crate::local::selected(&self.global)? {
            return crate::local::client().await;
        }
        crate::oauth::ensure_fresh_token(self).await?;
        self.client_sync()
    }
}

pub fn page(p: &PageArgs) -> ListParams {
    ListParams {
        limit: p.limit,
        cursor: p.cursor.clone(),
    }
}

/// Print the `--cursor` hint for the next page of a single-page listing.
/// Fails with `pagination_loop` when the server echoed the cursor it was sent
/// (following the hint would loop) and prints nothing after an empty page.
pub fn more_hint(
    out: &Out,
    path: &str,
    p: &PageArgs,
    items: usize,
    next: Option<&str>,
) -> CliResult<()> {
    more_hint_with_args(out, path, p, items, next, &[])
}

fn more_hint_with_args(
    out: &Out,
    path: &str,
    p: &PageArgs,
    items: usize,
    next: Option<&str>,
    args: &[&str],
) -> CliResult<()> {
    let mut trail = CursorTrail::new(path);
    if let Some(n) = trail.advance(p.cursor.as_deref(), items, next)? {
        let mut hint = format!("more: --cursor {}", deploy::shell_quote(&n));
        for flag in args {
            hint.push(' ');
            hint.push_str(&deploy::shell_quote(flag));
        }
        out.note(hint);
    }
    Ok(())
}

/// Runs with this exact name, newest first (the server narrows by substring).
async fn runs_named(c: &Client, name: &str) -> CliResult<Vec<Run>> {
    let by_name = RunFilter {
        search: Some(name.to_string()),
        ..RunFilter::default()
    };
    Ok(c.runs()
        .list_all(&by_name)
        .await?
        .into_iter()
        .filter(|r| r.name == name)
        .collect())
}

/// The note for a name several runs share.
pub fn ambiguous_name_note(name: &str, matches: usize, newest: &str) -> String {
    format!(
        "{} runs match '{}'; showing the newest ({}). Pass a run id to choose.",
        matches, name, newest
    )
}

/// Resolve a run id or a run name to a run. Names aren't unique: a name
/// several runs share resolves to the newest, and says so (on stderr, or in
/// the `--json` envelope's `warnings`).
pub async fn resolve_run(c: &Client, out: &Out, run: &str) -> CliResult<Run> {
    match c.runs().get(run).await {
        Ok(r) => Ok(r),
        Err(SdkError::NotFound(b)) => {
            if run.starts_with("run_") {
                return Err(SdkError::NotFound(b).into());
            }
            let named = runs_named(c, run).await?;
            let Some(newest) = named.first() else {
                return Err(CliError::new(
                    crate::output::EXIT_NOT_FOUND,
                    "run_not_found",
                    format!("no run with id or name '{}'", run),
                )
                .hint("List runs with `grad runs list`."));
            };
            if named.len() > 1 {
                out.warn(ambiguous_name_note(run, named.len(), &newest.id));
            }
            Ok(newest.clone())
        }
        Err(e) => Err(e.into()),
    }
}

/// An eval id, or the newest eval with this name (saying so when several share it).
pub async fn resolve_eval(c: &Client, out: &Out, arg: &str) -> CliResult<String> {
    if arg.starts_with("eval_") {
        return Ok(arg.to_string());
    }
    let by_name = EvalFilter {
        search: Some(arg.to_string()),
        ..EvalFilter::default()
    };
    let named: Vec<String> = c
        .evals()
        .list_all(&by_name)
        .await?
        .into_iter()
        .filter(|e| e.name == arg)
        .map(|e| e.id)
        .collect();
    let Some(newest) = named.first() else {
        return Err(CliError::new(
            EXIT_NOT_FOUND,
            "eval_not_found",
            format!("no eval with id or name '{}'", arg),
        )
        .hint("List evals with `grad evals list`."));
    };
    if named.len() > 1 {
        out.warn(format!(
            "{} evals match '{}'; showing the newest ({}). Pass an eval id to choose.",
            named.len(),
            arg,
            newest
        ));
    }
    Ok(newest.clone())
}

/// A resolved `grad runs` target: either a managed run (`run_...`) or an interactive trainer (`trn_...`).
pub enum ResolvedTarget {
    Run(Box<Run>),
    Trainer(Box<Trainer>),
}

impl ResolvedTarget {
    pub fn id(&self) -> &str {
        match self {
            ResolvedTarget::Run(r) => &r.id,
            ResolvedTarget::Trainer(t) => &t.id,
        }
    }

    pub fn created_at(&self) -> &str {
        match self {
            ResolvedTarget::Run(r) => &r.created_at,
            ResolvedTarget::Trainer(t) => &t.created_at,
        }
    }

    pub fn status_label(&self) -> String {
        match self {
            ResolvedTarget::Run(r) => r.status.to_string(),
            ResolvedTarget::Trainer(t) => trainer_status_label(&t.status),
        }
    }
}

pub(crate) fn cmp_created_newest_first(a: &str, b: &str) -> std::cmp::Ordering {
    trainers::ts_ms(b)
        .cmp(&trainers::ts_ms(a))
        .then_with(|| b.cmp(a))
}

/// Interactive trainers with this exact name, newest first.
/// Gracefully returns empty if the server does not expose `/v1/trainers` or the key lacks `trainers:read`.
async fn trainers_named_best_effort(c: &Client, name: &str) -> CliResult<Vec<Trainer>> {
    match c.trainers().list_all(Some(name)).await {
        Ok(list) => Ok(list.into_iter().filter(|t| t.name == name).collect()),
        Err(
            SdkError::NotFound(_) | SdkError::PermissionDenied(_) | SdkError::FeatureUnavailable(_),
        ) => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

/// Resolve a managed run (`run_...`) or interactive trainer (`trn_...`) by id or name.
pub async fn resolve_run_or_trainer(c: &Client, out: &Out, arg: &str) -> CliResult<ResolvedTarget> {
    if arg.starts_with("trn_") {
        return Ok(ResolvedTarget::Trainer(Box::new(
            c.trainers().get(arg).await?,
        )));
    }
    if arg.starts_with("run_") {
        return Ok(ResolvedTarget::Run(Box::new(c.runs().get(arg).await?)));
    }
    match c.runs().get(arg).await {
        Ok(r) => return Ok(ResolvedTarget::Run(Box::new(r))),
        Err(SdkError::NotFound(_)) => {}
        Err(e) => return Err(e.into()),
    }
    let named_runs = runs_named(c, arg).await?;
    let named_trainers = trainers_named_best_effort(c, arg).await?;
    match (named_runs.as_slice(), named_trainers.as_slice()) {
        ([], []) => Err(CliError::new(
            EXIT_NOT_FOUND,
            "run_not_found",
            format!("no run or interactive trainer with id or name '{}'", arg),
        )
        .hint("List runs with `grad runs list`.")),
        ([newest, ..], []) => {
            if named_runs.len() > 1 {
                out.warn(ambiguous_name_note(arg, named_runs.len(), &newest.id));
            }
            Ok(ResolvedTarget::Run(Box::new(newest.clone())))
        }
        ([], [newest, ..]) => {
            if named_trainers.len() > 1 {
                out.warn(format!(
                    "{} interactive trainers match '{}'; showing the newest ({}). Pass a trainer id to choose.",
                    named_trainers.len(),
                    arg,
                    newest.id
                ));
            }
            Ok(ResolvedTarget::Trainer(Box::new(newest.clone())))
        }
        ([newest_run, ..], [newest_trainer, ..]) => {
            let total = named_runs.len() + named_trainers.len();
            let winner =
                if cmp_created_newest_first(&newest_trainer.created_at, &newest_run.created_at)
                    == std::cmp::Ordering::Less
                {
                    ResolvedTarget::Trainer(Box::new(newest_trainer.clone()))
                } else {
                    ResolvedTarget::Run(Box::new(newest_run.clone()))
                };
            out.warn(format!(
                "{} runs/trainers match '{}' (newest run {}, newest trainer {}); showing the newest ({}). Pass an explicit id (`run_...` or `trn_...`) to choose.",
                total,
                arg,
                newest_run.id,
                newest_trainer.id,
                winner.id()
            ));
            Ok(winner)
        }
    }
}

/// Resolve a managed run or interactive trainer by id or name for a stop/cancel mutation.
pub async fn resolve_run_or_trainer_to_change(
    c: &Client,
    arg: &str,
    latest: bool,
    verb: &str,
) -> CliResult<ResolvedTarget> {
    if arg.starts_with("trn_") {
        return Ok(ResolvedTarget::Trainer(Box::new(
            c.trainers().get(arg).await?,
        )));
    }
    if arg.starts_with("run_") {
        return Ok(ResolvedTarget::Run(Box::new(c.runs().get(arg).await?)));
    }
    let named_runs = runs_named(c, arg).await?;
    let named_trainers = trainers_named_best_effort(c, arg).await?;
    if named_runs.is_empty() && named_trainers.is_empty() {
        return Err(CliError::new(
            EXIT_NOT_FOUND,
            "run_not_found",
            format!("no run or interactive trainer with id or name '{}'", arg),
        )
        .hint("List runs with `grad runs list`."));
    }
    let mut active: Vec<ResolvedTarget> = named_runs
        .iter()
        .filter(|r| !r.status.is_terminal())
        .map(|r| ResolvedTarget::Run(Box::new(r.clone())))
        .chain(
            named_trainers
                .iter()
                .filter(|t| trainers::is_open(t))
                .map(|t| ResolvedTarget::Trainer(Box::new(t.clone()))),
        )
        .collect();
    let mut pool = if !active.is_empty() {
        std::mem::take(&mut active)
    } else {
        named_runs
            .into_iter()
            .map(|r| ResolvedTarget::Run(Box::new(r)))
            .chain(
                named_trainers
                    .into_iter()
                    .map(|t| ResolvedTarget::Trainer(Box::new(t))),
            )
            .collect()
    };
    pool.sort_by(|a, b| cmp_created_newest_first(a.created_at(), b.created_at()));
    if pool.len() == 1 || latest {
        return Ok(pool.remove(0));
    }
    let all_runs = pool.iter().all(|t| matches!(t, ResolvedTarget::Run(_)));
    let all_trainers = pool.iter().all(|t| matches!(t, ResolvedTarget::Trainer(_)));
    let kind_noun = if all_runs {
        "runs"
    } else if all_trainers {
        "interactive trainers"
    } else {
        "runs/trainers"
    };
    let ids = pool
        .iter()
        .map(|t| {
            format!(
                "{} ({}, created {})",
                t.id(),
                t.status_label(),
                t.created_at()
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Err(CliError::new(
        EXIT_CONFLICT,
        "ambiguous_run_name",
        format!("{} {} are named '{}': {}", pool.len(), kind_noun, arg, ids),
    )
    .hint(format!(
        "Pass an id (`grad runs {} {}`), or --latest for the newest.",
        verb,
        pool[0].id()
    )))
}

/// Resolve a run id or name for a command that changes the run (cancel, resume).
///
/// A name never silently picks one of several runs: it must match exactly one
/// run that `eligible` accepts (or, when none is eligible, exactly one run), unless
/// `latest` asks for the newest. Otherwise the command fails and lists the ids.
pub async fn resolve_run_to_change(
    c: &Client,
    run: &str,
    latest: bool,
    verb: &str,
    eligible: impl Fn(&Run) -> bool,
) -> CliResult<Run> {
    if run.starts_with("run_") {
        return Ok(c.runs().get(run).await?);
    }
    let named = runs_named(c, run).await?;
    if named.is_empty() {
        return Err(CliError::new(
            crate::output::EXIT_NOT_FOUND,
            "run_not_found",
            format!("no run with id or name '{}'", run),
        )
        .hint("List runs with `grad runs list`."));
    }
    let active: Vec<&Run> = named.iter().filter(|r| eligible(r)).collect();
    let pool: Vec<&Run> = if active.is_empty() {
        named.iter().collect()
    } else {
        active
    };
    if pool.len() == 1 || latest {
        return Ok(pool[0].clone());
    }
    let ids = pool
        .iter()
        .map(|r| format!("{} ({}, created {})", r.id, r.status, r.created_at))
        .collect::<Vec<_>>()
        .join(", ");
    Err(CliError::new(
        crate::output::EXIT_CONFLICT,
        "ambiguous_run_name",
        format!("{} runs are named '{}': {}", pool.len(), run, ids),
    )
    .hint(format!(
        "Pass a run id (`grad runs {} {}`), or --latest for the newest.",
        verb, pool[0].id
    )))
}

/// Validate a positive, finite float flag.
pub fn positive(v: Option<f64>, flag: &str) -> CliResult<Option<f64>> {
    match v {
        Some(x) if !x.is_finite() || x <= 0.0 => Err(CliError::usage(format!(
            "{} must be a number greater than 0 (got {})",
            flag, x
        ))),
        other => Ok(other),
    }
}

/// Validate a float in [lo, hi].
pub fn in_range(v: Option<f64>, flag: &str, lo: f64, hi: f64) -> CliResult<Option<f64>> {
    match v {
        Some(x) if !x.is_finite() || x < lo || x > hi => Err(CliError::usage(format!(
            "{} must be between {} and {} (got {})",
            flag, lo, hi, x
        ))),
        other => Ok(other),
    }
}

/// Compare using the same URL parser as the HTTP client (including the
/// default HTTPS port, host casing and dot segments).
pub(super) fn cloud_endpoint(raw: &str) -> bool {
    url::Url::parse(&grad_sdk::config::normalize_base_url(raw))
        .is_ok_and(|u| u.as_str().trim_end_matches('/') == grad_sdk::config::DEFAULT_BASE_URL)
}

#[test]
fn cloud_budget_follows_the_parsed_destination() {
    assert!(cloud_endpoint("https://API.gradiated.com:443/v1/"));
    assert!(!cloud_endpoint("https://api.gradiated.com:8443"));
    assert!(!cloud_endpoint("https://api.gradiated.com.test"));
}
