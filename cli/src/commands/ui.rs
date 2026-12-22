//! `grad ui` and `grad <resource> view`: open a page of the web UI in a browser.
//!
//! On Gradiated Cloud the CLI opens exactly the `console_url` the server returns
//! (the resource's own, or `GET /v1/whoami`'s for `grad ui`) and builds no console
//! path itself: grad-server's console link helper is the one place those paths
//! live. The browser's console session signs the page in; no credential goes in
//! the URL. On a local or self-hosted server the page is grad's own web UI at the
//! API's base URL (its paths ship with grad), and the profile's API key rides in
//! a one-time `#key=` URL fragment: browsers never send fragments to the server,
//! and the page moves the key into sessionStorage and strips it from the address
//! bar on load. The key is never printed; `--no-open` prints the URL without it.
//!
//! Every `view` takes `latest` for the newest one (see [`LATEST`]).

use grad_sdk::{
    ArtifactFilter, Checkpoint, Client, DeploymentMode, Error as SdkError, EvalFilter, ListParams,
    RunFilter, Trainer, TrainerMode,
};
use serde_json::json;
use std::process::Stdio;

use crate::cli::{OpenArgs, UiArgs};
use crate::commands::trainers::ts_ms;
use crate::commands::{
    cmp_created_newest_first, resolve_eval, resolve_run, resolve_run_or_trainer, Ctx,
    ResolvedTarget,
};
use crate::output::{CliError, CliResult, EXIT_NOT_FOUND};

/// The reference every `grad <resource> view` takes for the newest one, by
/// creation time, in the scope its `list` command shows (this workspace).
///
/// It is always the keyword: something actually named `latest` opens by its id
/// (`run_...`, `trn_...`, `eval_...`, `ckpt_...`) or, for an artifact, by
/// `latest@VERSION`. Datasets have no id form, so a dataset actually named
/// `latest` still opens by name and the keyword means the newest only when no
/// dataset has that name.
pub const LATEST: &str = "latest";

/// The first item of one page of `limit` 1: the newest, as lists are newest first.
fn newest_only() -> ListParams {
    ListParams {
        limit: Some(1),
        cursor: None,
    }
}

/// "No runs in this workspace yet", exit 4.
fn none_yet(code: &str, what: &str, hint: &str) -> CliError {
    CliError::new(
        EXIT_NOT_FOUND,
        code,
        format!("No {} in this workspace yet", what),
    )
    .hint(hint.to_string())
}

/// A page of grad's own web UI (local and self-hosted servers).
#[derive(Debug, Clone, PartialEq)]
pub enum Page {
    Runs,
    Run(String),
    Trainer(String),
    Dataset(String),
    Eval(String),
    Artifact(String),
    Checkpoint(String),
}

impl Page {
    /// The path in grad's web UI (percent-encoded).
    pub fn path(&self) -> String {
        match self {
            Page::Runs => "/runs".into(),
            Page::Run(id) => format!("/runs/{}", encode(id)),
            Page::Trainer(id) => format!("/trainers/{}", encode(id)),
            Page::Dataset(name) => format!("/datasets/{}", encode(name)),
            Page::Eval(id) => format!("/evals/{}", encode(id)),
            Page::Artifact(id) => format!("/artifacts/{}", encode(id)),
            Page::Checkpoint(id) => format!("/artifacts?checkpoint={}", encode(id)),
        }
    }
}

/// Where pages open.
#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    /// Gradiated Cloud's console, at the links the server returns.
    Cloud,
    /// grad's own web UI on a local or self-hosted server, with the key handed over.
    Local { base: String, key: Option<String> },
}

/// The URL to show (never with a credential) and the one handed to the browser.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub url: String,
    pub browser_url: String,
}

impl Target {
    pub fn mode(&self) -> &'static str {
        match self {
            Target::Cloud => "cloud",
            Target::Local { .. } => "self-hosted",
        }
    }

    /// On Cloud, `console_url` exactly as the server returned it; elsewhere grad's
    /// web UI page, handed to the browser with a one-time `#key=` fragment.
    pub fn link(&self, page: &Page, console_url: Option<String>) -> CliResult<Link> {
        match self {
            Target::Cloud => {
                let url = console_url
                    .filter(|u| !u.trim().is_empty())
                    .ok_or_else(|| {
                        CliError::general(
                            "console_url_unavailable",
                            "this Gradiated Cloud server doesn't return console links",
                        )
                        .hint("Open the console in your browser, or upgrade the server (it sets GRAD_CONSOLE_URL).")
                    })?;
                Ok(Link {
                    browser_url: url.clone(),
                    url,
                })
            }
            Target::Local { base, key } => {
                let url = format!("{}{}", base.trim_end_matches('/'), page.path());
                let browser_url = match key {
                    Some(k) if !k.is_empty() => format!("{}#key={}", url, encode(k)),
                    _ => url.clone(),
                };
                Ok(Link { url, browser_url })
            }
        }
    }

    fn hands_over_key(&self) -> bool {
        matches!(self, Target::Local { key: Some(k), .. } if !k.is_empty())
    }
}

/// Percent-encodes everything outside RFC 3986's unreserved set.
fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{:02X}", b),
        })
        .collect()
}

/// Cloud (from `GET /v1/whoami`) opens the console, anything else grad's own UI.
/// Also returns whoami's `console_url` (the console's runs page).
async fn target(client: &Client) -> CliResult<(Target, Option<String>)> {
    let me = client.whoami().await?;
    if matches!(me.deployment_mode, DeploymentMode::Cloud) {
        return Ok((Target::Cloud, me.console_url));
    }
    let cfg = client.resolved_config();
    Ok((
        Target::Local {
            base: cfg.base_url.clone(),
            key: client.current_token(),
        },
        None,
    ))
}

/// `$BROWSER` (a command, run without a shell), else the platform opener.
fn opener() -> (String, Vec<String>) {
    if let Some(b) = std::env::var("BROWSER")
        .ok()
        .filter(|b| !b.trim().is_empty())
    {
        let mut parts = b.split_whitespace().map(String::from);
        let cmd = parts.next().unwrap_or_default();
        return (cmd, parts.collect());
    }
    if cfg!(target_os = "macos") {
        ("open".into(), vec![])
    } else if cfg!(windows) {
        (
            "rundll32".into(),
            vec!["url.dll,FileProtocolHandler".into()],
        )
    } else {
        ("xdg-open".into(), vec![])
    }
}

pub(super) fn open_browser(url: &str) -> Result<(), String> {
    let (cmd, args) = opener();
    let status = std::process::Command::new(&cmd)
        .args(&args)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("{}: {}", cmd, e))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{} exited with {}", cmd, status))
    }
}

/// Open (or, with `--no-open`, print) `link`.
fn open(ctx: &Ctx, target: &Target, link: Link, args: &OpenArgs) -> CliResult {
    let out = &ctx.out;
    let mode = target.mode();
    let url = link.url;

    if args.no_open {
        out.line(&url);
        if target.hands_over_key() {
            out.note("Sign in with your API key, or leave out --no-open to open it with your key filled in.");
        }
        return out.done(&json!({ "url": url, "mode": mode, "opened": false }));
    }

    open_browser(&link.browser_url).map_err(|e| {
        CliError::general(
            "browser_unavailable",
            format!("could not open a browser ({})", e),
        )
        .hint(format!(
            "Open {} yourself, or set BROWSER to your browser command.",
            url
        ))
    })?;
    out.line(format!("Opened {}", url));
    if target.hands_over_key() {
        out.note("Signed in with this profile's key for that browser tab only.");
    }
    out.done(&json!({ "url": url, "mode": mode, "opened": true }))
}

/// `grad ui`: the runs page.
pub async fn ui(ctx: &Ctx, args: UiArgs) -> CliResult {
    if let Some(r) = args.resource {
        let group = if r.starts_with("eval_") {
            "evals"
        } else {
            "runs"
        };
        return Err(CliError::usage(
            "`grad ui` opens the runs page; open one resource with `grad <resource> view`",
        )
        .hint(format!(
            "Run `grad {} view {}` (datasets, artifacts and checkpoints have `view` too).",
            group, r
        )));
    }
    let client = ctx.client().await?;
    let (target, runs_url) = target(&client).await?;
    let link = target.link(&Page::Runs, runs_url)?;
    open(ctx, &target, link, &args.open)
}

/// Trainers fetched per page while looking for the newest one `grad runs list` shows.
const TRAINER_PAGE: u32 = 20;
/// Pages of sample-mode trainers to skip before giving up on finding another.
const TRAINER_PAGES_MAX: usize = 5;

/// The newest interactive trainer `grad runs list` shows (sample-mode trainers are
/// hidden there unless `--samples`), stopping at the first one older than
/// `older_than` (the newest managed run wins then). Empty when the server has no
/// `/v1/trainers` or the key can't read it, as in `grad runs list`.
async fn newest_listed_trainer(
    c: &Client,
    older_than: Option<&str>,
    project_id: Option<&str>,
) -> CliResult<Option<Trainer>> {
    let mut cursor = None;
    for _ in 0..TRAINER_PAGES_MAX {
        let p = ListParams {
            limit: Some(TRAINER_PAGE),
            cursor,
        };
        let page = match c.trainers().list_in_project(None, &p, project_id).await {
            Ok(page) => page,
            Err(
                SdkError::NotFound(_)
                | SdkError::PermissionDenied(_)
                | SdkError::FeatureUnavailable(_),
            ) => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        for t in &page.data {
            check_view_project(project_id, t.project_id.as_deref())?;
        }
        for t in page.data {
            if let Some(run_at) = older_than {
                if cmp_created_newest_first(&t.created_at, run_at) == std::cmp::Ordering::Greater {
                    return Ok(None);
                }
            }
            if t.mode != TrainerMode::Sample {
                return Ok(Some(t));
            }
        }
        match page.next_cursor {
            Some(n) if !n.is_empty() => cursor = Some(n),
            _ => break,
        }
    }
    Ok(None)
}

fn check_view_project(expected: Option<&str>, actual: Option<&str>) -> CliResult {
    if expected.is_some() && actual != expected {
        return Err(CliError::general("project_filter_unsupported", "The server did not honor the project filter. Retry after the upgrade or open a run by ID."));
    }
    Ok(())
}

/// The newest managed run or interactive trainer, as `grad runs list` shows them.
async fn newest_run_or_trainer(ctx: &Ctx, c: &Client) -> CliResult<ResolvedTarget> {
    let selected = super::projects::listing_selection(ctx, None)?;
    let project = super::projects::listing_project_id(ctx, c, selected.as_deref(), false).await?;
    match latest_in_project(c, project.as_deref()).await {
        Err(e) if project.is_some() && e.code == "project_filter_unsupported" => {
            ctx.out.warn("The server did not honor the project filter. Opening the latest run across all projects.");
            latest_in_project(c, None).await
        }
        result => result,
    }
}

async fn latest_in_project(c: &Client, project_id: Option<&str>) -> CliResult<ResolvedTarget> {
    let run = c
        .runs()
        .list_in_project(&RunFilter::default(), &newest_only(), project_id)
        .await?
        .data
        .into_iter()
        .next();
    if let Some(run) = &run {
        check_view_project(project_id, run.project_id.as_deref())?;
    }
    let trainer =
        newest_listed_trainer(c, run.as_ref().map(|r| r.created_at.as_str()), project_id).await?;
    match (run, trainer) {
        (_, Some(t)) => Ok(ResolvedTarget::Trainer(Box::new(t))),
        (Some(r), None) => Ok(ResolvedTarget::Run(Box::new(r))),
        (None, None) if project_id.is_some() => Err(CliError::new(
            EXIT_NOT_FOUND,
            "run_not_found",
            "No runs in the selected project yet",
        )
        .hint("Use `grad runs list --all-projects` to see runs in other projects.".to_string())),
        (None, None) => Err(none_yet(
            "run_not_found",
            "runs",
            "Start one with `grad train`, or plan one with `grad runs plan`.",
        )),
    }
}

/// `grad runs view RUN`: a managed run's or an interactive trainer's page.
pub async fn view_run(ctx: &Ctx, client: &Client, run: &str, args: &OpenArgs) -> CliResult {
    let (target, _) = target(client).await?;
    let resolved = if run == LATEST {
        newest_run_or_trainer(ctx, client).await?
    } else {
        resolve_run_or_trainer(client, &ctx.out, run).await?
    };
    let (page, console_url) = match resolved {
        ResolvedTarget::Run(r) => (Page::Run(r.id), r.console_url),
        ResolvedTarget::Trainer(t) => (Page::Trainer(t.id), t.console_url),
    };
    open(ctx, &target, target.link(&page, console_url)?, args)
}

/// `grad datasets view NAME`.
pub async fn view_dataset(ctx: &Ctx, client: &Client, name: &str, args: &OpenArgs) -> CliResult {
    let (target, _) = target(client).await?;
    let d = match client.datasets().get(name).await {
        Err(SdkError::NotFound(_)) if name == LATEST => client
            .datasets()
            .list(None, &newest_only())
            .await?
            .data
            .into_iter()
            .next()
            .ok_or_else(|| {
                none_yet(
                    "dataset_not_found",
                    "datasets",
                    "Push one with `grad datasets push NAME FILE`.",
                )
            })?,
        other => other?,
    };
    open(
        ctx,
        &target,
        target.link(&Page::Dataset(d.name), d.console_url)?,
        args,
    )
}

/// `grad evals view EVAL`.
pub async fn view_eval(ctx: &Ctx, client: &Client, eval: &str, args: &OpenArgs) -> CliResult {
    let (target, _) = target(client).await?;
    let id = if eval == LATEST {
        client
            .evals()
            .list(&EvalFilter::default(), &newest_only())
            .await?
            .data
            .into_iter()
            .next()
            .ok_or_else(|| {
                none_yet(
                    "eval_not_found",
                    "evals",
                    "Start one with `grad evals create`.",
                )
            })?
            .id
    } else {
        resolve_eval(client, &ctx.out, eval).await?
    };
    let ev = client.evals().get(&id).await?;
    open(
        ctx,
        &target,
        target.link(&Page::Eval(ev.id), ev.console_url)?,
        args,
    )
}

/// `grad artifacts view REF` (id, NAME@VERSION, NAME@latest, or `latest` for the newest).
pub async fn view_artifact(
    ctx: &Ctx,
    client: &Client,
    reference: &str,
    args: &OpenArgs,
) -> CliResult {
    let (target, _) = target(client).await?;
    let a = if reference == LATEST {
        client
            .artifacts()
            .list(&ArtifactFilter::default(), &newest_only())
            .await?
            .data
            .into_iter()
            .next()
            .ok_or_else(|| {
                none_yet(
                    "artifact_not_found",
                    "artifacts",
                    "Finish a run, or add one with `grad artifacts upload` or `grad artifacts import`.",
                )
            })?
    } else {
        client.artifacts().get(reference).await?
    };
    open(
        ctx,
        &target,
        target.link(&Page::Artifact(a.id), a.console_url)?,
        args,
    )
}

/// A run's newest unexpired checkpoint. The server lists a run's checkpoints by
/// step (oldest first, no other order), so this reads them all: a run keeps few.
async fn newest_checkpoint_of(c: &Client, run_id: &str, run_name: &str) -> CliResult<Checkpoint> {
    c.runs()
        .checkpoints_all(run_id)
        .await?
        .into_iter()
        .max_by_key(|k| (ts_ms(&k.created_at), k.step, k.attempt))
        .ok_or_else(|| {
            CliError::new(
                EXIT_NOT_FOUND,
                "checkpoint_not_found",
                format!("Run '{}' ({}) has no checkpoints yet", run_name, run_id),
            )
            .hint("Checkpoints appear as the run saves them; list them with `grad runs checkpoints RUN`.")
        })
}

/// `grad checkpoints view CKPT`: the artifacts page with the checkpoint's card.
/// `RUN@latest` is that run's newest checkpoint; `latest` the newest managed run's.
pub async fn view_checkpoint(
    ctx: &Ctx,
    client: &Client,
    checkpoint: &str,
    args: &OpenArgs,
) -> CliResult {
    let (target, _) = target(client).await?;
    let run_latest = checkpoint
        .strip_suffix("@latest")
        .filter(|r| !r.is_empty() && !checkpoint.starts_with("ckpt_"));
    let ck = if checkpoint == LATEST {
        let run = client
            .runs()
            .list(&RunFilter::default(), &newest_only())
            .await?
            .data
            .into_iter()
            .next()
            .ok_or_else(|| {
                none_yet(
                    "checkpoint_not_found",
                    "checkpoints",
                    "Runs save checkpoints; start one with `grad train`.",
                )
            })?;
        newest_checkpoint_of(client, &run.id, &run.name).await?
    } else if let Some(run) = run_latest {
        let run = resolve_run(client, &ctx.out, run).await?;
        newest_checkpoint_of(client, &run.id, &run.name).await?
    } else {
        client.checkpoints().get(checkpoint).await?
    };
    open(
        ctx,
        &target,
        target.link(&Page::Checkpoint(ck.id), ck.console_url)?,
        args,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(key: Option<&str>) -> Target {
        Target::Local {
            base: "http://127.0.0.1:18787/".into(),
            key: key.map(String::from),
        }
    }

    #[test]
    fn local_pages_use_grad_web_ui_paths() {
        for (page, path) in [
            (Page::Runs, "/runs"),
            (Page::Run("run_1".into()), "/runs/run_1"),
            (Page::Trainer("trn_1".into()), "/trainers/trn_1"),
            (
                Page::Dataset("support prod".into()),
                "/datasets/support%20prod",
            ),
            (Page::Eval("eval_1".into()), "/evals/eval_1"),
            (
                Page::Artifact("a@2026-11-26-1".into()),
                "/artifacts/a%402026-11-26-1",
            ),
            (
                Page::Checkpoint("ckpt_1".into()),
                "/artifacts?checkpoint=ckpt_1",
            ),
        ] {
            let link = local(None)
                .link(&page, Some("https://ignored".into()))
                .unwrap();
            assert_eq!(link.url, format!("http://127.0.0.1:18787{}", path));
            assert_eq!(link.browser_url, link.url);
        }
        assert_eq!(Page::Run("a b/c".into()).path(), "/runs/a%20b%2Fc");
    }

    #[test]
    fn only_local_links_carry_the_key_and_only_in_the_fragment() {
        let page = Page::Run("run_1".into());
        let link = local(Some("grad_ab+c")).link(&page, None).unwrap();
        assert_eq!(link.url, "http://127.0.0.1:18787/runs/run_1");
        assert_eq!(
            link.browser_url,
            "http://127.0.0.1:18787/runs/run_1#key=grad_ab%2Bc"
        );
        let link = local(Some("")).link(&page, None).unwrap();
        assert_eq!(link.browser_url, link.url);
    }

    #[test]
    fn cloud_opens_exactly_the_server_link() {
        let odd = "https://console.example/x/runs/abc?ws=1";
        let link = Target::Cloud
            .link(&Page::Run("run_1".into()), Some(odd.into()))
            .unwrap();
        assert_eq!(link.url, odd);
        assert_eq!(link.browser_url, odd);
        let err = Target::Cloud
            .link(&Page::Run("run_1".into()), None)
            .unwrap_err();
        assert_eq!(err.code, "console_url_unavailable");
    }
}
