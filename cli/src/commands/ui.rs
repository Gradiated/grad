//! `grad ui` and `grad <resource> view`: open a page of the web UI in a browser.
//!
//! On Gradiated Cloud the page is the console's (`console_url` from
//! `GET /v1/whoami`), and the browser's own console session signs it in: no
//! credential goes in the URL. On a local or self-hosted server it is grad's own
//! web UI at the API's base URL, and the profile's API key rides in a one-time
//! `#key=` URL fragment: browsers never send fragments to the server, and the
//! page moves the key into sessionStorage and strips it from the address bar on
//! load. The key is never printed; `--no-open` prints the URL without it.

use grad_sdk::{Client, DeploymentMode};
use serde_json::json;
use std::process::Stdio;

use crate::cli::{OpenArgs, UiArgs};
use crate::commands::{resolve_eval, resolve_run_or_trainer, Ctx, ResolvedTarget};
use crate::output::{CliError, CliResult};

/// A page of the web UI. Cloud's console and grad's own UI share these paths.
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
    /// The path under the UI's root (percent-encoded).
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
    /// Gradiated Cloud's console (signed in by the browser's own session).
    Cloud { console: String },
    /// grad's own web UI on a local or self-hosted server, with the key handed over.
    Local { base: String, key: Option<String> },
}

impl Target {
    pub fn mode(&self) -> &'static str {
        match self {
            Target::Cloud { .. } => "cloud",
            Target::Local { .. } => "self-hosted",
        }
    }

    /// The page's URL, never with a credential in it.
    pub fn page_url(&self, page: &Page) -> String {
        let root = match self {
            Target::Cloud { console } => console,
            Target::Local { base, .. } => base,
        };
        format!("{}{}", root.trim_end_matches('/'), page.path())
    }

    /// The URL handed to the browser: on a local or self-hosted server, the page
    /// plus a one-time `#key=` fragment; on Cloud, the page alone.
    pub fn browser_url(&self, page: &Page) -> String {
        let url = self.page_url(page);
        match self {
            Target::Local { key: Some(k), .. } if !k.is_empty() => {
                format!("{}#key={}", url, encode(k))
            }
            _ => url,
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
async fn target(client: &Client) -> CliResult<Target> {
    let me = client.whoami().await?;
    if matches!(me.deployment_mode, DeploymentMode::Cloud) {
        let console = me
            .console_url
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| {
                CliError::general(
                    "console_url_unavailable",
                    "this Gradiated Cloud server doesn't report its console URL",
                )
                .hint("Open the console in your browser, or upgrade the server (it sets GRAD_CONSOLE_URL).")
            })?;
        return Ok(Target::Cloud { console });
    }
    let cfg = client.resolved_config();
    Ok(Target::Local {
        base: cfg.base_url.clone(),
        key: cfg.api_key.clone(),
    })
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

fn open_browser(url: &str) -> Result<(), String> {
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

/// Open (or, with `--no-open`, print) `page` where this profile's server shows it.
async fn open(ctx: &Ctx, client: &Client, page: Page, args: &OpenArgs) -> CliResult {
    let target = target(client).await?;
    let url = target.page_url(&page);
    let out = &ctx.out;
    let mode = target.mode();

    if args.no_open {
        out.line(&url);
        if target.hands_over_key() {
            out.note("Sign in with your API key, or leave out --no-open to open it with your key filled in.");
        }
        return out.done(&json!({ "url": url, "mode": mode, "opened": false }));
    }

    open_browser(&target.browser_url(&page)).map_err(|e| {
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
    open(ctx, &client, Page::Runs, &args.open).await
}

/// `grad runs view RUN`: a managed run's or an interactive trainer's page.
pub async fn view_run(ctx: &Ctx, client: &Client, run: &str, args: &OpenArgs) -> CliResult {
    let page = match resolve_run_or_trainer(client, &ctx.out, run).await? {
        ResolvedTarget::Run(r) => Page::Run(r.id),
        ResolvedTarget::Trainer(t) => Page::Trainer(t.id),
    };
    open(ctx, client, page, args).await
}

/// `grad datasets view NAME`.
pub async fn view_dataset(ctx: &Ctx, client: &Client, name: &str, args: &OpenArgs) -> CliResult {
    let d = client.datasets().get(name).await?;
    open(ctx, client, Page::Dataset(d.name), args).await
}

/// `grad evals view EVAL`.
pub async fn view_eval(ctx: &Ctx, client: &Client, eval: &str, args: &OpenArgs) -> CliResult {
    let id = resolve_eval(client, &ctx.out, eval).await?;
    let ev = client.evals().get(&id).await?;
    open(ctx, client, Page::Eval(ev.id), args).await
}

/// `grad artifacts view REF` (id, NAME@VERSION or NAME@latest).
pub async fn view_artifact(
    ctx: &Ctx,
    client: &Client,
    reference: &str,
    args: &OpenArgs,
) -> CliResult {
    let a = client.artifacts().get(reference).await?;
    open(ctx, client, Page::Artifact(a.id), args).await
}

/// `grad checkpoints view CKPT`: the artifacts page with the checkpoint's card.
pub async fn view_checkpoint(
    ctx: &Ctx,
    client: &Client,
    checkpoint: &str,
    args: &OpenArgs,
) -> CliResult {
    let ck = client.checkpoints().get(checkpoint).await?;
    open(ctx, client, Page::Checkpoint(ck.id), args).await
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
    fn pages_share_paths_across_cloud_and_local() {
        let cloud = Target::Cloud {
            console: "https://console.example.com/training".into(),
        };
        for (page, path) in [
            (Page::Runs, "/runs"),
            (Page::Run("run_1".into()), "/runs/run_1"),
            (Page::Trainer("trn_1".into()), "/trainers/trn_1"),
            (
                Page::Dataset("support prod".into()),
                "/datasets/support%20prod",
            ),
            (Page::Eval("eval_1".into()), "/evals/eval_1"),
            (Page::Artifact("art_1".into()), "/artifacts/art_1"),
            (
                Page::Checkpoint("ckpt_1".into()),
                "/artifacts?checkpoint=ckpt_1",
            ),
        ] {
            assert_eq!(
                cloud.page_url(&page),
                format!("https://console.example.com/training{}", path)
            );
            assert_eq!(cloud.browser_url(&page), cloud.page_url(&page));
            assert_eq!(
                local(None).page_url(&page),
                format!("http://127.0.0.1:18787{}", path)
            );
        }
        assert_eq!(
            Page::Run("a b/c".into()).path(),
            "/runs/a%20b%2Fc",
            "ids are one path segment"
        );
    }

    #[test]
    fn only_local_urls_carry_the_key_and_only_in_the_fragment() {
        let page = Page::Run("run_1".into());
        assert_eq!(
            local(Some("grad_ab+c")).browser_url(&page),
            "http://127.0.0.1:18787/runs/run_1#key=grad_ab%2Bc"
        );
        assert_eq!(
            local(Some("grad_ab+c")).page_url(&page),
            "http://127.0.0.1:18787/runs/run_1"
        );
        assert_eq!(
            local(Some("")).browser_url(&page),
            "http://127.0.0.1:18787/runs/run_1"
        );
        assert_eq!(
            local(None).browser_url(&page),
            "http://127.0.0.1:18787/runs/run_1"
        );
        let cloud = Target::Cloud {
            console: "https://console.example.com/training/".into(),
        };
        assert_eq!(
            cloud.browser_url(&page),
            "https://console.example.com/training/runs/run_1"
        );
    }
}
