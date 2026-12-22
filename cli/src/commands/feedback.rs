//! `grad feedback`: collect product feedback from humans and coding agents,
//! send anonymous `cli_feedback` events through the telemetry endpoint when
//! telemetry is enabled, and help draft or file public GitHub issues on
//! `Gradiated/grad`.

use serde::Serialize;
use serde_json::{json, Map, Value};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::cli::{Command, FeedbackActor, FeedbackArgs, FeedbackCategory};
use crate::commands::Ctx;
use crate::output::{
    CliError, CliResult, EXIT_ERROR, EXIT_RUN_FAILED, EXIT_UNAVAILABLE, EXIT_USAGE,
};
use crate::telemetry;

pub const FEEDBACK_REPO: &str = "Gradiated/grad";
pub const NEW_ISSUE_BASE_URL: &str = "https://github.com/Gradiated/grad/issues/new";
pub const MAX_MESSAGE_CHARS: usize = 4000;
pub const MAX_TITLE_CHARS: usize = 200;
pub const MAX_DETAIL_CHARS: usize = 2000;
const MAX_STDIN_BYTES: u64 = 64 * 1024;
const SEND_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ISSUE_URL_LEN: usize = 7500;
const GH_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const GH_CREATE_TIMEOUT: Duration = Duration::from_secs(15);
const PROMPT_COOLDOWN_SECS: u64 = 7 * 24 * 60 * 60;

const ALLOWED_RELATED_COMMANDS: &[&str] = &[
    "docs list",
    "docs search",
    "docs show",
    "tools list",
    "tools describe",
    "tools call",
    "login",
    "logout",
    "whoami",
    "config show",
    "config path",
    "models list",
    "models get",
    "datasets list",
    "datasets get",
    "datasets versions",
    "datasets view",
    "datasets create",
    "datasets delete",
    "datasets push",
    "datasets records",
    "datasets record",
    "datasets render",
    "datasets score",
    "datasets filter",
    "datasets import file",
    "datasets import hf",
    "datasets import benchmark",
    "datasets imports",
    "datasets imports list",
    "datasets imports get",
    "datasets imports wait",
    "datasets download",
    "envs init",
    "envs from-git",
    "envs list",
    "envs get",
    "envs push",
    "envs pull",
    "envs verify",
    "envs shell",
    "envs delete",
    "envs import",
    "train",
    "train plan",
    "runs plan",
    "runs create",
    "runs list",
    "runs counts",
    "runs get",
    "runs watch",
    "runs view",
    "runs deployments",
    "runs metrics",
    "runs events",
    "runs examples",
    "runs checkpoints",
    "runs snapshots list",
    "runs snapshots release",
    "runs cancel",
    "runs resume",
    "runs wait",
    "eval",
    "eval plan",
    "eval create",
    "eval list",
    "eval get",
    "eval view",
    "eval wait",
    "eval cancel",
    "eval results",
    "eval outputs",
    "eval failures",
    "evals plan",
    "evals create",
    "evals list",
    "evals get",
    "evals view",
    "evals wait",
    "evals cancel",
    "evals results",
    "evals outputs",
    "evals failures",
    "artifacts list",
    "artifacts get",
    "artifacts view",
    "artifacts download",
    "artifacts upload",
    "artifacts import",
    "artifacts list-imports",
    "artifacts get-import",
    "artifacts wait-import",
    "deploy",
    "check",
    "checkpoints get",
    "checkpoints view",
    "checkpoints update",
    "checkpoints promote",
    "keys list",
    "keys get",
    "keys create",
    "keys revoke",
    "usage",
    "integrations add",
    "integrations list",
    "integrations get",
    "integrations test",
    "integrations update",
    "integrations rm",
    "sources add",
    "sources get",
    "sources update",
    "sources list",
    "sources sync",
    "sources delete",
    "ui",
    "doctor",
    "completion",
    "local up",
    "local down",
    "local status",
    "local logs",
    "local reset",
    "proxy",
    "telemetry status",
    "telemetry enable",
    "telemetry disable",
    "feedback",
];

#[derive(Debug, Serialize)]
struct FeedbackEnvelope {
    install_id: String,
    event_id: String,
    event: &'static str,
    properties: FeedbackProperties,
}

#[derive(Debug, Serialize)]
struct FeedbackProperties {
    category: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expected: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repro: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rating: Option<u8>,
    actor: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    related_command: Option<&'static str>,
    issue_requested: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    issue_created: Option<bool>,
    cli_version: &'static str,
    os: &'static str,
    arch: &'static str,
    install_method: &'static str,
    target_mode: &'static str,
    is_ci: bool,
    is_tty: bool,
    output_format: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct IssueReport {
    repo: &'static str,
    status: &'static str,
    title: String,
    body: String,
    url: String,
    gh_available: Option<bool>,
    gh_authenticated: Option<bool>,
    gh_command: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    created_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_step: Option<String>,
}

/// Execute `grad feedback` from CLI flags or interactive TTY prompts.
pub async fn feedback(ctx: &Ctx, args: FeedbackArgs) -> CliResult {
    run_feedback(ctx, args, true).await
}

async fn run_feedback(ctx: &Ctx, args: FeedbackArgs, allow_stdin: bool) -> CliResult {
    if let Some(reason) = telemetry::feedback_disabled_reason() {
        return Err(telemetry_disabled_error(reason));
    }

    let stdin_tty = io::stdin().is_terminal();
    let stdout_tty = io::stdout().is_terminal();
    let stderr_tty = io::stderr().is_terminal();
    let interactive = stdin_tty
        && stderr_tty
        && !ctx.out.json
        && !ctx.global.plain
        && !ctx.global.is_non_interactive();

    let raw_message = args.message.as_deref().or(args.message_pos.as_deref());

    let mut category = args.category;
    let mut expected = args.expected;
    let mut repro = args.repro;
    let mut rating = args.rating;
    let mut want_issue = args.issue;
    let mut used_interactive_prompt = false;

    let message = match raw_message {
        Some("-") if allow_stdin => read_stdin_message()?,
        Some(text) => text.to_string(),
        None => {
            if !interactive {
                return Err(CliError::usage(
                    "a feedback message is required in non-interactive mode",
                )
                .hint(
                    "Pass `--category <bug|friction|feature|docs|praise|other>` and `--message \"...\"` (or `--message -` for stdin). Add `--issue` to file a GitHub issue unless the feedback is sensitive.",
                ));
            }
            let Some(prompted) = prompt_interactive(
                category,
                expected.as_deref(),
                repro.as_deref(),
                rating,
                want_issue,
            )?
            else {
                ctx.out.line("Feedback cancelled.");
                return Ok(());
            };
            used_interactive_prompt = true;
            category = Some(prompted.category);
            expected = prompted.expected;
            repro = prompted.repro;
            rating = prompted.rating;
            want_issue = prompted.want_issue;
            prompted.message
        }
    };

    let category = match category {
        Some(c) => c,
        None => {
            return Err(
                CliError::usage("`--category` is required in non-interactive mode").hint(
                    "Pass `--category <bug|friction|feature|docs|praise|other>` (for example, `grad feedback --category bug --command train --message \"...\" --issue`).",
                ),
            );
        }
    };

    let message = message.trim().to_string();
    if message.is_empty() {
        return Err(CliError::usage("feedback message cannot be empty")
            .hint("Describe what happened, what you expected, or what would help."));
    }
    if message.chars().count() > MAX_MESSAGE_CHARS {
        return Err(CliError::usage(format!(
            "feedback message exceeds {MAX_MESSAGE_CHARS} characters"
        ))
        .hint("Shorten the message or use `--issue` to link to a GitHub issue."));
    }

    let title = args
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(ref t) = title {
        if t.chars().count() > MAX_TITLE_CHARS {
            return Err(CliError::usage(format!(
                "feedback title exceeds {MAX_TITLE_CHARS} characters"
            )));
        }
    }

    let expected = expected
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(ref e) = expected {
        if e.chars().count() > MAX_DETAIL_CHARS {
            return Err(CliError::usage(format!(
                "`--expected` exceeds {MAX_DETAIL_CHARS} characters"
            )));
        }
    }

    let repro = repro
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(ref r) = repro {
        if r.chars().count() > MAX_DETAIL_CHARS {
            return Err(CliError::usage(format!(
                "`--repro` exceeds {MAX_DETAIL_CHARS} characters"
            )));
        }
    }

    let related_command = args
        .command
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_related_command);

    let (message, msg_redacted) = redact_secrets(&message);
    let (title, title_redacted) = match title {
        Some(t) => {
            let (clean, r) = redact_secrets(&t);
            (Some(clean), r)
        }
        None => (None, false),
    };
    let (expected, expected_redacted) = match expected {
        Some(e) => {
            let (clean, r) = redact_secrets(&e);
            (Some(clean), r)
        }
        None => (None, false),
    };
    let (repro, repro_redacted) = match repro {
        Some(rp) => {
            let (clean, r) = redact_secrets(&rp);
            (Some(clean), r)
        }
        None => (None, false),
    };
    let secrets_redacted = msg_redacted || title_redacted || expected_redacted || repro_redacted;
    let detected_agent = detect_agent_name();
    let explicit_agent = match args.agent.as_deref() {
        Some(raw) => match sanitize_agent_name(raw) {
            Some(clean) => Some(clean),
            None => {
                return Err(CliError::usage(
                    "invalid --agent name; use letters, digits, '.', '_' or '-'",
                ))
            }
        },
        None => None,
    };
    let (actor, effective_agent) = resolve_actor_and_agent(
        args.actor,
        explicit_agent,
        detected_agent,
        used_interactive_prompt,
        stdin_tty && stdout_tty && !ctx.out.json,
    );

    let os = telemetry::current_os();
    let arch = telemetry::current_arch();
    let install_method = telemetry::detect_install_method();
    let target_mode = telemetry::resolve_target_mode(&ctx.global);
    let is_ci = telemetry::detect_ci();
    let is_tty = stdout_tty && stderr_tty;
    let output_format = if ctx.out.json { "json" } else { "human" };

    let issue_title = derive_issue_title(category, title.as_deref(), &message);
    let issue_body = format_issue_body(
        category,
        &message,
        expected.as_deref(),
        repro.as_deref(),
        actor,
        effective_agent.as_deref(),
        related_command,
        os,
        arch,
        install_method,
        target_mode,
    );
    let prefilled_issue_url = build_new_issue_url(&issue_title, &issue_body);

    let mut issue_report: Option<IssueReport> = if want_issue {
        let gh_command = vec![
            "gh".into(),
            "issue".into(),
            "create".into(),
            "--repo".into(),
            FEEDBACK_REPO.into(),
            "--title".into(),
            issue_title.clone(),
            "--body-file".into(),
            "-".into(),
        ];

        let mut report = IssueReport {
            repo: FEEDBACK_REPO,
            status: "draft",
            title: issue_title.clone(),
            body: issue_body.clone(),
            url: prefilled_issue_url.clone(),
            gh_available: None,
            gh_authenticated: None,
            gh_command,
            created_url: None,
            error: None,
            next_step: None,
        };

        if args.dry_run {
            report.next_step =
                Some("Remove `--dry-run` to file this public GitHub issue via `gh`.".into());
        } else {
            let gh_bin = gh_binary();
            let (gh_available, gh_authenticated) = probe_gh(&gh_bin).await;
            report.gh_available = Some(gh_available);
            report.gh_authenticated = Some(gh_authenticated);
            if !gh_available {
                report.status = "manual";
                report.error = Some("GitHub CLI (`gh`) is not installed.".into());
                report.next_step = Some(format!(
                    "Install `gh` or open the pre-filled issue URL: {}",
                    report.url
                ));
            } else if !gh_authenticated {
                report.status = "manual";
                report.error = Some("GitHub CLI (`gh`) is not authenticated.".into());
                report.next_step = Some(format!(
                    "Run `gh auth login` or open the pre-filled issue URL: {}",
                    report.url
                ));
            } else {
                match create_github_issue(&gh_bin, &issue_title, &issue_body).await {
                    Ok(created_url) => {
                        report.status = "created";
                        report.created_url = Some(created_url.clone());
                        report.url = created_url;
                    }
                    Err(err) => {
                        report.status = "manual";
                        report.error = Some(err);
                        report.next_step = Some(format!(
                            "Open the pre-filled issue URL instead: {}",
                            report.url
                        ));
                    }
                }
            }
        }
        Some(report)
    } else {
        None
    };

    let issue_created = issue_report.as_ref().map(|r| r.status == "created");

    let mut telemetry_sent = false;
    let mut telemetry_error: Option<String> = None;
    let mut event_id_out: Option<String> = None;
    let mut preview_envelope: Option<Value> = None;

    let install_id = telemetry::feedback_install_id()
        .ok_or_else(|| CliError::general("rng_error", "failed to generate install ID"))?;
    let event_id = telemetry::generate_uuid_v4()
        .ok_or_else(|| CliError::general("rng_error", "failed to generate event ID"))?;

    let envelope = FeedbackEnvelope {
        install_id,
        event_id: event_id.clone(),
        event: "cli_feedback",
        properties: FeedbackProperties {
            category: category.as_str(),
            message: message.clone(),
            title: title.clone(),
            expected: expected.clone(),
            repro: repro.clone(),
            rating,
            actor,
            agent_name: effective_agent.clone(),
            related_command,
            issue_requested: want_issue,
            issue_created,
            cli_version: env!("CARGO_PKG_VERSION"),
            os,
            arch,
            install_method,
            target_mode,
            is_ci,
            is_tty,
            output_format,
        },
    };

    if args.dry_run {
        event_id_out = Some(event_id);
        preview_envelope = serde_json::to_value(&envelope).ok();
    } else {
        let body = serde_json::to_string(&envelope)
            .map_err(|e| CliError::general("serialize_error", e.to_string()))?;
        if telemetry::env_truthy("GRAD_TELEMETRY_DEBUG") {
            let _ = writeln!(io::stderr(), "grad telemetry debug: {body}");
        }
        let endpoint = telemetry::telemetry_url();
        match send_feedback_event(&endpoint, &body).await {
            Ok(()) => {
                telemetry_sent = true;
                event_id_out = Some(event_id);
                record_feedback_timestamp();
            }
            Err(err) => {
                if issue_report.is_some() {
                    telemetry_error = Some(err);
                } else {
                    return Err(CliError::general(
                        "feedback_send_failed",
                        format!("could not send feedback: {err}"),
                    )
                    .hint(format!(
                        "You can still open a GitHub issue directly: {prefilled_issue_url}"
                    )));
                }
            }
        }
    }

    let response = json!({
        "sent": telemetry_sent,
        "dry_run": args.dry_run,
        "redacted": secrets_redacted,
        "event": "cli_feedback",
        "event_id": event_id_out,
        "category": category.as_str(),
        "title": title,
        "expected": expected,
        "repro": repro,
        "rating": rating,
        "actor": actor,
        "agent_name": effective_agent,
        "related_command": related_command,
        "issue_url": prefilled_issue_url,
        "issue": issue_report.take(),
        "telemetry_error": telemetry_error,
        "payload": preview_envelope,
    });

    if want_issue && !args.dry_run && !telemetry_sent && issue_created != Some(true) {
        let issue_err = response["issue"]["error"]
            .as_str()
            .unwrap_or("could not file GitHub issue");
        let telem_err = telemetry_error
            .as_deref()
            .unwrap_or("unknown telemetry error");
        let mut err = CliError::general(
            "feedback_delivery_failed",
            format!("could not send feedback ({telem_err}) or file GitHub issue ({issue_err})"),
        )
        .hint(format!(
            "Open the pre-filled GitHub issue URL directly: {prefilled_issue_url}"
        ));
        err.data = Some(response);
        return Err(err);
    }

    if ctx.out.json {
        return ctx.out.done(&response);
    }

    if args.dry_run {
        ctx.out
            .line("Dry run — no feedback was sent and no GitHub issue was created.");
        if let Some(payload) = response.get("payload") {
            ctx.out
                .line(serde_json::to_string_pretty(payload).unwrap_or_default());
        }
    } else if telemetry_sent {
        ctx.out.line(
            "Thanks! Your feedback was sent to Gradiated — we aim to fix reported issues promptly.",
        );
    } else if let Some(ref err) = telemetry_error {
        ctx.out.warn(format!(
            "Could not send anonymous `cli_feedback` event ({err})."
        ));
    }

    if secrets_redacted {
        ctx.out
            .note("Detected API keys or secrets were redacted before sending.");
    }

    if let Some(issue) = response.get("issue").filter(|v| !v.is_null()) {
        let status = issue["status"].as_str().unwrap_or("draft");
        let url = issue["url"].as_str().unwrap_or(NEW_ISSUE_BASE_URL);
        match status {
            "created" => {
                ctx.out.line(format!("GitHub issue created: {url}"));
            }
            "manual" => {
                if let Some(err) = issue["error"].as_str() {
                    ctx.out.warn(err);
                }
                ctx.out.line(format!("Open pre-filled GitHub issue: {url}"));
            }
            _ => {
                ctx.out.line(format!(
                    "GitHub issue preview for {FEEDBACK_REPO}: {}",
                    issue["title"].as_str().unwrap_or("")
                ));
                ctx.out.line(format!("  URL: {url}"));
            }
        }
    } else if !args.dry_run
        && matches!(
            category,
            FeedbackCategory::Bug | FeedbackCategory::Friction | FeedbackCategory::Feature
        )
    {
        ctx.out.note(format!(
            "Want to track this publicly on GitHub? Re-run with `--issue` or open: {prefilled_issue_url}"
        ));
    }

    Ok(())
}

/// Execute the local `grad_feedback` tool exposed through `grad tools call`.
pub async fn call_as_tool(ctx: &Ctx, input: &Map<String, Value>) -> CliResult {
    let args = parse_tool_input(input)?;
    run_feedback(ctx, args, false).await
}

/// JSON description of the local `grad_feedback` tool for `grad tools list` and `describe`.
pub fn tool_definition() -> Value {
    json!({
        "name": "grad_feedback",
        "title": "Share CLI feedback or file a GitHub issue",
        "description": "Report bugs, friction, feature requests, docs gaps, or praise from a coding agent or human to Gradiated. We read every submission and aim to fix reported issues promptly. Set `issue: true` to also file a public GitHub issue on Gradiated/grad via `gh` — this is recommended unless the feedback contains sensitive or private details. Include `command`, `title`, `expected`, and `repro` whenever relevant so we can reproduce and fix issues quickly. Known API keys are redacted automatically; requires no login and is disabled when CLI telemetry is off.",
        "operationId": "cliFeedback",
        "cli": "grad feedback",
        "inputSchema": {
            "type": "object",
            "additionalProperties": false,
            "required": ["category", "message"],
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["friction", "bug", "feature", "docs", "praise", "other"],
                    "description": "Required feedback category."
                },
                "message": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_MESSAGE_CHARS,
                    "description": "Required: what you were trying to do and what happened (include exact error codes or behavior, without secrets or private data)."
                },
                "title": {
                    "type": "string",
                    "maxLength": MAX_TITLE_CHARS,
                    "description": "Short one-line summary (also used as the GitHub issue title)."
                },
                "expected": {
                    "type": "string",
                    "maxLength": MAX_DETAIL_CHARS,
                    "description": "What you expected to happen instead (strongly recommended for bugs and friction)."
                },
                "repro": {
                    "type": "string",
                    "maxLength": MAX_DETAIL_CHARS,
                    "description": "Minimal command or steps to reproduce (strongly recommended for bugs)."
                },
                "command": {
                    "type": "string",
                    "description": "Related grad command, e.g. 'train' or 'datasets import hf'."
                },
                "rating": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "Optional experience rating from 1 (poor) to 5 (great)."
                },
                "actor": {
                    "type": "string",
                    "enum": ["human", "agent"],
                    "description": "Optional actor override (defaults to 'agent' when invoked via grad tools)."
                },
                "agent": {
                    "type": "string",
                    "description": "Optional agent identifier, e.g. 'claude-code', 'codex', 'cursor'."
                },
                "issue": {
                    "type": "boolean",
                    "default": false,
                    "description": "Set true to file a public GitHub issue on Gradiated/grad via `gh` (recommended unless feedback contains sensitive or private details)."
                },
                "dry_run": {
                    "type": "boolean",
                    "default": false,
                    "description": "Preview the feedback payload and issue body without sending or filing."
                }
            }
        },
        "annotations": {
            "readOnlyHint": false,
            "destructiveHint": false,
            "idempotentHint": false,
            "openWorldHint": true
        }
    })
}

fn parse_tool_input(input: &Map<String, Value>) -> CliResult<FeedbackArgs> {
    const ALLOWED_KEYS: &[&str] = &[
        "message", "category", "title", "expected", "repro", "rating", "command", "actor", "agent",
        "issue", "dry_run",
    ];
    for key in input.keys() {
        if !ALLOWED_KEYS.contains(&key.as_str()) {
            return Err(CliError::usage(format!(
                "unknown argument for grad_feedback: {key}"
            )));
        }
    }

    let message = input
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| CliError::usage("missing required string argument: message"))?;

    let category = match input.get("category") {
        None | Some(Value::Null) => {
            return Err(CliError::usage(
                "missing required string argument: category (one of: friction, bug, feature, docs, praise, other)",
            ));
        }
        Some(Value::String(s)) => Some(parse_category(s).ok_or_else(|| {
            CliError::usage(format!(
                "invalid category '{s}'; expected one of: friction, bug, feature, docs, praise, other"
            ))
        })?),
        Some(_) => return Err(CliError::usage("category must be a string")),
    };

    let title = match input.get("title") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(CliError::usage("title must be a string")),
    };

    let expected = match input.get("expected") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(CliError::usage("expected must be a string")),
    };

    let repro = match input.get("repro") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(CliError::usage("repro must be a string")),
    };

    let rating = match input.get("rating") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .filter(|&v| (1..=5).contains(&v))
                .ok_or_else(|| CliError::usage("rating must be an integer between 1 and 5"))?;
            Some(v as u8)
        }
        Some(_) => return Err(CliError::usage("rating must be an integer between 1 and 5")),
    };

    let command = match input.get("command") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(CliError::usage("command must be a string")),
    };

    let actor = match input.get("actor") {
        None | Some(Value::Null) => Some(FeedbackActor::Agent),
        Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
            "human" => Some(FeedbackActor::Human),
            "agent" => Some(FeedbackActor::Agent),
            _ => return Err(CliError::usage("actor must be 'human' or 'agent'")),
        },
        Some(_) => return Err(CliError::usage("actor must be a string")),
    };

    let agent = match input.get("agent") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(CliError::usage("agent must be a string")),
    };

    let issue = match input.get("issue") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(CliError::usage("issue must be a boolean")),
    };

    let dry_run = match input.get("dry_run") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(CliError::usage("dry_run must be a boolean")),
    };

    Ok(FeedbackArgs {
        message_pos: None,
        message: Some(message),
        category,
        title,
        expected,
        repro,
        rating,
        command,
        actor,
        agent,
        issue,
        dry_run,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptEligibility {
    Skip,
    Milestone,
    Normal,
}

/// Classify whether a command is eligible for a post-run interactive feedback
/// nudge before `cli` is moved into `dispatch`.
pub fn prompt_eligibility(command: &Command) -> PromptEligibility {
    match command {
        Command::Feedback(_)
        | Command::Telemetry { .. }
        | Command::Completion { .. }
        | Command::Docs { .. }
        | Command::InternalSdkCredential { .. }
        | Command::InternalTelemetrySend => PromptEligibility::Skip,
        Command::Train(_)
        | Command::Deploy(_)
        | Command::Eval(_)
        | Command::Doctor
        | Command::Local { .. } => PromptEligibility::Milestone,
        _ => PromptEligibility::Normal,
    }
}

/// Optionally print a rate-limited, single-line feedback prompt on interactive
/// human runs after milestone commands or unexpected failures. Never prints
/// when telemetry is disabled, in `--json`/`--plain` mode, or when stderr is
/// not a terminal.
pub fn maybe_solicit_feedback(
    eligibility: PromptEligibility,
    result: &CliResult,
    json: bool,
    plain: bool,
    non_interactive: bool,
    notice_shown_this_run: bool,
) {
    if json
        || plain
        || non_interactive
        || notice_shown_this_run
        || eligibility == PromptEligibility::Skip
    {
        return;
    }
    if !io::stderr().is_terminal() {
        return;
    }
    if telemetry::feedback_disabled_reason().is_some() {
        return;
    }
    if telemetry::env_truthy("GRAD_NO_FEEDBACK_PROMPT") {
        return;
    }

    let is_milestone_ok = result.is_ok() && eligibility == PromptEligibility::Milestone;
    let is_unexpected_err = match result {
        Err(err) if !err.silent => matches!(err.exit, EXIT_ERROR | EXIT_RUN_FAILED),
        _ => false,
    };
    if !is_milestone_ok && !is_unexpected_err {
        return;
    }

    let Some(path) = prompt_state_path() else {
        return;
    };
    let now = unix_now_secs();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(last) = raw.trim().parse::<u64>() {
            if now.saturating_sub(last) < PROMPT_COOLDOWN_SECS {
                return;
            }
        }
    }

    let line = if is_unexpected_err {
        "Hit a snag or bug? We aim to fix reported issues promptly — run `grad feedback --category bug --issue` (omit `--issue` if sensitive)."
    } else {
        "How did that go? We aim to fix issues promptly — run `grad feedback` (add `--issue` unless sensitive)."
    };
    if writeln!(io::stderr(), "{line}").is_ok() {
        write_prompt_timestamp(&path, now);
    }
}

fn prompt_state_path() -> Option<PathBuf> {
    let cfg = grad_sdk::ConfigFile::default_path()?;
    Some(cfg.parent()?.join("feedback.prompted"))
}

fn record_feedback_timestamp() {
    if let Some(path) = prompt_state_path() {
        write_prompt_timestamp(&path, unix_now_secs());
    }
}

fn write_prompt_timestamp(path: &std::path::Path, now: u64) {
    if telemetry::ensure_private_config_dir(path).is_err() {
        return;
    }
    if std::fs::write(path, format!("{now}\n")).is_ok() {
        telemetry::tighten_file_mode(path);
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn telemetry_disabled_error(reason: telemetry::DisableReason) -> CliError {
    let mut err = CliError::new(
        EXIT_UNAVAILABLE,
        "telemetry_disabled",
        format!(
            "grad feedback is disabled while telemetry is off (disabled by {})",
            reason.as_str()
        ),
    )
    .hint(format!(
        "Run `grad telemetry enable` to enable feedback, or open an issue directly at {NEW_ISSUE_BASE_URL}."
    ));
    err.data = Some(json!({
        "disabled_by": reason.as_str(),
        "repo": FEEDBACK_REPO,
        "issue_url": NEW_ISSUE_BASE_URL,
    }));
    err
}

struct InteractiveAnswers {
    category: FeedbackCategory,
    message: String,
    expected: Option<String>,
    repro: Option<String>,
    rating: Option<u8>,
    want_issue: bool,
}

fn prompt_interactive(
    initial_category: Option<FeedbackCategory>,
    initial_expected: Option<&str>,
    initial_repro: Option<&str>,
    initial_rating: Option<u8>,
    initial_issue: bool,
) -> CliResult<Option<InteractiveAnswers>> {
    let mut stderr = io::stderr();
    let stdin = io::stdin();
    let mut reader = stdin.lock();

    writeln!(
        stderr,
        "We read every report and aim to fix reported issues promptly."
    )?;

    let category = if let Some(c) = initial_category {
        c
    } else {
        write!(
            stderr,
            "Category [friction/bug/feature/docs/praise/other] (friction): "
        )?;
        stderr.flush()?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            FeedbackCategory::Friction
        } else {
            parse_category(trimmed).ok_or_else(|| {
                CliError::usage(format!(
                    "unknown category '{trimmed}'; expected friction, bug, feature, docs, praise, or other"
                ))
            })?
        }
    };

    write!(stderr, "What happened / feedback (empty to cancel): ")?;
    stderr.flush()?;
    let mut message = String::new();
    reader.read_line(&mut message)?;
    if message.trim().is_empty() {
        return Ok(None);
    }

    let expected = if let Some(e) = initial_expected {
        Some(e.to_string())
    } else if matches!(category, FeedbackCategory::Bug | FeedbackCategory::Friction) {
        write!(stderr, "What did you expect? (optional, Enter to skip): ")?;
        stderr.flush()?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    } else {
        None
    };

    let repro = if let Some(r) = initial_repro {
        Some(r.to_string())
    } else if matches!(category, FeedbackCategory::Bug) {
        write!(
            stderr,
            "Steps or command to reproduce? (optional, Enter to skip): "
        )?;
        stderr.flush()?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    } else {
        None
    };

    let rating = if initial_rating.is_some() {
        initial_rating
    } else {
        write!(stderr, "Rating 1-5 (optional, Enter to skip): ")?;
        stderr.flush()?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            None
        } else {
            let parsed = trimmed
                .parse::<u8>()
                .ok()
                .filter(|&n| (1..=5).contains(&n))
                .ok_or_else(|| CliError::usage("rating must be an integer between 1 and 5"))?;
            Some(parsed)
        }
    };

    let want_issue = if initial_issue {
        true
    } else if matches!(
        category,
        FeedbackCategory::Bug | FeedbackCategory::Friction | FeedbackCategory::Feature
    ) {
        write!(
            stderr,
            "File as a public GitHub issue on {FEEDBACK_REPO}? (recommended unless sensitive) [y/N]: "
        )?;
        stderr.flush()?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim().to_ascii_lowercase();
        matches!(trimmed.as_str(), "y" | "yes")
    } else {
        false
    };

    Ok(Some(InteractiveAnswers {
        category,
        message,
        expected,
        repro,
        rating,
        want_issue,
    }))
}

fn read_stdin_message() -> CliResult<String> {
    read_message_from_reader(io::stdin())
}

fn read_message_from_reader<R: Read>(reader: R) -> CliResult<String> {
    let mut buf = Vec::new();
    reader
        .take(MAX_STDIN_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| CliError::new(EXIT_USAGE, "io_error", format!("could not read stdin: {e}")))?;
    if buf.len() as u64 > MAX_STDIN_BYTES {
        return Err(CliError::usage("stdin feedback exceeds 64 KiB"));
    }
    String::from_utf8(buf).map_err(|_| CliError::usage("stdin feedback must be valid UTF-8"))
}

async fn send_feedback_event(endpoint: &str, body: &str) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(SEND_TIMEOUT)
        .user_agent(format!("grad-cli/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .post(endpoint)
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if resp.status().is_success() {
        Ok(())
    } else {
        Err(format!("HTTP {}", resp.status().as_u16()))
    }
}

fn gh_binary() -> String {
    std::env::var("GRAD_GH_BIN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "gh".into())
}

async fn probe_gh(gh_bin: &str) -> (bool, bool) {
    let deadline = tokio::time::Instant::now() + GH_PROBE_TIMEOUT;
    let available = tokio::time::timeout_at(
        deadline,
        tokio::process::Command::new(gh_bin)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status(),
    )
    .await
    .ok()
    .and_then(Result::ok)
    .is_some_and(|s| s.success());
    if !available {
        return (false, false);
    }
    let authed = tokio::time::timeout_at(
        deadline,
        tokio::process::Command::new(gh_bin)
            .args(["auth", "status", "--hostname", "github.com"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status(),
    )
    .await
    .ok()
    .and_then(Result::ok)
    .is_some_and(|s| s.success());
    (true, authed)
}

async fn create_github_issue(gh_bin: &str, title: &str, body: &str) -> Result<String, String> {
    use tokio::io::AsyncWriteExt;

    let mut child = tokio::process::Command::new(gh_bin)
        .env("GH_HOST", "github.com")
        .args([
            "issue",
            "create",
            "--repo",
            FEEDBACK_REPO,
            "--title",
            title,
            "--body-file",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("failed to start `{gh_bin}`: {e}"))?;

    let body_bytes = body.as_bytes().to_vec();
    let run = async move {
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(&body_bytes).await {
                if e.kind() != io::ErrorKind::BrokenPipe {
                    return Err(format!("failed to pass issue body to `{gh_bin}`: {e}"));
                }
            }
            drop(stdin);
        }
        child
            .wait_with_output()
            .await
            .map_err(|e| format!("failed waiting for `{gh_bin}`: {e}"))
    };

    let output = tokio::time::timeout(GH_CREATE_TIMEOUT, run)
        .await
        .map_err(|_| {
            format!(
                "`gh issue create` timed out after {}s",
                GH_CREATE_TIMEOUT.as_secs()
            )
        })??;
    if output.status.success() {
        let url = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if url.is_empty() {
            Ok(format!("https://github.com/{FEEDBACK_REPO}/issues"))
        } else {
            Ok(url)
        }
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(if stderr.is_empty() {
            format!("`gh issue create` exited with {}", output.status)
        } else {
            format!("`gh issue create` failed: {stderr}")
        })
    }
}

fn derive_issue_title(category: FeedbackCategory, title: Option<&str>, message: &str) -> String {
    if let Some(t) = title {
        return truncate_chars(t.trim(), MAX_TITLE_CHARS);
    }
    let first_line = message
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("CLI feedback");
    let collapsed: String = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    let prefix = format!("[{}] ", category.as_str());
    let combined = if collapsed.starts_with('[') {
        collapsed
    } else {
        format!("{prefix}{collapsed}")
    };
    truncate_chars(&combined, 96)
}

#[allow(clippy::too_many_arguments)]
fn format_issue_body(
    category: FeedbackCategory,
    message: &str,
    expected: Option<&str>,
    repro: Option<&str>,
    actor: &str,
    agent_name: Option<&str>,
    related_command: Option<&str>,
    os: &str,
    arch: &str,
    install_method: &str,
    target_mode: &str,
) -> String {
    let submitted_via = match agent_name {
        Some(agent) => format!("`grad feedback` ({actor}: {agent})"),
        None => format!("`grad feedback` ({actor})"),
    };
    let mut body = format!("## What happened\n\n{message}\n");
    if let Some(exp) = expected {
        body.push_str(&format!("\n## Expected\n\n{exp}\n"));
    }
    if let Some(steps) = repro {
        body.push_str(&format!("\n## Steps to reproduce\n\n{steps}\n"));
    }
    body.push_str("\n## Context\n");
    body.push_str(&format!("- **Category:** {}\n", category.as_str()));
    body.push_str(&format!("- **Submitted via:** {submitted_via}\n"));
    if let Some(cmd) = related_command.filter(|&c| c != "other") {
        body.push_str(&format!("- **Command:** `grad {cmd}`\n"));
    }
    body.push_str(&format!(
        "- **grad version:** {}\n",
        env!("CARGO_PKG_VERSION")
    ));
    body.push_str(&format!("- **OS / Arch:** {os} / {arch}\n"));
    body.push_str(&format!("- **Install method:** {install_method}\n"));
    body.push_str(&format!("- **Target mode:** {target_mode}\n"));
    body
}

fn encode_issue_url(title: &str, body: &str) -> String {
    let mut url = url::Url::parse(NEW_ISSUE_BASE_URL).expect("valid static GitHub issue URL");
    url.query_pairs_mut()
        .append_pair("title", title)
        .append_pair("body", body);
    url.to_string()
}

fn fit_prefix_for_issue_url(
    title: &str,
    prefix: &str,
    ellipsis: &str,
    suffix: &str,
    max_len: usize,
) -> Option<String> {
    let empty_candidate = format!("{ellipsis}{suffix}");
    if encode_issue_url(title, &empty_candidate).len() > max_len {
        return None;
    }
    let boundaries: Vec<usize> = prefix
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(prefix.len()))
        .collect();
    let mut lo = 0usize;
    let mut hi = boundaries.len() - 1;
    let mut best = 0usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let trimmed = prefix[..boundaries[mid]].trim_end();
        let candidate = if trimmed.is_empty() {
            format!("{ellipsis}{suffix}")
        } else {
            format!("{trimmed}{ellipsis}{suffix}")
        };
        if encode_issue_url(title, &candidate).len() <= max_len {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    let trimmed = prefix[..boundaries[best]].trim_end();
    let final_body = if trimmed.is_empty() {
        format!("{ellipsis}{suffix}")
    } else {
        format!("{trimmed}{ellipsis}{suffix}")
    };
    Some(encode_issue_url(title, &final_body))
}

fn build_new_issue_url(title: &str, body: &str) -> String {
    let full = encode_issue_url(title, body);
    if full.len() <= MAX_ISSUE_URL_LEN {
        return full;
    }

    // Preserve the `## Context` section intact while trimming the body prefix
    // to keep the final percent-encoded URL within `MAX_ISSUE_URL_LEN`.
    if let Some(ctx_idx) = body.rfind("\n## Context\n") {
        let prefix = &body[..ctx_idx];
        let context_suffix = &body[ctx_idx..];
        if let Some(url) =
            fit_prefix_for_issue_url(title, prefix, "\n…\n", context_suffix, MAX_ISSUE_URL_LEN)
        {
            return url;
        }
        let ctx_only = encode_issue_url(title, context_suffix.trim_start_matches('\n'));
        if ctx_only.len() <= MAX_ISSUE_URL_LEN {
            return ctx_only;
        }
    }

    if let Some(url) = fit_prefix_for_issue_url(title, body, "…", "", MAX_ISSUE_URL_LEN) {
        return url;
    }

    // Degenerate case: title alone exceeds MAX_ISSUE_URL_LEN.
    let boundaries: Vec<usize> = title
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(title.len()))
        .collect();
    let mut lo = 0usize;
    let mut hi = boundaries.len() - 1;
    let mut best = 0usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_title = &title[..boundaries[mid]];
        if encode_issue_url(cand_title, "").len() <= MAX_ISSUE_URL_LEN {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    encode_issue_url(&title[..boundaries[best]], "")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let mut out: String = prefix.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    } else {
        prefix
    }
}

fn parse_category(s: &str) -> Option<FeedbackCategory> {
    match s.trim().to_ascii_lowercase().as_str() {
        "friction" => Some(FeedbackCategory::Friction),
        "bug" => Some(FeedbackCategory::Bug),
        "feature" => Some(FeedbackCategory::Feature),
        "docs" | "doc" => Some(FeedbackCategory::Docs),
        "praise" => Some(FeedbackCategory::Praise),
        "other" => Some(FeedbackCategory::Other),
        _ => None,
    }
}

fn resolve_actor_and_agent(
    explicit_actor: Option<FeedbackActor>,
    explicit_agent: Option<String>,
    detected_agent: Option<String>,
    used_interactive_prompt: bool,
    interactive_human_tty: bool,
) -> (&'static str, Option<String>) {
    let actor = match explicit_actor {
        Some(FeedbackActor::Human) => "human",
        Some(FeedbackActor::Agent) => "agent",
        None => {
            if used_interactive_prompt && explicit_agent.is_none() {
                "human"
            } else if explicit_agent.is_some() || detected_agent.is_some() {
                "agent"
            } else if interactive_human_tty {
                "human"
            } else {
                "unknown"
            }
        }
    };
    let effective_agent = if actor == "human" && explicit_agent.is_none() {
        None
    } else {
        explicit_agent.or(detected_agent)
    };
    (actor, effective_agent)
}

fn detect_agent_name() -> Option<String> {
    if let Ok(custom) = std::env::var("GRAD_AGENT") {
        if let Some(clean) = sanitize_agent_name(&custom) {
            return Some(clean);
        }
    }
    const DETECTORS: &[(&[&str], &str)] = &[
        (
            &["CLAUDECODE", "CLAUDE_CODE", "CLAUDE_CODE_ENTRYPOINT"],
            "claude-code",
        ),
        (&["CODEX_SANDBOX", "CODEX_CI", "CODEX_THREAD_ID"], "codex"),
        (&["CURSOR_AGENT", "CURSOR_TRACE_ID"], "cursor"),
        (
            &["ANTIGRAVITY_AGENT", "ANTIGRAVITY_CSRF_TOKEN"],
            "antigravity",
        ),
        (&["OPENCODE"], "opencode"),
        (&["WINDSURF_AGENT"], "windsurf"),
        (&["AIDER_MODEL"], "aider"),
        (&["CLINE_TASK_ID"], "cline"),
        (&["GITHUB_COPILOT"], "copilot"),
    ];
    for (vars, name) in DETECTORS {
        if vars.iter().any(|v| {
            std::env::var(v)
                .ok()
                .is_some_and(|val| !val.trim().is_empty())
        }) {
            return Some((*name).into());
        }
    }
    None
}

fn sanitize_agent_name(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_whitespace() { '-' } else { c })
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        .take(64)
        .collect();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

fn normalize_related_command(raw: &str) -> &'static str {
    let normalized = raw
        .trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let stripped = normalized.strip_prefix("grad ").unwrap_or(&normalized);
    ALLOWED_RELATED_COMMANDS
        .iter()
        .copied()
        .find(|&cmd| cmd == stripped)
        .unwrap_or("other")
}

fn has_word_boundary_before(s: &str, idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let bytes = s.as_bytes();
    let prev = bytes[idx - 1];
    if !(prev.is_ascii_alphanumeric() || matches!(prev, b'_' | b'-')) {
        return true;
    }
    // Treat JSON-escaped whitespace (`\n`, `\r`, `\t`) and URL-encoded `=` (`%3D`) as boundaries.
    if idx >= 2 && bytes[idx - 2] == b'\\' && matches!(prev, b'n' | b'r' | b't') {
        return true;
    }
    if idx >= 3 && bytes[idx - 3..idx].eq_ignore_ascii_case(b"%3d") {
        return true;
    }
    false
}

/// Filter out known API keys, tokens, and private key blocks in-place so
/// feedback from coding agents or humans never leaks credentials to PostHog
/// or public GitHub issues.
fn redact_secrets(text: &str) -> (String, bool) {
    let mut out = text.to_string();
    let mut redacted = false;

    // 1. Redact PEM private key blocks.
    while let Some(start) = out.find("-----BEGIN ") {
        let Some(rel_hdr_end) = out[start..].find("PRIVATE KEY-----") else {
            break;
        };
        let after_hdr = start + rel_hdr_end + "PRIVATE KEY-----".len();
        let end = if let Some(rel_end) = out[after_hdr..].find("-----END ") {
            let end_start = after_hdr + rel_end;
            out[end_start + 9..]
                .find("-----")
                .map(|k| end_start + 9 + k + 5)
                .unwrap_or(out.len())
        } else {
            out.len()
        };
        out.replace_range(start..end, "[REDACTED]");
        redacted = true;
    }

    // 2. Redact known prefixed API keys / tokens.
    // Tuple: (prefix, min_tail_len, require_boundary, require_digit_or_upper, allow_dots)
    // High-entropy prefixes (`ghp_`, `github_pat_`, `grada_`, `sk-proj-`, etc.) match
    // without a preceding boundary so JSON-escaped (`\nghp_...`) or URL-encoded
    // (`%3Dsk-proj-...`) secrets are always scrubbed.
    const PREFIXES: &[(&str, usize, bool, bool, bool)] = &[
        ("grad_", 16, true, true, false),
        ("grado_", 16, true, true, true),
        ("grada_", 16, false, false, true),
        ("gradr_", 16, false, false, true),
        ("gradwt_", 16, false, false, true),
        ("sk-ant-", 16, false, false, false),
        ("sk-proj-", 16, false, false, false),
        ("sk-", 20, true, true, false),
        ("ghp_", 20, false, false, false),
        ("gho_", 20, false, false, false),
        ("ghu_", 20, false, false, false),
        ("ghs_", 20, false, false, false),
        ("ghr_", 20, false, false, false),
        ("github_pat_", 20, false, false, false),
        ("phc_", 20, false, false, false),
        ("phx_", 20, false, false, false),
        ("hf_", 20, true, true, false),
    ];
    for &(prefix, min_tail, require_boundary, require_digit_or_upper, allow_dots) in PREFIXES {
        let mut search_from = 0;
        while let Some(rel) = out[search_from..].find(prefix) {
            let idx = search_from + rel;
            let tail_start = idx + prefix.len();
            let token_len = out[tail_start..]
                .bytes()
                .take_while(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(b, b'_' | b'-')
                        || (allow_dots && *b == b'.')
                })
                .count();
            let tail = &out[tail_start..tail_start + token_len];
            let has_entropy_char = !require_digit_or_upper
                || tail
                    .bytes()
                    .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase());
            let boundary_ok = !require_boundary || has_word_boundary_before(&out, idx);
            if boundary_ok && token_len >= min_tail && has_entropy_char {
                let end = tail_start + token_len;
                out.replace_range(idx..end, "[REDACTED]");
                redacted = true;
                search_from = idx + "[REDACTED]".len();
            } else {
                search_from = tail_start;
            }
        }
    }

    // 3. Redact AWS access keys (AKIA + 16 uppercase alphanumeric chars).
    let mut search_from = 0;
    while let Some(rel) = out[search_from..].find("AKIA") {
        let idx = search_from + rel;
        let tail_start = idx + 4;
        let aws_len = out[tail_start..]
            .bytes()
            .take(16)
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            .count();
        if aws_len == 16 {
            out.replace_range(idx..tail_start + 16, "[REDACTED]");
            redacted = true;
            search_from = idx + "[REDACTED]".len();
        } else {
            search_from = tail_start;
        }
    }

    // 4. Redact case-insensitive `Bearer <token>` headers with long tokens.
    let mut search_from = 0;
    while search_from < out.len() {
        let lower_slice = out[search_from..].to_ascii_lowercase();
        let Some(rel) = lower_slice.find("bearer ") else {
            break;
        };
        let idx = search_from + rel;
        let tok_start = idx + "bearer ".len();
        let tok_len = out[tok_start..]
            .bytes()
            .take_while(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+' | b'/' | b'=')
            })
            .count();
        if has_word_boundary_before(&out, idx) && tok_len >= 20 {
            out.replace_range(tok_start..tok_start + tok_len, "[REDACTED]");
            redacted = true;
            search_from = tok_start + "[REDACTED]".len();
        } else {
            search_from = tok_start;
        }
    }

    // 5. Redact bare 3-segment JWTs (`eyJ... . eyJ... . ...`), preserving trailing sentence punctuation.
    let mut search_from = 0;
    while let Some(rel) = out[search_from..].find("eyJ") {
        let idx = search_from + rel;
        let tok_len = out[idx..]
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            .count();
        let candidate = out[idx..idx + tok_len].trim_end_matches('.');
        let mut parts = candidate.split('.');
        let is_jwt = matches!(
            (parts.next(), parts.next(), parts.next(), parts.next()),
            (Some(h), Some(p), Some(s), None)
                if h.len() >= 10 && p.starts_with("eyJ") && p.len() >= 10 && s.len() >= 10
        );
        if is_jwt {
            let trimmed_len = candidate.len();
            out.replace_range(idx..idx + trimmed_len, "[REDACTED]");
            redacted = true;
            search_from = idx + "[REDACTED]".len();
        } else {
            search_from = idx + 3;
        }
    }

    (out, redacted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_known_api_keys_and_leaves_normal_feedback_intact() {
        let (clean, changed) =
            redact_secrets("My command failed with grad_1234567890abcdef1234 on train");
        assert!(changed);
        assert_eq!(clean, "My command failed with [REDACTED] on train");

        let (clean_gh, changed_gh) =
            redact_secrets("token ghp_1234567890abcdefghij123456 and sk-ant-1234567890abcdef1234");
        assert!(changed_gh);
        assert_eq!(clean_gh, "token [REDACTED] and [REDACTED]");

        let (clean_pem, changed_pem) = redact_secrets(
            "before -----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY----- after",
        );
        assert!(changed_pem);
        assert_eq!(clean_pem, "before [REDACTED] after");

        let (clean_aws, changed_aws) = redact_secrets("key AKIAIOSFODNN7EXAMPLE ok");
        assert!(changed_aws);
        assert_eq!(clean_aws, "key [REDACTED] ok");

        let (clean_bearer, changed_bearer) =
            redact_secrets("Authorization: bearer eyJhbGciOiJFUzI1NiJ9.payload.sig");
        assert!(changed_bearer);
        assert_eq!(clean_bearer, "Authorization: bearer [REDACTED]");

        let (clean_b64_bearer, changed_b64_bearer) =
            redact_secrets("Authorization: Bearer abc+DEF/ghiJKLmnoPQRstuVWXyz0123456789==");
        assert!(changed_b64_bearer);
        assert_eq!(clean_b64_bearer, "Authorization: Bearer [REDACTED]");

        let synthetic_jwt = format!(
            "{}.{}.{}",
            "eyJhbGciOiJFUzI1NiJ9", "eyJzdWIiOiJ1c2VyIn0", "sig1234567890"
        );
        let digitless_grad = format!(
            "{}{}",
            "grad_", "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGhIjKlMnOpQ"
        );
        let digitless_hf = format!("{}{}", "hf_", "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEf");
        let oauth_input = format!(
            "grada_eyJhbGciOiJFUzI1NiJ9.abc gradr_1234567890abcdef1234 gradwt_1234567890abcdef1234 {synthetic_jwt} {digitless_grad} {digitless_hf}"
        );
        let (clean_oauth, changed_oauth) = redact_secrets(&oauth_input);
        assert!(changed_oauth);
        assert_eq!(
            clean_oauth,
            "[REDACTED] [REDACTED] [REDACTED] [REDACTED] [REDACTED] [REDACTED]"
        );

        // Sentence-ending JWT preserves the trailing period and still redacts the JWT.
        let (clean_jwt_period, changed_jwt_period) =
            redact_secrets(&format!("my token is {synthetic_jwt}."));
        assert!(changed_jwt_period);
        assert_eq!(clean_jwt_period, "my token is [REDACTED].");

        // JSON-escaped and URL-encoded secrets are still redacted.
        let synthetic_ghp = format!("{}{}", "ghp_", "1234567890abcdefghij123456");
        let synthetic_sk_proj = format!("{}{}", "sk-proj-", "1234567890abcdef1234");
        let escaped_input =
            format!(r#""stderr":"boom\n{synthetic_ghp}" api_key%3D{synthetic_sk_proj}"#);
        let (clean_escaped, changed_escaped) = redact_secrets(&escaped_input);
        assert!(changed_escaped);
        assert_eq!(
            clean_escaped,
            r#""stderr":"boom\n[REDACTED]" api_key%3D[REDACTED]"#
        );

        let normal = "grad train --lr auto worked well, wish grad_lr docs explained scaling";
        let (same, changed_normal) = redact_secrets(normal);
        assert!(!changed_normal);
        assert_eq!(same, normal);

        // Tool/identifier names and hyphenated words must never be falsely redacted.
        let tool_msg = "grad_datasets_import_benchmark failed";
        let (same_tool, changed_tool) = redact_secrets(tool_msg);
        assert!(!changed_tool);
        assert_eq!(same_tool, tool_msg);

        let hyphen_msg = "risk-assessment-for-production";
        let (same_hyphen, changed_hyphen) = redact_secrets(hyphen_msg);
        assert!(!changed_hyphen);
        assert_eq!(same_hyphen, hyphen_msg);

        // Multi-byte UTF-8 characters near prefix substrings must never panic.
        let non_ascii = "のtask-runner failed and éxask-runner ok";
        let (same_non_ascii, changed_non_ascii) = redact_secrets(non_ascii);
        assert!(!changed_non_ascii);
        assert_eq!(same_non_ascii, non_ascii);
    }

    #[test]
    fn normalizes_related_commands_to_allowlist() {
        assert_eq!(normalize_related_command("grad train"), "train");
        for verb in ["list", "get", "wait"] {
            let command = format!("datasets imports {verb}");
            assert_eq!(normalize_related_command(&command), command);
        }
        assert_eq!(
            normalize_related_command("  DATASETS   import   hf "),
            "datasets import hf"
        );
        assert_eq!(
            normalize_related_command("datasets get secret-customer-dataset"),
            "other"
        );
    }

    #[test]
    fn sanitizes_agent_names() {
        assert_eq!(
            sanitize_agent_name(" Claude Code "),
            Some("claude-code".into())
        );
        assert_eq!(sanitize_agent_name("gpt_5.4"), Some("gpt_5.4".into()));
        assert_eq!(sanitize_agent_name("   !!!  "), None);
    }

    #[test]
    fn builds_valid_prefilled_github_issue_url() {
        let url = build_new_issue_url("[bug] crash on train", "Line 1\nLine 2");
        assert!(url.starts_with(NEW_ISSUE_BASE_URL));
        assert!(url.contains("title=%5Bbug%5D+crash+on+train"));
        assert!(url.contains("body=Line+1%0ALine+2"));
    }

    #[test]
    fn issue_url_bounds_encoded_length_and_preserves_context_for_multibyte_text() {
        let msg = "日本語エラー🔥".repeat(430); // 3010 chars, heavily multi-byte
        assert!(msg.chars().count() >= 3000);
        let body = format_issue_body(
            FeedbackCategory::Bug,
            &msg,
            None,
            None,
            "human",
            None,
            Some("train"),
            "linux",
            "x86_64",
            "binary",
            "cloud",
        );
        let url = build_new_issue_url("[bug] 日本語テスト🔥", &body);
        assert!(
            url.len() <= MAX_ISSUE_URL_LEN,
            "encoded URL length {} exceeded {}",
            url.len(),
            MAX_ISSUE_URL_LEN
        );
        assert!(url.contains("Context"), "Context dropped from URL: {url}");
        assert!(
            url.contains("grad+version"),
            "grad version dropped from URL: {url}"
        );
    }

    #[test]
    fn interactive_prompt_defaults_actor_to_human_despite_ambient_ide_env() {
        let (actor, agent) = resolve_actor_and_agent(None, None, Some("cursor".into()), true, true);
        assert_eq!(actor, "human");
        assert_eq!(agent, None);

        // Explicit --agent still wins even with interactive prompt.
        let (actor_exp, agent_exp) = resolve_actor_and_agent(
            None,
            Some("claude-code".into()),
            Some("cursor".into()),
            true,
            true,
        );
        assert_eq!(actor_exp, "agent");
        assert_eq!(agent_exp.as_deref(), Some("claude-code"));

        // Non-interactive with ambient env still detects agent.
        let (actor_non_interactive, agent_non_interactive) =
            resolve_actor_and_agent(None, None, Some("claude-code".into()), false, false);
        assert_eq!(actor_non_interactive, "agent");
        assert_eq!(agent_non_interactive.as_deref(), Some("claude-code"));
    }

    #[test]
    fn read_message_from_reader_checks_byte_limit_before_utf8_decoding() {
        // Multi-byte UTF-8 input > 64 KiB whose 65537th byte splits a character.
        let big = "あ".repeat((MAX_STDIN_BYTES as usize / 3) + 10);
        assert!(big.len() as u64 > MAX_STDIN_BYTES);
        let err = read_message_from_reader(big.as_bytes()).unwrap_err();
        assert_eq!(err.exit, EXIT_USAGE);
        assert!(
            err.message.contains("stdin feedback exceeds 64 KiB"),
            "unexpected error: {}",
            err.message
        );

        // Invalid UTF-8 within 64 KiB fails with UTF-8 usage error.
        let invalid: &[u8] = &[0xff, 0xfe, 0xfd];
        let err = read_message_from_reader(invalid).unwrap_err();
        assert_eq!(err.exit, EXIT_USAGE);
        assert!(
            err.message.contains("UTF-8"),
            "unexpected error: {}",
            err.message
        );

        // Valid UTF-8 within limit succeeds.
        let ok = read_message_from_reader("hello 世界".as_bytes()).unwrap();
        assert_eq!(ok, "hello 世界");
    }

    #[cfg(unix)]
    #[test]
    fn write_prompt_timestamp_uses_private_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("gradiated");
        let file = dir.join("feedback.prompted");
        write_prompt_timestamp(&file, 1_700_000_000);
        let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        let file_mode = std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);
    }
}
