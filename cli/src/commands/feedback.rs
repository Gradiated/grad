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
const MAX_STDIN_BYTES: u64 = 64 * 1024;
const SEND_TIMEOUT: Duration = Duration::from_secs(5);
const ISSUE_URL_BODY_LIMIT: usize = 3500;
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
    "import",
    "imports list",
    "imports get",
    "imports wait",
    "render",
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
    "runs promote",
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
    gh_available: bool,
    gh_authenticated: bool,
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
    let disabled = telemetry::feedback_disabled_reason();
    let stdin_tty = io::stdin().is_terminal();
    let stdout_tty = io::stdout().is_terminal();
    let stderr_tty = io::stderr().is_terminal();
    let interactive = stdin_tty && stderr_tty && !ctx.out.json && !ctx.global.plain;

    let raw_message = args.message.as_deref().or(args.message_pos.as_deref());

    // Fail early before prompting interactively when telemetry is disabled and
    // the caller did not ask to prepare a GitHub issue.
    if let Some(reason) = disabled {
        if !args.issue && raw_message.is_none() {
            return Err(telemetry_disabled_error(reason, None));
        }
    }

    let mut category = args.category;
    let mut rating = args.rating;
    let mut want_issue = args.issue;

    let message = match raw_message {
        Some("-") => read_stdin_message()?,
        Some(text) => text.to_string(),
        None => {
            if !interactive {
                return Err(CliError::usage(
                    "a feedback message is required in non-interactive mode",
                )
                .hint(
                    "Pass `--message \"...\"` (or `--message -` to read from stdin). Example: `grad feedback --category friction --command train --message \"...\" --json`.",
                ));
            }
            let Some(prompted) = prompt_interactive(category, rating, want_issue)? else {
                ctx.out.line("Feedback cancelled.");
                return Ok(());
            };
            category = Some(prompted.category);
            rating = prompted.rating;
            want_issue = prompted.want_issue;
            prompted.message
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

    let raw_command = args
        .command
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.strip_prefix("grad ").unwrap_or(s).trim().to_string());

    if let Some(kind) = contains_probable_secret(&message)
        .or_else(|| title.as_deref().and_then(contains_probable_secret))
        .or_else(|| raw_command.as_deref().and_then(contains_probable_secret))
    {
        return Err(CliError::usage(format!(
            "feedback appears to contain a {kind}; remove secrets or tokens before submitting"
        ))
        .hint(
            "Redact API keys, bearer tokens, and private keys, then run `grad feedback` again.",
        ));
    }

    let category = category.unwrap_or(FeedbackCategory::Other);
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
    let agent_name = explicit_agent.clone().or(detected_agent.clone());
    let actor = match args.actor {
        Some(FeedbackActor::Human) => "human",
        Some(FeedbackActor::Agent) => "agent",
        None => {
            if explicit_agent.is_some() || detected_agent.is_some() {
                "agent"
            } else if stdin_tty && stdout_tty && !ctx.out.json {
                "human"
            } else {
                "unknown"
            }
        }
    };
    let effective_agent = if actor == "human" && explicit_agent.is_none() {
        None
    } else {
        agent_name
    };

    let related_command = raw_command.as_deref().map(normalize_related_command);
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
        actor,
        effective_agent.as_deref(),
        raw_command.as_deref(),
        os,
        arch,
        install_method,
        target_mode,
    );
    let prefilled_issue_url = build_new_issue_url(&issue_title, &issue_body);

    // When telemetry is disabled, never send `cli_feedback` to PostHog.
    // Without `--issue`, feedback submission itself is disabled.
    if let Some(reason) = disabled {
        if !want_issue {
            return Err(telemetry_disabled_error(
                reason,
                Some(prefilled_issue_url.as_str()),
            ));
        }
    }

    let mut issue_report: Option<IssueReport> = if want_issue {
        let gh_bin = gh_binary();
        let (gh_available, gh_authenticated) = probe_gh(&gh_bin);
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
            gh_available,
            gh_authenticated,
            gh_command,
            created_url: None,
            error: None,
            next_step: None,
        };

        if args.dry_run {
            report.next_step = Some(
                "Remove `--dry-run` (and pass `--yes` after user confirmation) to file this public GitHub issue."
                    .into(),
            );
        } else {
            let should_create = if args.yes {
                true
            } else if interactive && gh_available && gh_authenticated {
                confirm_issue_creation(&issue_title, &issue_body)?
            } else {
                false
            };

            if should_create {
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
                    match create_github_issue(&gh_bin, &issue_title, &issue_body) {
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
            } else {
                report.status = "draft";
                report.next_step = Some(if gh_available && gh_authenticated {
                    "Ask the user before filing a public GitHub issue, then re-run with `--issue --yes` or share `issue.url`."
                        .into()
                } else {
                    "Share `issue.url` with the user so they can review and submit the issue on GitHub."
                        .into()
                });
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

    if disabled.is_none() {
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
    }

    let response = json!({
        "sent": telemetry_sent,
        "dry_run": args.dry_run,
        "event": "cli_feedback",
        "event_id": event_id_out,
        "disabled_by": disabled.map(telemetry::DisableReason::as_str),
        "category": category.as_str(),
        "title": title,
        "rating": rating,
        "actor": actor,
        "agent_name": effective_agent,
        "related_command": related_command,
        "issue_url": prefilled_issue_url,
        "issue": issue_report.take(),
        "telemetry_error": telemetry_error,
        "payload": preview_envelope,
    });

    if ctx.out.json {
        return ctx.out.done(&response);
    }

    if args.dry_run {
        ctx.out
            .line("Dry run — no feedback was sent and no GitHub issue was created.");
        if let Some(reason) = disabled {
            ctx.out.note(format!(
                "Telemetry is disabled (by {}); `cli_feedback` would be skipped.",
                reason.as_str()
            ));
        } else if let Some(payload) = response.get("payload") {
            ctx.out
                .line(serde_json::to_string_pretty(payload).unwrap_or_default());
        }
    } else if telemetry_sent {
        ctx.out
            .line("Thanks! Your anonymous feedback was sent to Gradiated.");
    } else if let Some(reason) = disabled {
        ctx.out.note(format!(
            "Telemetry is disabled (by {}); skipped sending `cli_feedback` to Gradiated.",
            reason.as_str()
        ));
    } else if let Some(ref err) = telemetry_error {
        ctx.out.warn(format!(
            "Could not send anonymous `cli_feedback` event ({err})."
        ));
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
                    "GitHub issue draft ready for {FEEDBACK_REPO}: {}",
                    issue["title"].as_str().unwrap_or("")
                ));
                ctx.out.line(format!("  URL: {url}"));
                if issue["gh_available"].as_bool() == Some(true)
                    && issue["gh_authenticated"].as_bool() == Some(true)
                {
                    ctx.out.note(
                        "Re-run with `--issue --yes` to create this public issue directly via `gh`.",
                    );
                }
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
    feedback(ctx, args).await
}

/// JSON description of the local `grad_feedback` tool for `grad tools list` and `describe`.
pub fn tool_definition() -> Value {
    json!({
        "name": "grad_feedback",
        "title": "Share CLI feedback or prepare a GitHub issue",
        "description": "Send anonymous product feedback (friction, bugs, feature requests, docs gaps, or praise) from a coding agent or human to Gradiated, and optionally prepare or file a public GitHub issue on Gradiated/grad. Requires no login and is automatically disabled when CLI telemetry is off. Never include secrets, API keys, file paths, or private data.",
        "operationId": "cliFeedback",
        "cli": "grad feedback",
        "inputSchema": {
            "type": "object",
            "additionalProperties": false,
            "required": ["message"],
            "properties": {
                "message": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_MESSAGE_CHARS,
                    "description": "Feedback description: what happened, what you expected, and what would have helped. Never include secrets, API keys, or private data."
                },
                "category": {
                    "type": "string",
                    "enum": ["friction", "bug", "feature", "docs", "praise", "other"],
                    "default": "other",
                    "description": "Feedback category."
                },
                "title": {
                    "type": "string",
                    "maxLength": MAX_TITLE_CHARS,
                    "description": "Optional short summary (also used as the GitHub issue title)."
                },
                "rating": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "Optional experience rating from 1 (poor) to 5 (great)."
                },
                "command": {
                    "type": "string",
                    "description": "Optional related grad command, e.g. 'train' or 'datasets import hf'."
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
                    "description": "When true, also generate a pre-filled Gradiated/grad GitHub issue draft, URL, and gh command."
                },
                "yes": {
                    "type": "boolean",
                    "default": false,
                    "description": "With issue=true, create the public GitHub issue via `gh` without prompting. Ask the user before setting yes=true."
                },
                "dry_run": {
                    "type": "boolean",
                    "default": false,
                    "description": "Preview the feedback payload and issue draft without sending or filing."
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
        "message", "category", "title", "rating", "command", "actor", "agent", "issue", "yes",
        "dry_run",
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
        None | Some(Value::Null) => None,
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

    let yes = match input.get("yes") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(CliError::usage("yes must be a boolean")),
    };
    if yes && !issue {
        return Err(CliError::usage("`yes` requires `issue: true`"));
    }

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
        rating,
        command,
        actor,
        agent,
        issue,
        yes,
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
    notice_shown_this_run: bool,
) {
    if json || plain || notice_shown_this_run || eligibility == PromptEligibility::Skip {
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
        "Hit a snag or bug? Share feedback with `grad feedback --category bug` (add `--issue` for GitHub)."
    } else {
        "How did that go? Share quick feedback with `grad feedback` (or `grad feedback --issue`)."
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
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, format!("{now}\n"));
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn telemetry_disabled_error(reason: telemetry::DisableReason, issue_url: Option<&str>) -> CliError {
    let url = issue_url.unwrap_or(NEW_ISSUE_BASE_URL);
    let mut err = CliError::new(
        EXIT_UNAVAILABLE,
        "telemetry_disabled",
        format!(
            "feedback submission is disabled because CLI telemetry is off (disabled by {})",
            reason.as_str()
        ),
    )
    .hint(format!(
        "Run `grad telemetry enable` to submit feedback via CLI, pass `--issue` to prepare a GitHub issue without telemetry, or open {url}."
    ));
    err.data = Some(json!({
        "disabled_by": reason.as_str(),
        "repo": FEEDBACK_REPO,
        "issue_url": url,
    }));
    err
}

struct InteractiveAnswers {
    category: FeedbackCategory,
    message: String,
    rating: Option<u8>,
    want_issue: bool,
}

fn prompt_interactive(
    initial_category: Option<FeedbackCategory>,
    initial_rating: Option<u8>,
    initial_issue: bool,
) -> CliResult<Option<InteractiveAnswers>> {
    let mut stderr = io::stderr();
    let stdin = io::stdin();
    let mut reader = stdin.lock();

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

    write!(stderr, "Feedback (empty to cancel): ")?;
    stderr.flush()?;
    let mut message = String::new();
    reader.read_line(&mut message)?;
    if message.trim().is_empty() {
        return Ok(None);
    }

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
            "Also prepare a public GitHub issue on {FEEDBACK_REPO}? [y/N]: "
        )?;
        stderr.flush()?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
    } else {
        false
    };

    Ok(Some(InteractiveAnswers {
        category,
        message,
        rating,
        want_issue,
    }))
}

fn confirm_issue_creation(title: &str, body: &str) -> CliResult<bool> {
    let mut stderr = io::stderr();
    writeln!(stderr, "\nGitHub issue preview ({FEEDBACK_REPO}):")?;
    writeln!(stderr, "  Title: {title}")?;
    for line in body.lines().take(12) {
        writeln!(stderr, "  {line}")?;
    }
    write!(
        stderr,
        "\nCreate this public GitHub issue via `gh`? [y/N]: "
    )?;
    stderr.flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    Ok(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

fn read_stdin_message() -> CliResult<String> {
    let mut buf = String::new();
    io::stdin()
        .take(MAX_STDIN_BYTES + 1)
        .read_to_string(&mut buf)
        .map_err(|e| CliError::new(EXIT_USAGE, "io_error", format!("could not read stdin: {e}")))?;
    if buf.len() as u64 > MAX_STDIN_BYTES {
        return Err(CliError::usage(format!(
            "stdin feedback exceeds {MAX_MESSAGE_CHARS} characters"
        )));
    }
    Ok(buf)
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

fn probe_gh(gh_bin: &str) -> (bool, bool) {
    let available = std::process::Command::new(gh_bin)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !available {
        return (false, false);
    }
    let authed = std::process::Command::new(gh_bin)
        .args(["auth", "status"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    (true, authed)
}

fn create_github_issue(gh_bin: &str, title: &str, body: &str) -> Result<String, String> {
    let mut child = std::process::Command::new(gh_bin)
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
        .spawn()
        .map_err(|e| format!("failed to start `{gh_bin}`: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(body.as_bytes())
            .map_err(|e| format!("failed to pass issue body to `{gh_bin}`: {e}"))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for `{gh_bin}`: {e}"))?;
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
    let mut body = format!("## Feedback\n\n{message}\n\n## Context\n");
    body.push_str(&format!("- **Category:** {}\n", category.as_str()));
    body.push_str(&format!("- **Submitted via:** {submitted_via}\n"));
    if let Some(cmd) = related_command {
        let safe_cmd = truncate_chars(cmd, 80);
        body.push_str(&format!("- **Command:** `grad {safe_cmd}`\n"));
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

fn build_new_issue_url(title: &str, body: &str) -> String {
    let body_for_url = truncate_chars(body, ISSUE_URL_BODY_LIMIT);
    let mut url = url::Url::parse(NEW_ISSUE_BASE_URL).expect("valid static GitHub issue URL");
    url.query_pairs_mut()
        .append_pair("title", title)
        .append_pair("body", &body_for_url);
    url.to_string()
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

/// Lightweight client-side safeguard against accidentally pasting API keys,
/// tokens, or private keys into feedback or public GitHub issues.
fn contains_probable_secret(text: &str) -> Option<&'static str> {
    if text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----") {
        return Some("private key");
    }
    const PREFIXES: &[(&str, usize, &str)] = &[
        ("grad_", 16, "Gradiated API key"),
        ("grado_", 16, "Gradiated OAuth token"),
        ("sk-ant-", 16, "API key"),
        ("sk-proj-", 16, "API key"),
        ("sk-", 20, "API key"),
        ("ghp_", 20, "GitHub token"),
        ("gho_", 20, "GitHub token"),
        ("ghu_", 20, "GitHub token"),
        ("ghs_", 20, "GitHub token"),
        ("ghr_", 20, "GitHub token"),
        ("github_pat_", 20, "GitHub token"),
        ("phc_", 20, "PostHog key"),
        ("phx_", 20, "PostHog key"),
        ("hf_", 20, "Hugging Face token"),
    ];
    for (prefix, min_tail, label) in PREFIXES {
        let mut rest = text;
        while let Some(idx) = rest.find(prefix) {
            let after = &rest[idx + prefix.len()..];
            let token_len = after
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                .count();
            if token_len >= *min_tail {
                return Some(label);
            }
            rest = &rest[idx + prefix.len()..];
        }
    }
    let mut rest = text;
    while let Some(idx) = rest.find("AKIA") {
        let after = &rest[idx + 4..];
        let aws_len = after
            .bytes()
            .take(16)
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            .count();
        if aws_len == 16 {
            return Some("AWS access key");
        }
        rest = &rest[idx + 4..];
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_guard_flags_tokens_and_allows_normal_feedback() {
        assert_eq!(
            contains_probable_secret("My command failed with grad_1234567890abcdef1234"),
            Some("Gradiated API key")
        );
        assert_eq!(
            contains_probable_secret("token ghp_1234567890abcdefghij123456"),
            Some("GitHub token")
        );
        assert_eq!(
            contains_probable_secret(
                "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----"
            ),
            Some("private key")
        );
        assert_eq!(
            contains_probable_secret("AKIAIOSFODNN7EXAMPLE"),
            Some("AWS access key")
        );
        assert_eq!(
            contains_probable_secret(
                "grad train --lr auto worked well, wish grad_lr docs explained scaling"
            ),
            None
        );
    }

    #[test]
    fn normalizes_related_commands_to_allowlist() {
        assert_eq!(normalize_related_command("grad train"), "train");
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
}
