//! Output: human tables and lines by default, one JSON envelope with --json,
//! and the error type that maps failures to documented exit codes.

use grad_sdk::{Error as SdkError, TrainerStatus};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

pub const EXIT_ERROR: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_AUTH: i32 = 3;
pub const EXIT_NOT_FOUND: i32 = 4;
pub const EXIT_CONFLICT: i32 = 5;
pub const EXIT_UNAVAILABLE: i32 = 6;
pub const EXIT_RUN_FAILED: i32 = 7;
pub const EXIT_REGRESSION: i32 = 8;
#[allow(dead_code)] // returned by the Python env-eval runner (grad eval --env)
pub const EXIT_ERROR_RATE: i32 = 9;
pub const EXIT_INTERRUPTED: i32 = 130;

/// A CLI failure with its exit code and JSON error shape.
#[derive(Debug)]
pub struct CliError {
    pub exit: i32,
    pub code: String,
    pub message: String,
    pub status: Option<u16>,
    pub request_id: Option<String>,
    pub hint: Option<String>,
    /// Extra machine-readable context (e.g. the failed run).
    pub data: Option<Value>,
    /// For an API error, what a person reads first (the server's detail) and optional
    /// request metadata (`None` for known user-actionable errors so terminal output stays clean,
    /// `Some(...)` for unknown or server errors); `message` keeps the full text for JSON and logs.
    pub human: Option<(String, Option<String>)>,
    /// When true, the command already emitted its output (e.g. a delegated subprocess)
    /// and `main` should exit with `self.exit` without printing another error line.
    pub silent: bool,
}

impl CliError {
    pub fn new(exit: i32, code: &str, message: impl Into<String>) -> Self {
        CliError {
            exit,
            code: code.to_string(),
            message: message.into(),
            status: None,
            request_id: None,
            hint: None,
            data: None,
            human: None,
            silent: false,
        }
    }

    pub fn silent_exit(exit: i32) -> Self {
        let mut err = Self::new(exit, "subprocess_exit", "");
        err.silent = true;
        err
    }

    pub fn usage(message: impl Into<String>) -> Self {
        Self::new(EXIT_USAGE, "usage_error", message)
    }

    pub fn general(code: &str, message: impl Into<String>) -> Self {
        Self::new(EXIT_ERROR, code, message)
    }

    pub fn interrupted(message: impl Into<String>) -> Self {
        Self::new(EXIT_INTERRUPTED, "interrupted", message)
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn envelope(&self) -> Value {
        let mut err = json!({
            "code": self.code,
            "message": self.message,
            "exit_code": self.exit,
            "status": self.status,
            "request_id": self.request_id,
        });
        if let Some(h) = &self.hint {
            err["hint"] = json!(h);
        }
        if let Some(d) = &self.data {
            err["details"] = d.clone();
        }
        json!({ "ok": false, "error": err })
    }
}

impl From<SdkError> for CliError {
    fn from(e: SdkError) -> Self {
        let exit = match &e {
            SdkError::Authentication(_) | SdkError::PermissionDenied(_) => EXIT_AUTH,
            SdkError::NotFound(_) => EXIT_NOT_FOUND,
            SdkError::Conflict(_) | SdkError::Validation(_) => EXIT_CONFLICT,
            SdkError::InferenceUnavailable(_) | SdkError::FeatureUnavailable(_) => EXIT_UNAVAILABLE,
            // Files that break the format spec are a 422; a source that failed is a failed job.
            SdkError::ArtifactImportFailed(_) if e.status() == 422 => EXIT_CONFLICT,
            SdkError::ArtifactImportFailed(_) => EXIT_RUN_FAILED,
            SdkError::RunFailed(_) | SdkError::EvalFailed(_) | SdkError::ImportFailed(_) => {
                EXIT_RUN_FAILED
            }
            SdkError::Config(_) | SdkError::InvalidInput(_) => EXIT_USAGE,
            _ => EXIT_ERROR,
        };
        let hint = match &e {
            SdkError::Connection { url, .. } => Some(if grad_sdk::config::is_loopback(url) {
                "Check the local endpoint or open the workspace with `grad --profile local ui`."
                    .to_string()
            } else {
                "Check --base-url / GRADIATED_BASE_URL and network connectivity, or run `grad doctor`."
                    .to_string()
            }),
            SdkError::Authentication(_) => Some(
                "Run `grad login`, set GRADIATED_API_KEY, or export GRADIATED_PROFILE=local."
                    .to_string(),
            ),
            SdkError::InferenceUnavailable(b) if b.detail.trim().is_empty() => Some(
                "Server-side inference/evals are not enabled on this server.".to_string(),
            ),
            SdkError::PermissionDenied(b)
                if b.code == "insufficient_scope" || b.code == "forbidden" =>
            {
                Some(
                    "This key lacks a scope this command needs: use `grad login` or a full-access key (`grad keys create`)."
                        .to_string(),
                )
            }
            SdkError::Api(b) if b.code == "storage_upload_failed" || b.code == "storage_error" => {
                Some(
                    "Object storage rejected the presigned transfer; check system clock sync and retry."
                        .to_string(),
                )
            }
            SdkError::Api(b) if b.status == 410 || b.code == "checkpoint_expired" => Some(
                "This checkpoint passed its TTL and was removed. List active checkpoints with `grad runs checkpoints RUN` or keep future ones permanent with `grad checkpoints update ID --permanent`."
                    .to_string(),
            ),
            SdkError::Validation(b) if b.code == "uncalibrated_model" => Some(
                "This model has no calibrated LR for this objective. Pass an explicit numeric --lr / lr= (check calibrated_lrs or `grad models list`)."
                    .to_string(),
            ),
            SdkError::Validation(b) if b.code == "unsupported_modality" => Some(
                "Check supported modalities with `grad models list` (vision: qwen/qwen3.5-*, google/gemma-4-*; audio: google/gemma-4-e2b-it, google/gemma-4-e4b-it)."
                    .to_string(),
            ),
            SdkError::Validation(b) if b.code == "sample_only_trainer" => Some(
                "This trainer was opened in mode='sample' (sampling only). Create a mode='train' trainer for forward_backward, optim_step, save_state, or export."
                    .to_string(),
            ),
            SdkError::Validation(b) if b.code == "recipe_not_supported_for_model" => Some(
                "List models that support a recipe with `grad models list --recipe RECIPE`."
                    .to_string(),
            ),
            SdkError::Conflict(b) if is_model_name_taken(b) => Some(
                "Model names are shared across workspaces in your organization (<org>/<name>). Pass a different name with `--model <name>`."
                    .to_string(),
            ),
            SdkError::Conflict(b) if b.code == "version_name_taken" => Some(
                "Pass a different version name with `--version <name>`, or deploy the same artifact without renaming it."
                    .to_string(),
            ),
            SdkError::Conflict(b) if b.code == "model_base_mismatch" => Some(
                "Each deployed model serves one base model. Deploy under a new model name with `--model <new-name>`."
                    .to_string(),
            ),
            SdkError::Conflict(b) if b.code == "artifact_pinned" => Some(
                "This artifact backs a deployed model version. Delete or replace that version before deleting the artifact."
                    .to_string(),
            ),
            SdkError::Validation(b) if b.code == "base_model_not_servable" => Some(
                "Download the artifact with `grad artifacts download <REF> --output ./model` to serve it on vLLM/SGLang, or train on a base model hosted on Gradiated Cloud."
                    .to_string(),
            ),
            SdkError::Validation(b) if b.code == "base_revision_mismatch" => Some(
                "Retrain on the current pinned base revision, then deploy the new artifact."
                    .to_string(),
            ),
            SdkError::Validation(b)
                if b.code == "format_not_servable" || b.code == "format_not_servable_yet" =>
            {
                Some(
                    "Download the artifact with `grad artifacts download <REF> --output ./model` and serve it yourself (see docs/ARTIFACT_FORMATS.md)."
                        .to_string(),
                )
            }
            SdkError::QueueLimit(_) => Some(
                "Wait for queued jobs to start, or cancel one with `grad runs cancel <RUN>` or `grad evals cancel <EVAL>`."
                    .to_string(),
            ),
            SdkError::RateLimit(b) => Some(match b.retry_after {
                Some(d) if !d.is_zero() => {
                    let secs = d.as_secs() + u64::from(d.subsec_nanos() > 0);
                    format!(
                        "Rate limited after automatic retries; wait {}s before trying again.",
                        secs
                    )
                }
                _ => "Rate limited after automatic retries; wait a moment and try again."
                    .to_string(),
            }),
            SdkError::PermissionDenied(b) | SdkError::Api(b)
                if matches!(
                    b.code.as_str(),
                    "insufficient_balance"
                        | "payment_required"
                        | "billing_error"
                        | "billing_denied"
                        | "workspace_suspended"
                        | "organization_suspended"
                ) =>
            {
                Some(
                    "Check your organization's balance, billing settings, and workspace status in the Gradiated Console."
                        .to_string(),
                )
            }
            SdkError::Server(b) if b.code == "cloud_auth_unavailable" => Some(
                "Gradiated Cloud authentication is temporarily unavailable. Retry shortly or run `grad doctor`."
                    .to_string(),
            ),
            SdkError::Server(b)
                if crate::telemetry::is_gradiated_cloud_url(&b.url)
                    && !matches!(
                        b.code.as_str(),
                        "database_unavailable" | "storage_unavailable" | "service_unavailable"
                    )
                    && crate::telemetry::feedback_disabled_reason().is_none() =>
            {
                Some(
                    "Unexpected server error. We aim to fix reported issues promptly — run `grad feedback --category bug --message \"...\" --issue` (omit `--issue` if sensitive)."
                        .to_string(),
                )
            }
            SdkError::NotFound(b) if b.code == "deploy_unavailable" => Some(
                "Download the artifact with `grad artifacts download <REF> --output ./model` and serve it yourself."
                    .to_string(),
            ),
            SdkError::ImportFailed(job)
                if job.error.as_deref().is_some_and(|err| {
                    let lower = err.to_ascii_lowercase();
                    lower.contains("config name is missing")
                        || lower.contains("available configs")
                        || lower.contains("builderconfig")
                        || lower.contains("pick one among")
                }) =>
            {
                Some(
                    "This Hugging Face dataset has multiple configs. Re-run with `--config <name>` (for example, `grad datasets import hf REPO --config main --dataset NAME`)."
                        .to_string(),
                )
            }
            _ => None,
        };
        let data = match &e {
            SdkError::RunFailed(run) => serde_json::to_value(run).ok(),
            SdkError::EvalFailed(ev) => serde_json::to_value(ev).ok(),
            SdkError::ImportFailed(job) => serde_json::to_value(job).ok(),
            SdkError::ArtifactImportFailed(job) => serde_json::to_value(job).ok(),
            SdkError::Validation(b) => b.errors.clone().map(|e| json!({ "errors": e })),
            _ => None,
        };
        let show_request_context = hint.is_none() || e.status() >= 500;
        let message = e.to_string();
        let human = e.api().map(|b| {
            let head = format!("{} {}: {} {}", b.method, b.url, b.status, b.code);
            let mut text = message.strip_prefix(&head).unwrap_or(&message);
            text = text.strip_prefix(": ").unwrap_or(text);
            let mut context = format!("{} {} from {} {}", b.status, b.code, b.method, b.url);
            if let Some(id) = &b.request_id {
                text = text
                    .strip_suffix(&format!(" (request_id {})", id))
                    .unwrap_or(text);
                context.push_str(&format!(", request_id {}", id));
            }
            let text = if text.is_empty() {
                b.code.clone()
            } else {
                clean_error_text(text)
            };
            (text, show_request_context.then_some(context))
        });
        CliError {
            exit,
            code: e.code(),
            status: Some(e.status()).filter(|s| *s != 0),
            request_id: e.request_id().map(str::to_string),
            message,
            hint,
            data,
            human,
            silent: false,
        }
    }
}

/// True when an API conflict indicates another workspace or hosted model in the
/// same organization already owns the target model name.
pub fn is_model_name_taken(b: &grad_sdk::ApiErrorBody) -> bool {
    if b.code == "model_name_taken" {
        return true;
    }
    if b.status != 409 {
        return false;
    }
    let lower = b.detail.to_ascii_lowercase();
    lower.contains("another workspace in this organization")
        && lower.contains("model with this name")
        || lower.contains("already has a hosted model with this name")
}

/// Try to parse an unknown or raw error string (e.g. JSON problem/OAuth/OpenAI
/// payloads, embedded JSON after a prefix, or HTML gateway error pages) into a
/// clear human message. Falls back to the original text unchanged when nothing
/// structured is recognized.
pub fn clean_error_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(parsed) = parse_json_error_str(trimmed) {
        return parsed;
    }
    if let Some(parsed) = parse_prefixed_json_error(trimmed) {
        return parsed;
    }
    if let Some(html) = parse_html_error_str(trimmed) {
        return html;
    }
    raw.to_string()
}

fn parse_json_error_str(s: &str) -> Option<String> {
    if !s.starts_with('{') || !s.ends_with('}') {
        return None;
    }
    let val: Value = serde_json::from_str(s).ok()?;
    let obj = val.as_object()?;
    extract_json_message(obj)
}

fn parse_prefixed_json_error(s: &str) -> Option<String> {
    let idx = s.find('{')?;
    if idx == 0 || !s.ends_with('}') {
        return None;
    }
    let prefix = s[..idx].trim_end().trim_end_matches(':').trim();
    let val: Value = serde_json::from_str(&s[idx..]).ok()?;
    let obj = val.as_object()?;
    let detail = extract_json_message(obj)?;
    if prefix.is_empty() || detail.starts_with(prefix) {
        Some(detail)
    } else {
        Some(format!("{}: {}", prefix, detail))
    }
}

fn extract_json_message(obj: &serde_json::Map<String, Value>) -> Option<String> {
    if let Some(s) = obj
        .get("detail")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(s.to_string());
    }
    if let Some(nested) = obj.get("error").and_then(Value::as_object) {
        for key in ["message", "detail", "error_description"] {
            if let Some(s) = nested
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(s.to_string());
            }
        }
    }
    for key in ["error_description", "message", "msg", "reason", "error"] {
        if let Some(s) = obj
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(s.to_string());
        }
    }
    if let Some(list) = obj.get("detail").and_then(Value::as_array) {
        let items: Vec<String> = list
            .iter()
            .take(5)
            .filter_map(|item| {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    return Some(s.to_string());
                }
                let m = item.as_object()?;
                let msg = m
                    .get("msg")
                    .or_else(|| m.get("message"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())?;
                let loc = m
                    .get("loc")
                    .or_else(|| m.get("path"))
                    .and_then(Value::as_array)
                    .map(|parts| {
                        parts
                            .iter()
                            .map(|p| match p {
                                Value::String(s) => s.clone(),
                                other => other.to_string(),
                            })
                            .collect::<Vec<_>>()
                            .join(".")
                    })
                    .filter(|s| !s.is_empty());
                Some(match loc {
                    Some(l) => format!("{}: {}", l, msg),
                    None => msg.to_string(),
                })
            })
            .collect();
        if !items.is_empty() {
            return Some(items.join("; "));
        }
    }
    None
}

fn parse_html_error_str(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    if !(lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.contains("<head"))
    {
        return None;
    }
    for tag in ["title", "h1"] {
        let open = format!("<{}", tag);
        let close = format!("</{}>", tag);
        if let Some(start_tag) = lower.find(&open) {
            let after_open = lower[start_tag..].find('>')? + start_tag + 1;
            if let Some(rel_end) = lower[after_open..].find(&close) {
                let collapsed: String = s[after_open..after_open + rel_end]
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if !collapsed.is_empty() {
                    return Some(collapsed);
                }
            }
        }
    }
    None
}

impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        CliError::general("io_error", e.to_string())
    }
}

pub type CliResult<T = ()> = Result<T, CliError>;

struct Notice {
    source: PathBuf,
    marker: PathBuf,
}

struct Warning {
    message: String,
    notice: Option<Notice>,
}

impl Warning {
    fn pending(&self) -> bool {
        self.notice
            .as_ref()
            .is_none_or(|n| n.source.is_file() && !n.marker.exists())
    }

    fn mark_shown(self) {
        if let Some(n) = self.notice {
            if n.source.is_file() {
                let _ = std::fs::File::create_new(n.marker);
            }
        }
    }
}

/// Where human output goes; JSON mode collects one envelope.
pub struct Out {
    pub json: bool,
    pub tty: bool,
    /// Warnings for the JSON envelope (`warnings`); human mode prints them as they come.
    warnings: std::sync::Mutex<Vec<Warning>>,
}

/// Write to stdout and ignore errors: a reader that went away (`grad ... | grep -q`,
/// `grad train --wait | head`) must neither panic grad nor change its exit code.
pub fn stdout(args: std::fmt::Arguments) {
    let mut o = std::io::stdout().lock();
    let _ = o.write_fmt(args);
    let _ = o.flush();
}

/// Flush a compact JSON record so a pipe can read it while the command runs.
pub fn jsonl(record: &impl Serialize) {
    if let Ok(line) = serde_json::to_string(record) {
        stdout(format_args!("{line}\n"));
    }
}

impl Out {
    pub fn new(json: bool) -> Self {
        Out {
            json,
            tty: std::io::stdout().is_terminal(),
            warnings: Default::default(),
        }
    }

    /// Print a human line on stdout (suppressed in JSON mode).
    pub fn line(&self, s: impl AsRef<str>) {
        if !self.json {
            let mut o = std::io::stdout().lock();
            let _ = writeln!(o, "{}", s.as_ref());
        }
    }

    /// Print a progress/status note on stderr (suppressed in JSON mode).
    pub fn note(&self, s: impl AsRef<str>) {
        if !self.json {
            let _ = writeln!(std::io::stderr().lock(), "{}", s.as_ref());
        }
    }

    /// A warning: on stderr now, or in the JSON envelope's `warnings`.
    pub fn warn(&self, s: impl Into<String>) {
        self.warning(s.into(), None);
    }

    /// Include ordinary warnings in partial results without consuming one-time notices.
    pub(crate) fn pending_warnings(&self) -> Vec<String> {
        self.warnings
            .lock()
            .map(|warnings| {
                warnings
                    .iter()
                    .filter(|w| w.notice.is_none())
                    .map(|w| w.message.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// JSON warnings are only visible if the command succeeds. Defer
    /// the marker until the envelope has been written.
    pub fn warn_once(&self, source: &Path, marker: PathBuf, message: String) {
        self.warning(
            message,
            Some(Notice {
                source: source.to_owned(),
                marker,
            }),
        );
    }

    fn warning(&self, message: String, notice: Option<Notice>) {
        let warning = Warning { message, notice };
        if self.json {
            if let Ok(mut w) = self.warnings.lock() {
                w.push(warning);
            }
        } else if warning.pending()
            && writeln!(std::io::stderr().lock(), "warning: {}", warning.message).is_ok()
        {
            warning.mark_shown();
        }
    }

    /// Emit the success envelope (JSON mode) and return Ok.
    pub fn done<T: Serialize>(&self, data: &T) -> CliResult {
        if self.json {
            self.write_envelope(data, std::io::stdout().lock());
        }
        Ok(())
    }

    fn write_envelope(&self, data: &impl Serialize, mut out: impl Write) {
        let mut v = json!({ "ok": true, "data": data });
        let mut warnings = self
            .warnings
            .lock()
            .map(|mut w| std::mem::take(&mut *w))
            .unwrap_or_default();
        // Another listing may have printed a notice while we fetched the runs.
        warnings.retain(Warning::pending);
        if !warnings.is_empty() {
            v["warnings"] = warnings
                .iter()
                .map(|w| Value::String(w.message.clone()))
                .collect();
        }
        let text = serde_json::to_string_pretty(&v).unwrap_or_default();
        if writeln!(out, "{text}").and_then(|_| out.flush()).is_ok() {
            for warning in warnings {
                warning.mark_shown();
            }
        }
    }

    /// Print a table in human mode.
    pub fn table(&self, headers: &[&str], rows: Vec<Vec<String>>) {
        if self.json {
            return;
        }
        if rows.is_empty() {
            self.line("(none)");
            return;
        }
        let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
        for r in &rows {
            for (i, c) in r.iter().enumerate() {
                if i < widths.len() {
                    widths[i] = widths[i].max(c.chars().count());
                }
            }
        }
        let fmt_row = |cells: Vec<String>| -> String {
            let n = cells.len();
            cells
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    if i + 1 == n {
                        c
                    } else {
                        let pad = widths[i].saturating_sub(c.chars().count());
                        format!("{}{}", c, " ".repeat(pad))
                    }
                })
                .collect::<Vec<_>>()
                .join("  ")
        };
        self.line(fmt_row(headers.iter().map(|h| h.to_uppercase()).collect()));
        for r in rows {
            self.line(fmt_row(r));
        }
    }

    /// Print `key  value` pairs aligned.
    pub fn kv(&self, pairs: &[(&str, String)]) {
        let w = pairs.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
        for (k, v) in pairs {
            self.line(format!("{:<w$}  {}", k, v, w = w));
        }
    }
}

/// Print an error to stderr (JSON envelope in JSON mode).
pub fn print_error(e: &CliError, json_mode: bool) {
    print_error_styled(e, json_mode, false);
}

fn sanitize_multiline_text(text: &str) -> String {
    text.split('\n')
        .map(crate::tui::inline::sanitize_inline_text)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Format a CLI error into human-readable lines.
pub fn format_error_lines(e: &CliError, paint: crate::tui::inline::Paint) -> Vec<String> {
    let err_label = if paint.color {
        paint.bold(paint.red("error:"))
    } else {
        "error:".to_string()
    };
    let hint_label = if paint.color {
        paint.bold(paint.cyan("hint:"))
    } else {
        "hint:".to_string()
    };
    let mut lines = Vec::new();
    match &e.human {
        Some((text, Some(context))) => {
            lines.push(format!("{} {}", err_label, sanitize_multiline_text(text)));
            lines.push(format!(
                "  {}",
                paint.dim(format!("({})", sanitize_multiline_text(context)))
            ));
        }
        Some((text, None)) => {
            lines.push(format!("{} {}", err_label, sanitize_multiline_text(text)));
        }
        None => lines.push(format!(
            "{} {}",
            err_label,
            sanitize_multiline_text(&clean_error_text(&e.message))
        )),
    }
    if let Some(h) = &e.hint {
        lines.push(format!("{} {}", hint_label, sanitize_multiline_text(h)));
    }
    lines
}

/// Print an error to stderr with native ANSI styling when stderr is an interactive TTY
/// and `plain` is false.
pub fn print_error_styled(e: &CliError, json_mode: bool, plain: bool) {
    let mut stderr = std::io::stderr().lock();
    if json_mode {
        let _ = writeln!(
            stderr,
            "{}",
            serde_json::to_string_pretty(&e.envelope()).unwrap_or_default()
        );
        return;
    }
    let out = Out::new(false);
    let paint = crate::tui::inline::Paint::for_stderr(&out, plain);
    for line in format_error_lines(e, paint) {
        let _ = writeln!(stderr, "{line}");
    }
}

/// 4820 -> "4,820".
pub fn thousands(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let mut out = String::from(if n < 0 { "-" } else { "" });
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// 125_754 -> "123 KB" (binary units, as `ls -h` and `du -h` print them).
pub fn bytes(n: i64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n.max(0) as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 || v >= 100.0 {
        format!("{:.0} {}", v, UNITS[i])
    } else {
        format!("{:.1} {}", v, UNITS[i])
    }
}

/// Comma-joined display values (enum lists such as scopes or adapters).
pub fn join<T: std::fmt::Display>(items: &[T]) -> String {
    items.iter().map(T::to_string).collect::<Vec<_>>().join(",")
}

/// 1_100_000 -> "1.1M".
pub fn compact(n: i64) -> String {
    let f = n as f64;
    if f >= 1e9 {
        format!("{:.1}B", f / 1e9)
    } else if f >= 1e6 {
        format!("{:.1}M", f / 1e6)
    } else if f >= 1e3 {
        format!("{:.1}k", f / 1e3)
    } else {
        n.to_string()
    }
}

pub fn usd(x: f64) -> String {
    if x != 0.0 && x.abs() < 0.01 {
        format!("${:.4}", x)
    } else {
        format!("${:.2}", x)
    }
}

pub fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

pub fn opt<T: ToString>(v: &Option<T>) -> String {
    v.as_ref()
        .map(|x| x.to_string())
        .unwrap_or_else(|| "-".into())
}

/// Format a float compactly (`0.0005` -> `5.0e-4`, `1.2345` -> `1.234`).
pub fn num(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else if x.abs() < 1e-3 || x.abs() >= 1e6 {
        format!("{:.1e}", x)
    } else {
        let s = format!("{:.4}", x);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// "2026-11-27T10:00:00.000Z" -> "2026-11-27 10:00".
pub fn when(ts: &str) -> String {
    if ts.len() >= 16 && ts.as_bytes().get(10) == Some(&b'T') {
        format!("{} {}", &ts[..10], &ts[11..16])
    } else if ts.is_empty() {
        "-".into()
    } else {
        ts.to_string()
    }
}

/// Detail text shown to humans when an interactive trainer is parked (`Paused ($0/hr)`).
pub const PARKED_DETAIL: &str = "Idle — state saved, no GPU held; resumes on next op";

/// Human-friendly trainer status label for tables and summaries.
/// Raw JSON / API enum values remain `"parked"`.
pub fn trainer_status_label(status: &TrainerStatus) -> String {
    match status {
        TrainerStatus::Parked => "Paused ($0/hr)".into(),
        other => other.as_str().to_string(),
    }
}

/// Human-friendly trainer status for detail views (`get` / `inspect`),
/// including idle detail text when parked and any queue message.
pub fn trainer_status_detail(status: &TrainerStatus, queue_message: Option<&str>) -> String {
    let mut s = match status {
        TrainerStatus::Parked => format!("Paused ($0/hr) — {}", PARKED_DETAIL),
        other => other.as_str().to_string(),
    };
    if let Some(m) = queue_message {
        s = format!("{} ({})", s, m);
    }
    s
}

/// Mask a secret for display: `grad_abcd…wxyz`.
pub fn mask(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.len() <= 12 {
        return "****".into();
    }
    let head: String = chars[..8].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{}…{}", head, tail)
}

pub(crate) fn write_csv_row<'a>(
    out: &mut impl Write,
    fields: impl IntoIterator<Item = &'a str>,
) -> std::io::Result<()> {
    for (index, field) in fields.into_iter().enumerate() {
        if index != 0 {
            out.write_all(b",")?;
        }
        if field.contains([',', '"', '\r', '\n']) {
            write!(out, "\"{}\"", field.replace('"', "\"\""))?;
        } else {
            out.write_all(field.as_bytes())?;
        }
    }
    out.write_all(b"\r\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_formats() {
        assert_eq!(thousands(4820), "4,820");
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(thousands(12), "12");
        assert_eq!(bytes(440), "440 B");
        assert_eq!(bytes(125_754), "123 KB");
        assert_eq!(bytes(4_277_107), "4.1 MB");
        assert_eq!(compact(1_100_000), "1.1M");
        assert_eq!(compact(950), "950");
        assert_eq!(compact(12_300), "12.3k");
        assert_eq!(compact(2_000_000_000), "2.0B");
        assert_eq!(usd(1.234), "$1.23");
        assert_eq!(usd(0.0012), "$0.0012");
        assert_eq!(pct(0.912), "91.2%");
        assert_eq!(num(0.0005), "5.0e-4");
        assert_eq!(num(1.23456), "1.2346");
        assert_eq!(num(2.0), "2");
        assert_eq!(num(0.0), "0");
        assert_eq!(when("2026-11-27T10:00:00.000Z"), "2026-11-27 10:00");
        assert_eq!(when(""), "-");
        assert_eq!(mask("grad_1234567890abcdef"), "grad_123…cdef");
        assert_eq!(mask("short"), "****");
        assert_eq!(opt(&Some(3)), "3");
        assert_eq!(opt::<u8>(&None), "-");
        assert_eq!(
            trainer_status_label(&TrainerStatus::Parked),
            "Paused ($0/hr)"
        );
        assert_eq!(trainer_status_label(&TrainerStatus::Ready), "ready");
        assert_eq!(
            trainer_status_detail(&TrainerStatus::Parked, None),
            "Paused ($0/hr) — Idle — state saved, no GPU held; resumes on next op"
        );
        assert_eq!(
            trainer_status_detail(&TrainerStatus::Queued, Some("waiting for GPU")),
            "queued (waiting for GPU)"
        );
    }

    #[test]
    fn overlapping_json_listings_skip_only_notices_already_printed() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("unstarted.json");
        std::fs::write(&source, "{}").unwrap();
        let marker = dir.path().join("step-notice");
        let first = Out::new(true);
        let second = Out::new(true);
        let failed = Out::new(true);
        failed.warn_once(&source, marker.clone(), "sync run A".into());
        failed.write_envelope(&(), &mut [][..]); // Broken output must not consume the notice.
        assert!(!marker.exists());
        first.warn_once(&source, marker.clone(), "sync run A".into());
        second.warn_once(&source, marker.clone(), "sync run A".into());
        let completed = tempfile::tempdir().unwrap();
        let receipt = completed.path().join("state.json");
        std::fs::write(&receipt, "{}").unwrap();
        second.warn_once(
            &receipt,
            completed.path().join("step-notice"),
            "already synced".into(),
        );
        // Sync removes the receipt but keeps expired checkpoint data.
        std::fs::create_dir(completed.path().join("expired")).unwrap();
        std::fs::remove_file(receipt).unwrap();
        second.warn("ordinary warning");
        second.warn_once(&source, dir.path().join("other"), "sync run B".into());
        let render = |out: &Out| {
            let mut bytes = Vec::new();
            out.write_envelope(&(), &mut bytes);
            serde_json::from_slice::<Value>(&bytes).unwrap()
        };
        assert!(!marker.exists());
        assert_eq!(render(&first)["warnings"], json!(["sync run A"]));
        assert_eq!(
            render(&second)["warnings"],
            json!(["ordinary warning", "sync run B"])
        );
    }

    #[test]
    fn error_envelope_shape() {
        let mut e = CliError::usage("bad").hint("do x");
        e.data = Some(json!({"a": 1}));
        let env = e.envelope();
        assert_eq!(env["ok"], false);
        assert_eq!(env["error"]["code"], "usage_error");
        assert_eq!(env["error"]["exit_code"], 2);
        assert_eq!(env["error"]["hint"], "do x");
        assert_eq!(env["error"]["details"]["a"], 1);
        assert!(env["error"]["status"].is_null());
    }

    #[test]
    fn actionable_sdk_error_hints() {
        let api = |status: u16, code: &str| {
            Box::new(grad_sdk::ApiErrorBody {
                status,
                code: code.into(),
                title: "err".into(),
                detail: "detail".into(),
                request_id: None,
                errors: None,
                method: "POST".into(),
                url: "http://127.0.0.1:18787/v1/x".into(),
                retry_after: None,
                problem: None,
            })
        };

        let conn_local = CliError::from(SdkError::Connection {
            method: "GET".into(),
            url: "http://127.0.0.1:18787/v1/models".into(),
            cause: "refused".into(),
        });
        assert!(conn_local
            .hint
            .as_deref()
            .unwrap()
            .contains("grad --profile local ui"));

        let conn_remote = CliError::from(SdkError::Connection {
            method: "GET".into(),
            url: "https://grad.example.com/v1/models".into(),
            cause: "dns".into(),
        });
        assert!(conn_remote.hint.as_deref().unwrap().contains("grad doctor"));

        let auth = CliError::from(SdkError::Authentication(api(401, "unauthorized")));
        assert_eq!(auth.exit, EXIT_AUTH);
        assert!(auth.hint.as_deref().unwrap().contains("grad login"));

        let expired = CliError::from(SdkError::Api(api(410, "checkpoint_expired")));
        assert!(expired
            .hint
            .as_deref()
            .unwrap()
            .contains("grad checkpoints update"));

        let uncal = CliError::from(SdkError::Validation(api(422, "uncalibrated_model")));
        assert!(uncal.hint.as_deref().unwrap().contains("--lr"));

        let modality = CliError::from(SdkError::Validation(api(422, "unsupported_modality")));
        assert!(modality
            .hint
            .as_deref()
            .unwrap()
            .contains("grad models list"));

        let sample_only = CliError::from(SdkError::Validation(api(422, "sample_only_trainer")));
        assert!(sample_only
            .hint
            .as_deref()
            .unwrap()
            .contains("mode='train'"));

        let name_taken = CliError::from(SdkError::Conflict(api(409, "model_name_taken")));
        assert!(name_taken.hint.as_deref().unwrap().contains("--model"));

        let mut legacy_taken_body = api(409, "conflict");
        legacy_taken_body.detail =
            "Another workspace in this organization has a model with this name.".into();
        let legacy_taken = CliError::from(SdkError::Conflict(legacy_taken_body));
        assert!(legacy_taken.hint.as_deref().unwrap().contains("--model"));

        let not_servable =
            CliError::from(SdkError::Validation(api(422, "base_model_not_servable")));
        assert!(not_servable
            .hint
            .as_deref()
            .unwrap()
            .contains("grad artifacts download"));

        let queue = CliError::from(SdkError::QueueLimit(api(429, "queue_limit")));
        assert!(queue.hint.as_deref().unwrap().contains("grad runs cancel"));
    }

    #[test]
    fn unknown_error_text_parses_structured_payloads_and_falls_back_cleanly() {
        assert_eq!(
            clean_error_text(r#"{"error":{"message":"Quota exceeded"}}"#),
            "Quota exceeded"
        );
        assert_eq!(
            clean_error_text(r#"{"error":"invalid_grant","error_description":"Token expired"}"#),
            "Token expired"
        );
        assert_eq!(
            clean_error_text(r#"upstream failed: {"detail":"bad gateway"}"#),
            "upstream failed: bad gateway"
        );
        assert_eq!(
            clean_error_text("<html><head><title>504 Gateway Timeout</title></head></html>"),
            "504 Gateway Timeout"
        );
        // Unstructured errors fall back verbatim.
        assert_eq!(
            clean_error_text("something unexpected happened"),
            "something unexpected happened"
        );
    }

    #[test]
    fn known_errors_omit_bracketed_http_context_while_unknown_errors_keep_it() {
        let mk = |status: u16, code: &str, detail: &str| {
            Box::new(grad_sdk::ApiErrorBody {
                status,
                code: code.into(),
                title: "err".into(),
                detail: detail.into(),
                request_id: Some("req_abc".into()),
                errors: None,
                method: "POST".into(),
                url: "https://api.gradiated.com/v1/deployments/models/yoda/versions".into(),
                retry_after: None,
                problem: None,
            })
        };

        let known = CliError::from(SdkError::Conflict(mk(
            409,
            "model_name_taken",
            "Another workspace in this organization already has a model with this name.",
        )));
        let rendered_known =
            format_error_lines(&known, crate::tui::inline::Paint::plain()).join("\n");
        assert!(!rendered_known.contains("(409"), "{rendered_known}");
        assert!(!rendered_known.contains("request_id"), "{rendered_known}");
        assert!(rendered_known.contains("hint:"), "{rendered_known}");

        let unknown = CliError::from(SdkError::NotFound(mk(
            404,
            "artifact_not_found",
            "Artifact 'missing@latest' not found.",
        )));
        let rendered_unknown =
            format_error_lines(&unknown, crate::tui::inline::Paint::plain()).join("\n");
        assert!(
            rendered_unknown.contains("(404 artifact_not_found from POST "),
            "{rendered_unknown}"
        );
        assert!(
            rendered_unknown.contains("request_id req_abc"),
            "{rendered_unknown}"
        );

        let server = CliError::from(SdkError::Server(mk(
            503,
            "cloud_auth_unavailable",
            "Gradiated Cloud authentication unavailable.",
        )));
        let rendered_server =
            format_error_lines(&server, crate::tui::inline::Paint::plain()).join("\n");
        assert!(
            rendered_server.contains("(503 cloud_auth_unavailable from POST "),
            "{rendered_server}"
        );

        let ansi_err = CliError::from(SdkError::Api(mk(
            418,
            "weird",
            "\x1b[31mfake\x1b[0m\rspoof",
        )));
        let rendered_ansi =
            format_error_lines(&ansi_err, crate::tui::inline::Paint::plain()).join("\n");
        assert!(!rendered_ansi.contains('\x1b'), "{rendered_ansi:?}");
        assert!(!rendered_ansi.contains('\r'), "{rendered_ansi:?}");
        assert!(rendered_ansi.contains("fake spoof"), "{rendered_ansi:?}");
    }

    #[test]
    fn server_error_feedback_hint_scoped_to_gradiated_cloud_and_unexpected_codes() {
        let mk_url = |url: &str, status: u16, code: &str| {
            Box::new(grad_sdk::ApiErrorBody {
                status,
                code: code.into(),
                title: "err".into(),
                detail: "detail".into(),
                request_id: None,
                errors: None,
                method: "POST".into(),
                url: url.into(),
                retry_after: None,
                problem: None,
            })
        };

        // Self-hosted and local servers never suggest reporting to Gradiated.
        let local = CliError::from(SdkError::Server(mk_url(
            "http://127.0.0.1:18787/v1/runs",
            500,
            "internal_error",
        )));
        assert!(local.hint.is_none());

        let self_hosted = CliError::from(SdkError::Server(mk_url(
            "https://grad.example.com/v1/runs",
            500,
            "internal_error",
        )));
        assert!(self_hosted.hint.is_none());

        // Transient infrastructure codes on Cloud do not attach the feedback hint.
        for code in [
            "database_unavailable",
            "storage_unavailable",
            "service_unavailable",
        ] {
            let transient = CliError::from(SdkError::Server(mk_url(
                "https://api.gradiated.com/v1/runs",
                503,
                code,
            )));
            assert!(
                transient.hint.is_none(),
                "expected no feedback hint for {code}"
            );
        }

        // Unexpected 5xx on Gradiated Cloud attaches the feedback hint (unless telemetry is disabled).
        let cloud_500 = CliError::from(SdkError::Server(mk_url(
            "https://api.gradiated.com/v1/runs",
            500,
            "internal_error",
        )));
        if crate::telemetry::feedback_disabled_reason().is_none() {
            assert!(cloud_500
                .hint
                .as_deref()
                .is_some_and(|h| h.contains("grad feedback")));
        } else {
            assert!(cloud_500.hint.is_none());
        }
    }
}
