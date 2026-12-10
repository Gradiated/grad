//! Shared inline terminal styling and live progress helpers for commands that
//! stay on the primary screen (`grad datasets import`, `grad train --plan`,
//! post-run summaries, `grad deploy`).
//!
//! Uses only the terminal's native ANSI palette (no painted background, dimmed
//! secondary text, cyan accent, green success, yellow warnings/env vars, red
//! errors) so light and dark themes both work cleanly.
//!
//! - `--plain` or `GRAD_NO_TUI=1` disables inline spinners and ANSI styling for
//!   plain line-oriented output.
//! - `NO_COLOR=1` disables ANSI colors while keeping layout and inline progress.
//! - `--json`, `TERM=dumb`, and non-TTY streams disable both color and spinners.

use std::fmt::Display;
use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossterm::terminal;
use tokio::sync::watch;
use unicode_width::UnicodeWidthChar;

use crate::output::{thousands, Out};

const SPINNER_FRAMES: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];
const SPINNER_INTERVAL: Duration = Duration::from_millis(80);

/// Whether `NO_COLOR` is set to a non-empty value.
pub fn no_color() -> bool {
    std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
}

fn term_supports_ansi() -> bool {
    std::env::var("TERM").map_or(true, |t| t != "dumb")
}

/// Whether transient single-line spinner / progress animations should render on stderr.
///
/// Requires both stdout and stderr to be interactive terminals so piped invocations
/// (`grad ... | cat`) fall back to plain line-oriented output as documented.
pub fn spinner_enabled(out: &Out, plain: bool) -> bool {
    spinner_enabled_for(
        out.json,
        plain,
        out.tty,
        std::io::stderr().is_terminal(),
        term_supports_ansi(),
    )
}

fn spinner_enabled_for(
    json: bool,
    plain: bool,
    stdout_tty: bool,
    stderr_tty: bool,
    ansi_term: bool,
) -> bool {
    !json && !plain && stdout_tty && stderr_tty && ansi_term
}

/// Native-ANSI text styler. When `color` is false every method returns plain text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Paint {
    pub color: bool,
}

impl Paint {
    #[cfg(test)]
    pub const fn plain() -> Self {
        Self { color: false }
    }

    #[cfg(test)]
    pub const fn colored() -> Self {
        Self { color: true }
    }

    pub fn for_out(out: &Out, plain: bool) -> Self {
        Self {
            color: !out.json && !plain && out.tty && !no_color() && term_supports_ansi(),
        }
    }

    pub fn for_stderr(out: &Out, plain: bool) -> Self {
        Self {
            color: !out.json
                && !plain
                && std::io::stderr().is_terminal()
                && !no_color()
                && term_supports_ansi(),
        }
    }

    fn wrap(&self, code: &str, s: impl Display) -> String {
        if self.color {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }

    pub fn bold(&self, s: impl Display) -> String {
        self.wrap("1", s)
    }

    pub fn white_bold(&self, s: impl Display) -> String {
        self.wrap("1;97", s)
    }

    pub fn dim(&self, s: impl Display) -> String {
        self.wrap("2", s)
    }

    pub fn green(&self, s: impl Display) -> String {
        self.wrap("32", s)
    }

    pub fn green_bold(&self, s: impl Display) -> String {
        self.wrap("1;32", s)
    }

    pub fn cyan(&self, s: impl Display) -> String {
        self.wrap("36", s)
    }

    pub fn cyan_bold(&self, s: impl Display) -> String {
        self.wrap("1;36", s)
    }

    pub fn yellow(&self, s: impl Display) -> String {
        self.wrap("33", s)
    }

    pub fn red(&self, s: impl Display) -> String {
        self.wrap("31", s)
    }
}

/// Format aligned, 4-space-indented `key  value` lines with dimmed keys.
pub fn kv_lines(rows: &[(&str, String)], paint: Paint) -> Vec<String> {
    let width = rows
        .iter()
        .map(|(k, _)| k.chars().count())
        .max()
        .unwrap_or(0);
    rows.iter()
        .map(|(k, v)| {
            let pad = " ".repeat(width.saturating_sub(k.chars().count()));
            format!("    {}{}  {}", paint.dim(k), pad, v)
        })
        .collect()
}

/// Render a horizontal progress bar using the same `━` / `─` glyphs as the run TUI.
pub fn progress_bar(done: i64, total: i64, width: usize, paint: Paint) -> String {
    let total = total.max(1);
    let frac = (done.max(0) as f64 / total as f64).clamp(0.0, 1.0);
    let mut filled = (frac * width as f64).round() as usize;
    if done > 0 && filled == 0 && width > 0 {
        filled = 1;
    }
    filled = filled.min(width);
    let empty = width.saturating_sub(filled);
    format!(
        "{}{}",
        paint.cyan("━".repeat(filled)),
        paint.dim("─".repeat(empty))
    )
}

/// Format `done/total` with a dimmed `/total` denominator.
pub fn progress_fraction(done: i64, total: i64, paint: Paint) -> String {
    format!(
        "{}{}",
        thousands(done),
        paint.dim(format!("/{}", thousands(total)))
    )
}

/// Highlight a curl snippet for interactive terminals without changing copy-paste text.
pub fn highlight_curl(curl: &str, model: &str, paint: Paint) -> String {
    if !paint.color {
        return curl.to_string();
    }
    let colored_model = paint.cyan(model);
    let colored_key = paint.yellow("$GRADIATED_API_KEY");
    curl.lines()
        .map(|line| {
            let mut out = if let Some(rest) = line.strip_prefix("  -H ") {
                format!("  {} {}", paint.dim("-H"), rest)
            } else if let Some(rest) = line.strip_prefix("  -d ") {
                format!("  {} {}", paint.dim("-d"), rest)
            } else if let Some(rest) = line.strip_prefix("  --data-binary ") {
                format!("  {} {}", paint.dim("--data-binary"), rest)
            } else {
                line.to_string()
            };
            if out.contains("$GRADIATED_API_KEY") {
                out = out.replace("$GRADIATED_API_KEY", &colored_key);
            }
            if !model.is_empty() {
                let compact = format!("\"model\":\"{model}\"");
                let spaced = format!("\"model\": \"{model}\"");
                if out.contains(&compact) {
                    out = out.replace(&compact, &format!("\"model\":\"{colored_model}\""));
                } else if out.contains(&spaced) {
                    out = out.replace(&spaced, &format!("\"model\": \"{colored_model}\""));
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Consume an escape sequence after `\x1b` has been read.
/// Returns `Some(sgr_seq)` if `preserve_sgr` is true and the sequence is a complete SGR
/// (`ESC [ <0-9;>* m`); otherwise drops the sequence and returns `None`.
fn consume_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    preserve_sgr: bool,
) -> Option<String> {
    match chars.peek().copied() {
        Some('[') => {
            chars.next();
            let mut seq = String::from("\x1b[");
            let mut sgr_params = true;
            let mut completed_sgr = false;
            for sc in chars.by_ref() {
                seq.push(sc);
                if ('@'..='~').contains(&sc) {
                    completed_sgr = sc == 'm' && sgr_params;
                    break;
                }
                if !(sc.is_ascii_digit() || sc == ';') {
                    sgr_params = false;
                }
            }
            if preserve_sgr && completed_sgr {
                Some(seq)
            } else {
                None
            }
        }
        Some(']') => {
            chars.next();
            while let Some(sc) = chars.next() {
                if sc == '\x07' {
                    break;
                }
                if sc == '\x1b' && chars.peek() == Some(&'\\') {
                    chars.next();
                    break;
                }
            }
            None
        }
        Some(_) => {
            chars.next();
            None
        }
        None => None,
    }
}

/// Strip ANSI/terminal escape sequences and collapse control characters from untrusted user or
/// server text before embedding it inside a styled single-line spinner label.
pub(crate) fn sanitize_inline_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            let _ = consume_escape(&mut chars, false);
        } else if matches!(c, '\r' | '\n' | '\t') {
            out.push(' ');
        } else if !c.is_control() {
            out.push(c);
        }
    }
    out
}

/// Collapse line breaks / non-SGR terminal controls and truncate to `max_cols` terminal display
/// columns while preserving complete ANSI SGR styling (resetting if truncated mid-style).
pub(crate) fn fit_single_line(text: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    let mut sanitized = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if let Some(sgr) = consume_escape(&mut chars, true) {
                sanitized.push_str(&sgr);
            }
        } else if matches!(c, '\r' | '\n' | '\t') {
            sanitized.push(' ');
        } else if !c.is_control() {
            sanitized.push(c);
        }
    }

    let visible = visible_width(&sanitized);
    if visible <= max_cols {
        return sanitized;
    }

    let limit = max_cols.saturating_sub(1);
    let mut out = String::with_capacity(sanitized.len());
    let mut seen = 0usize;
    let mut has_ansi = false;
    let mut chars = sanitized.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if let Some(sgr) = consume_escape(&mut chars, true) {
                has_ansi = true;
                out.push_str(&sgr);
            }
        } else {
            let w = c.width().unwrap_or(0);
            if seen + w <= limit {
                out.push(c);
                seen += w;
            } else {
                break;
            }
        }
    }
    if has_ansi {
        out.push_str("\x1b[0m");
    }
    out.push('…');
    out
}

fn visible_width(text: &str) -> usize {
    let mut width = 0usize;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            let _ = consume_escape(&mut chars, false);
        } else {
            width += c.width().unwrap_or(0);
        }
    }
    width
}

fn spinner_max_msg_cols() -> usize {
    // Prefix is `"  ⠋ "` (4 columns); leave 1 trailing column so the cursor never auto-wraps.
    let cols = terminal::size().map(|(w, _)| w as usize).unwrap_or(80);
    cols.saturating_sub(5)
}

/// A transient single-line spinner on stderr that clears itself cleanly on finish or drop.
///
/// The active flag and all stderr writes/clears are serialized under one `Mutex` so a
/// background tick can never overwrite the final cleared line or subsequent stdout output.
pub struct Spinner {
    active: Arc<Mutex<bool>>,
    tx: Option<watch::Sender<String>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Spinner {
    /// Start an animated spinner when stderr is an interactive terminal; returns a silent
    /// no-op handle in `--json`, `--plain`, or non-TTY environments.
    pub fn start(out: &Out, plain: bool, message: impl Into<String>) -> Self {
        if !spinner_enabled(out, plain) {
            return Self {
                active: Arc::new(Mutex::new(false)),
                tx: None,
                task: None,
            };
        }
        let paint = Paint::for_stderr(out, plain);
        let initial = message.into();
        let active = Arc::new(Mutex::new(true));
        let (tx, rx) = watch::channel(initial.clone());

        write_spinner_line_locked(&active, SPINNER_FRAMES[0], &initial, paint);

        let guard = active.clone();
        let task = tokio::spawn(async move {
            let mut tick = tokio::time::interval(SPINNER_INTERVAL);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            // First tick fires immediately; we already drew frame 0.
            tick.tick().await;
            let mut idx = 1usize;
            let mut rx = rx;
            loop {
                tokio::select! {
                    _ = tick.tick() => {
                        let msg = rx.borrow().clone();
                        if !write_spinner_line_locked(
                            &guard,
                            SPINNER_FRAMES[idx % SPINNER_FRAMES.len()],
                            &msg,
                            paint,
                        ) {
                            break;
                        }
                        idx = idx.wrapping_add(1);
                    }
                    changed = rx.changed() => {
                        if changed.is_err() {
                            break;
                        }
                        let msg = rx.borrow().clone();
                        if !write_spinner_line_locked(
                            &guard,
                            SPINNER_FRAMES[idx % SPINNER_FRAMES.len()],
                            &msg,
                            paint,
                        ) {
                            break;
                        }
                    }
                }
            }
        });

        Self {
            active,
            tx: Some(tx),
            task: Some(task),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.lock().map(|g| *g).unwrap_or(false)
    }

    pub fn set_message(&self, message: impl Into<String>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(message.into());
        }
    }

    pub fn finish(mut self) {
        self.clear();
    }

    fn clear(&mut self) {
        self.tx.take();
        let was_active = {
            let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            let prev = *active;
            *active = false;
            if prev {
                let mut err = std::io::stderr().lock();
                let _ = write!(err, "\r\x1b[2K");
                let _ = err.flush();
            }
            prev
        };
        if let Some(task) = self.task.take() {
            if was_active {
                task.abort();
            }
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.clear();
    }
}

fn write_spinner_line_locked(active: &Mutex<bool>, frame: &str, msg: &str, paint: Paint) -> bool {
    let guard = active.lock().unwrap_or_else(|e| e.into_inner());
    if !*guard {
        return false;
    }
    let fitted = fit_single_line(msg, spinner_max_msg_cols());
    let mut err = std::io::stderr().lock();
    let _ = write!(err, "\r\x1b[2K  {} {}", paint.cyan(frame), fitted);
    let _ = err.flush();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_plain_emits_no_ansi_codes() {
        let p = Paint::plain();
        assert_eq!(p.bold("hello"), "hello");
        assert_eq!(p.dim("meta"), "meta");
        assert_eq!(p.green("ok"), "ok");
        assert_eq!(p.green_bold("0.3224"), "0.3224");
        assert_eq!(p.cyan("v1"), "v1");
        assert_eq!(p.cyan_bold("91.1%"), "91.1%");
        assert_eq!(p.yellow("warn"), "warn");
        assert_eq!(p.red("err"), "err");
    }

    #[test]
    fn paint_colored_wraps_with_native_ansi_sgr() {
        let p = Paint::colored();
        assert_eq!(p.bold("yoda"), "\x1b[1myoda\x1b[0m");
        assert_eq!(p.dim("source"), "\x1b[2msource\x1b[0m");
        assert_eq!(p.green("✓"), "\x1b[32m✓\x1b[0m");
        assert_eq!(p.green_bold("0.3224"), "\x1b[1;32m0.3224\x1b[0m");
        assert_eq!(p.cyan("v1"), "\x1b[36mv1\x1b[0m");
        assert_eq!(p.cyan_bold("91.1%"), "\x1b[1;36m91.1%\x1b[0m");
    }

    #[test]
    fn progress_bar_renders_proportional_filled_and_empty_segments() {
        let plain = Paint::plain();
        assert_eq!(progress_bar(0, 720, 10, plain), "──────────");
        assert_eq!(progress_bar(1, 720, 10, plain), "━─────────");
        assert_eq!(progress_bar(360, 720, 10, plain), "━━━━━─────");
        assert_eq!(progress_bar(720, 720, 10, plain), "━━━━━━━━━━");

        let colored = Paint::colored();
        let bar = progress_bar(80, 720, 20, colored);
        assert!(bar.contains("\x1b[36m━━\x1b[0m"));
        assert!(bar.contains("\x1b[2m──────────────────\x1b[0m"));
    }

    #[test]
    fn kv_lines_align_keys_and_indent_four_spaces() {
        let lines = kv_lines(
            &[
                ("source", "hf://dvgodoy/yoda_sentences (train)".into()),
                ("records", "720 imported · 0 dropped".into()),
                ("version", "v1".into()),
            ],
            Paint::plain(),
        );
        assert_eq!(
            lines,
            vec![
                "    source   hf://dvgodoy/yoda_sentences (train)",
                "    records  720 imported · 0 dropped",
                "    version  v1",
            ]
        );
    }

    #[test]
    fn highlight_curl_colors_flags_api_key_and_model_only_when_colored() {
        let curl = "curl https://api.gradiated.com/v1/chat/completions \\\n  -H \"Authorization: Bearer $GRADIATED_API_KEY\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{\"model\":\"acme/yoda\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'";
        assert_eq!(highlight_curl(curl, "acme/yoda", Paint::plain()), curl);

        let colored = highlight_curl(curl, "acme/yoda", Paint::colored());
        assert!(colored.contains("\x1b[2m-H\x1b[0m"));
        assert!(colored.contains("\x1b[2m-d\x1b[0m"));
        assert!(colored.contains("\x1b[33m$GRADIATED_API_KEY\x1b[0m"));
        assert!(colored.contains("\"model\":\"\x1b[36macme/yoda\x1b[0m\""));
    }

    #[test]
    fn fit_single_line_sanitizes_newlines_and_truncates_ansi_safely() {
        assert_eq!(
            fit_single_line("line1\nline2\r\tmore", 40),
            "line1 line2  more"
        );
        assert_eq!(fit_single_line("abcdefghij", 6), "abcde…");
        let styled = format!("Fetching {}", Paint::colored().dim("very-long-repo-name"));
        let fitted = fit_single_line(&styled, 16);
        assert_eq!(visible_width(&fitted), 16);
        assert!(fitted.ends_with("\x1b[0m…"), "{fitted:?}");
    }

    #[test]
    fn fit_single_line_strips_non_sgr_controls_and_preserves_sgr() {
        let evil = format!(
            "Uploading \x1b[2J\x1b[1A\x1b]0;title\x07file.jsonl {}",
            Paint::colored().dim("(1 KB)")
        );
        let fitted = fit_single_line(&evil, 60);
        assert!(!fitted.contains("\x1b[2J"), "{fitted:?}");
        assert!(!fitted.contains("\x1b[1A"), "{fitted:?}");
        assert!(!fitted.contains("\x1b]0;"), "{fitted:?}");
        assert!(fitted.contains("Uploading file.jsonl "), "{fitted:?}");
        assert!(fitted.contains("\x1b[2m(1 KB)\x1b[0m"), "{fitted:?}");

        assert_eq!(
            sanitize_inline_text("split\x1b[31mred\x1b[2J\x1b]0;x\x07\nline"),
            "splitred line"
        );
    }

    #[test]
    fn fit_single_line_truncates_double_width_cjk_by_display_columns() {
        let label = "Uploading データセット_トレーニング_サンプル.jsonl";
        assert!(visible_width(label) > 40);
        let fitted = fit_single_line(label, 25);
        assert!(
            visible_width(&fitted) <= 25,
            "width {} exceeded 25: {fitted:?}",
            visible_width(&fitted)
        );
        assert!(fitted.ends_with('…'), "{fitted:?}");
    }

    #[test]
    fn spinner_disabled_when_stdout_is_piped_even_if_stderr_is_tty() {
        assert!(spinner_enabled_for(false, false, true, true, true));
        assert!(!spinner_enabled_for(false, false, false, true, true));
        assert!(!spinner_enabled_for(false, false, true, false, true));
        assert!(!spinner_enabled_for(true, false, true, true, true));
        assert!(!spinner_enabled_for(false, true, true, true, true));
        assert!(!spinner_enabled_for(false, false, true, true, false));
    }
}
