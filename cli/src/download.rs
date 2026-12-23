//! Render download events independently of the model installer.
use serde::Deserialize;
use std::io::IsTerminal;
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Plain,
    Json,
    Tty,
}

pub fn mode(ctx: &crate::commands::Ctx) -> Mode {
    if ctx.global.plain && !ctx.out.json && !ctx.global.non_interactive {
        Mode::Plain
    } else if ctx.global.is_non_interactive()
        || !std::io::stdout().is_terminal()
        || !std::io::stderr().is_terminal()
    {
        Mode::Json
    } else {
        Mode::Tty
    }
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
enum State {
    #[serde(rename = "download.waiting")]
    Waiting,
    #[serde(rename = "download.started")]
    Started,
    #[serde(rename = "download.progress")]
    Progress,
    #[serde(rename = "download.verifying")]
    Verifying,
    #[serde(rename = "download.completed")]
    Completed,
    #[serde(rename = "download.cached")]
    Cached,
    #[serde(rename = "download.cancelled")]
    Cancelled,
    #[serde(rename = "download.failed")]
    Failed,
}

#[derive(Deserialize)]
struct Event {
    event: State,
    model: String,
    bytes: Option<u64>,
    total_bytes: Option<u64>,
    bytes_per_second: Option<u64>,
    eta_seconds: Option<u64>,
    destination: Option<String>,
}

/// Render cached and received bytes together. Rate only covers this transfer.
pub(crate) fn progress(
    mode: Mode,
    done: f64,
    total: f64,
    bytes_per_second: u64,
    eta_seconds: Option<u64>,
) {
    let speed = bytes_per_second as f64 / 1e6;
    let eta = eta_seconds
        .map(|t| format!(" · {t}s left"))
        .unwrap_or_default();
    let pct = (done / total).clamp(0., 1.);
    let stats = format!(
        "{:3.0}%  {done:.2}/{total:.2} GB  {speed:.1} MB/s{eta}",
        pct * 100.
    );
    if mode != Mode::Tty {
        eprintln!("{stats}");
        return;
    }
    let cols = crossterm::terminal::size().unwrap_or((80, 24)).0 as usize;
    let width = cols.saturating_sub(stats.len() + 5).min(32);
    let n = (pct * width as f64) as usize;
    if width == 0 {
        eprint!("\r\x1b[2K{:3.0}%  {done:.2} GB", pct * 100.);
    } else {
        eprint!(
            "\r\x1b[2K{}{}  {stats}",
            "█".repeat(n),
            "░".repeat(width - n)
        );
    }
}

pub async fn listen(stderr: tokio::process::ChildStderr, mode: Mode) -> Option<&'static str> {
    let mut diagnostic = None;
    let mut lines = BufReader::new(stderr).lines();
    let mut bar = false;
    let mut phase = "runtime";
    let mut announced = None;
    loop {
        let line = match tokio::time::timeout(std::time::Duration::from_secs(10), lines.next_line())
            .await
        {
            Ok(Ok(Some(line))) => line,
            Ok(_) => break,
            Err(_) => {
                if mode == Mode::Json {
                    eprintln!(
                        "{}",
                        serde_json::json!({"event":"runtime.heartbeat","phase":phase})
                    );
                } else if !bar && announced != Some(phase) {
                    announced = Some(phase);
                    eprintln!("Waiting for {phase}…");
                }
                continue;
            }
        };
        let Some(payload) = line.strip_prefix("GRAD_EVENT ") else {
            diagnostic = update_diagnostic(diagnostic, &line);
            continue;
        };
        let Ok(event) = serde_json::from_str::<Event>(payload) else {
            continue;
        };
        diagnostic = None;
        let state = event.event;
        phase = match state {
            State::Waiting => "model lock",
            State::Completed | State::Cached => "model",
            State::Verifying => "verification",
            _ => "download",
        };
        if mode == Mode::Json {
            // Preserve additive runtime fields that the terminal doesn't render.
            eprintln!("{payload}");
            continue;
        }
        let done = event.bytes.unwrap_or_default() as f64 / 1e9;
        let total = event.total_bytes.unwrap_or_default() as f64 / 1e9;
        let model = event.model;
        if bar && state != State::Progress {
            eprintln!();
            bar = false;
        }
        match state {
            State::Waiting => {
                announced = Some(phase);
                eprintln!("Waiting for another operation on {model}…");
            }
            State::Started => {
                let destination = event.destination.as_deref().unwrap_or_default();
                let remaining = total - done;
                eprintln!("Local · {model}\n{total:.2} GB total · {done:.2} GB cached · {remaining:.2} GB to download");
                eprintln!("{destination}");
                if mode == Mode::Tty && remaining > 0. {
                    eprintln!("Ctrl+C to pause. Repeat the command to resume.");
                }
            }
            State::Progress if total > 0. => {
                progress(
                    mode,
                    done,
                    total,
                    event.bytes_per_second.unwrap_or_default(),
                    event.eta_seconds,
                );
                bar = mode == Mode::Tty;
            }
            State::Verifying if done == total => eprintln!("Verifying model…"),
            State::Cached => eprintln!("Local · {model} cached"),
            State::Completed => eprintln!("Model ready · {total:.2} GB cached"),
            _ => {}
        }
    }
    if bar {
        eprintln!()
    }
    diagnostic
}

fn runtime_diagnostic(line: &str) -> Option<&'static str> {
    // Never forward raw subprocess output. It can contain prompts or credentials.
    let line = line.to_ascii_lowercase();
    match () {
        _ if line.contains("out of memory") || line.contains("memoryerror") => {
            Some("Out of memory. Try a smaller model or free device memory.")
        }
        _ if line.contains("no space left") => Some("Insufficient disk space for the runtime."),
        _ if line.contains("modulenotfounderror") || line.contains("importerror") => {
            Some("Python dependency missing or incompatible. Check GRAD_TRAINER_PYTHON.")
        }
        _ if line.contains("no solution found") || line.contains("failed to resolve") => {
            Some("uv could not resolve the runtime dependencies.")
        }
        _ if line.contains("failed to download") || line.contains("failed to fetch") => {
            Some("Runtime download failed. Check connectivity and available disk space.")
        }
        _ if line.contains("permission denied") => {
            Some("Permission denied accessing runtime files.")
        }
        _ => None,
    }
}

fn update_diagnostic(previous: Option<&'static str>, line: &str) -> Option<&'static str> {
    let text = line.trim();
    if text.is_empty() || text.starts_with("Caused by:") || text.starts_with("╰") {
        return previous;
    }
    if text.starts_with("except ") || text.to_ascii_lowercase().contains("warning:") {
        return None;
    }
    let continuation = line.starts_with(char::is_whitespace);
    runtime_diagnostic(text).or(if continuation { previous } else { None })
}

#[test]
fn diagnostic_survives_causes_but_not_an_unrelated_traceback() {
    let reason = update_diagnostic(None, "error: Failed to fetch");
    assert!(reason.is_some());
    assert_eq!(update_diagnostic(reason, "Segmentation fault"), None);
    assert_eq!(update_diagnostic(None, "    except ImportError:"), None);
    assert_eq!(update_diagnostic(reason, "╰─▶ unexpected EOF"), reason);
    assert_eq!(
        update_diagnostic(reason, "  Caused by: unexpected EOF"),
        reason
    );
    assert_eq!(
        update_diagnostic(reason, "Traceback (most recent call last):"),
        None
    );
    assert_eq!(
        update_diagnostic(None, "Warning: optional ImportError"),
        None
    );
}
