//! Render download events independently of the model installer.
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};

pub async fn listen(stderr: tokio::process::ChildStderr, mode: String) {
    let mut lines = BufReader::new(stderr).lines();
    let mut bar = false;
    let mut phase = "runtime";
    loop {
        let line = match tokio::time::timeout(std::time::Duration::from_secs(10), lines.next_line())
            .await
        {
            Ok(Ok(Some(line))) => line,
            Ok(_) => break,
            Err(_) => {
                if mode == "json" {
                    eprintln!(
                        "{}",
                        serde_json::json!({"event":"runtime.heartbeat","phase":phase})
                    );
                } else if !bar {
                    eprintln!("Waiting for {phase}…");
                }
                continue;
            }
        };
        let Some(payload) = line.strip_prefix("GRAD_EVENT ") else {
            continue;
        };
        let Ok(event) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        phase = match event["event"].as_str() {
            Some("download.completed" | "download.cached") => "model",
            Some("download.verifying") => "verification",
            _ => "download",
        };
        if mode == "json" {
            eprintln!("{event}");
            continue;
        }
        let state = event["event"].as_str().unwrap_or_default();
        let done = event["bytes"].as_f64().unwrap_or_default() / 1e9;
        let total = event["total_bytes"].as_f64().unwrap_or_default() / 1e9;
        let model = event["model"].as_str().unwrap_or_default();
        if bar && state != "download.progress" {
            eprintln!();
            bar = false;
        }
        match state {
            "download.started" => {
                let destination = event["destination"].as_str().unwrap_or_default();
                let remaining = total - done;
                eprintln!("Local · {model}\n{total:.2} GB total · {done:.2} GB cached · {remaining:.2} GB to download");
                eprintln!("{destination}");
                if mode == "tty" && remaining > 0. {
                    eprintln!("Ctrl+C to pause. Repeat the command to resume.");
                }
            }
            "download.progress" if total > 0. => {
                let speed = event["bytes_per_second"].as_f64().unwrap_or_default() / 1e6;
                let eta = event["eta_seconds"]
                    .as_u64()
                    .map(|t| format!(" · {t}s left"))
                    .unwrap_or_default();
                let pct = (done / total).clamp(0., 1.);
                let stats = format!(
                    "{:3.0}%  {done:.2}/{total:.2} GB  {speed:.1} MB/s{eta}",
                    pct * 100.
                );
                if mode == "tty" {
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
                    bar = true;
                } else {
                    eprintln!("{stats}")
                }
            }
            "download.verifying" if done == total => eprintln!("Verifying model…"),
            "download.cached" => eprintln!("Local · {model} cached"),
            "download.completed" => eprintln!("Model ready · {total:.2} GB cached"),
            _ => {}
        }
    }
    if bar {
        eprintln!()
    }
}
