//! Native execution never needs a Grad profile. Pass recipe contents via stdin.
use crate::output::{CliError, CliResult, Out};
use std::io::Write;
use std::process::{Command, Stdio};

pub fn run(out: &Out, request: serde_json::Value) -> CliResult {
    let mut cmd = if let Some(python) = std::env::var_os("GRAD_TRAINER_PYTHON") {
        Command::new(python)
    } else {
        let mut uv = Command::new("uv");
        uv.args([
            "run",
            "--no-project",
            "--no-config",
            "--python",
            "3.13",
            "python",
        ]);
        uv
    };
    cmd.args([
        "-I",
        "-c",
        include_str!("../assets/direct.py"),
        env!("CARGO_PKG_VERSION"),
        request["action"].as_str().unwrap_or_default(),
        if request["plan"] == true
            && !request["request"]["dataset"]
                .as_str()
                .unwrap_or_default()
                .starts_with("hf://")
        {
            "preview"
        } else {
            "runtime"
        },
    ]);
    if let Some(device) = request["device"].as_str() {
        cmd.env("GRAD_TRAINER_DEVICE", device);
    }
    if cfg!(debug_assertions) && std::env::var_os("GRAD_DIRECT_SOURCE").is_none() {
        cmd.env(
            "GRAD_DIRECT_SOURCE",
            concat!(env!("CARGO_MANIFEST_DIR"), "/.."),
        );
    }
    let foreground = matches!(request["action"].as_str(), Some("worker" | "serve"));
    if !foreground {
        cmd.stdout(Stdio::piped());
    }
    let mut child = cmd.stdin(Stdio::piped()).spawn().map_err(|e| {
        CliError::usage(format!(
            "Cannot start native training. Install uv or check GRAD_TRAINER_PYTHON ({e})"
        ))
    })?;
    let sent = child
        .stdin
        .take()
        .unwrap()
        .write_all(request.to_string().as_bytes());
    let result = child.wait_with_output()?;
    if !result.status.success() {
        return Err(if out.json {
            CliError::general(
                "runtime_failed",
                "Native runtime failed. See stderr for details.",
            )
        } else {
            CliError::silent_exit(result.status.code().unwrap_or(1))
        });
    }
    sent?;
    if foreground {
        return Ok(());
    }
    let data: serde_json::Value = serde_json::from_slice(&result.stdout).map_err(|e| {
        CliError::general(
            "runtime_output",
            format!("Invalid native runtime response ({e})"),
        )
    })?;
    if let Some(config) = data.get("resolved_config") {
        out.line(format!(
            "Local plan for {} on {}",
            config["name"].as_str().unwrap_or_default(),
            config["model"].as_str().unwrap_or_default()
        ));
        let device = &data["device"];
        let mut rows = vec![
            (
                "device",
                format!(
                    "{} · {}",
                    device["id"].as_str().unwrap_or_default(),
                    device["name"].as_str().unwrap_or_default()
                ),
            ),
            (
                "records",
                format!(
                    "{} train / {} eval",
                    config["split"]["train_records"], config["split"]["eval_records"]
                ),
            ),
            ("steps", data["estimated_steps"].to_string()),
            ("batch size", config["batch_size"].to_string()),
            ("learning rate", config["lr"].to_string()),
        ];
        if let Some(memory) = device["memory_gib"].as_f64() {
            rows.push(("GPU memory", format!("{memory:.1} GiB capacity")));
            if let Some(needed) = data["min_gpu_memory_gb"].as_f64() {
                rows.push(("estimated minimum", format!("{needed} GiB")));
            }
        }
        out.kv(&rows);
        if let Some(warnings) = data["warnings"].as_array() {
            for warning in warnings.iter().filter_map(|w| w.as_str()) {
                out.line(warning);
            }
        }
    } else {
        for key in ["artifact", "format", "sha256", "export", "repo"] {
            if let Some(value) = data[key].as_str() {
                out.line(format!("{key}  {value}"));
            }
        }
    }
    out.done(&data)
}
