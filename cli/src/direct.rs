//! Native execution never needs a Grad profile. Pass recipe contents via stdin.
use crate::output::{CliError, CliResult, Out};
use grad_runtime::Runtime;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Stdio;

/// Keep the same validated snapshot for preview and execution, even if the source changes.
fn prepare(out: &Out, args: &mut Value, dir: &Path) -> CliResult {
    let mut request = args["request"].take();
    let dataset = request["dataset"]
        .as_str()
        .ok_or_else(|| CliError::usage("A dataset is required"))?;
    let path = if dataset.starts_with("hf://") {
        let path = dir.join("dataset.jsonl");
        invoke(
            out,
            &json!({"action":"fetch", "dataset":dataset,"path":path,"device":"cpu"}),
        )?;
        path
    } else {
        Path::new(dataset).to_owned()
    };
    let records = crate::commands::data::read_records(&path)?;
    if args["qlora"] == true {
        let adapter = &mut request["recipe"]["adapter"];
        if adapter.is_null() {
            *adapter = json!({"kind":"lora"});
        }
        adapter["quantization"] = json!("nf4");
    }
    request["dataset"] = json!("local");
    args["resolved"] =
        grad_core::plan(&request, &records, 1).map_err(|e| CliError::usage(e.to_string()))?;
    if args["plan"] != true {
        let path = dir.join("records.json");
        let mut writer = BufWriter::new(File::create_new(&path)?);
        serde_json::to_writer(&mut writer, &records).map_err(std::io::Error::other)?;
        writer.flush()?;
        args["records_path"] = json!(path);
    }
    Ok(())
}

fn invoke(out: &Out, request: &Value) -> CliResult<Option<Value>> {
    let cache = crate::local::data_dir()?.join("runtime");
    let mode = if request["qlora"] == true {
        Runtime::Nf4
    } else if request["plan"] == true {
        Runtime::Preview
    } else {
        Runtime::Standard
    };
    let mut cmd = grad_runtime::command(&cache, request["device"].as_str(), mode)?;
    cmd.env(
        "GRAD_DEV_MODELS",
        std::env::var("GRAD_DEV_MODELS").unwrap_or_else(|_| "1".into()),
    );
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
        return Ok(None);
    }
    let data: serde_json::Value = serde_json::from_slice(&result.stdout).map_err(|e| {
        CliError::general(
            "runtime_output",
            format!("Invalid native runtime response ({e})"),
        )
    })?;
    Ok(Some(data))
}

pub fn device_info(out: &Out, selector: Option<&str>) -> CliResult<Value> {
    invoke(
        out,
        &json!({"action":"device", "device":selector, "plan":true}),
    )?
    .filter(|value| value["id"].is_string() && value["name"].is_string())
    .ok_or_else(|| CliError::general("runtime_output", "Missing device information"))
}

pub fn run(out: &Out, mut request: Value) -> CliResult {
    let snapshot;
    if request["action"] == "train" {
        snapshot = tempfile::tempdir()?;
        prepare(out, &mut request, snapshot.path())?;
    }
    let Some(data) = invoke(out, &request)? else {
        return Ok(());
    };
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
        if config["adapter"]["quantization"] == "nf4" {
            rows.push(("adapter", "QLoRA · NF4".into()));
        } else if let (Some(seconds), Some(cost)) = (
            data["estimated_duration_s"].as_i64(),
            data["estimated_cost_usd"].as_f64(),
        ) {
            rows.push((
                "Cloud estimate",
                format!(
                    "~{} · ~{}",
                    crate::commands::train::fmt_duration(seconds),
                    crate::output::usd(cost)
                ),
            ));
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
