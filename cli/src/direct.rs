//! Native execution never needs a Grad profile. Pass recipe contents via stdin.
use crate::commands::Ctx;
use crate::output::{CliError, CliResult};
use grad_runtime::Runtime;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Stdio;
use tokio::io::AsyncWriteExt;

/// Keep the same validated snapshot for preview and execution, even if the source changes.
async fn prepare(ctx: &Ctx, args: &mut Value, dir: &Path) -> CliResult<Runtime> {
    let mut request = args["request"].take();
    let dataset = request["dataset"]
        .as_str()
        .ok_or_else(|| CliError::usage("A dataset is required"))?;
    let remote = dataset.starts_with("hf://");
    let path = if remote {
        let path = dir.join("dataset.jsonl");
        // Fetch needs the training dependencies even for a CPU-only preview.
        invoke(
            ctx,
            &json!({
                "action": "fetch", "dataset": dataset, "path": path,
                "device": args["device"], "qlora": args["qlora"],
            }),
            Runtime::Standard,
        )
        .await?;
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
    let saved_rule = if let Some(previous) = args["resume"].as_str() {
        let path = Path::new(previous).join("plan.json");
        let bytes = std::fs::read(&path)
            .map_err(|e| CliError::usage(format!("Cannot read {} ({e})", path.display())))?;
        let saved: Value = serde_json::from_slice(&bytes)
            .map_err(|e| CliError::usage(format!("Invalid {} ({e})", path.display())))?;
        let rule = saved["resolved_config"]["rule_version"]
            .as_str()
            .ok_or_else(|| {
                CliError::usage(format!("Missing rule_version in {}", path.display()))
            })?;
        Some(rule.to_owned())
    } else {
        None
    };
    args["resolved"] = grad_core::plan_local(&request, &records, 1, saved_rule.as_deref())
        .map_err(|e| CliError::usage(e.to_string()))?;
    if let Some(tokens) = args["micro_batch_tokens"].as_u64() {
        args["resolved"]["resolved_config"]["micro_batch_tokens"] = json!(tokens);
    }
    if args["plan"] != true {
        let path = dir.join("records.json");
        let mut writer = BufWriter::new(File::create_new(&path)?);
        serde_json::to_writer(&mut writer, &records).map_err(std::io::Error::other)?;
        writer.flush()?;
        args["records_path"] = json!(path);
    }
    Ok(if args["plan"] != true {
        Runtime::Standard
    } else if remote {
        // Fetch already installed the runtime. Check the real accelerator.
        Runtime::Probe
    } else {
        Runtime::Preview
    })
}

async fn invoke(ctx: &Ctx, request: &Value, mode: Runtime) -> CliResult<Option<Value>> {
    let cache = crate::local::data_dir()?.join("runtime");
    let mode = if request["qlora"] == true {
        Runtime::Nf4
    } else {
        mode
    };
    let mut cmd = grad_runtime::command(&cache, request["device"].as_str(), mode).map_err(
        |error| match error.kind() {
            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported => {
                CliError::usage(error.to_string())
            }
            _ => error.into(),
        },
    )?;
    cmd.env(
        "GRAD_DEV_MODELS",
        std::env::var("GRAD_DEV_MODELS").unwrap_or_else(|_| "1".into()),
    );
    // uv prepends its own interpreter to PATH. External conversion tools need
    // the caller's Python environment, including any installed dependencies.
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("GRAD_TOOL_PATH", path);
    }
    let foreground = request["action"] == "serve";
    if !foreground {
        cmd.stdout(Stdio::piped());
    }
    let mut cmd = tokio::process::Command::from(cmd);
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(unix)]
    let mut shutdown = ctx.shutdown.subscribe();
    let mut child = cmd
        .stdin(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            CliError::usage(format!(
                "Cannot start native training. Install uv or check GRAD_TRAINER_PYTHON ({e})"
            ))
        })?;
    #[cfg(unix)]
    let pid = rustix::process::Pid::from_raw(child.id().unwrap() as i32).unwrap();
    let runtime = async {
        let sent = child
            .stdin
            .take()
            .unwrap()
            .write_all(request.to_string().as_bytes())
            .await;
        let result = child.wait_with_output().await?;
        Ok::<_, std::io::Error>((sent, result))
    };
    #[cfg(not(unix))]
    let (sent, result) = runtime.await?;
    #[cfg(unix)]
    let (sent, result) = {
        use rustix::process::{kill_process, kill_process_group, Signal};
        tokio::pin!(runtime);
        let mut interrupted = None;
        let result = loop {
            tokio::select! {
                result = &mut runtime => break result?,
                Ok(signal) = shutdown.recv() => {
                    // uv forwards signals itself. Signalling its entire group sends
                    // two interrupts, which the worker treats as a forced exit.
                    if std::env::var_os("GRAD_TRAINER_PYTHON").is_none() {
                        let _ = kill_process(pid, signal);
                    } else {
                        let _ = kill_process_group(pid, signal);
                    }
                    interrupted = Some(signal);
                }
            }
        };
        if let Some(signal) = interrupted {
            return Err(if foreground && !ctx.out.json {
                CliError::silent_exit(if signal == Signal::INT { 130 } else { 143 })
            } else if signal == Signal::INT {
                CliError::interrupted("interrupted")
            } else {
                CliError::new(143, "terminated", "terminated")
            });
        }
        result
    };
    if !result.status.success() {
        return Err(if ctx.out.json {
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

pub async fn device_info(ctx: &Ctx, selector: Option<&str>) -> CliResult<Value> {
    invoke(
        ctx,
        &json!({"action":"device", "device":selector}),
        Runtime::Probe,
    )
    .await?
    .filter(|value| value["id"].is_string() && value["name"].is_string())
    .ok_or_else(|| CliError::general("runtime_output", "Missing device information"))
}

pub async fn run(ctx: &Ctx, mut request: Value) -> CliResult {
    let out = &ctx.out;
    if request["action"] == "serve" {
        let path = Path::new(
            request["bundle"]
                .as_str()
                .ok_or_else(|| CliError::usage("A local bundle is required"))?,
        );
        let metadata = path.metadata().map_err(|err| {
            CliError::usage(format!(
                "Cannot open local bundle '{}' ({err})",
                path.display()
            ))
        })?;
        if !metadata.is_file() {
            return Err(CliError::usage(format!(
                "Expected a local bundle file at '{}'",
                path.display()
            )));
        }
    }
    let snapshot;
    let mode = if request["action"] == "train" {
        snapshot = tempfile::tempdir()?;
        prepare(ctx, &mut request, snapshot.path()).await?
    } else {
        Runtime::Standard
    };
    let Some(data) = invoke(ctx, &request, mode).await? else {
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
        let sizing = &data["sft_memory"];
        if config["recipe_kind"] == "sft" {
            let budget = if let Some(tokens) = sizing["micro_batch_tokens"].as_u64() {
                let mode = if sizing["automatic"] == true {
                    "auto"
                } else {
                    "override"
                };
                format!("{tokens} ({mode})")
            } else {
                config["micro_batch_tokens"]
                    .as_u64()
                    .map_or_else(|| "auto (model size)".to_owned(), |n| n.to_string())
            };
            rows.push(("micro-batch tokens", budget));
            let limit = config["max_seq_len"]
                .as_u64()
                .or_else(|| sizing["context_tokens"].as_u64())
                .map_or_else(|| "auto (model context)".to_owned(), |n| n.to_string());
            rows.push(("max sequence length", limit));
            if let Some(width) = sizing["longest_row_tokens"].as_u64() {
                rows.push(("est. longest row", format!("{width} tokens")));
                rows.push((
                    "est. passes / step",
                    sizing["accumulation_steps"].to_string(),
                ));
            }
        }
        if let Some(memory) = device["memory_gib"].as_f64() {
            rows.push(("GPU memory", format!("{memory:.1} GiB scheduling budget")));
            if let Some(needed) = data["min_gpu_memory_gb"].as_f64() {
                rows.push(("model minimum", format!("{needed} GiB (catalog)")));
            }
        }
        if let Some(peak) = data["peak_training_memory_gib"].as_f64() {
            rows.push(("memory target", format!("{} GiB", sizing["target_gib"])));
            if sizing["accumulation_steps"].as_u64().is_some_and(|n| n > 1) {
                rows.push((
                    "unsplit batch estimate",
                    format!("{} GiB", sizing["full_batch_gib"]),
                ));
            }
            rows.push(("est. peak training memory", format!("{peak:.2} GiB")));
        } else {
            rows.push(("peak training memory", "unknown".into()));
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
