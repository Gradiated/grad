//! Direct training owns the snapshot and leases for the lifetime of the trainer.
//! Keep recipe identity separate from hardware-dependent execution settings.
use super::{invoke, json, print_result, CliError, CliResult, Ctx, Path, Runtime, Value};
use std::fs::File;
use std::io::{BufWriter, Write};

/// Keep the same validated snapshot for preview and execution, even if the source changes.
async fn prepare(ctx: &Ctx, args: &mut Value, dir: &Path) -> CliResult<Runtime> {
    let mut request = args["request"].take();
    if request["recipe"]["kind"] == "sft" {
        if let Some(name) = request["name"].as_str() {
            crate::native::library::name(name)?;
        }
    }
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
                "device": args["device"], "qlora": args["qlora"], "offline": args["offline"],
            }),
            if args["plan"] == true {
                Runtime::Standard
            } else {
                Runtime::Training
            },
        )
        .await?;
        path
    } else {
        Path::new(dataset).to_owned()
    };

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
    let sft = request["recipe"]["kind"] == "sft";
    let snapshot = dir.join(if sft { "records.jsonl" } else { "records.json" });
    let mut writer = BufWriter::new(File::create_new(&snapshot)?);
    let plan = if sft {
        crate::commands::data::snapshot(&path, &mut writer)?;
        grad_core::plan_sft_snapshot(&request, &snapshot, saved_rule.as_deref())
    } else {
        let dpo_snapshot = request["recipe"]["kind"] == "dpo"
            && matches!(saved_rule.as_deref(), None | Some("auto@5"));
        let records = crate::commands::data::read_records(&path, dpo_snapshot)?;
        if args["plan"] != true {
            serde_json::to_writer(&mut writer, &records).map_err(std::io::Error::other)?;
            writer.flush()?;
        }
        grad_core::plan_with_rule(&request, &records, 1, saved_rule.as_deref())
    };
    args["resolved"] = plan.map_err(|e| CliError::usage(e.to_string()))?;
    if sft {
        training_host(args).await;
    } else if !args["micro_batch_tokens"].is_null() {
        return Err(CliError::usage("--micro-batch-tokens requires local SFT"));
    }
    if args["engine"] == "mlx" && args["resolved"]["local_data"]["has_images"] == true {
        return Err(CliError::usage(
            "MLX SFT supports text only. Use the default training engine for media.",
        ));
    }
    if let Some(name) = args["project"].as_str().map(str::to_owned) {
        args["resolved"]["project"] = name.into();
    }
    if args["plan"] != true {
        args["records_path"] = json!(snapshot);
        args["watch_cli"] = json!(true);
    }
    Ok(if args["engine"] == "mlx" && args["plan"] != true {
        Runtime::Mlx
    } else if args["plan"] != true {
        Runtime::Training
    } else if remote {
        // Fetch already installed the runtime. Check the real accelerator.
        Runtime::Probe
    } else {
        Runtime::Preview
    })
}

async fn training_host(args: &mut Value) {
    args["local_memory_bytes"] = json!(crate::native::snapshot().await.available);
    args["performance_db"] = json!(crate::native::root()
        .ok()
        .map(|p| p.join("training.sqlite3")));
    args["grad_version"] = json!(env!("CARGO_PKG_VERSION"));
}

#[cfg(unix)]
pub async fn calibrate(ctx: &Ctx, model: &str) -> CliResult {
    let _lease = crate::native::calibration_lease().await?;
    let records:Vec<_>=(0..4).map(|i|json!({"id":i.to_string(),"messages":[
        {"role":"user","content":format!("{} Example {i}","Summarize this short local training example. ".repeat(6))},
        {"role":"assistant","content":"This is a synthetic training example."}
    ]})).collect();
    let request = json!({"name":"calibration","dataset":"local","recipe":{"kind":"sft","model":model,"batch_size":4}});
    let resolved =
        grad_core::plan(&request, &records, 1).map_err(|e| CliError::usage(e.to_string()))?;
    let mut args =
        json!({"action":"calibrate","offline":true,"resolved":resolved,"records":records});
    training_host(&mut args).await;
    ctx.out.line(format!(
        "Calibrating {model} with synthetic examples. No runs or adapters will be saved."
    ));
    let Some(data) = invoke(ctx, &args, Runtime::Training).await? else {
        return Ok(());
    };
    ctx.out.line(format!(
        "Selected {} tokens per micro-batch for {model}.",
        data["micro_batch_tokens"]
    ));
    ctx.out.done(&data)
}

pub(super) async fn run(ctx: &Ctx, mut request: Value) -> CliResult {
    let snapshot = tempfile::tempdir()?;
    let mode = prepare(ctx, &mut request, snapshot.path()).await?;
    // uv may outlive this process and keep pipes open. The kernel releases
    // this private lock even if Grad is killed during an optimizer step.
    let _lease = if request["watch_cli"] == true {
        let file = File::options()
            .read(true)
            .write(true)
            .open(request["records_path"].as_str().expect("prepared records"))?;
        file.lock()?;
        Some(file)
    } else {
        None
    };
    #[cfg(unix)]
    let _training = if request["plan"] != true {
        Some(crate::native::training_lease()?)
    } else {
        None
    };
    let started = std::time::Instant::now();
    if request["plan"] != true {
        let engine = if mode == Runtime::Mlx {
            "MLX"
        } else {
            "PyTorch"
        };
        ctx.out.note(format!(
            "Preparing {engine} · checking Python and packages…"
        ));
    }
    let Some(mut data) = super::tracking::execute(ctx, &mut request, mode).await? else {
        return Ok(());
    };
    if let Some(config) = data.get("resolved_config") {
        show_plan(ctx, &data, config);
        return ctx.out.done(&data);
    }
    let config = &request["resolved"]["resolved_config"];
    publish(config, &mut data);
    if ctx.out.json {
        return print_result(ctx, &data);
    }
    if config["recipe_kind"] == "sft" {
        let name = config["name"].as_str().unwrap_or("model");
        ctx.out.line(format!(
            "\n✓ Trained {name} · {:.1}s including setup and export",
            started.elapsed().as_secs_f64()
        ));
        if let Some(summary) = evaluation(&data["evaluation"]) {
            ctx.out.line(summary);
        }
    }
    print_result(ctx, &data)?;
    let lines = if let Some(version) = data["version"].as_str() {
        ctx.out.line(format!("Saved {version}"));
        crate::commands::local_model::for_version(version)
    } else if config["model"]
        .as_str()
        .is_some_and(|s| s.starts_with("test/"))
        && data["format"] == "peft_lora"
    {
        data["artifact"]
            .as_str()
            .map(|path| crate::commands::local_model::demo(Path::new(path)))
    } else {
        None
    };
    if let Some(lines) = lines {
        ctx.out.line("");
        for line in lines {
            ctx.out.line(line);
        }
    }
    Ok(())
}

fn evaluation(report: &Value) -> Option<String> {
    let count = report["eval_examples"].as_u64()?;
    if count == 0 {
        return Some("No held-out examples. Test the model on new prompts before using it.".into());
    }
    let mut fields = vec![format!(
        "Held out · {count} example{}",
        if count == 1 { "" } else { "s" }
    )];
    if let Some(loss) = report["eval_loss"].as_f64() {
        fields.push(format!("loss {}", crate::output::num(loss)));
    }
    if let Some(acc) = report["eval_token_accuracy"].as_f64() {
        fields.push(format!("token accuracy {}", crate::output::pct(acc)));
    }
    Some(fields.join(" · "))
}

#[test]
fn distinguishes_unevaluated_runs_from_zero_accuracy() {
    assert!(evaluation(&Value::Null).is_none());
    assert!(evaluation(&json!({"eval_examples":0}))
        .unwrap()
        .contains("No held-out"));
    let summary = evaluation(&json!({"eval_examples":8,"eval_token_accuracy":0.0})).unwrap();
    assert!(summary.contains("8 examples") && summary.contains("token accuracy 0"));
}

fn show_plan(ctx: &Ctx, data: &Value, config: &Value) {
    let out = &ctx.out;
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
    if let Some(local) = data.get("local_plan") {
        rows.push((
            "local engine",
            format!(
                "{} · {}",
                local["engine"].as_str().unwrap_or_default(),
                local["precision"].as_str().unwrap_or_default()
            ),
        ));
        rows.push((
            "sequence",
            format!(
                "~{} tokens longest · ~{} truncated",
                data["local_data"]["longest_tokens"], data["local_data"]["estimated_truncated"]
            ),
        ));
        if let Some(n) = local["micro_batch_tokens"].as_u64() {
            rows.push((
                "micro-batch",
                format!(
                    "{n} tokens · {}",
                    local["source"].as_str().unwrap_or_default()
                ),
            ));
        }
        let budget = local["available_gib"]
            .as_f64()
            .or_else(|| device["memory_gib"].as_f64())
            .map(|v| format!(" of {v:.1} GiB scheduling budget"))
            .unwrap_or_default();
        rows.insert(
            1,
            (
                "memory",
                format!(
                    "~{} GiB{budget} · {}",
                    local["estimated_gib"],
                    local["fit"].as_str().unwrap_or("unknown")
                ),
            ),
        );
        if let Some(peak) = local["previous_peak_rss_gib"].as_f64() {
            rows.push(("previous peak RSS", format!("{peak:.2} GiB")));
        }
        if let Some(seconds) = local["estimated_seconds"].as_i64() {
            rows.push((
                "local duration",
                format!(
                    "~{} from previous runs",
                    crate::commands::train::fmt_duration(seconds)
                ),
            ));
        }
    }
    if let Some(memory) = device["memory_gib"]
        .as_f64()
        .filter(|_| data.get("local_plan").is_none())
    {
        rows.push(("GPU memory", format!("{memory:.1} GiB scheduling budget")));
        if let Some(needed) = data["min_gpu_memory_gb"].as_f64() {
            rows.push(("estimated minimum", format!("{needed} GiB")));
        }
    }
    if config["adapter"]["quantization"] == "nf4" {
        rows.push(("adapter", "QLoRA · NF4".into()));
    }
    rows.push(("cost", "Local · no Grad charges".into()));
    out.kv(&rows);
    if let Some(warnings) = data["warnings"].as_array() {
        for warning in warnings.iter().filter_map(|w| w.as_str()) {
            if !warning.starts_with("Cost and duration estimates are for Cloud.") {
                out.line(warning);
            }
        }
    }
}

fn publish(config: &Value, data: &mut Value) {
    let Some(base) = config["model"].as_str() else {
        return;
    };
    if base.starts_with("test/")
        || !matches!(
            data["format"].as_str(),
            Some("peft_lora" | "merged_safetensors")
        )
    {
        return;
    }
    let name = config["name"].as_str().unwrap_or_default();
    let id = match crate::native::library::register(name, base, data) {
        Ok(id) => id,
        Err(e) => {
            eprintln!(
                "Training succeeded. Could not register the bundle: {}",
                e.message
            );
            data["registration_warning"] = e.message.into();
            return;
        }
    };
    data["version"] = json!(id);
    data["model"] = json!(name);
}

#[test]
fn snapshot_and_in_memory_recipes_agree() {
    let request = json!({"name":"trial","dataset":"local","recipe":{"kind":"sft","model":"qwen/qwen3.5-0.8b"}});
    let records:Vec<_>=(0..23).map(|i|json!({"id":i.to_string(),"session_id":format!("s{}",i/2),"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":format!("Hi {i}")}]})).collect();
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("records.jsonl");
    let mut writer = File::create(&file).unwrap();
    for row in &records {
        writeln!(writer, "{row}").unwrap();
    }
    for rule in [None, Some("auto@2"), Some("auto@3")] {
        let expected = grad_core::plan_with_rule(&request, &records, 1, rule).unwrap();
        let mut actual = grad_core::plan_sft_snapshot(&request, &file, rule).unwrap();
        let data = actual
            .as_object_mut()
            .unwrap()
            .remove("local_data")
            .unwrap();
        assert!(data["longest_tokens"].as_u64().unwrap() > 0);
        assert_eq!(actual, expected);
    }
}
