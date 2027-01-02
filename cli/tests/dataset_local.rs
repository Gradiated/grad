//! Local dataset commands must work without a profile, network access, or Python.
use serde_json::{json, Value};
use std::process::{Command, Output};
use tempfile::TempDir;

fn command(home: &TempDir, args: &[&str]) -> Output {
    Command::new(assert_cmd::cargo::cargo_bin!("grad"))
        .current_dir(home.path())
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRAD_TRAINER_PYTHON", "/missing")
        .env("GRADIATED_BASE_URL", "http://127.0.0.1:1")
        .env_remove("GRADIATED_PROFILE")
        .env_remove("GRADIATED_API_KEY")
        .arg("datasets")
        .args(args)
        .output()
        .unwrap()
}

fn data(home: &TempDir, args: &[&str]) -> Value {
    let output = command(home, args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"].take()
}

#[test]
fn sft_validation_distinguishes_eligibility_from_tokenization() {
    let home = TempDir::new().unwrap();
    let row = json!({"prompt":"x ".repeat(3000),"completion":"A"});
    std::fs::write(home.path().join("long.jsonl"), row.to_string()).unwrap();
    let result = command(
        &home,
        &[
            "validate",
            "long.jsonl",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
        ],
    );
    assert!(result.status.success());
    let output = String::from_utf8_lossy(&result.stdout);
    assert!(output.contains("after tokenization"));
    assert!(output.contains("Training may have no usable examples"));
    assert!(!output.contains("records are usable"));
}

#[test]
fn sft_validation_reports_planned_train_eval_split() {
    let home = TempDir::new().unwrap();
    let row_hi =
        json!({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]});
    let row_bye = json!({"messages":[{"role":"user","content":"Bye"},{"role":"assistant","content":"Goodbye"}]});
    std::fs::write(
        home.path().join("demo.jsonl"),
        format!("{row_hi}\n{row_bye}\n"),
    )
    .unwrap();

    // Nonempty holdout (2 independent rows => 1 train / 1 eval).
    let args = [
        "validate",
        "demo.jsonl",
        "--recipe",
        "sft",
        "--model",
        "test/tiny-qwen3",
    ];
    let result = command(&home, &args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        stdout.contains("2 records passed SFT validation"),
        "{stdout}"
    );
    assert!(stdout.contains("1 train / 1 eval"), "{stdout}");
    assert!(stdout.contains("by_session"), "{stdout}");
    assert!(stdout.contains("seed: 42"), "{stdout}");

    let payload = data(
        &home,
        &[
            "validate",
            "demo.jsonl",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
            "--json",
        ],
    );
    assert_eq!(payload["records"], 2);
    assert_eq!(payload["valid"], true);
    assert_eq!(payload["recipe"], "sft");
    assert_eq!(payload["usable_records"], 2);
    assert!(payload["warnings"].is_array());
    assert_eq!(payload["split"]["train_records"], 1);
    assert_eq!(payload["split"]["eval_records"], 1);
    assert_eq!(payload["split"]["strategy"], "by_session");
    assert_eq!(payload["split"]["seed"], 42);
    assert!(payload["split"]["eval_fraction"].is_f64());

    // No held-out rows (1 row => 1 train / 0 eval, warning preserved).
    std::fs::write(home.path().join("single.jsonl"), format!("{row_hi}\n")).unwrap();
    let result = command(
        &home,
        &[
            "validate",
            "single.jsonl",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
        ],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("1 train / 0 eval"), "{stdout}");
    assert!(stdout.contains("by_session"), "{stdout}");
    assert!(stdout.contains("seed: 42"), "{stdout}");
    assert!(stdout.contains("The eval split is empty"), "{stdout}");

    let payload = data(
        &home,
        &[
            "validate",
            "single.jsonl",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
            "--json",
        ],
    );
    assert_eq!(payload["split"]["train_records"], 1);
    assert_eq!(payload["split"]["eval_records"], 0);
    assert_eq!(payload["split"]["strategy"], "by_session");
    assert_eq!(payload["split"]["seed"], 42);
    assert!(payload["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .any(|w| w.contains("The eval split is empty")));

    // Schema-only validation stays unchanged (no split field).
    let schema_only = data(&home, &["validate", "demo.jsonl", "--json"]);
    assert_eq!(schema_only, json!({"records": 2, "valid": true}));
}

#[test]
fn dpo_validation_explains_invalid_preference_responses() {
    let home = TempDir::new().unwrap();
    let path = home.path().join("preference.jsonl");
    for (chosen, rejected, reason) in [
        ("4", "4", "are identical"),
        ("", "3", "non-empty 'chosen' response"),
        ("4", "", "non-empty 'rejected' response"),
    ] {
        let row = json!({"prompt":"2+2?","chosen":chosen,"rejected":rejected});
        std::fs::write(&path, row.to_string()).unwrap();
        let output = command(&home, &["validate", "preference.jsonl", "--recipe", "dpo"]);
        let error = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{error}");
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn dpo_validation_uses_the_same_integer_text_as_local_training() {
    let home = TempDir::new().unwrap();
    let path = home.path().join("pairs.jsonl");
    let args = ["validate", "pairs.jsonl", "--recipe", "dpo", "--json"];
    let source = r#"{"prompt":"Q","chosen":[{"role":"assistant","content":[{"type":"text","text":18446744073709551617}]}],"rejected":[{"role":"assistant","content":[{"type":"text","text":"OTHER"}]}]}"#;
    std::fs::write(&path, source).unwrap();
    assert_eq!(data(&home, &args)["usable_records"], 1);
    let preview = ["preview", "pairs.jsonl", "--recipe", "dpo", "--json"];
    for (number, other) in [
        ("18446744073709551617", "18446744073709551616"),
        ("1e20", "100000000000000000000"),
    ] {
        let distinct = source
            .replace("18446744073709551617", number)
            .replace("OTHER", other);
        std::fs::write(&path, distinct).unwrap();
        assert_eq!(data(&home, &args)["usable_records"], 1);
        assert!(
            data(&home, &preview)["examples"][0]["estimated_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
    }
    std::fs::write(&path, source.replace("OTHER", "18446744073709551617")).unwrap();
    let output = command(&home, &args);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("identical"));
}

#[test]
fn dpo_validation_counts_source_rows_and_explains_mixed_datasets() {
    let home = TempDir::new().unwrap();
    let path = home.path().join("pairs.jsonl");
    let args = ["validate", "pairs.jsonl", "--recipe", "dpo", "--json"];
    let side = |role: &str| {
        json!({
            "schema":"grad.trajectory/1", "group_id":"pair", "role":role,
            "input":{"messages":[{"role":"user","content":"private question"}]},
            "output":{"turns":[{"role":"assistant","content":role}]}
        })
    };
    let group = format!("{}\n{}\n", side("chosen"), side("rejected"));
    std::fs::write(&path, &group).unwrap();
    assert_eq!(data(&home, &args)["usable_records"], 2);

    for index in 0..2 {
        let mut rows = [side("chosen"), side("rejected")];
        rows[index]["output"]["turns"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"tool","tool_call_id":"call_1","content":"private result"}));
        std::fs::write(&path, format!("{}\n{}\n", rows[0], rows[1])).unwrap();
        let output = command(&home, &args);
        let error = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{error}");
        assert!(error.contains("assistant turns"), "{error}");
        assert!(!error.contains("private result"));
    }

    let invalid =
        json!({"id":"bad-row","prompt":"private question","chosen":"same","rejected":"same"});
    std::fs::write(path, format!("{group}{invalid}\n")).unwrap();
    let output = command(&home, &args);
    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("Only 2 of 3"), "{error}");
    assert!(error.contains("are identical"), "{error}");
    assert!(error.contains("bad-row"), "{error}");
    assert!(!error.contains("private question"));
}

#[test]
fn dpo_validation_accepts_distinct_tool_calls_without_text() {
    let home = TempDir::new().unwrap();
    let answer = |arguments| {
        json!([{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function",
            "function":{"name":"calculate","arguments":arguments}}]}])
    };
    let row = json!({
        "prompt":"2+2?",
        "chosen":answer(r#"{"value":4}"#),
        "rejected":answer(r#"{"value":3}"#)
    });
    std::fs::write(home.path().join("tools.jsonl"), row.to_string()).unwrap();
    let result = data(
        &home,
        &["validate", "tools.jsonl", "--recipe", "dpo", "--json"],
    );
    assert_eq!(result["usable_records"], 1);
}

#[test]
fn inspect_and_validate_do_not_print_record_values() {
    let home = TempDir::new().unwrap();
    let example = json!({"messages":[{"role":"user","content":"private fixture"},{"role":"assistant","content":"Hi"}]});
    let pair = json!({"prompt":"Who?","completion":"Me."});
    std::fs::write(
        home.path().join("demo.jsonl"),
        format!("{example}\n\n{pair}\n"),
    )
    .unwrap();
    let summary = data(&home, &["inspect", "./demo.jsonl", "--json"]);
    assert_eq!(summary["records"], 2);
    assert_eq!(summary["chat_messages"], 2);
    assert_eq!(summary["field_counts"]["messages"], 1);
    assert!(!summary.to_string().contains("private fixture"));

    assert_eq!(
        data(&home, &["validate", "demo.jsonl", "--json"]),
        json!({"records":2,"valid":true})
    );
    let validated = data(
        &home,
        &[
            "validate",
            "demo.jsonl",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
            "--json",
        ],
    );
    assert_eq!(validated["usable_records"], 2);
    assert!(!validated.to_string().contains("private fixture"));

    let invalid = command(&home, &["validate", "demo.jsonl", "--recipe", "dpo"]);
    assert_eq!(invalid.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&invalid.stderr).contains("private fixture"));
}

#[test]
fn preview_reads_only_requested_examples_and_labels_estimates() {
    let home = TempDir::new().unwrap();
    let example =
        json!({"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}]});
    std::fs::write(
        home.path().join("sample.jsonl"),
        format!("\n{example}\ninvalid\n"),
    )
    .unwrap();
    let args = [
        "preview",
        "sample.jsonl",
        "--model",
        "test/tiny-qwen3",
        "--limit",
        "1",
        "--json",
    ];
    let result = data(&home, &args);
    assert_eq!(result["model"], "test/tiny-qwen3");
    let row = &result["examples"][0];
    assert_eq!(row["record"], example);
    assert_eq!(row["line"], 2);
    assert!(row["estimated_tokens"].as_u64().unwrap() > 0);
    assert!(row["estimated_trained_fraction"].as_f64().unwrap() > 0.);
    let segments = row["segments"].as_array().unwrap();
    assert!(segments
        .iter()
        .any(|s| s["train"] == false && s["text"].as_str().unwrap().contains("Hello")));
    assert!(segments
        .iter()
        .any(|s| s["train"] == true && s["text"].as_str().unwrap().contains("Hi")));
    let human = command(&home, &args[..6]);
    let output = String::from_utf8_lossy(&human.stdout);
    assert!(output.contains("estimates"));
    assert!(output.contains("context"));
    assert!(output.contains("\\n"));
    let invalid = command(&home, &["validate", "sample.jsonl"]);
    assert_eq!(invalid.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("Line 3"));
}

#[test]
fn preview_can_end_in_the_middle_of_a_prompt_group() {
    let home = TempDir::new().unwrap();
    let candidate = |model: &str| {
        json!({"prompt":"Who?", "group_id":"pair",
        "metadata":{"model":model},"scores":{"quality":0.5}})
    };
    let side = |role: &str, text: &str| {
        json!({"group_id":"pair","role":role,
        "input":{"messages":[{"role":"user","content":"Who?"}]},
        "output":{"turns":[{"role":"assistant","content":text}]}})
    };
    for (recipe, first, second) in [
        ("router", candidate("example/a"), candidate("example/b")),
        ("dpo", side("chosen", "Me."), side("rejected", "Him.")),
        ("reward", side("chosen", "Me."), side("rejected", "Him.")),
    ] {
        std::fs::write(
            home.path().join("group.jsonl"),
            format!("{first}\n{second}\n"),
        )
        .unwrap();
        if recipe == "router" {
            let valid = data(
                &home,
                &["validate", "group.jsonl", "--recipe", recipe, "--json"],
            );
            assert_eq!(valid["valid"], true);
        }
        let result = data(
            &home,
            &[
                "preview",
                "group.jsonl",
                "--recipe",
                recipe,
                "--limit",
                "1",
                "--json",
            ],
        );
        let examples = result["examples"].as_array().unwrap();
        assert_eq!(examples.len(), 1);
        assert_eq!(examples[0]["record"], first);
        assert!(examples[0]["estimated_tokens"].as_u64().unwrap() > 0);
        assert!(examples[0]["estimated_trained_fraction"].as_f64().unwrap() > 0.);
    }
}

#[test]
fn invalid_local_input_reports_the_source_line_without_the_prompt() {
    let home = TempDir::new().unwrap();
    for (row, expected) in [
        ("\n", "no records"),
        (
            "\n{\"messages\":[{\"role\":\"private fixture\"}]}",
            "Line 2",
        ),
    ] {
        std::fs::write(home.path().join("demo.jsonl"), row).unwrap();
        let output = command(&home, &["validate", "demo.jsonl", "--json"]);
        assert_eq!(output.status.code(), Some(2));
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains(expected), "{error}");
        assert!(!error.contains("private fixture"));
    }
    let missing = command(&home, &["inspect", "missing.jsonl"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("Cannot open"));
    assert_eq!(
        command(&home, &["preview", "demo.jsonl", "--limit", "0"])
            .status
            .code(),
        Some(2)
    );
}
