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
