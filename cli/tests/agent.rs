#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use std::time::Duration;

use mock::{MockServer, Reply};
use serde_json::{json, Value};

fn grad() -> assert_cmd::Command {
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("grad");
    cmd.env_remove("GRADIATED_PROFILE")
        .env("GRAD_RETRY_BASE_MS", "1")
        .timeout(Duration::from_secs(8));
    cmd
}

fn stdout_json(output: &std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn offline_help_and_guides_expose_agent_controls_without_environment_values() {
    let output = grad()
        .args(["commands", "runs", "examples", "--json"])
        .env("GRAD_NO_TUI", "private-env-value")
        .output()
        .unwrap();
    let command = stdout_json(&output);
    assert_eq!(command["data"]["command"]["name"], "examples");
    assert!(
        command["data"]["arguments"]
            .as_array()
            .unwrap()
            .iter()
            .any(|value| value["long"] == "fold"
                && value["choices"] == json!(["selection", "report"]))
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains("private-env-value"));

    let output = grad()
        .args(["docs", "training", "--json"])
        .output()
        .unwrap();
    assert!(stdout_json(&output)["data"]["markdown"]
        .as_str()
        .unwrap()
        .contains("grad runs watch RUN_ID --progress-jsonl"));

    let output = grad().args(["tools", "list", "--json"]).output().unwrap();
    let catalog = stdout_json(&output);
    assert_eq!(catalog["data"]["version"], 1);
    assert!(catalog["data"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["name"] == "grad_runs_examples" && tool["inputSchema"].is_null()));
}

#[test]
fn shared_tools_forward_filters_and_keep_json_pagination_and_csv_cells() {
    let server = MockServer::start(|_| {
        Reply::json(
            200,
            json!({
                "available": true,
                "data": [{"id": "e1", "fold": "report", "state": {"text": "line, with \"quotes\""}}],
                "next_cursor": "next",
                "total": 26,
            }),
        )
    });
    let args = ["tools", "call", "grad_runs_examples", "--input", "-"];
    let input = r#"{"id":"run_123","fold":"report","q":"a b","filter":"disagree"}"#;
    let mut cmd = grad();
    let output = cmd
        .args(["--base-url", &server.url, "--api-key", "grad_test"])
        .args(args)
        .write_stdin(input)
        .output()
        .unwrap();
    let response = stdout_json(&output);
    assert_eq!(response["data"]["total"], 26);
    assert_eq!(response["data"]["next_cursor"], "next");
    let requests = server.requests();
    assert_eq!(requests[0].path(), "/v1/runs/run_123/examples");
    let query = requests[0].query_map();
    assert_eq!(query.get("limit").map(String::as_str), Some("10"));
    assert_eq!(query.get("fold").map(String::as_str), Some("report"));
    assert_eq!(query.get("q").map(String::as_str), Some("a b"));

    let output = grad()
        .args(["--base-url", &server.url, "--api-key", "grad_test"])
        .args(args)
        .args(["--format", "csv"])
        .write_stdin(input)
        .output()
        .unwrap();
    assert!(output.status.success());
    let csv = String::from_utf8(output.stdout).unwrap();
    assert!(csv.starts_with("fold,id,state\r\nreport,e1,"));
    assert!(
        csv.contains(r#"{""text"":""line, with \""quotes\""""}"#),
        "{csv}"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("next_cursor: \"next\""));

    let output = grad()
        .args(["--base-url", &server.url, "--api-key", "grad_test"])
        .args(args)
        .args(["--format", "table"])
        .write_stdin(input)
        .output()
        .unwrap();
    let table = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success());
    assert!(table.contains("FOLD"));
    assert!(table.contains("report"));
    assert!(!table.contains("quotes"));
}

#[test]
fn writes_keep_the_body_and_explicit_key_and_reject_invalid_paths_locally() {
    let server = MockServer::start(|_| Reply::json(200, json!({"id":"run_123"})));
    let output = grad()
        .args(["--base-url", &server.url, "--api-key", "grad_test"])
        .args(["tools", "call", "grad_runs_resume", "--input", "-"])
        .write_stdin(r#"{"id":"run_123","max_cost_usd":2,"idempotency_key":"resume-123"}"#)
        .output()
        .unwrap();
    assert_eq!(stdout_json(&output)["data"]["id"], "run_123");
    let requests = server.requests();
    assert_eq!(requests[0].path(), "/v1/runs/run_123/resume");
    assert_eq!(requests[0].header("Idempotency-Key"), Some("resume-123"));
    assert_eq!(requests[0].json(), json!({"max_cost_usd": 2}));

    grad()
        .args(["--base-url", &server.url, "--api-key", "grad_test"])
        .args(["tools", "call", "grad_runs_get", "--input", "-"])
        .write_stdin(r#"{"id":".."}"#)
        .assert()
        .failure()
        .code(2);
    assert_eq!(server.requests().len(), 1);
}
