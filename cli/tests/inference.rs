use serde_json::Value;
use std::process::Command;
use tempfile::TempDir;

fn grad(home: &TempDir) -> Command {
    let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("grad"));
    cmd.env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", home.path())
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .arg("--json");
    cmd
}
fn result(cmd: &mut Command, args: &[&str]) -> Value {
    let out = cmd.args(args).output().unwrap();
    let v: Value = serde_json::from_slice(if out.status.success() {
        &out.stdout
    } else {
        &out.stderr
    })
    .unwrap();
    assert_eq!(out.status.success(), v["ok"] == true);
    v
}
#[test]
fn login_logout_and_one_off_targets() {
    let h = TempDir::new().unwrap();
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "local"
    );
    assert_eq!(
        result(grad(&h).env("GRADIATED_API_KEY", "fixture"), &["target"])["data"]["target"],
        "cloud"
    );
    assert_eq!(
        result(
            &mut grad(&h),
            &["login", "--no-verify", "--api-key", "fixture"]
        )["ok"],
        true
    );
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "cloud"
    );
    let info = result(
        &mut grad(&h),
        &["capabilities", "--model", "Qwen/Qwen3.5-0.8B", "--local"],
    );
    assert_eq!(info["data"]["id"], "qwen/qwen3.5-0.8b");
    assert_eq!(info["data"]["target"], "local");
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "cloud"
    );
    assert_eq!(result(&mut grad(&h), &["target", "local"])["ok"], true);
    assert_eq!(
        result(grad(&h).env("GRADIATED_API_KEY", "fixture"), &["target"])["data"]["target"],
        "local"
    );
    assert_eq!(result(&mut grad(&h), &["target", "cloud"])["ok"], true);
    assert_eq!(result(&mut grad(&h), &["logout"])["ok"], true);
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "local"
    );
}

#[test]
fn rejected_inputs_do_not_start_runtime() {
    let h = TempDir::new().unwrap();
    let model = "qwen/qwen3.5-0.8b";
    for args in [
        vec!["infer", "unknown", "hi"],
        vec!["infer", model, "hi", "--temperature", "nan"],
        vec!["infer", model, "hi", "--local", "--cloud"],
        vec!["infer", model, "hi", "--cloud", "--offline"],
        vec!["infer", model, "hi", "--cloud"],
        vec!["models", "pull", model, "--max-download-gb", "-1"],
        vec![
            "infer",
            model,
            "hi",
            "--cloud",
            "--base-url",
            "http://127.0.0.1:1",
        ],
    ] {
        let v = result(grad(&h).env("GRAD_TRAINER_PYTHON", "/missing"), &args);
        assert_eq!(v["ok"], false, "{args:?}");
        assert!(!v.to_string().contains("Cannot start native"));
    }
}

#[test]
fn fresh_catalog_and_cached_profile_override() {
    let h = TempDir::new().unwrap();
    let local = result(&mut grad(&h), &["models", "list"]);
    let cloud = result(&mut grad(&h), &["models", "list", "--cloud"]);
    let ids = |response: Value| {
        response["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(local["data"].as_array().unwrap().len(), 5);
    assert_eq!(ids(local), ids(cloud));
    let model = "qwen/qwen3.5-0.8b";
    let info = result(&mut grad(&h), &["models", "get", model]);
    assert_eq!(info["data"]["target"], "local");
    assert_eq!(result(&mut grad(&h), &["target", "local"])["ok"], true);
    let status = result(
        grad(&h).env("GRADIATED_API_KEY", "fixture"),
        &["capabilities", "--model", model],
    );
    assert_eq!(status["data"]["target"], "local");
}

#[cfg(unix)]
#[test]
fn offline_miss_keeps_json_events_and_errors_separate_from_stdout() {
    let h = TempDir::new().unwrap();
    let out = grad(&h)
        .env("GRAD_TRAINER_PYTHON", "python3")
        .env("GRAD_TRAINER_DEVICE", "cpu")
        .args(["infer", "qwen/qwen3.5-0.8b", "fixture", "--offline"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let events = String::from_utf8(out.stderr)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(events[0]["event"], "download.failed");
    assert_eq!(
        events.last().unwrap()["error"]["code"],
        "offline_cache_miss"
    );
}
