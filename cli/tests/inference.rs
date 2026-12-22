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
    assert_eq!(result(&mut grad(&h), &["logout"])["ok"], true);
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "local"
    );
    assert_eq!(
        result(
            &mut grad(&h),
            &["login", "--no-verify", "--api-key", "fixture"]
        )["ok"],
        true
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
fn login_respects_saved_local_across_sessions() {
    let h = TempDir::new().unwrap();
    let login = ["login", "--no-verify", "--api-key", "fixture"];
    assert_eq!(result(&mut grad(&h), &["target", "local"])["ok"], true);
    for _ in 0..2 {
        assert_eq!(result(&mut grad(&h), &login)["ok"], true);
        let target = result(&mut grad(&h), &["target"]);
        assert_eq!(target["data"]["target"], "local");
        assert_eq!(target["data"]["source"], "saved");
        assert_eq!(
            result(&mut grad(&h), &["models", "list", "--local"])["data"][0]["target"],
            "local"
        );
        assert_eq!(result(&mut grad(&h), &["logout"])["ok"], true);
    }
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
    let local = result(&mut grad(&h), &["models", "list", "--local"]);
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
    let info = result(&mut grad(&h), &["models", "get", model, "--local"]);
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

#[test]
fn saved_queue_does_not_redirect_direct_model_inspection() {
    let h = TempDir::new().unwrap();
    let dir = h.path().join(".config/gradiated");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"profiles":{"local":{"base_url":"http://127.0.0.1:1"}},"default_profile":"local"}"#,
    )
    .unwrap();
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "local"
    );
    assert_eq!(
        result(&mut grad(&h), &["models", "list", "--local"])["data"][0]["target"],
        "local"
    );
    assert_eq!(
        result(&mut grad(&h), &["models", "get", "unknown", "--local"])["error"]["code"],
        "unknown_model"
    );
    let cloud = result(
        grad(&h).env("GRADIATED_API_KEY", "fixture"),
        &["target", "cloud"],
    );
    assert_eq!(cloud["data"]["target"], "cloud");
    let explicit = result(
        grad(&h)
            .env("GRADIATED_API_KEY", "fixture")
            .env("GRADIATED_BASE_URL", "http://127.0.0.1:1"),
        &["target", "cloud"],
    );
    assert_eq!(explicit["ok"], false);
}

#[test]
fn stale_manifest_is_not_a_cache_hit() {
    let h = TempDir::new().unwrap();
    let id = "qwen/qwen3.5-0.8b";
    let root = h
        .path()
        .join(".local/share/gradiated/local/inference")
        .join(id);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("current.json"), r#"{"revision":"stale"}"#).unwrap();
    let status = result(
        grad(&h).env("GRAD_TRAINER_PYTHON", "python3"),
        &["models", "get", id, "--local"],
    );
    assert_eq!(status["data"]["cached_locally"], false);
    assert_eq!(status["data"]["estimated_weights_gb"], 1.7);
    let cloud = result(
        grad(&h).env("GRAD_TRAINER_PYTHON", "/missing/python"),
        &["models", "get", id, "--cloud"],
    );
    assert_eq!(cloud["ok"], true);
    assert!(cloud["data"]["cached_locally"].is_null());
}

#[test]
fn search_target_overrides_are_mutually_exclusive_and_temporary() {
    let h = TempDir::new().unwrap();
    for (saved, flag, expected) in [("local", "--cloud", "cloud"), ("cloud", "--local", "local")] {
        assert_eq!(
            result(
                grad(&h).env("GRADIATED_API_KEY", "fixture"),
                &["target", saved]
            )["ok"],
            true
        );
        let matches = result(&mut grad(&h), &["models", "search", "QWEN3.5-0.8B", flag]);
        assert_eq!(matches["data"][0]["target"], expected);
        assert_eq!(matches["data"][0]["id"], "qwen/qwen3.5-0.8b");
        let default = result(&mut grad(&h), &["models", "search", "qwen"]);
        assert_eq!(default["data"][0]["target"], saved);
    }
    assert_eq!(
        result(
            &mut grad(&h),
            &["models", "search", "qwen", "--local", "--cloud"]
        )["ok"],
        false
    );
}

#[test]
fn saved_local_wins_over_cloud_environment_and_profile() {
    let h = TempDir::new().unwrap();
    let login = result(
        &mut grad(&h),
        &["login", "--no-verify", "--api-key", "fixture"],
    );
    assert_eq!(login["ok"], true);
    for (name, value) in [
        ("GRADIATED_PROFILE", "default"),
        ("GRADIATED_BASE_URL", "https://api.gradiated.com"),
    ] {
        let local = result(grad(&h).env(name, value), &["target", "local"]);
        assert_eq!(local["data"]["target"], "local");
        let models = result(grad(&h).env(name, value), &["capabilities"]);
        assert_eq!(models["data"][0]["target"], "local");
        let cloud = result(grad(&h).env(name, value), &["capabilities", "--cloud"]);
        assert_eq!(cloud["data"][0]["target"], "cloud");
    }
}

#[test]
fn training_only_login_does_not_select_paid_inference() {
    let h = TempDir::new().unwrap();
    let dir = h.path().join(".config/gradiated");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"profiles":{"default":{"access_token":"fixture"}}}"#,
    )
    .unwrap();
    assert_eq!(
        result(&mut grad(&h), &["target"])["data"]["target"],
        "local"
    );
}

#[test]
fn scoped_recipe_filters_follow_training_aliases() {
    let h = TempDir::new().unwrap();
    for flag in ["--local", "--cloud"] {
        let list =
            |recipe: &str| result(&mut grad(&h), &["models", "list", flag, "--recipe", recipe]);
        let reward = list("reward");
        assert!(!reward["data"].as_array().unwrap().is_empty());
        assert_eq!(list("Reward-Model"), reward);
        assert_eq!(list("nonsense")["ok"], false);
    }
}

#[cfg(unix)]
#[test]
fn noninteractive_failure_is_json_lines_without_json_flag() {
    let h = TempDir::new().unwrap();
    let out = Command::new(assert_cmd::cargo::cargo_bin!("grad"))
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", h.path())
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRAD_TRAINER_PYTHON", "python3")
        .args([
            "models",
            "pull",
            "qwen/qwen3.5-0.8b",
            "--offline",
            "--non-interactive",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let events: Vec<Value> = String::from_utf8(out.stderr)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events[0]["event"], "download.failed");
    assert_eq!(
        events.last().unwrap()["error"]["code"],
        "offline_cache_miss"
    );
}

#[test]
fn cloud_v1_profile_keeps_its_own_credentials() {
    let h = TempDir::new().unwrap();
    let dir = h.path().join(".config/gradiated");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"),r#"{"profiles":{"default":{},"team":{"base_url":"https://api.gradiated.com/v1/","api_key":"fixture"}},"default_profile":"team"}"#).unwrap();
    let selected = result(&mut grad(&h), &["target", "cloud"]);
    assert_eq!(selected["data"]["target"], "cloud");
}
