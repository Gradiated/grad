//! Exercise the real launcher without requiring a PostgreSQL download or GPU.
#![cfg(unix)]
use std::{fs, net::TcpListener, os::unix::fs::PermissionsExt, process::Command};
use tempfile::TempDir;

fn grad(home: &TempDir) -> Command {
    let path = home.path();
    let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("grad"));
    cmd.current_dir(path)
        .env("HOME", path)
        .env("XDG_CONFIG_HOME", path)
        .env("XDG_DATA_HOME", path)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRAD_SERVER_BIN", path.join("server"))
        .env("GRAD_TRAINER_PYTHON", "python3")
        .env_remove("GRADIATED_API_KEY")
        .env_remove("GRADIATED_BASE_URL")
        .env_remove("GRADIATED_PROFILE")
        .env_remove("GRAD_PORT");
    cmd
}

#[test]
fn foreground_launcher_probes_once_and_pins_the_queued_worker() {
    let home = tempfile::tempdir().unwrap();
    let server = home.path().join("server");
    fs::write(
        &server,
        r#"#!/bin/sh
set -eu
test "$1" = local
test "$HOST" = 127.0.0.1
test "$GRAD_LOCAL_WORKER" = 1
test "$GRAD_TRAINER_DEVICE" = cpu
test "${#ADMIN_API_KEY_HASH}" = 64
test -z "${DATABASE_URL:-}"
test "$GRAD_DATABASE_URL" = test_database
test "$PORT" = "$EXPECTED_PORT"
printf '%s' "$GRAD_LOCAL_DEVICE_INFO"
"#,
    )
    .unwrap();
    fs::set_permissions(server, fs::Permissions::from_mode(0o700)).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    for args in [vec!["local"], vec!["local", "up", "--native"]] {
        let output = grad(&home)
            .args(args)
            .args(["--device", "cpu", "--port", &port])
            .env("EXPECTED_PORT", &port)
            .env("DATABASE_URL", "unrelated")
            .env("GRAD_DATABASE_URL", "test_database")
            .env("GRAD_TRAINER_DEVICE", "cuda:999")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let info: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(info["id"], "cpu");
        assert!(!info["name"].as_str().unwrap().is_empty());
    }
}

#[test]
fn launcher_errors_before_modifying_the_local_profile() {
    let home = tempfile::tempdir().unwrap();
    let server = grad(&home).arg("local").output().unwrap();
    assert!(!server.status.success());
    assert!(String::from_utf8_lossy(&server.stderr).contains("grad-server"));
    let port = TcpListener::bind("127.0.0.1:0").unwrap();
    let busy = grad(&home)
        .args([
            "local",
            "--port",
            &port.local_addr().unwrap().port().to_string(),
        ])
        .env("GRAD_SERVER_BIN", "/bin/sh")
        .output()
        .unwrap();
    assert!(!busy.status.success());
    assert!(String::from_utf8_lossy(&busy.stderr).contains("free port"));
}

#[test]
fn cloud_cannot_accidentally_use_a_local_endpoint() {
    let home = tempfile::tempdir().unwrap();
    let result = grad(&home)
        .args(["train", "--cloud", "--plan"])
        .env("GRADIATED_BASE_URL", "http://127.0.0.1:1")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("Cloud profile"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn direct_plan_supports_the_local_alias_and_rejects_nf4_on_cpu() {
    let home = tempfile::tempdir().unwrap();
    fs::write(
        home.path().join("train.jsonl"),
        r#"{"prompt":"Hi","completion":"Hello"}"#,
    )
    .unwrap();
    let mut cli = grad(&home);
    cli.args([
        "train",
        "--local",
        "--device",
        "cpu",
        "--plan",
        "--recipe",
        "sft",
        "--model",
        "test/tiny-qwen3",
        "--name",
        "tiny",
        "--dataset",
        "train.jsonl",
    ]);
    let plan = cli.output().unwrap();
    assert!(
        plan.status.success(),
        "{}",
        String::from_utf8_lossy(&plan.stderr)
    );
    let human = String::from_utf8_lossy(&plan.stdout);
    assert!(
        human.contains("cpu") && human.contains("Cloud estimate"),
        "{human}"
    );
    let nf4 = cli.arg("--qlora").output().unwrap();
    assert!(!nf4.status.success());
    assert!(
        String::from_utf8_lossy(&nf4.stderr).contains("CUDA"),
        "{}",
        String::from_utf8_lossy(&nf4.stderr)
    );
}
