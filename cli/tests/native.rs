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

#[cfg(target_os = "linux")]
#[test]
fn direct_hf_fetch_reuses_the_training_locks_even_for_previews() {
    let home = tempfile::tempdir().unwrap();
    let uv = home.path().join("uv");
    fs::write(
        &uv,
        r#"#!/usr/bin/env python3
import json, os, pathlib, sys
request = json.load(sys.stdin)
device = os.environ["GRAD_TRAINER_DEVICE"]
assert device == os.environ["EXPECTED_DEVICE"], device
locks = [pathlib.Path(arg).name for arg in sys.argv if arg.endswith(".lock")]
expected = ["requirements-" + name + ".lock" for name in os.environ["EXPECTED_LOCKS"].split(",")]
if request["action"] == "fetch":
    assert locks == expected, locks
    pathlib.Path(request["path"]).write_text('{"prompt":"Hi","completion":"Hello"}\n')
    print("{}")
else:
    assert request["action"] == "train" and request["plan"]
    assert locks == ([] if device == "cpu" else expected), locks
    plan = request["resolved"]
    plan["device"] = {"id": device, "name": "selected hardware"}
    print(json.dumps(plan))
"#,
    )
    .unwrap();
    fs::set_permissions(uv, fs::Permissions::from_mode(0o700)).unwrap();
    let path = std::env::join_paths(
        std::iter::once(home.path().to_owned())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    for (device, locks) in [
        ("cpu", "cpu"),
        ("cuda:1", "gpu"),
        ("rocm:0", "rocm"),
        ("cuda:0", "gpu,nf4"),
    ] {
        let mut cli = grad(&home);
        cli.env_remove("GRAD_TRAINER_PYTHON")
            .env("PATH", &path)
            .env("EXPECTED_DEVICE", device)
            .env("EXPECTED_LOCKS", locks)
            .args([
                "train",
                "--direct",
                "--device",
                device,
                "--plan",
                "--recipe",
                "sft",
                "--model",
                "test/tiny-qwen3",
                "--name",
                "tiny",
                "--dataset",
                "hf://owner/data@rev",
            ]);
        if locks == "gpu,nf4" {
            cli.arg("--qlora");
        }
        let output = cli.output().unwrap();
        assert!(
            output.status.success(),
            "{device}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("selected hardware"));
    }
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

#[test]
fn cli_waits_for_the_runtime_to_drain_on_interrupt_and_termination() {
    use rustix::process::{kill_process, Pid, Signal};
    use std::time::{Duration, Instant};
    for (signal, code) in [(Signal::INT, 130), (Signal::TERM, 143)] {
        let home = tempfile::tempdir().unwrap();
        let runtime = home.path().join("runtime");
        fs::write(
            &runtime,
            r#"#!/usr/bin/env python3
import json, pathlib, signal, sys, time
assert json.load(sys.stdin)["action"] == "serve"
def stop(number, frame):
    time.sleep(0.2)
    pathlib.Path("drained").write_text(str(number))
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
pathlib.Path("ready").touch()
signal.alarm(10)
while True:
    signal.pause()
"#,
        )
        .unwrap();
        fs::set_permissions(&runtime, fs::Permissions::from_mode(0o700)).unwrap();
        let mut child = grad(&home)
            .args(["serve", "model.grad.tar.gz"])
            .env("GRAD_TRAINER_PYTHON", runtime)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(8);
        while !home.path().join("ready").exists() {
            assert!(child.try_wait().unwrap().is_none() && Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
        kill_process(Pid::from_child(&child), signal).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(code));
        let received = fs::read_to_string(home.path().join("drained")).unwrap();
        assert_eq!(received, (code - 128).to_string());
    }
}
