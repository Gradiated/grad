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
        .env_remove("GRAD_TRAINER_DEVICE")
        .env_remove("GRAD_DATABASE_URL")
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
    for args in [vec!["local"], vec!["local", "up"]] {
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
    let detail = String::from_utf8_lossy(&busy.stderr);
    assert!(detail.contains("free port") && detail.contains("--port"));
    assert!(detail.contains(&port.local_addr().unwrap().to_string()));
}

#[test]
fn doctor_explains_how_to_create_a_missing_local_profile() {
    let home = tempfile::tempdir().unwrap();
    let result = grad(&home)
        .env("GRADIATED_PROFILE", "local")
        .arg("doctor")
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&result.stdout);
    assert!(report.contains("grad local"), "{report}");
    assert!(!report.contains("grad login"), "{report}");
}

#[test]
fn json_usage_keeps_required_flags() {
    let home = tempfile::tempdir().unwrap();
    let result = grad(&home)
        .args(["keys", "create", "--name", "qa-key", "--json"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    let payload: serde_json::Value = serde_json::from_slice(&result.stderr).unwrap();
    let message = payload["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("--scopes") && !message.contains("Usage:"),
        "{message}"
    );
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

fn assert_preflight_error(home: &TempDir, args: &[&str], message: &str) {
    // Any invocation, including a preview's HF fetch, must fail this test.
    let uv = home.path().join("uv");
    fs::write(&uv, "#!/bin/sh\necho called > runtime-started\nexit 1\n").unwrap();
    fs::set_permissions(&uv, fs::Permissions::from_mode(0o700)).unwrap();
    let output = grad(home)
        .env_remove("GRAD_TRAINER_PYTHON")
        .env("PATH", home.path())
        .env("GRAD_SERVER_BIN", "/bin/sh")
        .arg("--json")
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{args:?} {stderr}");
    assert!(output.stdout.is_empty());
    let result: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(result["error"]["code"], "usage_error");
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .contains(message),
        "{stderr}"
    );
    assert!(!home.path().join("runtime-started").exists());
    assert!(!home.path().join("gradiated/local/runtime").exists());
}

#[test]
fn rejects_bad_devices_before_fetching_data_or_installing_a_runtime() {
    let home = tempfile::tempdir().unwrap();
    let mut invalid = vec!["bogus", "cpu:0", "mps:0", "cuda:-1", "rocm:", "xpu:0"];
    if cfg!(target_os = "macos") {
        invalid.extend(["cuda:99", "cuda", "rocm:0", "rocm"]);
    } else {
        invalid.push("mps");
    }
    let train = [
        "--recipe",
        "sft",
        "--model",
        "test/tiny-qwen3",
        "--name",
        "tiny",
        "--dataset",
        "hf://owner/data@rev",
    ];
    for selector in invalid {
        for alias in ["--local", "--direct"] {
            let mut args = vec!["train", alias, "--device", selector, "--plan"];
            args.extend(train);
            assert_preflight_error(&home, &args, selector);
        }
    }
    assert_preflight_error(&home, &["local", "up", "--device", "cpu:0"], "cpu:0");
    let mut args = vec!["train", "--local", "--device", "cpu", "--plan", "--qlora"];
    args.extend(train);
    assert_preflight_error(&home, &args, "CUDA");
}

#[test]
fn serve_reports_missing_bundle_before_starting_python() {
    let home = tempfile::tempdir().unwrap();
    assert_preflight_error(
        &home,
        &["serve", "missing.grad.tar.gz"],
        "missing.grad.tar.gz",
    );
    assert_preflight_error(&home, &["serve", "."], "bundle file");
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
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
    #[cfg(target_os = "macos")]
    let cases = [("cpu", "mps"), ("mps", "mps"), ("auto", "mps")];
    #[cfg(target_os = "linux")]
    let cases = [
        ("cpu", "cpu"),
        ("cuda:1", "gpu"),
        ("rocm:0", "rocm"),
        ("cuda:0", "gpu,nf4"),
    ];
    for (device, locks) in cases {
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
fn rejects_invalid_micro_batch_options() {
    let home = tempfile::tempdir().unwrap();
    for args in [
        vec!["train", "--micro-batch-tokens", "1024"],
        vec!["train", "--local", "--micro-batch-tokens", "0"],
        vec![
            "train",
            "--local",
            "--recipe",
            "dpo",
            "--name",
            "test",
            "--dataset",
            "test.jsonl",
            "--micro-batch-tokens",
            "512",
        ],
    ] {
        let result = grad(&home).args(&args).output().unwrap();
        assert_eq!(result.status.code(), Some(2), "{args:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("--micro-batch-tokens"),
            "{args:?} {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn local_sft_sizes_the_embedded_trainer_plan_and_honors_the_override() {
    // Replace only device discovery. Run the real core planner and packaged Python.
    let home = tempfile::tempdir().unwrap();
    let python = home.path().join("mock-metal");
    fs::write(
        &python,
        r#"#!/usr/bin/env python3
import sys
sys.path.insert(0, sys.argv[-1])
from grad_trainer import direct, placement
direct.resolve_device = lambda _: placement.Device("mps", "Apple Metal", 25.9)
direct.main()
"#,
    )
    .unwrap();
    fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();
    let rows = (0..32)
        .map(|i| {
            serde_json::json!({
                "session_id": i.to_string(), "prompt": "hello ".repeat(1400), "completion": "ok",
            })
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(home.path().join("train.jsonl"), rows).unwrap();
    let plan = |batch: &str, extra: &[&str]| {
        let out = grad(&home)
            .env("GRAD_TRAINER_PYTHON", &python)
            .args([
                "train",
                "--local",
                "--plan",
                "--recipe",
                "sft",
                "--name",
                "demo",
                "--model",
                "qwen/qwen3.5-0.8b",
                "--dataset",
                "train.jsonl",
                "--batch-size",
                batch,
            ])
            .args(extra)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    for batch in ["2", "8"] {
        let human = plan(batch, &[]);
        for label in [
            "(auto)",
            "est. passes / step",
            "unsplit batch estimate",
            "est. peak training memory",
            "uncalibrated",
        ] {
            assert!(human.contains(label), "{human}");
        }
        let json: serde_json::Value = serde_json::from_str(&plan(batch, &["--json"])).unwrap();
        let data = &json["data"];
        assert_eq!(data["sft_memory"]["accumulation_steps"].to_string(), batch);
        assert!(data["peak_training_memory_gib"].as_f64().unwrap() < 25.9);
        assert_eq!(data["resolved_config"]["batch_size"].to_string(), batch);
    }
    let tuned = plan("8", &["--micro-batch-tokens", "16384", "--json"]);
    let json: serde_json::Value = serde_json::from_str(&tuned).unwrap();
    let data = &json["data"];
    assert_eq!(data["resolved_config"]["micro_batch_tokens"], 16384);
    assert_eq!(data["resolved_config"]["batch_size"], 8);
    assert_eq!(data["sft_memory"]["automatic"], false);
    assert!(data["peak_training_memory_gib"].as_f64().unwrap() > 25.9);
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
    assert!(
        human.contains("auto (model size)") && human.contains("auto (model context)"),
        "{human}"
    );
    assert!(
        human.contains("peak training memory") && human.contains("unknown"),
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
fn direct_resume_uses_the_saved_rule_and_still_checks_the_config_and_data() {
    use serde_json::json;
    use sha2::{Digest, Sha256};

    let home = tempfile::tempdir().unwrap();
    let row = json!({"prompt":"Hi","completion":"Hello"});
    let dataset = home.path().join("train.jsonl");
    fs::write(&dataset, row.to_string()).unwrap();
    let request =
        json!({"name":"tiny","dataset":"local","recipe":{"kind":"sft","model":"test/tiny-qwen3"}});
    let rows = [row];
    let saved = grad_core::plan_with_rule(&request, &rows, 1, Some("auto@2")).unwrap();
    let plan_path = home.path().join("plan.json");
    fs::write(&plan_path, saved.to_string()).unwrap();
    fs::write(
        home.path().join("records.sha256"),
        hex::encode(Sha256::digest(serde_json::to_vec(&rows).unwrap())),
    )
    .unwrap();
    let resume = |extra: &[&str]| {
        let output = grad(&home)
            .args([
                "train",
                "--local",
                "--device",
                "cpu",
                "--resume",
                ".",
                "--recipe",
                "sft",
                "--model",
                "test/tiny-qwen3",
                "--name",
                "tiny",
                "--dataset",
                "train.jsonl",
            ])
            .args(extra)
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    // Reaching checkpoint lookup proves the real trainer accepted the saved identity.
    let same = resume(&[]);
    assert!(same.contains("no complete checkpoint"), "{same}");
    let mismatch = "Resume requires the original training configuration and records";
    assert!(resume(&["--epochs", "2"]).contains(mismatch));

    let mut unsupported = saved.clone();
    unsupported["resolved_config"]["rule_version"] = json!("auto@1");
    fs::write(&plan_path, unsupported.to_string()).unwrap();
    let error = resume(&[]);
    assert!(
        error.contains("auto@1") && error.contains("original Grad version"),
        "{error}"
    );
    fs::write(&plan_path, saved.to_string()).unwrap();

    fs::write(dataset, r#"{"prompt":"Hi","completion":"Changed"}"#).unwrap();
    assert!(resume(&[]).contains(mismatch));
    fs::write(plan_path, "{}").unwrap();
    assert!(resume(&[]).contains("Missing rule_version"));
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
        fs::write(home.path().join("model.grad.tar.gz"), b"fixture").unwrap();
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

fn run_local(home: &TempDir, args: &[&str]) -> serde_json::Value {
    let output = grad(home)
        .args(["--json", "local"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "local {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["ok"], true);
    value["data"].clone()
}

#[test]
fn detached_lifecycle_preserves_profiles_and_stops_only_the_locked_instance() {
    use serde_json::{json, Value};
    let home = tempfile::tempdir().unwrap();
    let dir = home.path().join("gradiated/local");
    fs::create_dir_all(&dir).unwrap();
    let busy = TcpListener::bind("127.0.0.1:0").unwrap();
    let saved = format!("http://{}", busy.local_addr().unwrap());
    let profile = json!({"base_url":saved, "api_key":"test_admin",
        "s3_secret_key":"test_storage","secrets_key":"test_encryption","trainer_key":"test_trainer"});
    let config = home.path().join("gradiated/config.json");
    fs::write(
        &config,
        json!({"default_profile":"other", "profiles":{
            "local":profile, "local-compose":{"api_key":"existing"}, "other":{"api_key":"unrelated"}
        }})
        .to_string(),
    )
    .unwrap();
    fs::write(dir.join("ports.json"), "legacy").unwrap();

    // Model the server's control protocol independently of the full
    // PostgreSQL/Valkey smoke test. An orphan cannot outlive this test suite.
    let server = home.path().join("server");
    fs::write(
        &server,
        r#"#!/usr/bin/env python3
import fcntl, http.server, json, os, pathlib, signal, socket, tempfile, threading
signal.alarm(30)
root = pathlib.Path(os.environ["GRAD_STORAGE_DIR"])
owner = (root / "server.lock").open("w")
fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health/ready" else 404)
        self.end_headers()
    def log_message(self, *args):
        pass
port = int(os.environ["PORT"])
api = http.server.HTTPServer(("127.0.0.1", port), Handler)
threading.Thread(target=api.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    path = tmp + "/control.sock"
    control = socket.socket(socket.AF_UNIX)
    control.bind(path)
    control.listen()
    (root / "server.json").write_text(json.dumps({
        "pid":os.getpid(), "port":port, "socket":path,
        "device":os.environ["GRAD_TRAINER_DEVICE"], "detached":True, "managed_database":True
    }))
    print("Starting PostgreSQL 17", flush=True)
    print("first line", flush=True)
    print("ready", flush=True)
    assert control.accept()[0].recv(8) == b"shutdown"
    (root / "stopped").touch()
"#,
    )
    .unwrap();
    fs::set_permissions(&server, fs::Permissions::from_mode(0o700)).unwrap();
    // A diagnostic reader can exit before startup completes.
    let (reader, writer) = std::os::unix::net::UnixStream::pair().unwrap();
    drop(reader);
    let status = grad(&home)
        .args(["local", "up", "-d", "--device", "cpu", "--timeout", "10"])
        .stderr(std::os::fd::OwnedFd::from(writer))
        .output()
        .unwrap();
    assert!(status.status.success());
    let up = run_local(&home, &["status"]);
    let output = String::from_utf8(status.stdout).unwrap();
    assert!(
        output.contains(&format!(
            "Grad ready at {} on cpu (PID {},",
            up["url"].as_str().unwrap(),
            up["pid"]
        )),
        "{output}"
    );
    assert_eq!(up["healthy"], true);
    assert_eq!(up["device"], "cpu");
    assert_ne!(up["url"], saved);
    assert_eq!(run_local(&home, &["up", "-d"])["pid"], up["pid"]);
    assert_eq!(run_local(&home, &["status"])["pid"], up["pid"]);
    assert_eq!(
        run_local(&home, &["logs", "--tail", "1"])["lines"],
        json!(["ready"])
    );
    let conflict = grad(&home)
        .args(["local", "up", "-d", "--device", "mps"])
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    run_local(&home, &["down"]);
    let root = dir.join("native");
    assert!(root.join("stopped").exists());
    // A stale PID file must never authorize a signal to an unrelated process.
    let metadata = root.join("server.json");
    let mut stale: Value = serde_json::from_slice(&fs::read(&metadata).unwrap()).unwrap();
    stale["pid"] = std::process::id().into();
    fs::write(&metadata, stale.to_string()).unwrap();
    assert_eq!(run_local(&home, &["status"])["running"], false);
    run_local(&home, &["down"]);
    let pending = run_local(&home, &["up", "--device", "cpu", "--no-wait"]);
    assert_eq!(pending["running"], true);
    let restarted = run_local(&home, &["up", "--device", "cpu"]);
    assert_eq!(restarted["pid"], pending["pid"]);
    assert_eq!(restarted["healthy"], true);
    let conflict = grad(&home)
        .env(
            "GRAD_PORT",
            if restarted["port"] == 18899 {
                "18898"
            } else {
                "18899"
            },
        )
        .args(["local", "up", "-d"])
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    assert_eq!(restarted["url"], up["url"]);
    assert!(!grad(&home)
        .args(["local", "reset", "--non-interactive"])
        .output()
        .unwrap()
        .status
        .success());
    let cached = "pg-17.12.0-beta.19-darwin-arm64";
    let database = root.join("database");
    fs::create_dir_all(database.join(cached).join("bin")).unwrap();
    fs::write(database.join(cached).join("bin/pg_ctl"), "cached").unwrap();
    fs::create_dir_all(database.join("pgdata-17")).unwrap();
    fs::write(database.join("postgres.log"), "log").unwrap();
    fs::create_dir_all(root.join("valkey")).unwrap();
    fs::write(root.join("artifact"), "data").unwrap();
    run_local(&home, &["reset", "--yes"]);
    assert!(!root.exists());
    assert_eq!(
        fs::read_to_string(dir.join("postgres").join(cached).join("bin/pg_ctl")).unwrap(),
        "cached"
    );
    assert_eq!(fs::read_dir(dir.join("postgres")).unwrap().count(), 1);
    run_local(&home, &["reset", "--yes"]);
    assert_eq!(
        fs::read_to_string(dir.join("ports.json")).unwrap(),
        "legacy"
    );
    let saved: Value = serde_json::from_slice(&fs::read(config).unwrap()).unwrap();
    assert_eq!(saved["default_profile"], "other");
    assert_eq!(saved["profiles"]["other"]["api_key"], "unrelated");
    assert_eq!(saved["profiles"]["local-compose"]["api_key"], "existing");
    assert_eq!(saved["profiles"]["local-compose-2"], profile);
    assert_eq!(saved["profiles"]["local"]["api_key"], profile["api_key"]);
}

#[test]
fn detached_startup_only_reports_current_progress_to_humans() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join("gradiated/local/native");
    fs::create_dir_all(&root).unwrap();
    fs::write(
        root.join("grad-server.log"),
        "Downloading PostgreSQL 17: 42 MiB\n",
    )
    .unwrap();
    let server = home.path().join("server");
    fs::write(
        &server,
        r#"#!/bin/sh
echo "unrelated log"
echo "Waiting for another PostgreSQL 17 installer" >&2
echo "Downloading PostgreSQL 17: 7 MiB of 114 MiB" >&2
echo "PostgreSQL 17 verified. Installing…" >&2
echo "Initializing PostgreSQL 17" >&2
exit 1
"#,
    )
    .unwrap();
    fs::set_permissions(server, fs::Permissions::from_mode(0o700)).unwrap();
    for json in [false, true] {
        let mut cli = grad(&home);
        if json {
            cli.arg("--json");
        }
        let result = cli
            .args(["local", "up", "-d", "--device", "cpu"])
            .output()
            .unwrap();
        assert!(!result.status.success());
        let err = String::from_utf8_lossy(&result.stderr);
        assert!(result.stdout.is_empty());
        assert!(
            !err.contains("42 MiB") && !err.contains("unrelated log"),
            "{err}"
        );
        if json {
            assert!(
                serde_json::from_slice::<serde_json::Value>(&result.stderr).is_ok(),
                "{err}"
            );
        } else {
            assert!(
                err.contains("Waiting for another PostgreSQL 17 installer")
                    && err.contains("7 MiB of 114 MiB")
                    && err.contains("Initializing PostgreSQL 17"),
                "{err}"
            );
        }
    }
}

#[test]
fn closed_stderr_preserves_the_error_exit_code() {
    let home = tempfile::tempdir().unwrap();
    for json in [false, true] {
        let (reader, writer) = std::os::unix::net::UnixStream::pair().unwrap();
        drop(reader);
        let mut cli = grad(&home);
        if json {
            cli.arg("--json");
        }
        let status = cli
            .env("GRAD_PORT", "invalid")
            .args(["local", "up"])
            .stderr(std::os::fd::OwnedFd::from(writer))
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(2));
    }
}

#[test]
fn failed_detached_launch_is_reported_with_logs_and_cleanup() {
    let home = tempfile::tempdir().unwrap();
    let server = home.path().join("server");
    fs::write(&server, "#!/bin/sh\necho 'server failed' >&2\nexit 2\n").unwrap();
    fs::set_permissions(&server, fs::Permissions::from_mode(0o700)).unwrap();
    let output = grad(&home)
        .args(["local", "up", "-d", "--device", "cpu"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("grad local logs"));
    assert_eq!(run_local(&home, &["logs"])["lines"][0], "server failed");
    fs::write(&server, "#!/bin/sh\nexec sleep 20\n").unwrap();
    let output = grad(&home)
        .args(["local", "up", "-d", "--timeout", "0", "--device", "cpu"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("timed out"));
    assert_eq!(run_local(&home, &["status"])["running"], false);
}
