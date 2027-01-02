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
fn workspace_is_lazy_and_preserves_config_on_startup_errors() {
    let home = tempfile::tempdir().unwrap();
    let result = grad(&home).args(["local", "up"]).output().unwrap();
    assert_eq!(result.status.code(), Some(2));
    let out = grad(&home)
        .args(["--profile", "local", "ui", "--no-open"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("grad-server"));
    let port = TcpListener::bind("127.0.0.1:0").unwrap();
    let busy = grad(&home)
        .env("GRAD_PORT", port.local_addr().unwrap().port().to_string())
        .args(["runs", "list"])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&busy.stderr).contains("free port"));
    assert!(!home.path().join("gradiated/config.json").exists());
}

#[test]
fn json_usage_keeps_required_flags() {
    let home = tempfile::tempdir().unwrap();
    let result = grad(&home)
        .args(["keys", "create", "--json"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    let payload: serde_json::Value = serde_json::from_slice(&result.stderr).unwrap();
    let message = payload["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("--name") && !message.contains("Usage:"),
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
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env("HIP_VISIBLE_DEVICES", "")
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
    let mut invalid = vec![
        "bogus", "cpu:0", "mps:0", "cuda:-1", "rocm:", "xpu:0", "cuda:99", "cuda", "rocm:0", "rocm",
    ];
    if !cfg!(target_os = "macos") {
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
        if !output.status.success() && matches!(locks, "gpu" | "gpu,nf4" | "rocm") {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let expected = if locks == "rocm" {
                "No AMD GPU is visible"
            } else {
                "No NVIDIA GPU is visible"
            };
            assert!(stderr.contains(expected), "{device}: {stderr}");
            continue;
        }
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
        human.contains("cpu")
            && human.contains("no Grad charges")
            && !human.contains("Cloud estimate"),
        "{human}"
    );
    let linked = grad(&home)
        .args(cli.get_args())
        .args(["--project", "ablations", "--json"])
        .output()
        .unwrap();
    assert!(linked.status.success());
    let json: serde_json::Value = serde_json::from_slice(&linked.stdout).unwrap();
    assert_eq!(json["data"]["project"], "ablations");
    let nf4 = cli.arg("--qlora").output().unwrap();
    assert!(!nf4.status.success());
    assert!(
        String::from_utf8_lossy(&nf4.stderr).contains("CUDA"),
        "{}",
        String::from_utf8_lossy(&nf4.stderr)
    );
}

#[test]
fn direct_dpo_plan_uses_the_numbers_written_to_the_snapshot() {
    use serde_json::{json, Value};

    let home = tempfile::tempdir().unwrap();
    let turn = |v: Value| json!({"role":"assistant","content":[{"type":"text","text":v}]});
    let a = turn(json!([1e20]));
    let b = turn(json!("[100000000000000000000]"));
    let direct = json!({"chosen":[a,a],"rejected":[b,b]});
    let side = |role: &str, output: Value| {
        json!({
            "schema":"grad.trajectory/1","group_id":"pair","role":role,
            "input":{"messages":[{"role":"user","content":"Q"}]},
            "output":{"turns":[output]}
        })
    };
    let chosen = side("chosen", a);
    let rejected = side("rejected", b);
    fs::write(
        home.path().join("train.jsonl"),
        format!("{direct}\n{chosen}\n{rejected}\n"),
    )
    .unwrap();
    let plan = || {
        grad(&home)
            .args([
                "train",
                "--local",
                "--device",
                "cpu",
                "--plan",
                "--recipe",
                "dpo",
                "--model",
                "test/tiny-qwen3",
                "--name",
                "tiny",
                "--dataset",
                "train.jsonl",
                "--eval-fraction",
                "0",
                "--json",
            ])
            .output()
            .unwrap()
    };
    let output = plan();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    // The promptless row is skipped. The trajectory responses differ because
    // the serialized float renders as [1e+20], not as an integer.
    assert_eq!(result["data"]["usable_records"], 1);

    // Insert the original number token directly. Going through json! first
    // would already turn it into the very float this test distinguishes.
    let digits = "18446744073709551617";
    let raw = json!({"prompt":"private prompt","chosen":[turn(json!(["TOKEN"]))],
        "rejected":[turn(json!(format!("[{digits}]")))]});
    let source = raw.to_string().replace("\"TOKEN\"", digits);
    fs::write(home.path().join("train.jsonl"), source).unwrap();
    let output = plan();
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(err.contains("are identical"), "{err}");
    assert!(!err.contains("private prompt") && !err.contains(digits));

    // An unpaired trajectory is skipped without preventing the valid row
    // from training, even if its response contains a wide integer.
    let orphan = side("chosen", turn(json!("TOKEN")))
        .to_string()
        .replace("\"TOKEN\"", digits);
    let valid = json!({"prompt":"Q","chosen":"yes","rejected":"no"});
    fs::write(
        home.path().join("train.jsonl"),
        format!("{valid}\n{orphan}\n"),
    )
    .unwrap();
    let output = plan();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["data"]["usable_records"], 1);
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
            .args(["--profile", "local", "ui", "--no-open"])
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
        .args(["--profile", "local", "ui", "--no-open"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("grad-server.log"));
    let log = home
        .path()
        .join("gradiated/local/workspace/grad-server.log");
    assert!(fs::read_to_string(log).unwrap().contains("server failed"));
    assert!(!home.path().join("gradiated/config.json").exists());
}
