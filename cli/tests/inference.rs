use serde_json::Value;
use std::process::Command;
use tempfile::TempDir;

fn isolated_grad(home: &TempDir) -> Command {
    let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("grad"));
    cmd.env_clear()
        .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"))
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", home.path())
        .env("GRAD_TELEMETRY_DISABLED", "1");
    cmd
}

fn grad(home: &TempDir) -> Command {
    let mut cmd = isolated_grad(home);
    cmd.arg("--json");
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
    let selection = result(&mut grad(&h), &["target"]);
    assert_eq!(selection["data"]["source"], "login");
    assert!(selection["data"]["saved"].is_null());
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
        vec!["infer", model, "hi", "--cloud", "--engine", "mlx"],
        vec!["infer", model, "hi", "--cloud", "--device", "cpu"],
        vec![
            "infer", model, "hi", "--local", "--engine", "mlx", "--device", "cpu",
        ],
        vec!["optimize", model, "--context", "42"],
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
    let out = isolated_grad(&h)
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

#[test]
fn native_catalog_is_readable_without_python() {
    let h = TempDir::new().unwrap();
    let data = result(grad(&h).env("PATH", ""), &["models", "recommend"]);
    let models = data["data"]["models"].as_array().unwrap();
    assert!(!models.is_empty());
    for row in models {
        let id = row["model"].as_str().unwrap();
        let catalog = result(&mut grad(&h), &["models", "get", id, "--local"]);
        for q in ["q4", "q8"] {
            assert!(
                catalog["data"]["quantizations"][q]["bytes"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
        }
    }
}

#[cfg(unix)]
struct StopWorkers<'a>(&'a TempDir);
#[cfg(unix)]
impl Drop for StopWorkers<'_> {
    fn drop(&mut self) {
        let _ = grad(self.0).args(["stop", "--all"]).output();
    }
}

#[cfg(unix)]
fn fake_worker(home: &TempDir) -> std::path::PathBuf {
    use std::{fs, os::unix::fs::PermissionsExt};
    let worker = home.path().join("llama-server");
    fs::write(&worker,r#"#!/usr/bin/env python3
import sys,socketserver,http.server,json,os,pathlib,time
weights=pathlib.Path(sys.argv[sys.argv.index('-m')+1])
if weights.name=='override.gguf':
 if os.environ.get('GGML_TEST')=='fail': sys.exit(1)
 weights.with_suffix('.args').write_text(json.dumps(sys.argv))
if weights.name in ('override.gguf','revision.gguf'):
 weights.with_suffix('.env').write_text(os.environ.get('GGML_TEST',''))
if weights.name=='slow.gguf' or weights.with_suffix('.pause').exists():
 gate=weights.with_suffix('.waiting')
 gate.touch()
 deadline=time.monotonic()+10
 while gate.exists():
  if time.monotonic()>deadline: sys.exit(1)
  time.sleep(0.02)
revision=weights.read_text() if weights.name=='revision.gguf' else None
if revision=='unloadable':
 import signal,resource
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 os.kill(os.getpid(),signal.SIGBUS)
if weights.with_suffix('.fail').exists():
 with weights.with_suffix('.fail').open('a') as f: f.write('x')
 sys.exit(1)
if sys.argv[sys.argv.index('--alias')+1].endswith('.grad.tar.gz'):
 assert os.environ.get('HIP_VISIBLE_DEVICES')=='2'
 assert os.environ.get('GGML_TEST')=='fixture'
 assert 'GRAD_API_KEY' not in os.environ
 if sys.platform.startswith("linux"):
  assert '/extra/libs' in os.environ['LD_LIBRARY_PATH'].split(':')
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200)
  self.end_headers()
 def do_POST(self):
  req=json.loads(self.rfile.read(int(self.headers['content-length'])))
  if req["model"] != sys.argv[sys.argv.index("--alias")+1]:
   self.send_error(404)
   return
  self.send_response(200)
  self.end_headers()
  if req.get('stream'):
   chunk={'model':req['model'],'object':'chat.completion.chunk','choices':[{'index':0,'delta':{'content':req['model']}}]}
   self.wfile.write(('data: '+json.dumps(chunk)+'\n\ndata: [DONE]\n\n').encode())
   return
  msg={'role':'assistant','content':revision or str(len(req['messages']))}
  self.wfile.write(json.dumps({'model':req['model'],'object':'chat.completion','id':'chatcmpl-fixture','created':1,'choices':[{'index':0,'message':msg,'finish_reason':'stop'}],'usage':{'prompt_tokens':3,'completion_tokens':1,'total_tokens':4}}).encode())
 def log_message(self,*args): pass
socketserver.UnixStreamServer(sys.argv[sys.argv.index('--host')+1],Handler).serve_forever()
"#).unwrap();
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
    worker
}

#[cfg(unix)]
fn kill_worker(pid: u64) {
    let pid = pid.to_string();
    assert!(Command::new("kill")
        .args(["-KILL", &pid])
        .status()
        .unwrap()
        .success());
    // The manager may not have reaped the worker yet.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let status = Command::new("ps")
            .args(["-p", &pid, "-o", "stat="])
            .output()
            .unwrap();
        let state = String::from_utf8_lossy(&status.stdout);
        if state.trim().is_empty() || state.trim_start().starts_with('Z') {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "worker did not exit");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn offline_cpu_can_reuse_accelerated_builds_with_hidden_gpus() {
    for (backend, mask, device) in [
        ("cuda-x64", "CUDA_VISIBLE_DEVICES", "auto"),
        ("cuda-x64", "CUDA_VISIBLE_DEVICES", "cpu"),
        ("cuda-sm103-x64", "CUDA_VISIBLE_DEVICES", "auto"),
        ("vulkan-x64", "HIP_VISIBLE_DEVICES", "auto"),
        ("vulkan-x64", "HIP_VISIBLE_DEVICES", "cpu"),
        ("vulkan-x64", "ROCR_VISIBLE_DEVICES", "cpu"),
    ] {
        let home = TempDir::new().unwrap();
        let _stop = StopWorkers(&home);
        let release: Value =
            serde_json::from_str(include_str!("../src/native/releases.json")).unwrap();
        let dir = home
            .path()
            .join(".local/share/gradiated/local/inference-v2")
            .join(release["engines"][backend]["sha256"].as_str().unwrap());
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .unwrap();
        let binary = dir.join("llama-server");
        std::fs::rename(fake_worker(&home), &binary).unwrap();
        let model = home.path().join("override.gguf");
        std::fs::write(&model, "weights").unwrap();
        use std::os::unix::ffi::OsStrExt;
        let response = result(
            grad(&home).env(mask, "-1").env(
                "LD_LIBRARY_PATH",
                std::ffi::OsStr::from_bytes(b"/tmp/invalid-\xff"),
            ),
            &[
                "infer",
                model.to_str().unwrap(),
                "hello",
                "--local",
                "--offline",
                "--device",
                device,
            ],
        );
        assert_eq!(response["ok"], true, "{response}");
        let ps = result(&mut grad(&home), &["ps"]);
        assert_eq!(ps["data"][0]["profile"], "cpu", "{ps}");
        let args = std::fs::read_to_string(model.with_extension("args")).unwrap();
        assert!(args.contains(r#""--device", "none""#), "{args}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn cached_cuda_override_respects_the_served_workers_device_mask() {
    let home = TempDir::new().unwrap();
    let _stop = StopWorkers(&home);
    let release: Value = serde_json::from_str(include_str!("../src/native/releases.json")).unwrap();
    let dir = home
        .path()
        .join(release["engines"]["cuda-x64"]["sha256"].as_str().unwrap());
    std::fs::create_dir(&dir).unwrap();
    let binary = dir.join("llama-server");
    std::fs::rename(fake_worker(&home), &binary).unwrap();
    let model = home.path().join("override.gguf");
    std::fs::write(&model, "weights").unwrap();
    let id = model.to_str().unwrap();
    let run = |mask: &str, args: &[&str]| {
        result(
            grad(&home)
                .env("GRAD_LLAMA_SERVER", &binary)
                .env("CUDA_VISIBLE_DEVICES", mask),
            args,
        )
    };
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let served = run(
        "0",
        &["serve", id, "--detach", "--offline", "--port", &port],
    );
    assert_eq!(served["ok"], true, "{served}");
    let request = ["infer", id, "prompt", "--local", "--offline"];
    let excluded = run("1", &request);
    assert!(
        excluded["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("in use")),
        "{excluded}"
    );
    assert_eq!(run("0", &request)["ok"], true);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn explicit_override_of_cached_engine_shares_served_worker_and_retunes_idle_worker() {
    let home = TempDir::new().unwrap();
    let _stop = StopWorkers(&home);
    let release: Value = serde_json::from_str(include_str!("../src/native/releases.json")).unwrap();
    let hash = release["engines"]["ubuntu-x64"]["sha256"].as_str().unwrap();
    let storage = home.path().join("storage");
    std::fs::create_dir(&storage).unwrap();
    std::os::unix::fs::symlink(&storage, home.path().join(".local")).unwrap();
    let dir = storage
        .join("share/gradiated/local/inference-v2")
        .join(hash);
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .unwrap();
    let binary = dir.join("llama-server");
    std::fs::rename(fake_worker(&home), dir.join("llama-server-b123")).unwrap();
    std::os::unix::fs::symlink("llama-server-b123", &binary).unwrap();
    let link = home.path().join("custom");
    std::os::unix::fs::symlink(&binary, &link).unwrap();
    let model = home.path().join("override.gguf");
    std::fs::write(&model, "weights").unwrap();
    let id = model.to_str().unwrap();
    let request = ["infer", id, "prompt", "--local", "--offline"];
    let args = || std::fs::read_to_string(model.with_extension("args")).unwrap();
    let custom = || result(grad(&home).env("GRAD_LLAMA_SERVER", &link), &request);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let serve = ["serve", id, "--detach", "--offline", "--port", &port];
    let pid = || {
        result(&mut grad(&home), &["ps"])["data"][0]["pid"]
            .as_u64()
            .unwrap()
    };
    let reservation =
        std::fs::File::create(dir.parent().unwrap().join("performance.lock")).unwrap();
    reservation.try_lock().unwrap();
    let blocked = result(&mut grad(&home), &serve);
    assert!(
        blocked["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Calibration"),
        "{blocked}"
    );
    reservation.unlock().unwrap();
    assert_eq!(result(&mut grad(&home), &serve)["ok"], true);
    assert!(args().contains("--ctx-checkpoints"));
    assert!(reservation.try_lock().is_err());
    let original = pid();
    let attached = custom();
    assert_eq!(attached["ok"], true, "{attached}");
    assert_eq!(pid(), original);
    assert!(args().contains("--ctx-checkpoints"));

    // Recover the service with its original flags even if an override
    // triggers the restart.
    kill_worker(original);
    let recovered = custom();
    assert_eq!(recovered["ok"], true, "{recovered}");
    assert_ne!(pid(), original);
    assert!(args().contains("--ctx-checkpoints"));

    // Explicit serve can repair a dead server with new launch options.
    // Failed attempts must preserve the endpoint for the next client.
    kill_worker(pid());
    let refused = result(
        grad(&home)
            .env("GRAD_LLAMA_SERVER", &link)
            .env("GGML_TEST", "fail"),
        &serve,
    );
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(
        result(&mut grad(&home), &["ps"])["data"][0]["endpoint"],
        format!("http://127.0.0.1:{port}/v1")
    );
    let replaced = result(grad(&home).env("GRAD_LLAMA_SERVER", &link), &serve);
    assert_eq!(replaced["ok"], true, "{replaced}");
    assert!(!args().contains("--ctx-checkpoints"));

    // An override should still change the next launch of an idle worker.
    assert_eq!(result(&mut grad(&home), &["stop", "--all"])["ok"], true);
    assert_eq!(result(&mut grad(&home), &request)["ok"], true);
    assert!(args().contains("--ctx-checkpoints"));
    assert_eq!(custom()["ok"], true);
    for flag in ["--ctx-checkpoints", "--threads", "--no-repack"] {
        assert!(!args().contains(flag));
    }

    // Restart from the canonical executable after the cache symlink disappears.
    let serving = result(grad(&home).env("GRAD_LLAMA_SERVER", &link), &serve);
    assert_eq!(serving["ok"], true, "{serving}");
    let served = result(&mut grad(&home), &["ps"])["data"][0]["model"].clone();
    std::fs::remove_file(&binary).unwrap();
    assert_eq!(planned_runtime(&home).await, "ubuntu-x64");
    let original = pid();
    kill_worker(original);
    let response = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(200))
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&serde_json::json!({"model":served,"messages":[{"role":"user","content":"test"}]}))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success(), "{response:?}");
    assert_ne!(pid(), original);

    // Reloading new weights changes the model but keeps the executable.
    let restarted = pid();
    kill_worker(restarted);
    std::fs::write(&model, "updated weights").unwrap();
    let reloaded = result(
        grad(&home).env("GRAD_LLAMA_SERVER", dir.join("llama-server-b123")),
        &serve,
    );
    assert_eq!(reloaded["ok"], true, "{reloaded}");
    assert_ne!(pid(), restarted);

    assert_eq!(planned_runtime(&home).await, "ubuntu-x64");

    // A fresh worker launched without the cache link starts as custom.
    // Restoring that link must let a later reload identify the build.
    assert_eq!(result(&mut grad(&home), &["stop", "--all"])["ok"], true);
    let serve_direct = || {
        result(
            grad(&home).env("GRAD_LLAMA_SERVER", dir.join("llama-server-b123")),
            &serve,
        )
    };
    assert_eq!(serve_direct()["ok"], true);
    assert_eq!(planned_runtime(&home).await, "custom");
    std::os::unix::fs::symlink("llama-server-b123", &binary).unwrap();
    kill_worker(pid());
    std::fs::write(&model, "restored weights").unwrap();
    assert_eq!(serve_direct()["ok"], true);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(planned_runtime(&home).await, "ubuntu-x64");
}

#[cfg(unix)]
fn manager_socket(home: &TempDir) -> String {
    use sha2::{Digest, Sha256};
    let root = home
        .path()
        .join(".local/share/gradiated/local/inference-v2");
    let hash = hex::encode(Sha256::digest(root.as_os_str().as_encoded_bytes()));
    format!(
        "/tmp/grad-{}-{}/manager.sock",
        rustix::process::getuid().as_raw(),
        &hash[..20]
    )
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn loads_retry_idle_shutdown_but_respect_stop_all() {
    use axum::{routing::post, Json, Router};
    for code in ["manager_draining", "native_runtime", "insufficient_memory"] {
        let home = TempDir::new().unwrap();
        let _stop = StopWorkers(&home);
        let model = home.path().join("revision.gguf");
        std::fs::write(&model, "fresh").unwrap();
        // Initialize the private socket directory without starting a daemon.
        assert_eq!(result(&mut grad(&home), &["ps"])["ok"], true);
        let path = manager_socket(&home);
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        let app = Router::new().route(
            "/control",
            post(move |Json(op): Json<Value>| {
                let path = path.clone();
                async move {
                    if op["op"] == "plan" {
                        return Json(serde_json::json!({"available":0, "loaded":{}}));
                    }
                    assert_eq!(op["op"], "load");
                    std::fs::remove_file(path).unwrap();
                    Json(serde_json::json!({"error":"load rejected", "code":code}))
                }
            }),
        );
        let old = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let response = result(
            grad(&home).env("GRAD_LLAMA_SERVER", fake_worker(&home)),
            &[
                "infer",
                model.to_str().unwrap(),
                "test",
                "--local",
                "--offline",
            ],
        );
        old.abort();
        if code == "manager_draining" {
            assert_eq!(response["data"]["text"], "fresh", "{response}");
        } else {
            assert_eq!(response["error"]["message"], "load rejected", "{response}");
            assert_eq!(response["error"]["code"], code, "{response}");
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
async fn planned_runtime(home: &TempDir) -> Value {
    let snapshot: Value = reqwest::Client::builder()
        .unix_socket(manager_socket(home))
        .no_proxy()
        .timeout(std::time::Duration::from_secs(200))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
        .post("http://localhost/control")
        .json(&serde_json::json!({"op":"plan"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let worker = snapshot["loaded"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    worker["compact_runtime"].clone()
}

#[cfg(unix)]
#[test]
fn converted_bundle_reuses_active_quantization_and_custom_worker_environment() {
    use sha2::{Digest, Sha256};
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let bundle = home.path().join("adapter.grad.tar.gz");
    std::fs::write(&bundle, b"fixture").unwrap();
    let model = bundle.to_str().unwrap();
    let digest = hex::encode(Sha256::digest(b"fixture"));
    let dir = home
        .path()
        .join(".local/share/gradiated/local/inference-v2/bundles")
        .join(format!("{digest}-q8_0"));
    let run = |args: &[&str]| {
        result(
            grad(&home)
                .env("GRAD_LLAMA_SERVER", &worker)
                .env("GRAD_API_KEY", "fixture")
                .env("GGML_TEST", "fixture")
                .env("LD_LIBRARY_PATH", "/extra/libs")
                .env("HIP_VISIBLE_DEVICES", "2"),
            args,
        )
    };
    assert_eq!(run(&["ps"])["ok"], true);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.gguf"), b"fixture").unwrap();
    let first = run(&[
        "infer",
        model,
        "hello",
        "--local",
        "--offline",
        "--quantization",
        "q8",
    ]);
    assert_eq!(first["ok"], true);
    let ps = run(&["ps"]);
    assert_eq!(ps["data"][0]["quantization"], "q8_0");
    assert_eq!(
        result(
            grad(&home)
                .env("GRAD_LLAMA_SERVER", &worker)
                .env_remove("HIP_VISIBLE_DEVICES")
                .env_remove("GGML_TEST")
                .env("LD_LIBRARY_PATH", "/other/libs"),
            &["infer", model, "again", "--local", "--offline"]
        )["ok"],
        true
    );
    assert_eq!(ps, run(&["ps"]));
    assert_eq!(run(&["stop", "--all"])["ok"], true);
}

#[cfg(unix)]
#[test]
fn launched_clients_can_only_call_the_selected_model_with_the_session_key() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let model = home.path().canonicalize().unwrap().join("private.gguf");
    let blob = home.path().join("blob");
    fs::write(&blob, "fixture").unwrap();
    std::os::unix::fs::symlink(&blob, &model).unwrap();
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    assert_eq!(
        run(&[
            "infer",
            model.to_str().unwrap(),
            "test",
            "--local",
            "--offline"
        ])["ok"],
        true
    );
    let initial = run(&["ps"]);
    assert_eq!(initial["data"][0]["context"], 8192);
    let mut agent_pid = None;
    let path = std::env::join_paths(
        std::iter::once(home.path().to_owned())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    for agent in ["codex", "claude", "opencode"] {
        let executable = home.path().join(agent);
        fs::write(
            &executable,
            r#"#!/usr/bin/env python3
import json, os, re, sys, urllib.error, urllib.request

env = os.environ
assert not {"GRAD_API_KEY", "GRADIATED_API_KEY", "GRADIATED_TOKEN"} & env.keys()
agent = os.path.basename(sys.argv[0])
model = sys.argv[sys.argv.index("--model") + 1]
body = {"messages": [{"role": "user", "content": "test"}], "max_tokens": 8}
if agent == "codex":
    url = re.search(r'base_url = "([^"]+)"', " ".join(sys.argv))[1] + "/responses"
    key = env["GRAD_SESSION_TOKEN"]
    body = {"input": "test"}
elif agent == "claude":
    assert "ANTHROPIC_API_KEY" not in env
    url = env["ANTHROPIC_BASE_URL"] + "/v1/messages"
    key = env["ANTHROPIC_AUTH_TOKEN"]
else:
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["grad"]
    model = model.split("/", 1)[1]
    assert model in config["models"]
    url = config["options"]["baseURL"] + "/chat/completions"
    key = config["options"]["apiKey"]
assert url.startswith("http://127.0.0.1:") and key and key != "fixture"
for selected, token, expected in [(model, "wrong", 403), ("other", key, 403), (model, key, 200)]:
    data = json.dumps(dict(body, model=selected)).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=10) as res:
            assert res.status == expected and json.load(res)["model"] == model
    except urllib.error.HTTPError as error:
        assert error.code == expected
"#,
        )
        .unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
        let out = grad(&home)
            .env("PATH", &path)
            .env("GRAD_API_KEY", "fixture")
            .env("GRADIATED_API_KEY", "fixture")
            .env("GRADIATED_TOKEN", "fixture")
            .env("ANTHROPIC_API_KEY", "fixture")
            .env("GRAD_LLAMA_SERVER", &worker)
            .args(["launch", agent, "--local", "--offline", "--model"])
            .arg(&model)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{agent}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let current = run(&["ps"]);
        let workers = current["data"].as_array().unwrap();
        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0]["model"], model.to_str().unwrap());
        assert_eq!(workers[0]["context"], 32768);
        let pid = workers[0]["pid"].as_u64().unwrap();
        assert_ne!(initial["data"][0]["pid"], pid);
        assert_eq!(pid, *agent_pid.get_or_insert(pid));
    }
    assert_eq!(result(&mut grad(&home), &["stop", "--all"])["ok"], true);
}

#[cfg(unix)]
#[test]
fn occupied_port_preserves_the_idle_worker_before_reload() {
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let model = home.path().join("idle.gguf");
    std::fs::write(&model, "weights").unwrap();
    let id = model.to_str().unwrap();
    assert_eq!(
        run(&["infer", id, "prompt", "--local", "--offline"])["ok"],
        true
    );
    let before = run(&["ps"]);
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    let serve = || {
        run(&[
            "serve",
            id,
            "--detach",
            "--offline",
            "--context",
            "4096",
            "--port",
            &port,
        ])
    };
    assert!(serve()["error"]["message"]
        .as_str()
        .unwrap()
        .contains(&format!("127.0.0.1:{port}")));
    assert_eq!(run(&["ps"]), before);
    drop(occupied);
    assert_eq!(serve()["ok"], true);
    assert_eq!(run(&["ps"])["data"][0]["context"], 4096);
}

#[cfg(unix)]
#[test]
fn queued_serve_replaces_an_idle_worker_that_exits_during_startup() {
    use std::{
        fs, thread,
        time::{Duration, Instant},
    };
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let model = home.path().join("idle.gguf");
    let slow = home.path().join("slow.gguf");
    for path in [&model, &slow] {
        fs::write(path, "fixture").unwrap();
    }
    let mut warm = grad(&home);
    warm.env("GRAD_LLAMA_SERVER", &worker)
        .arg("infer")
        .arg(&model);
    assert_eq!(
        result(&mut warm, &["prompt", "--local", "--offline"])["ok"],
        true
    );
    let original = result(&mut grad(&home), &["ps"])["data"][0]["pid"]
        .as_u64()
        .unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let serve = |path: &std::path::Path| {
        grad(&home)
            .env("GRAD_LLAMA_SERVER", &worker)
            .arg("serve")
            .arg(path)
            .args([
                "--detach",
                "--offline",
                "--context",
                "4096",
                "--port",
                &port,
            ])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap()
    };
    let mut cold = serve(&slow);
    let gate = slow.with_extension("waiting");
    let deadline = Instant::now() + Duration::from_secs(8);
    while !gate.exists() {
        assert!(Instant::now() < deadline, "cold start never began");
        thread::sleep(Duration::from_millis(20));
    }
    let mut queued = serve(&model);
    // Keep the cold start gated while the reload queues for the same port.
    thread::sleep(Duration::from_millis(150));
    kill_worker(original);
    fs::remove_file(gate).unwrap();
    assert!(cold.wait().unwrap().success());
    assert!(queued.wait().unwrap().success());
    let rows = result(&mut grad(&home), &["ps"]);
    let reloaded = &rows["data"][0];
    assert_eq!(
        reloaded["model"],
        model.canonicalize().unwrap().to_str().unwrap()
    );
    assert_eq!(reloaded["context"], 4096);
    assert_ne!(reloaded["pid"].as_u64().unwrap(), original);
}

#[cfg(target_os = "linux")]
#[test]
fn oversized_gguf_replacement_preserves_the_idle_worker() {
    use std::fs;
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let model = home.path().join("idle.gguf");
    fs::write(&model, "weights").unwrap();
    let infer = || {
        run(&[
            "infer",
            model.to_str().unwrap(),
            "test",
            "--local",
            "--offline",
        ])
    };
    assert_eq!(infer()["ok"], true);
    let warm = run(&["ps"]);
    // A sparse file exercises admission without allocating the weights.
    let oversized = home.path().join("oversized");
    fs::File::create(&oversized)
        .unwrap()
        .set_len(1 << 42)
        .unwrap();
    fs::rename(oversized, &model).unwrap();
    assert!(infer()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Insufficient memory"));
    assert_eq!(run(&["ps"]), warm);
}

#[cfg(unix)]
#[test]
fn warm_worker_blocks_calibration_and_preserves_gguf_validation() {
    let home = TempDir::new().unwrap();
    let _stop = StopWorkers(&home);
    let worker = fake_worker(&home);
    let model = home.path().join("revision.gguf");
    std::fs::write(&model, "warm").unwrap();
    let infer = || {
        let mut cmd = grad(&home);
        cmd.env("GRAD_LLAMA_SERVER", &worker).args([
            "infer",
            model.to_str().unwrap(),
            "test",
            "--local",
            "--offline",
        ]);
        cmd
    };
    assert_eq!(result(&mut infer(), &[])["data"]["text"], "warm");
    let calibration = result(&mut grad(&home), &["optimize", "qwen/qwen3.5-4b"]);
    assert!(
        calibration["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Stop local workers"),
        "{calibration}"
    );
    std::fs::remove_file(model.as_path()).unwrap();
    let output = infer().args(["--quantization", "q4"]).output().unwrap();
    assert!(!output.status.success());
    // Setup progress and the final error are separate JSON lines.
    let stderr = String::from_utf8(output.stderr).unwrap();
    let invalid: Value = serde_json::from_str(stderr.lines().last().unwrap()).unwrap();
    assert_eq!(
        invalid["error"]["message"], "A GGUF file already specifies its quantization",
        "{invalid}"
    );
}

#[cfg(unix)]
#[test]
fn replacing_a_gguf_refreshes_idle_workers_but_preserves_served_models() {
    use std::fs;
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let model = home.path().join("revision.gguf");
    let id = model.to_str().unwrap();
    let replace = |value: &str| {
        let next = home.path().join("new");
        fs::write(&next, value).unwrap();
        fs::rename(next, &model).unwrap();
    };
    let infer = || run(&["infer", id, "test", "--local", "--offline"]);
    replace("v1");
    assert_eq!(infer()["data"]["text"], "v1");
    replace("v2");
    assert_eq!(infer()["data"]["text"], "v2");
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    assert_eq!(
        run(&["serve", id, "--detach", "--offline", "--port", &port])["ok"],
        true
    );
    let serving = run(&["ps"]);
    // Some sync tools restore mtime after an in-place, same-size rewrite.
    let modified = model.metadata().unwrap().modified().unwrap();
    fs::write(&model, "v3").unwrap();
    fs::File::options()
        .write(true)
        .open(&model)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    assert!(infer()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("in use"));
    assert_eq!(run(&["ps"]), serving);
    assert_eq!(run(&["stop", id])["ok"], true);
    assert_eq!(infer()["data"]["text"], "v3");
}

#[cfg(unix)]
#[test]
fn warm_inference_and_serve_can_finish_during_a_private_cold_start() {
    use std::{
        fs, thread,
        time::{Duration, Instant},
    };
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let warm = home.path().join("warm.gguf");
    let slow = home.path().join("slow.gguf");
    for path in [&warm, &slow] {
        fs::write(path, "fixture").unwrap();
    }
    let infer = |model: &std::path::Path| {
        let mut cmd = grad(&home);
        cmd.env("GRAD_LLAMA_SERVER", &worker)
            .arg("infer")
            .arg(model)
            .args(["test", "--local", "--offline"]);
        cmd
    };
    assert!(infer(&warm).output().unwrap().status.success());
    let mut pending = infer(&slow)
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let gate = slow.with_extension("waiting");
    let deadline = Instant::now() + Duration::from_secs(8);
    while !gate.exists() {
        assert!(Instant::now() < deadline, "second worker never started");
        thread::sleep(Duration::from_millis(20));
    }
    // The slow worker can't become ready until this request returns.
    let response = infer(&warm).output().unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let served = result(
        grad(&home).env("GRAD_LLAMA_SERVER", &worker),
        &[
            "serve",
            warm.to_str().unwrap(),
            "--offline",
            "--detach",
            "--port",
            &port,
        ],
    );
    assert_eq!(served["ok"], true);
    fs::remove_file(gate).unwrap();
    let status = pending.wait().unwrap();
    assert!(response.status.success() && status.success());
}

#[cfg(unix)]
#[test]
fn native_manager_isolates_private_workers_and_resumes_history() {
    use std::{fs, io::Write, process::Stdio};
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let model = home.path().join("a.gguf");
    let other = home.path().join("b.gguf");
    fs::write(&model, "fixture").unwrap();
    let blob = home.path().join("blob");
    fs::write(&blob, "fixture").unwrap();
    std::os::unix::fs::symlink(&blob, &other).unwrap();
    let id = model.canonicalize().unwrap().display().to_string();
    let private = other.display().to_string();
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let chat = |args: &[&str]| {
        let mut child = grad(&home)
            .env("GRAD_LLAMA_SERVER", &worker)
            .arg("chat")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"unique phrase")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"].clone()
    };
    let first = chat(&[&private, "--offline"]);
    assert_eq!(first["text"], "1");
    assert_eq!(chat(&["--resume", "latest"])["text"], "3");
    assert!(chat(&[&private, "--ephemeral"])["id"].is_null());
    assert_eq!(
        run(&["chat", "--list", "--search", "unique"])["data"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(run(&["chat", "--resume", "latest", "--cloud"])["ok"], false);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let alias = home.path().join("alias.gguf");
    std::os::unix::fs::symlink(&model, &alias).unwrap();
    let args = [
        "serve",
        alias.to_str().unwrap(),
        "--quantization",
        "auto",
        "--port",
        &port,
        "--detach",
        "--offline",
    ];
    assert_eq!(run(&args)["ok"], true);
    let ps = run(&["ps"]);
    assert_eq!(run(&["stop", " "])["ok"], false);
    assert_eq!(run(&["stop", ""])["ok"], false);
    assert_eq!(
        run(&["chat", "--list", "--search", "assistant"])["data"],
        serde_json::json!([])
    );
    assert_eq!(ps["data"].as_array().unwrap().len(), 2);
    assert_eq!(run(&args)["ok"], true);
    assert_eq!(ps, run(&["ps"]));
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
        let c=reqwest::Client::builder().no_proxy().build().unwrap();
        let base=format!("http://127.0.0.1:{port}");
        let models=c.get(format!("{base}/v1/models")).send().await.unwrap().json::<Value>().await.unwrap();
        assert_eq!(models["data"].as_array().unwrap().len(),1);
        assert_eq!(models["data"][0]["id"],id);
        assert_eq!(c.post(format!("{base}/control")).send().await.unwrap().status(),404);
        assert_eq!(c.get(format!("{base}/health")).header("origin","https://example.com").send().await.unwrap().status(),403);
        for path in ["messages","chat/completions","responses"]{
            let mut body=serde_json::json!({"model":id,"max_tokens":8,"messages":[{"role":"user","content":"test"}]});
            if path=="responses"{body=serde_json::json!({"model":id,"input":"test"})}
            let url=format!("{base}/v1/{path}");
            assert_eq!(c.post(&url).json(&body).send().await.unwrap().status(),200);
            body["model"]=private.clone().into();
            assert_eq!(c.post(&url).json(&body).send().await.unwrap().status(),404);
        }
    });
    assert_eq!(run(&["stop", &id])["ok"], true);
    assert_eq!(run(&["stop", "--all"])["data"], serde_json::json!([]));
    assert!(!run(&["logs"]).to_string().contains("unique phrase"));
}

#[cfg(unix)]
#[test]
fn foreground_bundle_keeps_legacy_server_with_converter_installed() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let home = TempDir::new().unwrap();
    let script = home.path().join("python");
    fs::write(&script,"#!/bin/sh\nread -r request || :\ncase \"$request\" in *serve*) exit 0;; *) exit 1;; esac\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    fs::copy(&script, home.path().join("convert_hf_to_gguf.py")).unwrap();
    let bundle = home.path().join("test.grad.tar.gz");
    fs::write(&bundle, "test").unwrap();
    let out = grad(&home)
        .env("PATH", home.path())
        .env("GRAD_TRAINER_PYTHON", &script)
        .arg("serve")
        .arg(&bundle)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[cfg(unix)]
#[test]
fn stop_cancels_an_in_progress_recovery() {
    use std::{
        fs,
        process::Stdio,
        thread,
        time::{Duration, Instant},
    };
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let model = home.path().join("recover.gguf");
    fs::write(&model, "fixture").unwrap();
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let id = model.to_str().unwrap();
    for target in [id, "--all"] {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
            .to_string();
        assert_eq!(
            run(&["serve", id, "--detach", "--offline", "--port", &port])["ok"],
            true
        );
        let pid = run(&["ps"])["data"][0]["pid"].as_u64().unwrap();
        let pause = model.with_extension("pause");
        let waiting = model.with_extension("waiting");
        fs::write(&pause, "").unwrap();
        assert!(Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status()
            .unwrap()
            .success());
        let mut retry = grad(&home)
            .env("GRAD_LLAMA_SERVER", &worker)
            .args(["infer", id, "test", "--local", "--offline"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !waiting.exists() {
            assert!(Instant::now() < deadline, "recovery did not start");
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(run(&["stop", target])["ok"], true);
        let deadline = Instant::now() + Duration::from_secs(5);
        while retry.try_wait().unwrap().is_none() {
            assert!(
                Instant::now() < deadline,
                "stop left the replacement loading"
            );
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!retry.wait().unwrap().success());
        assert_eq!(run(&["ps"])["data"], serde_json::json!([]));
        fs::remove_file(pause).unwrap();
        fs::remove_file(waiting).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn serve_cannot_change_weights_under_a_live_agent_after_worker_exit() {
    use std::{
        fs,
        io::{BufRead, BufReader},
        os::unix::fs::PermissionsExt,
        process::Stdio,
    };
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let model = home.path().join("session.gguf");
    fs::write(&model, "first").unwrap();
    let agent = home.path().join("codex");
    fs::write(&agent, "#!/bin/sh\necho ready\nread -r _ || exit 0\n").unwrap();
    fs::set_permissions(&agent, fs::Permissions::from_mode(0o700)).unwrap();
    let path = std::env::join_paths(
        std::iter::once(home.path().to_owned())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    let mut launch = grad(&home)
        .env("PATH", path)
        .env("GRAD_LLAMA_SERVER", &worker)
        .args(["launch", "codex", "--local", "--offline", "--model"])
        .arg(&model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut output = BufReader::new(launch.stdout.take().unwrap());
    let mut line = String::new();
    output.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "ready");
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let pid = run(&["ps"])["data"][0]["pid"].as_u64().unwrap();
    assert!(Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .status()
        .unwrap()
        .success());
    fs::write(&model, "replacement").unwrap();
    let response = run(&["serve", model.to_str().unwrap(), "--offline", "--detach"]);
    assert!(launch.wait().unwrap().success());
    assert_eq!(response["ok"], false, "{response}");
    assert!(response.to_string().contains("in use"), "{response}");
}

#[cfg(unix)]
#[tokio::test]
async fn foreground_owner_keeps_its_launch_environment_after_a_crash() {
    use std::time::Duration;
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let model = home.path().join("override.gguf");
    std::fs::write(&model, "fixture").unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let serve = || {
        let mut cmd = grad(&home);
        cmd.env("GRAD_LLAMA_SERVER", &worker).args([
            "serve",
            model.to_str().unwrap(),
            "--offline",
            "--port",
            &port,
        ]);
        cmd
    };
    let mut owner = tokio::process::Command::from(serve())
        .kill_on_drop(true)
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let pid = || result(&mut grad(&home), &["ps"])["data"][0]["pid"].as_u64();
    let original = tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            if let Some(pid) = pid() {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    kill_worker(original);
    // Wait for the manager to reap the dead process while the owner stays attached.
    tokio::time::timeout(Duration::from_secs(6), async {
        while pid().is_some() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap();
    let joined = result(serve().env("GGML_TEST", "fail"), &["--detach"]);
    assert_eq!(joined["ok"], true, "{joined}");
    assert_ne!(pid().unwrap(), original);
    assert!(owner.try_wait().unwrap().is_none());
    owner.kill().await.unwrap();

    // A detached restart before the next sweep must honor the new environment.
    kill_worker(pid().unwrap());
    let restarted = result(serve().env("GGML_TEST", "fresh"), &["--detach"]);
    assert_eq!(restarted["ok"], true, "{restarted}");
    assert_eq!(
        std::fs::read_to_string(model.with_extension("env")).unwrap(),
        "fresh"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn dead_worker_uses_new_weights_only_on_explicit_load() {
    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    let model = home.path().join("revision.gguf");
    let id = model.to_str().unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let serve = || {
        let response = run(&["serve", id, "--detach", "--offline", "--port", &port]);
        assert_eq!(response["ok"], true, "{response}");
    };
    let kill = || {
        let row = run(&["ps"])["data"][0].clone();
        let pid = row["pid"].as_u64().unwrap();
        assert!(Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status()
            .unwrap()
            .success());
    };
    let replace = |value: &str| {
        kill();
        std::fs::write(&model, value).unwrap();
    };
    std::fs::write(&model, "first").unwrap();
    serve();
    replace("unloadable");
    let other_port = if port == "12345" { "12346" } else { "12345" };
    let wrong_port = run(&["serve", id, "--detach", "--offline", "--port", other_port]);
    assert_eq!(wrong_port["ok"], false);
    assert!(run(&["ps"])["data"][0]["pid"].is_null());
    let refused = run(&["serve", id, "--detach", "--offline", "--port", &port]);
    assert_eq!(refused["ok"], false, "{refused}");
    assert!(
        refused["error"]["message"]
            .as_str()
            .unwrap()
            .contains("checksums"),
        "{refused}"
    );
    assert_eq!(
        run(&["ps"])["data"][0]["endpoint"],
        format!("http://127.0.0.1:{port}/v1")
    );
    let served = run(&["ps"])["data"][0]["model"].clone();
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let generate = || {
        client
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(
                &serde_json::json!({"model":served,"messages":[{"role":"user","content":"test"}]}),
            )
            .send()
    };
    // Hold startup with a different model until both loads and the stale
    // generation are queued. Neither load owns the old revision.
    async fn wait_for(condition: impl Fn() -> bool, message: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
        while !condition() {
            assert!(std::time::Instant::now() < deadline, "{message}");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
    let slow = home.path().join("slow.gguf");
    std::fs::write(&slow, "fixture").unwrap();
    let waiting = slow.with_extension("waiting");
    let start_reload = |serve_port: &str, retune: bool| {
        let mut cmd = grad(&home);
        if retune {
            cmd.env("GGML_TEST", "retuned");
        }
        cmd.env("GRAD_LLAMA_SERVER", &worker)
            .args(["serve", id, "--detach", "--offline", "--port", serve_port])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap()
    };
    for (generation_first, serve_port, retune) in [
        (false, port.as_str(), false),
        (true, port.as_str(), false),
        (true, other_port, false),
        (false, port.as_str(), true),
    ] {
        let weights = if serve_port != port {
            "refused revision"
        } else if generation_first {
            "next revision"
        } else {
            "replacement"
        };
        if retune {
            // Keep the installed weights unchanged. Only the launch environment differs.
            kill();
        } else if generation_first {
            replace(weights);
        } else {
            std::fs::write(&model, weights).unwrap();
        }
        let mut cold = grad(&home)
            .env("GRAD_LLAMA_SERVER", &worker)
            .arg("infer")
            .arg(&slow)
            .args(["test", "--local", "--offline"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        wait_for(|| waiting.exists(), "cold start never began").await;
        let busy = || run(&["ps"])["data"][0]["busy"] == true;
        let loads = || run(&["ps"])["data"][0]["pending_loads"] == 2;
        let (queued, (mut reload, mut matching)) = tokio::join!(
            async {
                if !generation_first {
                    wait_for(loads, "reloads did not queue").await;
                }
                generate().await.unwrap()
            },
            async {
                if generation_first {
                    wait_for(busy, "generation did not queue").await;
                }
                let reloads = (
                    start_reload(serve_port, retune),
                    start_reload(serve_port, retune),
                );
                wait_for(|| busy() && loads(), "requests did not queue").await;
                std::fs::remove_file(&waiting).unwrap();
                reloads
            }
        );
        assert!(cold.wait().unwrap().success());
        assert_eq!(run(&["stop", slow.to_str().unwrap()])["ok"], true);
        let valid_port = serve_port == port;
        assert_eq!(reload.wait().unwrap().success(), valid_port);
        assert_eq!(matching.wait().unwrap().success(), valid_port);
        if retune {
            assert_eq!(
                std::fs::read_to_string(model.with_extension("env")).unwrap(),
                "retuned"
            );
            assert_eq!(queued.status(), 200);
            continue;
        }
        assert_eq!(queued.status(), 503);
        if !valid_port {
            // Neither waiting load can repair the failed registration.
            wait_for(
                || run(&["ps"])["data"] == serde_json::json!([]),
                "failed recovery kept its listener",
            )
            .await;
            serve();
            continue;
        }
        assert_eq!(
            run(&["infer", id, "test", "--local", "--offline"])["data"]["text"],
            weights
        );
    }
    replace("changed again");
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let response = generate().await.unwrap();
    assert_eq!(response.status(), 503);
    assert!(response.text().await.unwrap().contains("weights changed"));
    assert_eq!(run(&["ps"])["data"], serde_json::json!([]));

    // A failed restart with unchanged settings should fail the queue once.
    serve();
    kill_worker(run(&["ps"])["data"][0]["pid"].as_u64().unwrap());
    let failures = model.with_extension("fail");
    let pause = model.with_extension("pause");
    let gate = model.with_extension("waiting");
    std::fs::write(&failures, "").unwrap();
    std::fs::write(&pause, "").unwrap();
    let mut first = start_reload(&port, false);
    wait_for(|| gate.exists(), "restart never began").await;
    let mut second = start_reload(&port, false);
    let (queued, ()) = tokio::join!(generate(), async {
        wait_for(
            || {
                let row = &run(&["ps"])["data"][0];
                row["pending_loads"] == 2 && row["busy"] == true
            },
            "requests did not queue",
        )
        .await;
        std::fs::remove_file(pause).unwrap();
        std::fs::remove_file(gate).unwrap();
    });
    assert_eq!(queued.unwrap().status(), 503);
    assert!(!first.wait().unwrap().success());
    assert!(!second.wait().unwrap().success());
    assert_eq!(std::fs::read_to_string(&failures).unwrap(), "x");
    // A failed load must leave the detached listener available to fresh requests.
    assert_eq!(
        run(&["ps"])["data"][0]["endpoint"],
        format!("http://127.0.0.1:{port}/v1")
    );
    std::fs::remove_file(failures).unwrap();
    assert_eq!(generate().await.unwrap().status(), 200);
    serve();
}

#[test]
#[cfg(unix)]
fn prune_removes_only_unreferenced_unlocked_mlx_snapshots() {
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::os::unix::fs::DirBuilderExt;

    let home = TempDir::new().unwrap();
    let cache = home
        .path()
        .join(".local/share/gradiated/local/inference-v2/mlx");
    let catalog: Value = serde_json::from_str(include_str!("../src/native/mlx.json")).unwrap();
    let files = catalog["qwen/qwen3.5-0.8b"]["q4"].as_object().unwrap();
    let mut sha = Sha256::new();
    let sorted: std::collections::BTreeMap<_, _> = files.iter().collect();
    for file in sorted.values() {
        sha.update(file["sha256"].as_str().unwrap().as_bytes());
    }
    let current = cache.join(hex::encode(sha.finalize()));
    let old = cache.join("a".repeat(64));
    let unrelated = cache.join("my-files");
    let copied = cache.join("b".repeat(64));
    let uppercase = cache.join("C".repeat(64));
    for dir in [&current, &old, &unrelated, &copied, &uppercase] {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .unwrap();
    }
    for dir in [&current, &old, &uppercase] {
        fs::File::create(dir.with_extension("lock")).unwrap();
    }
    let partial = current.join("model.partial");
    fs::write(&partial, "resume me").unwrap();
    let prune = ["models", "prune", "--yes"];
    assert_eq!(result(&mut grad(&home), &prune[..2])["ok"], true);
    let lock = fs::File::open(&old).unwrap();
    lock.try_lock_shared().unwrap();
    assert_eq!(result(&mut grad(&home), &prune)["ok"], false);
    assert!(old.exists());
    drop(lock);
    assert_eq!(result(&mut grad(&home), &prune)["ok"], true);
    assert!(!old.exists());
    assert!(partial.exists() && unrelated.exists() && copied.exists() && uppercase.exists());
    fs::remove_file(current.with_extension("lock")).unwrap();
    let remove = ["models", "remove", "qwen/qwen3.5-0.8b", "--yes"];
    assert_eq!(result(&mut grad(&home), &remove)["ok"], true);
    assert!(!current.exists());
    assert!(unrelated.exists() && copied.exists() && uppercase.exists());
}

#[cfg(unix)]
#[test]
fn queued_versions_share_the_local_resolver_and_protect_active_weights() {
    use rusqlite::{params, Connection};
    use sha2::{Digest, Sha256};
    use std::fs;

    let home = TempDir::new().unwrap();
    let worker = fake_worker(&home);
    let _stop = StopWorkers(&home);
    let run = |args: &[&str]| result(grad(&home).env("GRAD_LLAMA_SERVER", &worker), args);
    assert_eq!(run(&["ps"])["ok"], true);
    let local = home.path().join(".local/share/gradiated/local");
    let workspace = local.join("workspace");
    fs::create_dir_all(&workspace).unwrap();
    let db = Connection::open(workspace.join("workspace.sqlite3")).unwrap();
    db.execute_batch("CREATE TABLE artifacts(id TEXT, run TEXT, body TEXT)")
        .unwrap();
    for n in 1..=2 {
        let id = format!("demo@2026-01-0{n}-1");
        let run = format!("run_{n}");
        let bytes = format!("fixture-{n}");
        let digest = hex::encode(Sha256::digest(bytes.as_bytes()));
        let body = serde_json::json!({"name":"demo","base_model":"qwen/qwen3.5-0.8b","format":"peft_lora",
            "created_at":format!("2026-01-0{n}T00:00:00Z"),"sha256":digest});
        db.execute(
            "INSERT INTO artifacts VALUES(?,?,?)",
            params![id, run, body.to_string()],
        )
        .unwrap();
        let dir = workspace.join("runs").join(run);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("artifact.grad.tar.gz"), bytes).unwrap();
        let cached = local
            .join("inference-v2/bundles")
            .join(format!("{digest}-q4_k_m"));
        fs::create_dir_all(&cached).unwrap();
        fs::write(cached.join("model.gguf"), b"fixture").unwrap();
    }
    let old = "demo@2026-01-01-1";
    let latest = "demo@2026-01-02-1";
    assert_eq!(
        run(&["models", "get", "DEMO", "--local"])["data"]["id"],
        latest
    );
    assert_eq!(run(&["models", "use", old])["ok"], true);
    let infer = &["infer", "demo", "hello", "--local", "--offline"];
    assert_eq!(run(infer)["ok"], true);
    let first = &run(&["ps"])["data"][0];
    assert_eq!(first["version"], old);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let serve = &["serve", "demo", "--port", &port, "--detach", "--offline"];
    assert_eq!(run(serve)["data"]["version"], old);
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        for stream in [false, true] {
            let body = serde_json::json!({"model":"demo","stream":stream,"messages":[{"role":"user","content":"test"}]});
            let res = c.post(&url).json(&body).send().await.unwrap().error_for_status().unwrap();
            let text = res.text().await.unwrap();
            let data = if stream { text.lines().next().unwrap().strip_prefix("data: ").unwrap() } else { &text };
            let obj: Value = serde_json::from_str(data).unwrap();
            assert_eq!(obj["model"], "demo");
            if stream {
                assert_eq!(obj["choices"][0]["delta"]["content"], old);
            }
        }
    });
    assert_eq!(run(&["models", "use", "demo@latest"])["ok"], true);
    assert_eq!(run(serve)["ok"], false);
    assert_eq!(run(&["logs", "demo"])["data"].as_array().unwrap().len(), 1);
    assert_eq!(run(infer)["ok"], true);
    let both = run(&["ps"]);
    let rows = both["data"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows
        .iter()
        .any(|w| w["version"] == old && w["pid"] == first["pid"] && w["model"] == "demo"));
    assert!(rows
        .iter()
        .any(|w| w["version"] == latest && w["endpoint"].is_null()));
    assert_eq!(run(serve)["ok"], false);
    assert_eq!(run(&["stop", "demo"])["ok"], true);
    assert_eq!(run(&["ps"])["data"][0]["version"], latest);
    let remove = &["models", "remove", "demo", "--yes"];
    assert_eq!(run(remove)["error"]["code"], "model_busy");
    assert_eq!(
        run(&["infer", old, "hello", "--local", "--offline"])["ok"],
        true
    );
    let warm = run(&["ps"]);
    assert_eq!(warm["data"].as_array().unwrap().len(), 1);
    assert_eq!(warm["data"][0]["version"], old);
    assert_eq!(run(&["stop", "demo"])["ok"], true);
    assert!(run(remove)["data"]["bytes"].as_u64().unwrap() > 0);
    assert!(workspace.join("runs/run_2/artifact.grad.tar.gz").exists());
    let logs = run(&["logs", "demo"]);
    assert!(logs["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["model"] == latest));
    assert!(run(&["logs", old])["data"]
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e["model"] == old));
    assert_eq!(run(&["models", "use", old])["ok"], true);
    for n in 1..=2 {
        fs::remove_file(workspace.join(format!("runs/run_{n}/artifact.grad.tar.gz"))).unwrap();
    }
    let unpin = run(&["models", "use", "demo@latest"]);
    assert_eq!(unpin["ok"], true);
    assert!(unpin["data"]["version"].is_null());
    assert_eq!(
        run(&["models", "get", "demo", "--local"])["data"]["id"],
        latest
    );
    assert_eq!(run(infer)["error"]["code"], "missing_bundle");
    assert_eq!(run(remove)["data"]["model"], latest);
    assert!(
        run(&["models", "remove", old, "--yes"])["data"]["bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    fs::write(
        workspace.join("runs/run_2/artifact.grad.tar.gz"),
        "fixture-2",
    )
    .unwrap();
    assert_eq!(
        run(&["models", "get", "demo", "--local"])["data"]["id"],
        latest
    );
    assert!(!workspace.join("server.json").exists());
}

#[test]
fn compute_selector_is_explicit_scoped_and_exclusive() {
    let h = TempDir::new().unwrap();
    for compute in ["local", "cloud"] {
        let v = result(&mut grad(&h), &["models", "list", "--compute", compute]);
        assert_eq!(v["data"][0]["target"], compute, "{v}");
    }
    for args in [
        &["train", "--compute", "local", "--cloud"][..],
        &["runs", "create", "--compute", "cloud", "--device", "cpu"],
        &["infer", "support", "hello", "--compute", "workstation"],
        &["chat", "support", "--compute", "cloud", "--local"],
        &["serve", "support", "--compute", "cloud"],
    ] {
        let v = result(&mut grad(&h), args);
        assert_eq!(v["ok"], false, "{v}");
    }
}

#[test]
fn cloud_training_requires_budget_and_plans_files_offline() {
    let h = TempDir::new().unwrap();
    let path = h.path().join("support.jsonl");
    let row =
        r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}"#;
    std::fs::write(&path, row).unwrap();
    for prefix in [&["train"][..], &["runs", "create"]] {
        let run = |dataset: &str, flags: &[&str]| {
            result(
                grad(&h).args(prefix).args([
                    "--compute",
                    "cloud",
                    "--recipe",
                    "sft",
                    "--model",
                    "qwen/qwen3.5-0.8b",
                    "--name",
                    "support",
                    "--dataset",
                    dataset,
                ]),
                flags,
            )
        };
        let v = run("support", &[]);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-cost-usd"),
            "{v}"
        );
        let v = run(path.to_str().unwrap(), &["--plan", "--project", "flowers"]);
        assert_eq!(v["data"]["input"]["uploaded"], false, "{v}");
        assert_eq!(v["data"]["input"]["bytes"], row.len());
        assert_eq!(v["data"]["input"]["transfer_bytes"], row.len() + 1);
        assert!(v["data"]["estimated_cost_usd"].is_number());
        assert_eq!(v["data"]["input"]["sha256"].as_str().unwrap().len(), 64);
        assert_eq!(v["data"]["compute"], "cloud");
        let duplicate = h.path().join("collision.jsonl");
        let mut second: serde_json::Value = serde_json::from_str(row).unwrap();
        second["id"] = "row:0".into();
        std::fs::write(&duplicate, format!("{row}\n{second}\n")).unwrap();
        let err = run(duplicate.to_str().unwrap(), &["--plan"]);
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Duplicate record ID"),
            "{err}"
        );
    }
}

#[test]
fn local_listing_groups_versions_without_hiding_pins_or_changing_json() {
    let h = TempDir::new().unwrap();
    let list = ["models", "list", "--local"];
    assert_eq!(result(&mut grad(&h), &list)["ok"], true);
    let db = rusqlite::Connection::open(
        h.path()
            .join(".local/share/gradiated/local/inference-v2/library.sqlite3"),
    )
    .unwrap();
    let path = h.path().join("model.grad.tar.gz");
    std::fs::write(&path, "fixture").unwrap();
    for (created, digest) in [(1, "a".repeat(64)), (2, "b".repeat(64))] {
        db.execute(
            "INSERT INTO bundles(id,name,base,format,digest,run,path,created)
                    VALUES('blue@'||?1,'blue','qwen/qwen3.5-0.8b','peft_lora',?1,'run',?2,?3)",
            rusqlite::params![digest, path.to_str().unwrap(), created],
        )
        .unwrap();
    }
    let pinned = format!("blue@{}", "a".repeat(64));
    let latest = format!("blue@{}", "b".repeat(64));
    db.execute("INSERT INTO pins(name,id) VALUES('blue',?1)", [&pinned])
        .unwrap();
    let text = |args: &[&str]| {
        let out = isolated_grad(&h).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let summary = text(&list);
    assert_eq!(summary.matches("blue  ").count(), 1);
    assert!(
        summary.contains("2 versions  aaaaaaaaaa · selected"),
        "{summary}"
    );
    assert!(!summary.contains(&pinned));
    let details = text(&["models", "search", "blue", "--local"]);
    assert!(details.contains(&pinned) && details.contains(&latest));
    let data = result(&mut grad(&h), &list);
    let versions: Vec<_> = data["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["name"] == "blue")
        .collect();
    assert_eq!(versions.len(), 2);
    assert!(versions
        .iter()
        .any(|v| v["id"] == pinned && v["selected"] == true));
    std::fs::remove_file(path).unwrap();
    assert!(text(&list).contains("aaaaaaaaaa · missing"));
}
