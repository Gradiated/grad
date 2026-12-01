//! Integration tests for `grad envs` and remote-env `grad evals` flags.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use assert_cmd::Command;
use mock::{MockServer, Reply};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;

struct Sandbox {
    dir: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Sandbox {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "grad-cli-envs-{}-{}-{}",
            tag,
            std::process::id(),
            &mock::sha256_hex(format!("{:?}", std::time::Instant::now()).as_bytes())[..8]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Sandbox { dir }
    }

    fn path(&self, p: &str) -> PathBuf {
        self.dir.join(p)
    }

    fn grad(&self, url: Option<&str>) -> Command {
        let mut c = Command::cargo_bin("grad").unwrap();
        c.current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env("XDG_DATA_HOME", self.dir.join("data"))
            .env("GRAD_RETRY_BASE_MS", "1")
            .env_remove("GRADIATED_PROFILE")
            .env_remove("GRADIATED_API_KEY")
            .env_remove("GRADIATED_BASE_URL")
            .timeout(Duration::from_secs(60));
        if let Some(u) = url {
            c.env("GRADIATED_BASE_URL", u)
                .env("GRADIATED_API_KEY", "grad_cli_test");
        }
        c
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run(mut c: impl std::borrow::BorrowMut<Command>, args: &[&str]) -> (i32, String, String) {
    let out = c.borrow_mut().args(args).output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn parse_data(stdout: &str) -> Value {
    let v: Value =
        serde_json::from_str(stdout).unwrap_or_else(|e| panic!("bad json: {e}\n{stdout}"));
    assert_eq!(v["ok"], true, "expected ok:true envelope: {stdout}");
    v["data"].clone()
}

fn sample_env(name: &str, version: &str) -> Value {
    json!({
        "id": "env_0123456789abcdef01234567",
        "workspace_id": "ws_cli",
        "name": name,
        "version": version,
        "format": "harbor",
        "bundle_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "bundle_bytes": 1024,
        "task_count": 1,
        "tasks_meta": [
            {
                "name": name,
                "instruction_summary": "Solve the task in /workspace.",
                "timeout_s": 600,
                "cpus": 2,
                "memory_mb": 2048,
                "requires_compose": false
            }
        ],
        "default_spec": {},
        "requires_compose": false,
        "created_at": "2026-11-30T00:00:00Z"
    })
}

#[test]
fn envs_init_push_list_get_delete_and_import_harbor() {
    let sb = Sandbox::new("crud");

    let (code, stdout, stderr) = run(sb.grad(None), &["envs", "init", "my-task", "--json"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let init_json = parse_data(&stdout);
    assert_eq!(init_json["name"], "my-task");
    assert_eq!(init_json["compose"], false);
    assert!(sb.path("my-task/task.toml").exists());
    assert!(sb.path("my-task/instruction.md").exists());
    assert!(sb.path("my-task/environment/Dockerfile").exists());
    assert!(sb.path("my-task/tests/test.sh").exists());
    assert!(sb.path("my-task/solution/solve.sh").exists());

    let (code, stdout, stderr) = run(
        sb.grad(None),
        &["envs", "init", "compose-task", "--compose", "--json"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let init_compose = parse_data(&stdout);
    assert_eq!(init_compose["compose"], true);
    assert!(sb
        .path("compose-task/environment/docker-compose.yaml")
        .exists());

    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => {
            let body = r.json();
            assert_eq!(body["purpose"], "environment_bundle");
            let sha = body["sha256"].as_str().unwrap_or("");
            assert_eq!(sha.len(), 64);
            Reply::json(
                201,
                json!({
                    "upload_id": sha,
                    "method": "PUT",
                    "url": format!("/upload-blob/{sha}"),
                    "headers": {"x-amz-checksum-sha256": sha},
                    "expires_at": "2026-12-01T00:00:00Z"
                }),
            )
        }
        ("PUT", p) if p.starts_with("/upload-blob/") => {
            assert!(!r.body.is_empty(), "uploaded bundle should be non-empty");
            Reply::json(200, json!({"ok": true}))
        }
        ("POST", "/v1/environments") => {
            let body = r.json();
            let name = body["name"].as_str().unwrap_or("my-task");
            let version = body["version"].as_str().unwrap_or("v1");
            assert_eq!(
                body["upload_id"].as_str().unwrap_or("").len(),
                64,
                "upload_id should be a 64-char sha256"
            );
            assert!(
                body.get("bundle_tar_gz_b64").is_none(),
                "push should use upload_id instead of bundle_tar_gz_b64"
            );
            Reply::json(201, sample_env(name, version))
        }
        ("GET", "/v1/environments") => Reply::json(
            200,
            json!({"data": [sample_env("my-task", "v1")], "next_cursor": null}),
        ),
        ("GET", "/v1/environments/my-task%40v1") => Reply::json(200, sample_env("my-task", "v1")),
        ("DELETE", "/v1/environments/my-task%40v1") => Reply::json(
            200,
            json!({"id": "env_0123456789abcdef01234567", "deleted": true}),
        ),
        _ => Reply::problem(404, "not_found", "nope"),
    });

    let (code, stdout, stderr) = run(
        sb.grad(Some(&srv.url)),
        &[
            "envs",
            "push",
            "./my-task",
            "--name",
            "my-task",
            "--version",
            "v1",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let pushed = parse_data(&stdout);
    assert_eq!(pushed["id"], "env_0123456789abcdef01234567");
    assert_eq!(pushed["name"], "my-task");

    let (code, stdout, stderr) = run(
        sb.grad(Some(&srv.url)),
        &[
            "envs",
            "import",
            "harbor",
            "./my-task",
            "--name",
            "my-harbor",
            "--push",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let imported = parse_data(&stdout);
    assert_eq!(imported["name"], "my-harbor");
    let last_post = srv.last("POST", "/v1/environments").unwrap().json();
    assert_eq!(last_post["format"], "harbor");

    let (code, stdout, stderr) = run(sb.grad(Some(&srv.url)), &["envs", "list", "--q", "my-task"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("my-task@v1"), "stdout: {stdout}");

    let (code, stdout, stderr) = run(sb.grad(Some(&srv.url)), &["envs", "get", "my-task@v1"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(
        stdout.contains("env_0123456789abcdef01234567"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("harbor"), "stdout: {stdout}");

    let (code, stdout, stderr) = run(
        sb.grad(Some(&srv.url)),
        &["envs", "delete", "my-task@v1", "--json"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let deleted = parse_data(&stdout);
    assert_eq!(deleted["deleted"], true);
}

#[test]
fn evals_plan_and_create_with_remote_environment_flags() {
    let sb = Sandbox::new("eval-remote");
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/evals/plan") => Reply::json(
            200,
            json!({
                "task_source_kind": "environment",
                "dataset_version": 0,
                "environment_id": "env_0123456789abcdef01234567",
                "environment_ref": "coding-bench@v1",
                "estimated_tasks": 3,
                "estimated_model_calls": 3,
                "estimated_judge_calls": 0,
                "estimated_cost_usd": 0.05,
                "judge_models": [],
                "local_scorers": [],
                "pass_threshold": 0.5,
                "warnings": []
            }),
        ),
        ("POST", "/v1/evals") => Reply::json(
            202,
            json!({
                "id": "eval_0123456789abcdef01234567",
                "workspace_id": "ws_cli",
                "name": "coding-eval",
                "status": "queued",
                "mode": "remote_env",
                "models": ["qwen/qwen3-8b"],
                "baseline": null,
                "baseline_eval": null,
                "env": null,
                "environment_id": "env_0123456789abcdef01234567",
                "environment_ref": "coding-bench@v1",
                "environment_options": {
                    "driver": "docker",
                    "max_turns": 8,
                    "tools": "coding",
                    "timeout_s": 300
                },
                "gate": null,
                "task_source": {
                    "kind": "environment",
                    "dataset": "coding-bench@v1",
                    "version": 0,
                    "environment_id": "env_0123456789abcdef01234567",
                    "environment_ref": "coding-bench@v1"
                },
                "rubric": [{"name": "reward", "kind": "code", "weight": 1}],
                "samples": 1,
                "temperature": 0.0,
                "max_tokens": 1024,
                "pass_threshold": 0.5,
                "judge_models": [],
                "local_scorers": [],
                "progress": {"total_outputs": 3, "generated": 0, "pending_local_scores": 0},
                "summary": [],
                "total_cost_usd": 0.0,
                "scored_dataset_version": null,
                "error": null,
                "waiting_reason": null,
                "last_output_at": null,
                "created_at": "2026-11-30T00:00:00Z",
                "updated_at": "2026-11-30T00:00:00Z",
                "completed_at": null
            }),
        ),
        _ => Reply::problem(404, "not_found", "nope"),
    });

    let (code, stdout, stderr) = run(
        sb.grad(Some(&srv.url)),
        &[
            "evals",
            "plan",
            "--environment",
            "coding-bench@v1",
            "--models",
            "qwen/qwen3-8b",
            "--env-driver",
            "docker",
            "--env-max-turns",
            "8",
            "--env-tools",
            "coding",
            "--env-timeout-s",
            "300",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let plan = parse_data(&stdout);
    assert_eq!(plan["environment_ref"], "coding-bench@v1");

    let plan_req = srv.last("POST", "/v1/evals/plan").unwrap().json();
    assert_eq!(plan_req["environment"], "coding-bench@v1");
    assert_eq!(plan_req["environment_options"]["driver"], "docker");
    assert_eq!(plan_req["environment_options"]["max_turns"], 8);
    assert_eq!(plan_req["environment_options"]["tools"], "coding");
    assert_eq!(plan_req["environment_options"]["timeout_s"], 300);

    let (code, stdout, stderr) = run(
        sb.grad(Some(&srv.url)),
        &[
            "evals",
            "create",
            "--environment",
            "coding-bench@v1",
            "--models",
            "qwen/qwen3-8b",
            "--env-driver",
            "docker",
            "--env-max-turns",
            "8",
            "--env-tools",
            "coding",
            "--env-timeout-s",
            "300",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let created = parse_data(&stdout);
    assert_eq!(created["mode"], "remote_env");
    let create_req = srv.last("POST", "/v1/evals").unwrap().json();
    assert_eq!(create_req["environment"], "coding-bench@v1");
    assert_eq!(create_req["environment_options"]["driver"], "docker");
}

fn write_exec(path: &std::path::Path, content: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, content).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

fn run_stdin(mut c: Command, args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let out = c.args(args).write_stdin(stdin_data).output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn envs_verify_structural_remote_registered_ref_and_python_paths() {
    let sb = Sandbox::new("verify-all");

    // 1. Scaffold a task and test pure-Rust structural verification (text + JSON + .git warning + errors).
    let (code, _, stderr) = run(sb.grad(None), &["envs", "init", "vtask"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    std::fs::create_dir_all(sb.path("vtask/environment/.git")).unwrap();

    let (code, stdout, stderr) = run(sb.grad(None), &["envs", "verify", "./vtask"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("OK   vtask"), "stdout: {stdout}");
    assert!(stderr.contains(".git/"), "stderr: {stderr}");

    let (code, stdout, _) = run(sb.grad(None), &["envs", "verify", "./vtask", "--json"]);
    assert_eq!(code, 0);
    let data = parse_data(&stdout);
    assert_eq!(data["ok"], true);
    assert_eq!(data["warnings"].as_array().unwrap().len(), 1);

    let (code, _, stderr) = run(
        sb.grad(None),
        &["envs", "verify", "./vtask", "--task", "nope"],
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("not found"), "stderr: {stderr}");

    let (code, _, _) = run(sb.grad(None), &["envs", "verify", "./does-not-exist"]);
    assert_ne!(code, 0);

    // Remove .git dir before packing as a registered bundle.
    std::fs::remove_dir_all(sb.path("vtask/environment/.git")).unwrap();
    let bundle_bytes = grad_sdk::pack_environment_dir(&sb.path("vtask")).unwrap();
    let bundle_sha = grad_sdk::sha256_hex(&bundle_bytes);

    // 2. Mock grad-sandboxd + mock grad-server for `--remote --oracle --check-baseline` (local + registered ref).
    let solved = std::sync::Arc::new(std::sync::Mutex::new(
        std::collections::HashSet::<String>::new(),
    ));
    let next_id = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let fail_oracle = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let solved_c = solved.clone();
    let next_id_c = next_id.clone();
    let fail_oracle_c = fail_oracle.clone();

    let sbx_srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/sandboxes") => {
            let n = next_id_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            Reply::json(201, json!({"id": format!("sbx_{n}")}))
        }
        ("POST", p) if p.contains("/archive/upload") => Reply::json(200, json!({"ok": true})),
        ("PUT", p) if p.contains("/files") => Reply::json(200, json!({"ok": true})),
        ("POST", p) if p.ends_with("/exec") => {
            let sbx_id = p.split('/').nth(3).unwrap_or("").to_string();
            let body = r.json();
            let cmd = body["command"].as_str().unwrap_or("");
            if cmd.contains("/solution/solve.sh") {
                solved_c.lock().unwrap().insert(sbx_id);
                if fail_oracle_c.load(std::sync::atomic::Ordering::SeqCst) {
                    return Reply::json(
                        200,
                        json!({"exit_code": 1, "stdout": "solve failed", "stderr": "boom", "duration_s": 0.1, "timed_out": false}),
                    );
                }
            }
            Reply::json(
                200,
                json!({"exit_code": 0, "stdout": "ok", "stderr": "", "duration_s": 0.1, "timed_out": false}),
            )
        }
        ("GET", p) if p.contains("/files") => {
            let sbx_id = p.split('/').nth(3).unwrap_or("");
            if r.query().contains("reward.json") {
                let is_solved = solved_c.lock().unwrap().contains(sbx_id);
                let rew = if is_solved && !fail_oracle_c.load(std::sync::atomic::Ordering::SeqCst) {
                    1.0
                } else {
                    0.0
                };
                Reply::json(200, json!({"reward": rew}))
            } else {
                Reply::problem(404, "not_found", "missing")
            }
        }
        ("DELETE", p) if p.starts_with("/v1/sandboxes/") => {
            Reply::json(200, json!({"deleted": true}))
        }
        _ => Reply::problem(404, "not_found", "unknown"),
    });

    // Write `sandbox_url` and `sandbox_token` into `config.json` profile to exercise profile resolution too!
    let cfg_path = sb.path("xdg/gradiated/config.json");
    std::fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
    std::fs::write(
        &cfg_path,
        serde_json::to_string_pretty(&json!({
            "default_profile": "local",
            "profiles": {
                "local": {
                    "base_url": "http://127.0.0.1:18787",
                    "api_key": "grad_local_key",
                    "sandbox_url": sbx_srv.url,
                    "sandbox_token": "tok_profile"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Remote verify using config-file sandbox_url (text output).
    let (code, stdout, stderr) = run(
        sb.grad(None),
        &[
            "envs",
            "verify",
            "./vtask",
            "--remote",
            "--oracle",
            "--check-baseline",
        ],
    );
    assert_eq!(code, 0, "stdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("PASS vtask"), "stdout: {stdout}");

    // Remote verify failing case (text + JSON) prints solve_output & verifier_output without crashing.
    fail_oracle.store(true, std::sync::atomic::Ordering::SeqCst);
    let (code, stdout, stderr) = run(
        sb.grad(None),
        &[
            "envs",
            "verify",
            "./vtask",
            "--remote",
            "--oracle",
            "--check-baseline",
        ],
    );
    assert_ne!(code, 0);
    assert!(stdout.contains("FAIL vtask"), "stdout: {stdout}");
    assert!(stderr.contains("solve_output"), "stderr: {stderr}");

    let (code, _, stderr) = run(
        sb.grad(None),
        &[
            "envs", "verify", "./vtask", "--remote", "--oracle", "--json",
        ],
    );
    assert_ne!(code, 0);
    let err_env: Value = serde_json::from_str(&stderr).unwrap();
    assert_eq!(err_env["ok"], false);
    assert_eq!(err_env["error"]["code"], "oracle_failed");
    assert_eq!(err_env["error"]["details"]["ok"], false);
    fail_oracle.store(false, std::sync::atomic::Ordering::SeqCst);

    // Remote verify on a REGISTERED ref (`vtask@v1`) served by mock grad-server!
    let bundle_c = bundle_bytes.clone();
    let sha_c = bundle_sha.clone();
    let api_srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/environments") => Reply::json(200, json!({"data": [], "next_cursor": null})),
        ("GET", "/v1/environments/vtask%40v1") => {
            let mut e = sample_env("vtask", "v1");
            e["bundle_sha256"] = json!(sha_c);
            e["bundle_url"] = json!("/bundle/vtask.tar.gz");
            Reply::json(200, e)
        }
        ("GET", "/v1/environments/badsha%40v1") => {
            let mut e = sample_env("badsha", "v1");
            e["bundle_sha256"] = json!("0".repeat(64));
            e["bundle_url"] = json!("/bundle/vtask.tar.gz");
            Reply::json(200, e)
        }
        ("GET", "/bundle/vtask.tar.gz") => Reply::Full {
            status: 200,
            headers: vec![("Content-Type".into(), "application/gzip".into())],
            body: bundle_c.clone(),
        },
        _ => Reply::problem(404, "not_found", "nope"),
    });
    // Rewrite bundle_url to full URL via a second mock or test get/list empty + bad format/slug.
    let api_url = api_srv.url.clone();
    let bundle_c2 = bundle_bytes.clone();
    let sha_c2 = bundle_sha.clone();
    let api_srv2 = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/environments/vtask%40v1") => {
            let mut e = sample_env("vtask", "v1");
            e["bundle_sha256"] = json!(sha_c2);
            e["bundle_url"] = json!(format!("{}/bundle/vtask.tar.gz", api_url));
            Reply::json(200, e)
        }
        ("GET", "/v1/environments/badsha%40v1") => {
            let mut e = sample_env("badsha", "v1");
            e["bundle_sha256"] = json!("0".repeat(64));
            e["bundle_url"] = json!(format!("{}/bundle/vtask.tar.gz", api_url));
            Reply::json(200, e)
        }
        _ => Reply::Full {
            status: 404,
            headers: vec![],
            body: bundle_c2.clone(),
        },
    });

    let (code, stdout, stderr) = run(
        sb.grad(Some(&api_srv2.url)),
        &[
            "envs",
            "verify",
            "vtask@v1",
            "--remote",
            "--oracle",
            "--sandbox-url",
            &sbx_srv.url,
            "--sandbox-token",
            "tok",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["ok"], true);

    // SHA-256 mismatch on downloaded registered ref fails closed.
    let (code, _, stderr) = run(
        sb.grad(Some(&api_srv2.url)),
        &[
            "envs",
            "verify",
            "badsha@v1",
            "--remote",
            "--sandbox-url",
            &sbx_srv.url,
        ],
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("SHA-256 mismatch"), "stderr: {stderr}");

    // Empty `envs list`, `envs get --include-bundle-url`, invalid `--format`, invalid slug.
    let (code, stdout, _) = run(sb.grad(Some(&api_srv.url)), &["envs", "list"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("No environments registered."));

    let (code, stdout, _) = run(
        sb.grad(Some(&api_srv.url)),
        &["envs", "get", "vtask@v1", "--include-bundle-url"],
    );
    assert_eq!(code, 0);
    assert!(stdout.contains("bundle_url"), "stdout: {stdout}");

    let (code, _, _) = run(
        sb.grad(Some(&api_srv.url)),
        &["envs", "push", "./vtask", "--name", "INVALID_NAME"],
    );
    assert_ne!(code, 0);

    // 3. Fake `GRAD_PYTHON` covering probe failure, pass/fail (text + JSON), and `import harbor`.
    let bad_py = sb.path("bin/bad-python");
    write_exec(&bad_py, "#!/bin/sh\nexit 1\n");
    let (code, _, stderr) = run(
        sb.grad(None).env("GRAD_PYTHON", &bad_py),
        &["envs", "verify", "./vtask", "--oracle"],
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("grad-sdk"), "stderr: {stderr}");

    let fake_py = sb.path("bin/fake-python");
    write_exec(
        &fake_py,
        r#"#!/bin/sh
if [ "$1" = "-c" ]; then
  exit 0
fi
if [ "$FAKE_PY_FAIL" = "1" ]; then
  if echo "$@" | grep -q -- "--json"; then
    printf '{"ok":false,"error":"oracle reward 0.0"}\n'
  else
    echo "oracle failed output" >&2
  fi
  exit 1
fi
if echo "$@" | grep -q -- "--json"; then
  printf '{"ok":true,"results":[{"task_name":"vtask","passed":true}]}\n'
else
  echo "PASS vtask"
fi
exit 0
"#,
    );

    let (code, stdout, stderr) = run(
        sb.grad(Some(&api_srv.url)).env("GRAD_PYTHON", &fake_py),
        &[
            "envs",
            "verify",
            "./vtask",
            "--oracle",
            "--check-baseline",
            "--provider",
            "docker",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["ok"], true);

    let (code, stdout, stderr) = run(
        sb.grad(None).env("GRAD_PYTHON", &fake_py),
        &["envs", "verify", "./vtask", "--oracle"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("PASS vtask"));

    // Oracle failure via Python: single JSON envelope, NO misleading `grad-sdk` hint!
    let (code, _, stderr) = run(
        sb.grad(None)
            .env("GRAD_PYTHON", &fake_py)
            .env("FAKE_PY_FAIL", "1"),
        &["envs", "verify", "./vtask", "--oracle", "--json"],
    );
    assert_ne!(code, 0);
    assert!(!stderr.contains("Ensure `grad-sdk`"), "stderr: {stderr}");
    let py_err: Value = serde_json::from_str(&stderr).unwrap();
    assert_eq!(py_err["error"]["code"], "oracle_failed");

    let (code, _, stderr) = run(
        sb.grad(None)
            .env("GRAD_PYTHON", &fake_py)
            .env("FAKE_PY_FAIL", "1"),
        &["envs", "verify", "./vtask", "--oracle"],
    );
    assert_ne!(code, 0);
    assert!(!stderr.contains("grad-sdk"), "stderr: {stderr}");

    // `grad envs import harbor` delegating remote URL to Python.
    let (code, stdout, stderr) = run(
        sb.grad(Some(&api_srv.url)).env("GRAD_PYTHON", &fake_py),
        &[
            "envs",
            "import",
            "harbor",
            "github:org/bench",
            "--dataset",
            "ds1",
            "--push",
            "--ref",
            "main",
            "--subdir",
            "tasks",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["ok"], true);
}

#[test]
fn envs_shell_remote_and_local_docker_and_compose() {
    let sb = Sandbox::new("shell-all");

    // Create single Dockerfile task (with shm_size + env), image-only task, Compose task, and multi-task suite.
    let (code, _, stderr) = run(sb.grad(None), &["envs", "init", "df-shell"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    std::fs::write(
        sb.path("df-shell/task.toml"),
        "version = \"1.0\"\n[metadata]\nname = \"df-shell\"\n[environment]\ncpus = 1\nmemory_mb = 512\nshm_size_mb = 128\nallow_internet = true\nworkdir = \"/workspace\"\n[environment.env]\nFOO = \"bar\"\n",
    )
    .unwrap();

    let (code, _, _) = run(sb.grad(None), &["envs", "init", "comp-shell", "--compose"]);
    assert_eq!(code, 0);

    let img_dir = sb.path("img-shell");
    std::fs::create_dir_all(&img_dir).unwrap();
    std::fs::write(
        img_dir.join("task.toml"),
        "version = \"1.0\"\n[metadata]\nname = \"img-shell\"\n[environment]\ndocker_image = \"alpine:3.20\"\n",
    )
    .unwrap();
    std::fs::write(img_dir.join("instruction.md"), "Shell test.\n").unwrap();

    let multi = sb.path("multi-suite");
    std::fs::create_dir_all(multi.join("a/environment")).unwrap();
    std::fs::create_dir_all(multi.join("b/environment")).unwrap();
    for t in ["a", "b"] {
        std::fs::write(
            multi.join(t).join("task.toml"),
            format!("[metadata]\nname = \"{t}\"\n[environment]\ndocker_image = \"alpine\"\n"),
        )
        .unwrap();
        std::fs::write(multi.join(t).join("instruction.md"), "Task.\n").unwrap();
    }

    // 1. Remote shell against mock `grad-sandboxd` (covering stdout, stderr, non-zero exit, exec error, empty lines, exit, DELETE).
    let deleted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let deleted_c = deleted.clone();
    let sbx_srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/sandboxes") => Reply::json(201, json!({"id": "sbx_shell_1"})),
        ("POST", "/v1/sandboxes/sbx_shell_1/exec") => {
            let cmd = r.json()["command"].as_str().unwrap_or("").to_string();
            if cmd == "failcmd" {
                Reply::json(
                    200,
                    json!({"exit_code": 2, "stdout": "", "stderr": "bad arg\n", "duration_s": 0.01, "timed_out": false}),
                )
            } else if cmd == "errcmd" {
                Reply::problem(500, "exec_err", "boom")
            } else {
                Reply::json(
                    200,
                    json!({"exit_code": 0, "stdout": format!("ran:{cmd}\n"), "stderr": "", "duration_s": 0.01, "timed_out": false}),
                )
            }
        }
        ("DELETE", "/v1/sandboxes/sbx_shell_1") => {
            deleted_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Reply::json(200, json!({"deleted": true}))
        }
        _ => Reply::problem(404, "not_found", "nope"),
    });

    let (code, stdout, stderr) = run_stdin(
        sb.grad(None),
        &[
            "envs",
            "shell",
            "./img-shell",
            "--remote",
            "--sandbox-url",
            &sbx_srv.url,
            "--sandbox-token",
            "tok",
        ],
        "echo hi\n\nfailcmd\nerrcmd\nexit\n",
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("ran:echo hi"), "stdout: {stdout}");
    assert!(stderr.contains("[exit 2]"), "stderr: {stderr}");
    assert!(stderr.contains("error:"), "stderr: {stderr}");
    assert!(stderr.contains("Destroyed remote sandbox sbx_shell_1"));
    assert_eq!(deleted.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Remote shell JSON mode + EOF exit + missing sandbox URL error.
    let (code, stdout, stderr) = run_stdin(
        sb.grad(None),
        &[
            "envs",
            "shell",
            "./img-shell",
            "--remote",
            "--sandbox-url",
            &sbx_srv.url,
            "--json",
        ],
        "quit\n",
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let sh_json = parse_data(&stdout);
    assert_eq!(sh_json["mode"], "remote");
    assert_eq!(sh_json["sandbox_id"], "sbx_shell_1");

    let (code, _, stderr) = run(sb.grad(None), &["envs", "shell", "./img-shell", "--remote"]);
    assert_ne!(code, 0);
    assert!(stderr.contains("grad-sandboxd URL"), "stderr: {stderr}");

    // 2. Local Docker shell with fake `GRAD_DOCKER` script covering Dockerfile, Image, Compose, cleanup, and failures.
    let docker_log = sb.path("docker.log");
    let fake_docker = sb.path("bin/fake-docker");
    write_exec(
        &fake_docker,
        &format!(
            r#"#!/bin/sh
echo "$@" >> "{}"
case "$1" in
  build)
    [ "$FAKE_FAIL" = "build" ] && exit 1
    exit 0
    ;;
  run)
    [ "$FAKE_FAIL" = "run" ] && echo "run boom" >&2 && exit 1
    echo "cid_fake_123"
    exit 0
    ;;
  exec)
    if echo "$@" | grep -q "command -v bash"; then
      [ "$FAKE_NO_BASH" = "1" ] && exit 1
      exit 0
    fi
    exit 0
    ;;
  compose)
    if echo "$@" | grep -q " up "; then
      [ "$FAKE_FAIL" = "compose_up" ] && exit 1
    fi
    exit 0
    ;;
  rm|rmi)
    exit 0
    ;;
esac
exit 0
"#,
            docker_log.display()
        ),
    );

    // Dockerfile mode (text output + bash auto-detect + cleanup rm & rmi).
    let (code, _, stderr) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &["envs", "shell", "./df-shell"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let log_text = std::fs::read_to_string(&docker_log).unwrap();
    assert!(log_text.contains("build -t grad-shell-img-"));
    assert!(log_text.contains("--shm-size 128m"));
    assert!(log_text.contains("-e FOO=bar"));
    assert!(log_text.contains("rm -f cid_fake_123"));
    assert!(log_text.contains("rmi -f grad-shell-img-"));

    // Image-only mode with sh fallback (`FAKE_NO_BASH=1`) and explicit `--shell`.
    let (code, stdout, stderr) = run(
        sb.grad(None)
            .env("GRAD_DOCKER", &fake_docker)
            .env("FAKE_NO_BASH", "1"),
        &["envs", "shell", "./img-shell", "--json"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["mode"], "docker");

    let (code, stdout, stderr) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &[
            "envs",
            "shell",
            "./img-shell",
            "--shell",
            "/bin/sh",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["exit_code"], 0);

    // Compose mode (`up -d --build`, `exec -T`, `down -v --remove-orphans --rmi local`).
    let (code, stdout, stderr) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &["envs", "shell", "./comp-shell", "--json"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["mode"], "compose");
    let log_text2 = std::fs::read_to_string(&docker_log).unwrap();
    assert!(log_text2.contains("compose -p grad-shell-"));
    assert!(log_text2.contains("down -v --remove-orphans --rmi local"));

    // Multi-task selection & error paths.
    let (code, _, stderr) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &["envs", "shell", "./multi-suite"],
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("multiple tasks found"), "stderr: {stderr}");

    let (code, _, stderr) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &["envs", "shell", "./multi-suite", "--task", "missing"],
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("not found"), "stderr: {stderr}");

    let (code, stdout, _) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &["envs", "shell", "./multi-suite", "--task", "a", "--json"],
    );
    assert_eq!(code, 0);
    assert_eq!(parse_data(&stdout)["task"], "a");

    // Docker failure paths (build fail, run fail, compose up fail).
    let (code, _, _) = run(
        sb.grad(None)
            .env("GRAD_DOCKER", &fake_docker)
            .env("FAKE_FAIL", "build"),
        &["envs", "shell", "./df-shell"],
    );
    assert_ne!(code, 0);

    let (code, _, _) = run(
        sb.grad(None)
            .env("GRAD_DOCKER", &fake_docker)
            .env("FAKE_FAIL", "run"),
        &["envs", "shell", "./img-shell"],
    );
    assert_ne!(code, 0);

    let (code, _, _) = run(
        sb.grad(None)
            .env("GRAD_DOCKER", &fake_docker)
            .env("FAKE_FAIL", "compose_up"),
        &["envs", "shell", "./comp-shell"],
    );
    assert_ne!(code, 0);
}

#[test]
fn envs_init_from_and_from_git_cli_end_to_end() {
    let sb = Sandbox::new("scaffold-cli");
    let repo = sb.path("sample-repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::create_dir_all(repo.join("tests")).unwrap();
    std::fs::write(repo.join("pyproject.toml"), "[project]\nname = \"s\"\n").unwrap();
    std::fs::write(repo.join("src/m.py"), "def f(): return 1\n").unwrap();
    std::fs::write(
        repo.join("tests/test_m.py"),
        "from src.m import f\ndef test_f(): assert f() == 1\n",
    )
    .unwrap();

    // `grad envs init --from ./sample-repo --dir ./scaffolded`
    let (code, stdout, stderr) = run(
        sb.grad(None),
        &[
            "envs",
            "init",
            "--from",
            "./sample-repo",
            "--dir",
            "./scaffolded",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let init_data = parse_data(&stdout);
    assert_eq!(init_data["name"], "sample-repo");
    assert_eq!(init_data["detected_stack"], "python");

    // Turn `sample-repo` into a real 2-commit git repo and run `grad envs from-git`.
    let git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(args)
            .env("GIT_AUTHOR_NAME", "T")
            .env("GIT_AUTHOR_EMAIL", "t@example.com")
            .env("GIT_COMMITTER_NAME", "T")
            .env("GIT_COMMITTER_EMAIL", "t@example.com")
            .status()
            .unwrap();
        assert!(st.success());
    };
    git(&["init", "-b", "main"]);
    git(&["add", "-A"]);
    git(&["commit", "-m", "base"]);
    std::fs::write(repo.join("src/m.py"), "def f(): return 2\n").unwrap();
    std::fs::write(
        repo.join("tests/test_m.py"),
        "from src.m import f\ndef test_f(): assert f() == 2\n",
    )
    .unwrap();
    git(&["add", "-A"]);
    git(&["commit", "-m", "fix f"]);

    let (code, stdout, stderr) = run(
        sb.grad(None),
        &[
            "envs",
            "from-git",
            "./sample-repo",
            "--commit",
            "HEAD",
            "--name",
            "git-task",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let git_data = parse_data(&stdout);
    assert_eq!(git_data["name"], "git-task");
    assert!(!sb.path("git-task/environment/repo/.git").exists());
    assert!(sb.path("git-task/solution/solution.patch").is_file());
    assert!(sb.path("git-task/tests/test.patch").is_file());
}
