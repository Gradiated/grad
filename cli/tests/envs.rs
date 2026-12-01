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

fn run(mut c: Command, args: &[&str]) -> (i32, String, String) {
    let out = c.args(args).output().unwrap();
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
