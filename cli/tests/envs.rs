//! Integration tests for `grad envs` (init, from-git, push, pull, list, get, delete, verify, shell).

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
            .env("GRAD_TELEMETRY_DISABLED", "1")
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

#[test]
fn envs_pull_verify_structural_registered_ref_and_python_paths() {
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

    // 2. Registered ref (`vtask@v1`) served by mock grad-server for `grad envs pull` & `grad envs verify`!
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
        ("GET", "/bundle/vtask.tar.gz") => Reply::Full {
            status: 200,
            headers: vec![("Content-Type".into(), "application/gzip".into())],
            body: bundle_c.clone(),
        },
        _ => Reply::problem(404, "not_found", "nope"),
    });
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

    // `grad envs pull vtask@v1 --out ./pulled-vtask --json`
    let (code, stdout, stderr) = run(
        sb.grad(Some(&api_srv2.url)),
        &[
            "envs",
            "pull",
            "vtask@v1",
            "--out",
            "./pulled-vtask",
            "--json",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let pulled = parse_data(&stdout);
    assert_eq!(pulled["name"], "vtask");
    assert_eq!(pulled["version"], "v1");
    assert!(sb.path("pulled-vtask/task.toml").is_file());

    // `grad envs verify vtask@v1 --json` downloads and structurally validates the registered ref locally.
    let (code, stdout, stderr) = run(
        sb.grad(Some(&api_srv2.url)),
        &["envs", "verify", "vtask@v1", "--json"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["ok"], true);
    assert_eq!(parse_data(&stdout)["tasks"][0]["path"], "vtask@v1");

    // SHA-256 mismatch on downloaded registered ref fails closed.
    let (code, _, stderr) = run(
        sb.grad(Some(&api_srv2.url)),
        &["envs", "pull", "badsha@v1", "--out", "./bad-out"],
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("SHA-256 mismatch"), "stderr: {stderr}");

    // Empty `envs list`, `envs get --include-bundle-url`, invalid slug.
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

    // A structured TOML name has a different spelling in Python. Only pass
    // the selected directory to the SDK, without filtering by name a second time.
    let task = sb.path("suite/typed");
    std::fs::create_dir_all(&task).unwrap();
    std::fs::write(
        task.join("task.toml"),
        "[metadata]\nname=['x']\n[environment]\nimage='alpine'",
    )
    .unwrap();
    std::fs::write(task.join("instruction.md"), "Fix it").unwrap();
    let select_py = sb.path("bin/select-python");
    write_exec(
        &select_py,
        r#"#!/bin/sh
if [ "$1" = "-c" ]; then exit 0; fi
test "$4" = "verify" && test "$5" = "$EXPECTED_TASK" && test "$6" = "--oracle" && test "$#" -eq 6
"#,
    );
    let (code, _, stderr) = run(
        sb.grad(None)
            .env("GRAD_PYTHON", &select_py)
            .env("EXPECTED_TASK", task.canonicalize().unwrap()),
        &[
            "envs", "verify", "./suite", "--task", r#"["x"]"#, "--oracle",
        ],
    );
    assert_eq!(code, 0, "stderr: {stderr}");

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
fn harbor_rejects_settings_python_cannot_parse_before_shell_or_oracle() {
    let sb = Sandbox::new("harbor-toml");
    let (code, _, stderr) = run(sb.grad(None), &["envs", "init", "example", "--compose"]);
    assert_eq!(code, 0, "{stderr}");
    for value in [
        "{ a = 1, }",
        "16:01",
        "24:00:00",
        "00:60:00",
        "23:59:60",
        "0000-01-01",
        "[{ t = 23:59:60 }]",
    ] {
        std::fs::write(
            sb.path("example/task.toml"),
            format!("[environment.env]\nOPTIONS = {value}"),
        )
        .unwrap();
        for args in [
            &["envs", "shell", "./example", "--json"][..],
            &["envs", "verify", "./example", "--oracle", "--json"],
        ] {
            let (code, _, stderr) = run(
                sb.grad(None)
                    .env("GRAD_PYTHON", "/missing")
                    .env("GRAD_DOCKER", "/missing"),
                args,
            );
            assert_eq!(code, 2, "{value}: {stderr}");
            assert!(stderr.contains("Invalid TOML"), "{value}: {stderr}");
            if value.starts_with('[') {
                assert!(stderr.contains("environment.env.OPTIONS[0].t"), "{stderr}");
            }
        }
    }
}

fn serve_suite(sb: &Sandbox) -> (MockServer, MockServer) {
    let bundle = grad_sdk::pack_environment_dir(&sb.path("suite")).unwrap();
    let digest = grad_sdk::sha256_hex(&bundle);
    let storage = MockServer::start(move |_| Reply::Full {
        status: 200,
        headers: vec![("Content-Type".into(), "application/gzip".into())],
        body: bundle.clone(),
    });
    let bundle_url = format!("{}/bundle/suite.tar.gz", storage.url);
    let api = MockServer::start(move |r| match r.path() {
        "/v1/environments/suite%40v2" => {
            let mut env = sample_env("suite", "v2");
            env["bundle_sha256"] = json!(digest);
            env["bundle_url"] = json!(bundle_url);
            Reply::json(200, env)
        }
        _ => Reply::problem(404, "not_found", "missing"),
    });
    (storage, api)
}

#[test]
fn registered_verify_preserves_the_single_task_directory() {
    let sb = Sandbox::new("wrapped-task");
    std::fs::create_dir_all(sb.path("suite/nested/environment")).unwrap();
    std::fs::write(sb.path("suite/nested/instruction.md"), "Fix it").unwrap();
    std::fs::write(
        sb.path("suite/nested/environment/compose.yaml"),
        "services:\n  main: {image: alpine}",
    )
    .unwrap();
    for value in ["0000-01-01", "'private-path'"] {
        std::fs::write(
            sb.path("suite/nested/task.toml"),
            format!("[environment.env]\nPATH = {value}"),
        )
        .unwrap();
        let (_storage, api) = serve_suite(&sb);
        let (code, _, stderr) = run(
            sb.grad(Some(&api.url)),
            &["envs", "verify", "suite@v2", "--json"],
        );
        assert_eq!(code, 2, "{stderr}");
        assert!(stderr.contains("suite@v2/nested/task.toml"), "{stderr}");
        assert!(!stderr.contains("grad-env-"), "{stderr}");
        if value == "0000-01-01" {
            assert!(stderr.contains("environment.env.PATH"), "{stderr}");
        } else {
            let result: Value = serde_json::from_str(&stderr).unwrap();
            assert_eq!(
                result["error"]["details"]["tasks"][0]["path"],
                "suite@v2/nested"
            );
        }
    }
}

#[test]
fn structural_verify_reports_all_compose_migrations_before_execution() {
    let sb = Sandbox::new("compose-upgrade");
    for name in ["first", "second", "valid"] {
        let path = format!("suite/{name}");
        std::fs::create_dir_all(sb.path(&format!("{path}/environment"))).unwrap();
        let key = if name == "valid" { "APP_PATH" } else { "PATH" };
        std::fs::write(
            sb.path(&format!("{path}/task.toml")),
            format!("[metadata]\nname='shared'\n[environment.env]\n{key}='private-path'"),
        )
        .unwrap();
        std::fs::write(sb.path(&format!("{path}/instruction.md")), "Fix it").unwrap();
        std::fs::write(
            sb.path(&format!("{path}/environment/compose.yaml")),
            "services:\n  main: {image: alpine}",
        )
        .unwrap();
    }
    let (code, stdout, stderr) = run(sb.grad(None), &["envs", "verify", "./suite", "--json"]);
    assert_eq!(code, 2, "{stderr}");
    assert!(stdout.is_empty());
    let data: Value = serde_json::from_str(&stderr).unwrap();
    assert_eq!(data["ok"], false);
    let tasks = data["error"]["details"]["tasks"].as_array().unwrap();
    assert_eq!(tasks.len(), 3);
    for task in tasks {
        let path = std::path::Path::new(task["path"].as_str().unwrap());
        if path.ends_with("valid") {
            assert!(task.get("error").is_none());
        } else {
            let error = task["error"].as_str().unwrap();
            assert!(error.contains("reserved or invalid Compose key"));
            assert!(error.contains(&path.join("task.toml").display().to_string()));
        }
    }
    assert!(!stderr.contains("private-path"));
    let (code, stdout, stderr) = run(sb.grad(None), &["envs", "verify", "./suite"]);
    assert_eq!(code, 2, "{stderr}");
    assert_eq!(stdout.matches("FAIL ").count(), 2, "{stdout}");
    assert_eq!(stdout.matches("OK   shared").count(), 1);
    let stdout = stdout.replace(std::path::MAIN_SEPARATOR, "/");
    assert!(stdout.contains("first/task.toml") && stdout.contains("second/task.toml"));
    let (_storage, api) = serve_suite(&sb);
    let (code, _, stderr) = run(
        sb.grad(Some(&api.url)),
        &["envs", "verify", "suite@v2", "--json"],
    );
    assert_eq!(code, 2, "{stderr}");
    let result: Value = serde_json::from_str(&stderr).unwrap();
    for task in result["error"]["details"]["tasks"].as_array().unwrap() {
        assert!(task["path"].as_str().unwrap().starts_with("suite@v2/"));
    }
    assert!(
        stderr.contains("suite@v2/first/task.toml") && stderr.contains("suite@v2/second/task.toml")
    );
    assert!(!stderr.contains("grad-env-"));
    let (code, _, stderr) = run(
        sb.grad(None).env("GRAD_PYTHON", "/missing-python"),
        &["envs", "verify", "./suite", "--oracle"],
    );
    assert_eq!(code, 2);
    assert!(
        stderr.contains("reserved or invalid Compose key"),
        "{stderr}"
    );
}

#[test]
fn oracle_checks_minimum_compose_policy_before_starting_python_driver() {
    let sb = Sandbox::new("compose-policy");
    let (code, _, stderr) = run(sb.grad(None), &["envs", "init", "example", "--compose"]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::create_dir(sb.path("grad")).unwrap();
    std::fs::write(
        sb.path("grad/__init__.py"),
        "import os\nclass DockerProvider:\n    compose_env_filter_version = int(os.environ['POLICY'])\n",
    )
    .unwrap();
    std::fs::write(sb.path("grad/cli.py"), "print('oracle started')").unwrap();
    for (key, minimum) in [("GIT_SHA", 2), ("DOCKER_REGISTRY", 3)] {
        std::fs::write(
            sb.path("example/task.toml"),
            format!("[environment.env]\n{key}='sample'\n"),
        )
        .unwrap();
        for version in [minimum - 1, minimum, minimum + 1] {
            let (code, stdout, stderr) = run(
                sb.grad(None)
                    .env("GRAD_PYTHON", "python3")
                    .env("PYTHONPATH", &sb.dir)
                    .env("POLICY", version.to_string()),
                &["envs", "verify", "./example", "--oracle"],
            );
            if version < minimum {
                assert_eq!(code, 2, "{stderr}");
                assert!(stderr.contains(&format!("policy v{minimum}")), "{stderr}");
                assert!(!stdout.contains("oracle started"));
            } else {
                assert_eq!(code, 0, "{stderr}");
                assert!(stdout.contains("oracle started"));
            }
        }
    }
}

#[test]
fn envs_shell_local_docker_and_compose() {
    let sb = Sandbox::new("shell-all");

    // Create single Dockerfile task (with shm_size + env), image-only task, Compose task, and multi-task suite.
    let (code, _, stderr) = run(sb.grad(None), &["envs", "init", "df-shell"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    std::fs::write(
        sb.path("df-shell/task.toml"),
        "version = \"1.0\"\n[metadata]\nname = \"df-shell\"\n[environment]\ncpus = 1\nmemory_mb = 512\nshm_size_mb = 128\nallow_internet = true\nworkdir = \"/workspace\"\n[environment.env]\nFOO = \"bar\"\nDEBUG = true\nCACHE = false\nTHRESHOLD = 0.5\n",
    )
    .unwrap();

    let (code, _, _) = run(sb.grad(None), &["envs", "init", "comp-shell", "--compose"]);
    assert_eq!(code, 0);

    std::fs::write(
        sb.path("comp-shell/task.toml"),
        r#"[environment.env]
GRAD_TEST_CTX = 'worker'
RATE = 0.5
THRESHOLD = 1e-5
UNUSED = [1, 2]
OPTIONS = { enabled = true }
MIXED = { z = "it's fine", a = [true, 0.125, -inf, nan], nested = { ok = false } }
WHEN = 2025-02-01T04:05:06.0789Z
DAY = 2025-02-01
CLOCK = 16:01:02.010
DOCKER_REGISTRY = 'registry.test'
DOCKER_TAG = 'latest'
GIT_REPO = 'sample'
GIT_REF = 'main'
SSH_PORT = 2222
DOCKER_IMAGE_TAG = 'v2'
GIT_SHA = 'abc'
BASE_SERVICE = 'worker'
'app.mode' = 'sample'
'app-mode' = 'sample'
"#,
    )
    .unwrap();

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

    // Local Docker shell with fake `GRAD_DOCKER` script covering Dockerfile, Image, Compose, cleanup, and failures.
    let docker_log = sb.path("docker.log");
    let fake_docker = sb.path("bin/fake-docker");
    write_exec(
        &fake_docker,
        &format!(
            r#"#!/bin/sh
echo "$@ $GRAD_TEST_CTX $RATE $THRESHOLD" >> "{}"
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
    [ "$PATH" != "/container-only" ] || exit 2
    [ "$DOCKER_CONTEXT" = "caller" ] || exit 2
    [ "$COMPOSE_PROJECT_NAME" != "task" ] || exit 2
    [ "$DOCKER_IMAGE_TAG" = "v2" ] || exit 2
    [ "$GIT_SHA" = "abc" ] || exit 2
    [ "$OPTIONS" = "{{'enabled': True}}" ] || exit 2
    [ "$UNUSED" = "[1, 2]" ] || exit 2
    [ "$MIXED" = "{{'z': \"it's fine\", 'a': [True, 0.125, -inf, nan], 'nested': {{'ok': False}}}}" ] || exit 2
    [ "$WHEN" = "2025-02-01 04:05:06.078900+00:00" ] || exit 2
    [ "$DAY $CLOCK" = "2025-02-01 16:01:02.010000" ] || exit 2
    [ "$DOCKER_REGISTRY $DOCKER_TAG $GIT_REPO $GIT_REF $SSH_PORT" = "registry.test latest sample main 2222" ] || exit 2
    [ "$GODEBUG $PROGRAMDATA $HTTPS_PROXY $SSL_CERT_FILE" = "caller caller caller caller" ] || exit 2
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
    assert!(log_text.contains("-e DEBUG=True"));
    assert!(log_text.contains("-e THRESHOLD=0.5"));
    assert!(log_text.contains("-e CACHE=False"));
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

    let compose_cmd = || {
        let mut cmd = sb.grad(None);
        cmd.env("GRAD_PYTHON", "python3");
        for key in [
            "DOCKER_CONTEXT",
            "COMPOSE_PROJECT_NAME",
            "GODEBUG",
            "PROGRAMDATA",
            "HTTPS_PROXY",
            "SSL_CERT_FILE",
        ] {
            cmd.env(key, "caller");
        }
        cmd
    };

    // Compose mode (`up -d --build`, `exec -T`, `down -v --remove-orphans --rmi local`).
    let (code, stdout, stderr) = run(
        compose_cmd()
            .env("GRAD_DOCKER", "fake-docker")
            .env(
                "PATH",
                std::env::join_paths(
                    std::iter::once(sb.path("bin"))
                        .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
                )
                .unwrap(),
            )
            .env("GRAD_TEST_CTX", "wrong")
            .env("DOCKER_REGISTRY", "wrong"),
        &["envs", "shell", "./comp-shell", "--json"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(parse_data(&stdout)["mode"], "compose");
    let log_text2 = std::fs::read_to_string(&docker_log).unwrap();
    let compose: Vec<_> = log_text2
        .lines()
        .filter(|line| line.starts_with("compose -p grad-shell-"))
        .collect();
    assert_eq!(compose.len(), 3);
    for line in compose {
        assert!(line.ends_with(" worker 0.5 1e-05"), "{line}");
    }
    assert!(log_text2.contains("down -v --remove-orphans --rmi local"));

    let task_file = sb.path("comp-shell/task.toml");
    let settings = std::fs::read_to_string(&task_file).unwrap();
    for key in [
        "PATH",
        "DOCKER_CONTEXT",
        "COMPOSE_PROJECT_NAME",
        "COMPOSE_COMPATIBILITY",
        "BUILDX_NO_DEFAULT_ATTESTATIONS",
        "BUILDKIT_FUTURE_CONTROL",
        "GIT_TEMPLATE_DIR",
        "XDG_STATE_HOME",
        "SSH_FUTURE_CONTROL",
        "GODEBUG",
        "PROGRAMDATA",
        "HTTPS_PROXY",
        "SSL_CERT_FILE",
        "ſſh_auth_sock",
    ] {
        std::fs::write(&task_file, format!("{settings}\n'{key}' = 'private-value'")).unwrap();
        let (code, _, stderr) = run(
            compose_cmd().env("GRAD_DOCKER", &fake_docker),
            &["envs", "shell", "./comp-shell", "--json"],
        );
        assert_eq!(code, 2, "{stderr}");
        assert!(
            stderr.contains(key) && !stderr.contains("private-value"),
            "{stderr}"
        );
    }
    std::fs::write(&task_file, &settings).unwrap();
    let manifest = sb.path("comp-shell/environment/docker-compose.yaml");
    let original = std::fs::read(&manifest).unwrap();
    // The Docker double checks that every command receives the SDK values.
    // The caller can supply a config source indirectly through COMPOSE_ENV_FILES.
    let defaults = sb.path("project.env");
    std::fs::write(&defaults, "SOURCE_KEY=OPTIONS\n").unwrap();
    std::fs::write(
        &manifest,
        r#"services:
  main:
    image: alpine
    environment: [UNUSED]
    labels:
      selector: "${COMPOSE_PROJECT_NAME:?}/${BASE_SERVICE:-${UNUSED}}"
configs:
  from_file: {environment: "${SOURCE_KEY:?required}"}
"#,
    )
    .unwrap();
    // A nested date and non-ASCII string need the Python repr fallback.
    std::fs::write(
        &task_file,
        format!("\u{feff}{settings}\nDATES=[2026-03-05]\nLABELS=['café']\n"),
    )
    .unwrap();
    let (code, _, stderr) = run(
        compose_cmd()
            .env("GRAD_DOCKER", &fake_docker)
            .env("GRAD_PYTHON", "/missing-python")
            .env("OPTIONS", "host"),
        &["envs", "shell", "./comp-shell", "--json"],
    );
    assert_eq!(code, 2, "{stderr}");
    assert!(
        stderr.contains("environment.env.DATES")
            && stderr.contains("environment.env.LABELS")
            && stderr.contains("GRAD_PYTHON"),
        "{stderr}"
    );
    assert_eq!(std::fs::read_to_string(&docker_log).unwrap(), log_text2);
    let (code, stdout, stderr) = run(
        compose_cmd()
            .env("GRAD_DOCKER", &fake_docker)
            .env("COMPOSE_ENV_FILES", &defaults)
            .env("OPTIONS", "host")
            .env("UNUSED", "host"),
        &["envs", "shell", "./comp-shell", "--json"],
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(parse_data(&stdout)["ignored_environment_keys"], json!([]));
    std::fs::write(&task_file, &settings).unwrap();
    let (code, _, stderr) = run(
        compose_cmd()
            .env("GRAD_DOCKER", &fake_docker)
            .env("GRAD_PYTHON", "/missing-python")
            .env("COMPOSE_ENV_FILES", &defaults)
            .env("OPTIONS", "host")
            .env("UNUSED", "host"),
        &["envs", "shell", "./comp-shell", "--json"],
    );
    assert_eq!(code, 0, "{stderr}");
    let quoted = settings
        .replace("UNUSED = [1, 2]", "UNUSED = '[1, 2]'")
        .replace(
            "OPTIONS = { enabled = true }",
            r#"OPTIONS = "{'enabled': True}""#,
        );
    std::fs::write(&task_file, quoted).unwrap();
    let (code, _, stderr) = run(
        compose_cmd()
            .env("GRAD_DOCKER", &fake_docker)
            .env("GRAD_PYTHON", "/missing-python")
            .env("COMPOSE_ENV_FILES", &defaults),
        &["envs", "shell", "./comp-shell", "--json"],
    );
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(&task_file, settings).unwrap();
    std::fs::write(manifest, original).unwrap();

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

    // Structural and executable checks must select the same task.
    std::fs::write(
        multi.join("b/task.toml"),
        "[metadata]\nname='a'\n[environment]\nimage='alpine'",
    )
    .unwrap();
    for args in [
        &["envs", "verify", "./multi-suite", "--task", "a"][..],
        &["envs", "verify", "./multi-suite", "--task", "a", "--oracle"],
        &["envs", "shell", "./multi-suite", "--task", "a"],
    ] {
        let (code, _, stderr) = run(sb.grad(None).env("GRAD_DOCKER", &fake_docker), args);
        assert_eq!(code, 2);
        assert!(stderr.contains("Ambiguous Harbor task name: a"), "{stderr}");
    }
    let (code, _, stderr) = run(sb.grad(None), &["envs", "verify", "./multi-suite/a"]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(
        multi.join("a/task.toml"),
        "[environment]\nimage='alpine'\n[environment.env]\nVAR=[1, 2]",
    )
    .unwrap();
    let (code, _, stderr) = run(
        sb.grad(None).env("GRAD_DOCKER", &fake_docker),
        &["envs", "shell", "./multi-suite/a"],
    );
    assert_eq!(code, 2);
    assert!(stderr.contains("Quote environment.env.VAR"), "{stderr}");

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
        compose_cmd()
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
