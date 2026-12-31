//! Live CLI suite against the real grad-server started by grad-test-stack.
//!
//! Skips cleanly when `grad-test-stack` is missing (run
//! `cargo build --locked -p grad-server -p grad-test-stack --bin grad-server --bin grad-test-stack`) or `GRAD_SKIP_LIVE=1` is set.
//! The torch test also uploads the harness's tiny LoRAs (`grad artifacts
//! upload`), valid and invalid, and plans continued training from one. It
//! needs `GRAD_TRAINER_PYTHON` pointing at a Python with the pinned torch stack
//! (for example `.venv-trainer/bin/python` from CONTRIBUTING.md); it skips otherwise.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

struct Stack {
    child: Child,
    info: Value,
}

impl Stack {
    fn url(&self) -> String {
        self.info["base_url"].as_str().unwrap().to_string()
    }
    fn key(&self) -> String {
        self.info["api_key"].as_str().unwrap().to_string()
    }
}

impl Drop for Stack {
    fn drop(&mut self) {
        // wait() closes the child's stdin, which triggers the stack's cleanup.
        let _ = self.child.wait();
    }
}

fn start(args: &[&str]) -> Option<Stack> {
    if std::env::var("GRAD_SKIP_LIVE").as_deref() == Ok("1") {
        eprintln!("skipping live test: GRAD_SKIP_LIVE=1");
        return None;
    }
    let repo = repo();
    let harness = std::env::var_os("GRAD_TEST_STACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let target = std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into());
            repo.join(target).join("debug/grad-test-stack")
        });
    if !harness.exists() && std::env::var_os("GRAD_TEST_STACK").is_none() {
        eprintln!("skipping live test: {} not built", harness.display());
        return None;
    }
    let mut child = Command::new(harness)
        .args(args)
        .current_dir(repo)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start harness");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let _ = BufReader::new(stdout).read_line(&mut line);
        let _ = tx.send(line);
    });
    let line = rx
        .recv_timeout(Duration::from_secs(300))
        .expect("harness did not report ready");
    let info: Value = serde_json::from_str(line.trim())
        .unwrap_or_else(|e| panic!("invalid harness response: {e}"));
    Some(Stack { child, info })
}

struct Home {
    dir: PathBuf,
}

impl Home {
    fn new(tag: &str) -> Home {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("grad-live-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Home { dir }
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Out {
    fn json(&self) -> Value {
        serde_json::from_str(&self.stdout)
            .unwrap_or_else(|e| panic!("{}: {}\n{}", e, self.stdout, self.stderr))
    }
}

fn grad_command(home: &Home, args: &[&str]) -> Command {
    let mut c = Command::new(assert_cmd::cargo::cargo_bin("grad"));
    c.args(args)
        .current_dir(&home.dir)
        .env("HOME", &home.dir)
        .env("XDG_CONFIG_HOME", home.dir.join("xdg"))
        .env_remove("XDG_DATA_HOME")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env_remove("GRADIATED_API_KEY")
        .env_remove("GRADIATED_BASE_URL")
        .env_remove("GRADIATED_PROFILE")
        .stdin(Stdio::null());
    c
}

fn grad(home: &Home, args: &[&str], extra_env: &[(&str, &str)]) -> Out {
    let mut c = grad_command(home, args);
    for (k, v) in extra_env {
        c.env(k, v);
    }
    let out = c.output().unwrap();
    Out {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn ok(o: &Out) {
    assert_eq!(o.code, 0, "stdout:\n{}\nstderr:\n{}", o.stdout, o.stderr);
}

fn write_sft(path: &Path, n: usize) {
    let mut s = String::new();
    for i in 0..n {
        s.push_str(
            &json!({"session_id": format!("s{}", i), "messages": [
                {"role": "user", "content": format!("Reset my password {}", i)},
                {"role": "assistant", "content": "Open Settings, then Security."}]})
            .to_string(),
        );
        s.push('\n');
    }
    std::fs::write(path, s).unwrap();
}

/// `GET /__fault/stats` from the harness fault proxy (plain HTTP/1.0).
fn fault_stats(fault_url: &str) -> Value {
    use std::io::{Read, Write};
    let addr = fault_url.trim_start_matches("http://");
    let mut conn = std::net::TcpStream::connect(addr).unwrap();
    write!(
        conn,
        "GET /__fault/stats HTTP/1.0\r\nHost: {}\r\n\r\n",
        addr
    )
    .unwrap();
    let mut text = String::new();
    conn.read_to_string(&mut text).unwrap();
    serde_json::from_str(text.split("\r\n\r\n").nth(1).unwrap_or("")).unwrap()
}

#[test]
fn live_post_whose_response_was_lost_is_replayed() {
    let Some(stack) = start(&["--auth", "api_key", "--worker", "none"]) else {
        return;
    };
    let home = Home::new("idempotent");
    let key = stack.key();
    let fault_url = stack.info["fault_url"].as_str().unwrap().to_string();
    // The fault proxy lets the server commit the first attempt, then answers 503; the
    // retry carries the same Idempotency-Key, so the server replays 201 instead of 409.
    let flaky = [
        ("GRADIATED_BASE_URL", fault_url.as_str()),
        ("GRADIATED_API_KEY", key.as_str()),
    ];
    let o = grad(
        &home,
        &["--json", "datasets", "create", "rs-idempotent"],
        &flaky,
    );
    ok(&o);
    assert!(
        o.json().to_string().contains("rs-idempotent"),
        "{}",
        o.stdout
    );
    let stats = fault_stats(&fault_url);
    assert!(stats["dropped"].as_u64() >= Some(1), "{}", stats);
    assert!(stats["replayed"].as_u64() >= Some(1), "{}", stats);
    let url = stack.url();
    let direct = [
        ("GRADIATED_BASE_URL", url.as_str()),
        ("GRADIATED_API_KEY", key.as_str()),
    ];
    let again = grad(&home, &["datasets", "create", "rs-idempotent"], &direct);
    assert_eq!(
        again.code, 5,
        "a new logical create is not replayed: {}",
        again.stderr
    );
}

#[test]
fn live_shared_tools_use_the_same_training_api_as_native_commands() {
    let Some(stack) = start(&["--auth", "api_key", "--worker", "none"]) else {
        return;
    };
    let home = Home::new("agent-tools");
    let url = stack.url();
    let key = stack.key();
    let env = [
        ("GRADIATED_BASE_URL", url.as_str()),
        ("GRADIATED_API_KEY", key.as_str()),
    ];

    let input = home.dir.join("tool-input.json");
    std::fs::write(
        &input,
        json!({"name": "agent-fixture", "idempotency_key": "dataset-1"}).to_string(),
    )
    .unwrap();
    let created = grad(
        &home,
        &[
            "tools",
            "call",
            "grad_datasets_create",
            "--input",
            "tool-input.json",
        ],
        &env,
    );
    ok(&created);
    let native = grad(&home, &["datasets", "get", "agent-fixture", "--json"], &env);
    ok(&native);
    assert_eq!(native.json()["data"]["id"], created.json()["data"]["id"]);
    assert_eq!(native.json()["data"]["name"], "agent-fixture");

    let runs = grad(&home, &["tools", "call", "grad_runs_list"], &env);
    ok(&runs);
    assert_eq!(runs.json()["data"]["data"], json!([]));
}

#[test]
fn live_self_hosted_quickstart() {
    let Some(stack) = start(&["--auth", "api_key", "--worker", "reference"]) else {
        return;
    };
    let home = Home::new("selfhosted");
    let url = stack.url();
    let key = stack.key();

    // grad login (validated against the server).
    ok(&grad(
        &home,
        &["login", "--base-url", &url, "--api-key", &key],
        &[],
    ));
    let o = grad(
        &home,
        &[
            "login",
            "--profile",
            "bad",
            "--base-url",
            &url,
            "--api-key",
            "grad_not_a_key",
        ],
        &[],
    );
    assert_eq!(o.code, 3, "{}", o.stderr);

    // grad datasets import file (upload + import job run by the worker).
    write_sft(&home.dir.join("support_traces.jsonl"), 40);
    let o = grad(
        &home,
        &[
            "datasets",
            "import",
            "file",
            "./support_traces.jsonl",
            "--dataset",
            "support-prod",
        ],
        &[],
    );
    ok(&o);
    assert!(o.stdout.contains("40 imported · 0 dropped"), "{}", o.stdout);

    // grad train --plan / --wait.
    let o = grad(
        &home,
        &[
            "--json",
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-sft",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
            "--batch-size",
            "8",
            "--plan",
        ],
        &[],
    );
    ok(&o);
    assert!(o.json()["data"]["estimated_steps"].as_u64().unwrap() >= 1);
    let o = grad(
        &home,
        &[
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-sft",
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
            "--batch-size",
            "8",
            "--set",
            "warmup=0",
            "--wait",
        ],
        &[],
    );
    ok(&o);
    assert!(
        o.stdout
            .contains("✓ Trained support-sft (test/tiny-qwen3 · sft"),
        "{}",
        o.stdout
    );
    assert!(
        o.stdout.contains("artifact") && o.stdout.contains("support-sft@"),
        "{}",
        o.stdout
    );

    // The run is billed: in this month's summary, and listed by its name.
    let o = grad(&home, &["--json", "usage", "--by", "kind"], &[]);
    ok(&o);
    let summary = o.json()["data"].clone();
    assert!(summary["tokens"].as_u64().unwrap() > 0, "{}", summary);
    assert!(
        summary["top_runs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["name"] == "support-sft"),
        "{}",
        summary
    );
    assert!(
        summary["groups"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g["key"] == "training"),
        "{}",
        summary
    );
    let o = grad(
        &home,
        &[
            "--json",
            "usage",
            "list",
            "--run",
            "support-sft",
            "--kind",
            "training",
        ],
        &[],
    );
    ok(&o);
    let rows = o.json()["data"]["data"].as_array().unwrap().clone();
    assert!(!rows.is_empty());
    assert!(
        rows.iter().all(|r| r["ref_name"] == "support-sft"),
        "{:?}",
        rows
    );
    let o = grad(&home, &["usage", "list", "--from", "2026-02-30"], &[]);
    assert_eq!(o.code, 2, "{}", o.stderr);

    // Round-trip the run config: re-planning the exported file resolves exactly
    // the same config (zero values such as warmup=0 included).
    let o = grad(&home, &["runs", "get", "support-sft", "--yaml"], &[]);
    ok(&o);
    std::fs::write(home.dir.join("recipe.yaml"), &o.stdout).unwrap();
    let replanned = grad(
        &home,
        &["--json", "train", "-f", "recipe.yaml", "--plan"],
        &[],
    );
    ok(&replanned);
    let o = grad(&home, &["--json", "runs", "get", "support-sft"], &[]);
    ok(&o);
    let mut original = o.json()["data"]["resolved_config"].clone();
    let mut again = replanned.json()["data"]["resolved_config"].clone();
    assert_eq!(original["warmup"], 0.0);
    // The file pins the auto-resolved lr as a number, so only its provenance differs.
    assert_eq!(again["lr_source"], "explicit");
    original["lr_source"] = Value::Null;
    again["lr_source"] = Value::Null;
    assert_eq!(again, original);
    let o = grad(&home, &["runs", "metrics", "support-sft"], &[]);
    ok(&o);
    assert!(o.stdout.contains("STEP"));

    // grad artifacts download --output DIR (verified + extracted).
    let o = grad(
        &home,
        &[
            "artifacts",
            "download",
            "support-sft@latest",
            "--output",
            "./support-sft",
        ],
        &[],
    );
    ok(&o);
    assert!(home.dir.join("support-sft/manifest.json").is_file());

    // A trained artifact records its run.
    let o = grad(
        &home,
        &["--json", "artifacts", "get", "support-sft@latest"],
        &[],
    );
    ok(&o);
    let a: Value = serde_json::from_str(&o.stdout).unwrap();
    assert_eq!(a["data"]["provenance"]["source"], "run");

    // grad eval against the harness's OpenAI-compatible inference fixture.
    std::fs::write(
        home.dir.join("rubric.yaml"),
        "- name: nonempty\n  kind: validator\n  validator: non_empty\n",
    )
    .unwrap();
    let o = grad(
        &home,
        &[
            "eval",
            "--name",
            "smoke",
            "--models",
            "qwen/qwen3.5-9b",
            "--dataset",
            "support-prod",
            "--rubric",
            "rubric.yaml",
            "--limit",
            "5",
            "--wait",
        ],
        &[],
    );
    ok(&o);
    assert!(o.stdout.contains("qwen/qwen3.5-9b"), "{}", o.stdout);

    // grad datasets score / filter: score the records' own answers, then keep the passing ones.
    std::fs::write(
        home.dir.join("score.yaml"),
        "- name: mentions_settings\n  kind: regex\n  pattern: Settings\n",
    )
    .unwrap();
    let o = grad(
        &home,
        &[
            "datasets",
            "score",
            "support-prod",
            "--rubric",
            "score.yaml",
            "--wait",
        ],
        &[],
    );
    ok(&o);
    assert!(
        o.stdout.contains("Scored dataset support-prod"),
        "{}",
        o.stdout
    );
    let o = grad(
        &home,
        &[
            "--json",
            "datasets",
            "filter",
            "support-prod",
            "--score",
            "mentions_settings>=1",
        ],
        &[],
    );
    ok(&o);
    let view: Value = serde_json::from_str(&o.stdout).unwrap();
    assert!(
        view["data"]["record_count"].as_i64().unwrap_or(0) > 0,
        "{}",
        o.stdout
    );

    // recipe evals and loggers in a run file: the plan pins the eval's dataset version,
    // and the logger its integration (connected from MLflow's own env vars; its
    // connection test fails, which only warns).
    let o = grad(
        &home,
        &["integrations", "add", "mlflow", "--from-env"],
        &[
            ("MLFLOW_TRACKING_URI", "http://127.0.0.1:9"),
            ("MLFLOW_TRACKING_TOKEN", "fake-mlflow-token"),
        ],
    );
    ok(&o);
    std::fs::write(
        home.dir.join("tracked.yaml"),
        "dataset: support-prod\nname: tracked\nrecipe: sft\nmodel: test/tiny-qwen3\nevals:\n  - dataset: support-prod\n    limit: 5\nloggers:\n  - kind: mlflow\n    experiment: tracked\n",
    )
    .unwrap();
    let o = grad(
        &home,
        &["--json", "train", "-f", "tracked.yaml", "--plan"],
        &[],
    );
    ok(&o);
    let plan: Value = serde_json::from_str(&o.stdout).unwrap();
    let pinned = &plan["data"]["resolved_config"]["checkpoint_evals"][0];
    assert_eq!(pinned["dataset"], "support-prod", "{}", o.stdout);
    assert_eq!(pinned["limit"], 5, "{}", o.stdout);
    let logger = &plan["data"]["resolved_config"]["loggers"][0];
    assert_eq!(logger["integration"], "mlflow", "{}", o.stdout);
    assert!(logger.get("integration_id").is_none(), "{}", o.stdout);

    // A built-in benchmark import is queued with its pinned source.
    let o = grad(
        &home,
        &[
            "--json",
            "datasets",
            "import",
            "benchmark",
            "gsm8k",
            "--limit",
            "5",
            "--no-wait",
        ],
        &[],
    );
    ok(&o);
    let job: Value = serde_json::from_str(&o.stdout).unwrap();
    assert_eq!(job["data"]["dataset"], "gsm8k-5", "{}", o.stdout);
    assert_eq!(job["data"]["source"]["benchmark"], "gsm8k", "{}", o.stdout);

    // `grad keys create` makes a full-access (admin) key; self-hosted keys
    // do not expire.
    let o = grad(&home, &["--json", "keys", "create", "--name", "ci"], &[]);
    ok(&o);
    assert_eq!(o.json()["data"]["key"]["scopes"], json!(["admin"]));
    let secret = o.json()["data"]["secret"].as_str().unwrap().to_string();
    ok(&grad(&home, &["--api-key", &secret, "runs", "list"], &[]));
    let o = grad(
        &home,
        &["keys", "create", "--name", "ci-2", "--expires-in", "1d"],
        &[],
    );
    assert_eq!(o.code, 5, "{}", o.stderr);
    assert!(o.stderr.contains("do not expire"), "{}", o.stderr);

    // grad integrations add --from-env, then a source through it. The fake keys
    // point at this server, so the connection test fails (reported, exit 0).
    let env = [
        ("LANGFUSE_PUBLIC_KEY", "pk-lf-live-fake"),
        ("LANGFUSE_SECRET_KEY", "sk-lf-live-fake"),
        ("LANGFUSE_HOST", url.as_str()),
    ];
    let o = grad(
        &home,
        &["--json", "integrations", "add", "langfuse", "--from-env"],
        &env,
    );
    ok(&o);
    assert_eq!(o.json()["data"]["name"], "langfuse");
    assert_eq!(o.json()["data"]["status"], "failing", "{}", o.stdout);
    assert!(!o.stdout.contains("sk-lf-live-fake"), "{}", o.stdout);
    let o = grad(
        &home,
        &[
            "--json",
            "sources",
            "add",
            "live-traces",
            "--from",
            "langfuse",
        ],
        &[],
    );
    ok(&o);
    let source = o.json()["data"]["id"].as_str().unwrap().to_string();
    assert_eq!(o.json()["data"]["provider"]["integration"], "langfuse");
    let o = grad(&home, &["--json", "integrations", "rm", "langfuse"], &[]);
    assert_eq!(o.code, 5, "{}", o.stderr);
    ok(&grad(&home, &["sources", "rm", &source], &[]));
    ok(&grad(&home, &["integrations", "rm", "langfuse"], &[]));
}

#[test]
fn live_sweep_groups_effective_settings_and_replays_without_new_runs() {
    let Some(stack) = start(&["--worker", "reference"]) else {
        return;
    };
    let home = Home::new("sweep");
    let url = stack.url();
    let key = stack.key();
    let env = [
        ("GRADIATED_BASE_URL", url.as_str()),
        ("GRADIATED_API_KEY", key.as_str()),
    ];
    let invoke = |args: &[&str]| {
        let output = grad(&home, args, &env);
        ok(&output);
        output.json()["data"].clone()
    };
    write_sft(&home.dir.join("train.jsonl"), 40);
    invoke(&[
        "--json",
        "datasets",
        "import",
        "file",
        "./train.jsonl",
        "--dataset",
        "demo",
    ]);
    std::fs::write(
        home.dir.join("study.yaml"),
        "\
name: study
dataset: demo
recipe: sft
model: test/tiny-qwen3
split: {seed: 7, eval_fraction: 0.2}
sweep:
  - {seed: 0}
  - {seed: 1, epochs: 1}
  - {seed: [0, 1], split.seed: 19}
",
    )
    .unwrap();
    let train = [
        "--json",
        "train",
        "-f",
        "study.yaml",
        "--max-cost-usd",
        "2.01",
        "--idempotency-key",
        "study-v1",
        "--wait",
        "--timeout",
        "90",
    ];
    let report = invoke(&train);
    assert_eq!(report["run_count"], 4);
    assert_eq!(report["metrics"].as_array().unwrap().len(), 2);
    assert_eq!(
        report["metrics"][0]["parameters"],
        json!({"epochs": 1, "split.seed": 7})
    );
    assert_eq!(
        report["metrics"][1]["parameters"],
        json!({"epochs": 1, "split.seed": 19})
    );
    for group in report["metrics"].as_array().unwrap() {
        assert_eq!(group["count"], 2);
        assert!(group["stddev"].is_number());
    }
    let replay = invoke(&train);
    for (i, row) in report["runs"].as_array().unwrap().iter().enumerate() {
        assert_eq!(row["status"], "completed");
        assert_eq!(row["run_id"], replay["runs"][i]["run_id"]);
        let run = invoke(&["--json", "runs", "get", row["run_id"].as_str().unwrap()]);
        assert_eq!(run["max_cost_usd"], 0.5025);
        assert_eq!(run["resolved_config"]["seed"], i % 2);
        assert_eq!(
            run["resolved_config"]["split"]["seed"],
            if i < 2 { 7 } else { 19 }
        );
    }
    // Retry from the saved plan after the original input has expired.
    let study = home.dir.join("study.yaml");
    let settings = std::fs::read_to_string(&study).unwrap();
    std::fs::write(
        study,
        format!(
            "{settings}dataset_snapshot: {}\n",
            report["dataset_snapshot"]
        ),
    )
    .unwrap();
    invoke(&["--json", "datasets", "delete", "demo"]);
    let recovered = invoke(&train);
    assert_eq!(recovered["estimated_cost_usd"], Value::Null);
    assert_eq!(recovered["metrics"], report["metrics"]);
    for (i, row) in report["runs"].as_array().unwrap().iter().enumerate() {
        let saved = &recovered["runs"][i];
        assert_eq!(saved["run_id"], row["run_id"]);
        assert_eq!(saved["artifact_id"], row["artifact_id"]);
        assert_eq!(saved["cost_usd"], row["cost_usd"]);
    }
    let listed = invoke(&["--json", "runs", "list"]);
    assert_eq!(listed["data"].as_array().unwrap().len(), 4);
}

/// Run `grad` on a pseudo-terminal (util-linux `script`, 100x30), typing
/// `keys` after the given delays. Returns the exit code and the raw output.
fn grad_pty(
    home: &Home,
    args: &[&str],
    extra_env: &[(&str, &str)],
    keys: &[(u64, &str)],
) -> Option<(i32, String)> {
    if Command::new("script").arg("--version").output().is_err() {
        eprintln!("skipping pty check: util-linux `script` not found");
        return None;
    }
    let quoted: Vec<String> = args.iter().map(|a| format!("'{}'", a)).collect();
    let cmd = format!(
        "stty rows 30 cols 100; exec '{}' {}",
        assert_cmd::cargo::cargo_bin("grad").display(),
        quoted.join(" ")
    );
    let log = home.dir.join("pty.log");
    let mut c = Command::new("timeout");
    c.arg("120")
        .args(["script", "-qfec", &cmd])
        .arg(&log)
        .current_dir(&home.dir)
        .env("HOME", &home.dir)
        .env("XDG_CONFIG_HOME", home.dir.join("xdg"))
        .env_remove("XDG_DATA_HOME")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("TERM", "xterm-256color")
        .env_remove("GRADIATED_API_KEY")
        .env_remove("GRADIATED_BASE_URL")
        .env_remove("GRAD_NO_TUI")
        .stdin(Stdio::piped())
        .stdout(Stdio::null());
    for (k, v) in extra_env {
        c.env(k, v);
    }
    let mut child = c.spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for (delay, k) in keys {
        std::thread::sleep(Duration::from_millis(*delay));
        use std::io::Write;
        let _ = stdin.write_all(k.as_bytes());
        let _ = stdin.flush();
    }
    // Keep stdin open until grad exits: EOF would end the session early.
    let code = child.wait().unwrap().code().unwrap_or(-1);
    drop(stdin);
    let out = String::from_utf8_lossy(&std::fs::read(&log).unwrap()).into_owned();
    Some((code, out))
}

/// The part of a pty transcript printed after the TUI left the alternate screen.
fn after_tui(out: &str) -> &str {
    out.rfind("\x1b[?1049l").map_or("", |i| &out[i..])
}

#[test]
fn live_tui_follows_detaches_and_cancels_a_run() {
    let Some(stack) = start(&["--worker", "reference"]) else {
        return;
    };
    let home = Home::new("tui");
    let url = stack.url();
    let key = stack.key();
    let env = [
        ("GRADIATED_BASE_URL", url.as_str()),
        ("GRADIATED_API_KEY", key.as_str()),
    ];
    write_sft(&home.dir.join("traces.jsonl"), 200);
    ok(&grad(
        &home,
        &[
            "datasets",
            "import",
            "file",
            "./traces.jsonl",
            "--dataset",
            "support-prod",
        ],
        &env,
    ));
    let train = |name: &'static str, epochs: &'static str| {
        vec![
            "train",
            "--dataset",
            "support-prod",
            "--name",
            name,
            "--recipe",
            "sft",
            "--model",
            "test/tiny-qwen3",
            "--batch-size",
            "1",
            "--epochs",
            epochs,
            "--wait",
        ]
    };

    // Followed to the end: full screen, then the usual report on the main screen.
    let Some((code, out)) = grad_pty(&home, &train("tui-short", "1"), &env, &[]) else {
        return;
    };
    assert_eq!(code, 0, "{}", out);
    assert!(out.contains("\x1b[?1049h"), "entered the alternate screen");
    assert!(
        out.contains("\x1b[?2026h"),
        "frames use synchronized updates"
    );
    assert!(out.contains("tui-short"), "the header names the run");
    assert!(out.contains("Training"), "the phase line");
    assert!(
        !out.to_lowercase().contains("spot"),
        "interruptions are worded neutrally"
    );
    let tail = after_tui(&out);
    assert!(
        tail.contains("Trained tui-short") && tail.contains("test/tiny-qwen3"),
        "{}",
        tail
    );
    assert!(tail.contains("tui-short@"), "{}", tail);
    assert!(!tail.contains("\x1b[?1049h"), "the TUI did not come back");

    // q detaches; the run keeps going and the reattach command is printed.
    let (code, out) = grad_pty(&home, &train("tui-long", "20"), &env, &[(3000, "q")]).unwrap();
    assert_eq!(code, 130, "{}", out);
    let tail = after_tui(&out);
    assert!(tail.contains("keeps going on the server"), "{}", tail);
    let id = tail
        .split("grad runs watch ")
        .nth(1)
        .and_then(|s| s.split('`').next())
        .expect("reattach hint")
        .to_string();
    let o = grad(&home, &["--json", "runs", "get", &id], &env);
    ok(&o);
    assert_ne!(o.json()["data"]["status"], "cancelled");

    // Attached past step 1, the plain readout starts from step 1 too.
    let (_, out) = grad_pty(
        &home,
        &["--plain", "runs", "watch", &id, "--timeout", "3"],
        &env,
        &[],
    )
    .unwrap();
    assert!(
        out.contains("step     1/"),
        "step-1 data on attach: {}",
        out
    );

    // Reattach with `runs watch`, then cancel with confirmation.
    let (code, out) = grad_pty(
        &home,
        &["runs", "watch", &id],
        &env,
        &[(2000, "c"), (500, "y")],
    )
    .unwrap();
    assert_eq!(code, 7, "{}", out);
    assert!(out.contains("Cancelling"), "{}", out);
    assert!(after_tui(&out).contains("status cancelled"), "{}", out);
    // Reattached past step 1, the view replays the run from its first event
    // (r8 trial: it showed only the points since attaching).
    assert!(
        out.contains("Starting") && out.contains("Run created"),
        "the event history from the start: {}",
        out
    );

    // --plain and GRAD_NO_TUI=1 keep the line output on a terminal.
    for (flag, extra) in [("--plain", None), ("", Some(("GRAD_NO_TUI", "1")))] {
        let mut a = vec!["runs", "watch", id.as_str()];
        if !flag.is_empty() {
            a.insert(0, flag);
        }
        let mut e = env.to_vec();
        e.extend(extra);
        let (code, out) = grad_pty(&home, &a, &e, &[]).unwrap();
        assert_eq!(code, 7, "{}", out);
        assert!(
            !out.contains("\x1b[?1049h"),
            "{} must not open the TUI",
            flag
        );
    }
}

fn torch_python() -> Option<String> {
    let py = std::env::var("GRAD_TRAINER_PYTHON").ok()?;
    let ok = Command::new(&py)
        .args(["-c", "import torch, transformers, peft"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        Some(py)
    } else {
        None
    }
}

#[test]
fn live_router_quickstart_with_torch_worker() {
    if torch_python().is_none() {
        eprintln!(
            "skipping: set GRAD_TRAINER_PYTHON to a Python with torch, transformers and peft"
        );
        return;
    }
    let Some(stack) = start(&["--worker", "torch"]) else {
        return;
    };
    let home = Home::new("torch");
    let url = stack.url();
    ok(&grad(
        &home,
        &["login", "--base-url", &url, "--api-key", &stack.key()],
        &[],
    ));

    // Router traces with per-model scores.
    let mut s = String::new();
    for i in 0..60 {
        let hard = i % 2 == 0;
        let prompt = format!(
            "{} {}",
            if hard {
                "hard SQL join query"
            } else {
                "say hello"
            },
            i
        );
        s.push_str(
            &json!({"session_id": format!("s{}", i), "messages": [{"role": "user", "content": prompt}],
                    "scores": {"cheap/m": if hard { 0.0 } else { 1.0 }, "strong/m": 1.0}})
            .to_string(),
        );
        s.push('\n');
    }
    std::fs::write(home.dir.join("support_traces.jsonl"), s).unwrap();
    ok(&grad(
        &home,
        &[
            "datasets",
            "import",
            "file",
            "./support_traces.jsonl",
            "--dataset",
            "support-prod",
        ],
        &[],
    ));
    let train = |extra: &[&str]| {
        let mut a = vec![
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-router",
            "--recipe",
            "router",
            "--model",
            "test/tiny-qwen3",
            "--models",
            "cheap/m,strong/m",
            "--batch-size",
            "8",
        ];
        a.extend_from_slice(extra);
        grad(&home, &a, &[])
    };
    let o = train(&["--plan"]);
    ok(&o);
    assert!(o.stdout.contains("Plan for support-router"), "{}", o.stdout);
    let o = train(&["--wait"]);
    ok(&o);
    assert!(o.stdout.contains("Router results"), "{}", o.stdout);
    assert!(
        o.stdout.contains("grad artifacts download support-router@"),
        "{}",
        o.stdout
    );

    let o = grad(
        &home,
        &[
            "artifacts",
            "download",
            "support-router@latest",
            "--output",
            "./support-router",
        ],
        &[],
    );
    ok(&o);
    assert!(home.dir.join("support-router/router_config.json").is_file());
    assert!(home
        .dir
        .join("support-router/router_head.safetensors")
        .is_file());

    // docs: artifacts.mdx "Upload or import an artifact": the harness's tiny LoRAs.
    let lora = stack.info["tiny_lora"].as_str().unwrap();
    let o = grad(
        &home,
        &[
            "--json",
            "artifacts",
            "upload",
            lora,
            "--base",
            "test/tiny-qwen3",
            "--name",
            "uploaded-lora",
        ],
        &[],
    );
    ok(&o);
    let up: Value = serde_json::from_str(&o.stdout).unwrap();
    assert_eq!(up["data"]["provenance"]["source"], "upload");
    let uploaded = up["data"]["id"].as_str().unwrap().to_string();
    let bad = stack.info["tiny_lora_invalid"].as_str().unwrap();
    let o = grad(
        &home,
        &["artifacts", "upload", bad, "--base", "test/tiny-qwen3"],
        &[],
    );
    assert_eq!(o.code, 5, "{}", o.stderr);
    assert!(
        o.stderr
            .contains("adapter_config.json: base_model_name_or_path is 'Qwen/Qwen3-8B'"),
        "{}",
        o.stderr
    );
    std::fs::write(
        home.dir.join("prefs.jsonl"),
        (0..12)
            .map(|i| format!("{}\n", json!({"prompt": format!("Count users {i}"), "chosen": "SELECT count(*) FROM users;", "rejected": "no idea"})))
            .collect::<String>(),
    )
    .unwrap();
    ok(&grad(
        &home,
        &[
            "datasets",
            "import",
            "file",
            "./prefs.jsonl",
            "--dataset",
            "upload-prefs",
        ],
        &[],
    ));
    let o = grad(
        &home,
        &[
            "--json",
            "train",
            "--dataset",
            "upload-prefs",
            "--name",
            "dpo-from-upload",
            "--recipe",
            "dpo",
            "--model",
            &uploaded,
            "--plan",
        ],
        &[],
    );
    ok(&o);
    let plan: Value = serde_json::from_str(&o.stdout).unwrap();
    assert_eq!(
        plan["data"]["resolved_config"]["base_artifact"]["id"],
        uploaded.as_str(),
        "{}",
        o.stdout
    );

    // docs: recipes/distillation.mdx (YAML) and recipes/reward-models.mdx (flags), tiny models.
    let prompts: String = (0..12)
        .map(|i| format!("{}\n", json!({"messages": [{"role": "user", "content": format!("How do I rotate API key {i}?")}]})))
        .collect();
    std::fs::write(home.dir.join("prompts.jsonl"), prompts).unwrap();
    ok(&grad(
        &home,
        &[
            "datasets",
            "import",
            "file",
            "./prompts.jsonl",
            "--dataset",
            "support-prompts",
        ],
        &[],
    ));
    std::fs::write(
        home.dir.join("distill.yaml"),
        "dataset: support-prompts\nname: support-distilled\nrecipe: distill\nmodel: test/tiny-qwen3\nteacher: test/tiny-qwen3-teacher\nrollout: {kind: on_policy, max_new_tokens: 4}\nbatch_size: 4\n",
    )
    .unwrap();
    let o = grad(&home, &["train", "-f", "distill.yaml", "--plan"], &[]);
    ok(&o);
    assert!(
        o.stdout.contains("test/tiny-qwen3-teacher: ~"),
        "{}",
        o.stdout
    );
    ok(&grad(
        &home,
        &["train", "-f", "distill.yaml", "--wait"],
        &[],
    ));
    let pairs: String = (0..16)
        .map(|i| format!("{}\n", json!({"prompt": format!("Count users {i}"), "chosen": "SELECT count(*) FROM users;", "rejected": "no idea"})))
        .collect();
    std::fs::write(home.dir.join("pairs.jsonl"), pairs).unwrap();
    ok(&grad(
        &home,
        &[
            "datasets",
            "import",
            "file",
            "./pairs.jsonl",
            "--dataset",
            "sql-preferences",
        ],
        &[],
    ));
    let o = grad(
        &home,
        &[
            "train",
            "--dataset",
            "sql-preferences",
            "--name",
            "sql-verifier",
            "--recipe",
            "reward-model",
            "--model",
            "test/tiny-qwen3",
            "--batch-size",
            "4",
            "--wait",
        ],
        &[],
    );
    ok(&o);
    let o = grad(
        &home,
        &["--json", "artifacts", "get", "sql-verifier@latest"],
        &[],
    );
    ok(&o);
    assert_eq!(o.json()["data"]["format"], "reward_bundle");
}

#[test]
fn direct_plan_and_train_share_a_config_without_a_profile() {
    if std::env::var("GRAD_SKIP_LIVE").as_deref() == Ok("1") {
        return;
    }
    let Some(python) = torch_python() else { return };
    let home = Home::new("direct");
    write_sft(&home.dir.join("train.jsonl"), 4);
    let env = [
        ("GRAD_TRAINER_PYTHON", python.as_str()),
        ("GRAD_TRAINER_DEVICE", "cpu"),
        ("GRAD_TORCH_THREADS", "2"),
        ("HF_HUB_OFFLINE", "1"),
        ("GRADIATED_BASE_URL", "http://127.0.0.1:1"),
    ];
    let mut args = vec![
        "train",
        "--direct",
        "--device",
        "cpu",
        "--json",
        "--dataset",
        "train.jsonl",
        "--recipe",
        "sft",
        "--name",
        "demo",
        "--model",
        "test/tiny-qwen3",
        "--batch-size",
        "2",
        "--plan",
    ];
    let plan = grad(&home, &args, &env);
    ok(&plan);
    assert!(!home.dir.join(".grad/runs").exists());
    assert_eq!(plan.json()["data"]["resolved_config"]["batch_size"], 2);
    assert_eq!(plan.json()["data"]["device"]["id"], "cpu");
    args.pop();
    args.extend(["--export", "peft_dir"]);
    let run = grad(&home, &args, &env);
    ok(&run);
    let output = &run.json()["data"];
    let bundle = output["artifact"].as_str().unwrap();
    let path = home.dir.join(bundle);
    let saved: Value =
        serde_json::from_slice(&std::fs::read(path.parent().unwrap().join("plan.json")).unwrap())
            .unwrap();
    // Free RAM is sampled separately at preview and launch.
    let stable_plan = |mut value: Value| {
        value["local_plan"]
            .as_object_mut()
            .unwrap()
            .remove("available_gib")
            .unwrap();
        value
    };
    assert_eq!(stable_plan(saved), stable_plan(plan.json()["data"].take()));
    assert!(home
        .dir
        .join(output["export"].as_str().unwrap())
        .join("adapter_model.safetensors")
        .exists());
    let export = [
        "artifacts",
        "export",
        bundle,
        "--format",
        "merged_hf",
        "--output",
        "merged",
    ];
    ok(&grad(&home, &export, &env));
    assert!(home.dir.join("merged/model.safetensors").exists());
    assert_ne!(grad(&home, &export, &env).code, 0);
    assert!(path.exists());
}

#[test]
fn local_cpu_plan_uses_the_host_without_a_server_or_torch() {
    if std::env::var("GRAD_SKIP_LIVE").as_deref() == Ok("1") {
        return;
    }
    let home = Home::new("cpu-plan");
    write_sft(&home.dir.join("train.jsonl"), 4);
    let env = [
        ("GRAD_TRAINER_PYTHON", "python3"),
        ("GRAD_TRAINER_DEVICE", "cuda:999"),
    ];
    let args = [
        "train",
        "--plan",
        "--recipe",
        "sft",
        "--model",
        "test/tiny-qwen3",
        "--name",
        "demo",
        "--dataset",
        "train.jsonl",
        "--device",
        "cpu",
    ];
    let automatic = grad(&home, &args, &env);
    ok(&automatic);
    assert!(automatic.stdout.contains("cpu · "));
    let mut explicit = args.to_vec();
    explicit.extend(["--compute", "local"]);
    ok(&grad(&home, &explicit, &env));
    let remote = grad(
        &home,
        &args,
        &[("GRADIATED_BASE_URL", "http://127.0.0.1:1")],
    );
    assert_ne!(remote.code, 0);
    assert!(remote.stderr.contains("--direct"));
    let mut local = args.to_vec();
    local.push("--direct");
    let plan = grad(&home, &local, &env);
    ok(&plan);
    assert!(plan.stdout.contains("cpu · "));
    assert!(!plan.stdout.contains("GPU memory"));
    local[11] = "unknown";
    let invalid = grad(&home, &local, &env);
    assert_eq!(invalid.code, 2);
    assert!(
        invalid.stderr.contains("Invalid training device 'unknown'"),
        "{}",
        invalid.stderr
    );
}

/// Exercise both sides of the Cloud boundary against the local product fixture.
/// Only the fixture issues credentials and records deployment changes.
#[tokio::test]
async fn live_cloud_login_deployment_and_service_channels() {
    let Some(stack) = start(&["--cloud"]) else {
        return;
    };
    let api = stack.url();
    let cloud = stack.info["cloud_url"].as_str().unwrap();
    let internal = stack.info["internal_url"].as_str().unwrap();
    let ws = stack.info["workspace_id"].as_str().unwrap();
    let http = reqwest::Client::new();
    let issue = |kind: &str, scopes: &[&str]| {
        http.post(format!("{cloud}/_control/{kind}"))
            .json(&json!({"workspace_id":ws,"scopes":scopes}))
    };
    async fn request(builder: reqwest::RequestBuilder, expected: u16) -> Value {
        let response = builder.send().await.unwrap();
        let status = response.status();
        let data = response.json::<Value>().await.unwrap();
        assert_eq!(status.as_u16(), expected, "code: {}", data["code"]);
        data
    }
    let login = request(issue("console-token", &[]), 200).await;
    let token = login["token"].as_str().unwrap();
    let deploy = format!("{api}/v1/deployments");
    let identity = format!("{deploy}/identity");
    let who = request(http.get(&identity).bearer_auth(token), 200).await;
    assert_eq!(who["workspace_id"], ws);
    request(http.get(&identity).bearer_auth(stack.key()), 403).await;
    request(
        http.post(format!("{deploy}/playground-credential"))
            .bearer_auth(token),
        201,
    )
    .await;
    let model = format!("{deploy}/models/demo");
    let missing = request(http.get(&model).bearer_auth(token), 404).await;
    assert_eq!(missing["code"], "not_found");
    let publish = |body: Value| {
        http.post(format!("{model}/versions"))
            .bearer_auth(token)
            .json(&body)
    };
    request(publish(json!({"artifact":"bad","extra":true})), 422).await;
    let version = request(
        publish(json!({"artifact":"demo@latest","name":"canary"})),
        201,
    )
    .await;
    let listed = request(
        http.get(format!("{model}/versions/canary"))
            .bearer_auth(token),
        200,
    )
    .await;
    assert_eq!(listed["id"], version["id"]);
    let promoted = request(
        http.put(format!("{model}/production"))
            .bearer_auth(token)
            .json(&json!({"version_id":version["id"]})),
        200,
    )
    .await;
    assert_eq!(promoted["production_version_id"], version["id"]);

    let base = format!("{internal}/internal/v1/workspaces/{ws}");
    let retired = request(issue("service-token", &["artifacts:read"]), 200).await;
    request(
        http.get(format!("{base}/artifacts/missing"))
            .bearer_auth(retired["token"].as_str().unwrap()),
        401,
    )
    .await;

    let grant = |service: &str, scope: &str, id: &str| {
        let kind = match service {
            "service:inference" => "gradiated_artifact",
            "service:api" => "gradiated_integration",
            _ => panic!("unexpected fixture service"),
        };
        http.post(format!("{cloud}/_control/service-access-token"))
            .json(&json!({
                "workspace_id":ws, "service":service, "scopes":[scope],
                "authorization_details":[{"type":kind, "workspace_id":ws, "identifier":id}]
            }))
    };
    let unbound = request(issue("service-access-token", &["artifacts:read"]), 200).await;
    request(
        http.get(format!("{base}/artifacts/missing"))
            .bearer_auth(unbound["token"].as_str().unwrap()),
        403,
    )
    .await;
    let read = request(
        grant("service:inference", "artifacts:read", "missing@latest"),
        200,
    )
    .await;
    request(
        http.get(format!("{base}/artifacts/missing%40latest"))
            .bearer_auth(read["token"].as_str().unwrap()),
        404,
    )
    .await;
    request(
        http.get(format!("{base}/artifacts/another"))
            .bearer_auth(read["token"].as_str().unwrap()),
        403,
    )
    .await;
    let integration = format!("{base}/integrations/int_missing");
    let usage = request(
        grant("service:api", "integrations:usage", "int_missing"),
        200,
    )
    .await;
    request(
        http.get(format!("{integration}/usage"))
            .bearer_auth(usage["token"].as_str().unwrap()),
        200,
    )
    .await;
    let rotated = request(
        grant("service:api", "integrations:rotated", "int_missing"),
        200,
    )
    .await;
    let result = request(
        http.post(format!("{integration}/rotated"))
            .bearer_auth(rotated["token"].as_str().unwrap()),
        200,
    )
    .await;
    assert_eq!(result["resumed"], json!([]));
    request(
        http.post(format!("{integration}/rotated"))
            .bearer_auth(usage["token"].as_str().unwrap()),
        403,
    )
    .await;
}

/// `/v1/keys` on Cloud: a login creates, lists and revokes the member's own
/// product keys through grad-server, and the new key authenticates.
#[tokio::test]
async fn live_cloud_keys_through_a_login() {
    let Some(stack) = start(&["--cloud"]) else {
        return;
    };
    let api = stack.url();
    let cloud = stack.info["cloud_url"].as_str().unwrap();
    let ws = stack.info["workspace_id"].as_str().unwrap();
    let http = reqwest::Client::new();
    async fn request(builder: reqwest::RequestBuilder, expected: u16) -> Value {
        let response = builder.send().await.unwrap();
        let status = response.status();
        let data = response.json::<Value>().await.unwrap();
        assert_eq!(status.as_u16(), expected, "{data}");
        data
    }
    let login = |role: &'static str| {
        let req = http
            .post(format!("{cloud}/_control/console-token"))
            .json(&json!({"workspace_id":ws,"role":role}));
        async move {
            request(req, 200).await["token"]
                .as_str()
                .unwrap()
                .to_owned()
        }
    };
    let admin = login("admin").await;
    let member = login("member").await;
    let keys = format!("{api}/v1/keys");
    let create = |token: &str, body: Value| http.post(&keys).bearer_auth(token).json(&body);

    let created = request(create(&admin, json!({"name":"agent"})), 201).await;
    let key = &created["key"];
    let id = key["id"].as_str().unwrap();
    assert_eq!(
        key["scopes"],
        json!([]),
        "Cloud keys have the creator's role"
    );
    assert_eq!(key["prefix"], "grad_");
    assert_eq!(key["expires_at"], Value::Null);
    let secret = created["secret"].as_str().unwrap();
    assert!(secret.starts_with("grad_"));
    // The new key works on grad-server, with the admin's role.
    let who = request(
        http.get(format!("{api}/v1/whoami")).bearer_auth(secret),
        200,
    )
    .await;
    assert_eq!(who["workspace_id"], ws);
    request(http.get(format!("{api}/v1/runs")).bearer_auth(secret), 200).await;
    // ...but a key cannot manage keys on Cloud.
    let refused = request(create(secret, json!({"name":"nested"})), 403).await;
    assert_eq!(refused["code"], "keys_need_login");
    request(http.get(&keys).bearer_auth(stack.key()), 403).await;
    // An MCP agent's token works on grad-server but cannot mint a full-role key.
    let mcp = request(
        http.post(format!("{cloud}/_control/console-token"))
            .json(&json!({"workspace_id":ws,"role":"admin","mcp":true})),
        200,
    )
    .await["token"]
        .as_str()
        .unwrap()
        .to_owned();
    request(http.get(format!("{api}/v1/runs")).bearer_auth(&mcp), 200).await;
    for refused in [
        request(create(&mcp, json!({"name":"agent-made"})), 403).await,
        request(http.get(&keys).bearer_auth(&mcp), 403).await,
    ] {
        assert_eq!(refused["code"], "keys_need_login");
    }

    // A create retried with the same Idempotency-Key makes no second key.
    let retried =
        |key: &str| create(&admin, json!({"name":"retried"})).header("idempotency-key", key);
    let first = request(retried("retry-1"), 201).await;
    let replay = request(retried("retry-1"), 409).await;
    assert_eq!(replay["code"], "idempotency_replay_unavailable");
    let first = first["key"]["id"].as_str().unwrap();
    assert!(
        replay["detail"].as_str().unwrap().contains(first),
        "{replay}"
    );

    let listed = request(http.get(&keys).bearer_auth(&admin), 200).await;
    assert_eq!(listed["data"][1], *key, "newest first, after `retried`");
    assert!(!listed.to_string().contains(secret));
    let got = request(http.get(format!("{keys}/{id}")).bearer_auth(&admin), 200).await;
    assert_eq!(got, *key);

    // Expiry, refused scopes and bad ids.
    let expiring = request(
        create(
            &admin,
            json!({"name":"short","expires_at":"2099-01-01T00:00:00Z"}),
        ),
        201,
    )
    .await;
    assert_eq!(expiring["key"]["expires_at"], "2099-01-01T00:00:00Z");
    for body in [
        json!({"name":"scoped","scopes":["runs:read"]}),
        json!({"name":"past","expires_at":"2020-01-01T00:00:00Z"}),
        json!({"name":"Not A Slug"}),
    ] {
        request(create(&admin, body), 422).await;
    }
    for path in ["not-a-uuid", "0195f000-0000-7000-8000-0000000000ff"] {
        for req in [
            http.delete(format!("{keys}/{path}")),
            http.get(format!("{keys}/{path}")),
        ] {
            let missing = request(req.bearer_auth(&admin), 404).await;
            assert_eq!(missing["code"], "key_not_found");
        }
    }
    // Three keys now span two product pages (the fake pages by two).
    let listed = request(http.get(&keys).bearer_auth(&admin), 200).await;
    assert_eq!(listed["data"].as_array().unwrap().len(), 3, "{listed}");
    assert_eq!(listed["data"][2], *key);

    // A member makes and revokes their own key, never the admin's.
    let mine = request(create(&member, json!({"name":"mine"})), 201).await;
    let mine = mine["key"]["id"].as_str().unwrap();
    let foreign = request(
        http.delete(format!("{keys}/{id}")).bearer_auth(&member),
        403,
    )
    .await;
    assert!(foreign["detail"].as_str().unwrap().contains("someone else"));
    let revoked = request(
        http.delete(format!("{keys}/{mine}")).bearer_auth(&member),
        200,
    )
    .await;
    assert!(revoked["revoked_at"].is_string());
    request(http.delete(format!("{keys}/{id}")).bearer_auth(&admin), 200).await;

    // A product API outage is a 503, not a silent failure.
    request(
        http.post(format!("{cloud}/_control/keys-down"))
            .json(&json!({"down":true})),
        200,
    )
    .await;
    request(http.get(&keys).bearer_auth(&admin), 503).await;
}

// Exercise the actual CLI, SDK, HTTP server and object store. The tiny trainer
// stand-in avoids downloading weights in the Rust coverage job. Real optimizer
// recovery and adapter validation run in tests/native/device_runs.py.
#[cfg(unix)]
#[test]
fn live_device_training_and_private_dispatch() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let Some(stack) = start(&["--auth", "api_key", "--worker", "none"]) else {
        return;
    };
    let home = Home::new("device");
    let other = Home::new("observer");
    let runtime = home.dir.join("runtime");
    fs::write(
        &runtime,
        r#"#!/usr/bin/env python3
import hashlib, io, json, os, pathlib, sys, tarfile
request = json.load(sys.stdin)
if request['action'] == 'local_worker':
    assert request['key'].startswith('gradwr_')
    assert os.environ['GRAD_WORKER_KINDS'] == 'train'
    assert pathlib.Path(os.environ['XDG_DATA_HOME']) == pathlib.Path.home() / 'custom-data'
    assert 'PERSONAL_TOKEN' not in os.environ
    assert 'HF_TOKEN' not in os.environ
    assert os.environ["HF_ENDPOINT"] == "https://mirror.invalid"
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert os.environ["HF_HOME"] == "/lab/hf"
    assert os.environ["HF_HUB_CACHE"] == "/lab/models"
    mirror = os.environ["GRAD_MODELS_MIRROR"]
    assert mirror in ("/lab/mirror", "s3://fixture/models", "s3://fixture/opt-in")
    assert os.environ["GRAD_MIRROR_CACHE_ONLY"] == ("0" if mirror == "s3://fixture/opt-in" else "1")
    assert "AWS_SECRET_ACCESS_KEY" not in os.environ
    assert os.environ["http_proxy"] == "http://proxy.invalid"
    assert not any(key.startswith('UV_') for key in os.environ)
    if pathlib.Path("claim").exists():
        import urllib.request
        body = {"worker_id": os.environ["GRAD_WORKER_ID"], "kinds": ["train"], "lease_seconds": 120}
        claim = urllib.request.Request(request["url"] + "/v1/workers/trainer-jobs/claim",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
            "Authorization": "Bearer " + request["key"]})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(claim, timeout=10) as response:
            assert json.load(response)["job"]
    sys.exit(0)
out = pathlib.Path('.grad/runs') / request['run_id']
out.mkdir(parents=True)
(out / 'records.sha256').write_text('b'*64)
(out / 'metrics.jsonl').write_text('{"step":1,"loss":0.5,"tokens":13}\n')
(out / 'plan.json').write_text(json.dumps(request['resolved']))
archive = io.BytesIO()
files = {'state': b'checkpoint payload', 'records.sha256': (out / 'records.sha256').read_bytes()}
manifest = {'schema':'grad.artifact/1','steps_completed':1,
            'files':{name:hashlib.sha256(data).hexdigest() for name,data in files.items()}}
with tarfile.open(fileobj=archive, mode='w:gz') as tar:
    for name, data in [('manifest.json',json.dumps(manifest).encode()), *files.items()]:
        entry = tarfile.TarInfo(name)
        entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))
payload = archive.getvalue()
sha = hashlib.sha256(payload).hexdigest()
for step in (1, 2):
    (pathlib.Path(request['checkpoint_outbox']) / f'{step}-{sha}.recovery').write_bytes(payload)
# Another writer generation for step 2 has different gzip bytes.
second = payload + bytes(8)
digest = hashlib.sha256(second).hexdigest()
(pathlib.Path(request['checkpoint_outbox']) / f'2-{digest}.recovery').write_bytes(second)
(out / 'artifact.grad.tar.gz').write_bytes(payload)
print(json.dumps({"steps_completed": manifest["steps_completed"]}))
"#,
    )
    .unwrap();
    fs::set_permissions(&runtime, fs::Permissions::from_mode(0o700)).unwrap();
    let run = |who: &Home, args: &[&str]| {
        let data = who.dir.join(if who.dir == other.dir {
            "custom-data"
        } else {
            ".local/share"
        });
        let o = grad(
            who,
            &[&["--json"][..], args].concat(),
            &[
                ("GRAD_TRAINER_PYTHON", runtime.to_str().unwrap()),
                ("XDG_DATA_HOME", data.to_str().unwrap()),
                ("PERSONAL_TOKEN", "must-stay-with-cli"),
                ("HF_TOKEN", "must-stay-with-cli"),
                ("HF_ENDPOINT", "https://mirror.invalid"),
                ("HF_HUB_DISABLE_IMPLICIT_TOKEN", ""),
                ("HF_HOME", "/lab/hf"),
                ("HF_HUB_CACHE", "/lab/models"),
                ("GRAD_MODELS_MIRROR", "/lab/mirror"),
                ("GRAD_MIRROR_CACHE_ONLY", ""),
                ("AWS_SECRET_ACCESS_KEY", "fixture"),
                ("http_proxy", "http://proxy.invalid"),
                ("no_proxy", "127.0.0.1,localhost"),
                ("UV_DEFAULT_INDEX", "https://mirror.invalid/simple"),
            ],
        );
        ok(&o);
        o.json()["data"].clone()
    };
    for who in [&home, &other] {
        ok(&grad(
            who,
            &[
                "login",
                "--base-url",
                &stack.url(),
                "--api-key",
                &stack.key(),
            ],
            &[],
        ));
    }
    write_sft(&home.dir.join("flowers.jsonl"), 14);
    let train = |target: &str, flags: &[&str]| {
        run(
            &home,
            &[
                &[
                    "train",
                    "--compute",
                    target,
                    "--name",
                    "flowers",
                    "--recipe",
                    "sft",
                    "--batch-size",
                    "4",
                    "--epochs",
                    "1",
                    "--model",
                    "qwen/qwen3.5-0.8b",
                    "--dataset",
                    "flowers.jsonl",
                ][..],
                flags,
            ]
            .concat(),
        )
    };
    let local = train("local", &[]);
    assert_eq!(local["sharing"]["delivered"], true, "{local}");
    assert_eq!(local["sharing"]["checkpoint_step"], 2);
    let id = local["run_id"].as_str().unwrap();
    let state = run(&other, &["runs", "get", id]);
    assert_eq!(state["status"], "completed");
    assert_eq!(state["compute"], "local");
    let checkpoints = run(&other, &["runs", "checkpoints", id]);
    let entries = checkpoints["data"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    for entry in entries {
        assert_eq!(entry["expires_at"].is_null(), entry["step"] == 2, "{entry}");
    }
    let checkpoint = checkpoints["data"][0]["id"].as_str().unwrap();
    let restore = ["checkpoints", "restore", checkpoint, "--output", "resume"];
    assert_eq!(run(&other, &restore)["requires_dataset"], true);
    assert_eq!(
        fs::read(other.dir.join("resume/state")).unwrap(),
        b"checkpoint payload"
    );
    assert_ne!(grad(&other, &restore, &[]).code, 0);

    // Prior standalone results are opt-in, with a private preview and a
    // stable run identity even after the delivery journal was removed.
    let prior = format!(".grad/runs/run_{}", "1".repeat(32));
    fs::rename(home.dir.join(".grad/runs").join(id), home.dir.join(&prior)).unwrap();
    let preview = run(&home, &["runs", "import", &prior]);
    assert_eq!(preview["submitted"], false);
    assert!(!preview.to_string().contains("password"));
    assert_eq!(
        run(&other, &["runs", "list"])["data"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let import = ["runs", "import", &prior, "--yes"];
    let wrong = [
        "runs",
        "import",
        &prior,
        "--yes",
        "--project",
        "nonexistent",
    ];
    assert_ne!(grad(&home, &wrong, &[]).code, 0);
    let journal = home
        .dir
        .join(".local/share/gradiated/local/device-reports")
        .join(preview["run_id"].as_str().unwrap());
    let state = journal.join("state.json");
    // Fail while reading the first batch to capture the real pre-ACK
    // journal after correcting a project rejected by the server.
    let metrics = home.dir.join(&prior).join("metrics.jsonl");
    let original = fs::read(&metrics).unwrap();
    fs::write(&metrics, [0xff, b'\n']).unwrap();
    assert_ne!(grad(&home, &import, &[]).code, 0);
    fs::write(&metrics, original).unwrap();
    let pending = fs::read(&state).unwrap();
    let sent = run(&home, &import);

    // Restore that exact journal as though the server's reply was lost.
    // Even a conflicting retry must still leave sync able to recover.
    fs::create_dir_all(&journal).unwrap();
    fs::set_permissions(&journal, fs::Permissions::from_mode(0o700)).unwrap();
    fs::File::create(journal.join("delivery.lock")).unwrap();
    fs::write(&state, b"{").unwrap();
    let corrupt = grad(&home, &["--json", "runs", "sync"], &[]);
    assert_ne!(corrupt.code, 0);
    assert!(corrupt.stderr.contains("invalid_delivery"));
    assert_eq!(fs::read(&state).unwrap(), b"{");
    fs::write(&state, pending).unwrap();
    let rejected = grad(&home, &wrong, &[]);
    assert_eq!(rejected.code, 5, "{}", rejected.stderr);
    assert_eq!(run(&home, &["runs", "sync"])["delivered"], 1);
    assert_eq!(sent["run_id"], preview["run_id"]);
    assert!(sent["model_import_id"].is_string());
    assert_eq!(
        run(
            &other,
            &[
                "runs",
                "import",
                home.dir.join(&prior).to_str().unwrap(),
                "--yes"
            ]
        )["model_import_id"],
        sent["model_import_id"]
    );
    assert_eq!(run(&home, &import)["run_id"], sent["run_id"]);
    assert_eq!(run(&home, &["runs", "sync"])["delivered"], 0);

    let start = ["worker", "start", "--name", "lab", "--device", "cpu"];
    // Intel Macs support the custom trainer below, but have no managed training lock.
    #[cfg(any(not(target_os = "macos"), target_arch = "aarch64"))]
    {
        fs::copy(&runtime, other.dir.join("runtime")).unwrap();
        let uv = other.dir.join("uv");
        fs::write(
            &uv,
            r#"#!/usr/bin/env python3
import os, pathlib, sys
assert 'PERSONAL_TOKEN' not in os.environ
assert 'GRAD_WORKER_ID' not in os.environ
assert os.environ["UV_PYTHON_INSTALL_MIRROR"] == "https://mirror.invalid/python"
assert os.environ["UV_PYTHON_DOWNLOADS"] == "never"
assert os.environ["UV_PYTHON_PREFERENCE"] == "only-system"
assert os.environ["UV_DEFAULT_INDEX"] == "corp=https://mirror.invalid/simple"
assert os.environ["UV_INDEX_CORP_USERNAME"] == "fixture"
assert os.environ["UV_INDEX_CORP_PASSWORD"] == "fixture"
assert os.environ["UV_KEYRING_PROVIDER"] == "subprocess"
assert os.environ["UV_INDEX_LAB_GPU_USERNAME"] == "fixture"
assert os.environ["UV_INDEX_LAB_GPU_PASSWORD"] == "fixture"
assert "UV_INDEX_OTHER_PASSWORD" not in os.environ
if sys.argv[1] == "run":
    print(sys.executable)
elif sys.argv[1] == "venv":
    bin_dir = pathlib.Path(sys.argv[-1]) / "bin"
    assert bin_dir.is_relative_to(pathlib.Path("worker-envs").absolute())
    assert not bin_dir.is_relative_to(pathlib.Path(os.environ["UV_CACHE_DIR"]).absolute())
    bin_dir.mkdir(parents=True)
    if pathlib.Path("partial").exists():
        sys.exit("interrupted before creating Python")
    (bin_dir.parent / "pyvenv.cfg").touch()
    (bin_dir / "python").symlink_to(pathlib.Path(__file__).with_name("runtime"))
else:
    assert sys.argv[1:3] == ["pip", "install"] and sys.argv[-2] == "-r"
    assert "--require-hashes" in sys.argv
    if os.environ.get("UV_NO_INDEX") == "1":
        sys.exit("installer-private-diagnostic: No space left on device")
    if os.environ.get("UV_OFFLINE") == "1":
        import signal, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        pathlib.Path("installing").write_text(str(os.getpid()))
        time.sleep(15)
        sys.exit("installer outlived cancellation")
    # The successful retry starts with nohup's ignored disposition.
    import signal
    assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
"#,
        )
        .unwrap();
        fs::set_permissions(&uv, fs::Permissions::from_mode(0o700)).unwrap();
        let path = std::env::join_paths(
            std::iter::once(other.dir.clone())
                .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
        )
        .unwrap();
        let mut managed = grad_command(&other, &start);
        managed.arg("--json");
        managed
            .env_remove("GRAD_TRAINER_PYTHON")
            .env("XDG_DATA_HOME", other.dir.join("custom-data"))
            .env("PATH", path)
            .env("PERSONAL_TOKEN", "must-stay-with-cli")
            .env("HF_TOKEN", "must-stay-with-cli")
            .env("HF_ENDPOINT", "https://mirror.invalid")
            .env_remove("HF_HUB_DISABLE_IMPLICIT_TOKEN")
            .env("HF_HOME", "/lab/hf")
            .env("HF_HUB_CACHE", "/lab/models")
            .env("GRAD_MODELS_MIRROR", "s3://fixture/models")
            .env_remove("GRAD_MIRROR_CACHE_ONLY")
            .env("AWS_SECRET_ACCESS_KEY", "fixture")
            .env("http_proxy", "http://proxy.invalid")
            .env("no_proxy", "127.0.0.1,localhost")
            .env("UV_PYTHON_INSTALL_MIRROR", "https://mirror.invalid/python")
            .env("UV_PYTHON_DOWNLOADS", "never")
            .env("UV_PYTHON_PREFERENCE", "only-system")
            .env("UV_CACHE_DIR", "wheel-cache")
            .env("GRAD_WORKER_ENV_DIR", "worker-envs")
            .env("UV_INDEX", "lab-gpu=https://lab.invalid/simple")
            .env("UV_INDEX_LAB_GPU_USERNAME", "fixture")
            .env("UV_INDEX_LAB_GPU_PASSWORD", "fixture")
            .env("UV_INDEX_OTHER_PASSWORD", "unrelated")
            .env("UV_DEFAULT_INDEX", "corp=https://mirror.invalid/simple")
            .env("UV_INDEX_CORP_USERNAME", "fixture")
            .env("UV_INDEX_CORP_PASSWORD", "fixture")
            .env("UV_KEYRING_PROVIDER", "subprocess");
        // An interrupted venv creation leaves a nonempty directory that uv
        // refuses to overwrite. The next attempt must reach package install.
        fs::write(other.dir.join("partial"), "").unwrap();
        let partial = managed.output().unwrap();
        fs::remove_file(other.dir.join("partial")).unwrap();
        assert!(!partial.status.success());
        assert!(String::from_utf8_lossy(&partial.stderr).contains("create the Python environment"));
        let failed = managed.env("UV_NO_INDEX", "1").output().unwrap();
        assert!(!failed.status.success());
        let error = String::from_utf8_lossy(&failed.stderr);
        assert!(error.contains("install training packages"), "{error}");
        assert!(error.contains("Free disk space"), "{error}");
        assert!(!error.contains("installer-private-diagnostic"));
        assert_eq!(run(&home, &["worker", "list"])["data"], json!([]));
        use rustix::process::{kill_process, test_kill_process, Pid, Signal};
        use std::os::unix::process::CommandExt;
        // SAFETY: signal is async-signal-safe and only changes the child.
        unsafe {
            managed.pre_exec(|| {
                libc::signal(libc::SIGHUP, libc::SIG_DFL);
                Ok(())
            });
        }
        let marker = other.dir.join("installing");
        for (signal, exit, code) in [
            (Signal::TERM, 143, "terminated"),
            (Signal::HUP, 129, "terminated"),
            (Signal::INT, 130, "interrupted"),
        ] {
            let mut installing = managed
                .env_remove("UV_NO_INDEX")
                .env("UV_OFFLINE", "1")
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(8);
            let installer = loop {
                if let Some(pid) = fs::read_to_string(&marker)
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .and_then(Pid::from_raw)
                {
                    break pid;
                }
                assert!(
                    installing.try_wait().unwrap().is_none()
                        && std::time::Instant::now() < deadline
                );
                std::thread::sleep(Duration::from_millis(20));
            };
            let sent = std::time::Instant::now();
            kill_process(Pid::from_child(&installing), signal).unwrap();
            let stopped = installing.wait_with_output().unwrap();
            assert_eq!(stopped.status.code(), Some(exit));
            let report: Value = serde_json::from_slice(&stopped.stderr).unwrap();
            assert_eq!(report["error"]["code"], code);
            assert_eq!(report["error"]["exit_code"], exit);
            fs::remove_file(&marker).unwrap();
            assert!(sent.elapsed() < Duration::from_secs(5));
            assert_eq!(test_kill_process(installer), Err(rustix::io::Errno::SRCH));
            assert_eq!(run(&home, &["worker", "list"])["data"], json!([]));
        }
        // SAFETY: same as above, this time simulating nohup.
        unsafe {
            managed.pre_exec(|| {
                libc::signal(libc::SIGHUP, libc::SIG_IGN);
                Ok(())
            });
        }
        let retry = managed.env_remove("UV_OFFLINE").output().unwrap();
        assert!(
            retry.status.success(),
            "{}",
            String::from_utf8_lossy(&retry.stderr)
        );
        let opt_in = managed
            .env("GRAD_MODELS_MIRROR", "s3://fixture/opt-in")
            .env("GRAD_MIRROR_CACHE_ONLY", "0")
            .output()
            .unwrap();
        assert!(
            opt_in.status.success(),
            "{}",
            String::from_utf8_lossy(&opt_in.stderr)
        );
    }
    let worker = run(&other, &start);
    assert_eq!(worker["name"], "lab");
    // A name owned by a different machine fails before even resolving uv.
    let conflict = grad_command(&home, &start)
        .env_remove("GRAD_TRAINER_PYTHON")
        .env("PATH", &other.dir)
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    let reason = String::from_utf8_lossy(&conflict.stderr);
    assert!(reason.contains("registered on another machine"), "{reason}");
    assert!(!reason.contains("Preparing the training environment"));
    assert_eq!(run(&other, &start)["id"], worker["id"]);
    assert_eq!(
        run(&home, &["worker", "list"])["data"][0]["id"],
        worker["id"]
    );
    assert_eq!(run(&home, &["compute", "list"])[1]["name"], "lab");
    assert_eq!(train("lab", &["--plan"])["input"]["uploaded"], false);
    let submit = ["--idempotency-key", "dispatch-live-device"];
    let job = train("lab", &submit);
    assert_eq!(train("lab", &submit)["id"], job["id"]);
    let job_id = job["id"].as_str().unwrap();
    let state = run(&home, &["runs", "get", job_id]);
    assert_eq!(state["status"], "queued");
    assert_eq!(state["compute"], "lab");
    // The fixture claims without completing. Observe the lease from both
    // CLI views before draining, independent of how fast a tiny model trains.
    fs::write(other.dir.join("claim"), "").unwrap();
    run(&other, &start);
    assert_eq!(run(&home, &["compute", "list"])[1]["active_run_id"], job_id);
    assert_eq!(
        run(&home, &["worker", "list"])["data"][0]["active_run_id"],
        job_id
    );
    assert_eq!(run(&other, &["worker", "drain", "lab"])["draining"], "lab");
    assert_eq!(
        run(&home, &["worker", "revoke", "lab"])["revoked"],
        worker["id"]
    );
    assert_eq!(run(&home, &["runs", "get", job_id])["status"], "cancelled");
    assert_eq!(run(&home, &["worker", "list"])["data"], json!([]));
}
