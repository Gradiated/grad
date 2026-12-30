#![recursion_limit = "512"]
//! CLI integration tests: run the built `grad` binary against an in-process mock server.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use assert_cmd::Command;
use mock::{MockServer, Recorded, Reply};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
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
            "grad-cli-{}-{}-{}",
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

    fn config_path(&self) -> PathBuf {
        self.dir.join("xdg").join("gradiated").join("config.json")
    }

    /// `grad` with an isolated HOME/XDG and the env pointing at `url`.
    fn grad(&self, url: Option<&str>) -> Command {
        let mut c = Command::cargo_bin("grad").unwrap();
        c.current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env("XDG_DATA_HOME", self.dir.join("data"))
            .env("GRAD_RETRY_BASE_MS", "1")
            .env("GRAD_TELEMETRY_DISABLED", "1")
            .env_remove("GRADIATED_PROFILE")
            .env_remove("GRAD_PROJECT")
            .env_remove("GRADIATED_API_KEY")
            .env_remove("GRADIATED_BASE_URL")
            .env_remove("GRAD_PORT")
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

struct Ran {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Ran {
    fn json(&self) -> Value {
        serde_json::from_str(&self.stdout)
            .unwrap_or_else(|e| panic!("stdout is not JSON ({}): {}", e, self.stdout))
    }
    fn err_json(&self) -> Value {
        serde_json::from_str(&self.stderr)
            .unwrap_or_else(|e| panic!("stderr is not JSON ({}): {}", e, self.stderr))
    }
}

fn run(mut c: Command, args: &[&str]) -> Ran {
    let out = c.args(args).output().unwrap();
    Ran {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_stdin(mut c: Command, args: &[&str], stdin: &str) -> Ran {
    let out = c
        .args(args)
        .write_stdin(stdin.to_string())
        .output()
        .unwrap();
    Ran {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn expect(r: &Ran, code: i32) {
    assert_eq!(
        r.code, code,
        "exit code\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
}

/// Replace values that vary between runs (ports, temp paths) before snapshotting.
fn normalize(v: &Value, url: &str, dir: &Path) -> Value {
    match v {
        Value::String(s) => Value::String(
            s.replace(url, "<URL>")
                .replace(&dir.display().to_string(), "<DIR>"),
        ),
        Value::Array(a) => Value::Array(a.iter().map(|x| normalize(x, url, dir)).collect()),
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| (k.clone(), normalize(x, url, dir)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn snapshot(name: &str, v: &Value) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("snapshots")
        .join(format!("{}.json", name));
    let rendered = serde_json::to_string_pretty(v).unwrap() + "\n";
    if std::env::var_os("UPDATE_SNAPSHOTS").is_some() || !path.exists() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &rendered).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        rendered, expected,
        "snapshot {} differs (UPDATE_SNAPSHOTS=1 to accept)",
        name
    );
}

fn run_obj(id: &str, name: &str, status: &str) -> Value {
    json!({
        "id": id, "workspace_id": "ws", "name": name, "dataset_name": "support-prod", "dataset_version": 3,
        "recipe_kind": "router", "status": status, "current_step": 2, "total_steps": 2, "attempt": 1, "max_attempts": 3,
        "tokens_processed": 1100000, "cost_usd": 0.12, "max_cost_usd": if status == "stopped_budget" { json!(0.1) } else { Value::Null },
        "created_at": "2026-11-26T10:00:00.000Z", "updated_at": "2026-11-26T10:00:42.000Z",
        "finished_at": if status == "running" || status == "queued" { Value::Null } else { json!("2026-11-26T10:00:42.000Z") },
        "artifact_id": if status == "completed" { json!("art_1") } else { Value::Null },
        "error": if status == "failed" { json!("worker crashed: CUDA OOM") } else { Value::Null },
        "eval_report": if status == "completed" { json!({"fallback_quality": 0.912, "routed_quality": 0.906, "offload_rate": 0.641, "warnings": ["small eval split"]}) } else { Value::Null },
        "resolved_config": {
            "rule_version": "auto@2", "dataset": "support-prod", "dataset_version": 3, "name": name, "recipe_kind": "router",
            "model": "qwen/qwen3-0.6b", "adapter": {"kind": "lora", "rank": 32}, "lr": 0.0005, "lr_source": "auto",
            "batch_size": 128, "epochs": 1, "schedule": "cosine", "warmup": 0.03, "train_on": "last", "thinking": "auto",
            "preserve_thinking": false, "reduction": "per_example", "select": "best", "checkpoint_every_steps": 50,
            "checkpoint_ttl_days": 30,
            "split": {"strategy": "by_session", "eval_fraction": 0.15, "seed": 42, "train_records": 4097, "eval_records": 723},
            "recipe_params": {"models": ["qwen/qwen3-8b", "qwen/qwen3-32b"]}
        }
    })
}

fn plan_obj() -> Value {
    json!({
        "resolved_config": run_obj("x", "support-router", "queued")["resolved_config"].clone(),
        "dataset_version": 3, "usable_records": 4820, "total_records": 4820, "estimated_steps": 33,
        "estimated_tokens": 1100000, "estimated_cost_usd": 0.165, "estimated_duration_s": 140,
        "min_gpu_memory_gb": 24, "price_per_million_tokens": 0.15,
        "cost_breakdown": {"train_usd": 0.15, "teacher_usd": 0, "eval_usd": 0.02},
        "trained_token_fraction": 0.62, "warnings": ["3 records have no scores"]
    })
}

fn artifact_obj() -> Value {
    json!({"id": "art_1", "name": "support-router", "version": "2026-11-26-1", "format": "router_bundle",
           "base_model": "qwen/qwen3-0.6b", "recipe_kind": "router", "sha256": "ab".repeat(32), "size_bytes": 2048,
           "manifest": {}, "created_at": "2026-11-26T10:00:42.000Z"})
}

fn sse_body(events: &[(&str, Option<u64>, Value)]) -> Vec<u8> {
    let mut s = String::new();
    for (e, id, d) in events {
        s.push_str(&format!("event: {}\n", e));
        if let Some(id) = id {
            s.push_str(&format!("id: {}\n", id));
        }
        s.push_str(&format!("data: {}\n\n", d));
    }
    s.into_bytes()
}

/// One RunEvent of run `run` (seq, type, extra fields).
fn ev(run: &str, seq: u64, ty: &str, extra: Value) -> Value {
    let mut v = json!({"type": ty, "run_id": run, "seq": seq, "attempt": 1, "timestamp": "2026-11-26T10:00:00.000Z"});
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    v
}

fn metric_ev(run: &str, seq: u64, step: u64) -> (&'static str, Option<u64>, Value) {
    (
        "metric",
        Some(seq),
        ev(
            run,
            seq,
            "metric",
            json!({"step": step, "metric": metric(step)}),
        ),
    )
}

fn completed_ev(run: &str, seq: u64, final_run: Value) -> (&'static str, Option<u64>, Value) {
    let status = final_run["status"].clone();
    (
        "completed",
        None,
        ev(
            run,
            seq,
            "completed",
            json!({"status": status, "run": final_run}),
        ),
    )
}

fn metric(seq: u64) -> Value {
    json!({"seq": seq, "attempt": 1, "step": seq, "loss": 0.5, "eval_loss": if seq == 2 { json!(0.4) } else { Value::Null },
           "lr": 0.0005, "tokens": seq * 550000, "cost_usd": 0.06 * seq as f64, "timestamp": "2026-11-26T10:00:10Z"})
}

/// A server implementing the happy path of most endpoints.
fn api() -> MockServer {
    MockServer::start(handler)
}

fn handler(r: &Recorded) -> Reply {
    let sse = r.header("accept") == Some("text/event-stream");
    match (r.method.as_str(), r.path()) {
        ("GET", "/health/ready") => Reply::json(200, json!({"status": "ready"})),
        ("GET", "/v1/base-models") => Reply::json(
            200,
            json!({"data": [
                {"id": "qwen/qwen3-0.6b", "family": "llm", "modalities": ["text"], "adapters": ["lora"], "recipes": ["router", "sft"], "max_context_tokens": 32768, "price_per_million_tokens_usd": 0.15},
                {"id": "baai/bge-small-en-v1.5", "family": "encoder", "modalities": ["text"], "adapters": ["encoder_full"], "recipes": ["embedding"], "max_context_tokens": 512, "price_per_million_tokens_usd": 0.08}
            ]}),
        ),
        ("GET", "/v1/datasets") => Reply::json(
            200,
            json!({"data": [{"name": "support-prod", "version": 3, "ready_version": 3, "record_count": 4820, "updated_at": "2026-11-26T09:00:00Z"}], "next_cursor": null}),
        ),
        ("GET", "/v1/datasets/support-prod") => Reply::json(
            200,
            json!({"name": "support-prod", "version": 3, "ready_version": 3, "record_count": 4820}),
        ),
        ("POST", "/v1/datasets") => Reply::json(
            201,
            json!({"name": r.json()["name"], "version": 0, "ready_version": 0, "record_count": 0}),
        ),
        ("POST", p) if p.ends_with("/records") => {
            let n = r.json()["records"].as_array().map(|a| a.len()).unwrap_or(0);
            Reply::json(
                200,
                json!({"name": "support-sft", "version": 1, "ready_version": 1, "record_count": n}),
            )
        }
        ("GET", "/v1/datasets/support-prod/records") => Reply::json(
            200,
            json!({"dataset": "support-prod", "version": 3, "total": 1, "data": [{"id": "rec_1", "messages": []}], "next_cursor": null}),
        ),
        ("POST", "/v1/datasets/support-sft/render") => Reply::json(
            200,
            json!({"dataset": "support-sft", "model": "qwen/qwen3-8b", "template_revision": "qwen3@3", "token_counts": "estimated",
            "examples": [{"record_id": "r1", "total_tokens": 10, "trained_tokens": 4, "trained_fraction": 0.4, "spans": [{"text": "<|im_start|>user\nhi", "trained": false, "tokens": 6}, {"text": "hello", "trained": true, "tokens": 4}]}]}),
        ),
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({"upload_id": "up_1", "method": "PUT", "url": "/blobs/uploads/up_1?exp=1&sig=s", "headers": {}, "expires_at": "x"}),
        ),
        ("PUT", "/blobs/uploads/up_1") => Reply::json(200, json!({"upload_id": "up_1"})),
        ("POST", p) if p.ends_with("/imports") => Reply::json(
            202,
            json!({"id": "imp_1", "dataset": p.split('/').nth(3).unwrap(), "status": "queued", "connector": r.json()["connector"].as_str().unwrap_or("auto")}),
        ),
        ("GET", "/v1/imports/imp_1") => Reply::json(
            200,
            json!({"id": "imp_1", "dataset": "support-prod", "status": "completed", "connector": "openai_chat", "imported_count": 4820, "dropped_count": 2, "detected_scores": ["csat"], "drop_reasons": ["line 7: invalid JSON", "line 9: no messages"], "dataset_version": 3}),
        ),
        ("GET", "/v1/imports") => Reply::json(
            200,
            json!({"data": [{"id": "imp_1", "dataset": "support-prod", "status": "completed", "imported_count": 4820}]}),
        ),
        ("POST", "/v1/runs/plan") => Reply::json(200, plan_obj()),
        ("POST", "/v1/runs") => Reply::json(
            202,
            run_obj("run_1", r.json()["name"].as_str().unwrap_or("x"), "queued"),
        ),
        ("GET", "/v1/runs") => Reply::json(
            200,
            json!({"data": [run_obj("run_1", "support-router", "completed")], "next_cursor": null}),
        ),
        ("GET", "/v1/runs/run_1/events") if !sse => Reply::json(
            200,
            json!({"run_id": "run_1", "status": "completed", "next_cursor": null, "tail_cursor": "c", "data": [
                ev("run_1", 1, "phase", json!({"phase": "queued", "step": 0, "workers_online": 2, "autoscaling": false, "gpu": null})),
                ev("run_1", 2, "phase", json!({"phase": "starting", "step": 0, "gpu": {"name": "NVIDIA L4", "memory_gb": 22.5}})),
                ev("run_1", 3, "phase", json!({"phase": "training", "step": 0})),
                ev("run_1", 4, "metric", json!({"step": 2, "metric": metric(2)})),
                ev("run_1", 5, "checkpoint", json!({"step": 2, "checkpoint_id": "ckpt_2", "eval_score": 0.4, "format": "peft_lora"})),
                ev("run_1", 6, "log", json!({"step": 2, "message": "uploaded"})),
                ev("run_1", 7, "future", json!({})),
                ev("run_1", 7, "completed", json!({"status": "completed", "run": run_obj("run_1", "support-router", "completed")})),
            ]}),
        ),
        ("GET", "/v1/runs/run_1/events") => Reply::Stream {
            status: 200,
            headers: vec![("content-type".into(), "text/event-stream".into())],
            chunks: vec![
                (
                    Duration::ZERO,
                    sse_body(&[
                        (
                            "phase",
                            Some(1),
                            ev(
                                "run_1",
                                1,
                                "phase",
                                json!({"phase": "waiting_for_compute", "step": 0, "workers_online": 0, "autoscaling": false, "gpu": null}),
                            ),
                        ),
                        (
                            "phase",
                            Some(2),
                            ev(
                                "run_1",
                                2,
                                "phase",
                                json!({"phase": "starting", "step": 0, "workers_online": null, "autoscaling": null, "gpu": {"name": "NVIDIA H100 80GB HBM3", "memory_gb": 79.6}}),
                            ),
                        ),
                        (
                            "phase",
                            Some(3),
                            ev("run_1", 3, "phase", json!({"phase": "training", "step": 0})),
                        ),
                        metric_ev("run_1", 4, 1),
                        (
                            "checkpoint",
                            Some(5),
                            ev(
                                "run_1",
                                5,
                                "checkpoint",
                                json!({"step": 1, "checkpoint_id": "ckpt_1", "eval_score": null, "format": null}),
                            ),
                        ),
                        (
                            "attempt",
                            Some(6),
                            ev(
                                "run_1",
                                6,
                                "attempt",
                                json!({"event": "interrupted", "reason": "compute_reclaimed", "step": 1, "resume_step": 1, "max_attempts": 3, "message": "attempt 1 interrupted at step 1: the GPU was reclaimed; resuming from step 1 on a new worker"}),
                            ),
                        ),
                        (
                            "warning",
                            Some(7),
                            ev(
                                "run_1",
                                7,
                                "warning",
                                json!({"step": null, "message": "wandb logger disabled"}),
                            ),
                        ),
                        (
                            "phase",
                            Some(8),
                            ev("run_1", 8, "phase", json!({"phase": "training", "step": 1})),
                        ),
                    ]),
                ),
                (
                    Duration::from_millis(20),
                    sse_body(&[
                        metric_ev("run_1", 9, 2),
                        completed_ev("run_1", 9, run_obj("run_1", "support-router", "completed")),
                    ]),
                ),
            ],
        },
        ("GET", "/v1/runs/run_1/metrics") => Reply::json(
            200,
            json!({"run_id": "run_1", "status": "completed", "data": [metric(1), metric(2)], "next_cursor": null}),
        ),
        ("GET", "/v1/runs/run_1") => {
            Reply::json(200, run_obj("run_1", "support-router", "completed"))
        }
        ("GET", "/v1/runs/support-router") => {
            Reply::problem(404, "run_not_found", "Run 'support-router' not found.")
        }
        ("POST", "/v1/runs/run_1/cancel") => {
            Reply::json(200, run_obj("run_1", "support-router", "cancelled"))
        }
        ("POST", "/v1/runs/run_1/resume") => {
            Reply::json(200, run_obj("run_1", "support-router", "queued"))
        }
        ("GET", "/v1/runs/run_1/checkpoints") => Reply::json(
            200,
            json!({"data": [{"id": "ckpt_1", "step": 2, "eval_score": 0.9, "best": true, "final": true, "format": "router_bundle"}]}),
        ),
        ("POST", "/v1/checkpoints/ckpt_1/promote") => Reply::json(201, artifact_obj()),
        ("GET", "/v1/artifacts") => Reply::json(200, json!({"data": [artifact_obj()]})),
        ("GET", "/v1/artifacts/art_1") | ("GET", "/v1/artifacts/support-router%40latest") => {
            Reply::json(200, artifact_obj())
        }
        ("POST", "/v1/artifact-imports") => Reply::json(
            202,
            json!({"id": "imp_9", "name": r.json()["name"].as_str().unwrap_or("support-lora"), "status": "queued"}),
        ),
        ("GET", "/v1/artifact-imports/imp_9") => Reply::json(
            200,
            json!({"id": "imp_9", "name": "my-lora", "status": "completed", "artifact_id": "art_1"}),
        ),
        ("POST", "/v1/keys") => Reply::json(
            201,
            json!({"key": {"id": "key_1", "name": r.json()["name"], "prefix": "grad_ab", "scopes": ["admin"], "created_at": "2026-11-27T00:00:00Z", "expires_at": r.json()["expires_at"]}, "secret": "grad_abcdefghijklmnop"}),
        ),
        ("GET", "/v1/keys") => Reply::json(
            200,
            json!({"data": [{"id": "key_1", "name": "ci", "prefix": "grad_ab", "scopes": ["runs:read"], "created_at": "2026-11-27T00:00:00Z"}]}),
        ),
        ("DELETE", "/v1/keys/key_1") => Reply::json(
            200,
            json!({"id": "key_1", "revoked_at": "2026-11-27T00:00:00Z"}),
        ),
        ("POST", "/v1/evals/plan") => Reply::json(
            200,
            json!({"task_source_kind": "dataset", "dataset_version": 1, "estimated_tasks": 50, "estimated_model_calls": 200, "estimated_judge_calls": 0, "estimated_cost_usd": 0.4, "pass_threshold": 1.0, "warnings": []}),
        ),
        ("POST", "/v1/evals") => Reply::json(
            202,
            json!({"id": "eval_1", "name": "sql", "status": "queued", "models": r.json()["models"]}),
        ),
        ("GET", "/v1/evals/eval_1") => Reply::json(
            200,
            json!({"id": "eval_1", "name": "sql", "status": "completed", "samples": 4, "pass_threshold": 1.0, "total_cost_usd": 0.4,
            "summary": [{"model": "qwen/qwen3-8b", "overall": 0.71, "ci_low": 0.65, "ci_high": 0.77, "pass_at_k": {"pass@1": 0.7}, "vs_baseline": null, "tasks": 50, "errors": 0, "cost_per_1k_tasks_usd": 1.2},
                        {"model": "sql-agent@latest", "overall": 0.86, "ci_low": 0.8, "ci_high": 0.9, "pass_at_k": {"pass@1": 0.85}, "vs_baseline": {"delta": 0.15, "ci_low": 0.1, "ci_high": 0.2}, "tasks": 50, "errors": 1, "cost_per_1k_tasks_usd": null}]}),
        ),
        ("GET", "/v1/evals") => Reply::json(
            200,
            json!({"data": [{"id": "eval_1", "name": "sql", "status": "completed", "models": ["a"]}]}),
        ),
        ("GET", "/v1/evals/eval_1/failures") => Reply::json(
            200,
            json!({"data": [{"task_id": "t1", "model": "qwen/qwen3-8b", "score": 0.2, "passed": false, "judge_model": null}]}),
        ),
        ("GET", "/v1/evals/eval_1/results") => Reply::json(
            200,
            json!({"data": [{"task_id": "t1", "model": "qwen/qwen3-8b", "score": 1.0, "passed": true}]}),
        ),
        ("POST", "/v1/datasets/support-prod/score") => Reply::json(
            202,
            json!({"id": "eval_s", "name": "support-prod-score", "status": "queued", "mode": "score", "models": ["record"]}),
        ),
        ("GET", "/v1/evals/eval_s") => Reply::json(
            200,
            json!({"id": "eval_s", "name": "support-prod-score", "status": "completed", "mode": "score", "total_cost_usd": 0.12, "scored_dataset_version": 4}),
        ),
        ("POST", "/v1/datasets/support-prod/filter") => Reply::json(
            201,
            json!({"id": "ds_v", "name": "support-prod-f-0123456789", "version": 1, "ready_version": 1, "record_count": 1200}),
        ),
        ("POST", "/v1/evals/eval_1/cancel") => {
            Reply::json(200, json!({"id": "eval_1", "status": "cancelled"}))
        }
        _ => Reply::problem(
            404,
            "not_found",
            &format!("no mock for {} {}", r.method, r.path()),
        ),
    }
}

// ---------------------------------------------------------------- help & usage

#[test]
fn help_is_concise_and_every_command_has_help() {
    let sb = Sandbox::new("help");
    let r = run(sb.grad(None), &["--help"]);
    expect(&r, 0);
    for needle in [
        "Browse and search offline documentation",
        "grad login",
        "GRADIATED_API_KEY",
        "--json",
    ] {
        assert!(
            r.stdout.contains(needle),
            "missing {}: {}",
            needle,
            r.stdout
        );
    }
    for removed in [
        "Exit codes:",
        "Quickstart:",
        "Configuration (highest precedence first):",
        "Pass --json to any command",
        "Documentation:",
        "  eval ",
        "  evals ",
        "  envs ",
        "  proxy ",
        "  tools ",
        "  import ",
        "  imports ",
        "  render ",
    ] {
        assert!(
            !r.stdout.contains(removed),
            "unexpected {}: {}",
            removed,
            r.stdout
        );
    }
    // Missing subcommand with global flags must not leak hidden commands either.
    let missing = run(sb.grad(None), &["--plain"]);
    expect(&missing, 2);
    for hidden in ["eval", "evals", "envs", "proxy", "tools"] {
        assert!(
            !missing.stderr.contains(hidden),
            "leaked hidden command {} in missing-subcommand error: {}",
            hidden,
            missing.stderr
        );
    }
    for cmd in [
        vec!["login"],
        vec!["train"],
        vec!["datasets", "import", "file"],
        vec!["eval"],
        vec!["artifacts", "download"],
        vec!["datasets", "import", "hf"],
        vec!["runs", "inspect"],
        vec!["keys", "create"],
        vec!["artifacts", "upload"],
        vec!["artifacts", "import"],
        vec!["integrations"],
        vec!["integrations", "add"],
        vec!["sources"],
        vec!["sources", "add"],
        vec!["ui"],
        vec!["runs", "view"],
        vec!["datasets", "view"],
        vec!["evals", "view"],
        vec!["artifacts", "view"],
        vec!["checkpoints", "view"],
    ] {
        let mut args = cmd.clone();
        args.push("--help");
        let r = run(sb.grad(None), &args);
        expect(&r, 0);
        assert!(
            r.stdout.contains("Example"),
            "{:?} has examples: {}",
            cmd,
            r.stdout
        );
    }
    let r = run(sb.grad(None), &["--version"]);
    expect(&r, 0);
    assert!(r.stdout.starts_with("grad "));
}

#[test]
fn completion_scripts_for_every_shell() {
    let sb = Sandbox::new("completion");
    for (shell, needle) in [
        ("bash", "_grad()"),
        ("zsh", "#compdef grad"),
        ("fish", "complete -c grad"),
    ] {
        let r = run(sb.grad(None), &["completion", shell]);
        expect(&r, 0);
        assert!(
            r.stdout.contains(needle),
            "{shell}: {}",
            &r.stdout[..r.stdout.len().min(200)]
        );
        assert!(
            r.stdout.contains("artifacts"),
            "{shell} completes subcommands"
        );
    }
    let r = run(sb.grad(None), &["completion", "tcsh"]);
    expect(&r, 2);

    // A reader that goes away (`grad completion zsh | head -1`) is not a panic.
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_grad"))
        .args(["completion", "zsh"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn every_show_one_command_answers_to_get() {
    let sb = Sandbox::new("get-alias");
    for group in ["runs", "artifacts", "eval", "sources", "datasets"] {
        let r = run(sb.grad(None), &[group, "get", "--help"]);
        expect(&r, 0);
    }
    let r = run(sb.grad(None), &["sources", "delete", "--help"]);
    expect(&r, 0);
}

#[test]
fn usage_errors_exit_2_and_json_mode_wraps_them() {
    let sb = Sandbox::new("usage");
    let r = run(sb.grad(None), &["train", "--bogus"]);
    expect(&r, 2);
    let r = run(sb.grad(None), &["--json", "frobnicate"]);
    expect(&r, 2);
    let e = r.err_json();
    assert_eq!(e["ok"], false);
    assert_eq!(e["error"]["code"], "usage_error");
    assert_eq!(e["error"]["exit_code"], 2);
    assert!(r.stdout.is_empty());
    let r = run(sb.grad(None), &[]);
    expect(&r, 2);
    // Missing required run settings without -f.
    let r = run(
        sb.grad(Some("http://127.0.0.1:1")),
        &["train", "--dataset", "d", "--name", "n"],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("--recipe"), "{}", r.stderr);
    let r = run(
        sb.grad(Some("http://127.0.0.1:1")),
        &[
            "train",
            "--dataset",
            "d",
            "--name",
            "n",
            "--recipe",
            "magic",
        ],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("decision-model"), "{}", r.stderr);
    for cut in [
        &["secrets", "set", "x"][..],
        &["integrations", "add", "langfuse", "--secret-key", "x"],
        &["env", "serve", "m:e"],
        &["rollback", "x"],
    ] {
        expect(&run(sb.grad(None), cut), 2);
    }
    let r = run(
        sb.grad(None),
        &["--base-url", "localhost:18787", "models", "list"],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("http://localhost:18787"), "{}", r.stderr);
    // No key for a remote server: fail before sending, with the message every SDK gives.
    let r = run(
        sb.grad(None),
        &[
            "--base-url",
            "https://grad.example.invalid",
            "datasets",
            "list",
        ],
    );
    expect(&r, 2);
    assert!(
        r.stderr.contains(
            "No API key for https://grad.example.invalid: pass an API key, set GRADIATED_API_KEY, or export GRADIATED_PROFILE=local"
        ),
        "{}",
        r.stderr
    );
}

// ---------------------------------------------------------------- login & config

#[test]
fn login_validates_and_writes_a_private_config() {
    let srv = MockServer::start(|r| match r.header("authorization") {
        Some("Bearer grad_good_key_123456") => Reply::json(200, json!({"data": []})),
        _ => Reply::problem(401, "unauthorized", "Provide a valid API key."),
    });
    let sb = Sandbox::new("login");
    let r = run_stdin(
        sb.grad(None),
        &["login", "--base-url", &srv.url, "--api-key-stdin"],
        "grad_good_key_123456\n",
    );
    expect(&r, 0);
    assert!(r.stdout.contains("Logged in"), "{}", r.stdout);
    assert!(
        !r.stdout.contains("grad_good_key_123456"),
        "the key is masked"
    );
    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(sb.config_path()).unwrap()).unwrap();
    assert_eq!(
        cfg["profiles"]["default"],
        json!({"base_url": srv.url, "api_key": "grad_good_key_123456"})
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(sb.config_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
    // The saved profile is used by later commands, with no env at all.
    let r = run(sb.grad(None), &["models", "list", "--json"]);
    expect(&r, 0);
    assert_eq!(
        srv.last("GET", "/v1/base-models")
            .unwrap()
            .header("authorization"),
        Some("Bearer grad_good_key_123456")
    );

    // A rejected key exits 3 and saves nothing.
    let r = run(
        sb.grad(None),
        &[
            "login",
            "--profile",
            "other",
            "--base-url",
            &srv.url,
            "--api-key",
            "grad_bad_key_000000",
        ],
    );
    expect(&r, 3);
    assert!(r.stderr.contains("rejected"), "{}", r.stderr);
    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(sb.config_path()).unwrap()).unwrap();
    assert!(cfg["profiles"].get("other").is_none());

    // --no-verify saves without contacting an unreachable server; profiles stay separate.
    let r = run(
        sb.grad(None),
        &[
            "--json",
            "login",
            "--profile",
            "local",
            "--base-url",
            "http://127.0.0.1:9",
            "--api-key",
            "grad_local_key_99999",
            "--no-verify",
        ],
    );
    expect(&r, 0);
    let j = r.json();
    assert_eq!(j["data"]["profile"], "local");
    assert_eq!(j["data"]["verified"], false);
    let r = run(
        sb.grad(None),
        &["--profile", "local", "--json", "config", "show"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["base_url"], "http://127.0.0.1:9");
    assert_eq!(r.json()["data"]["api_key_source"], "profile 'local'");

    // Nothing on stdin -> usage error.
    let r = run_stdin(sb.grad(None), &["login", "--base-url", &srv.url], "");
    expect(&r, 2);

    // Unreachable server without --no-verify -> exit 1 naming the URL.
    let r = run(
        sb.grad(None),
        &[
            "login",
            "--base-url",
            "http://127.0.0.1:9",
            "--api-key",
            "grad_x_0000000000",
        ],
    );
    expect(&r, 1);
    assert!(r.stderr.contains("http://127.0.0.1:9"), "{}", r.stderr);

    let r = run(sb.grad(None), &["config", "path"]);
    assert_eq!(PathBuf::from(r.stdout.trim()), sb.config_path());
    let r = run(sb.grad(None), &["--profile", "local", "logout"]);
    expect(&r, 0);
    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(sb.config_path()).unwrap()).unwrap();
    assert!(cfg["profiles"].get("local").is_none());
    let r = run(sb.grad(None), &["--profile", "local", "logout"]);
    expect(&r, 0);
    assert!(r.stdout.contains("no saved key"));
    let r = run(sb.grad(None), &["--profile", "nope", "models", "list"]);
    expect(&r, 2);
    assert!(
        r.stderr.contains("grad login --profile nope"),
        "{}",
        r.stderr
    );
}

// ---------------------------------------------------------------- errors & exit codes

#[test]
fn api_errors_map_to_exit_codes_and_json_envelopes() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs/missing" => Reply::problem(404, "run_not_found", "Run 'missing' not found."),
        "/v1/runs" => Reply::json(200, json!({"data": [], "next_cursor": null})),
        "/v1/artifacts/missing%40latest" => Reply::problem(
            404,
            "artifact_not_found",
            "Artifact 'missing@latest' not found.",
        ),
        "/v1/evals" => Reply::problem(
            501,
            "inference_unavailable",
            "Server-side evals aren't available on Gradiated Cloud yet.",
        ),
        "/v1/evals/plan" => Reply::problem(501, "inference_unavailable", ""),
        "/v1/whoami" => Reply::json(
            200,
            json!({
                "workspace_id": "ws_cli",
                "workspace_name": "CLI Team",
                "auth_kind": "api_key",
                "deployment_mode": "cloud",
            }),
        ),
        "/v1/keys" => Reply::problem(403, "insufficient_scope", "This key lacks the admin scope."),
        "/v1/runs/plan" => Reply::problem(
            422,
            "router_candidates_required",
            "Router training needs at least two candidate models.",
        ),
        "/v1/runs/run_9" => Reply::json(200, run_obj("run_9", "n", "stopped_budget")),
        "/v1/runs/run_9/resume" => {
            Reply::problem(409, "run_not_resumable", "Raise max_cost_usd to resume.")
        }
        "/v1/base-models" => Reply::problem(503, "store_unavailable", "Database down."),
        _ => Reply::problem(404, "not_found", "nope"),
    });
    let sb = Sandbox::new("errors");
    let u = Some(srv.url.as_str());
    let r = run(
        sb.grad(u),
        &["--json", "artifacts", "inspect", "missing@latest"],
    );
    expect(&r, 4);
    assert!(r.stdout.is_empty());
    let env = r.err_json();
    snapshot("error_not_found", &normalize(&env, &srv.url, &sb.dir));
    let r = run(sb.grad(u), &["artifacts", "inspect", "missing@latest"]);
    expect(&r, 4);
    // The server's words first; the status, code, request and request id under them.
    assert!(
        r.stderr.starts_with(
            "error: Artifact 'missing@latest' not found.\n  (404 artifact_not_found from GET "
        ),
        "{}",
        r.stderr
    );
    assert!(r.stderr.contains("request_id req_mock"));
    // Runs resolve by id, then by name.
    let r = run(sb.grad(u), &["--json", "runs", "inspect", "missing"]);
    expect(&r, 4);
    assert_eq!(r.err_json()["error"]["code"], "run_not_found");
    assert!(r.err_json()["error"]["hint"]
        .as_str()
        .unwrap()
        .contains("grad runs list"));

    // `grad deploy` resolves the artifact before it publishes anything.
    let r = run(sb.grad(u), &["deploy", "x@latest"]);
    expect(&r, 4);
    let r = run(sb.grad(u), &["eval", "--models", "a", "--dataset", "d"]);
    expect(&r, 6);
    assert!(r.stderr.contains("available on Gradiated Cloud yet"));
    assert!(
        !r.stderr.contains("INFERENCE_BASE_URL"),
        "Cloud 501 must not inject self-hosted env hint: {}",
        r.stderr
    );
    // Empty detail falls back to generic hint without self-hosted env vars.
    let r = run(
        sb.grad(u),
        &["eval", "--models", "a", "--dataset", "d", "--plan"],
    );
    expect(&r, 6);
    assert!(r.stderr.contains("not enabled on this server"));
    assert!(!r.stderr.contains("INFERENCE_BASE_URL"));

    // grad whoami (human + JSON)
    let r = run(sb.grad(u), &["whoami"]);
    expect(&r, 0);
    assert!(r.stdout.contains("CLI Team (ws_cli)"));
    assert!(r.stdout.contains("cloud"));
    assert!(!r.stdout.contains("inference_evals"));
    let r = run(sb.grad(u), &["--json", "whoami"]);
    expect(&r, 0);
    let me = r.json();
    assert_eq!(me["data"]["workspace_id"], "ws_cli");
    assert_eq!(me["data"]["deployment_mode"], "cloud");
    assert!(me["data"].get("capabilities").is_none());
    let r = run(sb.grad(u), &["keys", "create", "--name", "k"]);
    expect(&r, 3);
    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "d",
            "--name",
            "n",
            "--recipe",
            "router",
            "--dry-run",
        ],
    );
    expect(&r, 5);
    let r = run(sb.grad(u), &["runs", "resume", "run_9"]);
    expect(&r, 5);
    let r = run(sb.grad(u), &["--json", "models", "list"]);
    expect(&r, 1);
    assert_eq!(r.err_json()["error"]["status"], 503);
    assert_eq!(srv.count("GET", "/v1/base-models"), 3, "GETs are retried");

    // Connection refused: exit 1, names the URL and the cause, no "[0] network_error".
    let r = run(sb.grad(Some("http://127.0.0.1:9")), &["models", "list"]);
    expect(&r, 1);
    assert!(
        r.stderr.contains("http://127.0.0.1:9") && r.stderr.contains("/v1/base-models"),
        "{}",
        r.stderr
    );
    assert!(r.stderr.to_lowercase().contains("refused"), "{}", r.stderr);
    assert!(!r.stderr.contains("network_error"));

    // Following a stream on a server that was never up fails after the usual request
    // retries, not the 20-reconnect budget of an established stream (~3 minutes).
    let started = std::time::Instant::now();
    let r = run(
        sb.grad(Some("http://127.0.0.1:9")),
        &["runs", "events", "run_1", "--follow"],
    );
    expect(&r, 1);
    assert!(r.stderr.to_lowercase().contains("refused"), "{}", r.stderr);
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn global_flags_work_after_the_subcommand() {
    let srv = api();
    let sb = Sandbox::new("global");
    let r = run(
        sb.grad(None),
        &[
            "models",
            "list",
            "--base-url",
            &srv.url,
            "--api-key",
            "grad_flag_key",
            "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(r.json()["ok"], true);
    assert_eq!(
        srv.last("GET", "/v1/base-models")
            .unwrap()
            .header("authorization"),
        Some("Bearer grad_flag_key")
    );
    snapshot("models_list", &normalize(&r.json(), &srv.url, &sb.dir));
    let r = run(
        sb.grad(Some(&srv.url)),
        &["models", "list", "--recipe", "embedding"],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("baai/bge-small-en-v1.5") && !r.stdout.contains("qwen3-0.6b"),
        "{}",
        r.stdout
    );
    assert!(r.stdout.starts_with("ID"), "human table: {}", r.stdout);
}

// ---------------------------------------------------------------- train & runs

/// Exercise the managed runtime boundary without installing trainer dependencies.
#[cfg(unix)]
fn native_command(sb: &Sandbox, url: Option<&str>) -> Command {
    use std::os::unix::fs::PermissionsExt;
    let uv = sb.path("uv");
    if !uv.exists() {
        std::fs::write(
            &uv,
            r#"#!/usr/bin/env python3
import json, os, pathlib, sys
if "GRAD_TRAINER_PYTHON" not in os.environ:
    assert sys.argv[1:4] == ["run", "--no-project", "--no-config"]
req = json.load(sys.stdin)
assert "-I" in sys.argv
if failure := os.environ.get("TEST_RUNTIME_FAILURE"):
    sys.exit(1 if failure == "runtime_failed" else 0)
if req["action"] in ("train", "device") and req["device"] != "auto":
    assert req["device"] == os.environ["GRAD_TRAINER_DEVICE"]
    if req["device"] != "cuda:1":
        sys.exit("device unavailable")
if req["action"] == "train":
    assert req["plan"] and req["resolved"]["resolved_config"]["recipe_kind"] == "sft"
    print(json.dumps({
        "resolved_config": {"name": "demo", "model": "tiny", "lr": 0.001, "batch_size": 1,
                            "split": {"train_records": 5, "eval_records": 1}},
        "estimated_steps": 5, "min_gpu_memory_gb": 16,
        "device": {"id": req["device"], "name": "Example GPU", "memory_gib": 24}
    }))
elif req["action"] == "prepare_training":
    assert req == {"action":"prepare_training","engine":"torch"}
    print(json.dumps({"id":"mps","name":"Apple Metal","engine":"torch"}))
elif req["action"] == "device":
    print(json.dumps({"id":"cuda:1", "name":"Example GPU", "memory_gib":24}))
elif req["action"] == "serve":
    assert req["port"] == 9001
    print("serving", req["bundle"])
else:
    assert req["action"] == "export"
    assert pathlib.Path(req["bundle"]).is_file()
    assert req["format"] == "peft_dir"
    print(json.dumps({"export": req["output"]}))
"#,
        )
        .unwrap();
        std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let mut cmd = sb.grad(url);
    if cfg!(target_os = "linux") {
        cmd.env_remove("GRAD_TRAINER_PYTHON").env(
            "PATH",
            format!("{}:{}", sb.dir.display(), std::env::var("PATH").unwrap()),
        );
    } else {
        // A custom interpreter can emulate CUDA without a Linux-only lock.
        cmd.env("GRAD_TRAINER_PYTHON", uv);
    }
    cmd
}

#[cfg(unix)]
#[test]
fn native_runtime_handles_local_bundles_and_reports_launch_failures() {
    let sb = Sandbox::new("native-bundle");
    let args = [
        "artifacts",
        "export",
        "demo.grad.tar.gz",
        "--format",
        "peft_dir",
        "--output",
        "out",
    ];
    expect(&run(sb.grad(None), &args), 2);
    std::fs::write(sb.path("demo.grad.tar.gz"), b"fixture").unwrap();
    let r = run(
        native_command(&sb, None),
        &["serve", "demo.grad.tar.gz", "--port", "9001"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("serving demo.grad.tar.gz"));
    let mut cmd = sb.grad(None);
    cmd.env("GRAD_TRAINER_PYTHON", sb.path("absent"));
    let r = run(cmd, &args);
    expect(&r, 2);
    assert!(r.stderr.contains("GRAD_TRAINER_PYTHON"));
    for code in ["runtime_failed", "runtime_output"] {
        let mut cmd = native_command(&sb, None);
        cmd.env("TEST_RUNTIME_FAILURE", code).arg("--json");
        let r = run(cmd, &args);
        assert!(r.stderr.contains(code), "{}", r.stderr);
    }
}

#[cfg(unix)]
#[test]
fn doctor_can_prepare_training_without_a_model_or_login() {
    let sb = Sandbox::new("doctor-prepare");
    let r = run(
        native_command(&sb, None),
        &["doctor", "--prepare-training", "torch", "--json"],
    );
    expect(&r, 0);
    let response: serde_json::Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(response["data"]["id"], "mps");
    assert_eq!(response["data"]["engine"], "torch");
    expect(
        &run(sb.grad(None), &["doctor", "--prepare-training", "unknown"]),
        2,
    );
}

#[cfg(unix)]
#[test]
fn direct_plan_shows_the_selected_gpu() {
    let sb = Sandbox::new("direct-gpu");
    std::fs::write(
        sb.path("demo.jsonl"),
        r#"{"messages":[{"role":"user","content":"hey"},{"role":"assistant","content":"hello"}]}"#,
    )
    .unwrap();
    // A fake Python supplies the GPU independently of host device nodes.
    let mut cmd = native_command(&sb, None);
    cmd.env("GRAD_TRAINER_PYTHON", sb.path("uv"));
    let r = run(
        cmd,
        &[
            "train",
            "--direct",
            "--device",
            "cuda:1",
            "--dataset",
            "demo.jsonl",
            "--recipe",
            "sft",
            "--name",
            "demo",
            "--model",
            "test/tiny-qwen3",
            "--plan",
        ],
    );
    expect(&r, 0);
    for text in [
        "cuda:1 · Example GPU",
        "24.0 GiB scheduling budget",
        "16 GiB",
    ] {
        assert!(r.stdout.contains(text), "{}", r.stdout);
    }
}

#[test]
fn explicit_workspace_url_uses_server_response_without_local_metadata() {
    let sb = Sandbox::new("legacy-duration");
    for (status, expected) in [("ok", 0), ("ready", 140)] {
        let srv = MockServer::start(move |r| match r.path() {
            "/health/ready" => Reply::json(200, json!({"status":status})),
            "/v1/runs/plan" => {
                let mut plan = plan_obj();
                plan["price_per_million_tokens"] = 0.into();
                plan["estimated_cost_usd"] = 0.into();
                Reply::json(200, plan)
            }
            _ => handler(r),
        });
        let result = run(
            sb.grad(None),
            &[
                "--base-url",
                &srv.url,
                "--api-key",
                "grad_cli_test",
                "train",
                "--dataset",
                "support-prod",
                "--name",
                "support-router",
                "--recipe",
                "router",
                "--plan",
                "--json",
            ],
        );
        expect(&result, 0);
        assert_eq!(result.json()["data"]["estimated_duration_s"], expected);
    }
}

#[test]
fn train_dry_run_prints_the_plan_and_sends_the_recipe() {
    let srv = api();
    let sb = Sandbox::new("dryrun");
    let u = Some(srv.url.as_str());
    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-router",
            "--recipe",
            "router",
            "--dry-run",
        ],
    );
    expect(&r, 0);
    for needle in [
        "Plan for support-router",
        "4,820 usable",
        "4,097 train / 723 eval",
        "~1.1M",
        "$0.17",
        "~2m20s",
        "breakdown  train $0.15 · teacher $0.00 · evals $0.02 (held-out evals during training aren't billed)",
        "3 records have no scores",
    ] {
        assert!(
            r.stdout.contains(needle),
            "missing {:?}:\n{}",
            needle,
            r.stdout
        );
    }
    assert!(!r.stdout.contains("on one GPU"));
    assert!(!r.stdout.contains("Automatic"));
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body,
        json!({"dataset": "support-prod", "name": "support-router", "recipe": {"kind": "router"}})
    );

    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "t",
            "--name",
            "t",
            "--recipe",
            "decision-model",
            "--max-cost-usd",
            "20",
            "--dry-run",
            "--json",
        ],
    );
    expect(&r, 0);
    snapshot("train_dry_run", &normalize(&r.json(), &srv.url, &sb.dir));
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(body["recipe"]["kind"], "decision");
    assert_eq!(body["max_cost_usd"], 20.0);

    std::fs::write(sb.path("docs.md"), "API docs").unwrap();
    std::fs::write(
        sb.path("recipe.yaml"),
        "dataset: api-docs\nname: api-docs-cartridge\nrecipe: cartridge\nmodel: qwen/qwen3-8b\ncontext:\n  file: ./docs.md\n",
    )
    .unwrap();
    let r = run(
        sb.grad(u),
        &[
            "train",
            "-f",
            "recipe.yaml",
            "--dry-run",
            "--set",
            "num_tokens=128",
        ],
    );
    expect(&r, 0);
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body["recipe"],
        json!({"kind": "cartridge", "model": "qwen/qwen3-8b", "context_text": "API docs", "num_tokens": 128})
    );
    std::fs::write(
        sb.path("bad.yaml"),
        "dataset: d\nname: n\nrecipe: sft\nlerning_rate: 1\n",
    )
    .unwrap();
    let r = run(sb.grad(u), &["train", "-f", "bad.yaml", "--dry-run"]);
    expect(&r, 2);
    assert!(r.stderr.contains("lerning_rate"));
}

#[test]
fn train_set_overrides_split_seed() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs/plan" => Reply::json(200, plan_obj()),
        _ => Reply::problem(404, "not_found", "nope"),
    });
    let sb = Sandbox::new("set_split_seed");
    let u = Some(srv.url.as_str());

    std::fs::write(
        sb.path("run.yaml"),
        "dataset: d\nname: n\nrecipe: sft\nsplit: {strategy: by_session, eval_fraction: 0.1, seed: 123}\n",
    )
    .unwrap();
    let r = run(
        sb.grad(u),
        &[
            "train",
            "-f",
            "run.yaml",
            "--set",
            "split.seed=42",
            "--plan",
        ],
    );
    expect(&r, 0);
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body["split"],
        json!({"strategy": "by_session", "eval_fraction": 0.1, "seed": 42})
    );

    std::fs::write(
        sb.path("nosplit.yaml"),
        "dataset: d\nname: n\nrecipe: sft\n",
    )
    .unwrap();
    let r = run(
        sb.grad(u),
        &[
            "train",
            "-f",
            "nosplit.yaml",
            "--set",
            "split.seed=42",
            "--plan",
        ],
    );
    expect(&r, 0);
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(body["split"], json!({"seed": 42}));

    let r = run(
        sb.grad(u),
        &[
            "train",
            "-f",
            "run.yaml",
            "--set",
            "split.seed=42",
            "--eval-fraction",
            "0.2",
            "--plan",
        ],
    );
    expect(&r, 0);
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body["split"],
        json!({"strategy": "by_session", "eval_fraction": 0.2, "seed": 42})
    );

    let r = run(
        sb.grad(u),
        &["train", "-f", "run.yaml", "--set", "split.foo=1", "--plan"],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("split.foo"), "{}", r.stderr);
    assert!(
        !r.stderr.contains("did you mean 'split.foo'"),
        "{}",
        r.stderr
    );

    let r = run(
        sb.grad(u),
        &["train", "-f", "run.yaml", "--set", "split.xy=1", "--plan"],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("split.xy"), "{}", r.stderr);
    assert!(!r.stderr.contains("did you mean 'split'"), "{}", r.stderr);

    let r = run(
        sb.grad(u),
        &[
            "train",
            "-f",
            "run.yaml",
            "--set",
            "split.seed=abc",
            "--plan",
        ],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("invalid split"), "{}", r.stderr);
}

#[test]
fn train_distill_and_reward_flags_and_teacher_costs() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs/plan" => {
            let mut plan = plan_obj();
            plan["teacher"] = json!({"model": "qwen/qwen3-32b", "price_per_million_tokens": 1.2,
                "estimated_tokens": 2_500_000, "estimated_cost_usd": 3.0});
            plan["labeling"] = json!({"estimated_model_calls": 1200, "estimated_judge_calls": 0,
                "estimated_cost_usd": 0.42});
            Reply::json(200, plan)
        }
        _ => Reply::problem(404, "not_found", "nope"),
    });
    let sb = Sandbox::new("distill");
    let u = Some(srv.url.as_str());
    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "support-prompts",
            "--name",
            "d",
            "--recipe",
            "distill",
            "--model",
            "qwen/qwen3-4b",
            "--teacher",
            "qwen/qwen3-32b",
            "--rollout",
            "off-policy",
            "--max-new-tokens",
            "64",
            "--dry-run",
        ],
    );
    expect(&r, 0);
    for needle in [
        "teacher    qwen/qwen3-32b: ~2.5M tokens, $3.00",
        "1,200 model + 0 judge calls, $0.42",
    ] {
        assert!(
            r.stdout.contains(needle),
            "missing {:?}:\n{}",
            needle,
            r.stdout
        );
    }
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body["recipe"],
        json!({"kind": "distill", "model": "qwen/qwen3-4b", "teacher": "qwen/qwen3-32b",
            "rollout": {"kind": "off_policy", "max_new_tokens": 64}})
    );
    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "sql-preferences",
            "--name",
            "v",
            "--recipe",
            "reward-model",
            "--score",
            "resolved",
            "--dry-run",
        ],
    );
    expect(&r, 0);
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body["recipe"],
        json!({"kind": "reward", "rubric": "resolved"})
    );
    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "d",
            "--name",
            "n",
            "--recipe",
            "distill",
            "--max-new-tokens",
            "5",
        ],
    );
    expect(&r, 2);
}

#[test]
fn train_wait_streams_metrics_and_prints_the_readout() {
    let srv = api();
    let sb = Sandbox::new("wait");
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-router",
            "--recipe",
            "router",
            "--wait",
        ],
    );
    expect(&r, 0);
    for needle in [
        "✓ Dataset support-prod: 4,820 records",
        "✓ Split: 4,097 train / 723 eval (by session)",
        "Waiting for a worker (none online)",
        "▸ Starting on NVIDIA H100 80GB HBM3 (80 GB)",
        "▸ Training",
        "⚠ attempt 1 interrupted at step 1: the GPU was reclaimed; resuming from step 1 on a new worker",
        "⚠ wandb logger disabled",
        "step     2/2",
        "eval 0.4",
        "✓ Trained support-router (qwen/qwen3-0.6b · router · 2 steps · $0.12)",
        "Router results",
        "qwen/qwen3-32b",
        "! small eval split",
        "artifact  support-router@2026-11-26-1",
        "grad deploy support-router@2026-11-26-1",
        "grad runs view run_1",
    ] {
        assert!(
            r.stdout.contains(needle),
            "missing {:?}:\n{}",
            needle,
            r.stdout
        );
    }
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "--json",
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-router",
            "--recipe",
            "router",
            "--wait",
        ],
    );
    expect(&r, 0);
    let j = r.json();
    assert_eq!(j["data"]["run"]["status"], "completed");
    assert_eq!(j["data"]["artifact"]["version"], "2026-11-26-1");
    // Without --wait: the run id and how to follow it.
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-router",
            "--recipe",
            "router",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("Follow it: grad runs watch run_1"));
}

#[test]
fn router_fold_resolution_warnings_are_visible_in_wait_and_get() {
    let warnings = json!([
        "Selection fold has 16 fully scored prompts with binary scores: one net extra failure changes quality by 1/16 (about 6.25 percentage points), above max_quality_drop=0.02 (2 percentage points). Add more fully scored prompts for finer measurement.",
        "Report fold has 6 fully scored prompts with binary scores: one net extra failure changes quality by 1/6 (about 16.7 percentage points), above max_quality_drop=0.02 (2 percentage points). Add more fully scored prompts for finer measurement."
    ]);
    let mut completed = run_obj("run_1", "support-router", "completed");
    completed["eval_report"]["warnings"] = warnings.clone();
    let srv = MockServer::start(
        move |request| match (request.method.as_str(), request.path()) {
            ("GET", "/v1/runs/run_1") => Reply::json(200, completed.clone()),
            ("GET", "/v1/runs/run_1/events") => Reply::Stream {
                status: 200,
                headers: vec![("content-type".into(), "text/event-stream".into())],
                chunks: vec![(
                    Duration::ZERO,
                    sse_body(&[completed_ev("run_1", 1, completed.clone())]),
                )],
            },
            _ => handler(request),
        },
    );
    let sb = Sandbox::new("router-fold-resolution");
    for (args, warning_path) in [
        (
            &[
                "train",
                "--dataset",
                "support-prod",
                "--name",
                "support-router",
                "--recipe",
                "router",
                "--wait",
            ][..],
            "/data/run/eval_report/warnings",
        ),
        (
            &["runs", "wait", "run_1"][..],
            "/data/run/eval_report/warnings",
        ),
        (&["runs", "get", "run_1"][..], "/data/eval_report/warnings"),
    ] {
        let human = run(sb.grad(Some(&srv.url)), args);
        expect(&human, 0);
        for warning in warnings.as_array().unwrap() {
            let needle = format!("! {}", warning.as_str().unwrap());
            assert_eq!(
                human.stdout.matches(needle.as_str()).count(),
                1,
                "{args:?}: {}",
                human.stdout
            );
        }

        let json_args = [&["--json"][..], args].concat();
        let structured = run(sb.grad(Some(&srv.url)), &json_args);
        expect(&structured, 0);
        let body = structured.json();
        assert_eq!(body.pointer(warning_path), Some(&warnings));
    }
}

#[test]
fn progress_jsonl_streams_managed_run_events_and_the_result() {
    let srv = api();
    let sb = Sandbox::new("progress-jsonl");
    let args = [
        "train",
        "--dataset",
        "support-prod",
        "--name",
        "support-router",
        "--recipe",
        "router",
        "--progress-jsonl",
    ];
    let u = Some(srv.url.as_str());
    let r = run(sb.grad(u), &args);
    expect(&r, 2);
    assert!(r.stderr.contains("--wait"));
    let r = run(
        sb.grad(u),
        &[args.as_slice(), &["--wait", "--json"]].concat(),
    );
    expect(&r, 2);
    assert!(r.stderr.contains("--progress-jsonl"));
    assert_eq!(srv.count("POST", "/v1/runs"), 0);

    let r = run(sb.grad(u), &[args.as_slice(), &["--wait"]].concat());
    expect(&r, 0);
    let lines: Vec<Value> = r
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines[0]["type"], "snapshot");
    assert_eq!(lines[0]["run"]["status"], "queued");
    assert!(lines.iter().all(|line| line["run_id"] == "run_1"));
    assert!(lines
        .iter()
        .any(|line| line["phase"] == "waiting_for_compute"));
    assert!(lines
        .iter()
        .any(|line| line["type"] == "metric" && line["metric"]["step"] == 2));
    assert!(lines
        .iter()
        .any(|line| line["type"] == "checkpoint" && line["checkpoint_id"] == "ckpt_1"));
    assert!(lines
        .iter()
        .any(|line| line["type"] == "attempt" && line["event"] == "interrupted"));
    assert_eq!(lines[lines.len() - 2]["type"], "completed");
    let result = lines.last().unwrap();
    assert_eq!(result["type"], "result");
    assert_eq!(result["run"]["status"], "completed");
    assert_eq!(result["artifact"]["id"], "art_1");
}

#[test]
fn progress_jsonl_watch_flushes_metrics_before_the_run_can_finish() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::{mpsc, Mutex};

    let (release, ready) = mpsc::channel();
    let ready = Mutex::new(ready);
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/runs/run_1" => Reply::json(200, run_obj("run_1", "support-router", "running")),
        "/v1/runs/run_1/events" => {
            let events = if r.header("last-event-id") == Some("1") {
                if ready
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(8))
                    .is_err()
                {
                    return Reply::Drop;
                }
                vec![completed_ev(
                    "run_1",
                    1,
                    run_obj("run_1", "support-router", "completed"),
                )]
            } else {
                vec![metric_ev("run_1", 1, 1)]
            };
            Reply::Stream {
                status: 200,
                headers: vec![("content-type".into(), "text/event-stream".into())],
                chunks: vec![(Duration::ZERO, sse_body(&events))],
            }
        }
        _ => handler(r),
    });
    let sb = Sandbox::new("progress-jsonl-flush");
    let mut child = std::process::Command::new(assert_cmd::cargo::cargo_bin("grad"))
        .env("HOME", &sb.dir)
        .env("XDG_CONFIG_HOME", sb.dir.join("xdg"))
        .env("GRADIATED_BASE_URL", &srv.url)
        .env("GRADIATED_API_KEY", "grad_cli_test")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env_remove("GRADIATED_PROFILE")
        .args([
            "runs",
            "watch",
            "run_1",
            "--progress-jsonl",
            "--timeout",
            "10",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .map(|line| serde_json::from_str::<Value>(&line.unwrap()).unwrap());
    assert_eq!(lines.next().unwrap()["type"], "snapshot");
    let progress = lines.next().unwrap();
    assert_eq!(progress["type"], "metric");
    assert_eq!(progress["metric"]["step"], 1);
    release.send(()).unwrap();
    assert_eq!(lines.next().unwrap()["type"], "completed");
    assert_eq!(lines.next().unwrap()["type"], "result");
    assert!(child.wait().unwrap().success());
}

#[test]
fn progress_jsonl_watch_distinguishes_timeout_from_terminal_failure() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs/run_active" => Reply::json(200, run_obj("run_active", "active", "running")),
        "/v1/runs/run_active/events" => Reply::Stream {
            status: 200,
            headers: vec![("content-type".into(), "text/event-stream".into())],
            chunks: vec![(
                Duration::from_secs(2),
                sse_body(&[metric_ev("run_active", 1, 1)]),
            )],
        },
        "/v1/runs/run_failed" => Reply::json(200, run_obj("run_failed", "failed", "failed")),
        _ => handler(r),
    });
    let sb = Sandbox::new("progress-jsonl-watch");
    let u = Some(srv.url.as_str());
    for (id, exit, expected_code, status) in [
        ("run_active", 1, "wait_timeout", "running"),
        ("run_failed", 7, "run_failed", "failed"),
    ] {
        let r = run(
            sb.grad(u),
            &["runs", "watch", id, "--progress-jsonl", "--timeout", "0"],
        );
        expect(&r, exit);
        let lines: Vec<Value> = r
            .stdout
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines[0]["type"], "snapshot");
        assert_eq!(lines[0]["run"]["status"], status);
        let error = lines.last().unwrap();
        assert_eq!(error["run_id"], id);
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["exit_code"], exit);
        assert_eq!(error["error"]["code"], expected_code);
        assert_eq!(r.err_json()["error"]["code"], expected_code);
    }
}

#[cfg(unix)]
#[test]
fn a_closed_stdout_pipe_neither_panics_nor_fails_grad() {
    let srv = api();
    let sb = Sandbox::new("pipe");
    let mut child = std::process::Command::new(assert_cmd::cargo::cargo_bin("grad"))
        .current_dir(&sb.dir)
        .env("HOME", &sb.dir)
        .env("XDG_CONFIG_HOME", sb.dir.join("xdg"))
        .env("GRAD_RETRY_BASE_MS", "1")
        .env("GRADIATED_BASE_URL", &srv.url)
        .env("GRADIATED_API_KEY", "grad_cli_test")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env_remove("GRADIATED_PROFILE")
        .args([
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "support-router",
            "--recipe",
            "router",
            "--wait",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // `grad train --wait | head -0`: the reader is gone before grad prints anything.
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "{}", stderr);
    // Exit 0, not a SIGPIPE death: `grad ... | grep -q` under `set -o pipefail` must pass.
    assert_eq!(out.status.code(), Some(0), "{}", stderr);
}

fn failing_server(status: &'static str) -> MockServer {
    MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/runs") => Reply::json(202, run_obj("run_f", "n", "queued")),
        ("GET", "/v1/runs/run_f/events") => Reply::Stream {
            status: 200,
            headers: vec![("content-type".into(), "text/event-stream".into())],
            chunks: vec![(
                Duration::ZERO,
                sse_body(&[
                    metric_ev("run_f", 1, 1),
                    completed_ev("run_f", 1, run_obj("run_f", "n", status)),
                ]),
            )],
        },
        ("GET", "/v1/datasets/d") => Reply::problem(404, "dataset_not_found", "x"),
        _ => Reply::problem(404, "not_found", "x"),
    })
}

#[test]
fn unsuccessful_runs_exit_7_with_a_next_step() {
    let sb = Sandbox::new("runfail");
    for (status, needle) in [
        ("failed", "CUDA OOM"),
        ("stopped_budget", "grad runs resume run_f --max-cost-usd"),
        ("cancelled", "grad runs resume run_f"),
    ] {
        let srv = failing_server(status);
        let r = run(
            sb.grad(Some(&srv.url)),
            &[
                "train",
                "--dataset",
                "d",
                "--name",
                "n",
                "--recipe",
                "sft",
                "--wait",
            ],
        );
        expect(&r, 7);
        assert!(r.stderr.contains(needle), "{}: {}", status, r.stderr);
        let r = run(
            sb.grad(Some(&srv.url)),
            &[
                "--json",
                "train",
                "--dataset",
                "d",
                "--name",
                "n",
                "--recipe",
                "sft",
                "--wait",
            ],
        );
        expect(&r, 7);
        let e = r.err_json();
        assert_eq!(e["error"]["code"], format!("run_{}", status));
        assert_eq!(e["error"]["details"]["id"], "run_f");
    }
}

#[test]
fn runs_commands() {
    let srv = api();
    let sb = Sandbox::new("runs");
    let u = Some(srv.url.as_str());
    let r = run(sb.grad(u), &["runs", "list"]);
    expect(&r, 0);
    assert!(r.stdout.contains("run_1") && r.stdout.contains("support-router"));
    // By name: falls back to a list lookup.
    let r = run(sb.grad(u), &["runs", "inspect", "support-router"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("support-router  ·  completed")
            && r.stdout.contains("Router results")
            && r.stdout.contains("grad runs examples run_1")
            && r.stdout.contains("grad artifacts get art_1"),
        "{}",
        r.stdout
    );
    let r = run(sb.grad(u), &["runs", "inspect", "run_1", "--yaml"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("recipe: router") && r.stdout.contains("dataset: support-prod"),
        "{}",
        r.stdout
    );
    std::fs::write(sb.path("exported.yaml"), &r.stdout).unwrap();
    let r = run(sb.grad(u), &["train", "-f", "exported.yaml", "--dry-run"]);
    expect(&r, 0);
    let body = srv.last("POST", "/v1/runs/plan").unwrap().json();
    assert_eq!(
        body["recipe"]["models"],
        json!(["qwen/qwen3-8b", "qwen/qwen3-32b"])
    );
    assert_eq!(body["split"]["eval_fraction"], 0.15);

    let r = run(sb.grad(u), &["runs", "logs", "run_1"]);
    expect(&r, 0);
    assert!(r.stdout.contains("STEP") && r.stdout.contains("0.4"));
    let r = run(sb.grad(u), &["runs", "logs", "run_1", "--follow"]);
    expect(&r, 0);
    assert_eq!(r.stdout.lines().count(), 3, "{}", r.stdout);
    let r = run(sb.grad(u), &["--json", "runs", "logs", "run_1", "--follow"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["metrics"].as_array().unwrap().len(), 2);
    let r = run(sb.grad(u), &["runs", "events", "run_1", "--limit", "50"]);
    expect(&r, 0);
    for needle in [
        "SEQ    ATTEMPT  TYPE        DETAIL",
        "1      1        phase       queued",
        "starting on NVIDIA L4 (22 GB)",
        "training at step 0",
        "step 2 loss 0.5 eval 0.4",
        "step 2 ckpt_2 score 0.4",
        "6      1        log         uploaded",
        "completed   completed",
    ] {
        assert!(
            r.stdout.contains(needle),
            "missing {:?}:\n{}",
            needle,
            r.stdout
        );
    }
    assert!(srv
        .last("GET", "/v1/runs/run_1/events")
        .unwrap()
        .query()
        .contains("limit=50"));
    let r = run(sb.grad(u), &["runs", "events", "run_1", "--limit", "0"]);
    expect(&r, 2);
    let r = run(
        sb.grad(u),
        &["--json", "runs", "events", "support-router", "--follow"],
    );
    // A name resolves to its run.
    expect(&r, 0);
    assert_eq!(r.json()["data"]["run_id"], "run_1");
    let r = run(
        sb.grad(u),
        &["--json", "runs", "events", "run_1", "--follow"],
    );
    expect(&r, 0);
    let events = r.json()["data"]["events"].as_array().unwrap().clone();
    assert_eq!(events.first().unwrap()["phase"], "waiting_for_compute");
    assert_eq!(events.last().unwrap()["type"], "completed");
    let r = run(sb.grad(u), &["runs", "wait", "run_1"]);
    expect(&r, 0);
    assert!(r.stdout.contains("grad deploy support-router@2026-11-26-1"));
    // Off a terminal `runs watch` is `runs wait`; GRAD_NO_TUI takes 1/0/true/false.
    for v in ["1", "0", "true", ""] {
        let mut c = sb.grad(u);
        c.env("GRAD_NO_TUI", v);
        let w = run(c, &["runs", "watch", "run_1"]);
        expect(&w, 0);
        assert_eq!(w.stdout, r.stdout, "GRAD_NO_TUI={}", v);
    }
    let w = run(sb.grad(u), &["--plain", "runs", "watch", "run_1"]);
    expect(&w, 0);
    assert_eq!(w.stdout, r.stdout);
    let r = run(sb.grad(u), &["runs", "cancel", "run_1"]);
    expect(&r, 0);
    assert!(r.stdout.contains("cancelled"));
    let r = run(
        sb.grad(u),
        &["runs", "resume", "run_1", "--max-cost-usd", "5"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/runs/run_1/resume").unwrap().json(),
        json!({"max_cost_usd": 5.0})
    );
    let r = run(
        sb.grad(u),
        &["runs", "resume", "run_1", "--max-cost-usd", "-5"],
    );
    expect(&r, 2);
    let r = run(sb.grad(u), &["runs", "checkpoints", "run_1"]);
    expect(&r, 0);
    assert!(r.stdout.contains("ckpt_1"));
    let r = run(
        sb.grad(u),
        &[
            "checkpoints",
            "promote",
            "ckpt_1",
            "--name",
            "support-router",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("support-router@2026-11-26-1"));
    let r = run(sb.grad(u), &["runs", "inspect", "run_404"]);
    expect(&r, 4);
}

#[test]
fn run_inspection_preserves_the_json_fields_and_uses_report_fold_counts() {
    let mut body = run_obj("run_1", "support-router", "completed");
    body["artifact_id"] = json!("support-router@v1");
    body["eval_report"]["router"] =
        json!({"data": {"prompts": {"train": 220, "selection": 108, "report": 26}}});
    body["eval_report"]["candidate_breakdown"] = json!({
        "qwen/qwen3-8b": {"routed_count": 26, "routed_share": 1},
        "qwen/qwen3-32b": {"routed_count": 0, "routed_share": 0}
    });
    body["eval_report"]["pareto_summary"] =
        json!({"offload_rate": 1, "cost_savings_pct": 0.4, "quality_drop": 0.02});
    let fixture = body.clone();
    let srv = MockServer::start(
        move |request| match (request.method.as_str(), request.path()) {
            ("GET", "/v1/runs/run_1") => Reply::json(200, fixture.clone()),
            _ => Reply::problem(404, "unexpected_request", request.path()),
        },
    );
    let sb = Sandbox::new("run-inspection");
    let get = |args: &[&str]| run(sb.grad(Some(&srv.url)), args);
    let human = get(&["runs", "get", "run_1"]);
    expect(&human, 0);
    for text in [
        "26 prompts",
        "108 prompts",
        "estimated savings",
        "40.0%",
        "-2 pts",
        "grad runs deployments run_1",
    ] {
        assert!(
            human.stdout.contains(text),
            "missing {text}: {}",
            human.stdout
        );
    }
    let structured = get(&["runs", "get", "run_1", "--json"]);
    expect(&structured, 0);
    let mut envelope = structured.json();
    assert_eq!(envelope["ok"], true);
    let commands = envelope["data"]
        .as_object_mut()
        .unwrap()
        .remove("commands")
        .unwrap();
    assert_eq!(commands["artifact"], "grad artifacts get support-router@v1");
    assert_eq!(commands["examples"], "grad runs examples run_1");
    let previous: grad_sdk::Run = serde_json::from_value(body).unwrap();
    assert_eq!(envelope["data"], serde_json::to_value(previous).unwrap());
    assert_eq!(srv.count("GET", "/v1/runs/run_1"), 2);
}

#[test]
fn runs_deployments_finds_renamed_versions_by_artifact_and_never_writes() {
    let srv = MockServer::start(|request| {
        assert_eq!(request.method, "GET");
        match request.path() {
            "/v1/runs/run_1" => {
                let mut run = run_obj("run_1", "support-router", "completed");
                run["artifact_id"] = json!("support-router@v1");
                Reply::json(200, run)
            }
            "/v1/runs/run_2" => Reply::json(200, run_obj("run_2", "another-run", "running")),
            "/api/v1/credentials/current" => Reply::json(
                200,
                json!({"workspace_id": "ws", "organization_slug": "team"}),
            ),
            "/api/v1/workspaces/ws/models" => Reply::json(
                200,
                json!({"data":[{"name":"custom-router"},{"name":"support-router"},{"name":"private"}]}),
            ),
            "/api/v1/workspaces/ws/models/support-router/versions" => Reply::json(
                200,
                json!({"data":[{"id":"other-run","name":"v1","is_production":true,"adapter":{"source":{"artifact_id":"support-router@v2"}}}]}),
            ),
            "/api/v1/workspaces/ws/models/custom-router/versions" => Reply::json(
                200,
                json!({"data":[{"id":"matched-version","name":"renamed-v4","is_production":true,"status":"available","adapter":{"source":{"artifact_id":"support-router@v1"}}}]}),
            ),
            "/api/v1/workspaces/ws/models/private/versions" => {
                Reply::problem(403, "forbidden", "model read scope required")
            }
            _ => Reply::problem(404, "not_found", "missing"),
        }
    });
    let sb = Sandbox::new("run-deployments");
    let lookup = |args: &[&str]| run(sb.grad(Some(&srv.url)), args);
    let pending = lookup(&["runs", "deployments", "run_2", "--json"]);
    expect(&pending, 0);
    assert_eq!(pending.json()["data"]["lookup_scope"], "no_artifact");
    assert_eq!(srv.count("GET", "/api/v1/credentials/current"), 0);

    let default = lookup(&["runs", "deployments", "run_1", "--json"]);
    expect(&default, 0);
    assert_eq!(default.json()["data"]["versions"], json!([]));
    assert_eq!(default.json()["data"]["complete"], true);

    let all = lookup(&["runs", "deployments", "run_1", "--all-models", "--json"]);
    expect(&all, 0);
    let result = all.json();
    assert_eq!(result["data"]["lookup_scope"], "workspace");
    assert_eq!(result["data"]["complete"], false);
    assert!(result["warnings"][0]
        .as_str()
        .unwrap()
        .contains("model read scope required"));
    let versions = result["data"]["versions"].as_array().unwrap();
    assert_eq!(versions.len(), 1);
    assert_eq!(versions[0]["model_id"], "team/custom-router/renamed-v4");
    assert_eq!(versions[0]["is_production"], true);
}

#[test]
fn reimporting_the_same_file_says_nothing_new_was_added() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", p) if p.ends_with("/imports") => Reply::json(
            200,
            json!({"id": "imp_old", "dataset": "support-prod", "status": "completed", "connector": "auto",
                   "imported_count": 80, "dropped_count": 0, "dataset_version": 2, "detected_scores": [],
                   "drop_reasons": [], "created_at": "2026-11-26T10:00:00.000Z", "updated_at": "2026-11-26T10:00:00.000Z"}),
        ),
        ("GET", "/v1/imports/imp_old") => Reply::json(
            200,
            json!({"id": "imp_old", "dataset": "support-prod", "status": "completed", "connector": "auto",
                   "imported_count": 80, "dropped_count": 0, "dataset_version": 2, "detected_scores": [],
                   "drop_reasons": [], "created_at": "2026-11-26T10:00:00.000Z", "updated_at": "2026-11-26T10:00:00.000Z"}),
        ),
        _ => handler(r),
    });
    let sb = Sandbox::new("reimport");
    std::fs::write(sb.path("t.jsonl"), "{}\n").unwrap();
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "datasets",
            "import",
            "file",
            "./t.jsonl",
            "--dataset",
            "support-prod",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stderr
            .contains("is available in support-prod as version 2 (import imp_old)"),
        "{}",
        r.stderr
    );
}

#[test]
fn cancel_and_resume_by_name_never_pick_one_of_several_runs() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/runs") => Reply::json(
            200,
            json!({"data": [
                run_obj("run_new", "dup", "queued"),
                run_obj("run_old", "dup", "running"),
                run_obj("run_done", "dup", "completed"),
                run_obj("run_solo", "solo", "running"),
                {"id":"run_private","name":"private","status":"failed","compute":"lab"},
                run_obj("run_cloud1", "private", "stopped_budget"),
                {"id":"run_local","name":"mixed","status":"failed","compute":"local"},
                run_obj("run_cloud2", "mixed", "failed"),
                run_obj("run_s1", "stopped", "stopped_budget"),
                run_obj("run_s2", "stopped", "cancelled"),
            ], "next_cursor": null}),
        ),
        ("GET", p) if p.starts_with("/v1/runs/run_") => {
            let id = p.trim_start_matches("/v1/runs/");
            Reply::json(200, run_obj(id, "x", "running"))
        }
        ("GET", _) => Reply::problem(404, "run_not_found", "no such run"),
        ("POST", p) if p.ends_with("/cancel") => {
            let id = p.split('/').nth(3).unwrap();
            Reply::json(200, run_obj(id, "dup", "cancelled"))
        }
        ("POST", p) if p.ends_with("/resume") => {
            let id = p.split('/').nth(3).unwrap();
            Reply::json(200, run_obj(id, "stopped", "queued"))
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });
    let sb = Sandbox::new("ambiguous");
    let u = Some(srv.url.as_str());
    let r = run(sb.grad(u), &["--json", "runs", "cancel", "dup"]);
    expect(&r, 5);
    let e = r.err_json();
    assert_eq!(e["error"]["code"], "ambiguous_run_name");
    let msg = e["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("run_new") && msg.contains("run_old"),
        "{}",
        msg
    );
    assert!(!msg.contains("run_done"), "{}", msg);
    assert!(srv.last("POST", "/v1/runs/run_new/cancel").is_none());
    let r = run(sb.grad(u), &["runs", "cancel", "dup", "--latest"]);
    expect(&r, 0);
    assert!(srv.last("POST", "/v1/runs/run_new/cancel").is_some());
    // One active run with the name is unambiguous.
    expect(&run(sb.grad(u), &["runs", "cancel", "solo"]), 0);
    assert!(srv.last("POST", "/v1/runs/run_solo/cancel").is_some());
    let r = run(
        sb.grad(u),
        &["runs", "resume", "stopped", "--max-cost-usd", "5"],
    );
    expect(&r, 5);
    assert!(
        r.stderr.contains("run_s1") && r.stderr.contains("run_s2"),
        "{}",
        r.stderr
    );
    expect(
        &run(sb.grad(u), &["runs", "resume", "stopped", "--latest"]),
        0,
    );
    assert!(srv.last("POST", "/v1/runs/run_s1/resume").is_some());
    for (name, newest, older, hint) in [
        ("private", "run_private", "run_cloud1", "--compute lab"),
        ("mixed", "run_local", "run_cloud2", "--resume RUN_DIR"),
    ] {
        let ambiguous = run(sb.grad(u), &["runs", "resume", name]);
        expect(&ambiguous, 5);
        assert!(ambiguous.stderr.contains(newest) && ambiguous.stderr.contains(older));
        let latest = run(
            sb.grad(u),
            &["runs", "resume", name, "--latest", "--max-cost-usd", "5"],
        );
        expect(&latest, 2);
        assert!(
            latest.stderr.contains(newest) && latest.stderr.contains(hint),
            "{}",
            latest.stderr
        );
        for id in [newest, older] {
            assert!(srv.last("POST", &format!("/v1/runs/{id}/resume")).is_none());
        }
    }
    let r = run(sb.grad(u), &["runs", "resume", "run_s2"]);
    expect(&r, 0);
    assert!(r.stdout.contains("next attempt"), "{}", r.stdout);
}

#[test]
fn a_name_several_runs_share_shows_the_newest_and_says_so() {
    let dup = "run support-sft is already running (run_old); this starts a second one.";
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/runs") => Reply::json(
            200,
            json!({"data": [
                run_obj("run_new", "dup", "queued"),
                run_obj("run_old", "dup", "completed"),
                run_obj("run_solo", "solo", "running"),
            ], "next_cursor": null}),
        ),
        ("GET", "/v1/runs/run_new/checkpoints") => {
            Reply::json(200, json!({"data": [], "next_cursor": null}))
        }
        ("GET", _) => Reply::problem(404, "run_not_found", "no such run"),
        ("POST", "/v1/runs") => {
            let mut run = run_obj("run_2", "support-sft", "queued");
            run["warnings"] = json!([dup]);
            Reply::json(202, run)
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });
    let sb = Sandbox::new("dup-names");
    let u = Some(srv.url.as_str());
    let note = "2 runs match 'dup'; showing the newest (run_new). Pass a run id to choose.";
    for args in [
        &["runs", "inspect", "dup"][..],
        &["runs", "checkpoints", "dup"][..],
    ] {
        let r = run(sb.grad(u), args);
        expect(&r, 0);
        assert!(r.stderr.contains(note), "{:?}: {}", args, r.stderr);
    }
    assert!(srv.last("GET", "/v1/runs/run_new/checkpoints").is_some());
    let r = run(sb.grad(u), &["--json", "runs", "inspect", "dup"]);
    expect(&r, 0);
    let j = r.json();
    assert_eq!(j["data"]["id"], "run_new");
    assert_eq!(j["warnings"], json!([note]));
    // One run with the name: nothing to say.
    let r = run(sb.grad(u), &["--json", "runs", "inspect", "solo"]);
    expect(&r, 0);
    assert!(r.json().get("warnings").is_none());

    // grad train warns about a queued or running run with the same name, but starts it.
    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "support",
            "--name",
            "support-sft",
            "--recipe",
            "sft",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stderr.contains(&format!("warning: {}", dup)),
        "{}",
        r.stderr
    );
    assert!(r.stdout.contains("Started run run_2"), "{}", r.stdout);
    let r = run(
        sb.grad(u),
        &[
            "--json",
            "train",
            "--dataset",
            "support",
            "--name",
            "support-sft",
            "--recipe",
            "sft",
        ],
    );
    expect(&r, 0);
    assert_eq!(r.json()["warnings"], json!([dup]));
}

// ---------------------------------------------------------------- data

#[test]
fn import_uploads_streams_and_waits() {
    let srv = api();
    let sb = Sandbox::new("import");
    let content = "{\"messages\": []}\n".repeat(100);
    std::fs::write(sb.path("support_traces.jsonl"), &content).unwrap();
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "datasets",
            "import",
            "file",
            "./support_traces.jsonl",
            "--dataset",
            "support-prod",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("✓ Dataset support-prod ready"),
        "{}",
        r.stdout
    );
    assert!(
        r.stdout.contains("4,820 imported · 2 dropped"),
        "{}",
        r.stdout
    );
    assert!(r.stdout.contains("v3"), "{}", r.stdout);
    assert!(r.stdout.contains("line 7: invalid JSON"));
    let put = srv.last("PUT", "/blobs/uploads/up_1").unwrap();
    assert_eq!(put.body, content.as_bytes());
    assert!(put.header("authorization").is_none());
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "datasets",
            "import",
            "file",
            "./support_traces.jsonl",
            "--format",
            "otel",
            "--dataset",
            "support-prod",
            "--json",
            "--no-wait",
        ],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["status"], "queued");
    let imp = srv
        .last("POST", "/v1/datasets/support-prod/imports")
        .unwrap()
        .json();
    assert_eq!(imp["connector"], "otel");
    assert!(imp["source"].get("format").is_none());
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "datasets",
            "import",
            "file",
            "./missing.jsonl",
            "--dataset",
            "x",
        ],
    );
    expect(&r, 2);
    let r = run(sb.grad(Some(&srv.url)), &["datasets", "imports", "list"]);
    expect(&r, 0);
    let r = run(
        sb.grad(Some(&srv.url)),
        &["datasets", "imports", "get", "imp_1"],
    );
    expect(&r, 0);
    let r = run(
        sb.grad(Some(&srv.url)),
        &["datasets", "imports", "wait", "imp_1"],
    );
    expect(&r, 0);
}

#[test]
fn datasets_commands() {
    let srv = api();
    let sb = Sandbox::new("datasets");
    let u = Some(srv.url.as_str());
    let mut s = String::new();
    for i in 0..2500 {
        s.push_str(&format!(
            "{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}\"}}]}}\n",
            i
        ));
    }
    std::fs::write(sb.path("train.jsonl"), &s).unwrap();
    let r = run(
        sb.grad(u),
        &["datasets", "push", "support-sft", "./train.jsonl"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.count("POST", "/v1/uploads"),
        1,
        "2,500 records stage one gzipped JSONL upload"
    );
    assert_eq!(
        srv.count("POST", "/v1/datasets/support-sft/records"),
        1,
        "2,500 records commit in one atomic dataset version"
    );
    let commit = srv
        .last("POST", "/v1/datasets/support-sft/records")
        .unwrap()
        .json();
    assert_eq!(commit["format"], "jsonl.gz");
    assert!(commit["upload_id"].as_str().is_some_and(|s| !s.is_empty()));
    std::fs::write(sb.path("bad.jsonl"), "{\"a\": 1}\nnot json\n").unwrap();
    let r = run(
        sb.grad(u),
        &["datasets", "push", "support-sft", "./bad.jsonl"],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("line 2"), "{}", r.stderr);
    let r = run(sb.grad(u), &["datasets", "list"]);
    expect(&r, 0);
    assert!(r.stdout.contains("4,820"));
    let r = run(sb.grad(u), &["datasets", "get", "support-prod"]);
    expect(&r, 0);
    let r = run(sb.grad(u), &["datasets", "create", "new-ds"]);
    expect(&r, 0);
    let r = run(
        sb.grad(u),
        &["datasets", "records", "support-prod", "--limit", "1"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("rec_1"));
    assert!(srv
        .last("GET", "/v1/datasets/support-prod/records")
        .unwrap()
        .query()
        .contains("limit=1"));
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "render",
            "support-sft",
            "--model",
            "qwen/qwen3-8b",
            "--limit",
            "3",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("TRAIN │ hello"), "{}", r.stdout);
    let r = run(
        sb.grad(u),
        &["datasets", "render", "support-sft", "--thinking", "off"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-sft/render")
            .unwrap()
            .json()["thinking"],
        "off"
    );
    let r = run(
        sb.grad(u),
        &["datasets", "render", "support-sft", "--limit", "99"],
    );
    expect(&r, 2);
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "import",
            "hf",
            "HuggingFaceH4/ultrachat_200k",
            "--split",
            "train_sft",
            "--limit",
            "2000",
            "--name",
            "ultrachat",
            "--column",
            "messages=messages",
            "--no-wait",
        ],
    );
    expect(&r, 0);
    let body = srv
        .last("POST", "/v1/datasets/ultrachat/imports")
        .unwrap()
        .json();
    assert_eq!(
        body,
        json!({"source": {"kind": "hf", "repo": "HuggingFaceH4/ultrachat_200k", "split": "train_sft", "columns": {"messages": "messages"}, "limit": 2000}})
    );
    let r = run(
        sb.grad(u),
        &["datasets", "import", "hf", "o/r", "--column", "nope=x"],
    );
    expect(&r, 2);
}

// ---------------------------------------------------------------- integrations & sources

fn source_obj() -> Value {
    json!({
        "id": "src_01J9X", "workspace_id": "ws", "dataset": "support-prod",
        "provider": {"kind": "langfuse", "integration": "langfuse",
                     "project": null, "filters": {}},
        "schedule": "*/15 * * * *", "next_sync_at": "2026-11-27T12:15:00.000Z",
        "last_synced_at": "2026-11-27T12:00:41.000Z",
        "last_sync": {"import_id": "imp_7c1d", "status": "completed", "full": false,
                      "dataset_version": 3, "error": null,
                      "created_at": "2026-11-27T12:00:00.000Z", "finished_at": "2026-11-27T12:00:41.000Z"},
        "created_at": "2026-11-27T11:00:00.000Z", "updated_at": "2026-11-27T12:00:41.000Z"
    })
}

fn sources_api() -> MockServer {
    let polls = Arc::new(AtomicUsize::new(0));
    MockServer::start(move |r| {
        let integration = |name: &str, status: &str| {
            json!({"id": "int_0123456789abcdef01234567", "workspace_id": "ws", "name": name,
                   "provider": if name.starts_with("hf") { "huggingface" } else { "langfuse" },
                   "host": "https://cloud.langfuse.com", "status": status,
                   "last_error": if status == "failing" { json!("langfuse: 401 Unauthorized") } else { Value::Null },
                   "last_checked_at": if status == "pending" { Value::Null } else { json!("2026-11-27T11:05:00.000Z") },
                   "used_by": {"count": 0, "sources": [], "imports": [], "runs": []},
                   "created_at": "2026-11-27T11:00:00.000Z", "updated_at": "2026-11-27T11:00:00.000Z"})
        };
        let job = |status: &str| {
            json!({"id": "imp_7c1d", "dataset": "support-prod", "status": status,
                                        "connector": "auto", "imported_count": 4, "dropped_count": 0,
                                        "dataset_version": 3, "source": {"kind": "provider"}})
        };
        match (r.method.as_str(), r.path()) {
            ("POST", "/v1/integrations") => {
                let name = r.json()["name"].as_str().unwrap_or("langfuse").to_string();
                Reply::json(201, integration(&name, "pending"))
            }
            ("POST", "/v1/integrations/langfuse/test") => {
                Reply::json(200, integration("langfuse", "active"))
            }
            ("POST", "/v1/integrations/bad/test") => {
                Reply::json(200, integration("bad", "failing"))
            }
            ("GET", "/v1/integrations/langfuse") => {
                Reply::json(200, integration("langfuse", "active"))
            }
            ("GET", "/v1/integrations/hf") => Reply::json(200, integration("hf", "active")),
            ("PATCH", "/v1/integrations/langfuse") | ("PATCH", "/v1/integrations/hf") => {
                let name = r.path().trim_start_matches("/v1/integrations/").to_string();
                Reply::json(200, integration(&name, "pending"))
            }
            ("GET", "/v1/integrations") => Reply::json(
                200,
                json!({"data": [integration("langfuse", "active"), integration("bad", "failing")],
                       "next_cursor": null}),
            ),
            ("DELETE", "/v1/integrations/langfuse") => Reply::bytes(204, vec![], vec![]),
            ("DELETE", "/v1/integrations/used") => Reply::problem(
                409,
                "integration_in_use",
                "Integration 'used' is used by source src_01J9X; remove it first.",
            ),
            ("GET", "/v1/integrations/used") => {
                let mut i = integration("used", "active");
                i["used_by"] = json!({"count": 2,
                    "sources": [{"id": "src_01J9X", "dataset": "support-prod"}],
                    "imports": [], "runs": [{"id": "run_1", "name": "support-sft"}]});
                Reply::json(200, i)
            }
            ("POST", "/v1/datasets/ambiguous/sources") => Reply::problem(
                422,
                "integration_ambiguous",
                "Several langfuse integrations: langfuse, langfuse-eu. Pass one as integration.",
            ),
            ("POST", "/v1/datasets/none/sources") => Reply::problem(
                422,
                "integration_required",
                "No langfuse integration in this workspace: connect one with 'grad integrations add langfuse'.",
            ),
            ("POST", "/v1/datasets/support-prod/sources") => Reply::json(201, source_obj()),
            ("POST", "/v1/datasets/manual/sources") => {
                let mut s = source_obj();
                s["schedule"] = Value::Null;
                s["last_sync"] = Value::Null;
                Reply::json(201, s)
            }
            ("POST", "/v1/datasets/self-hosted/sources") => Reply::problem(
                501,
                "source_unavailable",
                "The 'gradiated' source is only available on Gradiated Cloud.",
            ),
            ("GET", "/v1/sources") => {
                let mut paused = source_obj();
                paused["id"] = json!("src_paused");
                paused["status"] = json!("paused");
                paused["consecutive_failures"] = json!(10);
                paused["paused_reason"] = json!("10 syncs in a row failed.");
                paused["last_error"] = json!("langfuse: 401 Unauthorized (auth failed for ***)");
                let mut failing = source_obj();
                failing["id"] = json!("src_failing");
                failing["consecutive_failures"] = json!(2);
                failing["last_error"] = json!("x".repeat(80));
                Reply::json(
                    200,
                    json!({"data": [source_obj(), paused, failing], "next_cursor": null}),
                )
            }
            ("POST", "/v1/sources/src_01J9X/sync") => Reply::json(202, job("queued")),
            // An older server: no sync_request, the job's status tells.
            ("POST", "/v1/sources/src_recent/sync") => Reply::json(202, job("completed")),
            ("POST", "/v1/sources/src_old_busy/sync") => Reply::json(202, job("running")),
            ("POST", "/v1/sources/src_busy/sync") => {
                let mut active = job("running");
                active["sync_request"] = json!({"disposition": "active", "retry_after_seconds": null});
                Reply::json(202, active)
            }
            ("GET", "/v1/datasets/support-prod") => Reply::json(
                200,
                json!({"name": "support-prod", "version": 3, "ready_version": 3, "record_count": 4}),
            ),
            ("GET", "/v1/imports/imp_7c1d") => {
                let n = polls.fetch_add(1, Ordering::SeqCst);
                Reply::json(200, job(if n == 0 { "running" } else { "completed" }))
            }
            ("DELETE", "/v1/sources/src_01J9X") => Reply::bytes(204, vec![], vec![]),
            ("GET", "/v1/sources/src_01J9X") | ("PATCH", "/v1/sources/src_01J9X") => {
                let mut s = source_obj();
                s["provider"]["filters"] =
                    json!({"environment": ["production"], "min_score": {"helpfulness": 0.8}});
                s["sample_rate"] = json!(0.1);
                s["max_records_per_day"] = json!(100000);
                s["records_today"] = json!(4200);
                s["version_interval"] = json!(900);
                s["pending_records"] = json!(120);
                Reply::json(200, s)
            }
            ("PATCH", "/v1/sources/src_bad") => Reply::problem(
                422,
                "source_filter_unsupported",
                "The langfuse source has no filter 'tag'.",
            ),
            _ => Reply::problem(404, "not_found", "nope"),
        }
    })
}

#[test]
fn sources_show_and_update_print_the_effective_filters() {
    let srv = sources_api();
    let sb = Sandbox::new("sources-update");
    let u = Some(srv.url.as_str());

    let r = run(sb.grad(u), &["sources", "show", "src_01J9X"]);
    expect(&r, 0);
    for want in [
        r#"environment=["production"] · min_score={"helpfulness":0.8} · 10% sampled · ≤100000/day"#,
        "4200 of 100000 new traces",
        "at most every 900s; 120 records wait for the next",
        "completed (v3)",
    ] {
        assert!(r.stdout.contains(want), "{}", r.stdout);
    }
    let r = run(sb.grad(u), &["sources", "list"]);
    expect(&r, 0);
    assert!(r.stdout.contains("FILTERS"), "{}", r.stdout);

    let r = run(
        sb.grad(u),
        &[
            "sources",
            "update",
            "src_01J9X",
            "--clear-filters",
            "--no-schedule",
            "--max-records-per-day",
            "0",
            "--sample-rate",
            "0.5",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("Updated source src_01J9X"),
        "{}",
        r.stdout
    );
    assert_eq!(
        srv.last("PATCH", "/v1/sources/src_01J9X").unwrap().json(),
        json!({"filters": {}, "schedule": null, "sample_rate": 0.5, "max_records_per_day": null})
    );
    let r = run(sb.grad(u), &["sources", "update", "src_01J9X"]);
    expect(&r, 2);
    assert!(r.stderr.contains("nothing to change"), "{}", r.stderr);
    let r = run(
        sb.grad(u),
        &["sources", "update", "src_bad", "--filter", "tag=prod"],
    );
    expect(&r, 5);
    assert!(r.stderr.contains("no filter 'tag'"), "{}", r.stderr);
}

/// `grad integrations add`, run with a clean environment and these variables.
fn with_env(mut c: Command, vars: &[(&str, &str)]) -> Command {
    for k in [
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
        "HF_TOKEN",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_TOKEN",
    ] {
        c.env_remove(k);
    }
    for (k, v) in vars {
        c.env(k, v);
    }
    c
}

#[test]
fn integrations_add_from_env_then_sources_add_from_it() {
    let srv = sources_api();
    let sb = Sandbox::new("integrations-env");
    let u = Some(srv.url.as_str());
    let env = [
        ("LANGFUSE_PUBLIC_KEY", "pk-lf-fake"),
        ("LANGFUSE_SECRET_KEY", "sk-lf-fake-value"),
    ];

    let r = run(
        with_env(sb.grad(u), &env),
        &["integrations", "add", "langfuse", "--from-env"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json(),
        json!({"provider": "langfuse",
               "credentials": {"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake-value"}})
    );
    assert_eq!(srv.count("POST", "/v1/integrations/langfuse/test"), 1);
    assert!(
        r.stdout.contains("Connected langfuse as langfuse"),
        "{}",
        r.stdout
    );
    assert!(r.stdout.contains("Connection test passed"), "{}", r.stdout);
    assert!(
        r.stdout
            .contains("grad sources add DATASET --from langfuse"),
        "{}",
        r.stdout
    );
    assert!(
        !r.stdout.contains("sk-lf-fake") && !r.stderr.contains("sk-lf-fake"),
        "credentials are never printed: {}{}",
        r.stdout,
        r.stderr
    );

    // The host comes from the provider's own variable; --host wins over it.
    let r = run(
        with_env(
            sb.grad(u),
            &[
                env[0],
                env[1],
                ("LANGFUSE_BASE_URL", "https://langfuse.internal"),
            ],
        ),
        &[
            "integrations",
            "add",
            "langfuse",
            "--from-env",
            "--name",
            "lf-self",
            "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json()["host"],
        "https://langfuse.internal"
    );
    assert_eq!(r.json()["data"]["name"], "lf-self");

    let r = run(
        sb.grad(u),
        &["sources", "add", "support-prod", "--from", "langfuse"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/sources")
            .unwrap()
            .json(),
        json!({"provider": {"integration": "langfuse"}})
    );
    assert!(
        r.stdout.contains("Created source src_01J9X"),
        "{}",
        r.stdout
    );
    assert!(r.stdout.contains("via langfuse"), "{}", r.stdout);

    // A missing variable is named, and nothing is sent.
    let before = srv.count("POST", "/v1/integrations");
    let r = run(
        with_env(sb.grad(u), &[env[0]]),
        &["integrations", "add", "langfuse", "--from-env"],
    );
    expect(&r, 2);
    assert!(
        r.stderr.contains("LANGFUSE_SECRET_KEY is not set"),
        "{}",
        r.stderr
    );
    let r = run(
        with_env(sb.grad(u), &[]),
        &["integrations", "add", "mlflow", "--from-env"],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("--host"), "{}", r.stderr);
    assert_eq!(srv.count("POST", "/v1/integrations"), before);

    // MLflow: the tracking URI is the host; its token is optional.
    let r = run(
        with_env(
            sb.grad(u),
            &[("MLFLOW_TRACKING_URI", "https://mlflow.internal")],
        ),
        &[
            "integrations",
            "add",
            "mlflow",
            "--from-env",
            "--name",
            "mlflow",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json(),
        json!({"provider": "mlflow", "name": "mlflow", "host": "https://mlflow.internal"})
    );
}

#[test]
fn integrations_add_reads_stdin_and_reports_a_failing_test() {
    let srv = sources_api();
    let sb = Sandbox::new("integrations-stdin");
    let u = Some(srv.url.as_str());

    // One-field provider: the bare token.
    let r = run_stdin(
        sb.grad(u),
        &[
            "integrations",
            "add",
            "hf",
            "--name",
            "hf",
            "--credentials-stdin",
        ],
        "hf_fake_token\n",
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json(),
        json!({"provider": "huggingface", "name": "hf", "credentials": {"token": "hf_fake_token"}})
    );

    // A JSON object; the test fails, the integration stays and the exit code is 0.
    let r = run_stdin(
        sb.grad(u),
        &[
            "integrations",
            "add",
            "langfuse",
            "--name",
            "bad",
            "--credentials-stdin",
        ],
        r#"{"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake"}"#,
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json()["credentials"],
        json!({"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake"})
    );
    assert!(
        r.stderr
            .contains("connection test failed for bad: langfuse: 401 Unauthorized"),
        "{}",
        r.stderr
    );
    assert!(!r.stderr.contains("sk-lf-fake"), "{}", r.stderr);

    // Langfuse needs both keys; a field of another provider is refused.
    let before = srv.count("POST", "/v1/integrations");
    for (stdin, want) in [
        ("pk-lf-fake", "several credentials"),
        (r#"{"public_key": "pk"}"#, "needs secret_key"),
        (r#"{"api_key": "x"}"#, "not 'api_key'"),
        ("", "nothing on stdin"),
    ] {
        let r = run_stdin(
            sb.grad(u),
            &["integrations", "add", "langfuse", "--credentials-stdin"],
            stdin,
        );
        expect(&r, 2);
        assert!(r.stderr.contains(want), "{}: {}", want, r.stderr);
    }
    // No terminal and no credential source: nothing to prompt with.
    let r = run(sb.grad(u), &["integrations", "add", "huggingface"]);
    expect(&r, 2);
    assert!(r.stderr.contains("--from-env (HF_TOKEN)"), "{}", r.stderr);
    let r = run(sb.grad(u), &["integrations", "add", "datadog"]);
    expect(&r, 2);
    assert!(r.stderr.contains("unknown provider"), "{}", r.stderr);
    assert_eq!(srv.count("POST", "/v1/integrations"), before);
}

#[test]
fn integrations_list_get_test_update_and_rm() {
    let srv = sources_api();
    let sb = Sandbox::new("integrations");
    let u = Some(srv.url.as_str());

    let r = run(sb.grad(u), &["integrations", "list"]);
    expect(&r, 0);
    for want in ["NAME", "langfuse", "https://cloud.langfuse.com", "failing"] {
        assert!(r.stdout.contains(want), "{}: {}", want, r.stdout);
    }
    assert!(
        r.stdout
            .contains("! bad is failing: langfuse: 401 Unauthorized"),
        "{}",
        r.stdout
    );
    let r = run(sb.grad(u), &["integrations", "list", "--provider", "hf"]);
    expect(&r, 0);
    assert!(srv
        .last("GET", "/v1/integrations")
        .unwrap()
        .query()
        .contains("provider=huggingface"));

    let r = run(sb.grad(u), &["integrations", "get", "used"]);
    expect(&r, 0);
    assert!(
        r.stdout
            .contains("sources src_01J9X (support-prod); runs support-sft (run_1)"),
        "{}",
        r.stdout
    );
    let r = run(sb.grad(u), &["integrations", "get", "langfuse", "--json"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["status"], "active");
    assert!(r.json()["data"].get("credentials").is_none());
    assert!(r.json()["data"].get("allowed_hosts").is_none());

    let r = run(sb.grad(u), &["integrations", "test", "langfuse"]);
    expect(&r, 0);
    assert!(r.stdout.contains("connection test passed"), "{}", r.stdout);
    let r = run(sb.grad(u), &["integrations", "test", "bad", "--json"]);
    expect(&r, 1);
    assert_eq!(r.err_json()["error"]["code"], "integration_failing");
    assert_eq!(r.err_json()["error"]["details"]["status"], "failing");

    // Rotation sends only the fields given.
    let r = run_stdin(
        sb.grad(u),
        &["integrations", "update", "langfuse", "--credentials-stdin"],
        r#"{"secret_key": "sk-lf-rotated"}"#,
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("PATCH", "/v1/integrations/langfuse")
            .unwrap()
            .json(),
        json!({"credentials": {"secret_key": "sk-lf-rotated"}})
    );
    assert!(
        r.stdout.contains("its paused sources resume"),
        "{}",
        r.stdout
    );
    let r = run(
        with_env(sb.grad(u), &[("LANGFUSE_SECRET_KEY", "sk-lf-env")]),
        &["integrations", "update", "langfuse", "--from-env"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("PATCH", "/v1/integrations/langfuse")
            .unwrap()
            .json(),
        json!({"credentials": {"secret_key": "sk-lf-env"}})
    );
    let r = run_stdin(
        sb.grad(u),
        &["integrations", "update", "hf", "--credentials-stdin"],
        "hf_rotated\n",
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("PATCH", "/v1/integrations/hf").unwrap().json(),
        json!({"credentials": {"token": "hf_rotated"}})
    );
    let r = run(
        sb.grad(u),
        &[
            "integrations",
            "update",
            "langfuse",
            "--host",
            "https://eu.cloud.langfuse.com",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("PATCH", "/v1/integrations/langfuse")
            .unwrap()
            .json(),
        json!({"host": "https://eu.cloud.langfuse.com"})
    );
    let patches = srv.count("PATCH", "/v1/integrations/langfuse");
    let r = run(sb.grad(u), &["integrations", "update", "langfuse"]);
    expect(&r, 2);
    assert!(r.stderr.contains("nothing to change"), "{}", r.stderr);
    assert_eq!(srv.count("PATCH", "/v1/integrations/langfuse"), patches);

    let r = run(sb.grad(u), &["integrations", "rm", "langfuse"]);
    expect(&r, 0);
    assert_eq!(srv.count("DELETE", "/v1/integrations/langfuse"), 1);
    let r = run(sb.grad(u), &["integrations", "rm", "used"]);
    expect(&r, 5);
    assert!(
        r.stderr
            .contains("used is used by: sources src_01J9X (support-prod)"),
        "{}",
        r.stderr
    );
    let r = run(sb.grad(u), &["integrations", "delete", "used", "--json"]);
    expect(&r, 5);
    let err = r.err_json();
    assert_eq!(err["error"]["code"], "integration_in_use");
    assert_eq!(err["error"]["details"]["used_by"]["count"], 2);
    assert_eq!(
        err["error"]["details"]["used_by"]["sources"][0]["id"],
        "src_01J9X"
    );
}

fn usage_row(kind: &str, ref_id: &str, name: Option<&str>, tokens: u64) -> Value {
    json!({"id": "use_1", "kind": kind, "ref_id": ref_id, "ref_name": name, "run_id": null,
        "attempt": 2, "tokens_from": 0, "tokens_through": tokens, "tokens": tokens,
        "cost_usd": 0.000084, "price_version": "catalog@1", "billed_by": "grad", "idempotency_key": "k",
        "created_at": "2026-11-27T04:35:21.351Z"})
}

fn usage_api() -> MockServer {
    MockServer::start(|r| match r.path() {
        "/v1/usage/summary" => {
            let grouped = r.query().contains("group_by=day");
            let empty = r.query().contains("from=2025-01-01");
            Reply::json(
                200,
                json!({"from": "2026-11-01T00:00:00.000Z", "to": "2026-12-01T00:00:00.000Z",
                    "cost_usd": if empty { 0.0 } else { 12.5 }, "tokens": if empty { 0 } else { 2_400_000 },
                    "records": if empty { 0 } else { 7 },
                    "by_kind": [{"kind": "training", "cost_usd": 10.0, "tokens": 2_000_000, "records": 4},
                                {"kind": "labeling", "cost_usd": 2.5, "tokens": 400_000, "records": 3}],
                    "top_runs": [{"id": "run_abc", "name": "support-sft", "kind": "training", "cost_usd": 10.0, "tokens": 2_000_000}],
                    "top_evals": [{"id": "eval_lbl", "name": "support-router-labels", "kind": "labeling", "cost_usd": 2.5, "tokens": 400_000}],
                    "group_by": if grouped { json!("day") } else { Value::Null },
                    "groups": if grouped { json!([{"key": "2026-11-02", "cost_usd": 12.5, "tokens": 2_400_000, "records": 7}]) } else { json!([]) }}),
            )
        }
        "/v1/usage" => Reply::json(
            200,
            json!({"data": [usage_row("training", "run_abc", Some("support-sft"), 84),
                            usage_row("scoring", "eval_sc", None, 12)],
                   "next_cursor": if r.query().contains("limit=2") { json!("c2") } else { Value::Null }}),
        ),
        "/v1/runs" => Reply::json(
            200,
            json!({"data": [{"id": "run_new", "name": "support-sft", "status": "completed"},
                            {"id": "run_old", "name": "support-sft", "status": "completed"},
                            {"id": "run_other", "name": "other", "status": "completed"}],
                   "next_cursor": null}),
        ),
        "/v1/evals" => Reply::json(
            200,
            json!({"data": [{"id": "eval_new", "name": "nightly", "status": "completed"},
                            {"id": "eval_old", "name": "nightly", "status": "completed"},
                            {"id": "eval_one", "name": "weekly", "status": "completed"}], "next_cursor": null}),
        ),
        p if p.starts_with("/v1/runs/") => Reply::json(
            404,
            json!({"type": "about:blank", "title": "Not Found", "status": 404, "code": "not_found", "detail": "no such run"}),
        ),
        other => panic!("unexpected {}", other),
    })
}

#[test]
fn usage_summary_breaks_down_the_period() {
    let srv = usage_api();
    let sb = Sandbox::new("usage");
    let r = run(sb.grad(Some(&srv.url)), &["usage"]);
    expect(&r, 0);
    assert_eq!(srv.last("GET", "/v1/usage/summary").unwrap().query(), "");
    for want in [
        "Usage 2026-11-01 00:00 to 2026-12-01 00:00 UTC: $12.50 · 2,400,000 tokens · 7 billed rows",
        "KIND      COST    TOKENS     ROWS",
        "training  $10.00  2,000,000  4",
        "Top runs",
        "support-sft  run_abc  training  $10.00  2,000,000",
        "Top evals",
        "support-router-labels  eval_lbl  labeling  $2.50  400,000",
    ] {
        assert!(
            r.stdout.contains(want),
            "missing {:?} in\n{}",
            want,
            r.stdout
        );
    }

    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "usage",
            "--by",
            "day",
            "--from",
            "2026-11-01",
            "--to",
            "2026-11-30T12:00:00Z",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("GET", "/v1/usage/summary").unwrap().query(),
        "from=2026-11-01&to=2026-11-30T12%3A00%3A00Z&group_by=day"
    );
    assert!(
        r.stdout.contains("DAY         COST    TOKENS     ROWS"),
        "{}",
        r.stdout
    );
    assert!(
        r.stdout.contains("2026-11-02  $12.50  2,400,000  7"),
        "{}",
        r.stdout
    );
    assert!(!r.stdout.contains("Top runs"), "{}", r.stdout);

    let r = run(
        sb.grad(Some(&srv.url)),
        &["usage", "--json", "--from", "2025-01-01"],
    );
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["records"], 0);
    assert_eq!(v["data"]["from"], "2026-11-01T00:00:00.000Z");
    let r = run(sb.grad(Some(&srv.url)), &["usage", "--from", "2025-01-01"]);
    assert!(
        r.stdout.contains("Nothing billed in this period."),
        "{}",
        r.stdout
    );

    let before = srv.requests().len();
    for bad in [
        &["usage", "--from", "2026-02-30"][..],
        &["usage", "--to", "11/30/2026"],
        &["usage", "list", "--from", "yesterday"],
        &["usage", "--by", "hour"],
        &["usage", "list", "--kind", "gpu"],
    ] {
        let r = run(sb.grad(Some(&srv.url)), bad);
        expect(&r, 2);
    }
    let r = run(
        sb.grad(Some(&srv.url)),
        &["--json", "usage", "--from", "2026-13-01"],
    );
    expect(&r, 2);
    let e = r.err_json();
    assert_eq!(e["error"]["code"], "usage_error");
    assert!(
        e["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--from '2026-13-01' is not a date (YYYY-MM-DD)"),
        "{}",
        e
    );
    assert_eq!(
        srv.requests().len(),
        before,
        "bad dates are refused before any request"
    );
}

#[test]
fn usage_list_filters_and_resolves_names() {
    let srv = usage_api();
    let sb = Sandbox::new("usage-list");
    let r = run(sb.grad(Some(&srv.url)), &["usage", "list"]);
    expect(&r, 0);
    for want in [
        "TIME              KIND      RUN/EVAL               ATTEMPT  TOKENS  COST",
        "2026-11-27 04:35  training  support-sft (run_abc)  2        84      $0.0001",
        "2026-11-27 04:35  scoring   eval_sc                2        12      $0.0001",
    ] {
        assert!(
            r.stdout.contains(want),
            "missing {:?} in\n{}",
            want,
            r.stdout
        );
    }

    // A name several runs share: the newest, with a note.
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "usage",
            "list",
            "--run",
            "support-sft",
            "--kind",
            "labeling",
            "--from",
            "2026-11-01",
            "--limit",
            "2",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stderr.contains(
            "warning: 2 runs match 'support-sft'; showing the newest (run_new). Pass a run id to choose."
        ),
        "{}",
        r.stderr
    );
    assert!(r.stderr.contains("more: --cursor c2"), "{}", r.stderr);
    assert_eq!(
        srv.last("GET", "/v1/usage").unwrap().query(),
        "limit=2&from=2026-11-01&run_id=run_new&kind=labeling"
    );

    let r = run(
        sb.grad(Some(&srv.url)),
        &["usage", "list", "--eval", "weekly", "--to", "2026-11-30"],
    );
    expect(&r, 0);
    assert!(!r.stderr.contains("match"), "{}", r.stderr);
    assert_eq!(
        srv.last("GET", "/v1/usage").unwrap().query(),
        "to=2026-11-30&eval_id=eval_one"
    );
    let r = run(
        sb.grad(Some(&srv.url)),
        &["--json", "usage", "list", "--eval", "nightly"],
    );
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(
        v["warnings"][0],
        "2 evals match 'nightly'; showing the newest (eval_new). Pass an eval id to choose."
    );
    assert_eq!(
        srv.last("GET", "/v1/usage").unwrap().query(),
        "eval_id=eval_new"
    );
    // The server narrows evals by name; the CLI keeps exact matches.
    let listed = srv.last("GET", "/v1/evals").unwrap().query().to_string();
    assert!(listed.contains("q=nightly"), "{}", listed);

    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "usage",
            "list",
            "--run",
            "run_direct",
            "--eval",
            "eval_direct",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("GET", "/v1/usage").unwrap().query(),
        "run_id=run_direct&eval_id=eval_direct"
    );

    let r = run(
        sb.grad(Some(&srv.url)),
        &["usage", "list", "--eval", "missing"],
    );
    expect(&r, 4);
    assert!(
        r.stderr.contains("no eval with id or name 'missing'"),
        "{}",
        r.stderr
    );
    assert!(r.stderr.contains("grad evals list"), "{}", r.stderr);

    let r = run(sb.grad(Some(&srv.url)), &["usage", "list", "--json"]);
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["data"][0]["kind"], "training");
    assert_eq!(v["data"]["data"][0]["ref_name"], "support-sft");
}

#[test]
fn source_repair_replay_and_feedback_counts() {
    let srv = MockServer::start(|r| {
        let job = json!({
            "id": "imp_feedback", "status": "completed", "dataset": "support-prod",
            "dataset_version": 3, "imported_count": 0, "source": {"kind": "provider", "provider": "langfuse"},
            "sync": {"fetched_traces": 0, "fetched_scores": 1, "new_rows": 0, "updated_rows": 1,
                     "filtered_rows": 0, "deferred_rows": 0, "sampled_out_rows": 0, "capped_rows": 0,
                     "error_count": 0, "from": "2026-11-25T00:00:00Z", "to": "2026-11-26T00:00:00Z",
                     "reconciled_from": null, "checkpoint": {}, "has_more": false},
        });
        match (r.method.as_str(), r.path()) {
            ("POST", "/v1/sources/src_sync/sync") => {
                let mut result = job;
                result["sync_request"] =
                    json!({"disposition": "reused", "retry_after_seconds": 18});
                Reply::json(202, result)
            }
            ("GET", "/v1/imports/imp_feedback") => Reply::json(200, job),
            ("GET", "/v1/datasets/support-prod") => Reply::json(
                200,
                json!({"name": "support-prod", "version": 3, "ready_version": 3}),
            ),
            _ => Reply::problem(404, "not_found", "nope"),
        }
    });
    let sb = Sandbox::new("source-repair");
    let url = Some(srv.url.as_str());
    let from = "2026-11-25T00:00:00Z";
    let to = "2026-11-26T00:00:00Z";
    let r = run(
        sb.grad(url),
        &[
            "sources", "sync", "src_sync", "--from", from, "--to", to, "--wait", "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/sources/src_sync/sync")
            .unwrap()
            .json(),
        json!({"full": false, "from": from, "to": to})
    );
    assert_eq!(r.json()["data"]["sync_request"]["retry_after_seconds"], 18);
    assert_eq!(r.json()["data"]["sync"]["updated_rows"], 1);

    let r = run(sb.grad(url), &["sources", "sync", "src_sync", "--replay"]);
    expect(&r, 0);
    assert!(r.stdout.contains("Retry in 18s"));
    assert_eq!(
        srv.last("POST", "/v1/sources/src_sync/sync")
            .unwrap()
            .json(),
        json!({"full": false, "replay": true})
    );

    let r = run(
        sb.grad(url),
        &["datasets", "imports", "get", "imp_feedback"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("0 new, 1 updated (version 3)"));
    assert!(r.stdout.contains("0 traces, 1 scores"));
    let r = run(
        sb.grad(url),
        &["sources", "sync", "src_sync", "--from", from],
    );
    expect(&r, 2);
    assert_eq!(srv.count("POST", "/v1/sources/src_sync/sync"), 2);
}

#[test]
fn source_sync_wait_waits_for_its_job_and_points_at_follow_up_syncs() {
    let srv = MockServer::start(|r| {
        let job = |id: &str, has_more: bool, capped: i64| {
            json!({
                "id": id, "status": "completed", "dataset": "support-prod",
                "dataset_version": 3, "imported_count": 1,
                "source": {"kind": "provider", "provider": "langfuse"},
                "sync": {"fetched_traces": 1, "fetched_scores": 0, "new_rows": 1, "updated_rows": 0,
                         "filtered_rows": 0, "deferred_rows": 0, "sampled_out_rows": 0,
                         "capped_rows": capped, "error_count": 0, "from": null, "to": null,
                         "reconciled_from": null, "checkpoint": {}, "has_more": has_more},
            })
        };
        let queued = |mut job: Value, disposition: &str| {
            job["status"] = json!(if disposition == "active" {
                "running"
            } else {
                "queued"
            });
            job["sync_request"] = json!({"disposition": disposition, "retry_after_seconds": null});
            job
        };
        match (r.method.as_str(), r.path()) {
            ("POST", "/v1/sources/src_more/sync") => {
                Reply::json(202, queued(job("imp_1", true, 0), "queued"))
            }
            ("GET", "/v1/imports/imp_1") => Reply::json(200, job("imp_1", true, 0)),
            ("POST", "/v1/sources/src_capped/sync") => {
                Reply::json(202, queued(job("imp_c", true, 4), "queued"))
            }
            ("GET", "/v1/imports/imp_c") => Reply::json(200, job("imp_c", true, 4)),
            ("POST", "/v1/sources/src_repair/sync") => {
                let mut repair = queued(job("imp_r", true, 4), "queued");
                repair["source"]["from"] = json!("2026-11-25T00:00:00Z");
                Reply::json(202, repair)
            }
            ("POST", "/v1/sources/src_manifest/sync") => {
                let mut manifest = queued(job("imp_m", true, 4), "active");
                manifest["source"]["manifest"] = json!({"key": "m.json", "files": []});
                Reply::json(202, manifest)
            }
            ("GET", "/v1/imports/imp_m") => {
                let mut manifest = job("imp_m", true, 4);
                manifest["source"]["manifest"] = json!({"key": "m.json", "files": []});
                Reply::json(200, manifest)
            }
            ("GET", "/v1/imports/imp_d") => {
                let mut deferred = job("imp_d", false, 0);
                deferred["dataset_version"] = Value::Null;
                deferred["sync"]["deferred_rows"] = json!(3);
                Reply::json(200, deferred)
            }
            ("GET", "/v1/imports/imp_r") => {
                let mut repair = job("imp_r", true, 4);
                repair["source"]["from"] = json!("2026-11-25T00:00:00Z");
                Reply::json(200, repair)
            }
            ("POST", "/v1/sources/src_busy/sync") => {
                Reply::json(202, queued(job("imp_a", false, 0), "active"))
            }
            ("GET", "/v1/imports/imp_a") => Reply::json(200, job("imp_a", false, 0)),
            ("GET", "/v1/datasets/support-prod") => Reply::json(
                200,
                json!({"name": "support-prod", "version": 3, "ready_version": 3}),
            ),
            _ => Reply::problem(404, "not_found", "nope"),
        }
    });
    let sb = Sandbox::new("source-continue");
    let url = Some(srv.url.as_str());

    // The batch stopped early: --wait reports the job it got and where the rest runs.
    let r = run(sb.grad(url), &["sources", "sync", "src_more", "--wait"]);
    expect(&r, 0);
    assert!(r.stderr.contains("follow-up sync jobs"), "{}", r.stderr);
    assert!(
        r.stderr.contains("grad sources get src_more"),
        "{}",
        r.stderr
    );
    let r = run(
        sb.grad(url),
        &["sources", "sync", "src_more", "--wait", "--json"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["id"], "imp_1");
    assert_eq!(r.json()["data"]["sync"]["has_more"], true);

    // Stopped at the record cap: incomplete, but not a failure.
    let r = run(
        sb.grad(url),
        &["sources", "sync", "src_capped", "--wait", "--json"],
    );
    expect(&r, 0);
    let warning = r.json()["warnings"][0].as_str().unwrap().to_string();
    assert!(warning.contains("next UTC day"), "{warning}");
    assert!(warning.contains("next scheduled sync"), "{warning}");
    assert!(
        warning.contains("rerun `grad sources sync src_capped` if it has no schedule"),
        "{warning}"
    );
    // A repair (or full rescan, or replay) the schedule won't resume: repeat it.
    let r = run(
        sb.grad(url),
        &[
            "sources",
            "sync",
            "src_repair",
            "--from",
            "2026-11-25T00:00:00Z",
            "--to",
            "2026-11-26T00:00:00Z",
            "--wait",
            "--json",
        ],
    );
    expect(&r, 0);
    let warning = r.json()["warnings"][0].as_str().unwrap().to_string();
    assert!(warning.contains("repeat the same command"), "{warning}");
    assert!(warning.contains("saved cursor"), "{warning}");
    // A manifest import too; and feedback ahead of its traces waits for them.
    let r = run(
        sb.grad(url),
        &["sources", "sync", "src_manifest", "--wait", "--json"],
    );
    expect(&r, 0);
    let warning = r.json()["warnings"][0].as_str().unwrap().to_string();
    assert!(warning.contains("repeat the same command"), "{warning}");
    let r = run(sb.grad(url), &["datasets", "imports", "get", "imp_d"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("3 records wait for their trace content"),
        "{}",
        r.stdout
    );

    // --full while an incremental sync runs: waits for that one, then says the full one follows.
    let r = run(
        sb.grad(url),
        &["sources", "sync", "src_busy", "--full", "--wait"],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("the full sync is queued to run after it"),
        "{}",
        r.stdout
    );
    assert!(r.stderr.contains("The full sync is queued"), "{}", r.stderr);
    assert_eq!(srv.count("GET", "/v1/sources/src_busy"), 0);
}

#[test]
fn sources_add_list_sync_and_remove() {
    let srv = sources_api();
    let sb = Sandbox::new("sources");
    let u = Some(srv.url.as_str());

    let r = run(
        sb.grad(u),
        &[
            "sources",
            "add",
            "support-prod",
            "--from",
            "langfuse",
            "--schedule",
            "*/15 * * * *",
            "--filter",
            "tags=[\"prod\"]",
            "--filter",
            "has_feedback=true",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("Created source src_01J9X"),
        "{}",
        r.stdout
    );
    assert!(r.stdout.contains("*/15 * * * *"), "{}", r.stdout);
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/sources")
            .unwrap()
            .json(),
        json!({"provider": {"integration": "langfuse",
                            "filters": {"tags": ["prod"], "has_feedback": true}},
               "schedule": "*/15 * * * *"})
    );
    let r = run(
        sb.grad(u),
        &[
            "sources",
            "create",
            "manual",
            "--provider",
            "Braintrust",
            "--project",
            "support-bot",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("grad sources sync src_01J9X"),
        "{}",
        r.stdout
    );
    assert_eq!(
        srv.last("POST", "/v1/datasets/manual/sources")
            .unwrap()
            .json(),
        json!({"provider": {"kind": "braintrust", "project": "support-bot"}})
    );
    let r = run(
        sb.grad(u),
        &["sources", "add", "self-hosted", "--provider", "gradiated"],
    );
    expect(&r, 6);
    assert!(r.stderr.contains("Gradiated Cloud"), "{}", r.stderr);
    // Default resolution: the server's message says what to do.
    let r = run(
        sb.grad(u),
        &["sources", "add", "ambiguous", "--provider", "langfuse"],
    );
    expect(&r, 5);
    assert!(r.stderr.contains("langfuse, langfuse-eu"), "{}", r.stderr);
    let r = run(
        sb.grad(u),
        &["sources", "add", "none", "--provider", "langfuse", "--json"],
    );
    expect(&r, 5);
    assert_eq!(r.err_json()["error"]["code"], "integration_required");
    let r = run(sb.grad(u), &["sources", "add", "d"]);
    expect(&r, 2);
    assert!(r.stderr.contains("--from NAME"), "{}", r.stderr);
    let r = run(
        sb.grad(u),
        &[
            "sources", "add", "d", "--from", "langfuse", "--filter", "nokey",
        ],
    );
    expect(&r, 2);

    let r = run(
        sb.grad(u),
        &["sources", "list", "--dataset", "support-prod"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("completed (v3)"), "{}", r.stdout);
    assert!(r.stdout.contains("active (2 failed)"), "{}", r.stdout);
    assert!(
        r.stdout.contains("langfuse: 401 Unauthorized"),
        "{}",
        r.stdout
    );
    assert!(
        r.stdout.contains(&format!("{}…", "x".repeat(59))),
        "{}",
        r.stdout
    );
    assert!(
        r.stdout
            .contains("! src_paused is paused: 10 syncs in a row failed."),
        "{}",
        r.stdout
    );
    let r = run(sb.grad(u), &["sources", "sync", "src_recent"]);
    expect(&r, 0);
    assert!(r.stdout.contains("Synced recently"), "{}", r.stdout);
    let r = run(sb.grad(u), &["sources", "sync", "src_old_busy"]);
    expect(&r, 0);
    assert!(r.stdout.contains("Already running"), "{}", r.stdout);
    let r = run(sb.grad(u), &["sources", "sync", "src_busy", "--full"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("the full sync is queued to run after it"),
        "{}",
        r.stdout
    );
    assert!(srv
        .last("GET", "/v1/sources")
        .unwrap()
        .query()
        .contains("dataset=support-prod"));

    let r = run(sb.grad(u), &["sources", "sync", "src_01J9X"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("grad datasets imports get imp_7c1d"),
        "{}",
        r.stdout
    );
    assert_eq!(
        srv.last("POST", "/v1/sources/src_01J9X/sync")
            .unwrap()
            .json(),
        json!({"full": false})
    );
    let r = run(
        sb.grad(u),
        &["sources", "sync", "src_01J9X", "--full", "--wait", "--json"],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/sources/src_01J9X/sync")
            .unwrap()
            .json(),
        json!({"full": true})
    );
    assert_eq!(r.json()["data"]["status"], "completed");

    let r = run(sb.grad(u), &["sources", "remove", "src_01J9X"]);
    expect(&r, 0);
    assert_eq!(srv.count("DELETE", "/v1/sources/src_01J9X"), 1);
    let r = run(sb.grad(u), &["sources", "remove", "src_missing"]);
    expect(&r, 4);
}

#[test]
fn hf_import_with_an_integration_sends_its_name() {
    let srv = MockServer::start(|_| {
        Reply::json(
            202,
            json!({"id": "imp_1", "dataset": "gated", "status": "queued"}),
        )
    });
    let sb = Sandbox::new("hf-integration");
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "datasets",
            "import",
            "hf",
            "org/gated",
            "--name",
            "gated",
            "--integration",
            "hf",
            "--no-wait",
        ],
    );
    expect(&r, 0);
    let body = srv
        .last("POST", "/v1/datasets/gated/imports")
        .unwrap()
        .json();
    assert_eq!(body["source"]["integration"], "hf");
    assert!(body["source"].get("secret").is_none());
}

// ---------------------------------------------------------------- artifacts & serving

#[test]
fn artifacts_download_omits_unspecified_serving_settings() {
    let bundle = mock::bundle_with(&[("adapter_config.json", b"{}")], None, |m| {
        m.insert("base_model_ref".into(), "legacy/base".into());
        m.insert("base_model_revision".into(), serde_json::Value::Null);
    });
    let srv = MockServer::start(move |_| {
        Reply::bytes(
            200,
            vec![("x-artifact-sha256", mock::sha256_hex(&bundle))],
            bundle.clone(),
        )
    });
    let sb = Sandbox::new("download-legacy");
    let r = run(
        sb.grad(Some(&srv.url)),
        &["artifacts", "download", "legacy", "--output", "adapter"],
    );
    expect(&r, 0);
    assert!(r
        .stdout
        .contains("vllm serve legacy/base \\\n    --enable-lora"));
    assert!(r
        .stdout
        .trim_end()
        .ends_with("--lora-modules legacy=adapter"));
    assert!(!r.stdout.contains("--default-chat-template-kwargs"));
}

#[test]
fn artifacts_download_extracts_a_verified_peft_directory() {
    let bundle = mock::bundle_with(
        &[
            (
                "adapter_config.json",
                b"{\"peft_type\": \"LORA\", \"r\": 64}",
            ),
            ("adapter_model.safetensors", &[1u8; 4096]),
        ],
        None,
        |m| {
            m.insert("base_model".into(), "qwen/qwen3-8b".into());
            m.insert("base_model_repo".into(), "Qwen/Qwen3-8B".into());
            m.insert("base_model_revision".into(), "a".repeat(40).into());
            m.insert("thinking".into(), "off".into());
        },
    );
    let sha = mock::sha256_hex(&bundle);
    let b2 = bundle.clone();
    let srv = MockServer::start(move |r| {
        if r.path() == "/v1/artifacts/fast-diff-merge%40latest/download" {
            Reply::bytes(
                200,
                vec![
                    ("x-artifact-sha256", sha.clone()),
                    ("content-type", "application/octet-stream".into()),
                ],
                b2.clone(),
            )
        } else if r.path() == "/v1/artifacts/tampered/download" {
            Reply::bytes(200, vec![("x-artifact-sha256", "0".repeat(64))], b2.clone())
        } else {
            handler(r)
        }
    });
    let sb = Sandbox::new("download");
    let u = Some(srv.url.as_str());
    let r = run(
        sb.grad(u),
        &[
            "artifacts",
            "download",
            "fast-diff-merge@latest",
            "--output",
            "./fast-diff-merge",
        ],
    );
    expect(&r, 0);
    assert!(sb.path("fast-diff-merge/adapter_config.json").is_file());
    assert!(sb
        .path("fast-diff-merge/adapter_model.safetensors")
        .is_file());
    #[cfg(unix)]
    {
        let exported = run(
            native_command(&sb, u),
            &[
                "artifacts",
                "export",
                "fast-diff-merge@latest",
                "--format",
                "peft_dir",
                "--output",
                "adapter",
            ],
        );
        expect(&exported, 0);
        assert!(exported.stdout.contains("export  adapter"));
    }
    let (_, command) = r.stdout.split_once("\nServe it:\n").unwrap();
    assert_eq!(
        command.trim_end(),
        format!(
            r#"  vllm serve Qwen/Qwen3-8B \
    --revision {} \
    --enable-lora \
    --max-lora-rank 64 \
    --lora-modules fast-diff-merge=./fast-diff-merge \
    --default-chat-template-kwargs '{{"enable_thinking":false}}'"#,
            "a".repeat(40)
        )
    );
    // Second time: refuses the non-empty directory (exit 2) unless --force.
    let r = run(
        sb.grad(u),
        &[
            "artifacts",
            "download",
            "fast-diff-merge@latest",
            "--output",
            "./fast-diff-merge",
        ],
    );
    expect(&r, 2);
    let r = run(
        sb.grad(u),
        &[
            "artifacts",
            "download",
            "fast-diff-merge@latest",
            "--output",
            "./fast-diff-merge",
            "--force",
            "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["files"].as_object().unwrap().len(), 2);
    // --out stays as an alias that keeps the archive.
    let r = run(
        sb.grad(u),
        &[
            "artifacts",
            "download",
            "fast-diff-merge@latest",
            "--out",
            "./a.grad.tar.gz",
        ],
    );
    expect(&r, 0);
    assert_eq!(std::fs::read(sb.path("a.grad.tar.gz")).unwrap(), bundle);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(sb.path("victim"), sb.path("link.tgz")).unwrap();
        let r = run(
            sb.grad(u),
            &[
                "artifacts",
                "download",
                "fast-diff-merge@latest",
                "--archive",
                "./link.tgz",
                "--force",
            ],
        );
        expect(&r, 2);
        assert!(!sb.path("victim").exists());
    }
    let r = run(
        sb.grad(u),
        &["artifacts", "download", "tampered", "--output", "./t"],
    );
    expect(&r, 1);
    assert!(r.stderr.contains("expected"), "{}", r.stderr);
    assert!(!sb.path("t").exists());
    let r = run(
        sb.grad(u),
        &["artifacts", "download", "fast-diff-merge@latest"],
    );
    expect(&r, 2);
    let r = run(sb.grad(u), &["artifacts", "list"]);
    expect(&r, 0);
    assert!(r.stdout.contains("support-router@2026-11-26-1"));
    let r = run(
        sb.grad(u),
        &["artifacts", "inspect", "support-router@latest", "--json"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["id"], "art_1");
}

#[test]
fn artifact_upload_import_delete_and_keys() {
    let srv = api();
    let sb = Sandbox::new("serve");
    let u = Some(srv.url.as_str());
    std::fs::create_dir_all(sb.path("My LoRA")).unwrap();
    std::fs::write(sb.path("My LoRA/adapter_config.json"), "{}").unwrap();
    let r = run(
        sb.grad(u),
        &[
            "artifacts",
            "upload",
            "My LoRA",
            "--base",
            "test/tiny-qwen3",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("✓ Registered artifact"), "{}", r.stdout);
    assert!(r.stdout.contains("source"), "{}", r.stdout);
    assert_eq!(
        srv.last("POST", "/v1/uploads").unwrap().json()["purpose"],
        "artifact_import"
    );
    assert_eq!(
        srv.last("POST", "/v1/artifact-imports").unwrap().json(),
        json!({"source": {"kind": "upload", "upload_id": "up_1"}, "base_model": "test/tiny-qwen3", "format": "peft_lora", "name": "my-lora"})
    );
    let r = run(
        sb.grad(u),
        &[
            "--json",
            "artifacts",
            "import",
            "hf://acme/lora@main",
            "--base",
            "test/tiny-qwen3",
            "--no-wait",
        ],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["id"], "imp_9");
    let r = run(sb.grad(u), &["artifacts", "import-status", "imp_9"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("completed") && r.stdout.contains("art_1"),
        "{}",
        r.stdout
    );
    let r = run(
        sb.grad(u),
        &["artifacts", "import", "hf://../x", "--base", "b"],
    );
    expect(&r, 2);
    let r = run(sb.grad(u), &["artifacts", "delete", "art_1"]);
    expect(&r, 2);

    let r = run(
        sb.grad(u),
        &["--json", "keys", "create", "--name", "ci-nightly"],
    );
    expect(&r, 0);
    snapshot("keys_create", &normalize(&r.json(), &srv.url, &sb.dir));
    assert_eq!(
        srv.last("POST", "/v1/keys").unwrap().json(),
        json!({"name": "ci-nightly"}),
        "no scopes: the server makes a full-access key"
    );
    let r = run(
        sb.grad(u),
        &["keys", "create", "--name", "x", "--expires-in", "30d"],
    );
    expect(&r, 0);
    assert_eq!(
        r.stdout.trim(),
        "grad_abcdefghijklmnop",
        "stdout is only the secret, shown once"
    );
    assert!(r.stderr.contains("shown only once"), "{}", r.stderr);
    let at = srv.last("POST", "/v1/keys").unwrap().json()["expires_at"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(at.ends_with('Z') && at.len() == 20, "{at}");
    for bad in ["30", "0d", "1w", "1.5d", "d"] {
        let r = run(
            sb.grad(u),
            &["keys", "create", "--name", "x", "--expires-in", bad],
        );
        expect(&r, 2);
        assert!(r.stderr.contains("--expires-in"), "{}", r.stderr);
    }
    let r = run(sb.grad(u), &["keys", "list"]);
    expect(&r, 0);
    assert!(r.stdout.contains("key_1"));
    let r = run(sb.grad(u), &["keys", "revoke", "key_1"]);
    expect(&r, 0);
}

#[test]
fn dataset_drilldown_preserves_json_and_pins_the_record_version() {
    let dataset = json!({
        "id": "ds_123", "workspace_id": "ws_1", "name": "support-prod",
        "version": 4, "ready_version": 3, "record_count": 2,
        "created_at": "2026-11-25T09:00:00Z", "updated_at": "2026-11-26T09:00:00Z",
        "metadata": {"view": {"source": "support-unfiltered"}}
    });
    let record = json!({
        "id": "rec_2", "source": "import", "scores": {"resolved": 0.9},
        "state": {"text": "synthetic ticket with private-style content"}
    });
    let metadata = dataset.clone();
    let target = record.clone();
    let srv = MockServer::start(move |request| match request.path() {
        "/v1/datasets/support-prod" => Reply::json(200, metadata.clone()),
        "/v1/datasets/support-prod/versions" => Reply::json(
            200,
            json!({"data": [{"version": 3, "state": "ready", "record_count": 2,
                    "record_count_exact": false, "kind": "sync", "created_at": "2026-11-25T09:00:00Z",
                    "ready_at": "2026-11-25T09:00:01Z", "job_id": "imp_2",
                    "counts": {"new_rows": 0, "updated_rows": 1}}], "next_cursor": null}),
        ),
        "/v1/datasets/support-prod/records" if request.query().contains("id=rec_2") => {
            let mut record = target.clone();
            if request.query().contains("include_raw=true") {
                record["raw"] = json!({"mapper_version": 1, "objects": [{"id": "provider_2"}]});
            }
            Reply::json(
                200,
                json!({"dataset": "support-prod", "version": 3, "total": 1,
                       "data": [record], "next_cursor": null}),
            )
        }
        "/v1/datasets/support-prod/records" if request.query().contains("id=rec_missing") => {
            Reply::json(
                200,
                json!({"dataset": "support-prod", "version": 3, "total": 0,
                                    "data": [], "next_cursor": null}),
            )
        }
        "/v1/datasets/support-prod/records" if request.query().contains("cursor=second") => {
            Reply::json(
                200,
                json!({"dataset": "support-prod", "version": 3, "total": 2,
                       "data": [target.clone()], "next_cursor": null}),
            )
        }
        "/v1/datasets/support-prod/records" => Reply::json(
            200,
            json!({"dataset": "support-prod", "version": 3, "total": 2,
                   "data": [{"id": "rec_1", "metadata": {"source": "braintrust"}}], "next_cursor": "second"}),
        ),
        "/v1/datasets/empty/records" => Reply::json(
            200,
            json!({"dataset": "empty", "version": 0, "total": 0,
                   "data": [], "next_cursor": null}),
        ),
        // An older server ignores `id` and pages from the start.
        "/v1/datasets/legacy/records" if request.query().contains("cursor=second") => Reply::json(
            200,
            json!({"dataset": "legacy", "version": 3, "total": 2,
                       "data": [target.clone()], "next_cursor": null}),
        ),
        "/v1/datasets/legacy/records" => Reply::json(
            200,
            json!({"dataset": "legacy", "version": 3, "total": 2,
                   "data": [{"id": "rec_1"}], "next_cursor": "second"}),
        ),
        _ => Reply::problem(404, "not_found", "nope"),
    });
    let sb = Sandbox::new("dataset-drilldown");
    let url = Some(srv.url.as_str());

    let r = run(sb.grad(url), &["datasets", "get", "support-prod", "--json"]);
    expect(&r, 0);
    assert_eq!(r.json(), json!({"ok": true, "data": dataset}));
    assert_eq!(srv.count("GET", "/v1/datasets/support-prod/records"), 0);

    let r = run(sb.grad(url), &["datasets", "get", "support-prod"]);
    expect(&r, 0);
    assert!(r.stdout.contains("ready version  3"), "{}", r.stdout);
    assert!(r.stdout.contains("support-unfiltered"), "{}", r.stdout);
    assert!(r.stdout.contains("grad datasets versions support-prod"));
    assert!(r
        .stdout
        .contains("grad datasets export support-prod --format csv"));

    let r = run(sb.grad(url), &["datasets", "versions", "support-prod"]);
    expect(&r, 0);
    assert!(r.stdout.contains("imp_2"));
    assert!(r.stdout.contains("~2"));
    let r = run(
        sb.grad(url),
        &["datasets", "versions", "support-prod", "--json"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["data"][0]["counts"]["updated_rows"], 1);

    let r = run(
        sb.grad(url),
        &["datasets", "records", "support-prod", "--json"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["next_cursor"], "second");
    assert_eq!(r.json()["data"]["total"], 2);

    let r = run(
        sb.grad(url),
        &[
            "datasets",
            "records",
            "support-prod",
            "--table",
            "--cursor",
            "second",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("rec_2"));
    assert!(r.stdout.contains("resolved=0.9"));
    assert!(!r.stdout.contains("synthetic ticket"));
    assert!(r
        .stderr
        .contains("grad datasets record support-prod RECORD_ID --version 3"));

    // Records with source only in metadata.source (like provider-synced records) still display SOURCE in --table.
    let r = run(
        sb.grad(url),
        &["datasets", "records", "support-prod", "--table"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("rec_1"));
    assert!(r.stdout.contains("braintrust"), "{}", r.stdout);

    let r = run(
        sb.grad(url),
        &["datasets", "records", "support-prod", "--cursor", "second"],
    );
    expect(&r, 0);
    assert_eq!(
        serde_json::from_str::<Value>(r.stdout.trim()).unwrap(),
        record
    );

    let r = run(
        sb.grad(url),
        &[
            "datasets",
            "record",
            "support-prod",
            "rec_2",
            "--version",
            "3",
            "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        r.json(),
        json!({"ok": true, "data": {
            "dataset": "support-prod", "version": 3, "record": record
        }})
    );
    let request = srv
        .last("GET", "/v1/datasets/support-prod/records")
        .unwrap();
    assert!(request.query().contains("id=rec_2"));
    assert!(request.query().contains("version=3"));
    assert!(!request.query().contains("include_raw"));

    let r = run(
        sb.grad(url),
        &[
            "datasets",
            "record",
            "support-prod",
            "rec_2",
            "--version",
            "3",
            "--raw",
            "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        r.json()["data"]["record"]["raw"]["objects"][0]["id"],
        "provider_2"
    );

    let r = run(
        sb.grad(url),
        &[
            "datasets",
            "record",
            "support-prod",
            "rec_missing",
            "--json",
        ],
    );
    expect(&r, 4);
    assert_eq!(r.err_json()["error"]["code"], "record_not_found");

    let r = run(sb.grad(url), &["datasets", "records", "empty", "--table"]);
    expect(&r, 0);
    assert!(r.stdout.contains("No records in this version."));

    // An older server ignores `id`: the lookup falls back to scanning its pages.
    let r = run(
        sb.grad(url),
        &["datasets", "record", "legacy", "rec_2", "--json"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["record"], record);
    let request = srv.last("GET", "/v1/datasets/legacy/records").unwrap();
    assert!(request.query().contains("cursor=second"));
    assert!(request.query().contains("version=3"));
    // With --raw, every page it scans asks for the raw payloads.
    let r = run(
        sb.grad(url),
        &["datasets", "record", "legacy", "rec_2", "--raw", "--json"],
    );
    expect(&r, 0);
    let request = srv.last("GET", "/v1/datasets/legacy/records").unwrap();
    assert!(request.query().contains("cursor=second"));
    assert!(request.query().contains("include_raw=true"));
    let r = run(
        sb.grad(url),
        &["datasets", "record", "legacy", "rec_9", "--json"],
    );
    expect(&r, 4);
    assert_eq!(r.err_json()["error"]["code"], "record_not_found");
}

#[test]
fn dataset_csv_export_reuses_jsonl_and_preserves_a_complete_record() {
    use std::io::Write;

    let gz = |s: &str| {
        let mut writer = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        writer.write_all(s.as_bytes()).unwrap();
        writer.finish().unwrap()
    };
    let record = json!({"id": "rec_1", "prompt": "Hi, \"there\"\r\n🌱",
                        "state": {"text": "ticket"}, "future_field": [1, 2]});
    let line = record.to_string();
    let good = gz(&format!("{line}\n"));
    let bad = gz("{invalid}\n");
    let srv = MockServer::start(move |r| {
        let host = format!("http://{}", r.header("host").unwrap());
        match (r.method.as_str(), r.path()) {
            ("POST", path) if path.ends_with("/exports") => {
                let dataset = path.split('/').nth(3).unwrap();
                let files = if dataset == "empty" {
                    json!([])
                } else {
                    json!([{"url": format!("{host}/files/{dataset}"), "bytes": 1, "rows": 1}])
                };
                Reply::json(
                    202,
                    json!({"id": "dse_1", "dataset": dataset,
                    "version": 3, "format": "jsonl", "status": "completed", "files": files}),
                )
            }
            ("GET", "/files/support-prod") => Reply::bytes(200, vec![], good.clone()),
            ("GET", "/files/broken") => Reply::bytes(200, vec![], bad.clone()),
            _ => Reply::problem(404, "not_found", "nope"),
        }
    });
    let sb = Sandbox::new("dataset-csv");
    let url = Some(srv.url.as_str());
    let file = sb.path("exports/support.csv");
    let args = [
        "--format",
        "csv",
        "--version",
        "3",
        "-o",
        file.to_str().unwrap(),
        "--json",
    ];
    let r = run(
        sb.grad(url),
        &[&["datasets", "export", "support-prod"][..], &args].concat(),
    );
    expect(&r, 0);
    assert_eq!(
        r.json()["data"],
        json!({"dataset": "support-prod", "format": "csv", "path": file})
    );
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/exports")
            .unwrap()
            .json(),
        json!({"version": 3, "format": "jsonl"})
    );
    let header = "id,source,timestamp,session_id,group_id,prompt,completion,messages,state,questions,expected_output,scores,metadata,record_json\r\n";
    let csv = std::fs::read_to_string(&file).unwrap();
    assert_eq!(csv, format!("{header}rec_1,,,,,\"Hi, \"\"there\"\"\r\n🌱\",,,\"{{\"\"text\"\":\"\"ticket\"\"}}\",,,,,\"{}\"\r\n", line.replace('"', "\"\"")));

    let r = run(
        sb.grad(url),
        &[&["datasets", "download", "broken"][..], &args].concat(),
    );
    expect(&r, 1);
    assert_eq!(r.err_json()["error"]["code"], "invalid_export");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), csv);
    assert_eq!(std::fs::read_dir(sb.path("exports")).unwrap().count(), 1);

    let r = run(
        sb.grad(url),
        &["datasets", "export", "empty", "--format", "csv"],
    );
    expect(&r, 0);
    assert_eq!(
        std::fs::read_to_string(sb.path("empty.csv")).unwrap(),
        header
    );
}

#[test]
fn dataset_download_fetches_each_files_url_fresh() {
    use std::io::Write;
    let gz = |s: &str| {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(s.as_bytes()).unwrap();
        e.finish().unwrap()
    };
    let (a, b) = (gz("{\"id\":\"a\"}\n"), gz("{\"id\":\"b\"}\n"));
    let srv = MockServer::start(move |r| {
        let host = format!("http://{}", r.header("host").unwrap_or_default());
        let export = |files: &[&str]| {
            json!({"id": "dse_1", "dataset": "logs", "version": 1, "format": "jsonl", "status": "completed",
                   "error": null, "created_at": "x", "finished_at": "x",
                   "files": files.iter().map(|f| json!({"url": format!("{host}/files/{f}"), "bytes": 1, "rows": 1})).collect::<Vec<_>>()})
        };
        match (r.method.as_str(), r.path()) {
            // As created, the second URL has expired; a fresh GET lists a live one.
            ("POST", "/v1/datasets/logs/exports") => Reply::json(202, export(&["a", "b-expired"])),
            ("GET", "/v1/datasets/logs/exports/dse_1") => Reply::json(200, export(&["a2", "b"])),
            ("GET", "/files/a") => Reply::bytes(200, vec![], a.clone()),
            ("GET", "/files/b") => Reply::bytes(200, vec![], b.clone()),
            _ => Reply::problem(403, "expired", "the URL expired"),
        }
    });
    let sb = Sandbox::new("download-fresh");
    let out = sb.path("logs.jsonl");
    let r = run(
        sb.grad(Some(&srv.url)),
        &["datasets", "download", "logs", "-o", out.to_str().unwrap()],
    );
    expect(&r, 0);
    assert_eq!(
        std::fs::read_to_string(&out).unwrap(),
        "{\"id\":\"a\"}\n{\"id\":\"b\"}\n"
    );
    assert_eq!(srv.count("GET", "/files/b-expired"), 0);
}

#[test]
fn dataset_download_and_sampled_filter() {
    use std::io::Write;
    let gz = |s: &str| {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(s.as_bytes()).unwrap();
        e.finish().unwrap()
    };
    let (a, b) = (gz("{\"id\":\"a\"}\n"), gz("{\"id\":\"b\"}\n"));
    let polls = Arc::new(AtomicUsize::new(0));
    let seen = polls.clone();
    // The export GET answers for the last export created (its URLs are re-fetched per file).
    let parquet = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let srv = MockServer::start(move |r| {
        let host = format!("http://{}", r.header("host").unwrap_or_default());
        let export = |status: &str, format: &str, files: &[&str]| {
            json!({"id": "dse_1", "dataset": "support-prod", "version": 3, "format": format,
                   "status": status, "error": if status == "failed" { json!("boom") } else { Value::Null },
                   "created_at": "x", "finished_at": null,
                   "files": files.iter().map(|f| json!({"url": format!("{host}/files/{f}"), "bytes": 1, "rows": 1})).collect::<Vec<_>>()})
        };
        match (r.method.as_str(), r.path()) {
            ("POST", "/v1/datasets/support-prod/exports") => {
                let pq = r.json()["format"].as_str() == Some("parquet");
                parquet.store(pq, Ordering::SeqCst);
                if pq {
                    Reply::json(202, export("completed", "parquet", &["p0", "p1"]))
                } else {
                    Reply::json(202, export("queued", "jsonl", &[]))
                }
            }
            ("GET", "/v1/datasets/support-prod/exports/dse_1") => {
                if parquet.load(Ordering::SeqCst) {
                    Reply::json(200, export("completed", "parquet", &["p0", "p1"]))
                } else {
                    Reply::json(200, export("completed", "jsonl", &["a", "b"]))
                }
            }
            ("POST", "/v1/datasets/broken/exports") => {
                Reply::json(202, export("failed", "jsonl", &[]))
            }
            ("GET", "/files/a") => Reply::bytes(200, vec![], a.clone()),
            ("GET", "/files/b") => Reply::bytes(200, vec![], b.clone()),
            ("GET", "/files/p0") => Reply::bytes(200, vec![], b"PAR1-zero".to_vec()),
            ("GET", "/files/p1") => Reply::bytes(200, vec![], b"PAR1-one".to_vec()),
            ("POST", "/v1/datasets/support-prod/filter") => Reply::json(
                201,
                json!({"name": "support-prod-f-1", "version": 1, "ready_version": 0, "record_count": 25}),
            ),
            ("GET", "/v1/datasets/support-prod-f-1") => {
                let ready = seen.fetch_add(1, Ordering::SeqCst) > 0;
                Reply::json(
                    200,
                    json!({"name": "support-prod-f-1", "version": 1, "ready_version": i64::from(ready), "record_count": 25}),
                )
            }
            _ => Reply::problem(404, "not_found", "nope"),
        }
    });
    let sb = Sandbox::new("download");
    let u = Some(srv.url.as_str());

    let out = sb.path("out/prod.jsonl");
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "download",
            "support-prod",
            "-o",
            out.to_str().unwrap(),
            "--version",
            "3",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        std::fs::read_to_string(&out).unwrap(),
        "{\"id\":\"a\"}\n{\"id\":\"b\"}\n"
    );
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/exports")
            .unwrap()
            .json(),
        json!({"format": "jsonl", "version": 3})
    );
    assert!(srv
        .last("GET", "/files/a")
        .unwrap()
        .header("authorization")
        .is_none());

    let kept = sb.path("prod.jsonl.gz");
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "download",
            "support-prod",
            "-o",
            kept.to_str().unwrap(),
        ],
    );
    expect(&r, 0);
    let mut text = String::new();
    std::io::Read::read_to_string(
        &mut flate2::read::MultiGzDecoder::new(std::fs::File::open(&kept).unwrap()),
        &mut text,
    )
    .unwrap();
    assert_eq!(text, "{\"id\":\"a\"}\n{\"id\":\"b\"}\n");

    let dir = sb.path("pq");
    let r = run(
        sb.grad(u),
        &[
            "--json",
            "datasets",
            "download",
            "support-prod",
            "--format",
            "parquet",
            "-o",
            dir.to_str().unwrap(),
        ],
    );
    expect(&r, 0);
    assert_eq!(
        std::fs::read(dir.join("part-00000.parquet")).unwrap(),
        b"PAR1-zero"
    );
    assert_eq!(
        std::fs::read(dir.join("part-00001.parquet")).unwrap(),
        b"PAR1-one"
    );
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["format"], "parquet");

    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "download",
            "broken",
            "-o",
            sb.path("x.jsonl").to_str().unwrap(),
        ],
    );
    assert_ne!(r.code, 0);
    assert!(r.stderr.contains("boom"), "{}", r.stderr);

    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "filter",
            "support-prod",
            "--metadata",
            "env=prod",
            "--sample",
            "25",
            "--seed",
            "3",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/filter")
            .unwrap()
            .json(),
        json!({"metadata": {"env": "prod"}, "sample": {"size": 25, "seed": 3}})
    );
    assert_eq!(
        polls.load(Ordering::SeqCst),
        2,
        "the view is polled until ready"
    );
}

#[test]
fn dataset_score_and_filter_commands() {
    let srv = api();
    let sb = Sandbox::new("score");
    let u = Some(srv.url.as_str());
    std::fs::write(
        sb.path("judge.yaml"),
        "- name: resolved\n  kind: judge\n  model: qwen/qwen3-32b\n  prompt: Resolved?\n",
    )
    .unwrap();
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "score",
            "support-prod",
            "--rubric",
            "judge.yaml",
            "--wait",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("scores in version 4") && r.stdout.contains("cost $0.12"),
        "{}",
        r.stdout
    );
    let body = srv
        .last("POST", "/v1/datasets/support-prod/score")
        .unwrap()
        .json();
    assert_eq!(body["rubric"][0]["kind"], "judge");
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "score",
            "support-prod",
            "--rubric",
            "judge.yaml",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("grad evals get eval_s"), "{}", r.stdout);

    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "filter",
            "support-prod",
            "--score",
            "resolved>=0.8",
            "--metadata",
            "env=prod",
            "--metadata",
            "turns=3",
            "--created-before",
            "2026-12-01",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout
            .contains("support-prod-f-0123456789: 1,200 records"),
        "{}",
        r.stdout
    );
    let body = srv
        .last("POST", "/v1/datasets/support-prod/filter")
        .unwrap()
        .json();
    assert_eq!(
        body,
        json!({"scores": {"resolved": ">=0.8"}, "metadata": {"env": "prod", "turns": 3}, "created_before": "2026-12-01"})
    );
    for bad in [["--score", ">=0.8"], ["--metadata", "env"]] {
        let r = run(
            sb.grad(u),
            &["datasets", "filter", "support-prod", bad[0], bad[1]],
        );
        expect(&r, 2);
    }
}

#[test]
fn eval_commands() {
    let srv = api();
    let sb = Sandbox::new("eval");
    let u = Some(srv.url.as_str());
    std::fs::write(
        sb.path("rubric.yaml"),
        "- name: valid-sql\n  kind: regex\n  pattern: '^SELECT'\n- name: judge\n  kind: judge\n  model: qwen/qwen3-32b\n  prompt: Is it right?\n  weight: 0.5\n",
    )
    .unwrap();
    let r = run(
        sb.grad(u),
        &[
            "eval",
            "--name",
            "sql",
            "--models",
            "qwen/qwen3-8b,sql-agent@latest",
            "--dataset",
            "sql-eval-holdout",
            "--rubric",
            "./rubric.yaml",
            "--samples",
            "4",
            "--temperature",
            "0.7",
            "--baseline",
            "qwen/qwen3-8b",
            "--wait",
        ],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("sql-agent@latest")
            && r.stdout.contains("+15.0%")
            && r.stdout.contains("86.0%")
            && r.stdout.contains("cost $0.40"),
        "eval billing is shown: {}",
        r.stdout
    );
    let body = srv.last("POST", "/v1/evals").unwrap().json();
    assert_eq!(body["temperature"], 0.7);
    assert_eq!(
        body["rubric"][0],
        json!({"name": "valid-sql", "kind": "regex", "pattern": "^SELECT"})
    );
    assert_eq!(body["models"], json!(["qwen/qwen3-8b", "sql-agent@latest"]));
    let r = run(
        sb.grad(u),
        &["eval", "--models", "a", "--dataset", "d", "--dry-run"],
    );
    expect(&r, 0);
    assert!(
        r.stdout.contains("model calls") && r.stdout.contains("est. cost"),
        "{}",
        r.stdout
    );
    let r = run(
        sb.grad(u),
        &["eval", "plan", "--models", "a", "--dataset", "d"],
    );
    expect(&r, 0);
    let r = run(sb.grad(u), &["eval", "--models", "a", "--dataset", "d"]);
    expect(&r, 0);
    assert!(r.stdout.contains("grad evals get eval_1"));
    for args in [
        vec!["eval", "status", "eval_1"],
        vec!["eval", "list"],
        vec!["eval", "wait", "eval_1"],
        vec!["eval", "results", "eval_1"],
        vec![
            "eval",
            "failures",
            "eval_1",
            "--model",
            "qwen/qwen3-8b",
            "--threshold",
            "0.5",
        ],
        vec!["eval", "cancel", "eval_1"],
    ] {
        let r = run(sb.grad(u), &args);
        expect(&r, 0);
    }
    assert!(srv
        .last("GET", "/v1/evals/eval_1/failures")
        .unwrap()
        .query()
        .contains("threshold=0.5"));
    std::fs::write(sb.path("code.yaml"), "- name: mine\n  kind: code\n").unwrap();
    let r = run(
        sb.grad(u),
        &[
            "eval",
            "--models",
            "a",
            "--dataset",
            "d",
            "--rubric",
            "code.yaml",
        ],
    );
    expect(&r, 2);
    assert!(r.stderr.contains("Python SDK"), "{}", r.stderr);
    let r = run(
        sb.grad(u),
        &[
            "eval",
            "--models",
            "a",
            "--dataset",
            "d",
            "--temperature",
            "9",
        ],
    );
    expect(&r, 2);
    let r = run(sb.grad(u), &["eval", "--models", "a"]);
    expect(&r, 2);
}

/// A fake browser that records the URL it was asked to open.
#[cfg(unix)]
fn browser_shim(sb: &Sandbox) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let browser = sb.path("browser.sh");
    std::fs::write(
        &browser,
        format!(
            "#!/bin/sh\nprintf '%s' \"$1\" > {}\n",
            sb.path("opened.txt").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&browser, std::fs::Permissions::from_mode(0o755)).unwrap();
    browser
}

/// The console link the fake server returns: deliberately unlike grad's own UI
/// paths, so tests prove the CLI opens the server's link and builds none.
fn fake_console(tail: &str) -> String {
    format!("https://console.example/x/{}?ws=1", tail)
}

/// A server for `grad ui` and `grad <resource> view`: `cloud` picks the whoami mode.
/// Resources carry `console_url` either way; only Cloud may use it.
fn view_api(cloud: bool) -> MockServer {
    let linked = |mut v: Value, tail: &str| {
        v["console_url"] = json!(fake_console(tail));
        v
    };
    MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({
                "workspace_id": "ws_cli", "workspace_name": null, "auth_kind": "api_key",
                "deployment_mode": if cloud { "cloud" } else { "self-hosted" },
                "console_url": if cloud { json!(fake_console("home")) } else { Value::Null },
            }),
        ),
        ("GET", "/v1/runs/run_1") => Reply::json(
            200,
            linked(run_obj("run_1", "support-sft", "completed"), "r/run_1"),
        ),
        ("GET", "/v1/runs/run_missing") => {
            Reply::problem(404, "run_not_found", "Run 'run_missing' not found.")
        }
        ("GET", "/v1/runs/support-sft") | ("GET", "/v1/runs/grpo-math") => {
            Reply::problem(404, "run_not_found", "Run not found.")
        }
        ("GET", "/v1/runs") if r.query().contains("support-sft") => Reply::json(
            200,
            json!({"data": [
                linked(run_obj("run_2", "support-sft", "completed"), "r/run_2"),
                linked(run_obj("run_1", "support-sft", "completed"), "r/run_1")
            ], "next_cursor": null}),
        ),
        ("GET", "/v1/runs") => Reply::json(200, json!({"data": [], "next_cursor": null})),
        ("GET", "/v1/trainers") => Reply::json(
            200,
            json!({"data": [linked(trainer_obj("trn_7", "grpo-math", "ready"), "t/trn_7")], "next_cursor": null}),
        ),
        ("GET", "/v1/trainers/trn_7") => Reply::json(
            200,
            linked(trainer_obj("trn_7", "grpo-math", "ready"), "t/trn_7"),
        ),
        ("GET", "/v1/datasets/support-prod") => Reply::json(
            200,
            linked(
                json!({"name": "support-prod", "version": 3, "ready_version": 3, "record_count": 4820}),
                "d/support-prod",
            ),
        ),
        ("GET", "/v1/evals/eval_1") => Reply::json(
            200,
            linked(
                json!({"id": "eval_1", "name": "sql", "status": "completed", "models": ["a"]}),
                "e/eval_1",
            ),
        ),
        ("GET", "/v1/evals") => Reply::json(
            200,
            json!({"data": [{"id": "eval_1", "name": "sql", "status": "completed", "models": ["a"]}], "next_cursor": null}),
        ),
        ("GET", "/v1/artifacts/support-router%40latest") => {
            Reply::json(200, linked(artifact_obj(), "a/art_1"))
        }
        ("GET", "/v1/checkpoints/ckpt_1") => Reply::json(
            200,
            linked(
                json!({"id": "ckpt_1", "run_id": "run_1", "step": 10, "format": "peft_lora", "size_bytes": 10}),
                "c/ckpt_1",
            ),
        ),
        _ => Reply::problem(404, "not_found", "no route"),
    })
}

#[cfg(unix)]
#[test]
fn ui_and_view_open_exactly_the_cloud_console_links_the_server_returns() {
    let sb = Sandbox::new("view-cloud");
    let browser = browser_shim(&sb);
    let srv = view_api(true);
    let grad = || {
        let mut c = sb.grad(Some(&srv.url));
        c.env("BROWSER", &browser);
        c
    };
    for (args, tail) in [
        (vec!["ui"], "home"),
        (vec!["runs", "view", "run_1"], "r/run_1"),
        (vec!["runs", "view", "support-sft"], "r/run_2"),
        (vec!["runs", "view", "grpo-math"], "t/trn_7"),
        (vec!["datasets", "view", "support-prod"], "d/support-prod"),
        (vec!["eval", "view", "sql"], "e/eval_1"),
        (vec!["evals", "view", "eval_1"], "e/eval_1"),
        (vec!["artifact", "view", "support-router@latest"], "a/art_1"),
        (vec!["checkpoints", "view", "ckpt_1"], "c/ckpt_1"),
    ] {
        let mut a = args.clone();
        a.push("--json");
        let r = run(grad(), &a);
        expect(&r, 0);
        let url = fake_console(tail);
        assert_eq!(r.json()["data"]["url"], url, "{:?}", args);
        assert_eq!(r.json()["data"]["mode"], "cloud");
        assert_eq!(r.json()["data"]["opened"], true);
        let opened = std::fs::read_to_string(sb.path("opened.txt")).unwrap();
        assert_eq!(
            opened, url,
            "{:?}: the server's link, untouched, no key",
            args
        );
        assert!(!r.stdout.contains("grad_cli_test") && !r.stderr.contains("grad_cli_test"));
    }

    // --no-open prints the URL and opens nothing.
    std::fs::remove_file(sb.path("opened.txt")).unwrap();
    let r = run(grad(), &["runs", "view", "run_1", "--no-open"]);
    expect(&r, 0);
    assert_eq!(r.stdout.trim(), fake_console("r/run_1"));
    assert!(!sb.path("opened.txt").exists());

    // A Cloud server that doesn't return console links says so.
    let old = MockServer::start(|r| match r.path() {
        "/v1/whoami" => Reply::json(
            200,
            json!({"workspace_id": "ws", "workspace_name": null, "auth_kind": "api_key",
                   "deployment_mode": "cloud"}),
        ),
        "/v1/runs/run_1" => Reply::json(200, run_obj("run_1", "support-sft", "completed")),
        _ => Reply::problem(404, "not_found", "no route"),
    });
    let r = run(
        sb.grad(Some(&old.url)),
        &["runs", "view", "run_1", "--json"],
    );
    expect(&r, 1);
    assert_eq!(r.err_json()["error"]["code"], "console_url_unavailable");
    let r = run(sb.grad(Some(&old.url)), &["ui", "--json"]);
    expect(&r, 1);
    assert_eq!(r.err_json()["error"]["code"], "console_url_unavailable");
}

#[cfg(unix)]
#[test]
fn ui_and_view_open_grad_web_ui_with_a_one_time_key_fragment_and_never_print_the_key() {
    let sb = Sandbox::new("view-local");
    let browser = browser_shim(&sb);
    let srv = view_api(false);
    let grad = || {
        let mut c = sb.grad(Some(&srv.url));
        c.env("BROWSER", &browser);
        c
    };

    let r = run(grad(), &["ui", "--json"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["url"], format!("{}/runs", srv.url));
    assert_eq!(r.json()["data"]["mode"], "self-hosted");
    assert_eq!(
        std::fs::read_to_string(sb.path("opened.txt")).unwrap(),
        format!("{}/runs#key=grad_cli_test", srv.url)
    );
    assert!(!r.stdout.contains("grad_cli_test") && !r.stderr.contains("grad_cli_test"));

    for (args, path) in [
        (vec!["runs", "view", "run_1"], "/runs/run_1"),
        (vec!["runs", "view", "trn_7"], "/trainers/trn_7"),
        (
            vec!["dataset", "view", "support-prod"],
            "/datasets/support-prod",
        ),
        (vec!["evals", "view", "eval_1"], "/evals/eval_1"),
        (
            vec!["artifacts", "view", "support-router@latest"],
            "/artifacts/art_1",
        ),
        (
            vec!["checkpoint", "view", "ckpt_1"],
            "/artifacts?checkpoint=ckpt_1",
        ),
    ] {
        let r = run(grad(), &args);
        expect(&r, 0);
        let page = format!("{}{}", srv.url, path);
        assert!(
            r.stdout.contains(&format!("Opened {}", page)),
            "{:?}: {}",
            args,
            r.stdout
        );
        assert_eq!(
            std::fs::read_to_string(sb.path("opened.txt")).unwrap(),
            format!("{}#key=grad_cli_test", page),
            "{:?}",
            args
        );
        assert!(!r.stdout.contains("grad_cli_test") && !r.stderr.contains("grad_cli_test"));
    }

    // A shared run name opens the newest and says so, as `grad runs get` does.
    let r = run(grad(), &["runs", "view", "support-sft", "--no-open"]);
    expect(&r, 0);
    assert_eq!(r.stdout.trim(), format!("{}/runs/run_2", srv.url));
    assert!(
        r.stderr.contains("2 runs match 'support-sft'"),
        "{}",
        r.stderr
    );
    assert!(!r.stderr.contains("grad_cli_test"));

    let r = run(grad(), &["ui", "--no-open", "--json"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["url"], format!("{}/runs", srv.url));
    assert_eq!(r.json()["data"]["opened"], false);
    assert!(!r.stdout.contains("grad_cli_test") && !r.stderr.contains("grad_cli_test"));

    // 404s print the way the group's other commands print them.
    let get = run(grad(), &["runs", "get", "run_missing", "--json"]);
    let view = run(grad(), &["runs", "view", "run_missing", "--json"]);
    expect(&view, 4);
    assert_eq!(view.code, get.code);
    assert_eq!(view.err_json(), get.err_json());

    // `grad ui` no longer takes a resource: it points to `view`.
    let r = run(grad(), &["ui", "trn_7"]);
    expect(&r, 2);
    assert!(r.stderr.contains("grad runs view trn_7"), "{}", r.stderr);

    let mut c = sb.grad(Some(&srv.url));
    c.env("BROWSER", sb.path("no-such-browser"));
    let r = run(c, &["ui", "--json"]);
    expect(&r, 1);
    assert_eq!(r.err_json()["error"]["code"], "browser_unavailable");
    assert!(!r.stderr.contains("grad_cli_test"));
}

/// A self-hosted server for `grad <resource> view latest`. `variant`:
/// - "full": the newest run beats an older trainer (a newer sample-mode trainer is
///   skipped, across a trainer page), and every list has a newest item;
/// - "alt": a non-sample trainer is newer than the newest run, a dataset is
///   actually named `latest`, and the newest run has no checkpoints;
/// - "empty": every list is empty.
fn latest_api(variant: &'static str) -> MockServer {
    let empty = variant == "empty";
    let alt = variant == "alt";
    let page = |data: Value| Reply::json(200, json!({"data": data, "next_cursor": null}));
    MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({"workspace_id": "ws_cli", "workspace_name": null, "auth_kind": "api_key",
                   "deployment_mode": "self-hosted"}),
        ),
        ("GET", "/v1/runs/support-sft") | ("GET", "/v1/runs/latest") => {
            Reply::problem(404, "run_not_found", "Run not found.")
        }
        ("GET", "/v1/runs") if r.query().contains("support-sft") => {
            page(json!([run_obj("run_2", "support-sft", "completed")]))
        }
        ("GET", "/v1/runs") if empty => page(json!([])),
        ("GET", "/v1/runs") => {
            let mut run = run_obj("run_9", "newest-run", "running");
            run["created_at"] = json!("2026-12-02T00:00:00.000Z");
            page(json!([run]))
        }
        ("GET", "/v1/trainers") if empty => page(json!([])),
        ("GET", "/v1/trainers") if r.query().contains("cursor=t2") => {
            let mut t = trainer_obj("trn_8", "older-trainer", "ready");
            t["created_at"] = json!(if alt {
                "2026-12-02T12:00:00.000Z"
            } else {
                "2026-12-01T00:00:00.000Z"
            });
            page(json!([t]))
        }
        ("GET", "/v1/trainers") => {
            let mut s = trainer_obj("trn_s", "sampler", "ready");
            s["mode"] = json!("sample");
            s["created_at"] = json!("2026-12-03T00:00:00.000Z");
            Reply::json(200, json!({"data": [s], "next_cursor": "t2"}))
        }
        ("GET", "/v1/datasets/latest") if alt => Reply::json(
            200,
            json!({"name": "latest", "version": 1, "ready_version": 1, "record_count": 1}),
        ),
        ("GET", "/v1/datasets/latest") => {
            Reply::problem(404, "dataset_not_found", "Dataset 'latest' not found.")
        }
        ("GET", "/v1/datasets") if empty => page(json!([])),
        ("GET", "/v1/datasets") => {
            page(json!([{"name": "new-ds", "version": 2, "ready_version": 2, "record_count": 9}]))
        }
        ("GET", "/v1/evals") if empty => page(json!([])),
        ("GET", "/v1/evals") => {
            page(json!([{"id": "eval_9", "name": "sql", "status": "completed", "models": ["a"]}]))
        }
        ("GET", "/v1/evals/eval_9") => Reply::json(
            200,
            json!({"id": "eval_9", "name": "sql", "status": "completed", "models": ["a"]}),
        ),
        ("GET", "/v1/artifacts") if empty => page(json!([])),
        ("GET", "/v1/artifacts") => {
            let mut a = artifact_obj();
            a["id"] = json!("art_9");
            page(json!([a]))
        }
        ("GET", "/v1/runs/run_9/checkpoints") if alt => page(json!([])),
        ("GET", "/v1/runs/run_9/checkpoints") => page(json!([
            {"id": "ckpt_a", "run_id": "run_9", "step": 50, "attempt": 1, "created_at": "2026-12-02T01:00:00.000Z"},
            {"id": "ckpt_b", "run_id": "run_9", "step": 100, "attempt": 1, "created_at": "2026-12-02T02:00:00.000Z"}
        ])),
        ("GET", "/v1/runs/run_2/checkpoints") => page(json!([
            {"id": "ckpt_c", "run_id": "run_2", "step": 10, "attempt": 1, "created_at": "2026-11-26T10:00:10.000Z"}
        ])),
        _ => Reply::problem(404, "not_found", "no route"),
    })
}

#[test]
fn view_latest_respects_the_linked_project_for_both_run_kinds() {
    let sb = Sandbox::new("view-project");
    let srv = MockServer::start(|r| match r.path() {
        "/v1/whoami" => Reply::json(
            200,
            json!({"workspace_id":"ws_cli", "auth_kind":"api_key", "deployment_mode":"self-hosted"}),
        ),
        "/v1/projects" => Reply::json(200, json!({"projects":[{"id":"p","name":"exp"}]})),
        "/v1/runs" | "/v1/trainers" => {
            let mut row = if r.path() == "/v1/runs" {
                run_obj("run_1", "managed", "running")
            } else {
                trainer_obj("trn_2", "interactive", "ready")
            };
            row["project_id"] = if r.query().contains("project_id=p") {
                "p"
            } else {
                "other"
            }
            .into();
            row["created_at"] = if r.path() == "/v1/runs" {
                "2026-12-01T00:00:00Z"
            } else {
                "2026-12-02T00:00:00Z"
            }
            .into();
            Reply::json(200, json!({"data":[row], "next_cursor":null}))
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });
    let mut cmd = sb.grad(Some(&srv.url));
    cmd.env("GRAD_PROJECT", "exp");
    let result = run(cmd, &["runs", "view", "latest", "--no-open", "--json"]);
    expect(&result, 0);
    assert!(result.json()["data"]["url"]
        .as_str()
        .unwrap()
        .ends_with("/trainers/trn_2"));
}

#[test]
fn view_latest_distinguishes_empty_projects_from_unsupported_filters() {
    let sb = Sandbox::new("view-project-fallback");
    for empty in [true, false] {
        let srv = MockServer::start(move |r| match r.path() {
            "/v1/whoami" => Reply::json(
                200,
                json!({"workspace_id":"ws_cli", "auth_kind":"api_key", "deployment_mode":"self-hosted"}),
            ),
            "/v1/projects" => Reply::json(200, json!({"projects":[{"id":"p","name":"exp"}]})),
            "/v1/runs" if !r.query().contains("project_id=p") => {
                let mut row = run_obj("run_newest", "managed", "running");
                row["created_at"] = "2026-12-03T00:00:00Z".into();
                Reply::json(200, json!({"data":[row], "next_cursor":null}))
            }
            "/v1/trainers" if !empty => {
                let mut row = trainer_obj("trn_other", "interactive", "ready");
                row["created_at"] = "2026-12-01T00:00:00Z".into();
                Reply::json(200, json!({"data":[row], "next_cursor":null}))
            }
            "/v1/runs" | "/v1/trainers" => Reply::json(200, json!({"data":[], "next_cursor":null})),
            _ => Reply::problem(404, "not_found", "no route"),
        });
        let mut cmd = sb.grad(Some(&srv.url));
        cmd.env("GRAD_PROJECT", "exp");
        let result = run(cmd, &["runs", "view", "latest", "--no-open"]);
        if empty {
            expect(&result, 4);
            assert!(result.stderr.contains("selected project"));
            assert!(result.stderr.contains("--all-projects"));
        } else {
            expect(&result, 0);
            assert!(result.stderr.contains("did not honor the project filter"));
            assert!(result.stdout.contains("/runs/run_newest"));
        }
    }
}

#[test]
fn view_latest_opens_the_newest_of_each_resource_from_one_list_item() {
    let sb = Sandbox::new("view-latest");
    let url_of = |srv: &MockServer, args: &[&str]| -> String {
        let mut a = args.to_vec();
        a.extend(["--no-open", "--json"]);
        let r = run(sb.grad(Some(&srv.url)), &a);
        expect(&r, 0);
        r.json()["data"]["url"].as_str().unwrap().to_string()
    };

    let srv = latest_api("full");
    for (args, path) in [
        // The sample-mode trainer is skipped (as `grad runs list` hides it), and the
        // next trainer is older than the newest run.
        (vec!["runs", "view", "latest"], "/runs/run_9"),
        (vec!["datasets", "view", "latest"], "/datasets/new-ds"),
        (vec!["eval", "view", "latest"], "/evals/eval_9"),
        (vec!["artifacts", "view", "latest"], "/artifacts/art_9"),
        (
            vec!["checkpoints", "view", "latest"],
            "/artifacts?checkpoint=ckpt_b",
        ),
        (
            vec!["checkpoint", "view", "support-sft@latest"],
            "/artifacts?checkpoint=ckpt_c",
        ),
    ] {
        assert_eq!(
            url_of(&srv, &args),
            format!("{}{}", srv.url, path),
            "{:?}",
            args
        );
    }
    // Each newest-of-a-list lookup asks for one item.
    for path in ["/v1/runs", "/v1/datasets", "/v1/evals", "/v1/artifacts"] {
        let reqs: Vec<_> = srv
            .requests()
            .into_iter()
            .filter(|q| q.method == "GET" && q.path() == path && !q.query_map().contains_key("q"))
            .collect();
        assert!(!reqs.is_empty(), "{} was listed", path);
        for q in reqs {
            assert_eq!(
                q.query_map().get("limit").map(String::as_str),
                Some("1"),
                "{}",
                path
            );
        }
    }

    let srv = latest_api("alt");
    assert_eq!(
        url_of(&srv, &["runs", "view", "latest"]),
        format!("{}/trainers/trn_8", srv.url),
        "a newer interactive trainer wins"
    );
    assert_eq!(
        url_of(&srv, &["datasets", "view", "latest"]),
        format!("{}/datasets/latest", srv.url),
        "a dataset actually named `latest` still opens by name"
    );
    let r = run(
        sb.grad(Some(&srv.url)),
        &["checkpoints", "view", "latest", "--no-open", "--json"],
    );
    expect(&r, 4);
    assert_eq!(r.err_json()["error"]["code"], "checkpoint_not_found");
    let msg = r.err_json()["error"]["message"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        msg.contains("'newest-run' (run_9) has no checkpoints yet"),
        "{}",
        msg
    );

    // Nothing to open: a clear not-found, exit 4.
    let srv = latest_api("empty");
    for (group, code, message) in [
        ("runs", "run_not_found", "No runs in this workspace yet"),
        (
            "datasets",
            "dataset_not_found",
            "No datasets in this workspace yet",
        ),
        ("evals", "eval_not_found", "No evals in this workspace yet"),
        (
            "artifacts",
            "artifact_not_found",
            "No artifacts in this workspace yet",
        ),
        (
            "checkpoints",
            "checkpoint_not_found",
            "No checkpoints in this workspace yet",
        ),
    ] {
        let r = run(
            sb.grad(Some(&srv.url)),
            &[group, "view", "latest", "--no-open", "--json"],
        );
        expect(&r, 4);
        assert_eq!(r.err_json()["error"]["code"], code, "{}", group);
        assert_eq!(r.err_json()["error"]["message"], message, "{}", group);
        let plain = run(
            sb.grad(Some(&srv.url)),
            &[group, "view", "latest", "--no-open"],
        );
        expect(&plain, 4);
        assert!(
            plain.stderr.contains(message),
            "{}: {}",
            group,
            plain.stderr
        );
    }
}

#[test]
fn workspace_stop_preserves_remote_profiles() {
    let sb = Sandbox::new("workspace-profile");
    std::fs::create_dir_all(sb.config_path().parent().unwrap()).unwrap();
    let config=json!({"default_profile":"staging","profiles":{"staging":{"base_url":"https://grad.staging.example","api_key":"grad_staging_key"}}}).to_string();
    std::fs::write(sb.config_path(), &config).unwrap();
    let r = run(sb.grad(None), &["--profile", "staging", "ui", "--stop"]);
    expect(&r, 0);
    assert_eq!(std::fs::read_to_string(sb.config_path()).unwrap(), config);
}

#[cfg(unix)]
#[test]
fn ctrl_c_while_waiting_exits_130_and_says_the_run_continues() {
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/runs") => Reply::json(202, run_obj("run_slow", "n", "queued")),
        ("GET", "/v1/runs/run_slow/events") => {
            h.fetch_add(1, Ordering::SeqCst);
            Reply::Stream {
                status: 200,
                headers: vec![("content-type".into(), "text/event-stream".into())],
                chunks: vec![
                    (Duration::ZERO, b": ping\n\n".to_vec()),
                    (Duration::from_secs(20), b": ping\n\n".to_vec()),
                ],
            }
        }
        _ => Reply::problem(404, "not_found", "x"),
    });
    let sb = Sandbox::new("sigint");
    let bin = assert_cmd::cargo::cargo_bin("grad");
    let child = std::process::Command::new(bin)
        .args([
            "train",
            "--dataset",
            "d",
            "--name",
            "n",
            "--recipe",
            "sft",
            "--wait",
        ])
        .env("GRADIATED_BASE_URL", &srv.url)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRADIATED_API_KEY", "k")
        .env("XDG_CONFIG_HOME", sb.path("xdg"))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while hits.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(200));
    std::process::Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(130));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("run_slow keeps going"), "{}", stderr);
}

/// Regression: a server that echoes the cursor it was sent must not produce a
/// `--cursor` hint that loops; an empty page must not advertise more pages.
#[test]
fn list_cursor_hints_stop_on_repeated_cursor_and_empty_page() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs" | "/v1/datasets" => Reply::json(
            200,
            json!({"data": [run_obj("run_1", "a", "completed")], "next_cursor": "same"}),
        ),
        "/v1/datasets/ds/records" => Reply::json(
            200,
            json!({"dataset": "ds", "version": 1, "total": 0, "data": [], "next_cursor": "fresh"}),
        ),
        _ => Reply::problem(404, "nf", "nf"),
    });
    let sb = Sandbox::new("pagination");
    let u = Some(srv.url.as_str());

    // First page: the hint is fine.
    let r = run(sb.grad(u), &["runs", "list"]);
    expect(&r, 0);
    assert!(r.stderr.contains("more: --cursor same"), "{}", r.stderr);

    // Following it returns the same cursor: typed error, exit 1.
    for cmd in [["runs", "list"], ["datasets", "list"]] {
        let r = run(sb.grad(u), &["--json", cmd[0], cmd[1], "--cursor", "same"]);
        expect(&r, 1);
        let e = r.err_json();
        assert_eq!(e["error"]["code"], "pagination_loop", "{}", r.stderr);
        assert!(r.stdout.is_empty());
    }

    // Empty page with a cursor: no hint.
    let r = run(sb.grad(u), &["datasets", "records", "ds"]);
    expect(&r, 0);
    assert!(!r.stderr.contains("more:"), "{}", r.stderr);
}

// ---------------------------------------------------------------- parity

/// JSON numbers compared by value (`5` and `5.0` are the same on the wire).
fn norm(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(n.as_f64().unwrap()),
        Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), norm(v))).collect()),
        other => other.clone(),
    }
}

/// The CLI sends tests/fixtures/wire/sdk-parity.json's requests: runs through a
/// `grad train -f` run file (the request body is a valid run file), evals and
/// artifact imports through flags, each with --idempotency-key when the fixture has one.
#[test]
fn parity_requests_match_the_shared_fixture() {
    let raw = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/wire/sdk-parity.json"),
    )
    .unwrap();
    let fx: Value = serde_json::from_str(&raw).unwrap();
    let srv = MockServer::start(|r| {
        let lists = [
            "/v1/usage",
            "/v1/runs",
            "/v1/evals",
            "/v1/imports",
            "/v1/datasets",
            "/v1/artifacts",
        ];
        if r.method == "GET" && lists.contains(&r.path()) {
            Reply::json(200, json!({"data": [], "next_cursor": null}))
        } else if r.path().starts_with("/v1/integrations/") && r.path().ends_with("/test") {
            Reply::json(200, json!({"name": "x", "status": "active"}))
        } else {
            Reply::json(200, json!({"id": "x", "name": "x", "status": "queued"}))
        }
    });
    let sb = Sandbox::new("parity");
    for case in fx["requests"].as_array().unwrap() {
        let name = case["case"].as_str().unwrap();
        let path = case["path"].as_str().unwrap();
        let body = &case["body"];
        let s = |k: &str| body[k].to_string().trim_matches('"').to_string();
        let mut args: Vec<String> = match path {
            "/v1/runs" | "/v1/evals" | "/v1/imports" | "/v1/datasets" | "/v1/artifacts"
            | "/v1/runs/counts"
                if case["method"] == "GET" =>
            {
                let mut a: Vec<String> = match path {
                    "/v1/evals" => vec!["eval", "list"],
                    "/v1/imports" => vec!["datasets", "imports", "list"],
                    "/v1/runs/counts" => vec!["runs", "counts"],
                    p => vec![&p[4..], "list"],
                }
                .into_iter()
                .map(String::from)
                .collect();
                for (key, flag) in [
                    ("status", "--status"),
                    ("q", "--search"),
                    ("dataset", "--dataset"),
                ] {
                    if let Some(v) = case["query"][key].as_str() {
                        a.push(flag.into());
                        a.push(v.into());
                    }
                }
                a
            }
            "/v1/runs/plan" | "/v1/runs" => {
                std::fs::write(sb.path("run.yaml"), body.to_string()).unwrap();
                let mut a = vec!["train".into(), "-f".into(), "run.yaml".into()];
                if path == "/v1/runs/plan" {
                    a.push("--dry-run".into());
                }
                a
            }
            "/v1/evals" => {
                std::fs::write(sb.path("rubric.yaml"), body["rubric"].to_string()).unwrap();
                let models: Vec<&str> = body["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| m.as_str().unwrap())
                    .collect();
                let mut a: Vec<String> = vec![
                    "eval".into(),
                    "--models".into(),
                    models.join(","),
                    "--rubric".into(),
                    "rubric.yaml".into(),
                ];
                for (flag, key) in [
                    ("--name", "name"),
                    ("--dataset", "dataset"),
                    ("--dataset-version", "dataset_version"),
                    ("--baseline", "baseline"),
                    ("--samples", "samples"),
                    ("--temperature", "temperature"),
                    ("--max-tokens", "max_tokens"),
                    ("--limit", "limit"),
                    ("--pass-threshold", "pass_threshold"),
                ] {
                    a.push(flag.into());
                    a.push(s(key));
                }
                a
            }
            "/v1/artifact-imports" => vec![
                "artifacts".into(),
                "import".into(),
                format!(
                    "hf://{}@{}",
                    body["source"]["repo"].as_str().unwrap(),
                    body["source"]["revision"].as_str().unwrap()
                ),
                "--base".into(),
                s("base_model"),
                "--format".into(),
                s("format"),
                "--name".into(),
                s("name"),
                "--integration".into(),
                body["source"]["integration"].as_str().unwrap().into(),
                "--no-wait".into(),
            ],
            p if p.ends_with("/download-url") => vec![
                "artifacts".into(),
                "download".into(),
                p.trim_start_matches("/v1/artifacts/")
                    .trim_end_matches("/download-url")
                    .into(),
                "--url".into(),
            ],
            p if case["method"] == "DELETE" && p.starts_with("/v1/artifacts/") => vec![
                "artifacts".into(),
                "delete".into(),
                p.trim_start_matches("/v1/artifacts/").into(),
            ],
            "/v1/datasets/support-logs/score" => {
                std::fs::write(sb.path("rubric.yaml"), body["rubric"].to_string()).unwrap();
                vec![
                    "datasets".into(),
                    "score".into(),
                    "support-logs".into(),
                    "--rubric".into(),
                    "rubric.yaml".into(),
                    "--version".into(),
                    s("version"),
                    "--job-name".into(),
                    s("name"),
                    "--limit".into(),
                    s("limit"),
                ]
            }
            "/v1/datasets/gsm8k-test-200/imports" => vec![
                "datasets".into(),
                "import".into(),
                "benchmark".into(),
                body["source"]["benchmark"].as_str().unwrap().into(),
                "--limit".into(),
                body["source"]["limit"].to_string(),
                "--name".into(),
                "gsm8k-test-200".into(),
                "--no-wait".into(),
            ],
            "/v1/datasets/support-logs/filter" => {
                let mut a: Vec<String> =
                    vec!["datasets".into(), "filter".into(), "support-logs".into()];
                for (k, v) in body["scores"].as_object().into_iter().flatten() {
                    a.push("--score".into());
                    a.push(format!("{}{}", k, v.as_str().unwrap()));
                }
                for (k, v) in body["metadata"].as_object().into_iter().flatten() {
                    a.push("--metadata".into());
                    a.push(format!("{}={}", k, v.as_str().unwrap()));
                }
                if let Some(ids) = body["ids"].as_array() {
                    let ids: Vec<&str> = ids.iter().map(|i| i.as_str().unwrap()).collect();
                    a.push("--ids".into());
                    a.push(ids.join(","));
                }
                for (flag, key) in [
                    ("--created-after", "created_after"),
                    ("--version", "version"),
                    ("--view", "name"),
                ] {
                    if !body[key].is_null() {
                        a.push(flag.into());
                        a.push(s(key));
                    }
                }
                a
            }
            "/v1/integrations" => {
                let mut a: Vec<String> = vec!["integrations".into(), "add".into(), s("provider")];
                for key in ["name", "host"] {
                    if let Some(v) = body[key].as_str() {
                        a.push(format!("--{}", key));
                        a.push(v.into());
                    }
                }
                if body.get("credentials").is_some() {
                    a.push("--credentials-stdin".into());
                }
                a
            }
            p if p.starts_with("/v1/integrations/") && p.ends_with("/test") => vec![
                "integrations".into(),
                "test".into(),
                p.trim_start_matches("/v1/integrations/")
                    .trim_end_matches("/test")
                    .into(),
            ],
            p if p.starts_with("/v1/integrations/") => {
                let name = p.trim_start_matches("/v1/integrations/").to_string();
                if case["method"] == "DELETE" {
                    vec!["integrations".into(), "rm".into(), name]
                } else {
                    let mut a: Vec<String> = vec!["integrations".into(), "update".into(), name];
                    if let Some(h) = body["host"].as_str() {
                        a.push("--host".into());
                        a.push(h.into());
                    }
                    if body.get("credentials").is_some() {
                        a.push("--credentials-stdin".into());
                    }
                    a
                }
            }
            "/v1/usage" | "/v1/usage/summary" => {
                let (mut a, flags): (Vec<String>, &[(&str, &str)]) = if path == "/v1/usage" {
                    (
                        vec!["usage".into(), "list".into()],
                        &[
                            ("limit", "--limit"),
                            ("from", "--from"),
                            ("to", "--to"),
                            ("run_id", "--run"),
                            ("eval_id", "--eval"),
                            ("kind", "--kind"),
                        ],
                    )
                } else {
                    (
                        vec!["usage".into()],
                        &[("from", "--from"), ("to", "--to"), ("group_by", "--by")],
                    )
                };
                for (key, flag) in flags {
                    if let Some(v) = case["query"][key].as_str() {
                        a.push(flag.to_string());
                        a.push(v.into());
                    }
                }
                a
            }
            p if p.starts_with("/v1/runs/") && p.ends_with("/events") => vec![
                "runs".into(),
                "events".into(),
                p.trim_start_matches("/v1/runs/")
                    .trim_end_matches("/events")
                    .into(),
                "--limit".into(),
                case["query"]["limit"].as_str().unwrap().into(),
            ],
            "/v1/sources/src_01J9X/sync" => {
                let mut a = vec!["sources".into(), "sync".into(), "src_01J9X".into()];
                if body["full"] == json!(true) {
                    a.push("--full".into());
                }
                a
            }
            p if p.starts_with("/v1/datasets/") && p.ends_with("/sources") => {
                let provider = &body["provider"];
                let field = |k: &str| provider[k].as_str().map(str::to_string);
                let mut a: Vec<String> = vec![
                    "sources".into(),
                    "add".into(),
                    p.trim_start_matches("/v1/datasets/")
                        .trim_end_matches("/sources")
                        .into(),
                ];
                for (flag, key) in [
                    ("--provider", "kind"),
                    ("--from", "integration"),
                    ("--project", "project"),
                ] {
                    if let Some(v) = field(key) {
                        a.push(flag.into());
                        a.push(v);
                    }
                }
                for (k, v) in provider["filters"].as_object().into_iter().flatten() {
                    a.push("--filter".into());
                    a.push(format!("{}={}", k, v));
                }
                if let Some(cron) = body["schedule"].as_str() {
                    a.push("--schedule".into());
                    a.push(cron.into());
                }
                for key in [
                    "sample_rate",
                    "max_records_per_sync",
                    "max_records_per_day",
                    "version_interval",
                ] {
                    if !body[key].is_null() {
                        a.push(format!("--{}", key.replace('_', "-")));
                        a.push(body[key].to_string());
                    }
                }
                a
            }
            "/v1/sources/src_01J9X" => {
                let mut a: Vec<String> =
                    vec!["sources".into(), "update".into(), "src_01J9X".into()];
                for (k, v) in body["filters"].as_object().into_iter().flatten() {
                    a.push("--filter".into());
                    a.push(format!("{}={}", k, v));
                }
                for (key, v) in body.as_object().unwrap() {
                    if key != "filters" {
                        a.push(format!("--{}", key.replace('_', "-")));
                        // null clears a cap: 0 on the command line.
                        a.push(if v.is_null() {
                            "0".into()
                        } else {
                            v.to_string()
                        });
                    }
                }
                a
            }
            other => panic!("no CLI command for {}", other),
        };
        if let Some(k) = case["idempotency_key"].as_str() {
            args.push("--idempotency-key".into());
            args.push(k.into());
        }
        let argv: Vec<&str> = args.iter().map(String::as_str).collect();
        // `grad integrations add|update --credentials-stdin` reads a JSON object.
        let stdin = body
            .get("credentials")
            .map(|v| format!("{}\n", v))
            .unwrap_or_default();
        let r = run_stdin(sb.grad(Some(&srv.url)), &argv, &stdin);
        expect(&r, 0);
        let sent = srv
            .last(case["method"].as_str().unwrap(), &path.replace('@', "%40"))
            .unwrap_or_else(|| panic!("{}: nothing sent", name));
        let key = sent.header("idempotency-key").unwrap_or_default();
        if case["method"] == "GET" {
            let got = sent.query_map();
            let want: std::collections::BTreeMap<String, String> = case["query"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                .collect();
            assert_eq!(got, want, "{}", name);
            assert_eq!(key, "", "{}", name);
            continue;
        }
        assert_eq!(norm(&sent.json()), norm(body), "{}", name);
        if case["method"] == "PATCH" || case["method"] == "DELETE" {
            assert_eq!(key, "", "{}", name);
            continue;
        }
        match case["idempotency_key"].as_str() {
            Some(k) => assert_eq!(key, k, "{}", name),
            None => assert_eq!(key.len(), 36, "{}", name),
        }
    }
}

fn trainer_obj(id: &str, name: &str, status: &str) -> Value {
    json!({
        "id": id, "name": name, "model": "test/tiny-qwen3",
        "adapter": {"kind": "lora", "rank": 32, "alpha": 16}, "status": status, "step": 12,
        "next_seq": 6, "pending_ops": if status == "ready" { 2 } else { 0 },
        "usage": {"tokens": 48000, "cost_usd": 0.43}, "max_cost_usd": 20, "reserved_cost_usd": 0.02,
        "price_per_million_tokens": 9, "idle_timeout_s": 300, "max_seq_len": 8192,
        "queue_message": if status == "queued" { json!("Waiting for a GPU worker") } else { Value::Null },
        "from_artifact": "math-sft@1", "from_checkpoint": null, "last_checkpoint": "ckpt_9",
        "error": null, "created_at": "2026-11-29T10:00:00.000Z",
        "closed_at": if status == "closed" { json!("2026-11-29T11:00:00.000Z") } else { Value::Null }
    })
}

#[test]
fn trainers_list_show_and_close() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/runs") => Reply::json(200, json!({"data": [], "next_cursor": null})),
        // Two pages: the four trainers, then an empty last page.
        ("GET", "/v1/trainers") if r.query().contains("cursor=c2") => {
            Reply::json(200, json!({"data": [], "next_cursor": null}))
        }
        ("GET", "/v1/trainers") => Reply::json(
            200,
            json!({"data": [
                trainer_obj("trn_new", "dup", "ready"),
                trainer_obj("trn_old", "dup", "parked"),
                trainer_obj("trn_done", "dup", "closed"),
                trainer_obj("trn_solo", "solo", "ready"),
            ], "next_cursor": "c2"}),
        ),
        ("GET", "/v1/trainers/trn_new/ops") => Reply::json(
            200,
            json!({"data": [
                {"id": "op_3", "trainer_id": "trn_new", "seq": 3, "type": "sample", "status": "running",
                 "usage": {"tokens": 0, "cost_usd": 0}, "created_at": "t", "started_at": "2026-11-29T10:00:05Z"},
                {"id": "op_2", "trainer_id": "trn_new", "seq": 2, "type": "optim_step", "status": "done",
                 "result": {"type": "optim_step", "step": 12, "grad_norm": 0.8125, "skipped": false},
                 "usage": {"tokens": 0, "cost_usd": 0}, "created_at": "t",
                 "started_at": "2026-11-29T10:00:04.100Z", "finished_at": "2026-11-29T10:00:04.280Z"},
                {"id": "op_1", "trainer_id": "trn_new", "seq": 1, "type": "forward_backward", "status": "failed",
                 "error": {"code": "invalid_datum", "message": "weights[0] must be 0"},
                 "usage": {"tokens": 4096, "cost_usd": 0.04}, "created_at": "t",
                 "started_at": "2026-11-29T10:00:01Z", "finished_at": "2026-11-29T10:00:03.400Z"}
            ], "next_cursor": "o2"}),
        ),
        ("GET", p) if p.starts_with("/v1/trainers/trn_") => {
            let id = p.trim_start_matches("/v1/trainers/");
            Reply::json(200, trainer_obj(id, "x", "ready"))
        }
        ("GET", _) => Reply::problem(404, "trainer_not_found", "Trainer 'trn_zzz' not found."),
        ("POST", p) if p.ends_with("/close") => {
            let id = p.split('/').nth(3).unwrap();
            // A trainer with pending ops runs them first: it is still ready.
            let status = if id == "trn_solo" { "closed" } else { "ready" };
            let mut t = trainer_obj(id, "dup", status);
            // abort fails the queued op; the one its worker took still runs.
            if r.json()["abort"] == json!(true) {
                t["pending_ops"] = json!(1);
            }
            Reply::json(200, t)
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });
    let sb = Sandbox::new("trainers");
    let u = Some(srv.url.as_str());

    let r = run(
        sb.grad(u),
        &[
            "runs",
            "list",
            "--kind",
            "interactive",
            "--search",
            "du",
            "--limit",
            "4",
        ],
    );
    expect(&r, 0);
    let lines: Vec<&str> = r.stdout.lines().collect();
    assert_eq!(
        lines[0].split_whitespace().collect::<Vec<_>>(),
        ["ID", "NAME", "TYPE", "STATUS", "STEP", "COST", "CREATED"]
    );
    assert_eq!(
        lines[1].split_whitespace().collect::<Vec<_>>(),
        [
            "trn_new",
            "dup",
            "interactive",
            "ready",
            "12",
            "$0.43",
            "2026-11-29",
            "10:00"
        ]
    );
    assert!(r.stderr.contains("more: --cursor c2"), "{}", r.stderr);
    assert_eq!(
        srv.last("GET", "/v1/trainers").unwrap().query(),
        "q=du&limit=4"
    );
    let r = run(
        sb.grad(u),
        &["--json", "runs", "list", "--kind", "interactive"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["data"][3]["id"], "trn_solo");

    // A name several trainers share shows the newest, and says so.
    let r = run(sb.grad(u), &["runs", "show", "dup", "--ops", "3"]);
    expect(&r, 0);
    assert!(
        r.stderr
            .contains("3 interactive trainers match 'dup'; showing the newest (trn_new)"),
        "{}",
        r.stderr
    );
    for want in [
        "status      ready",
        "adapter     lora rank 32 alpha 16",
        "from        artifact math-sft@1",
        "ops         2 pending, next seq 6",
        "tokens      48,000 at $9.00 / M",
        "cost        $0.43 of $20.00 cap, $0.02 reserved",
        "checkpoint  ckpt_9",
        "Last 3 ops (newest first):",
    ] {
        assert!(r.stdout.contains(want), "lacks {:?}:\n{}", want, r.stdout);
    }
    let ops: Vec<Vec<&str>> = r
        .stdout
        .lines()
        .skip_while(|l| !l.starts_with("SEQ"))
        .map(|l| l.split_whitespace().collect())
        .collect();
    assert_eq!(
        ops[0],
        ["SEQ", "TYPE", "STATUS", "RESULT", "TOKENS", "TOOK"]
    );
    assert_eq!(ops[1], ["3", "sample", "running", "-", "-", "running"]);
    assert_eq!(
        ops[2],
        [
            "2",
            "optim_step",
            "done",
            "grad_norm",
            "0.8125",
            "-",
            "0.18s"
        ]
    );
    assert_eq!(
        ops[3],
        [
            "1",
            "forward_backward",
            "failed",
            "invalid_datum:",
            "weights[0]",
            "must",
            "be",
            "0",
            "4.1k",
            "2.40s"
        ]
    );
    assert!(
        r.stderr.contains("more: grad runs get trn_new --ops 6"),
        "{}",
        r.stderr
    );
    assert_eq!(
        srv.last("GET", "/v1/trainers/trn_new/ops").unwrap().query(),
        "limit=3"
    );

    let r = run(sb.grad(u), &["--json", "runs", "get", "trn_new"]);
    expect(&r, 0);
    let v = r.json();
    assert_eq!(v["data"]["trainer"]["id"], "trn_new");
    assert_eq!(v["data"]["ops"][1]["result"]["grad_norm"], 0.8125);
    assert_eq!(v["data"]["ops"][2]["error"]["code"], "invalid_datum");
    let r = run(
        sb.grad(u),
        &["--json", "runs", "show", "trn_x", "--ops", "0"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["ops"], json!([]));
    expect(
        &run(sb.grad(u), &["runs", "show", "trn_x", "--ops", "201"]),
        2,
    );
    let r = run(sb.grad(u), &["--json", "runs", "show", "nobody"]);
    expect(&r, 4);
    assert_eq!(r.err_json()["error"]["code"], "run_not_found");

    // Stop never picks one of several open trainers by name.
    let r = run(sb.grad(u), &["--json", "runs", "stop", "dup"]);
    expect(&r, 5);
    let e = r.err_json();
    assert_eq!(e["error"]["code"], "ambiguous_run_name");
    let msg = e["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("trn_new") && msg.contains("trn_old") && !msg.contains("trn_done"),
        "{}",
        msg
    );
    assert!(srv.last("POST", "/v1/trainers/trn_new/close").is_none());

    let r = run(sb.grad(u), &["runs", "stop", "trn_new", "--abort"]);
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/trainers/trn_new/close")
            .unwrap()
            .json(),
        json!({"abort": true})
    );
    assert!(
        r.stdout
            .contains("✓ Closing trainer trn_new: 1 pending op failed (trainer_closed), the 1 its worker took finishes first"),
        "{}",
        r.stdout
    );
    let r = run(sb.grad(u), &["runs", "stop", "solo"]);
    expect(&r, 0);
    // Without --abort the body never asks to abort (`{}` or `{"abort": false}`).
    let body = srv
        .last("POST", "/v1/trainers/trn_solo/close")
        .unwrap()
        .json();
    assert_ne!(body["abort"], json!(true), "{}", body);
    assert!(
        r.stdout.contains("✓ Trainer trn_solo is closed"),
        "{}",
        r.stdout
    );
    assert!(
        r.stdout
            .contains("checkpoint ckpt_9 (resume with from_checkpoint)"),
        "{}",
        r.stdout
    );
}

#[test]
fn eval_env_execs_the_python_runner_with_the_flags_and_its_exit_code() {
    use std::os::unix::fs::PermissionsExt;
    let sb = Sandbox::new("evalenv");
    // A stand-in Python: `-c import grad.cli` succeeds; the runner call records its argv and
    // environment, then exits 8 (a regression) as the real runner would.
    let fake = sb.path("fake-python");
    let log = sb.path("argv.txt");
    std::fs::write(
        &fake,
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then exit 0; fi\nprintf '%s\\n' \"$@\" > {log}\necho \"url=$GRADIATED_BASE_URL key=$GRADIATED_API_KEY\" >> {log}\nexit 8\n",
            log = log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut c = sb.grad(Some("http://grad.test"));
    c.env("GRAD_PYTHON", &fake);
    let ran = run(
        c,
        &[
            "eval",
            "--env",
            "agent/env.py:env",
            "--models",
            "base,tuned",
            "--dataset",
            "tasks",
            "--inference-url",
            "http://inference.test/v1",
            "--reasoning-effort",
            "low",
            "--inference-key-env",
            "INFERENCE_KEY",
            "--baseline",
            "base",
            "--max-drop",
            "0.02",
            "--gate-rule",
            "delta",
            "--samples",
            "3",
            "--max-turns",
            "4",
            "--timeout-s",
            "60",
            "--max-error-rate",
            "0.1",
            "--idempotency-key",
            "run-7",
            "--wait",
            "--json",
        ],
    );
    assert_eq!(ran.code, 8, "{}", ran.stderr);
    let argv = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<&str> = argv.lines().collect();
    assert_eq!(&lines[..3], &["-m", "grad.cli", "env-eval"]);
    let pairs: Vec<(&str, &str)> = lines[3..lines.len() - 2]
        .chunks(2)
        .map(|p| (p[0], p[1]))
        .collect();
    for want in [
        ("--env", "agent/env.py:env"),
        ("--models", "base,tuned"),
        ("--dataset", "tasks"),
        ("--inference-url", "http://inference.test/v1"),
        ("--reasoning-effort", "low"),
        ("--inference-key-env", "INFERENCE_KEY"),
        ("--baseline", "base"),
        ("--max-drop", "0.02"),
        ("--gate-rule", "delta"),
        ("--max-error-rate", "0.1"),
        ("--samples", "3"),
        ("--max-turns", "4"),
        ("--timeout-s", "60"),
        ("--idempotency-key", "run-7"),
    ] {
        assert!(pairs.contains(&want), "{want:?} not forwarded: {argv}");
    }
    assert_eq!(lines[lines.len() - 2], "--json");
    assert_eq!(
        lines[lines.len() - 1],
        "url=http://grad.test key=grad_cli_test"
    );

    // No Python SDK: a usage error that says how to install it.
    let mut c = sb.grad(Some("http://grad.test"));
    c.env("GRAD_PYTHON", sb.path("no-such-python"));
    let ran = run(
        c,
        &[
            "eval",
            "--env",
            "env.py:env",
            "--models",
            "m",
            "--dataset",
            "d",
        ],
    );
    assert_eq!(ran.code, 2);
    assert!(
        ran.stderr.contains("pip install grad-sdk"),
        "{}",
        ran.stderr
    );

    // Agent-eval flags without --env, and --rubric with it, are usage errors.
    let ran = run(
        sb.grad(Some("http://grad.test")),
        &[
            "eval",
            "--models",
            "m",
            "--dataset",
            "d",
            "--inference-url",
            "http://x/v1",
        ],
    );
    assert_eq!(ran.code, 2, "{}", ran.stderr);
    let mut c = sb.grad(Some("http://grad.test"));
    c.env("GRAD_PYTHON", &fake);
    let ran = run(
        c,
        &[
            "eval",
            "--env",
            "env.py:env",
            "--models",
            "m",
            "--dataset",
            "d",
            "--rubric",
            "r.yaml",
        ],
    );
    assert_eq!(ran.code, 2, "{}", ran.stderr);

    // --dataset is optional with --env (env can supply tasks) and --resume is forwarded.
    let fake9 = sb.path("fake-python-9");
    let log9 = sb.path("argv9.txt");
    std::fs::write(
        &fake9,
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then exit 0; fi\nprintf '%s\\n' \"$@\" > {log}\nexit 9\n",
            log = log9.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&fake9, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut c = sb.grad(Some("http://grad.test"));
    c.env("GRAD_PYTHON", &fake9);
    let ran = run(
        c,
        &[
            "eval",
            "--env",
            "agent/env.py:env",
            "--models",
            "base",
            "--inference-url",
            "http://inference.test/v1",
            "--resume",
            "ev_123",
        ],
    );
    assert_eq!(ran.code, 9, "{}", ran.stderr);
    let argv9 = std::fs::read_to_string(&log9).unwrap();
    assert!(argv9.contains("--resume\nev_123"), "{argv9}");
    assert!(!argv9.contains("--dataset"), "{argv9}");
}

#[test]
fn eval_single_turn_gate_exits_8_on_regression_and_writes_step_summary() {
    let sb = Sandbox::new("evalgate");
    let completed = json!({
        "id": "ev_gated_1",
        "name": "sql-gate",
        "mode": "eval",
        "status": "completed",
        "models": ["sql-helper@2026-11-26-1"],
        "samples": 1,
        "pass_threshold": 0.5,
        "total_cost_usd": 0.01,
        "summary": [{
            "model": "sql-helper@2026-11-26-1",
            "overall": 0.70,
            "ci_low": 0.65,
            "ci_high": 0.75,
            "pass_at_k": {"pass@1": 0.70},
            "vs_baseline": {"delta": -0.15, "ci_low": -0.20, "ci_high": -0.10},
            "tasks": 50,
            "errors": 0,
            "tokens_per_task": 100,
            "cost_per_1k_tasks_usd": 0.20
        }],
        "progress": {"generated": 50, "total_outputs": 50, "pending_local_scores": 0},
        "gate": {
            "max_drop": 0.02,
            "rule": "significant",
            "passed": false,
            "regressed": ["sql-helper@2026-11-26-1"],
            "paired_tasks": 50,
            "min_detectable_drop": 0.015
        },
        "created_at": "2026-11-29T00:00:00Z"
    });
    let base_eval = json!({
        "id": "ev_base_main",
        "name": "nightly",
        "mode": "eval",
        "status": "completed",
        "models": ["qwen/qwen3-8b"],
        "samples": 1,
        "pass_threshold": 0.5,
        "total_cost_usd": 0.0,
        "summary": [],
        "progress": {"generated": 50, "total_outputs": 50, "pending_local_scores": 0},
        "created_at": "2026-11-29T00:00:00Z"
    });
    let completed_c = completed.clone();
    let base_c = base_eval.clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/evals") => Reply::json(200, json!({"data": [base_c], "next_cursor": null})),
        ("GET", "/v1/evals/ev_base_main") => Reply::json(200, base_c.clone()),
        ("POST", "/v1/evals") => Reply::json(202, completed_c.clone()),
        ("GET", "/v1/evals/ev_gated_1") => Reply::json(200, completed_c.clone()),
        _ => Reply::problem(404, "not_found", r.path()),
    });
    let summary_path = sb.path("step_summary.md");
    let mut c = sb.grad(Some(&srv.url));
    c.env("GITHUB_STEP_SUMMARY", &summary_path);
    let ran = run(
        c,
        &[
            "eval",
            "--models",
            "sql-helper@2026-11-26-1",
            "--dataset",
            "sql-holdout",
            "--baseline-eval",
            "name:nightly",
            "--max-drop",
            "0.02",
            "--wait",
            "--json",
        ],
    );
    assert_eq!(ran.code, 8, "stdout={} stderr={}", ran.stdout, ran.stderr);
    let err: Value = serde_json::from_str(&ran.stderr).expect("json error envelope");
    assert_eq!(err["error"]["code"], "eval_regressed");
    assert_eq!(err["error"]["exit_code"], 8);
    assert_eq!(
        err["error"]["details"]["regressed"],
        json!(["sql-helper@2026-11-26-1"])
    );
    let md = std::fs::read_to_string(&summary_path).unwrap();
    assert!(md.contains("**regressed**"), "{md}");
    assert!(md.contains("paired tasks 50"), "{md}");
    let create_body = srv.last("POST", "/v1/evals").unwrap().json();
    assert_eq!(
        create_body["baseline_eval"],
        json!({"id": "ev_base_main", "model": "qwen/qwen3-8b"})
    );
    assert_eq!(
        create_body["gate"],
        json!({"max_drop": 0.02, "rule": "significant"})
    );
}

#[test]
fn eval_plan_rejects_env_and_baseline_eval_name_paginates() {
    let sb = Sandbox::new("eval-plan-env");
    let base_eval = json!({
        "id": "ev_base_p2",
        "name": "nightly",
        "mode": "eval",
        "status": "completed",
        "models": ["qwen/qwen3-8b"],
        "samples": 1,
        "pass_threshold": 0.5,
        "total_cost_usd": 0.0,
        "summary": [],
        "progress": {"generated": 50, "total_outputs": 50, "pending_local_scores": 0},
        "created_at": "2026-11-29T00:00:00Z"
    });
    let other_eval = json!({
        "id": "ev_other",
        "name": "nightly-extra",
        "mode": "eval",
        "status": "completed",
        "models": ["qwen/qwen3-8b"],
        "samples": 1,
        "pass_threshold": 0.5,
        "total_cost_usd": 0.0,
        "summary": [],
        "progress": {"generated": 50, "total_outputs": 50, "pending_local_scores": 0},
        "created_at": "2026-11-29T00:00:00Z"
    });
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/evals") if r.query().contains("cursor=p2") => {
            Reply::json(200, json!({"data": [base_eval], "next_cursor": null}))
        }
        ("GET", "/v1/evals") => {
            Reply::json(200, json!({"data": [other_eval], "next_cursor": "p2"}))
        }
        ("GET", "/v1/evals/ev_base_p2") => Reply::json(200, base_eval.clone()),
        ("POST", "/v1/evals/plan") => Reply::json(
            200,
            json!({
                "dataset_version": 1,
                "estimated_tasks": 50,
                "estimated_model_calls": 50,
                "estimated_judge_calls": 0,
                "estimated_cost_usd": 0.1,
                "pass_threshold": 0.5,
                "judge_models": [],
                "warnings": []
            }),
        ),
        _ => Reply::problem(404, "not_found", r.path()),
    });

    // `grad eval plan --env ...` must refuse --env before making any API call.
    let bad = run(
        sb.grad(Some(&srv.url)),
        &[
            "eval",
            "plan",
            "--env",
            "agent/env.py:env",
            "--models",
            "m1",
            "--dataset",
            "calc",
            "--json",
        ],
    );
    assert_eq!(bad.code, 2, "stdout={} stderr={}", bad.stdout, bad.stderr);
    assert_eq!(bad.err_json()["error"]["code"], "usage_error");
    assert!(srv.requests().is_empty(), "plan --env should fail locally");

    // `name:nightly` resolves across pagination pages.
    let ok = run(
        sb.grad(Some(&srv.url)),
        &[
            "eval",
            "plan",
            "--models",
            "m1",
            "--dataset",
            "calc",
            "--baseline-eval",
            "name:nightly",
            "--json",
        ],
    );
    assert_eq!(ok.code, 0, "stdout={} stderr={}", ok.stdout, ok.stderr);
    let body = srv.last("POST", "/v1/evals/plan").unwrap().json();
    assert_eq!(
        body["baseline_eval"],
        json!({"id": "ev_base_p2", "model": "qwen/qwen3-8b"})
    );
}

#[test]
fn checkpoints_update_and_console_url_and_sampled_usage() {
    let sb = Sandbox::new("p9-cli");
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("PATCH", "/v1/checkpoints/ckpt_p9") => Reply::json(
            200,
            json!({
                "id": "ckpt_p9",
                "run_id": "run_1",
                "step": 12,
                "expires_at": null,
                "metadata": {"stage": "gold"},
                "console_url": "https://console.test/artifacts?checkpoint=ckpt_p9"
            }),
        ),
        ("GET", "/v1/trainers/trn_p9") => Reply::json(
            200,
            json!({
                "id": "trn_p9",
                "name": "sampler-p9",
                "model": "qwen/qwen3-32b",
                "mode": "sample",
                "adapter": {"kind": "lora", "rank": 32, "alpha": 32},
                "status": "ready",
                "step": 0,
                "next_seq": 1,
                "pending_ops": 0,
                "closing": false,
                "max_cost_usd": 5.0,
                "reserved_cost_usd": 0.0,
                "price_per_million_tokens": 1.0,
                "idle_timeout_s": 300,
                "max_seq_len": 4096,
                "usage": {"tokens": 18, "prompt_tokens": 8, "sampled_tokens": 10, "cost_usd": 0.001},
                "console_url": "https://console.test/trainers/trn_p9",
                "created_at": "2026-11-30T00:00:00Z"
            }),
        ),
        ("GET", "/v1/trainers/trn_p9/ops") => {
            Reply::json(200, json!({"data": [], "next_cursor": null}))
        }
        ("GET", "/v1/usage/summary") => Reply::json(
            200,
            json!({
                "from": "2026-11-01T00:00:00Z",
                "to": "2026-12-01T00:00:00Z",
                "cost_usd": 0.001,
                "tokens": 18,
                "sampled_tokens": 10,
                "records": 1,
                "by_kind": [{"kind": "trainer", "cost_usd": 0.001, "tokens": 18, "records": 1}],
                "top_runs": [],
                "top_evals": []
            }),
        ),
        _ => Reply::problem(404, "not_found", r.path()),
    });

    // Empty update fails locally with exit 2
    let empty = run(
        sb.grad(Some(&srv.url)),
        &["checkpoints", "update", "ckpt_p9"],
    );
    assert_eq!(empty.code, 2, "{}", empty.stderr);

    // Conflicting --ttl-s and --permanent fails locally with exit 2
    let conflict = run(
        sb.grad(Some(&srv.url)),
        &[
            "checkpoints",
            "update",
            "ckpt_p9",
            "--ttl-s",
            "600",
            "--permanent",
        ],
    );
    assert_eq!(conflict.code, 2, "{}", conflict.stderr);

    // Valid --permanent + --metadata PATCHes and shows console_url
    let updated = run(
        sb.grad(Some(&srv.url)),
        &[
            "checkpoints",
            "update",
            "ckpt_p9",
            "--permanent",
            "--metadata",
            r#"{"stage":"gold"}"#,
        ],
    );
    expect(&updated, 0);
    assert!(
        updated
            .stdout
            .contains("https://console.test/artifacts?checkpoint=ckpt_p9"),
        "{}",
        updated.stdout
    );
    assert_eq!(
        srv.last("PATCH", "/v1/checkpoints/ckpt_p9").unwrap().json(),
        json!({"ttl_s": null, "metadata": {"stage": "gold"}})
    );

    // `grad runs show` on a trainer displays mode, prompt/sampled tokens, and console URL
    let tr = run(sb.grad(Some(&srv.url)), &["runs", "show", "trn_p9"]);
    expect(&tr, 0);
    assert!(tr.stdout.contains("sample"), "{}", tr.stdout);
    assert!(tr.stdout.contains("8 prompt, 10 sampled"), "{}", tr.stdout);
    assert!(
        tr.stdout.contains("https://console.test/trainers/trn_p9"),
        "{}",
        tr.stdout
    );

    // `grad usage` displays sampled tokens when > 0
    let usage = run(sb.grad(Some(&srv.url)), &["usage"]);
    expect(&usage, 0);
    assert!(usage.stdout.contains("10 sampled"), "{}", usage.stdout);
}

#[test]
fn doctor_checks_health_models_permissions_and_failures() {
    use std::fs;
    let sb = Sandbox::new("doctor");
    let srv = MockServer::start(|req: &Recorded| match (req.method.as_str(), req.path()) {
        ("GET", "/health/ready") => {
            Reply::json(200, json!({"status": "ready", "version": "0.2.0"}))
        }
        ("GET", "/v1/base-models") => {
            if req.header("authorization") != Some("Bearer grad_secret_token_9999") {
                return Reply::problem(401, "unauthorized", "bad api key");
            }
            Reply::json(
                200,
                json!({
                    "data": [
                        {
                            "id": "qwen/qwen3-8b",
                            "family": "qwen3",
                            "modalities": ["text"],
                            "adapters": ["lora"],
                            "recipes": ["sft"],
                            "max_context_tokens": 32768,
                            "price_per_million_tokens_usd": 1.2
                        },
                        {
                            "id": "google/gemma-4-e2b-it",
                            "family": "gemma4",
                            "modalities": ["text", "image", "audio"],
                            "adapters": ["lora"],
                            "recipes": ["sft"],
                            "max_context_tokens": 32768,
                            "price_per_million_tokens_usd": 0.9
                        }
                    ]
                }),
            )
        }
        _ => Reply::problem(404, "not_found", "nope"),
    });

    // Save a valid profile with 0600 permissions.
    let mut login_cmd = sb.grad(None);
    login_cmd.env("GRADIATED_BASE_URL", &srv.url);
    let r = run_stdin(
        login_cmd,
        &["login", "--no-verify", "--api-key-stdin"],
        "grad_secret_token_9999\n",
    );
    expect(&r, 0);

    // 1. Healthy server + --json schema + key is never leaked in plaintext.
    let mut cmd = sb.grad(None);
    cmd.env("GRAD_NVIDIA_SMI", "/nonexistent-nvidia-smi")
        .env("GRAD_PYTHON", "/nonexistent-python");
    let ok = run(cmd, &["doctor", "--json"]);
    expect(&ok, 0);
    assert!(
        !ok.stdout.contains("grad_secret_token_9999")
            && !ok.stderr.contains("grad_secret_token_9999"),
        "raw api key leaked:\nstdout: {}\nstderr: {}",
        ok.stdout,
        ok.stderr
    );
    let body = ok.json();
    assert_eq!(body["ok"], true);
    assert_eq!(body["data"]["ok"], true);
    let checks = body["data"]["checks"].as_array().unwrap();
    assert_eq!(checks.len(), 5);
    let srv_check = checks.iter().find(|c| c["name"] == "server").unwrap();
    assert_eq!(srv_check["status"], "pass");
    assert!(
        srv_check["detail"]
            .as_str()
            .unwrap()
            .contains("2 models (1 multimodal)"),
        "{}",
        srv_check
    );

    let db = sb
        .dir
        .join("data/gradiated/local/workspace/workspace.sqlite3");
    assert!(!db.exists(), "doctor should not create a workspace");
    fs::create_dir_all(db.parent().unwrap()).unwrap();
    fs::write(&db, b"not a database").unwrap();
    let broken = run(sb.grad(None), &["doctor", "--json"]);
    expect(&broken, 1);
    let diagnostics = broken.err_json();
    let local = diagnostics["error"]["details"]["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "local")
        .unwrap();
    assert_eq!(local["status"], "fail");
    assert!(local["detail"]
        .as_str()
        .unwrap()
        .contains("workspace.sqlite3"));
    assert!(local["hint"].as_str().unwrap().contains("back up"));
    assert_eq!(fs::read(&db).unwrap(), b"not a database");
    fs::remove_file(&db).unwrap();
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute_batch("CREATE TABLE sample(id INTEGER)")
        .unwrap();

    let lock = rusqlite::Connection::open(&db).unwrap();
    lock.execute_batch("BEGIN EXCLUSIVE").unwrap();
    let busy = run(sb.grad(None), &["doctor", "--json"]);
    expect(&busy, 0);
    let diagnostics = busy.json();
    let local = diagnostics["data"]["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "local")
        .unwrap();
    assert_eq!(local["status"], "warn");
    assert!(local["detail"].as_str().unwrap().contains("busy"));
    assert!(!local["hint"].as_str().unwrap().contains("restor"));
    drop(lock);

    // 2. Permissive 0644 config file triggers a warning in both `grad doctor` and `grad config show`.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let cfg = sb.config_path();
        std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o644)).unwrap();

        let mut cmd = sb.grad(None);
        cmd.env("GRAD_NVIDIA_SMI", "/nonexistent-nvidia-smi")
            .env("GRAD_PYTHON", "/nonexistent-python");
        let perm = run(cmd, &["doctor", "--json"]);
        expect(&perm, 0);
        let cfg_check = perm.json()["data"]["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "config")
            .unwrap()
            .clone();
        assert_eq!(cfg_check["status"], "warn");
        assert!(
            cfg_check["hint"].as_str().unwrap().contains("chmod 600"),
            "{}",
            cfg_check
        );

        let show = run(sb.grad(None), &["config", "show"]);
        expect(&show, 0);
        assert!(
            show.stderr.contains("chmod 600"),
            "expected perm warning on stderr: {}",
            show.stderr
        );

        std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    // 3. Invalid API key fails `grad doctor` with non-zero exit and structured details.
    let mut bad_auth = sb.grad(Some(&srv.url));
    bad_auth
        .env("GRAD_NVIDIA_SMI", "/nonexistent-nvidia-smi")
        .env("GRAD_PYTHON", "/nonexistent-python");
    let failed = run(bad_auth, &["doctor", "--json"]);
    expect(&failed, 1);
    let err = failed.err_json();
    assert_eq!(err["ok"], false);
    assert_eq!(err["error"]["code"], "doctor_failed");
    assert_eq!(err["error"]["details"]["ok"], false);
    assert_eq!(err["error"]["details"]["summary"]["fail"], 1);

    // 4. `grad completions bash` alias works identically to `grad completion bash`.
    let comp = run(sb.grad(None), &["completions", "bash"]);
    expect(&comp, 0);
    assert!(comp.stdout.contains("_grad"), "{}", comp.stdout);
}

#[test]
fn standardized_verbs_commands_and_aliases() {
    let wire = |name: &str| -> Value {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("tests")
            .join("fixtures")
            .join("wire")
            .join(name);
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    let models_body = wire("models.json");
    let first_model = models_body["data"][0]["id"].as_str().unwrap().to_string();
    let plan_run_body = wire("plan-run.json");
    let run_queued_body = wire("run-queued.json");
    let run_completed_body = wire("run-completed.json");
    let metrics_body = wire("metrics-page.json");
    let checkpoints_body = wire("checkpoints.json");
    let plan_eval_body = wire("plan-eval.json");
    let eval_completed_body = wire("eval-completed.json");
    let eval_results_body = wire("eval-results.json");
    let eval_failures_body = wire("eval-failures.json");
    let dataset_body = wire("dataset.json");
    let render_body = wire("python-render.json");
    let upload_ticket_body = wire("upload-ticket.json");
    let mut import_done_body = wire("import-job-completed.json");
    // The import produced the version dataset.json is at (so its wait finds it ready).
    import_done_body["dataset_version"] = dataset_body["version"].clone();
    let artifact_body = wire("artifact.json");

    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/base-models") => Reply::json(200, models_body.clone()),
        ("POST", "/v1/runs/plan") => Reply::json(200, plan_run_body.clone()),
        ("POST", "/v1/runs") => Reply::json(201, run_queued_body.clone()),
        ("GET", "/v1/runs/run_1") => Reply::json(200, run_completed_body.clone()),
        ("GET", p) if p.starts_with("/v1/runs/") && p.ends_with("/metrics") => {
            Reply::json(200, metrics_body.clone())
        }
        ("GET", p) if p.starts_with("/v1/runs/") && p.ends_with("/checkpoints") => {
            Reply::json(200, checkpoints_body.clone())
        }
        ("POST", "/v1/evals/plan") => Reply::json(200, plan_eval_body.clone()),
        ("POST", "/v1/evals") => Reply::json(201, eval_completed_body.clone()),
        ("GET", "/v1/evals") => Reply::json(
            200,
            json!({"data": [eval_completed_body.clone()], "next_cursor": null}),
        ),
        ("GET", "/v1/evals/eval_1") => Reply::json(200, eval_completed_body.clone()),
        ("GET", "/v1/evals/eval_1/results") => Reply::json(200, eval_results_body.clone()),
        ("GET", "/v1/evals/eval_1/failures") => Reply::json(200, eval_failures_body.clone()),
        ("POST", "/v1/evals/eval_1/cancel") => Reply::json(200, eval_completed_body.clone()),
        ("GET", "/v1/datasets/support-prod") => Reply::json(200, dataset_body.clone()),
        ("POST", "/v1/datasets/support-prod/render") => Reply::json(200, render_body.clone()),
        ("POST", "/v1/datasets/support-prod/filter") => Reply::json(200, dataset_body.clone()),
        ("POST", "/v1/uploads") => Reply::json(201, upload_ticket_body.clone()),
        ("PUT", p) if p.starts_with("/blobs/uploads/") => Reply::bytes(200, vec![], vec![]),
        ("POST", "/v1/datasets/support-prod/imports") => Reply::json(202, import_done_body.clone()),
        ("GET", p) if p.starts_with("/v1/imports/") => Reply::json(200, import_done_body.clone()),
        ("GET", "/v1/artifacts/art_1") => Reply::json(200, artifact_body.clone()),
        ("GET", "/v1/checkpoints/ckpt_1") => Reply::json(
            200,
            json!({
                "id": "ckpt_1",
                "run_id": "run_1",
                "step": 10,
                "size_bytes": 1024,
                "created_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/keys/key_1") => Reply::json(
            200,
            json!({
                "id": "key_1",
                "name": "ci",
                "prefix": "grad_1234",
                "scopes": ["runs:read"],
                "created_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/artifact-imports") => Reply::json(
            200,
            json!({
                "data": [{
                    "id": "aimp_1",
                    "name": "my-lora",
                    "status": "completed",
                    "base_model": "qwen/qwen3-8b",
                    "format": "peft_lora",
                    "artifact_id": "art_1",
                    "error": null,
                    "created_at": "2026-11-27T04:35:21Z",
                    "updated_at": "2026-11-27T04:35:22Z"
                }],
                "next_cursor": null
            }),
        ),
        ("GET", "/v1/artifact-imports/aimp_1") => Reply::json(
            200,
            json!({
                "id": "aimp_1",
                "name": "my-lora",
                "status": "completed",
                "base_model": "qwen/qwen3-8b",
                "format": "peft_lora",
                "artifact_id": "art_1",
                "error": null,
                "created_at": "2026-11-27T04:35:21Z",
                "updated_at": "2026-11-27T04:35:22Z"
            }),
        ),
        ("POST", "/v1/datasets/support-prod/sources") => Reply::json(
            201,
            json!({
                "id": "src_1",
                "dataset": "support-prod",
                "provider": {"kind": "langfuse", "integration": "lf"},
                "schedule": null,
                "status": "active",
                "consecutive_failures": 0,
                "sample_rate": 1.0,
                "version_interval": 900,
                "records_today": 0,
                "pending_records": 0,
                "created_at": "2026-11-27T04:35:21Z",
                "updated_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/sources/src_1") => Reply::json(
            200,
            json!({
                "id": "src_1",
                "dataset": "support-prod",
                "provider": {"kind": "langfuse", "integration": "lf"},
                "schedule": null,
                "status": "active",
                "consecutive_failures": 0,
                "sample_rate": 1.0,
                "version_interval": 900,
                "records_today": 0,
                "pending_records": 0,
                "created_at": "2026-11-27T04:35:21Z",
                "updated_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("DELETE", "/v1/sources/src_1") => Reply::bytes(204, vec![], vec![]),
        ("GET", "/v1/trainers/trn_1") => Reply::json(
            200,
            json!({
                "id": "trn_1",
                "name": "grpo-math",
                "model": "qwen/qwen3-8b",
                "mode": "train",
                "status": "ready",
                "adapter": {"kind": "lora", "rank": 32, "alpha": 32},
                "step": 1,
                "next_seq": 2,
                "pending_ops": 0,
                "max_cost_usd": 10.0,
                "reserved_cost_usd": 0.0,
                "price_per_million_tokens": 1.0,
                "usage": {"tokens": 100, "cost_usd": 0.0001},
                "created_at": "2026-11-27T04:35:21Z",
                "updated_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/trainers/trn_1/ops") => {
            Reply::json(200, json!({"data": [], "next_cursor": null}))
        }
        ("GET", "/v1/usage/summary") => Reply::json(
            200,
            json!({
                "from": "2026-11-01T00:00:00Z",
                "to": "2026-11-30T23:59:59Z",
                "cost_usd": 0.0,
                "tokens": 0,
                "sampled_tokens": 0,
                "records": 0,
                "by_kind": [],
                "top_runs": [],
                "top_evals": [],
                "groups": []
            }),
        ),
        _ => Reply::problem(404, "not_found", r.path()),
    });
    let sb = Sandbox::new("std-verbs");
    let u = Some(srv.url.as_str());

    // 1. models get + base-models / ls aliases
    let r = run(
        sb.grad(u),
        &["models", "get", &first_model.to_ascii_uppercase(), "--json"],
    );
    expect(&r, 0);
    assert_eq!(r.json()["data"]["id"], first_model);
    let r = run(sb.grad(u), &["models", "get", "no/such-model"]);
    expect(&r, 4);
    expect(&run(sb.grad(u), &["base-models", "ls"]), 0);

    // 2. runs plan + runs create (--plan, --dry-run, --max-cost) + runs get + runs metrics + checkpoints pagination
    let r = run(
        sb.grad(u),
        &[
            "runs",
            "plan",
            "--dataset",
            "support-prod",
            "--name",
            "s",
            "--recipe",
            "sft",
            "--max-cost",
            "5",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("grad runs create"), "{}", r.stdout);
    assert_eq!(
        srv.last("POST", "/v1/runs/plan").unwrap().json()["max_cost_usd"],
        5.0
    );

    let r = run(
        sb.grad(u),
        &[
            "runs",
            "create",
            "--dataset",
            "support-prod",
            "--name",
            "s",
            "--recipe",
            "sft",
            "--plan",
        ],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("without --plan"), "{}", r.stdout);

    let r = run(
        sb.grad(u),
        &[
            "runs",
            "create",
            "--dataset",
            "support-prod",
            "--name",
            "s",
            "--recipe",
            "sft",
        ],
    );
    expect(&r, 0);
    assert!(srv.last("POST", "/v1/runs").is_some());

    let r = run(
        sb.grad(u),
        &[
            "train",
            "--dataset",
            "support-prod",
            "--name",
            "s",
            "--recipe",
            "sft",
            "--plan",
        ],
    );
    expect(&r, 0);

    expect(&run(sb.grad(u), &["runs", "get", "run_1"]), 0);
    expect(&run(sb.grad(u), &["runs", "metrics", "run_1"]), 0);
    expect(&run(sb.grad(u), &["runs", "logs", "run_1"]), 0);
    expect(
        &run(
            sb.grad(u),
            &["runs", "checkpoints", "run_1", "--limit", "5"],
        ),
        0,
    );
    assert!(srv
        .requests()
        .iter()
        .rev()
        .find(|r| r.method == "GET" && r.path().ends_with("/checkpoints"))
        .unwrap()
        .query()
        .contains("limit=5"));

    // 3. evals plural resource group (plan, create, create --plan, list, get, wait, results, failures, cancel) + eval --plan
    expect(
        &run(
            sb.grad(u),
            &["evals", "plan", "--models", "a", "--dataset", "d"],
        ),
        0,
    );
    expect(
        &run(
            sb.grad(u),
            &[
                "evals",
                "create",
                "--models",
                "a",
                "--dataset",
                "d",
                "--plan",
            ],
        ),
        0,
    );
    expect(
        &run(
            sb.grad(u),
            &["evals", "create", "--models", "a", "--dataset", "d"],
        ),
        0,
    );
    expect(
        &run(
            sb.grad(u),
            &["eval", "--models", "a", "--dataset", "d", "--plan"],
        ),
        0,
    );
    for args in [
        vec!["evals", "list"],
        vec!["evals", "ls"],
        vec!["evals", "get", "eval_1"],
        vec!["evals", "wait", "eval_1"],
        vec!["evals", "results", "eval_1"],
        vec!["evals", "failures", "eval_1"],
        vec!["evals", "cancel", "eval_1"],
    ] {
        expect(&run(sb.grad(u), &args), 0);
    }

    // 4. datasets render, datasets import file, datasets filter --name
    expect(&run(sb.grad(u), &["datasets", "render", "support-prod"]), 0);
    let traces = sb.path("traces.jsonl");
    std::fs::write(
        &traces,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n",
    )
    .unwrap();
    expect(
        &run(
            sb.grad(u),
            &[
                "datasets",
                "import",
                "file",
                traces.to_str().unwrap(),
                "--dataset",
                "support-prod",
            ],
        ),
        0,
    );
    expect(
        &run(
            sb.grad(u),
            &[
                "datasets",
                "filter",
                "support-prod",
                "--score",
                "resolved>=0.8",
                "--name",
                "good-view",
            ],
        ),
        0,
    );
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/filter")
            .unwrap()
            .json()["name"],
        "good-view"
    );

    // 5. datasets imports get, artifacts get / get-import / wait-import, sources create / get / delete, trainers get, usage summary, config get
    expect(
        &run(sb.grad(u), &["datasets", "imports", "get", "imp_1"]),
        0,
    );
    expect(&run(sb.grad(u), &["artifacts", "get", "art_1"]), 0);
    expect(
        &run(
            sb.grad(u),
            &["artifacts", "list-imports", "--status", "completed"],
        ),
        0,
    );
    expect(&run(sb.grad(u), &["artifacts", "get-import", "aimp_1"]), 0);
    expect(&run(sb.grad(u), &["artifacts", "wait-import", "aimp_1"]), 0);
    expect(&run(sb.grad(u), &["checkpoints", "get", "ckpt_1"]), 0);
    expect(&run(sb.grad(u), &["keys", "get", "key_1"]), 0);
    expect(
        &run(
            sb.grad(u),
            &["sources", "create", "support-prod", "--from", "lf"],
        ),
        0,
    );
    expect(&run(sb.grad(u), &["sources", "get", "src_1"]), 0);
    expect(&run(sb.grad(u), &["sources", "rm", "src_1"]), 0);
    expect(&run(sb.grad(u), &["runs", "get", "trn_1", "--ops", "0"]), 0);
    expect(
        &run(sb.grad(u), &["usage", "summary", "--group-by", "day"]),
        0,
    );
    expect(&run(sb.grad(None), &["config", "get"]), 0);

    // 6. Help text documents --plan (not --dry-run) as the canonical flag.
    let help = run(sb.grad(None), &["train", "--help"]);
    expect(&help, 0);
    assert!(help.stdout.contains("--plan"), "{}", help.stdout);
    assert!(!help.stdout.contains("--dry-run"), "{}", help.stdout);
}

#[test]
fn unified_runs_list_merges_managed_and_interactive_and_filters_samples_and_kinds() {
    let mut r_running = run_obj("run_a", "sft-prod", "running");
    r_running["recipe_kind"] = json!("sft");
    r_running["created_at"] = json!("2026-11-30T11:30:00.000Z");

    let mut r_done = run_obj("run_b", "router-prod", "completed");
    r_done["recipe_kind"] = json!("router");
    r_done["created_at"] = json!("2026-11-30T09:00:00.000Z");

    let mut t_ready = trainer_obj("trn_ready", "grpo-math", "ready");
    t_ready["mode"] = json!("train");
    t_ready["total_steps"] = json!(50);
    t_ready["created_at"] = json!("2026-11-30T12:00:00.000Z");

    let mut t_parked = trainer_obj("trn_parked", "grpo-idle", "parked");
    t_parked["mode"] = json!("train");
    t_parked["created_at"] = json!("2026-11-30T11:00:00.000Z");

    let mut t_closed = trainer_obj("trn_closed", "grpo-done", "closed");
    t_closed["mode"] = json!("train");
    t_closed["created_at"] = json!("2026-11-30T10:00:00.000Z");

    let mut t_sample = trainer_obj("trn_sample", "playground-chat", "ready");
    t_sample["mode"] = json!("sample");
    t_sample["created_at"] = json!("2026-11-30T13:00:00.000Z");

    let all_runs = [r_running, r_done];
    let all_trainers = [t_sample, t_ready, t_parked, t_closed];

    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/runs") => {
            let qm = r.query_map();
            let filtered: Vec<Value> = all_runs
                .iter()
                .filter(|item| {
                    if let Some(st) = qm.get("status") {
                        let allowed: Vec<&str> = st.split(',').collect();
                        if !allowed.contains(&item["status"].as_str().unwrap_or("")) {
                            return false;
                        }
                    }
                    if let Some(q) = qm.get("q") {
                        let ql = q.to_lowercase();
                        let name = item["name"].as_str().unwrap_or("").to_lowercase();
                        let id = item["id"].as_str().unwrap_or("").to_lowercase();
                        if !name.contains(&ql) && !id.contains(&ql) {
                            return false;
                        }
                    }
                    true
                })
                .cloned()
                .collect();
            Reply::json(200, json!({"data": filtered, "next_cursor": null}))
        }
        ("GET", "/v1/trainers") => {
            let qm = r.query_map();
            if qm.get("cursor").map(String::as_str) == Some("t_page2") {
                return Reply::json(200, json!({"data": [], "next_cursor": null}));
            }
            let filtered: Vec<Value> = all_trainers
                .iter()
                .filter(|item| {
                    if let Some(q) = qm.get("q") {
                        let ql = q.to_lowercase();
                        let name = item["name"].as_str().unwrap_or("").to_lowercase();
                        let id = item["id"].as_str().unwrap_or("").to_lowercase();
                        if !name.contains(&ql) && !id.contains(&ql) {
                            return false;
                        }
                    }
                    true
                })
                .cloned()
                .collect();
            Reply::json(200, json!({"data": filtered, "next_cursor": null}))
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });

    let sb = Sandbox::new("unified-runs-list");
    let u = Some(srv.url.as_str());

    // Default `grad runs list`: merges managed + interactive newest-first, hides mode="sample",
    // shows TYPE column and `Paused ($0/hr)` for parked trainers.
    let r = run(sb.grad(u), &["runs", "list"]);
    expect(&r, 0);
    let lines: Vec<&str> = r.stdout.lines().collect();
    assert_eq!(
        lines[0].split_whitespace().collect::<Vec<_>>(),
        ["ID", "NAME", "TYPE", "STATUS", "STEP", "COST", "CREATED"]
    );
    let ids: Vec<&str> = lines[1..]
        .iter()
        .map(|l| l.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(
        ids,
        vec!["trn_ready", "run_a", "trn_parked", "trn_closed", "run_b"],
        "{}",
        r.stdout
    );
    assert!(lines[1].contains("interactive"), "{}", lines[1]);
    assert!(lines[2].contains("sft"), "{}", lines[2]);
    assert!(lines[3].contains("Paused ($0/hr)"), "{}", lines[3]);
    assert!(!r.stdout.contains("trn_sample"), "{}", r.stdout);
    assert!(
        r.stderr
            .contains("hid 1 sample session; pass --samples to include"),
        "{}",
        r.stderr
    );

    // `--samples` includes mode="sample" sessions with TYPE = sample.
    let r = run(sb.grad(u), &["runs", "list", "--samples"]);
    expect(&r, 0);
    let lines: Vec<&str> = r.stdout.lines().collect();
    assert!(lines[1].starts_with("trn_sample"), "{}", lines[1]);
    assert!(lines[1].contains("sample"), "{}", lines[1]);

    // `--json` preserves raw `"parked"` status and tags each item with `"kind"`.
    let r = run(sb.grad(u), &["--json", "runs", "list"]);
    expect(&r, 0);
    let data = r.json()["data"]["data"].as_array().unwrap().clone();
    assert_eq!(data.len(), 5);
    assert_eq!(data[0]["id"], "trn_ready");
    assert_eq!(data[0]["kind"], "interactive");
    assert_eq!(data[1]["id"], "run_a");
    assert_eq!(data[1]["kind"], "managed");
    assert_eq!(data[2]["id"], "trn_parked");
    assert_eq!(data[2]["status"], "parked");

    // `--kind managed` shows only managed runs.
    let r = run(sb.grad(u), &["--json", "runs", "list", "--kind", "managed"]);
    expect(&r, 0);
    let data = r.json()["data"]["data"].as_array().unwrap().clone();
    assert_eq!(data.len(), 2);
    assert!(data.iter().all(|x| x["kind"] == "managed"));

    // `--kind interactive` shows only interactive trainers (still hiding sample by default).
    let r = run(
        sb.grad(u),
        &["--json", "runs", "list", "--kind", "interactive"],
    );
    expect(&r, 0);
    let data = r.json()["data"]["data"].as_array().unwrap().clone();
    assert_eq!(data.len(), 3);
    assert!(data.iter().all(|x| x["kind"] == "interactive"));

    // `--status running` matches running managed runs AND loading/ready trainers.
    let r = run(
        sb.grad(u),
        &["--json", "runs", "list", "--status", "running"],
    );
    expect(&r, 0);
    let ids: Vec<String> = r.json()["data"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, vec!["trn_ready", "run_a"]);

    // `--status paused` and `--status parked` match parked trainers cleanly.
    for st in ["paused", "parked"] {
        let r = run(sb.grad(u), &["--json", "runs", "list", "--status", st]);
        expect(&r, 0);
        let items = r.json()["data"]["data"].as_array().unwrap().clone();
        assert_eq!(items.len(), 1, "status={st}");
        assert_eq!(items[0]["id"], "trn_parked");
        assert_eq!(items[0]["status"], "parked");
    }

    // `--status completed` matches completed managed runs AND closed trainers.
    let r = run(
        sb.grad(u),
        &["--json", "runs", "list", "--status", "completed"],
    );
    expect(&r, 0);
    let ids: Vec<String> = r.json()["data"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, vec!["trn_closed", "run_b"]);

    // `--search` filters both managed runs and interactive trainers.
    let r = run(sb.grad(u), &["--json", "runs", "list", "--search", "grpo"]);
    expect(&r, 0);
    let ids: Vec<String> = r.json()["data"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, vec!["trn_ready", "trn_parked", "trn_closed"]);

    // `--limit` truncates the merged chronological list.
    let r = run(sb.grad(u), &["--json", "runs", "list", "--limit", "2"]);
    expect(&r, 0);
    let ids: Vec<String> = r.json()["data"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, vec!["trn_ready", "run_a"]);

    // `grad runs list --kind interactive` displays `Paused ($0/hr)` in human output
    // while keeping raw `"parked"` in `--json`, and `grad trainers` is removed.
    let r = run(sb.grad(u), &["runs", "list", "--kind", "interactive"]);
    expect(&r, 0);
    assert!(r.stdout.contains("Paused ($0/hr)"), "{}", r.stdout);
    let r = run(
        sb.grad(u),
        &["--json", "runs", "list", "--kind", "interactive"],
    );
    expect(&r, 0);
    let parked = r.json()["data"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["id"] == "trn_parked")
        .unwrap()
        .clone();
    assert_eq!(parked["status"], "parked");
    expect(&run(sb.grad(u), &["trainers", "list"]), 2);
}

#[test]
fn unified_runs_get_watch_and_stop_auto_dispatch_runs_and_trainers() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let watch_polls = Arc::new(AtomicUsize::new(0));
    let watch_polls_srv = watch_polls.clone();

    let mut r_shared = run_obj("run_shared", "shared-exp", "running");
    r_shared["created_at"] = json!("2026-11-30T10:00:00.000Z");

    let mut t_shared = trainer_obj("trn_shared", "shared-exp", "ready");
    t_shared["created_at"] = json!("2026-11-30T12:00:00.000Z");

    let mut t_parked = trainer_obj("trn_idle", "grpo-idle", "parked");
    t_parked["created_at"] = json!("2026-11-30T11:00:00.000Z");

    let mut t_watch = trainer_obj("trn_watch", "grpo-watch", "parked");
    t_watch["created_at"] = json!("2026-11-30T11:30:00.000Z");

    let runs_list = vec![r_shared.clone()];
    let trainers_list = vec![t_shared.clone(), t_watch.clone(), t_parked.clone()];

    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/runs") => Reply::json(200, json!({"data": runs_list, "next_cursor": null})),
        ("GET", "/v1/runs/run_shared") => Reply::json(200, r_shared.clone()),
        ("POST", "/v1/runs/run_shared/cancel") => {
            Reply::json(200, run_obj("run_shared", "shared-exp", "cancelled"))
        }
        ("GET", "/v1/trainers") => {
            Reply::json(200, json!({"data": trainers_list, "next_cursor": null}))
        }
        ("GET", "/v1/trainers/trn_idle") => Reply::json(200, t_parked.clone()),
        ("GET", "/v1/trainers/trn_shared") => Reply::json(200, t_shared.clone()),
        ("GET", "/v1/trainers/trn_watch") => {
            let n = watch_polls_srv.fetch_add(1, Ordering::SeqCst);
            let mut t = t_watch.clone();
            if n >= 1 {
                t["status"] = json!("closed");
                t["closed_at"] = json!("2026-11-30T11:35:00.000Z");
            }
            Reply::json(200, t)
        }
        ("GET", p) if p.starts_with("/v1/trainers/") && p.ends_with("/ops") => Reply::json(
            200,
            json!({"data": [
                {"id": "op_1", "trainer_id": "trn_idle", "seq": 1, "type": "optim_step", "status": "done",
                 "result": {"type": "optim_step", "step": 12, "grad_norm": 0.5, "skipped": false},
                 "usage": {"tokens": 0, "cost_usd": 0}, "created_at": "t",
                 "started_at": "2026-11-30T11:00:01Z", "finished_at": "2026-11-30T11:00:02Z"}
            ], "next_cursor": null}),
        ),
        ("GET", "/v1/trainers/trn_idle/snapshots") => Reply::json(
            200,
            json!({"data": [
                {"seq": 4, "step": 12, "status": "live", "created_at": "2026-11-30T11:00:00Z"}
            ]}),
        ),
        ("DELETE", "/v1/trainers/trn_idle/snapshots/4") => Reply::json(
            200,
            json!({"seq": 4, "step": 12, "status": "released", "created_at": "2026-11-30T11:00:00Z", "released_at": "2026-11-30T11:01:00Z"}),
        ),
        ("POST", p) if p.starts_with("/v1/trainers/") && p.ends_with("/close") => {
            let id = p.split('/').nth(3).unwrap();
            let status = if r.json()["abort"] == json!(true) {
                "ready"
            } else {
                "closed"
            };
            let mut t = trainer_obj(id, "grpo-idle", status);
            if r.json()["abort"] == json!(true) {
                t["pending_ops"] = json!(1);
            }
            Reply::json(200, t)
        }
        ("GET", _) => Reply::problem(404, "not_found", "not found"),
        _ => Reply::problem(404, "not_found", "no route"),
    });

    let sb = Sandbox::new("unified-runs-dispatch");
    let u = Some(srv.url.as_str());

    // 1. `grad runs get trn_...` (and aliases `inspect`, `show`) dispatches to trainer get,
    // displaying Paused ($0/hr) + detail text in human output and raw `"parked"` in JSON.
    for verb in ["get", "inspect", "show"] {
        let r = run(sb.grad(u), &["runs", verb, "trn_idle"]);
        expect(&r, 0);
        assert!(
            r.stdout
                .contains("Paused ($0/hr) — Idle — state saved, no GPU held; resumes on next op"),
            "verb={verb}:\n{}",
            r.stdout
        );
        assert!(r.stdout.contains("optim_step"), "{}", r.stdout);
    }

    let r = run(sb.grad(u), &["--json", "runs", "get", "trn_idle"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["trainer"]["id"], "trn_idle");
    assert_eq!(r.json()["data"]["trainer"]["status"], "parked");

    // `--yaml` on a trainer errors cleanly (exit 2); `--ops` on a managed run errors cleanly (exit 2).
    let r = run(sb.grad(u), &["runs", "get", "trn_idle", "--yaml"]);
    expect(&r, 2);
    assert!(r.stderr.contains("--yaml"), "{}", r.stderr);

    let r = run(sb.grad(u), &["runs", "get", "run_shared", "--ops", "5"]);
    expect(&r, 2);
    assert!(r.stderr.contains("--ops"), "{}", r.stderr);

    // 2. Name resolution on `grad runs get <name>`:
    // Unambiguous trainer name resolves directly to the trainer.
    let r = run(sb.grad(u), &["--json", "runs", "get", "grpo-idle"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["trainer"]["id"], "trn_idle");

    // Shared name across managed run + interactive trainer picks newest (`trn_shared`)
    // and emits a clear disambiguation warning naming both ids.
    let r = run(sb.grad(u), &["--json", "runs", "get", "shared-exp"]);
    expect(&r, 0);
    let j = r.json();
    assert_eq!(j["data"]["trainer"]["id"], "trn_shared");
    let warnings = j["warnings"].as_array().unwrap();
    assert!(
        warnings[0].as_str().unwrap().contains("run_shared")
            && warnings[0].as_str().unwrap().contains("trn_shared"),
        "{:?}",
        warnings
    );

    // 3. `grad runs watch trn_...` (plain mode on non-TTY) shows Paused ($0/hr) and finishes when closed.
    let r = run(sb.grad(u), &["--plain", "runs", "watch", "trn_watch"]);
    expect(&r, 0);
    assert!(r.stdout.contains("Paused ($0/hr)"), "{}", r.stdout);
    assert!(r.stdout.contains("closed"), "{}", r.stdout);

    // `grad runs watch <trainer-name>` resolves by name and watches the trainer (now closed).
    let r = run(sb.grad(u), &["--json", "runs", "watch", "grpo-watch"]);
    expect(&r, 0);
    assert_eq!(r.json()["data"]["id"], "trn_watch");
    assert_eq!(r.json()["data"]["status"], "closed");

    // Machine-readable reattachment to the same interactive trainer.
    watch_polls.store(0, Ordering::SeqCst);
    let r = run(
        sb.grad(u),
        &["runs", "watch", "trn_watch", "--progress-jsonl"],
    );
    expect(&r, 0);
    let lines: Vec<Value> = r
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines[0]["trainer"]["status"], "parked");
    assert_eq!(lines[1]["trainer"]["status"], "closed");
    assert_eq!(lines[2]["type"], "result");

    // 4. `grad runs cancel trn_...` and `grad runs stop trn_...` close the trainer,
    // with and without `--abort`.
    let r = run(sb.grad(u), &["runs", "stop", "trn_idle"]);
    expect(&r, 0);
    assert!(
        r.stdout.contains("✓ Trainer trn_idle is closed"),
        "{}",
        r.stdout
    );
    assert_ne!(
        srv.last("POST", "/v1/trainers/trn_idle/close")
            .unwrap()
            .json()["abort"],
        json!(true)
    );

    let r = run(sb.grad(u), &["runs", "cancel", "trn_shared", "--abort"]);
    expect(&r, 0);
    assert_eq!(
        srv.last("POST", "/v1/trainers/trn_shared/close")
            .unwrap()
            .json(),
        json!({"abort": true})
    );
    assert!(
        r.stdout.contains("✓ Closing trainer trn_shared"),
        "{}",
        r.stdout
    );

    // `--abort` on a managed run fails cleanly with exit 2.
    let r = run(sb.grad(u), &["runs", "stop", "run_shared", "--abort"]);
    expect(&r, 2);
    assert!(r.stderr.contains("--abort"), "{}", r.stderr);

    // `grad runs stop <name>` on unambiguous open trainer name closes it.
    let r = run(sb.grad(u), &["runs", "stop", "grpo-idle"]);
    expect(&r, 0);
    assert!(r.stdout.contains("trn_idle"), "{}", r.stdout);

    // `grad runs stop <shared-name>` fails with exit 5 (`ambiguous_run_name`) showing both ids,
    // and `--latest` picks the newest (`trn_shared`).
    let r = run(sb.grad(u), &["--json", "runs", "stop", "shared-exp"]);
    expect(&r, 5);
    let e = r.err_json();
    assert_eq!(e["error"]["code"], "ambiguous_run_name");
    let msg = e["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("run_shared") && msg.contains("trn_shared"),
        "{msg}"
    );

    let r = run(sb.grad(u), &["runs", "stop", "shared-exp", "--latest"]);
    expect(&r, 0);
    assert!(r.stdout.contains("trn_shared"), "{}", r.stdout);

    // 5. `grad runs snapshots list|release` manages sampling snapshots on interactive trainers
    // and rejects managed runs cleanly.
    let r = run(sb.grad(u), &["runs", "snapshots", "list", "trn_idle"]);
    expect(&r, 0);
    assert!(r.stdout.contains("live"), "{}", r.stdout);
    let r = run(sb.grad(u), &["runs", "snapshots", "list", "grpo-idle"]);
    expect(&r, 0);
    assert!(r.stdout.contains("live"), "{}", r.stdout);
    let r = run(
        sb.grad(u),
        &["runs", "snapshots", "release", "trn_idle", "4"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("Released snapshot #4"), "{}", r.stdout);
    let r = run(
        sb.grad(u),
        &["runs", "snapshots", "release", "trn_idle", "--all"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("Released 1 snapshot"), "{}", r.stdout);
    let r = run(sb.grad(u), &["runs", "snapshots", "list", "run_shared"]);
    expect(&r, 2);
    assert!(r.stderr.contains("interactive trainers"), "{}", r.stderr);
}

#[test]
fn datasets_delete_and_s3_403_has_no_bogus_scope_hint() {
    let srv = MockServer::start(|r| {
        match (r.method.as_str(), r.path()) {
        ("DELETE", "/v1/datasets/ephemeral") => Reply::bytes(204, vec![], vec![]),
        ("DELETE", "/v1/datasets/busy-ds") => {
            Reply::problem(409, "dataset_in_use", "Dataset 'busy-ds' is referenced by run_1.")
        }
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({
                "upload_id": "up_s3_fail",
                "method": "PUT",
                "url": "/s3-presigned/up_s3_fail?X-Amz-Signature=deadbeef",
                "headers": {},
                "expires_at": "2030-01-01T00:00:00Z"
            }),
        ),
        ("PUT", "/s3-presigned/up_s3_fail") => Reply::bytes(
            403,
            vec![("content-type", "application/xml".into())],
            b"<Error><Code>SignatureDoesNotMatch</Code><Message>The request signature we calculated does not match.</Message></Error>".to_vec(),
        ),
        _ => Reply::problem(404, "dataset_not_found", "Dataset not found."),
    }
    });
    let sb = Sandbox::new("datasets-delete-and-s3-403");
    let u = Some(srv.url.as_str());

    // 1. `grad datasets delete ephemeral --json` succeeds.
    let r = run(sb.grad(u), &["datasets", "delete", "ephemeral", "--json"]);
    expect(&r, 0);
    assert_eq!(
        r.json()["data"],
        json!({"name": "ephemeral", "deleted": true})
    );

    // 2. `grad datasets rm busy-ds` surfaces 409 conflict with exit code 5.
    let r = run(sb.grad(u), &["datasets", "rm", "busy-ds"]);
    expect(&r, 5);
    assert!(r.stderr.contains("run_1"), "{}", r.stderr);

    // 3. Presigned S3 403 XML during `grad datasets import file` does NOT show the bogus API-key scope hint
    //    and does NOT exit with EXIT_AUTH (3).
    let file = sb.path("sample.jsonl");
    std::fs::write(&file, "{\"messages\":[]}\n").unwrap();
    let r = run(
        sb.grad(u),
        &[
            "datasets",
            "import",
            "file",
            file.to_str().unwrap(),
            "--dataset",
            "s3-test",
        ],
    );
    expect(&r, 1);
    assert!(
        r.stderr.contains("SignatureDoesNotMatch"),
        "expected S3 error code in stderr: {}",
        r.stderr
    );
    assert!(
        !r.stderr.contains("grad keys create"),
        "must not emit API-key scope hint on S3 403: {}",
        r.stderr
    );
}

#[test]
fn cli_polish_render_usage_help_models_integrations_and_hf_config_hint() {
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/datasets/demo/render") => Reply::json(
            200,
            json!({
                "dataset": "demo",
                "model": "qwen/qwen3-8b",
                "template_revision": "qwen3@3",
                "token_counts": "exact",
                "examples": [{
                    "record_id": "rec_1",
                    "total_tokens": 12,
                    "trained_tokens": 6,
                    "trained_fraction": 0.5,
                    "spans": [
                        {"trained": false, "text": "user prompt"},
                        {"trained": true, "text": "line one\nline two\nline three"}
                    ]
                }]
            }),
        ),
        ("GET", "/v1/usage") => Reply::json(
            200,
            json!({
                "data": [{
                    "id": "use_1",
                    "kind": "trainer",
                    "ref_id": "trn_abc123",
                    "ref_name": "rl-run",
                    "run_id": null,
                    "attempt": 1,
                    "tokens_from": 0,
                    "tokens_through": 500,
                    "tokens": 500,
                    "cost_usd": 0.0005,
                    "price_version": "p1",
                    "billed_by": "grad",
                    "idempotency_key": "k1",
                    "created_at": "2026-12-01T10:00:00Z"
                }],
                "next_cursor": null
            }),
        ),
        ("GET", "/v1/base-models") => Reply::json(
            200,
            json!({
                "data": [{
                    "id": "qwen/qwen3-8b",
                    "hf_repo": "Qwen/Qwen3-8B",
                    "family": "llm",
                    "modalities": ["text"],
                    "adapters": ["lora"],
                    "recipes": ["sft", "decision", "reward"],
                    "default_for": ["sft"],
                    "price_per_million_tokens_usd": 1.0,
                    "max_context_tokens": 32768,
                    "template_revision": "qwen3@3",
                    "calibrated_lrs": {"sft": 0.0001, "rl": 0.00002},
                    "min_gpu_memory_gb": 48.0
                }]
            }),
        ),
        ("GET", "/v1/integrations") => Reply::json(
            200,
            json!({
                "data": [{
                    "id": "int_0123456789abcdef01234567",
                    "workspace_id": "ws_1",
                    "name": "hf",
                    "provider": "huggingface",
                    "host": "https://huggingface.co",
                    "status": "pending",
                    "last_error": null,
                    "last_checked_at": null,
                    "used_by": {"count": 0, "sources": [], "imports": [], "runs": []},
                    "created_at": "2026-12-01T10:00:00Z",
                    "updated_at": "2026-12-01T10:00:00Z"
                }],
                "next_cursor": null
            }),
        ),
        ("POST", "/v1/datasets/gsm/imports") => Reply::json(
            202,
            json!({
                "id": "imp_hf1",
                "workspace_id": "ws_1",
                "dataset": "gsm",
                "status": "failed",
                "source": {"kind": "hf", "repo": "openai/gsm8k"},
                "connector": "auto",
                "attempt": 1,
                "imported_count": 0,
                "dropped_count": 0,
                "detected_scores": [],
                "drop_reasons": [],
                "dataset_version": null,
                "error": "ValueError: Config name is missing. Please pick one among the available configs: ['main', 'socratic']",
                "created_at": "2026-12-01T10:00:00Z",
                "updated_at": "2026-12-01T10:00:00Z"
            }),
        ),
        ("GET", "/v1/imports/imp_hf1") => Reply::json(
            200,
            json!({
                "id": "imp_hf1",
                "workspace_id": "ws_1",
                "dataset": "gsm",
                "status": "failed",
                "source": {"kind": "hf", "repo": "openai/gsm8k"},
                "connector": "auto",
                "attempt": 1,
                "imported_count": 0,
                "dropped_count": 0,
                "detected_scores": [],
                "drop_reasons": [],
                "dataset_version": null,
                "error": "ValueError: Config name is missing. Please pick one among the available configs: ['main', 'socratic']",
                "created_at": "2026-12-01T10:00:00Z",
                "updated_at": "2026-12-01T10:00:00Z"
            }),
        ),
        other => panic!("unexpected {:?}", other),
    });
    let sb = Sandbox::new("cli-polish");
    let u = Some(srv.url.as_str());

    // 1. `grad --help` has no stale Cloud-coming-soon copy.
    let help = run(sb.grad(None), &["--help"]);
    expect(&help, 0);
    assert!(
        !help.stdout.contains("Gradiated Cloud is coming soon"),
        "{}",
        help.stdout
    );

    // 2. `grad datasets render --preserve-thinking` sends preserve_thinking=true and prefixes TRAIN on EVERY line.
    let r = run(
        sb.grad(u),
        &["datasets", "render", "demo", "--preserve-thinking"],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("TRAIN │ line one"), "{}", r.stdout);
    assert!(r.stdout.contains("TRAIN │ line two"), "{}", r.stdout);
    assert!(r.stdout.contains("TRAIN │ line three"), "{}", r.stdout);
    let render_req = srv.last("POST", "/v1/datasets/demo/render").unwrap();
    assert_eq!(render_req.json()["preserve_thinking"], json!(true));

    // 3. `grad usage list --run trn_abc123` passes run_id=trn_abc123 directly.
    let r = run(sb.grad(u), &["usage", "list", "--run", "trn_abc123"]);
    expect(&r, 0);
    assert!(r.stdout.contains("trn_abc123"), "{}", r.stdout);
    let usage_req = srv.last("GET", "/v1/usage").unwrap();
    assert_eq!(
        usage_req.query_map().get("run_id").map(String::as_str),
        Some("trn_abc123")
    );

    // 4. `grad models list` uses decision-model/reward-model; `grad models get` shows template, min GPU, calibrated LRs.
    let r = run(sb.grad(u), &["models", "list"]);
    expect(&r, 0);
    assert!(r.stdout.contains("decision-model"), "{}", r.stdout);
    assert!(r.stdout.contains("reward-model"), "{}", r.stdout);
    let r = run(sb.grad(u), &["models", "get", "qwen/qwen3-8b"]);
    expect(&r, 0);
    assert!(r.stdout.contains("qwen3@3"), "{}", r.stdout);
    assert!(r.stdout.contains("48 GB"), "{}", r.stdout);
    assert!(r.stdout.contains("sft=1e-4"), "{}", r.stdout);
    assert!(r.stdout.contains("rl=2e-5"), "{}", r.stdout);

    // 5. `grad integrations list`: name, provider, host and status; no secret names or allowed hosts.
    let r = run(sb.grad(u), &["integrations", "list"]);
    expect(&r, 0);
    for want in ["hf", "huggingface", "https://huggingface.co", "pending"] {
        assert!(r.stdout.contains(want), "{}: {}", want, r.stdout);
    }
    assert!(
        !r.stdout.to_lowercase().contains("allowed") && !r.stdout.contains("secret"),
        "{}",
        r.stdout
    );

    // 6. `grad datasets import hf` missing config surfaces `--config <name>` hint.
    let r = run(
        sb.grad(u),
        &["datasets", "import", "hf", "openai/gsm8k", "--name", "gsm"],
    );
    expect(&r, 7);
    assert!(r.stderr.contains("--config <name>"), "{}", r.stderr);
}

const WS: &str = "0198ae50-94d8-7d4d-a8be-9f9b44b8c774";

fn decision_artifact() -> Value {
    json!({"id": "ticket-triage@2026-12-03-1", "name": "ticket-triage", "version": "2026-12-03-1",
           "format": "decision_bundle", "base_model": "gradiated/linden-1", "recipe_kind": "decision",
           "sha256": "ab".repeat(32), "size_bytes": 2048, "run_id": "run_1",
           "manifest": {"format_version": 3, "questions": {
               "category": {"type": "choice", "options": ["billing", "other"], "instructions": "Route it.",
                            "criteria": {"billing": "Charges", "other": null}},
               "urgent": {"type": "noul", "options": ["true", "false"], "instructions": null, "criteria": null}}},
           "created_at": "2026-12-03T10:00:42.000Z"})
}

fn router_artifact() -> Value {
    json!({"id": "support-router@2026-12-03-1", "name": "support-router", "version": "2026-12-03-1",
           "format": "router_bundle", "base_model": "qwen/qwen3.5-2b", "recipe_kind": "router",
           "sha256": "cd".repeat(32), "size_bytes": 4096, "run_id": "run_3",
           "manifest": {"format_version": 3, "candidates": ["deepseek/deepseek-v4.1-flash", "anthropic/claude-sonnet-5.5"],
                        "fallback_model": "anthropic/claude-sonnet-5.5"},
           "created_at": "2026-12-03T10:00:42.000Z"})
}

fn cloud_version(qualification: &str, production: bool) -> Value {
    json!({"id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774", "name": "2026-12-03-1", "model": "ticket-triage",
           "training_run_id": null, "base_model_id": "gradiated/linden-1", "status": "available",
           "is_production": production, "created_at": "2026-12-03T10:01:00.000Z",
           "adapter": {"format": "decision_bundle"}, "qualification": {"outcome": qualification}})
}

/// Gradiated Cloud for `grad deploy`: publish answers `pending` `pending_publishes` times, and
/// promote 503 `busy_promotes` times, before they succeed.
fn deploy_api(
    cloud: bool,
    pending_publishes: usize,
    busy_promotes: usize,
    outcome: &'static str,
) -> MockServer {
    let publishes = Arc::new(AtomicUsize::new(0));
    let promotes = Arc::new(AtomicUsize::new(0));
    MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({"workspace_id": WS, "workspace_name": "Acme", "auth_kind": "api_key",
                   "deployment_mode": if cloud { "cloud" } else { "self-hosted" }}),
        ),
        ("GET", "/api/v1/credentials/current") => Reply::json(
            200,
            json!({"type": "api_key", "id": WS, "organization_id": WS, "workspace_id": WS,
                   "workspace_name": "Acme", "organization_name": "Acme Inc", "organization_slug": "acme"}),
        ),
        ("GET", "/v1/artifacts/ticket-triage%40latest")
        | ("GET", "/v1/artifacts/ticket-triage%402026-12-03-1") => {
            Reply::json(200, decision_artifact())
        }
        ("GET", "/v1/artifacts/ticket-triage%402026-12-03-0") => {
            let mut a = decision_artifact();
            a["id"] = json!("ticket-triage@2026-12-03-0");
            a["manifest"]["calibrated"] = json!(false);
            Reply::json(200, a)
        }
        ("GET", "/v1/artifacts/ticket-triage%40text") => {
            let mut artifact = decision_artifact();
            artifact["manifest"]["state_shape"] = json!({"text": "string"});
            Reply::json(200, artifact)
        }
        ("GET", "/v1/artifacts/ticket-triage%40ticket") => {
            let mut artifact = decision_artifact();
            artifact["manifest"]["state_shape"] =
                json!({"ticket": {"subject": "string", "retries": "number"}});
            Reply::json(200, artifact)
        }
        ("GET", "/v1/artifacts/support-router%40latest") => Reply::json(200, router_artifact()),
        ("GET", "/v1/runs/run_1") => {
            let mut run = run_obj("run_1", "ticket-triage", "completed");
            run["artifact_id"] = json!("ticket-triage@2026-12-03-1");
            Reply::json(200, run)
        }
        ("GET", "/v1/runs/run_2") => Reply::json(200, run_obj("run_2", "ticket-triage", "running")),
        ("GET", "/v1/runs/ticket-triage") => Reply::problem(404, "run_not_found", "Run not found."),
        ("POST", p)
            if p == format!("/api/v1/workspaces/{}/models/ticket-triage/versions", WS)
                || p == format!("/api/v1/workspaces/{}/models/triage/versions", WS)
                || p == format!("/api/v1/workspaces/{}/models/support-router/versions", WS) =>
        {
            let n = publishes.fetch_add(1, Ordering::SeqCst);
            let q = if n < pending_publishes {
                "pending"
            } else {
                outcome
            };
            Reply::json(if n == 0 { 201 } else { 200 }, cloud_version(q, false))
        }
        ("PUT", p)
            if p.ends_with("/models/ticket-triage/production")
                || p.ends_with("/models/support-router/production") =>
        {
            if promotes.fetch_add(1, Ordering::SeqCst) < busy_promotes {
                Reply::problem(
                    503,
                    "qualification_unavailable",
                    "No serving capacity could test the version.",
                )
            } else {
                Reply::json(
                    200,
                    json!({"id": WS, "name": "ticket-triage", "base_model_id": "gradiated/linden-1",
                                        "comparison_model_id": null, "production_version_id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774"}),
                )
            }
        }
        ("POST", "/v1/systemone") => {
            let body = r.json();
            if body["questions"]["model"]["type"] == "choice" {
                return Reply::json(
                    200,
                    json!({"model": body["model"], "answers": {
                        "model": {"type": "choice", "choice": "deepseek/deepseek-v4.1-flash", "confidence": 0.8,
                            "probabilities": {"deepseek/deepseek-v4.1-flash": 0.8, "anthropic/claude-sonnet-5.5": 0.9}}
                    }}),
                );
            }
            let model = if body["state"]["test"] == "wrong_version" {
                json!("acme/ticket-triage/different-version")
            } else {
                body["model"].clone()
            };
            let choice = if body["state"]["test"] == "wrong_choice" {
                "impossible"
            } else {
                "billing"
            };
            Reply::json(
                200,
                json!({"model": model, "answers": {
                    "category": {"type": "choice", "choice": choice, "confidence": 0.8, "probabilities": {"billing": 0.8, "other": 0.2}},
                    "urgent": {"type": "noul", "noul": 0.1}
                }}),
            )
        }
        _ => Reply::problem(404, "not_found", "no route"),
    })
}

#[test]
fn deploy_publishes_waits_promotes_and_prints_how_to_call_it() {
    let srv = deploy_api(true, 1, 1, "passed");
    let sb = Sandbox::new("deploy");
    let mut cmd = sb.grad(Some(&srv.url));
    cmd.env("GRAD_DEPLOY_POLL_MS", "1");
    let r = run(cmd, &["deploy", "ticket-triage@latest"]);
    expect(&r, 0);
    assert!(r.stdout.contains("acme/ticket-triage"), "{}", r.stdout);
    assert!(r.stdout.contains("production"), "{}", r.stdout);
    assert!(r.stdout.contains("/v1/systemone"), "{}", r.stdout);
    assert!(r.stdout.contains("\"category\""), "{}", r.stdout);
    assert!(r.stdout.contains("import os, httpx"), "{}", r.stdout);
    assert!(
        r.stderr.contains("Waiting for serving capacity"),
        "{}",
        r.stderr
    );
    let publish = format!("/api/v1/workspaces/{}/models/ticket-triage/versions", WS);
    assert_eq!(srv.count("POST", &publish), 2, "pending, then passed");
    let reqs = srv.requests();
    let body = reqs.iter().find(|q| q.path() == publish).unwrap().json();
    assert_eq!(body, json!({"artifact": "ticket-triage@2026-12-03-1"}));
    let promote = reqs.iter().rfind(|q| q.method == "PUT").unwrap().json();
    assert_eq!(
        promote,
        json!({"version_id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774"})
    );

    // --json, a run id, another model and version name, no promotion.
    let srv = deploy_api(true, 0, 0, "passed");
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "deploy",
            "run_1",
            "--model",
            "triage",
            "--version",
            "v2",
            "--no-promote",
            "--json",
        ],
    );
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["model"], "acme/triage");
    assert_eq!(v["data"]["status"], "available");
    assert_eq!(v["data"]["created"], true);
    assert_eq!(v["data"]["call"]["model"], "acme/triage/2026-12-03-1");
    assert_eq!(
        srv.count(
            "PUT",
            &format!("/api/v1/workspaces/{}/models/triage/production", WS)
        ),
        0
    );
    let sent = srv
        .requests()
        .into_iter()
        .find(|q| q.method == "POST")
        .unwrap()
        .json();
    assert_eq!(
        sent,
        json!({"artifact": "ticket-triage@2026-12-03-1", "name": "v2"})
    );
}

#[test]
fn deploy_publishes_a_router_and_prints_how_to_select_with_it() {
    // A router_bundle deploys the same way; the snippets ask its `model` question over the
    // trained candidates, as router.select() does, and fall back to the trained fallback.
    let srv = deploy_api(true, 0, 0, "passed");
    let sb = Sandbox::new("deploy-router");
    let r = run(
        sb.grad(Some(&srv.url)),
        &["deploy", "support-router", "--json"],
    );
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["model"], "acme/support-router");
    assert_eq!(v["data"]["status"], "production");
    let curl = v["data"]["call"]["curl"].as_str().unwrap();
    assert!(curl.contains("/v1/systemone"), "{}", curl);
    assert!(curl.contains("\"model\": {"), "{}", curl);
    assert!(curl.contains("deepseek/deepseek-v4.1-flash"), "{}", curl);
    let python = v["data"]["call"]["python"].as_str().unwrap();
    assert!(
        python.contains(
            "Models = Literal[\"deepseek/deepseek-v4.1-flash\", \"anthropic/claude-sonnet-5.5\"]"
        ),
        "{}",
        python
    );
    assert!(
        python.contains(
            "client.router(\"acme/support-router\", candidates=get_args(Models), fallback=\"anthropic/claude-sonnet-5.5\")"
        ),
        "{}",
        python
    );
    assert!(python.contains("from grad import Grad"), "{}", python);
    let fixtures = r#"
import sys, types
from types import SimpleNamespace

grad = types.ModuleType("grad")
litellm = types.ModuleType("litellm")

class Router:
    def select(self, messages):
        self.messages = messages
        return SimpleNamespace(model="deepseek/deepseek-v4.1-flash")

fixture_router = Router()
class Grad:
    def __init__(self, *, base_url):
        assert base_url.startswith("http://127.0.0.1:")

    def router(self, model, *, candidates, fallback):
        assert model == "acme/support-router"
        assert candidates == ("deepseek/deepseek-v4.1-flash", "anthropic/claude-sonnet-5.5")
        assert fallback == candidates[1]
        return fixture_router

def completion(*, model, messages):
    assert model == "deepseek/deepseek-v4.1-flash"
    assert messages is fixture_router.messages
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="provider reply"))])

grad.Grad = Grad
litellm.completion = completion
sys.modules["grad"] = grad
sys.modules["litellm"] = litellm
"#;
    let result = run_python(&sb, fixtures, python);
    assert_eq!(
        String::from_utf8_lossy(&result.stdout).trim(),
        "provider reply"
    );
    let publish = format!("/api/v1/workspaces/{}/models/support-router/versions", WS);
    assert_eq!(srv.count("POST", &publish), 1);
}

fn run_python(sb: &Sandbox, fixtures: &str, snippet: &str) -> std::process::Output {
    let output = std::process::Command::new("python3")
        .current_dir(&sb.dir)
        .env("GRADIATED_API_KEY", "grad_cli_test")
        .arg("-c")
        .arg(format!("{fixtures}\n{snippet}"))
        .output()
        .expect("Python is required to execute the generated CLI examples");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn deploy_decision_snippets_use_recorded_shape_and_legacy_user_state() {
    let fixtures = r#"
import json as wire_json
import sys, types

httpx = types.ModuleType("httpx")
class Response:
    def raise_for_status(self):
        return self
    def json(self):
        return {"answers": {}}

def post(url, *, headers, json, timeout):
    assert url.endswith("/v1/systemone")
    assert headers["Authorization"] == "Bearer grad_cli_test"
    print(wire_json.dumps(json))
    return Response()

httpx.post = post
sys.modules["httpx"] = httpx
"#;
    let sb = Sandbox::new("deploy-example");
    let legacy_state = json!({"custom": {"message": "User supplied input"}});
    std::fs::write(sb.path("state.json"), legacy_state.to_string()).unwrap();
    for (reference, expected_state) in [
        (
            "ticket-triage@text",
            json!({"text": "Replace with the input at state.text."}),
        ),
        (
            "ticket-triage@ticket",
            json!({"ticket": {"subject": "Replace with the input at state.ticket.subject.", "retries": 0}}),
        ),
        ("ticket-triage@latest", legacy_state),
    ] {
        let srv = deploy_api(true, 0, 0, "passed");
        let r = run(
            sb.grad(Some(&srv.url)),
            &["deploy", reference, "--no-promote", "--json"],
        );
        expect(&r, 0);
        let v = r.json();
        let python = v["data"]["call"]["python"].as_str().unwrap();
        let curl = v["data"]["call"]["curl"].as_str().unwrap();
        if reference.ends_with("@latest") {
            assert!(python.contains("does not record its state shape"));
            assert!(curl.contains("state.json"));
        }
        let output = run_python(&sb, fixtures, python);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let body: Value = serde_json::from_str(stdout.lines().next().unwrap()).unwrap();
        assert_eq!(
            body,
            json!({"model": "acme/ticket-triage/2026-12-03-1", "state": expected_state, "questions": {
                "category": {"type": "choice", "instructions": "Route it.", "criteria": {"billing": "Charges", "other": null}},
                "urgent": {"type": "noul"}
            }})
        );
        let curl_output = std::process::Command::new("sh")
            .current_dir(&sb.dir)
            .env("GRADIATED_API_KEY", "grad_cli_test")
            .args(["-c", curl])
            .output()
            .unwrap();
        assert!(
            curl_output.status.success(),
            "{}",
            String::from_utf8_lossy(&curl_output.stderr)
        );
        assert_eq!(srv.last("POST", "/v1/systemone").unwrap().json(), body);
    }
}

#[test]
fn deploy_smoke_uses_pinned_version_and_requires_pass_before_explicit_promotion() {
    let sb = Sandbox::new("deploy-smoke");
    let promote = format!("/api/v1/workspaces/{WS}/models/ticket-triage/production");
    let base_args = [
        "deploy",
        "ticket-triage@latest",
        "--version",
        "2026-12-03-1",
        "--smoke-state",
        "state.json",
        "--json",
    ];
    for test in ["good", "wrong_version", "wrong_choice"] {
        std::fs::write(sb.path("state.json"), json!({"test": test}).to_string()).unwrap();
        for opt_in in [false, true] {
            let mut args = base_args.to_vec();
            if opt_in {
                args.push("--promote");
            }
            let srv = deploy_api(true, 0, 0, "passed");
            let r = run(sb.grad(Some(&srv.url)), &args);
            let request = srv.last("POST", "/v1/systemone").unwrap();
            let body = request.json();
            assert_eq!(body["model"], "acme/ticket-triage/2026-12-03-1");
            assert_eq!(body["state"], json!({"test": test}));
            assert_eq!(
                srv.count("PUT", &promote),
                usize::from(test == "good" && opt_in)
            );
            if test == "good" {
                expect(&r, 0);
                assert_eq!(r.json()["data"]["smoke"]["model"], body["model"]);
                assert_eq!(
                    r.json()["data"]["smoke"]["answers"]["category"]["choice"],
                    "billing"
                );
                if opt_in {
                    assert_eq!(srv.requests().last().unwrap().path(), promote);
                }
            } else {
                expect(&r, 1);
                assert!(r.stderr.contains("deploy_smoke_failed"));
            }
        }
    }
    let srv = deploy_api(true, 0, 0, "passed");
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "deploy",
            "ticket-triage@latest",
            "--smoke-state",
            "state.json",
            "--promote",
        ],
    );
    expect(&r, 2);
    assert!(srv.requests().is_empty());

    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "deploy",
            "ticket-triage@latest",
            "--version",
            "other-version",
            "--smoke-state",
            "state.json",
            "--promote",
        ],
    );
    expect(&r, 5);
    assert_eq!(srv.count("POST", "/v1/systemone"), 0);
    assert_eq!(srv.count("PUT", &promote), 0);

    let srv = deploy_api(true, 1, 0, "passed");
    let mut args = base_args.to_vec();
    args.extend(["--timeout", "0"]);
    let r = run(sb.grad(Some(&srv.url)), &args);
    expect(&r, 1);
    assert!(r.stderr.contains("Retry the same smoke command"));
    assert_eq!(srv.count("POST", "/v1/systemone"), 0);
    assert_eq!(srv.count("PUT", &promote), 0);
}

#[test]
fn deploy_router_smoke_uses_trained_candidates() {
    let sb = Sandbox::new("deploy-router-smoke");
    let srv = deploy_api(true, 0, 0, "passed");
    let state = json!([{"role": "user", "content": "Which database should I use?"}]);
    std::fs::write(sb.path("state.json"), state.to_string()).unwrap();
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "deploy",
            "support-router@latest",
            "--version",
            "2026-12-03-1",
            "--smoke-state",
            "state.json",
            "--json",
        ],
    );
    expect(&r, 0);
    assert_eq!(
        r.json()["data"]["smoke"]["answers"]["model"]["choice"],
        "deepseek/deepseek-v4.1-flash"
    );
    assert_eq!(
        srv.last("POST", "/v1/systemone").unwrap().json(),
        json!({
            "model": "acme/support-router/2026-12-03-1", "state": state,
            "questions": {"model": {"type": "choice", "criteria": ["deepseek/deepseek-v4.1-flash", "anthropic/claude-sonnet-5.5"]}},
        })
    );
    assert!(srv.requests().iter().all(|request| request.method != "PUT"));
}

#[test]
fn deploy_reports_pending_rejected_timeouts_and_self_hosted_servers() {
    let sb = Sandbox::new("deploy-fail");
    // --no-wait: one publish and one promote; still untested is not an error.
    let srv = deploy_api(true, 5, 5, "passed");
    let r = run(
        sb.grad(Some(&srv.url)),
        &["deploy", "ticket-triage", "--no-wait", "--json"],
    );
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["status"], "pending");
    // Waiting gives up after --timeout.
    let mut cmd = sb.grad(Some(&srv.url));
    cmd.env("GRAD_DEPLOY_POLL_MS", "1");
    let r = run(
        cmd,
        &["deploy", "ticket-triage@latest", "--timeout", "0", "--json"],
    );
    expect(&r, 1);
    assert!(r.stderr.contains("deploy_timeout"), "{}", r.stderr);
    // The runtime refused the version.
    let srv = deploy_api(true, 0, 0, "rejected");
    let r = run(sb.grad(Some(&srv.url)), &["deploy", "ticket-triage@latest"]);
    expect(&r, 5);
    assert!(
        r.stderr.contains("Serving rejected version"),
        "{}",
        r.stderr
    );
    // A run without an artifact yet.
    let r = run(sb.grad(Some(&srv.url)), &["deploy", "run_2", "--json"]);
    expect(&r, 5);
    assert!(r.stderr.contains("run_has_no_artifact"), "{}", r.stderr);
    // An uncalibrated decision model (a promoted checkpoint) is refused before publishing.
    let r = run(
        sb.grad(Some(&srv.url)),
        &["deploy", "ticket-triage@2026-12-03-0", "--json"],
    );
    expect(&r, 5);
    assert!(r.stderr.contains("artifact_uncalibrated"), "{}", r.stderr);
    assert!(r.stderr.contains("checkpoint"), "{}", r.stderr);
    // Self-hosted servers don't serve.
    let srv = deploy_api(false, 0, 0, "passed");
    let r = run(
        sb.grad(Some(&srv.url)),
        &["deploy", "ticket-triage@latest", "--json"],
    );
    expect(&r, 6);
    assert!(r.stderr.contains("Gradiated Cloud only"), "{}", r.stderr);
    assert_eq!(srv.count("GET", "/api/v1/credentials/current"), 0);
}

/// Gradiated Cloud for `grad check`: a decision model version and a router version.
fn check_api() -> MockServer {
    MockServer::start(move |r| {
        let task = |name: &str| format!("/api/v1/workspaces/{}/models/{}", WS, name);
        match (r.method.as_str(), r.path()) {
            ("GET", "/v1/whoami") => Reply::json(
                200,
                json!({"workspace_id": WS, "workspace_name": "Acme", "auth_kind": "api_key", "deployment_mode": "cloud"}),
            ),
            ("GET", "/api/v1/credentials/current") => Reply::json(
                200,
                json!({"workspace_id": WS, "organization_slug": "acme"}),
            ),
            ("GET", p) if p == task("triage") || p == task("router") => {
                Reply::json(200, json!({"id": WS, "production_version_id": "v1"}))
            }
            ("GET", p) if p == format!("{}/versions/v1", task("triage")) => Reply::json(
                200,
                json!({"id": "v1", "name": "v1", "adapter": {"format": "decision_bundle", "questions": {
                    "escalate": {"type": "noul", "options": ["true", "false"], "instructions": "Escalate?", "criteria": null},
                    "category": {"type": "choice", "options": ["billing", "technical"], "instructions": "Team?", "criteria": {"billing": null, "technical": null}},
                }}}),
            ),
            ("GET", p) if p == format!("{}/versions/v1", task("router")) => Reply::json(
                200,
                json!({"id": "v1", "name": "v1", "adapter": {"format": "router_bundle", "candidates": ["a/m", "b/m"], "fallback_model": "b/m"}}),
            ),
            _ => Reply::problem(404, "not_found", "no route"),
        }
    })
}

#[test]
fn check_compares_a_schema_or_candidates_with_the_deployed_version() {
    let srv = check_api();
    let sb = Sandbox::new("check");
    let good = sb.dir.join("good.json");
    std::fs::write(
        &good,
        json!({"type": "object", "properties": {
            "escalate": {"type": "boolean", "description": "Escalate?"},
            "category": {"type": "string", "enum": ["billing", "technical"], "description": "Team?"},
        }})
        .to_string(),
    )
    .unwrap();
    let r = run(
        sb.grad(Some(&srv.url)),
        &["check", "triage", "--schema", good.to_str().unwrap()],
    );
    expect(&r, 0);
    assert!(r.stdout.contains("✓ triage@v1 (decision"), "{}", r.stdout);

    let bad = sb.dir.join("bad.json");
    std::fs::write(
        &bad,
        json!({"type": "object", "properties": {"category": {"type": "string", "enum": ["billing", "refunds"], "description": "Team?"}}}).to_string(),
    )
    .unwrap();
    let r = run(
        sb.grad(Some(&srv.url)),
        &[
            "check",
            "triage",
            "--schema",
            bad.to_str().unwrap(),
            "--json",
        ],
    );
    expect(&r, 5);
    let v = r.err_json();
    assert_eq!(
        v["error"]["code"], "contract_mismatch",
        "{} / {}",
        r.stderr, r.stdout
    );
    let errors = v["error"]["details"]["errors"].to_string();
    assert!(errors.contains("'refunds' is not an option"), "{}", errors);

    let r = run(sb.grad(Some(&srv.url)), &["check", "triage"]);
    expect(&r, 2);
    let r = run(
        sb.grad(Some(&srv.url)),
        &["check", "router", "--candidates", "a/m,b/m", "--json"],
    );
    expect(&r, 0);
    let v: Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["data"]["kind"], "router");
    assert_eq!(v["data"]["fingerprint"], v["data"]["local_fingerprint"]);
    let r = run(
        sb.grad(Some(&srv.url)),
        &["check", "router", "--candidates", "a/m,c/m"],
    );
    expect(&r, 5);
}

#[test]
fn workspace_project_cli() {
    let sb = Sandbox::new("projects");
    let srv = MockServer::start(|r| {
        let project = json!({"id":"p","name":"exp-a"});
        match (r.method.as_str(), r.path()) {
            ("GET", "/v1/projects") if r.query().contains("name=default-project") => Reply::json(
                200,
                json!({"projects":[{"id":"d","name":"default-project"}]}),
            ),
            ("GET", "/v1/projects") if r.query().contains("name=archive") => {
                Reply::json(200, json!({"projects":[{"id":"a","name":"archive"}]}))
            }
            ("GET", "/v1/projects") if r.query().contains("name=exp-a") => {
                Reply::json(200, json!({"projects":[project]}))
            }
            ("GET", "/v1/projects") => Reply::json(
                200,
                json!({"projects":[project, {"id":"d","name":"default-project"}]}),
            ),
            ("POST", "/v1/projects") => Reply::json(201, project),
            ("PUT", "/v1/run-projects/run_1") => Reply::json(200, json!({"project":"exp-a"})),
            ("GET", "/v1/trainers") => Reply::json(200, json!({"data":[], "next_cursor":"tc"})),
            ("GET", "/v1/runs") => {
                let mut first = run_obj("run_1", "first", "queued");
                first["project_id"] = "p".into();
                let mut second = run_obj("run_2", "second", "queued");
                second["project_id"] = "d".into();
                let rows = if r.query().contains("project_id=p") {
                    vec![first]
                } else if r.query().contains("project_id=a") {
                    vec![]
                } else if r.query().contains("project_id=d") {
                    vec![second]
                } else {
                    vec![first, second]
                };
                Reply::json(200, json!({"data":rows,"next_cursor":null}))
            }
            _ => handler(r),
        }
    });
    let grad = || sb.grad(Some(&srv.url));
    let projects = run(grad(), &["--json", "projects", "list"]);
    expect(&projects, 0);
    assert_eq!(projects.json()["data"][1]["id"], "d");
    for invalid in ["Exp A", "UPPER", "trial_1", "a--b", "ends-", " foo "] {
        expect(&run(grad(), &["projects", "create", invalid]), 2);
    }
    assert_eq!(srv.count("POST", "/v1/projects"), 0);
    let create = run(grad(), &["projects", "create", "exp-a", "--link"]);
    expect(&create, 0);
    assert!(srv
        .last("POST", "/v1/projects")
        .unwrap()
        .header("idempotency-key")
        .is_none());
    let path = sb.path("grad.toml");
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "[project]\nname = \"exp-a\"\n"
    );
    std::fs::write(&path, "[tool]\nother=true\n").unwrap();
    expect(&run(grad(), &["projects", "create", "exp-a", "--link"]), 0);
    let linked = std::fs::read_to_string(&path).unwrap();
    assert!(linked.contains("other=true"));
    assert!(linked.contains("name = \"exp-a\""));
    for existing in [
        "[tool]\nother=true",
        "[project]\ndescription='keep'",
        "project = { description = 'keep' }",
    ] {
        std::fs::write(&path, existing).unwrap();
        expect(&run(grad(), &["projects", "link", "exp-a"]), 0);
        let doc = std::fs::read_to_string(&path)
            .unwrap()
            .parse::<toml_edit::DocumentMut>()
            .unwrap();
        assert_eq!(doc["project"]["name"].as_str(), Some("exp-a"));
        assert!(doc.contains_key("tool") || doc["project"]["description"].as_str() == Some("keep"));
    }
    for broken in ["not toml", "project = false", "[project]\nname = 1"] {
        std::fs::write(&path, broken).unwrap();
        assert_ne!(
            run(grad(), &["projects", "create", "exp-a", "--link"]).code,
            0
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), broken);
    }
    assert_eq!(srv.count("POST", "/v1/projects"), 2);
    std::fs::write(&path, "[project]\nname = 'B'\ndescription = 'keep this'\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
    expect(&run(grad(), &["projects", "link", "exp-a"]), 0);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o640);
    }
    assert!(std::fs::read_to_string(&path)
        .unwrap()
        .contains("keep this"));
    let train = ["train", "--dataset", "d", "--name", "n", "--recipe", "sft"];
    let planned = |project| {
        run(
            grad(),
            &[&train[..], &["--plan", "--project", project]].concat(),
        )
    };
    expect(
        &run(
            grad(),
            &[
                &["runs", "plan", "--project", "default-project"][..],
                &train[1..],
            ]
            .concat(),
        ),
        0,
    );
    assert_eq!(
        srv.last("POST", "/v1/runs/plan").unwrap().json()["project"],
        "default-project"
    );
    expect(&planned("default-project"), 0);
    assert_eq!(
        srv.last("POST", "/v1/runs/plan").unwrap().json()["project"],
        "default-project"
    );
    assert!(planned("unknown").stderr.contains("not found"));
    assert_eq!(srv.count("POST", "/v1/runs/plan"), 2);
    expect(&run(grad(), &train), 0);
    assert_eq!(
        srv.last("POST", "/v1/runs").unwrap().json()["project"],
        "exp-a"
    );
    assert_eq!(srv.count("PUT", "/v1/run-projects/run_1"), 0);
    expect(&run(grad(), &["projects", "move", "run_1", "exp-a"]), 0);
    assert_eq!(
        srv.last("PUT", "/v1/run-projects/run_1").unwrap().json(),
        json!({"project":"exp-a"})
    );
    for (flags, hint) in [
        (vec!["--project", "exp-a"], "--project exp-a"),
        (vec!["--project=archive"], "--project archive"),
        (vec!["--all-projects"], "--all-projects"),
    ] {
        let listing = run(grad(), &[vec!["runs", "list"], flags].concat());
        expect(&listing, 0);
        assert!(
            listing.stderr.contains(&format!("--cursor tc {hint}")),
            "{}",
            listing.stderr
        );
    }
    let page = run(grad(), &["--json", "runs", "list", "--kind", "managed"]);
    expect(&page, 0);
    assert_eq!(page.json()["data"]["data"].as_array().unwrap().len(), 1);
    let default = run(
        grad(),
        &[
            "--json",
            "runs",
            "list",
            "--kind",
            "managed",
            "--project",
            "default-project",
        ],
    );
    expect(&default, 0);
    assert_eq!(default.json()["data"]["data"][0]["id"], "run_2");
    let all = run(
        grad(),
        &[
            "--json",
            "runs",
            "list",
            "--kind",
            "managed",
            "--all-projects",
        ],
    );
    assert_eq!(all.json()["data"]["data"].as_array().unwrap().len(), 2);
}

#[test]
fn workspace_project_page_hints_keep_the_effective_scope() {
    let sb = Sandbox::new("projects-pages");
    let srv = MockServer::start(|r| match r.path() {
        "/v1/projects" if r.query().contains("name=missing") => {
            Reply::json(200, json!({"projects":[]}))
        }
        "/v1/projects" => Reply::json(200, json!({"projects":[{"id":"p","name":"exp-a"}]})),
        "/v1/runs" | "/v1/trainers" => {
            let mut item = if r.path() == "/v1/runs" {
                run_obj("run_1", "first", "queued")
            } else {
                trainer_obj("trn_1", "first", "ready")
            };
            item["project_id"] = "p".into();
            Reply::json(200, json!({"data":[item],"next_cursor":"page2"}))
        }
        _ => handler(r),
    });

    for kind in ["managed", "interactive"] {
        for (link, extra, hint) in [
            ("exp-a", vec![], "--project exp-a"),
            ("exp-a", vec!["--all-projects"], "--all-projects"),
            ("missing", vec![], "--all-projects"),
            ("Default project", vec![], "--all-projects"),
            (" exp-a ", vec![], "--project exp-a"),
            ("missing", vec!["--project", "exp-a"], "--project exp-a"),
        ] {
            let mut cmd = sb.grad(Some(&srv.url));
            cmd.env("GRAD_PROJECT", link);
            let result = run(cmd, &[vec!["runs", "list", "--kind", kind], extra].concat());
            expect(&result, 0);
            assert!(
                result
                    .stderr
                    .contains(&format!("more: --cursor page2 {hint}")),
                "{kind} {link}: {}",
                result.stderr
            );
        }
    }
}

#[test]
fn workspace_project_move_uses_the_server_resolved_name() {
    let sb = Sandbox::new("projects-move");
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("PUT", "/v1/run-projects/trn_1") => Reply::json(200, json!({"project":"exp-a"})),
        _ => handler(r),
    });
    let result = run(
        sb.grad(Some(&srv.url)),
        &["--json", "projects", "move", "trn_1", "exp-a"],
    );
    expect(&result, 0);
    assert_eq!(srv.count("GET", "/v1/projects"), 0);
    assert_eq!(
        srv.last("PUT", "/v1/run-projects/trn_1").unwrap().json(),
        json!({"project":"exp-a"})
    );
    assert_eq!(result.json()["data"]["project"], "exp-a");
}

#[test]
fn workspace_project_discovery_stops_at_home() {
    let sb = Sandbox::new("projects-home");
    let home = sb.path("home");
    let child = home.join("child");
    std::fs::create_dir_all(&child).unwrap();
    std::fs::write(sb.path("grad.toml"), "[project]\nname='outer'").unwrap();
    let current = || {
        let mut cmd = sb.grad(None);
        cmd.current_dir(&child)
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("GRAD_PROJECT");
        run(cmd, &["projects", "current"]).stdout.trim().to_owned()
    };
    assert_eq!(current(), "No project configured.");
    std::fs::write(home.join("grad.toml"), "[project]\nname='mine'").unwrap();
    assert_eq!(current(), "mine");
}

#[cfg(unix)]
#[test]
fn workspace_project_discovery_skips_shared_temp_roots() {
    use std::os::unix::fs::PermissionsExt;
    let sb = Sandbox::new("projects-shared");
    let shared = sb.path("shared");
    let child = shared.join("child");
    std::fs::create_dir_all(&child).unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o1777)).unwrap();
    std::fs::write(shared.join("grad.toml"), "[project]\nname='unrelated'").unwrap();
    let mut cmd = sb.grad(None);
    cmd.current_dir(&child).env_remove("GRAD_PROJECT");
    let result = run(cmd, &["projects", "current"]);
    expect(&result, 0);
    assert_eq!(result.stdout.trim(), "No project configured.");
}

#[test]
fn workspace_project_legacy_server() {
    let sb = Sandbox::new("projects-legacy");
    let srv = MockServer::start(|r| match r.path() {
        "/v1/projects" => Reply::problem(404, "not_found", "Old server"),
        "/v1/runs" if r.method == "GET" => Reply::json(
            200,
            json!({"data":[run_obj("run_1","first","queued")],"next_cursor":null}),
        ),
        _ => handler(r),
    });
    let grad = || sb.grad(Some(&srv.url));
    std::fs::write(sb.path("grad.toml"), "[project]\nname='linked'").unwrap();
    let result = run(grad(), &["--json", "runs", "list", "--kind", "managed"]);
    expect(&result, 0);
    assert_eq!(result.json()["data"]["data"][0]["id"], "run_1");
    assert!(result.json()["warnings"]
        .to_string()
        .contains("Showing all runs"));
    let explicit = run(grad(), &["runs", "list", "--project", "linked"]);
    assert_ne!(explicit.code, 0);
    let train = ["train", "--dataset", "d", "--name", "n", "--recipe", "sft"];
    for (flags, path) in [(&["--plan"][..], "/v1/runs/plan"), (&[][..], "/v1/runs")] {
        let args = [&train[..], flags].concat();
        let mut legacy = grad();
        legacy.env("GRAD_ALLOW_LEGACY_PROJECTS", "1");
        let implicit = run(legacy, &args);
        expect(&implicit, 0);
        assert!(implicit.stderr.contains("does not support projects"));
        assert!(srv
            .last("POST", path)
            .unwrap()
            .json()
            .get("project")
            .is_none());
        let explicit = run(grad(), &[&args[..], &["--project", "linked"]].concat());
        assert_ne!(explicit.code, 0);
        assert_eq!(srv.count("POST", path), 1);
        let mut mixed = grad();
        mixed.env_remove("GRAD_ALLOW_LEGACY_PROJECTS");
        let result = run(mixed, &args);
        expect(&result, 0);
        assert!(result.stderr.contains("GRAD_ALLOW_LEGACY_PROJECTS=1"));
        assert_eq!(srv.last("POST", path).unwrap().json()["project"], "linked");
    }
}

#[test]
fn workspace_project_unreadable_parent_stops_discovery() {
    let sb = Sandbox::new("projects-parent");
    let child = sb.path("parent/child");
    std::fs::create_dir_all(&child).unwrap();
    std::fs::write(sb.path("grad.toml"), "[project]\nname='outer'").unwrap();
    std::fs::write(sb.path("parent/grad.toml"), [0xff]).unwrap();
    let mut cmd = sb.grad(None);
    cmd.current_dir(&child).env_remove("GRAD_PROJECT");
    let result = run(cmd, &["projects", "current"]);
    expect(&result, 0);
    assert!(result.stderr.contains("Stopping project discovery"));
    assert_eq!(result.stdout.trim(), "No project configured.");
    let srv = MockServer::start(handler);
    std::fs::write(child.join("train.py"), "print('unexpected execution')").unwrap();
    let train = ["train", "--dataset", "d", "--name", "n", "--recipe", "sft"];
    for args in [
        train.to_vec(),
        [&train[..], &["--plan"]].concat(),
        vec!["run", "train.py"],
    ] {
        let mut cmd = sb.grad(Some(&srv.url));
        cmd.current_dir(&child).env_remove("GRAD_PROJECT");
        let result = run(cmd, &args);
        assert_ne!(result.code, 0);
        assert!(result.stderr.contains("Cannot read"), "{}", result.stderr);
    }
    assert_eq!(srv.count("POST", "/v1/runs"), 0);
    assert_eq!(srv.count("POST", "/v1/runs/plan"), 0);
    let mut cmd = sb.grad(None);
    cmd.current_dir(&child).env("GRAD_PROJECT", "override");
    assert_eq!(run(cmd, &["projects", "current"]).stdout.trim(), "override");
}

#[test]
fn workspace_project_detects_unfiltered_pages() {
    let sb = Sandbox::new("projects-filter-ignored");
    let srv = MockServer::start(|r| match r.path() {
        "/v1/projects" => Reply::json(200, json!({"projects":[{"id":"p","name":"exp"}]})),
        "/v1/runs" => Reply::json(
            200,
            json!({"data":[run_obj("run_1","first","queued")],"next_cursor":"bad"}),
        ),
        "/v1/trainers" => {
            let mut trainer = trainer_obj("trn_1", "other", "ready");
            trainer["project_id"] = "other".into();
            Reply::json(200, json!({"data":[trainer],"next_cursor":null}))
        }
        _ => handler(r),
    });
    for kind in ["managed", "interactive"] {
        let result = run(
            sb.grad(Some(&srv.url)),
            &["runs", "list", "--kind", kind, "--project", "exp"],
        );
        assert_ne!(result.code, 0);
        assert!(
            result.stderr.contains("did not honor the project filter"),
            "{}",
            result.stderr
        );
        let mut linked = sb.grad(Some(&srv.url));
        linked.env("GRAD_PROJECT", "exp");
        let result = run(linked, &["runs", "list", "--kind", kind]);
        expect(&result, 0);
        assert!(result.stderr.contains("Showing all runs"));
        let path = if kind == "managed" {
            "/v1/runs"
        } else {
            "/v1/trainers"
        };
        assert!(!srv
            .last("GET", path)
            .unwrap()
            .query()
            .contains("project_id"));
    }
}

#[test]
fn workspace_project_missing_link_only_falls_back_when_listing() {
    let sb = Sandbox::new("projects-missing");
    let srv = MockServer::start(|r| match r.path() {
        "/v1/projects" => Reply::json(200, json!({"projects":[], "matched_name":"linked"})),
        "/v1/runs" if r.method == "GET" => Reply::json(
            200,
            json!({"data":[run_obj("run_1","first","queued")],"next_cursor":null}),
        ),
        _ => handler(r),
    });
    let grad = || sb.grad(Some(&srv.url));
    std::fs::write(sb.path("grad.toml"), "[project]\nname='linked'").unwrap();
    let result = run(grad(), &["--json", "runs", "list", "--kind", "managed"]);
    expect(&result, 0);
    assert_eq!(result.json()["data"]["data"][0]["id"], "run_1");
    assert!(result.json()["warnings"]
        .to_string()
        .contains("Showing all runs"));
    assert_ne!(
        run(grad(), &["runs", "list", "--project", "linked"]).code,
        0
    );
    assert_ne!(
        run(
            grad(),
            &["train", "--dataset", "d", "--name", "n", "--recipe", "sft"]
        )
        .code,
        0
    );
}

#[test]
fn workspace_project_server_name_matching() {
    let sb = Sandbox::new("projects-filter");
    let srv = MockServer::start(|r| {
        let project = json!({"id":"p","name":"exp-a"});
        if r.query().contains("name=exp-a") {
            Reply::json(200, json!({"projects":[project], "matched_name":"exp-a"}))
        } else {
            Reply::json(200, json!({"projects":[project]}))
        }
    });
    let grad = || sb.grad(Some(&srv.url));
    assert_ne!(run(grad(), &["projects", "link", "typo"]).code, 0);
    assert!(!sb.path("grad.toml").exists());
    expect(&run(grad(), &["projects", "link", "exp-a"]), 0);
    assert_eq!(run(grad(), &["projects", "current"]).stdout.trim(), "exp-a");
}

#[test]
fn workspace_project_discovery() {
    let sb = Sandbox::new("project-root");
    let nested = sb.path("repo/nested");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(sb.path("grad.toml"), "[project]\nname='outside'").unwrap();
    std::fs::write(sb.path("repo/.git"), "gitdir: ../elsewhere").unwrap();
    let current = || {
        let mut cmd = sb.grad(None);
        cmd.current_dir(&nested).env_remove("GRAD_PROJECT");
        run(cmd, &["projects", "current"]).stdout.trim().to_owned()
    };
    assert_eq!(current(), "No project configured.");
    std::fs::write(sb.path("repo/grad.toml"), "[project]\nname='repo'").unwrap();
    assert_eq!(current(), "repo");
    std::fs::write(
        nested.join("grad.toml"),
        "[project]\nname='Default project'",
    )
    .unwrap();
    assert_eq!(current(), "Default project");
    std::fs::write(nested.join("train.py"), "").unwrap();
    let mut submit = sb.grad(None);
    submit.current_dir(&nested).env_remove("GRAD_PROJECT");
    let invalid = run(submit, &["run", "train.py"]);
    assert!(invalid.stderr.contains("lowercase"), "{}", invalid.stderr);
    std::fs::remove_file(nested.join("grad.toml")).unwrap();

    let mut blank = sb.grad(None);
    blank.current_dir(&nested).env("GRAD_PROJECT", "  ");
    assert_eq!(run(blank, &["projects", "current"]).stdout.trim(), "repo");
    for text in [
        "[tool]\nother=true",
        "[project]",
        "not toml",
        "# project settings\nnot toml",
    ] {
        std::fs::write(nested.join("grad.toml"), text).unwrap();
        assert_eq!(current(), "repo");
    }
    for text in [
        "[project",
        "[[project]]\nname=invalid",
        "[project]\nname=123",
        "[project]\nname='unfinished",
        "[ 'project' ]\nname='unfinished",
        "project.name='unfinished",
    ] {
        std::fs::write(nested.join("grad.toml"), text).unwrap();
        let mut invalid = sb.grad(None);
        invalid.current_dir(&nested).env_remove("GRAD_PROJECT");
        assert_ne!(run(invalid, &["projects", "current"]).code, 0);
    }
    std::fs::remove_file(nested.join("grad.toml")).unwrap();
    std::fs::create_dir(nested.join("grad.toml")).unwrap();
    assert_eq!(current(), "repo");
    std::fs::remove_dir(nested.join("grad.toml")).unwrap();
    std::fs::write(nested.join("grad.toml"), "[project]\nname='inner'").unwrap();
    assert_eq!(current(), "inner");
    std::fs::write(
        nested.join("a.py"),
        "import os\nprint(os.environ['GRAD_PROJECT'])",
    )
    .unwrap();
    let script = |args: &[&str]| {
        let mut cmd = sb.grad(None);
        cmd.env_remove("GRAD_PROJECT").env(
            "GRAD_PYTHON",
            if cfg!(windows) { "python" } else { "python3" },
        );
        let result = run(cmd, args);
        expect(&result, 0);
        result.stdout.trim().to_owned()
    };
    assert_eq!(script(&["run", "repo/nested/a.py"]), "inner");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("nested/a.py", sb.path("repo/shared.py")).unwrap();
        assert_eq!(script(&["run", "repo/shared.py"]), "repo");
    }
    assert_eq!(
        script(&["run", "--project", "override", "repo/nested/a.py"]),
        "override"
    );
}

#[test]
fn trained_model_download_is_bound_to_the_resolved_metadata() {
    let sb = Sandbox::new("workspace-download");
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/artifacts/support%40v1" => Reply::json(
            200,
            json!({"id":"support@v1","workspace_id":"alpha","name":"support","version":"v1","sha256":"b".repeat(64),"format":"peft_lora","size_bytes":7}),
        ),
        "/v1/artifacts/support%40v1/download" => Reply::bytes(
            200,
            vec![("x-artifact-sha256", mock::sha256_hex(b"changed"))],
            b"changed".to_vec(),
        ),
        _ => handler(r),
    });
    let args = ["models", "pull", "support@v1"];
    let result = run(
        sb.grad(Some(&srv.url)),
        &["models", "pull", "support@v1", "--offline"],
    );
    assert_ne!(result.code, 0);
    assert!(srv.requests().is_empty());
    let result = run(sb.grad(Some(&srv.url)), &args);
    assert_ne!(result.code, 0);
    assert!(
        result.stderr.contains("differs from the selected"),
        "{}",
        result.stderr
    );
    assert_eq!(srv.requests().len(), 2);
    assert!(!sb
        .path(&format!(
            "data/gradiated/local/inference-v2/downloads/{}.grad.tar.gz",
            "b".repeat(64)
        ))
        .exists());
}
