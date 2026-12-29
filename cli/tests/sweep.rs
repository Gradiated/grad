//! Exercise the sweep against the ordinary dataset, plan and run endpoints.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use mock::{MockServer, Recorded, Reply};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const PLAN: &str = "/v1/runs/plan";
const CREATE: &str = "/v1/runs";
const GRID: &str = "sweep: {seed: [42, 123], lr: [0.0001, 0.0002]}";

fn train(server: &MockServer, settings: &str, args: &[&str]) -> assert_cmd::assert::Assert {
    let dir = tempfile::tempdir().unwrap();
    let base = "name: trial\ndataset: demo\nrecipe: sft\nsplit: {seed: 7}";
    std::fs::write(dir.path().join("run.yaml"), format!("{base}\n{settings}\n")).unwrap();
    assert_cmd::cargo::cargo_bin_cmd!("grad")
        .current_dir(dir.path())
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path())
        .env_remove("GRADIATED_PROFILE")
        .env_remove("GRAD_PROJECT")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["--base-url", &server.url, "--api-key", "grad_cli_test"])
        .args(["train", "-f", "run.yaml", "--max-cost-usd", "8"])
        .args(args)
        .timeout(Duration::from_secs(10))
        .assert()
}

fn data(command: assert_cmd::assert::Assert) -> Value {
    let response: Value = serde_json::from_slice(&command.success().get_output().stdout).unwrap();
    response["data"].clone()
}

fn reply(r: &Recorded) -> Reply {
    let req = r.json();
    let name = &req["name"];
    let config = json!({
        "name": name, "recipe_kind": "sft", "dataset_version": 3,
        "seed": req["recipe"]["seed"], "split": req["split"]
    });
    match (r.method.as_str(), r.path()) {
        ("GET", "/v1/datasets/demo") => Reply::json(
            200,
            json!({"id":"ds_demo", "name":"demo", "version":3, "ready_version":3}),
        ),
        ("POST", PLAN) => Reply::json(
            200,
            json!({"dataset_version":3, "resolved_config":config, "estimated_cost_usd":0.25}),
        ),
        ("POST", CREATE) => Reply::json(
            202,
            json!({"id":format!("run_{}", req["recipe"]["seed"]), "name":name,
                "status":"queued", "recipe_kind":"sft", "resolved_config":config}),
        ),
        _ => Reply::problem(404, "not_found", "Unexpected endpoint"),
    }
}

#[test]
fn count_expands_grids_and_selected_combinations_offline() {
    let server = MockServer::start(reply);
    let grid = "sweep: {lr: [0.0001, 0.0002], adapter.rank: [8, 16]}";
    let selected = "sweep: [{lr: 0.0001, adapter.rank: 8}, {lr: 0.0002, adapter.rank: 16}]";
    let args = ["--count", "--seeds", "42,123,999"];
    train(&server, grid, &args).success().stdout("12\n");
    train(&server, selected, &args).success().stdout("6\n");
    train(&server, "", &args).success().stdout("3\n");
    train(&server, GRID, &["--count"]).success().stdout("4\n");

    let summary = data(train(
        &server,
        selected,
        &["--count", "--json", "--seeds", "42,123,999"],
    ));
    assert_eq!(summary["run_count"], 6);
    let rows = summary["runs"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["name"], format!("trial-{:03}", i + 1));
        assert_eq!(row["max_cost_usd"], 1.333333333);
    }
    for (lr, rank) in [(0.0001, 8), (0.0002, 16)] {
        for seed in [42, 123, 999] {
            let expected = json!({"lr":lr, "adapter.rank":rank, "seed":seed});
            assert!(rows.iter().any(|r| r["parameters"] == expected));
        }
    }
    assert!(server.requests().is_empty());
}

#[test]
fn count_rejects_missing_sweeps_and_conflicting_seeds_offline() {
    let server = MockServer::start(reply);
    train(&server, "", &["--count"]).code(2);
    for settings in [GRID, "sweep: [{seed: 42, lr: 0.0001}]"] {
        train(&server, settings, &["--count", "--seeds", "1,2"]).code(2);
    }
    assert!(server.requests().is_empty());
}

#[test]
fn plan_previews_the_grid_on_one_snapshot_without_creating_runs() {
    let server = MockServer::start(reply);
    let summary = data(train(&server, GRID, &["--plan", "--json"]));
    assert_eq!(summary["estimated_cost_usd"], 1.0);
    assert_eq!(summary["max_cost_usd"], 8.0);
    let rows = summary["runs"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(server.count("GET", "/v1/datasets/demo"), 1);
    assert_eq!(server.count("POST", PLAN), 4);
    assert_eq!(server.count("POST", CREATE), 0);

    let requests = server.requests();
    let plans = requests.iter().filter(|r| r.path() == PLAN);
    for (row, plan) in rows.iter().zip(plans) {
        let body = plan.json();
        assert_eq!(
            body["dataset_snapshot"],
            json!({"id":"ds_demo","version":3})
        );
        assert_eq!(body["split"]["seed"], 7);
        assert_eq!(body["max_cost_usd"], 2.0);
        assert_eq!(row["max_cost_usd"], 2.0);
        assert_eq!(row["estimated_cost_usd"], 0.25);
        assert_eq!(row["name"], body["name"]);
        assert_eq!(row["parameters"]["seed"], body["recipe"]["seed"]);
        assert_eq!(row["parameters"]["lr"], body["recipe"]["lr"]);
    }
    for seed in [42, 123] {
        for lr in [0.0001, 0.0002] {
            assert!(rows
                .iter()
                .any(|r| r["parameters"] == json!({"seed":seed, "lr":lr})));
        }
    }
}

#[test]
fn failure_on_the_second_plan_prevents_all_creates() {
    let server = MockServer::start(|r| {
        if r.path() == PLAN && r.json()["recipe"]["seed"] == 123 {
            return Reply::problem(422, "validation_error", "Bad second variant");
        }
        reply(r)
    });
    train(
        &server,
        "",
        &["--seeds", "42,123", "--idempotency-key", "demo", "--json"],
    )
    .failure();
    assert_eq!(server.count("POST", PLAN), 2);
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn retry_after_partial_submission_reuses_distinct_keys_and_pinned_requests() {
    let fail = AtomicBool::new(true);
    let server = MockServer::start(move |r| {
        if r.path() == CREATE
            && r.json()["recipe"]["seed"] == 123
            && fail.swap(false, Ordering::SeqCst)
        {
            return Reply::problem(422, "validation_error", "Cannot start second run");
        }
        reply(r)
    });
    let args = [
        "--seeds",
        "42,123",
        "--idempotency-key",
        "retry-me",
        "--json",
    ];
    let settings = "dataset_snapshot: {id: ds_demo, version: 3}";
    let failed = train(&server, settings, &args).failure();
    let error: Value = serde_json::from_slice(&failed.get_output().stderr).unwrap();
    assert_eq!(error["error"]["details"]["runs"][0]["run_id"], "run_42");
    let summary = data(train(&server, settings, &args));
    let rows = summary["runs"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_ne!(rows[0]["run_id"], rows[1]["run_id"]);
    assert_eq!(server.count("GET", "/v1/datasets/demo"), 0);

    let requests = server.requests();
    let paths: Vec<_> = requests.iter().map(Recorded::path).collect();
    assert_eq!(paths, [PLAN, PLAN, CREATE, CREATE].repeat(2));
    let mut keys = Vec::new();
    for (i, seed) in [42, 123].iter().enumerate() {
        let create = &requests[2 + i];
        let retry = &requests[6 + i];
        let body = create.json();
        assert_eq!(body, requests[i].json());
        assert_eq!(body, retry.json());
        assert_eq!(body["recipe"]["seed"], *seed);
        assert_eq!(body["split"]["seed"], 7);
        assert_eq!(body["max_cost_usd"], 4.0);
        assert_eq!(
            body["dataset_snapshot"],
            json!({"id":"ds_demo","version":3})
        );
        let key = create.header("idempotency-key").unwrap();
        assert_eq!(retry.header("idempotency-key"), Some(key));
        keys.push(key);
    }
    assert_ne!(keys[0], keys[1]);
}

#[test]
fn wait_reports_the_mean_and_sample_stddev_across_training_seeds() {
    let server = MockServer::start(|r| {
        let loss = match r.path() {
            "/v1/runs/run_42" => 1.0,
            "/v1/runs/run_123" => 3.0,
            _ => return reply(r),
        };
        Reply::json(
            200,
            json!({
                "id": r.path().rsplit('/').next().unwrap(), "status": "completed", "recipe_kind": "sft",
                "eval_report": {"metric_name": "eval_loss", "metric_mode": "min", "eval_loss": loss}
            }),
        )
    });
    let args = [
        "--seeds",
        "42,123",
        "--wait",
        "--idempotency-key",
        "wait",
        "--json",
    ];
    let summary = data(train(&server, "", &args));
    let metrics = summary["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 1);
    let metric = &metrics[0];
    assert_eq!(metric["metric_name"], "eval_loss");
    assert_eq!(metric["count"], 2);
    assert_eq!(metric["mean"], 2.0);
    assert!((metric["stddev"].as_f64().unwrap() - 2_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn wait_keeps_distinct_configs_separate_and_ignores_yaml_key_order() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let req = r.json();
            let seed = &req["recipe"]["seed"];
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"), "status":"completed",
                    "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
                }),
            );
        }
        reply(r)
    });
    let groups = "sweep:
  - {seed: 1, lr: 0.0001, epochs: 2}
  - {epochs: 2, lr: 0.0001, seed: 3}
  - {lr: 0.0002, epochs: 2, seed: [5, 7]}";
    let summary = data(train(&server, groups, &["--wait", "--json"]));
    let metrics = summary["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2);
    assert_eq!(metrics[0]["mean"], 2.0);
    assert_eq!(metrics[1]["mean"], 6.0);
}

#[test]
fn unsupported_server_and_separate_billing_never_start_jobs() {
    for field in ["seed", "evals", "labeling"] {
        let server = MockServer::start(move |r| {
            if r.path() == PLAN {
                let mut plan = json!({"dataset_version":3, "resolved_config":{"seed":42}});
                match field {
                    "seed" => plan["resolved_config"] = json!({}),
                    "labeling" => plan["labeling"] = json!({}),
                    _ => plan["cost_breakdown"] = json!({"eval_usd":0.1}),
                }
                return Reply::json(200, plan);
            }
            reply(r)
        });
        train(&server, "", &["--seeds", "42", "--json"]).code(2);
        assert_eq!(server.count("POST", CREATE), 0);
    }
}
