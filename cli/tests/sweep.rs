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
    let base = "name: trial\ndataset: demo\nrecipe: sft\nsplit: {seed: 7}\nmax_cost_usd: 8";
    std::fs::write(dir.path().join("run.yaml"), format!("{base}\n{settings}\n")).unwrap();
    assert_cmd::cargo::cargo_bin_cmd!("grad")
        .current_dir(dir.path())
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path())
        .env_remove("GRADIATED_PROFILE")
        .env_remove("GRAD_PROJECT")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["--base-url", &server.url, "--api-key", "grad_cli_test"])
        .args(["train", "-f", "run.yaml"])
        .args(args)
        .timeout(Duration::from_secs(10))
        .assert()
}

fn data(command: assert_cmd::assert::Assert) -> Value {
    let response: Value = serde_json::from_slice(&command.success().get_output().stdout).unwrap();
    response["data"].clone()
}

fn resolved_config(req: &Value) -> Value {
    json!({
        "name": req["name"], "recipe_kind": "sft", "dataset":req["dataset"], "dataset_version": 3,
        "model":"test/tiny-qwen3", "batch_size":8, "rule_version":"auto@3",
        "seed": req["recipe"]["seed"], "split": req["split"],
        "schedule": req["recipe"]["schedule"].as_str().unwrap_or("linear"),
        "warmup": req["recipe"]["warmup"].as_f64().unwrap_or(0.03),
        "epochs": req["recipe"]["epochs"].as_i64().unwrap_or(1),
        "optimizer": {"grad_clip": req["recipe"]["optimizer"]["grad_clip"].as_f64().unwrap_or(1.0)},
        "lr": req["recipe"]["lr"].as_f64().unwrap_or(0.0001),
        "lr_source": if req["recipe"]["lr"].is_number() { "explicit" } else { "auto" }
    })
}

fn without_rate(req: &Value) -> Value {
    let mut config = resolved_config(req);
    config.as_object_mut().unwrap().remove("lr");
    config
}

fn reply(r: &Recorded) -> Reply {
    let req = r.json();
    let name = &req["name"];
    let config = resolved_config(&req);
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
    let selected =
        "sweep: [{learning_rate: 0.0001, adapter.rank: 8}, {lr: 0.0002, adapter.rank: 16}]";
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
    for bad in ["--seeds=-1,2", "--seeds=9007199254740992"] {
        let out = train(&server, "", &["--count", bad]).code(2);
        let message = String::from_utf8_lossy(&out.get_output().stderr);
        assert!(
            message.contains("--seeds") && !message.contains("sweep.seed"),
            "{message}"
        );
    }
    for settings in [GRID, "sweep: [{seed: 42, lr: 0.0001}]"] {
        train(&server, settings, &["--count", "--seeds", "1,2"]).code(2);
    }
    for spec in ["seed=1", "seed.unknown=2"] {
        train(&server, "", &["--count", "--seeds", "1,2", "--set", spec]).code(2);
    }
    train(&server, GRID, &["--count", "--local"]).code(2);
    assert!(server.requests().is_empty());
}

#[test]
fn sweep_checks_keys_and_mode_before_planning_or_splitting_the_budget() {
    let server = MockServer::start(reply);
    for mode in [None, Some("--plan"), Some("--count")] {
        let mut args = vec!["--idempotency-key", "bad key"];
        args.extend(mode);
        let out = train(&server, GRID, &args).code(2);
        assert!(String::from_utf8_lossy(&out.get_output().stderr).contains("visible ASCII"));
    }
    let out = train(&server, GRID, &["--local", "--max-cost-usd", "0.000000001"]).code(2);
    assert!(String::from_utf8_lossy(&out.get_output().stderr).contains("queued workspace runs"));
    assert!(server.requests().is_empty());
}

#[test]
fn omit_project_requires_a_sweep_retry_and_excludes_explicit_projects() {
    let server = MockServer::start(reply);
    let retry = ["--omit-project", "--idempotency-key", "original"];
    train(&server, GRID, &["--omit-project"]).code(2);
    train(&server, "", &retry).code(2);
    train(
        &server,
        GRID,
        &[&retry[..], &["--project", "research"]].concat(),
    )
    .code(2);
    assert!(server.requests().is_empty());
}

#[test]
fn generated_key_note_preserves_an_omitted_project() {
    let server = MockServer::start(reply);
    let out = train(&server, "sweep: {seed: [1,2]}", &[]).success();
    let stderr = String::from_utf8_lossy(&out.get_output().stderr);
    assert!(
        stderr.lines().any(
            |line| line.contains("--idempotency-key sweep-") && line.contains("--omit-project")
        ),
        "{stderr}"
    );
}

#[test]
fn generated_key_note_waits_until_default_project_exists() {
    let fail = AtomicBool::new(true);
    let server = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/projects") => Reply::json(200, json!({"projects":[]})),
        ("POST", "/v1/projects") if fail.swap(false, Ordering::SeqCst) => {
            Reply::problem(403, "forbidden", "Cannot create project")
        }
        ("POST", "/v1/projects") => {
            Reply::json(201, json!({"id":"prj_default","name":"default-project"}))
        }
        _ => reply(r),
    });
    let grid = "sweep: {seed: [1,2]}";
    let failed = train(&server, grid, &[]).failure();
    assert_eq!(server.count("POST", "/v1/projects"), 1);
    assert_eq!(server.count("POST", CREATE), 0);
    let stderr = String::from_utf8_lossy(&failed.get_output().stderr);
    assert!(!stderr.contains("--project default-project"), "{stderr}");

    let retry = train(&server, grid, &[]).success();
    assert_eq!(server.count("POST", CREATE), 2);
    let stderr = String::from_utf8_lossy(&retry.get_output().stderr);
    assert!(
        stderr
            .lines()
            .any(|line| line.contains("--idempotency-key sweep-")
                && line.contains("--project default-project")),
        "{stderr}"
    );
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
fn retry_checks_saved_settings_before_rejecting_recalibrated_duplicates() {
    let grid = "sweep: [{seed: 7, lr: auto}, {seed: 7, lr: 0.0002}]";
    let changed = AtomicBool::new(false);
    let server = MockServer::start(move |r| {
        let req = r.json();
        let first = req["recipe"]["lr"] == "auto";
        let saved = resolved_config(&req);
        if r.path() == PLAN && first && changed.load(Ordering::SeqCst) {
            let mut current = saved.clone();
            current["lr"] = json!(0.0002);
            let mut plan = json!({"dataset_version":3, "resolved_config":current});
            if r.header("idempotency-key")
                .is_some_and(|k| k.starts_with("sweep-"))
            {
                plan["existing_run_config"] = saved;
            }
            return Reply::json(200, plan);
        }
        if r.path() == CREATE {
            if !first && !changed.swap(true, Ordering::SeqCst) {
                return Reply::problem(422, "validation_error", "Submission interrupted");
            }
            return Reply::json(
                202,
                json!({
                    "id": if first {"original"} else {"remaining"}, "status":"queued",
                    "resolved_config":saved
                }),
            );
        }
        reply(r)
    });
    let failed = train(&server, grid, &["--json"]).code(5);
    let err: Value = serde_json::from_slice(&failed.get_output().stderr).unwrap();
    let key = err["error"]["details"]["retry_key"].as_str().unwrap();
    let result = data(train(&server, grid, &["--json", "--idempotency-key", key]));
    assert_eq!(result["runs"][0]["run_id"], "original");
    assert_eq!(result["runs"][1]["run_id"], "remaining");
    let requests = server.requests();
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    let plans: Vec<_> = requests.iter().filter(|r| r.path() == PLAN).collect();
    assert_eq!((plans.len(), creates.len()), (4, 4));
    for i in 0..2 {
        for retry in [plans[i + 2], creates[i + 2]] {
            assert_eq!(
                retry.header("idempotency-key"),
                creates[i].header("idempotency-key")
            );
            assert_eq!(retry.body, creates[i].body);
        }
    }
}

#[test]
fn keyed_plans_reject_new_duplicates_but_allow_replaying_two_accepted_runs() {
    let grid = "sweep: [{seed: 7, lr: auto}, {seed: 7, lr: 0.0002}]";
    for accepted in 0..=2 {
        let server = MockServer::start(move |r| {
            if r.path() != PLAN {
                return reply(r);
            }
            let req = r.json();
            let first = req["recipe"]["lr"] == "auto";
            let mut current = resolved_config(&req);
            if accepted == 0 {
                current["lr"] = json!(0.0002);
            }
            let mut plan = json!({"dataset_version":3, "resolved_config":current});
            if accepted == 2 || (accepted == 1 && first) {
                current["lr"] = json!(0.0002);
                plan["existing_run_config"] = current;
            }
            Reply::json(200, plan)
        });
        let result = train(&server, grid, &["--json", "--idempotency-key", "study"]);
        if accepted == 2 {
            result.success();
            assert_eq!(server.count("POST", CREATE), 2);
        } else {
            let failed = result.code(2);
            assert!(
                String::from_utf8_lossy(&failed.get_output().stderr).contains("same configuration")
            );
            assert_eq!(server.count("POST", CREATE), 0);
        }
    }
}

#[test]
fn retry_warns_about_matching_accepted_rates_without_wait_or_a_seed_axis() {
    let server = MockServer::start(|r| {
        let req = r.json();
        let current = resolved_config(&req);
        let mut saved = current.clone();
        saved["lr"] = json!(0.0002);
        match r.path() {
            PLAN => Reply::json(
                200,
                json!({
                    "dataset_version":3, "resolved_config":current, "existing_run_config":saved
                }),
            ),
            CREATE => Reply::json(
                202,
                json!({"id": req["name"], "status":"queued", "resolved_config":saved}),
            ),
            _ => reply(r),
        }
    });
    let grid = "sweep: {lr: [auto, 0.0002]}";
    let warning =
        "trial-001 and trial-002 were already accepted with the same settings and training seed 7.";
    let plan = train(&server, grid, &["--plan", "--idempotency-key", "study"]).success();
    assert!(String::from_utf8_lossy(&plan.get_output().stderr).contains(warning));
    assert_eq!(server.count("POST", CREATE), 0);

    let replay = train(&server, grid, &["--json", "--idempotency-key", "study"]).success();
    let response: Value = serde_json::from_slice(&replay.get_output().stdout).unwrap();
    assert_eq!(response["warnings"], json!([warning]));
    assert_eq!(response["data"]["runs"][0]["run_id"], "trial-001");
    assert_eq!(response["data"]["runs"][1]["run_id"], "trial-002");
    assert_eq!(server.count("POST", CREATE), 2);
}

#[test]
fn invalid_saved_settings_never_authorize_a_new_trial() {
    for (field, invalid) in [
        ("split", json!({})),
        ("seed", json!(1)),
        ("dataset_version", json!(4)),
        ("lr", json!(0)),
        ("name", json!("unrelated")),
    ] {
        let server = MockServer::start(move |r| {
            if r.path() != PLAN {
                return reply(r);
            }
            let current = resolved_config(&r.json());
            let mut saved = current.clone();
            saved[field] = invalid.clone();
            Reply::json(
                200,
                json!({
                    "dataset_version":3, "resolved_config":current, "existing_run_config":saved
                }),
            )
        });
        let grid = "sweep: {seed: [0, 1], split.seed: [0]}";
        let failed = train(&server, grid, &["--json", "--idempotency-key", "study"]).code(2);
        assert!(
            String::from_utf8_lossy(&failed.get_output().stderr).contains("saved configuration")
        );
        assert_eq!(server.count("POST", CREATE), 0);
    }
}

#[test]
fn duplicate_resolved_defaults_prevent_all_creates() {
    let server = MockServer::start(reply);
    // The automatic rate matches the explicit rate, and the training seed
    // defaults to split.seed. Different request shapes would train the same job.
    let grid = "sweep: [{lr: auto}, {seed: 7, lr: 0.0001}]";
    let failed = train(&server, grid, &["--json"]).code(2);
    let err: Value = serde_json::from_slice(&failed.get_output().stderr).unwrap();
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("same configuration"));
    assert_eq!(server.count("POST", PLAN), 2);
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn plan_distinguishes_a_free_run_from_an_omitted_total() {
    let server = MockServer::start(|r| {
        if r.path() != PLAN {
            return reply(r);
        }
        let req = r.json();
        let mut plan = json!({
            "dataset_version":3, "resolved_config":resolved_config(&req),
            "estimated_tokens":1_000_000, "price_per_million_tokens":0.0,
            "cost_breakdown":{"train_usd":0.0, "teacher_usd":5.0}
        });
        if req["recipe"]["seed"] == 1 {
            plan["estimated_cost_usd"] = json!(0.0);
        }
        Reply::json(200, plan)
    });
    let out = train(&server, "sweep: {seed: [1, 2]}", &["--plan", "--json"]).success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    let warnings = result["warnings"].to_string();
    assert!(
        warnings.contains("trial-002") && !warnings.contains("trial-001"),
        "{warnings}"
    );
    assert_eq!(result["data"]["runs"][0]["estimated_cost_usd"], 0.0);
    assert_eq!(result["data"]["runs"][1]["estimated_cost_usd"], 5.0);
    assert_eq!(result["data"]["estimated_cost_usd"], 5.0);
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn plan_uses_the_billed_quote_when_tokens_imply_a_different_cost() {
    let server = MockServer::start(|r| {
        if r.path() != PLAN {
            return reply(r);
        }
        let req = r.json();
        let first = req["recipe"]["seed"] == 1;
        Reply::json(
            200,
            json!({
                "dataset_version":3, "resolved_config":resolved_config(&req),
                "estimated_tokens":1_000_000, "price_per_million_tokens":if first {1.0} else {5.0},
                "estimated_cost_usd":if first {5.0} else {1.0}
            }),
        )
    });
    let out = train(&server, "sweep: {seed: [1, 2]}", &["--plan", "--json"]).success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    let warnings = result["warnings"].to_string();
    assert!(
        warnings.contains("trial-001") && !warnings.contains("trial-002"),
        "{warnings}"
    );
    assert_eq!(result["data"]["estimated_cost_usd"], 6.0);
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn plan_counts_each_run_once_per_visible_warning() {
    let server = MockServer::start(|r| {
        if r.path() == PLAN {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            let warnings = match seed {
                1 => vec!["Repeated", "\x1b[31mRepeated\x1b[0m", "Common"],
                2 => vec!["Repeated", "Common"],
                _ => vec!["Common"],
            };
            return Reply::json(
                200,
                json!({
                    "dataset_version": 3, "resolved_config":{"seed":seed, "split":{"seed":7}},
                    "warnings": warnings
                }),
            );
        }
        reply(r)
    });
    let out = train(&server, "sweep: {seed: [1,2,3]}", &["--plan", "--json"]).success();
    let response: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    assert_eq!(
        response["warnings"],
        json!(["All runs · Common", "trial-001, trial-002 · Repeated"])
    );
}

#[test]
fn plan_warns_when_the_sweep_overrides_a_seed_or_exceeds_a_share() {
    let server = MockServer::start(|r| {
        if r.path() == PLAN {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            return Reply::json(
                200,
                json!({
                    "dataset_version": 3, "resolved_config":{"seed":seed, "split":{"seed":7}},
                    // The first estimate rounds up to the nearest micro-USD.
                    // Its unrounded cost can still fit under the $8/3 share.
                    "estimated_cost_usd": if seed == 1 { 2.666667 } else { 5.0 },
                    "estimated_tokens": 1_000_000,
                    "price_per_million_tokens": if seed == 1 { 2.6666665 } else { 5.0 },
                    "warnings": if seed == 3 {
                        vec!["Estimated training cost ($5.000000) exceeds max_cost_usd ($2.666667). The run will stop at its budget."]
                    } else { vec![] }
                }),
            );
        }
        reply(r)
    });
    let out = train(
        &server,
        "seed: 42",
        &["--seeds", "1,2,3", "--plan", "--json"],
    )
    .success();
    let response: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    let warnings = response["warnings"].to_string();
    assert!(warnings.contains("base seed"), "{warnings}");
    assert!(
        warnings.contains("trial-002") && warnings.contains("budget"),
        "{warnings}"
    );
    assert!(!warnings.contains("trial-001"));
    assert_eq!(warnings.matches("trial-003").count(), 1, "{warnings}");
    assert!(warnings.contains("exceeds max_cost_usd"), "{warnings}");
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn nested_flags_cannot_silently_override_swept_fields() {
    let server = MockServer::start(reply);
    let grid = "sweep: {adapter.rank: [8, 16]}";
    for spec in ["adapter.rank=32", "adapter={kind: lora, rank: 32}"] {
        train(&server, grid, &["--count", "--set", spec]).code(2);
    }
    train(
        &server,
        grid,
        &["--count", "--set", "adapter={kind: lora, alpha: 32}"],
    )
    .success()
    .stdout("2\n");
    assert!(server.requests().is_empty());
}

#[test]
fn nested_dpo_loss_flags_cannot_override_a_beta_sweep() {
    let server = MockServer::start(reply);
    for spec in ["loss.beta=0.3", "loss={kind: sigmoid, beta: 0.3}"] {
        train(
            &server,
            "sweep: {beta: [0.1, 0.2]}",
            &["--recipe", "dpo", "--count", "--set", spec],
        )
        .code(2);
    }
    assert!(server.requests().is_empty());
}

#[test]
fn invalid_split_input_with_cli_overrides_is_a_usage_error() {
    let server = MockServer::start(reply);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.yaml");
    std::fs::write(
        &path,
        "name: study\ndataset: demo\nrecipe: sft\nsplit: invalid\n",
    )
    .unwrap();
    assert_cmd::cargo::cargo_bin_cmd!("grad")
        .env("HOME", dir.path())
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args([
            "--base-url",
            &server.url,
            "train",
            "--count",
            "--seeds",
            "1,2",
            "--split",
            "random",
            "-f",
        ])
        .arg(path)
        .assert()
        .code(2);
    assert!(server.requests().is_empty());
}

#[test]
fn retry_plan_distinguishes_new_spend_and_skips_budget_alerts_for_accepted_runs() {
    let server = MockServer::start(|r| {
        if r.path() != PLAN {
            return reply(r);
        }
        let req = r.json();
        let seed = req["recipe"]["seed"].as_i64().unwrap();
        let config = resolved_config(&req);
        let mut plan = json!({
            "dataset_version":3, "resolved_config":config, "estimated_cost_usd":4.0
        });
        if seed < 3 {
            plan["existing_run_config"] = config;
        }
        if seed == 2 {
            plan["warnings"] = json!([
                "Estimated training cost ($4.00) exceeds max_cost_usd ($2.67).",
                "Small dataset."
            ]);
        }
        Reply::json(200, plan)
    });
    let grid = "sweep: {seed: [1, 2, 3]}";
    let args = ["--plan", "--idempotency-key", "partial", "--json"];
    let out = train(&server, grid, &args).success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    let report = &result["data"];
    assert_eq!(report["estimated_cost_usd"], 12.0);
    assert_eq!(report["estimated_new_cost_usd"], 4.0);
    assert_eq!(report["runs"][0]["already_accepted"], true);
    assert_eq!(report["runs"][2]["already_accepted"], false);
    let warnings = result["warnings"].to_string();
    assert!(!warnings.contains("trial-001") && !warnings.contains("exceeds max_cost_usd"));
    assert!(
        warnings.contains("trial-002 · Small dataset."),
        "{warnings}"
    );
    assert!(
        warnings.contains("trial-003 · The estimate exceeds"),
        "{warnings}"
    );
    let out = train(&server, grid, &args[..3]).success();
    let text = String::from_utf8_lossy(&out.get_output().stdout);
    assert!(
        text.contains("2 already accepted") && text.contains("$4.00 for new runs"),
        "{text}"
    );
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn replay_only_trials_require_a_match_and_preflight_for_every_other_slot() {
    let grid = "dataset_snapshot: {id: ds_demo, version: 3}\nsweep: {seed: [1, 2]}";
    let args = ["--json", "--idempotency-key", "pinned"];
    for mode in ["accepted", "unsubmitted", "missing-config"] {
        let server = MockServer::start(move |r| {
            let req = r.json();
            if r.path() == PLAN {
                let saved = resolved_config(&req);
                let mut plan = json!({
                    "dataset_version":3, "resolved_config":saved, "existing_run_config":saved,
                    "replay_only":true, "estimated_cost_usd":0, "warnings":["Replay only"]
                });
                if req["recipe"]["seed"] == 2 {
                    match mode {
                        "unsubmitted" => {
                            return Reply::problem(404, "dataset_not_found", "Expired")
                        }
                        "missing-config" => plan["existing_run_config"] = Value::Null,
                        _ => {}
                    }
                }
                return Reply::json(200, plan);
            }
            if r.path() == CREATE {
                return reply(r).with_header("Idempotent-Replayed", "true");
            }
            reply(r)
        });
        let result = train(&server, grid, &args);
        assert_eq!(server.count("GET", "/v1/datasets/demo"), 0);
        assert_eq!(server.count("POST", PLAN), 2);
        if mode == "accepted" {
            let report = data(result);
            assert_eq!(report["runs"][0]["run_id"], "run_1");
            assert_eq!(report["runs"][1]["run_id"], "run_2");
            assert_eq!(report["runs"][0]["estimated_cost_usd"], Value::Null);
            assert_eq!(report["estimated_cost_usd"], Value::Null);
            assert_eq!(report["estimated_new_cost_usd"], 0.0);
            let plan = train(&server, grid, &["--plan", "--idempotency-key", "pinned"]).success();
            assert!(String::from_utf8_lossy(&plan.get_output().stdout).contains("replay only"));
            assert_eq!(server.count("POST", CREATE), 2);
        } else {
            result.failure();
            assert_eq!(server.count("POST", CREATE), 0);
        }
    }
}

#[test]
fn expired_continuation_needs_the_submitted_model_and_project() {
    let server = MockServer::start(|r| {
        let req = r.json();
        match r.path() {
            "/v1/projects" => Reply::json(200, json!({"projects":[]})),
            PLAN if req["recipe"]["model"] == "base@latest" => {
                Reply::problem(404, "dataset_not_found", "Expired")
            }
            PLAN if req["project"] == "original" && req["recipe"]["model"] == "base@1" => {
                let mut saved = resolved_config(&req);
                saved["base_artifact"] = json!({"id":"base@1"});
                Reply::json(
                    200,
                    json!({
                        "dataset_version":3, "resolved_config":saved, "existing_run_config":saved,
                        "replay_only":true, "estimated_cost_usd":0
                    }),
                )
            }
            PLAN => Reply::problem(422, "validation_error", "Unknown project"),
            CREATE => reply(r).with_header("Idempotent-Replayed", "true"),
            _ => reply(r),
        }
    });
    let grid =
        "dataset_snapshot: {id: ds_demo, version: 3}\nsweep: {seed: [1, 2]}\nmodel: base@latest";
    let args = [
        "--json",
        "--idempotency-key",
        "pinned",
        "--project",
        "original",
    ];
    let failed = train(&server, grid, &args).code(4);
    let err: Value = serde_json::from_slice(&failed.get_output().stderr).unwrap();
    assert!(err["error"]["hint"]
        .as_str()
        .unwrap()
        .contains("versioned model"));
    let pinned = grid.replace("@latest", "@1");
    let mut wrong = args;
    wrong[4] = "unknown";
    train(&server, &pinned, &wrong).code(5);
    assert_eq!(server.count("POST", CREATE), 0);

    let recovered = data(train(&server, &pinned, &args));
    assert_eq!(recovered["model"], "base@1");
    assert_eq!(recovered["project"], "original");
    assert_eq!(recovered["runs"][1]["run_id"], "run_2");
    let requests = server.requests();
    let plans: Vec<_> = requests.iter().filter(|r| r.path() == PLAN).collect();
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    assert_eq!((plans.len(), creates.len()), (4, 2));
    for (plan, create) in plans[2..].iter().zip(creates) {
        assert_eq!(plan.body, create.body);
        assert_eq!(
            plan.header("idempotency-key"),
            create.header("idempotency-key")
        );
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
    // This legacy mock returns 404 for the project index.
    assert!(summary.get("project").is_none());
    let rows = summary["runs"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_ne!(rows[0]["run_id"], rows[1]["run_id"]);
    assert_eq!(server.count("GET", "/v1/datasets/demo"), 0);

    let requests = server.requests();
    assert_eq!(server.count("GET", "/v1/projects"), 2);
    let requests: Vec<_> = requests.iter().filter(|r| r.method == "POST").collect();
    let paths: Vec<_> = requests.iter().map(|r| r.path()).collect();
    assert_eq!(paths, [PLAN, PLAN, CREATE, CREATE].repeat(2));
    let mut keys = Vec::new();
    for (i, seed) in [42, 123].iter().enumerate() {
        let create = requests[2 + i];
        let retry = requests[6 + i];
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

fn completed_server(resolve: fn(&Value) -> Value) -> MockServer {
    MockServer::start(move |r| {
        if r.path() != CREATE {
            return reply(r);
        }
        let req = r.json();
        let index = req["name"]
            .as_str()
            .unwrap()
            .strip_prefix("trial-")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        Reply::json(
            202,
            json!({
                "id":format!("run_{index}"), "status":"completed",
                "resolved_config":resolve(&req),
                "eval_report":{"metric_name":"eval_loss","eval_loss":req["recipe"]["seed"]}
            }),
        )
    })
}

#[test]
fn wait_cleans_server_values_for_the_terminal_and_preserves_json() {
    const SCHEDULE: &str = "custom\u{1b}[2J\r\nschedule";
    let server = completed_server(|req| {
        let mut config = resolved_config(req);
        config["schedule"] = json!(SCHEDULE);
        config
    });
    let grid = "sweep: {seed: [1, 2], schedule: [linear]}";
    let out = train(&server, grid, &["--wait"]).success();
    let text = String::from_utf8_lossy(&out.get_output().stdout);
    assert!(text.contains("schedule=custom  schedule (n=2)"), "{text:?}");
    assert!(!text.contains(['\u{1b}', '\r']));
    let report = data(train(&server, grid, &["--wait", "--json"]));
    assert_eq!(report["metrics"][0]["parameters"]["schedule"], SCHEDULE);
}

#[test]
fn wait_identifies_the_runs_when_the_server_omits_swept_fields() {
    let server = completed_server(
        |req| json!({"seed":req["recipe"]["seed"], "split":{"seed":7}, "lr":0.0001}),
    );
    let grid = "sweep: {seed: [1, 2], lr: [auto], epochs: [1], optimizer.grad_clip: [0]}";
    let out = train(&server, grid, &["--wait"]).success();
    let text = String::from_utf8_lossy(&out.get_output().stdout);
    assert!(text.contains("run_1, run_2"), "{text}");
    assert!(
        text.contains("lr=0.0001") && text.contains("epochs=null"),
        "{text}"
    );
    let report = data(train(&server, grid, &["--wait", "--json"]));
    assert_eq!(
        report["metrics"][0]["parameters"],
        json!({"epochs":null, "lr":0.0001, "optimizer.grad_clip":null})
    );
}

#[test]
fn wait_keeps_checked_seeds_but_omits_unverified_runs_from_aggregates() {
    let server = completed_server(|_| json!({}));
    let out = train(&server, GRID, &["--wait", "--json"]).success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    let summary = &result["data"];
    assert!(result["warnings"]
        .to_string()
        .contains("saved configuration"));
    for r in summary["runs"].as_array().unwrap() {
        assert_eq!(r["training_seed"], r["parameters"]["seed"]);
        assert_eq!(r["split_seed"], 7);
        assert!(r["metric_value"].is_number());
    }
    assert_eq!(summary["metrics"], json!([]));
}

#[test]
fn wait_never_pools_an_unverified_replay_with_verified_runs() {
    let server = completed_server(|req| {
        if req["recipe"]["seed"] == 1 {
            json!({})
        } else {
            resolved_config(req)
        }
    });
    let report = data(train(
        &server,
        "sweep: {seed: [1, 2, 3]}",
        &["--wait", "--json", "--idempotency-key", "retry"],
    ));
    assert_eq!(report["metrics"].as_array().unwrap().len(), 1);
    assert_eq!(report["metrics"][0]["run_ids"], json!(["run_2", "run_3"]));
    assert_eq!(report["metrics"][0]["mean"], 2.5);
}

#[test]
fn wait_keeps_a_missing_implicit_rate_out_of_the_known_group() {
    let server = completed_server(|req| {
        if req["recipe"]["seed"] == 2 {
            without_rate(req)
        } else {
            resolved_config(req)
        }
    });
    let report = data(train(
        &server,
        "sweep: {seed: [1, 2, 3]}",
        &["--wait", "--json"],
    ));
    assert_eq!(report["metrics"].as_array().unwrap().len(), 2);
    assert_eq!(report["metrics"][0]["run_ids"], json!(["run_1", "run_3"]));
    assert_eq!(report["metrics"][0]["parameters"], json!({"lr":0.0001}));
    assert_eq!(report["metrics"][1]["run_ids"], json!(["run_2"]));
    assert_eq!(report["metrics"][1]["parameters"], json!({"lr":null}));
    assert_eq!(report["runs"][1]["metric_value"], 2.0);
}

#[test]
fn missing_fields_use_the_expanded_request_and_plan_seed() {
    let server = MockServer::start(|r| {
        let req = r.json();
        let seed = req["recipe"]["seed"].as_i64().unwrap_or(42);
        match r.path() {
            PLAN => Reply::json(
                200,
                json!({"dataset_version":3, "resolved_config":{"warmup":0.1, "seed":seed, "split":{"seed":7}}}),
            ),
            CREATE => Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"), "status":"completed",
                    "resolved_config":{"split":{"seed":7},"lr":0.0001},
                    "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
                }),
            ),
            _ => reply(r),
        }
    });
    let grid = "warmup: 0.1\nsweep: [{warmup: 0.1}, {seed: 2}]";
    let report = data(train(&server, grid, &["--wait", "--json"]));
    assert_eq!(report["runs"][0]["training_seed"], 42);
    assert_eq!(report["runs"][1]["training_seed"], 2);
    assert_eq!(report["metrics"][0]["run_ids"], json!(["run_42", "run_2"]));
    assert_eq!(report["metrics"][0]["parameters"], json!({"warmup":null}));
}

#[test]
fn wait_distinguishes_explicit_defaults_from_missing_schedule_and_warmup() {
    let server = completed_server(|req| {
        if req["recipe"]["schedule"] == "linear" {
            resolved_config(req)
        } else {
            json!({"lr":0.0001})
        }
    });
    let grid = "sweep:
  - {seed: [1, 2], schedule: linear, warmup: 0}
  - {seed: [1, 2], schedule: cosine, warmup: 0.1}";
    let summary = data(train(&server, grid, &["--wait", "--json"]));
    let metrics = summary["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2);
    assert_eq!(
        metrics[0]["parameters"],
        json!({"schedule":"linear","warmup":0.0})
    );
    assert_eq!(
        metrics[1]["parameters"],
        json!({"schedule":null,"warmup":null})
    );
    assert_eq!(summary["runs"][2]["training_seed"], 1);
    assert_eq!(summary["runs"][2]["split_seed"], 7);
}

#[test]
fn contradictory_saved_seeds_stop_further_creates_and_preserve_the_run_id() {
    for wrong in [json!({"seed":9}), json!({"split":{"seed":9}})] {
        let server = MockServer::start(move |r| {
            if r.path() == CREATE {
                Reply::json(
                    202,
                    json!({"id":"run_1","status":"queued","resolved_config":wrong}),
                )
            } else {
                reply(r)
            }
        });
        let out = train(&server, GRID, &["--json"]).code(1);
        let result: Value = serde_json::from_slice(&out.get_output().stderr).unwrap();
        assert_eq!(result["error"]["code"], "seed_mismatch");
        let hint = result["error"]["hint"].as_str().unwrap();
        assert!(hint.contains("dataset_snapshot"));
        assert!(hint.contains(result["error"]["details"]["retry_key"].as_str().unwrap()));
        assert!(
            hint.contains("run_1") && !hint.contains("Retry with"),
            "{hint}"
        );
        assert_eq!(result["error"]["details"]["runs"][0]["run_id"], "run_1");
        assert_eq!(server.count("POST", CREATE), 1);
    }
}

#[test]
fn wait_separates_dpo_rules_that_filter_different_preference_pairs() {
    let server = MockServer::start(|r| {
        if !matches!(r.path(), PLAN | CREATE) {
            return reply(r);
        }
        let req = r.json();
        assert_eq!(req["recipe"]["kind"], "dpo");
        let seed = req["recipe"]["seed"].as_i64().unwrap();
        let mut config = resolved_config(&req);
        config["recipe_kind"] = json!("dpo");
        config["rule_version"] = json!("auto@5");
        if r.path() == PLAN {
            let mut plan = json!({"dataset_version":3, "resolved_config":config});
            if seed <= 2 {
                config["rule_version"] = json!("auto@2");
                plan["existing_run_config"] = config;
            }
            return Reply::json(200, plan);
        }
        if seed == 1 {
            // A partial replay may omit the already confirmed rule.
            config.as_object_mut().unwrap().remove("rule_version");
        } else if seed == 2 {
            config["rule_version"] = json!("auto@2");
        }
        let response = Reply::json(
            202,
            json!({
                "id":format!("run_{seed}"), "status":"completed", "resolved_config":config,
                "eval_report":{"metric_name":"preference_accuracy", "preference_accuracy":0.2 * seed as f64}
            }),
        );
        if seed <= 2 {
            response.with_header("Idempotent-Replayed", "true")
        } else {
            response
        }
    });
    let result = data(train(
        &server,
        "sweep: {seed: [1, 2, 3, 4]}",
        &[
            "--recipe",
            "dpo",
            "--idempotency-key",
            "study",
            "--wait",
            "--json",
        ],
    ));
    let metrics = result["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2);
    assert_eq!(metrics[0]["parameters"]["rule_version"], "auto@2");
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(metrics[1]["parameters"]["rule_version"], "auto@5");
    assert_eq!(metrics[1]["run_ids"], json!(["run_3", "run_4"]));
}

#[test]
fn wait_counts_a_seed_once_when_replay_collapses_two_planned_rates() {
    let server = completed_server(|req| {
        let mut config = resolved_config(req);
        config["lr"] = json!(0.0002);
        config["rule_version"] = if req["recipe"]["lr"] == "auto" {
            json!("auto@3")
        } else {
            json!("auto@4")
        };
        config
    });
    let grid = "sweep: [{seed: 1, lr: auto}, {seed: [1, 2], lr: 0.0002}]";
    let out = train(&server, grid, &["--wait", "--json"]).success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    assert!(result["warnings"]
        .to_string()
        .contains("repeats training seed 1"));
    let metrics = result["data"]["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0]["mean"], 1.5);
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_3"]));
    assert_eq!(result["data"]["runs"].as_array().unwrap().len(), 3);
}

#[test]
fn wait_ignores_rates_on_failed_runs_and_runs_without_a_metric() {
    let server = MockServer::start(|r| {
        if r.path() != CREATE {
            return reply(r);
        }
        let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
        Reply::json(
            202,
            json!({
                "id":format!("run_{seed}"),
                "status":if seed == 3 {"failed"} else {"completed"},
                "resolved_config":{"lr":if seed <= 2 {0.0001} else {0.0002},"split":{"seed":7}},
                "eval_report":if seed == 4 {Value::Null} else {json!({"metric_name":"eval_loss","eval_loss":seed})}
            }),
        )
    });
    let out = train(
        &server,
        "sweep: {seed: [1, 2, 3, 4]}",
        &["--wait", "--json"],
    )
    .code(7);
    let result: Value = serde_json::from_slice(&out.get_output().stderr).unwrap();
    let group = &result["error"]["details"]["metrics"][0];
    assert!(result["error"]["details"]["warnings"]
        .to_string()
        .contains("omitted seed"));
    assert_eq!(group["parameters"], json!({}));
    assert_eq!(group["run_ids"], json!(["run_1", "run_2"]));
}

#[test]
fn wait_separates_requested_values_when_create_omits_a_swept_setting() {
    let server = completed_server(|req| {
        let mut config = resolved_config(req);
        config.as_object_mut().unwrap().remove("optimizer");
        config
    });
    let grid = "sweep:
  - {seed: 1, optimizer.grad_clip: 1}
  - {seed: 2, optimizer.grad_clip: 1.0}
  - {seed: [1, 2], optimizer.grad_clip: 2}";
    let report = data(train(&server, grid, &["--wait", "--json"]));
    let metrics = report["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2, "{metrics:?}");
    for group in metrics {
        assert_eq!(group["parameters"], json!({"optimizer.grad_clip":null}));
        assert_eq!(group["count"], 2);
    }
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_3", "run_4"]));
}

#[test]
fn wait_keeps_requested_rates_and_scales_but_never_infers_missing_saved_rates() {
    let server = completed_server(|req| {
        let mut config = without_rate(req);
        config.as_object_mut().unwrap().remove("lr_source");
        config
    });
    let grid = "sweep:
  - {seed: [1, 2], lr: 1}
  - {seed: [3, 4], lr_scale: 1}
  - {seed: [5, 6], lr_scale: 2}";
    let report = data(train(&server, grid, &["--wait", "--json"]));
    let groups = report["metrics"].as_array().unwrap();
    assert_eq!(groups.len(), 3);
    for (group, mean) in groups.iter().zip([1.5, 3.5, 5.5]) {
        assert_eq!(group["parameters"], json!({"lr":null}));
        assert_eq!(group["mean"], mean);
    }
    assert_eq!(report["runs"].as_array().unwrap().len(), 6);
    for (i, row) in report["runs"].as_array().unwrap().iter().enumerate() {
        assert_eq!(row["metric_value"], (i + 1) as f64);
        let axis = if i < 2 { "lr" } else { "lr_scale" };
        assert_eq!(
            row["parameters"][axis].as_f64(),
            Some(if i < 4 { 1.0 } else { 2.0 })
        );
    }
}

#[test]
fn seed_study_with_saved_settings_reports_an_unknown_rate_once() {
    let server = completed_server(|req| {
        let mut config = without_rate(req);
        config.as_object_mut().unwrap().remove("rule_version");
        config["lr_source"] = json!("auto@3: calibrated at batch 128");
        config
    });
    let out = train(
        &server,
        "sweep: {seed: [1,2,3,4,5,6]}",
        &["--wait", "--json"],
    )
    .success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    let metrics = result["data"]["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0]["parameters"], json!({"lr":null}));
    assert_eq!(metrics[0]["count"], 6);
    assert_eq!(metrics[0]["mean"], 3.5);
    assert_eq!(result["warnings"].as_array().unwrap().len(), 1);
}

#[test]
fn unknown_rate_groups_normalize_automatic_rate_and_unit_scale() {
    let server = completed_server(without_rate);
    let grid = "sweep: [{seed: 1}, {seed: 2, lr: auto}, {seed: 3, lr_scale: 1}]";
    let report = data(train(&server, grid, &["--wait", "--json"]));
    let groups = report["metrics"].as_array().unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0]["parameters"], json!({"lr":null}));
    assert_eq!(groups[0]["count"], 3);
    assert_eq!(groups[0]["stddev"], 1.0);
}

#[test]
fn unknown_rate_needs_saved_training_settings_and_calibration() {
    let server = completed_server(|req| {
        let mut config = without_rate(req);
        let missing = match config["seed"].as_i64().unwrap() {
            1 => "model",
            2 => "epochs",
            3 => "batch_size",
            4 => "split",
            5 => {
                config.as_object_mut().unwrap().remove("lr_source");
                "rule_version"
            }
            _ => return json!({"seed":req["recipe"]["seed"],"split":{"seed":7}}),
        };
        config.as_object_mut().unwrap().remove(missing);
        config
    });
    let result = data(train(
        &server,
        "sweep: {seed: [1,2,3,4,5,6,7]}",
        &["--wait", "--json"],
    ));
    assert_eq!(result["metrics"], json!([]));
    for (i, row) in result["runs"].as_array().unwrap().iter().enumerate() {
        assert_eq!(row["metric_value"], (i + 1) as f64);
    }
}

#[test]
fn unknown_rate_groups_keep_different_saved_calibrations_separate() {
    let server = completed_server(|req| {
        let mut config = without_rate(req);
        if config["seed"].as_i64().unwrap() <= 2 {
            config["rule_version"] = json!("auto@2");
        }
        config
    });
    let result = data(train(
        &server,
        "sweep: {seed: [1,2,3,4]}",
        &["--wait", "--json"],
    ));
    let groups = result["metrics"].as_array().unwrap();
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(groups[1]["run_ids"], json!(["run_3", "run_4"]));
    assert!(groups
        .iter()
        .all(|group| group["parameters"] == json!({"lr":null})));
}

#[test]
fn a_sweep_without_seed_groups_never_warns_about_missing_rates() {
    let server = MockServer::start(|r| {
        if r.path() != CREATE {
            return reply(r);
        }
        let epochs = r.json()["recipe"]["epochs"].as_i64().unwrap();
        Reply::json(
            202,
            json!({
                "id":format!("run_{epochs}"),"status":"completed",
                "resolved_config":{"epochs":epochs,"split":{"seed":7}},
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        )
    });
    let out = train(&server, "sweep: {epochs: [1,2]}", &["--wait", "--json"]).success();
    let result: Value = serde_json::from_slice(&out.get_output().stdout).unwrap();
    assert_eq!(result["data"]["metrics"], json!([]));
    assert!(!result["warnings"].to_string().contains("learning rate"));
}

#[test]
fn wait_lists_members_when_different_defaults_give_groups_the_same_label() {
    let server = completed_server(|req| {
        let mut config = resolved_config(req);
        if config["seed"].as_i64().unwrap() > 2 {
            config["epochs"] = json!(2);
        }
        config
    });
    let out = train(&server, "sweep: {seed: [1, 2, 3, 4]}", &["--wait"]).success();
    let text = String::from_utf8_lossy(&out.get_output().stdout);
    assert!(text.contains("Runs · run_1, run_2"), "{text}");
    assert!(text.contains("Runs · run_3, run_4"), "{text}");
}

#[test]
fn wait_labels_numeric_spellings_with_the_resolved_optimizer_value() {
    let server = completed_server(resolved_config);
    let groups = "sweep:
  - {seed: 1, optimizer.grad_clip: 1}
  - {seed: 3, optimizer.grad_clip: 1.0}
  - {seed: 5, optimizer.grad_clip: 2}
  - {seed: 7, optimizer.grad_clip: 2.0}";
    let report = data(train(&server, groups, &["--wait", "--json"]));
    let metrics = report["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2);
    assert_eq!(
        metrics[0]["parameters"],
        json!({"optimizer.grad_clip": 1.0})
    );
    assert_eq!(
        metrics[1]["parameters"],
        json!({"optimizer.grad_clip": 2.0})
    );
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_3", "run_4"]));
    let out = train(&server, groups, &["--wait"]).success();
    let text = String::from_utf8_lossy(&out.get_output().stdout);
    assert!(
        text.contains("eval_loss · optimizer.grad_clip=1.0 (n=2)"),
        "{text}"
    );
    assert!(
        text.contains("eval_loss · optimizer.grad_clip=2.0 (n=2)"),
        "{text}"
    );
}

#[test]
fn wait_groups_partial_optimizer_betas_by_the_known_slot() {
    let server = completed_server(|req| {
        let mut config = resolved_config(req);
        let second = if req["recipe"]["seed"] == 3 {
            0.99
        } else {
            0.95
        };
        config["optimizer"]["betas"] = json!([null, second]);
        config
    });
    let result = data(train(
        &server,
        "sweep: {seed: [1,2,3]}",
        &["--wait", "--json"],
    ));
    let metrics = &result["metrics"];
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_3"]));
}

#[test]
fn wait_keeps_nulls_in_free_form_recipe_lists() {
    let server = completed_server(|req| {
        let mut config = resolved_config(req);
        let variant = if req["recipe"]["seed"] == 3 { "b" } else { "a" };
        config["recipe_params"] = json!({"custom":[null,variant]});
        config
    });
    let result = data(train(
        &server,
        "sweep: {seed: [1,2,3]}",
        &["--wait", "--json"],
    ));
    let metrics = &result["metrics"];
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_3"]));
}

#[test]
fn wait_keeps_distinct_configs_separate_and_ignores_yaml_key_order() {
    let server = completed_server(resolved_config);
    let groups = "sweep:
  - {seed: 1, lr: 0.0001, epochs: 1}
  - {lr: 0.0001, seed: 3}
  - {lr: 0.0002, epochs: 2, seed: [5, 7]}";
    let summary = data(train(&server, groups, &["--wait", "--json"]));
    let metrics = summary["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2);
    assert_eq!(metrics[0]["mean"], 2.0);
    assert_eq!(metrics[1]["mean"], 6.0);
    assert_eq!(metrics[0]["parameters"], json!({"lr": 0.0001, "epochs": 1}));
    assert_eq!(metrics[1]["parameters"], json!({"lr": 0.0002, "epochs": 2}));
}

#[test]
fn unsupported_server_and_separate_billing_never_start_jobs() {
    for field in ["seed", "evals", "labeling"] {
        let server = MockServer::start(move |r| {
            if r.path() == PLAN {
                let mut plan =
                    json!({"dataset_version":3, "resolved_config":{"seed":42, "split":{"seed":7}}});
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
