//! Preserve the state needed to inspect or retry a partially completed sweep.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use mock::{MockServer, Recorded, Reply};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

const SEEDS: &str = "sweep: {seed: [1, 2, 3]}";
const PLAN: &str = "/v1/runs/plan";
const CREATE: &str = "/v1/runs";

fn train(server: &MockServer, grid: &str, args: &[&str], code: i32) -> Value {
    train_file(server, &format!("dataset: demo\n{grid}"), args, code)
}

fn train_file(server: &MockServer, settings: &str, args: &[&str], code: i32) -> Value {
    let dir = tempfile::tempdir().unwrap();
    let base = "name: study\nrecipe: sft";
    std::fs::write(dir.path().join("run.yaml"), format!("{base}\n{settings}\n")).unwrap();
    let result = assert_cmd::cargo::cargo_bin_cmd!("grad")
        .current_dir(dir.path())
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path())
        .env_remove("GRADIATED_PROFILE")
        .env_remove("GRAD_PROJECT")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["--base-url", &server.url, "--api-key", "grad_cli_test"])
        .args(["train", "-f", "run.yaml", "--max-cost-usd", "1", "--json"])
        .args(args)
        .timeout(Duration::from_secs(10))
        .assert()
        .code(code);
    let output = result.get_output();
    serde_json::from_slice(if code == 0 {
        &output.stdout
    } else {
        &output.stderr
    })
    .unwrap()
}

fn reply(r: &Recorded) -> Reply {
    let body = r.json();
    let seed = &body["recipe"]["seed"];
    match r.path() {
        "/v1/datasets/demo" => Reply::json(
            200,
            json!({"id":"ds_demo", "name":"demo", "version":3, "ready_version":3}),
        ),
        PLAN => Reply::json(
            200,
            json!({
                "dataset_version": 3, "resolved_config": {"seed": seed, "split": {"seed": 7}}
            }),
        ),
        CREATE => Reply::json(
            202,
            json!({
                "id": format!("run_{seed}"), "status": "queued",
                "resolved_config": {"seed": seed, "split": {"seed": 7}, "lr":0.0002}
            }),
        ),
        _ => Reply::problem(404, "not_found", "Unexpected endpoint"),
    }
}

#[test]
fn implicit_training_seed_follows_the_saved_split_when_the_default_changed() {
    for planned in [None, Some(7), Some(9)] {
        let server = MockServer::start(move |r| match r.path() {
            PLAN => Reply::json(
                200,
                json!({
                    "dataset_version":3,"resolved_config":{"seed":planned,"split":{"seed":7}}
                }),
            ),
            CREATE => Reply::json(
                202,
                json!({
                    "id":"run_1", "status":"completed", "resolved_config":{"lr":0.0002,"split":{"seed":9}}
                }),
            ),
            _ => reply(r),
        });
        let result = train(&server, "sweep: {epochs: [1]}", &[], 0);
        let trial = &result["data"]["runs"][0];
        assert_eq!(trial["split_seed"], 9);
        assert_eq!(trial["training_seed"], 9);
        assert!(!result["warnings"].to_string().contains("omitted seed"));
    }
}

#[test]
fn ignored_split_seed_stops_the_sweep_before_any_create() {
    // Different training seeds keep both plans distinct even when the server
    // returns the same split seed for both.
    let server = MockServer::start(reply);
    let grid = "sweep: [{seed: 1, split.seed: 7}, {seed: 2, split.seed: 8}]";
    train(&server, grid, &[], 2);
    assert_eq!(server.count("POST", PLAN), 2);
    assert_eq!(server.count("POST", CREATE), 0);
}

#[test]
fn an_explicit_zero_split_seed_requires_a_wire_value_before_submission() {
    let grid = "sweep: [{seed: 1, split.seed: 7}, {seed: 2, split.seed: 0}]";
    for (split, exit) in [(json!({}), 2), (json!({"seed":0}), 0)] {
        let server = MockServer::start(move |r| {
            if matches!(r.path(), PLAN | CREATE) && r.json()["recipe"]["seed"] == 2 {
                return Reply::json(
                    200,
                    json!({
                        "id":"run_2", "status":"queued", "dataset_version":3,
                        "resolved_config":{"seed":2,"split":split,"lr":0.0002}
                    }),
                );
            }
            reply(r)
        });
        let result = train(&server, grid, &[], exit);
        assert_eq!(server.count("POST", PLAN), 2);
        if exit == 0 {
            assert_eq!(server.count("POST", CREATE), 2);
            assert_eq!(result["data"]["runs"][1]["split_seed"], 0);
        } else {
            assert_eq!(server.count("POST", CREATE), 0);
            assert!(result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("split seed"));
        }
    }
}

#[test]
fn retry_pins_the_sole_project_before_a_second_project_appears() {
    let second_project = AtomicBool::new(false);
    let server = MockServer::start(move |r| {
        if r.path() == "/v1/projects" {
            let mut projects = vec![json!({"id":"prj_a","name":"research"})];
            if second_project.load(Ordering::SeqCst) && r.query().is_empty() {
                projects.push(json!({"id":"prj_b","name":"production"}));
            }
            return Reply::json(200, json!({"projects":projects}));
        }
        if r.path() == CREATE
            && r.json()["recipe"]["seed"] == 2
            && !second_project.swap(true, Ordering::SeqCst)
        {
            return Reply::problem(422, "validation_error", "Could not start run");
        }
        reply(r)
    });
    let failure = train(&server, SEEDS, &[], 5);
    let error = &failure["error"];
    assert_eq!(error["details"]["project"], "research");
    assert!(error["hint"]
        .as_str()
        .unwrap()
        .contains("--project research"));
    let key = error["details"]["retry_key"].as_str().unwrap();
    let ambiguous = train(&server, SEEDS, &["--idempotency-key", key], 2);
    assert!(ambiguous["error"]["message"]
        .as_str()
        .unwrap()
        .contains("--project"));
    assert_eq!(server.count("POST", PLAN), 3);
    assert_eq!(server.count("POST", CREATE), 2);
    let retry = train(
        &server,
        SEEDS,
        &["--project", "research", "--idempotency-key", key],
        0,
    );
    assert_eq!(retry["data"]["project"], "research");
    let requests = server.requests();
    for req in requests
        .iter()
        .filter(|r| matches!(r.path(), PLAN | CREATE))
    {
        assert_eq!(req.json()["project"], "research");
    }
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    assert_eq!(creates.len(), 5);
    for i in 0..2 {
        assert_eq!(creates[i].body, creates[i + 2].body);
        assert_eq!(
            creates[i].header("idempotency-key"),
            creates[i + 2].header("idempotency-key")
        );
    }
}

#[test]
fn retry_preserves_the_pinned_project_when_lookup_is_unavailable() {
    for status in [404, 501] {
        let interrupted = AtomicBool::new(false);
        let server = MockServer::start(move |r| match r.path() {
            "/v1/projects" if interrupted.load(Ordering::SeqCst) => {
                Reply::problem(status, "unavailable", "No project lookup")
            }
            "/v1/projects" => {
                Reply::json(200, json!({"projects":[{"id":"prj_a","name":"research"}]}))
            }
            PLAN if r.json()["project"] != "research" => {
                Reply::problem(422, "validation_error", "Unknown project")
            }
            CREATE
                if r.json()["recipe"]["seed"] == 2 && !interrupted.swap(true, Ordering::SeqCst) =>
            {
                Reply::problem(422, "validation_error", "Interrupted")
            }
            _ => reply(r),
        });
        let failed = train(&server, SEEDS, &[], 5);
        let details = &failed["error"]["details"];
        let key = details["retry_key"].as_str().unwrap();
        let project = details["project"].as_str().unwrap();
        assert_eq!(project, "research");
        let invalid = train(
            &server,
            SEEDS,
            &["--project", "missing", "--idempotency-key", key],
            5,
        );
        assert!(invalid["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Unknown project"));
        assert_eq!(server.count("POST", CREATE), 2);
        let result = train(
            &server,
            SEEDS,
            &["--project", project, "--idempotency-key", key],
            0,
        );
        assert_eq!(result["data"]["project"], project);
        let requests = server.requests();
        let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
        assert_eq!(creates.len(), 5);
        for i in 0..2 {
            assert_eq!(creates[i].body, creates[i + 2].body);
            assert_eq!(
                creates[i].header("idempotency-key"),
                creates[i + 2].header("idempotency-key")
            );
        }
    }
}

#[test]
fn retry_can_keep_the_project_omitted_when_lookup_recovers() {
    let recovered = AtomicBool::new(false);
    let server = MockServer::start(move |r| {
        if r.path() == "/v1/projects" {
            if !recovered.load(Ordering::SeqCst) {
                return Reply::problem(403, "forbidden", "Cannot read projects");
            }
            return Reply::json(200, json!({"projects":[{"id":"prj_a","name":"research"}]}));
        }
        if r.path() == CREATE
            && r.json()["recipe"]["seed"] == 2
            && !recovered.swap(true, Ordering::SeqCst)
        {
            return Reply::problem(422, "validation_error", "Could not start run");
        }
        reply(r)
    });
    let error = train(&server, SEEDS, &[], 5);
    let hint = error["error"]["hint"].as_str().unwrap();
    assert!(hint.contains("--omit-project"), "{hint}");
    let key = error["error"]["details"]["retry_key"].as_str().unwrap();
    let result = train(
        &server,
        SEEDS,
        &["--idempotency-key", key, "--omit-project"],
        0,
    );
    assert!(result["data"].get("project").is_none());
    assert_eq!(server.count("GET", "/v1/projects"), 1);
    let requests = server.requests();
    for r in requests
        .iter()
        .filter(|r| matches!(r.path(), PLAN | CREATE))
    {
        assert!(r.json().get("project").is_none());
    }
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    assert_eq!(creates.len(), 5);
    for i in 0..2 {
        assert_eq!(creates[i].body, creates[i + 2].body);
        assert_eq!(
            creates[i].header("idempotency-key"),
            creates[i + 2].header("idempotency-key")
        );
    }
    let fresh = train(&server, SEEDS, &["--plan"], 0);
    assert_eq!(fresh["data"]["project"], "research");
}

#[test]
fn an_empty_workspace_pins_the_default_only_after_successful_preflight() {
    let initialized = AtomicBool::new(false);
    let server = MockServer::start(move |r| {
        let project = json!({"id":"prj_default","name":"default-project"});
        match (r.method.as_str(), r.path()) {
            ("GET", "/v1/projects") => {
                let projects = if initialized.load(Ordering::SeqCst) {
                    vec![project]
                } else {
                    vec![]
                };
                Reply::json(200, json!({"projects":projects}))
            }
            ("POST", "/v1/projects") => {
                initialized.store(true, Ordering::SeqCst);
                Reply::json(201, project)
            }
            _ => reply(r),
        }
    });
    let plan = train(&server, SEEDS, &["--plan"], 0);
    assert_eq!(plan["data"]["project"], "default-project");
    train(&server, "sweep: {split.seed: [8]}", &[], 2);
    train(&server, SEEDS, &["--idempotency-key", "bad key"], 2);
    assert_eq!(server.count("POST", "/v1/projects"), 0);
    assert_eq!(server.count("POST", CREATE), 0);

    for _ in 0..2 {
        let result = train(&server, SEEDS, &["--idempotency-key", "same"], 0);
        assert_eq!(result["data"]["project"], "default-project");
    }
    assert_eq!(server.count("POST", "/v1/projects"), 1);
    assert_eq!(
        server.last("POST", "/v1/projects").unwrap().json()["name"],
        "default-project"
    );
    let requests = server.requests();
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    assert_eq!(creates.len(), 6);
    for i in 0..3 {
        assert_eq!(creates[i].json()["project"], "default-project");
        assert_eq!(creates[i].body, creates[i + 3].body);
    }
}

#[test]
fn retry_with_the_generated_key_replays_identical_requests_after_partial_submission() {
    let lose_response = AtomicBool::new(true);
    let fail = AtomicBool::new(true);
    let server = MockServer::start(move |r| {
        if r.path() == CREATE && lose_response.swap(false, Ordering::SeqCst) {
            return Reply::Drop;
        }
        if r.path() == CREATE
            && r.json()["recipe"]["seed"] == 2
            && fail.swap(false, Ordering::SeqCst)
        {
            return Reply::problem(422, "validation_error", "Could not start run");
        }
        reply(r)
    });
    let error = train(&server, SEEDS, &[], 5);
    let details = &error["error"]["details"];
    let key = details["retry_key"].as_str().unwrap();
    assert_eq!(details["runs"][0]["run_id"], "run_1");
    assert!(details["runs"][1]["run_id"].is_null());
    let result = train(&server, SEEDS, &["--idempotency-key", key], 0);
    assert_eq!(result["data"]["runs"][2]["run_id"], "run_3");
    let requests = server.requests();
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    // Trial 1 is retried by the SDK, trial 2 fails, then the CLI replays both.
    assert_eq!(creates.len(), 6);
    for (original, retry) in [(0, 1), (0, 3), (2, 4)] {
        let header = creates[original].header("idempotency-key").unwrap();
        assert_eq!(creates[retry].header("idempotency-key"), Some(header));
        assert_eq!(creates[retry].body, creates[original].body);
    }
}

#[test]
fn retry_groups_metrics_by_the_rates_saved_with_each_run_after_recalibration() {
    for grid in ["sweep: {seed: [1, 2, 3], lr: [auto]}", SEEDS] {
        let recalibrated = AtomicBool::new(false);
        let server = MockServer::start(move |r| {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap_or_default();
            let config = |lr: f64| json!({"lr":lr, "seed":seed, "split":{"seed":7}});
            match r.path() {
                PLAN => {
                    let lr = if recalibrated.load(Ordering::SeqCst) {
                        0.0002
                    } else {
                        0.0001
                    };
                    Reply::json(
                        200,
                        json!({"dataset_version":3, "resolved_config":config(lr)}),
                    )
                }
                CREATE if seed == 2 && !recalibrated.swap(true, Ordering::SeqCst) => {
                    Reply::problem(422, "validation_error", "Could not start run")
                }
                // Only the first run already exists when the client retries.
                CREATE => Reply::json(
                    202,
                    json!({
                        "id":format!("run_{seed}"), "status":"completed",
                        "resolved_config":config(if seed == 1 { 0.0001 } else { 0.0002 }),
                        "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
                    }),
                ),
                _ => reply(r),
            }
        });
        let error = train(&server, grid, &[], 5);
        let key = error["error"]["details"]["retry_key"].as_str().unwrap();
        let result = train(&server, grid, &["--wait", "--idempotency-key", key], 0);
        let metrics = result["data"]["metrics"].as_array().unwrap();
        assert_eq!(metrics.len(), 2, "{metrics:?}");
        assert_eq!(metrics[0]["parameters"], json!({"lr":0.0001}));
        assert_eq!(metrics[0]["run_ids"], json!(["run_1"]));
        assert_eq!(metrics[0]["mean"], 1.0);
        assert_eq!(metrics[1]["parameters"], json!({"lr":0.0002}));
        assert_eq!(metrics[1]["run_ids"], json!(["run_2", "run_3"]));
        assert_eq!(metrics[1]["mean"], 2.5);
    }
}

#[test]
fn count_accepts_a_local_dataset_before_upload_but_plan_requires_a_workspace_dataset() {
    let server = MockServer::start(reply);
    let input = tempfile::Builder::new()
        .suffix(".jsonl")
        .tempfile()
        .unwrap();
    let settings = format!("dataset: {}\n{SEEDS}", json!(input.path()));
    let count = train_file(&server, &settings, &["--count"], 0);
    assert_eq!(count["data"]["run_count"], 3);
    train_file(&server, &settings, &["--plan"], 2);
    for (dataset, message) in [
        ("./missing/train.jsonl", "there is no file"),
        ("hf://org/data", "import"),
    ] {
        let err = train(&server, SEEDS, &["--dataset", dataset, "--count"], 2);
        assert!(err["error"]["message"].as_str().unwrap().contains(message));
    }
    assert!(server.requests().is_empty());
}

#[test]
fn plan_records_a_dataset_supplied_only_by_flag() {
    let server = MockServer::start(reply);
    let result = train_file(&server, SEEDS, &["--dataset", "demo", "--plan"], 0);
    assert_eq!(result["data"]["dataset"], "demo");
    assert_eq!(
        result["data"]["dataset_snapshot"],
        json!({"id":"ds_demo","version":3})
    );
    assert_eq!(server.count("POST", CREATE), 0);
}

fn artifact_plan(r: &Recorded, id: &str) -> Reply {
    Reply::json(
        200,
        json!({
            "dataset_version":3, "resolved_config":{
                "seed":r.json()["recipe"]["seed"], "split":{"seed":7}, "base_artifact":{"id":id}
            }
        }),
    )
}

#[test]
fn keyed_plans_use_the_same_pinned_starting_artifact_as_creates() {
    let server = MockServer::start(|r| match r.path() {
        PLAN => artifact_plan(r, "base@1"),
        _ => reply(r),
    });
    let result = train(
        &server,
        &format!("model: base@latest\n{SEEDS}"),
        &["--idempotency-key", "study"],
        0,
    );
    assert_eq!(result["data"]["model"], "base@1");
    let requests = server.requests();
    let plans: Vec<_> = requests.iter().filter(|r| r.path() == PLAN).collect();
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    assert_eq!((plans.len(), creates.len()), (4, 3));
    assert_eq!(plans[0].json()["recipe"]["model"], "base@latest");
    assert!(!plans[0]
        .header("idempotency-key")
        .is_some_and(|key| key.starts_with("sweep-")));
    for (plan, create) in plans[1..].iter().zip(creates) {
        assert_eq!(plan.json()["recipe"]["model"], "base@1");
        assert_eq!(plan.body, create.body);
        assert_eq!(
            plan.header("idempotency-key"),
            create.header("idempotency-key")
        );
        assert!(plan
            .header("idempotency-key")
            .unwrap()
            .starts_with("sweep-"));
    }
}

#[test]
fn retry_pins_the_original_dataset_and_model_if_both_advance() {
    const MODEL: &str = "base@2026-12-01-1";
    const LATEST: &str = "/v1/artifacts/base%40latest";
    let moved = AtomicBool::new(false);
    let server = MockServer::start(move |r| {
        let advanced = moved.load(Ordering::SeqCst);
        match r.path() {
            "/v1/datasets/demo" if advanced => Reply::json(
                200,
                json!({
                    "id":"ds_demo", "name":"demo", "version":4, "ready_version":4
                }),
            ),
            LATEST => Reply::problem(403, "forbidden", "Missing artifacts:read"),
            PLAN => {
                let id = if advanced && r.json()["recipe"]["model"] == "base@latest" {
                    "base@2026-12-01-2"
                } else {
                    MODEL
                };
                artifact_plan(r, id)
            }
            CREATE if !advanced && r.json()["recipe"]["seed"] == 2 => {
                moved.store(true, Ordering::SeqCst);
                Reply::problem(422, "validation_error", "Could not start run")
            }
            _ => reply(r),
        }
    });
    // The original dataset came from a flag. Reusing the flag would clear the
    // snapshot, while simply dropping it would revert to the other dataset.
    let result = train_file(
        &server,
        &format!("dataset: other\nmodel: base@latest\n{SEEDS}"),
        &["--dataset", "demo"],
        5,
    );
    let error = &result["error"];
    let details = &error["details"];
    let snapshot = &details["dataset_snapshot"];
    assert_eq!(details["dataset"], "demo");
    assert_eq!(snapshot, &json!({"id":"ds_demo","version":3}));
    assert_eq!(details["model"], MODEL);
    let hint = error["hint"].as_str().unwrap();
    let dataset = format!("dataset: {}", details["dataset"]);
    let dataset_pin = format!("dataset_snapshot: {snapshot}");
    let model_pin = format!("model: {}", details["model"]);
    assert!(
        hint.contains(&dataset) && hint.contains(&dataset_pin) && hint.contains(&model_pin),
        "{hint}"
    );

    let key = details["retry_key"].as_str().unwrap();
    let pinned = format!("{dataset}\n{dataset_pin}\n{model_pin}\n{SEEDS}");
    let retry = train_file(&server, &pinned, &["--idempotency-key", key], 0);
    assert_eq!(retry["data"]["dataset"], "demo");
    assert_eq!(server.count("GET", "/v1/datasets/demo"), 1);
    assert_eq!(server.count("GET", LATEST), 0);
    let requests = server.requests();
    let creates: Vec<_> = requests.iter().filter(|r| r.path() == CREATE).collect();
    assert_eq!(creates.len(), 5);
    for (index, req) in requests.iter().filter(|r| r.method == "POST").enumerate() {
        assert_eq!(req.json()["dataset"], "demo");
        assert_eq!(&req.json()["dataset_snapshot"], snapshot);
        let expected = if index == 0 { "base@latest" } else { MODEL };
        assert_eq!(req.json()["recipe"]["model"], expected);
    }
    for i in 0..2 {
        assert_eq!(creates[i].body, creates[i + 2].body);
        assert_eq!(
            creates[i].header("idempotency-key"),
            creates[i + 2].header("idempotency-key")
        );
    }
}

#[test]
fn missing_invalid_or_changed_starting_artifacts_stop_before_submission() {
    for (trial, base) in [
        (1, Value::Null),
        (1, json!({})),
        (1, json!({"id":"base@latest"})),
        (1, json!({"id":"base@"})),
        (1, json!({"id":"base@1@2"})),
        (1, json!({"id":"other@1"})),
        (2, Value::Null),
        (2, json!({"id":"base@2"})),
    ] {
        let server = MockServer::start(move |r| {
            if r.path() != PLAN {
                return reply(r);
            }
            let seed = r.json()["recipe"]["seed"].as_u64().unwrap() as usize;
            let artifact = if seed == trial {
                base.clone()
            } else {
                json!({"id":"base@1"})
            };
            Reply::json(
                200,
                json!({
                    "dataset_version":3, "resolved_config":{"seed":seed, "base_artifact":artifact}
                }),
            )
        });
        let result = train(&server, &format!("model: base@latest\n{SEEDS}"), &[], 2);
        assert_eq!(server.count("POST", PLAN), trial);
        assert_eq!(server.count("POST", CREATE), 0);
        assert!(result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("starting artifact"));
    }
}

fn polling_server(statuses: &'static [&'static str]) -> MockServer {
    MockServer::start(move |r| {
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: usize = id.parse().unwrap();
        Reply::json(
            200,
            json!({
                "id": format!("run_{seed}"), "status": statuses[seed - 1],
                "eval_report": {"metric_name": "eval_loss", "eval_loss": seed}
            }),
        )
    })
}

#[test]
fn polling_distinguishes_an_omitted_metric_from_a_null_or_changed_metric() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            let mut report = json!({"metric_name":"eval_loss","eval_loss":0.4});
            if !matches!(seed, 6 | 7 | 9) {
                report["selected_step"] = json!(1);
            }
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"), "status":"running",
                    "resolved_config":{"seed":seed,"lr":0.0002,"split":{"seed":7}},
                    "eval_report":report
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/") else {
            return reply(r);
        };
        let report = match id {
            "run_1" => json!({"metric_name":"eval_loss"}),
            "run_2" => json!({"metric_name":"eval_loss","eval_loss":null}),
            "run_3" => json!({"metric_name":"preference_accuracy"}),
            "run_4" => json!({"metric_name":"eval_loss","eval_loss":0.0}),
            "run_5" => json!({"metric_name":"eval_loss","selected_step":2}),
            "run_6" => json!({"metric_name":"eval_loss","selected_step":20}),
            "run_7" => json!({"metric_name":"eval_loss","selected_step":0}),
            "run_8" => json!({"metric_name":"eval_loss","selected_step":1}),
            "run_9" => json!({"metric_name":"eval_loss"}),
            _ => return reply(r),
        };
        Reply::json(
            200,
            json!({"id":id,"status":"completed","eval_report":report}),
        )
    });
    let result = train(
        &server,
        "sweep: {seed: [1, 2, 3, 4, 5, 6, 7, 8, 9]}",
        &["--wait"],
        0,
    );
    let runs = &result["data"]["runs"];
    assert_eq!(runs[0]["metric_value"], 0.4);
    assert!(runs[1]["metric_value"].is_null());
    assert_eq!(runs[2]["metric_name"], "preference_accuracy");
    assert!(runs[2]["metric_value"].is_null());
    assert_eq!(runs[3]["metric_value"], 0.0);
    assert!(runs[4]["metric_value"].is_null());
    assert!(runs[5]["metric_value"].is_null());
    assert!(runs[6]["metric_value"].is_null());
    assert_eq!(runs[7]["metric_value"], 0.4);
    assert_eq!(runs[8]["metric_value"], 0.4);
    let metrics = &result["data"]["metrics"];
    assert_eq!(metrics.as_array().unwrap().len(), 1);
    assert_eq!(
        metrics[0]["run_ids"],
        json!(["run_1", "run_4", "run_8", "run_9"])
    );
    assert_eq!(metrics[0]["count"], 4);
    assert!((metrics[0]["mean"].as_f64().unwrap() - 0.3).abs() < 1e-10);
}

#[test]
fn polling_recovers_missing_settings_and_preserves_known_fields() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            let mut run = json!({"id":format!("run_{seed}"), "status":"queued"});
            if seed == 2 {
                run["resolved_config"] = json!({"seed":2,"split":{"seed":7},"lr":0.0002});
            }
            return Reply::json(202, run);
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: i64 = id.parse().unwrap();
        let mut run = json!({
            "id":format!("run_{seed}"), "status":"completed",
            "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
        });
        if seed != 3 {
            // Together these fields match the full configuration for seed 1.
            run["resolved_config"] = json!({"warmup":0.0, "schedule":"linear"});
            if seed == 1 {
                run["resolved_config"] = json!({"seed":1, "split":{"seed":7}, "lr":0.0002, "warmup":0.0, "schedule":"linear"});
            }
        }
        Reply::json(200, run)
    });
    let grid = "sweep: {seed: [1, 2, 3], lr: [auto], warmup: [0], schedule: [linear]}";
    let result = train(&server, grid, &["--wait"], 0);
    let metrics = result["data"]["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(
        metrics[0]["parameters"],
        json!({"lr":0.0002,"warmup":0.0,"schedule":"linear"})
    );
    assert_eq!(metrics[0]["mean"], 1.5);
    assert!((metrics[0]["stddev"].as_f64().unwrap() - 0.5_f64.sqrt()).abs() < 1e-10);
    assert_eq!(result["data"]["runs"][2]["metric_value"], 3.0);
    let warnings = result["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].as_str().unwrap().contains("study-003"));
    for seed in 1..=3 {
        assert_eq!(server.count("GET", &format!("/v1/runs/run_{seed}")), 1);
    }
}

#[test]
fn a_null_seed_in_a_poll_preserves_the_saved_training_seed() {
    let server = MockServer::start(|r| match r.path() {
        PLAN => Reply::json(
            200,
            json!({
                "dataset_version":3, "resolved_config":{"seed":3,"split":{"seed":7}}
            }),
        ),
        CREATE => Reply::json(
            202,
            json!({
                "id":"run_1", "status":"queued",
                "resolved_config":{"seed":5,"split":{"seed":7},"lr":0.0002}
            }),
        ),
        "/v1/runs/run_1" => Reply::json(
            200,
            json!({
                "id":"run_1", "status":"completed",
                "resolved_config":{"seed":null,"split":{"seed":7}}
            }),
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {epochs: [1]}", &["--wait"], 0);
    assert_eq!(result["data"]["runs"][0]["training_seed"], 5);
    assert!(!result["warnings"].to_string().contains("omitted seed"));
}

#[test]
fn placeholder_only_create_waits_for_real_settings_before_pooling() {
    let server = MockServer::start(|r| {
        let empty = json!({"seed":null,"max_seq_len":null});
        if r.path() == CREATE {
            let seed = &r.json()["recipe"]["seed"];
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"),"status":"queued","resolved_config":empty
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: i64 = id.parse().unwrap();
        let config = match seed {
            3 => empty,
            _ => json!({"seed":seed,"lr":0.001,"split":{"seed":7}}),
        };
        Reply::json(
            200,
            json!({
                "id":format!("run_{id}"),"status":"completed","resolved_config":config,
                "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
            }),
        )
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    assert_eq!(result["data"]["metrics"].as_array().unwrap().len(), 1);
    assert_eq!(
        result["data"]["metrics"][0]["run_ids"],
        json!(["run_1", "run_2"])
    );
    assert_eq!(result["data"]["runs"][2]["metric_value"], 3.0);
    assert!(result["warnings"]
        .to_string()
        .contains("study-003: no saved configuration"));
}

#[test]
fn metadata_alone_never_confirms_equivalent_training_settings() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            return Reply::json(202, json!({"id":format!("run_{seed}"), "status":"queued"}));
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: i64 = id.parse().unwrap();
        let mut config = json!({"name":format!("study-{seed}"),"seed":seed});
        if seed >= 2 {
            config["split"] = json!({"seed":7});
        }
        if seed == 3 {
            config["rule_version"] = json!("auto@3");
        }
        Reply::json(
            200,
            json!({
                "id":format!("run_{seed}"), "status":"completed","resolved_config":config,
                "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
            }),
        )
    });
    let result = train(&server, SEEDS, &["--wait", "--idempotency-key", "retry"], 0);
    assert_eq!(result["data"]["metrics"], json!([]));
    for (i, row) in result["data"]["runs"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(row["metric_value"], (i + 1) as f64);
    }
    assert!(result["warnings"].to_string().contains("learning rate"));
}

fn conflicting_poll_server(last_delay: Duration) -> MockServer {
    MockServer::start(move |r| {
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: i64 = id.parse().unwrap();
        let body = json!({
            "id":format!("run_{seed}"),"status":"completed",
            "resolved_config":{"seed":if seed == 1 {9} else {seed},"split":{"seed":7},"lr":0.0002},
            "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
        });
        if seed == 1 {
            return Reply::json(200, body);
        }
        Reply::Stream {
            status: 200,
            headers: vec![("content-type".into(), "application/json".into())],
            chunks: vec![(
                if seed == 5 {
                    last_delay
                } else {
                    Duration::from_millis(100)
                },
                serde_json::to_vec(&body).unwrap(),
            )],
        }
    })
}

#[test]
fn a_bad_poll_drains_in_flight_requests_without_starting_more() {
    let server = conflicting_poll_server(Duration::from_millis(100));
    let result = train(&server, "sweep: {seed: [1,2,3,4,5,6]}", &["--wait"], 1);
    let error = &result["error"];
    assert_eq!(error["code"], "seed_mismatch");
    let details = &error["details"];
    assert_eq!(
        details["metrics"][0]["run_ids"],
        json!(["run_2", "run_3", "run_4", "run_5"])
    );
    assert_eq!(details["metrics"][0]["mean"], 3.5);
    assert_eq!(details["runs"][5]["status"], "queued");
    assert_eq!(server.count("GET", "/v1/runs/run_6"), 0);
}

#[test]
fn revoked_credentials_stop_a_large_sweep_after_the_in_flight_requests() {
    let server = MockServer::start(|r| {
        if r.path().starts_with("/v1/runs/run_") {
            return Reply::problem(401, "unauthorized", "Access revoked");
        }
        reply(r)
    });
    let grid = format!("sweep: {{seed: {}}}", json!((1..=100).collect::<Vec<_>>()));
    let result = train(&server, &grid, &["--wait"], 3);
    assert_eq!(
        result["error"]["details"]["runs"].as_array().unwrap().len(),
        100
    );
    assert_eq!(server.count("POST", CREATE), 100);
    let requests = server.requests();
    let polls: Vec<_> = requests
        .iter()
        .filter(|r| r.path().starts_with("/v1/runs/run_"))
        .collect();
    assert_eq!(polls.len(), 5);
    for seed in 1..=5 {
        assert_eq!(server.count("GET", &format!("/v1/runs/run_{seed}")), 1);
    }
}

#[test]
fn a_slow_sibling_cannot_mask_the_poll_error_at_the_deadline() {
    let server = conflicting_poll_server(Duration::from_secs(3));
    let result = train(
        &server,
        "sweep: {seed: [1,2,3,4,5,6]}",
        &["--wait", "--timeout", "1"],
        1,
    );
    let error = &result["error"];
    assert_eq!(error["code"], "seed_mismatch");
    let details = &error["details"];
    assert_eq!(
        details["metrics"][0]["run_ids"],
        json!(["run_2", "run_3", "run_4"])
    );
    assert_eq!(details["runs"][4]["status"], "queued");
    assert_eq!(details["runs"][5]["status"], "queued");
    assert_eq!(server.count("GET", "/v1/runs/run_5"), 1);
    assert_eq!(server.count("GET", "/v1/runs/run_6"), 0);
}

#[test]
fn polling_reports_the_earliest_failed_trial_in_sweep_order() {
    let server = MockServer::start(|r| match r.path() {
        "/v1/runs/run_1" => Reply::Stream {
            status: 200,
            headers: vec![("content-type".into(), "application/json".into())],
            chunks: vec![(
                Duration::from_millis(100),
                serde_json::to_vec(&json!({
                    "id":"run_1","status":"completed","resolved_config":{"seed":9}
                }))
                .unwrap(),
            )],
        },
        "/v1/runs/run_2" => Reply::problem(
            404,
            "not_found",
            "Run unavailable\n\u{1b}[31mremoved\u{1b}[0m",
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {seed: [1,2]}", &["--wait"], 1);
    assert_eq!(result["error"]["code"], "seed_mismatch");
    assert!(result["error"]["hint"].as_str().unwrap().contains("run_1"));
    let warning = result["error"]["details"]["warnings"][0].as_str().unwrap();
    assert!(warning.contains("study-002"));
    assert!(warning.contains("run_2"));
    assert!(warning.contains("Run unavailable removed"), "{warning}");
    assert!(!warning.contains(['\n', '\u{1b}']));
}

#[test]
fn polling_preserves_a_sibling_seed_mismatch_hint_alongside_a_404() {
    let server = MockServer::start(|r| match r.path() {
        "/v1/runs/run_1" => {
            std::thread::sleep(Duration::from_millis(100));
            Reply::problem(404, "not_found", "Run unavailable")
        }
        "/v1/runs/run_2" => Reply::json(
            200,
            json!({"id":"run_2","status":"completed","resolved_config":{"seed":9}}),
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {seed: [1,2]}", &["--wait"], 4);
    assert_eq!(result["error"]["code"], "not_found");
    let warnings = result["error"]["details"]["warnings"].to_string();
    assert!(warnings.contains("seed_mismatch"), "{warnings}");
    assert!(warnings.contains("differs from the request"));
    assert!(warnings.contains("run_2"));
    assert!(warnings.contains("duplicate paid runs"));
    assert_eq!(server.count("GET", "/v1/runs/run_2"), 1);
}

#[test]
fn sibling_decode_warnings_do_not_include_values_from_the_response() {
    let server = MockServer::start(|r| match r.path() {
        "/v1/runs/run_1" => Reply::problem(404, "not_found", "Unavailable"),
        "/v1/runs/run_2" => Reply::json(
            200,
            json!({
                "id":"run_2","status":"running","resolved_config":{"lr":"private-example-value"}
            }),
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {seed: [1,2]}", &["--wait"], 4);
    let warnings = result["error"]["details"]["warnings"].to_string();
    assert!(warnings.contains("run_2") && warnings.contains("decode_error"));
    assert!(warnings.contains("GET /v1/runs/run_2"));
    assert!(!result.to_string().contains("private-example-value"));
}

#[test]
fn lookup_decode_errors_identify_the_dataset_before_planning() {
    let server = MockServer::start(|r| match r.path() {
        "/v1/datasets/demo" => Reply::json(200, json!({"id":{"bad":"private-example-value"}})),
        _ => reply(r),
    });
    let result = train(&server, SEEDS, &["--plan"], 1);
    assert_eq!(server.count("POST", PLAN), 0);
    let message = result["error"]["message"].as_str().unwrap();
    assert!(message.contains("/v1/datasets/demo") && message.contains("dataset lookup"));
    assert!(!message.contains("study-001") && !message.contains("private-example-value"));
}

#[test]
fn malformed_plan_names_the_endpoint_without_exposing_the_body() {
    let server = MockServer::start(|r| match r.path() {
        PLAN => Reply::json(
            200,
            json!({"resolved_config":{"lr":"private-example-value"}}),
        ),
        _ => reply(r),
    });
    let result = train(&server, SEEDS, &["--plan"], 1);
    assert_eq!(server.count("POST", CREATE), 0);
    assert_eq!(result["error"]["code"], "decode_error");
    assert!(result["error"]["message"]
        .as_str()
        .unwrap()
        .contains("POST /v1/runs/plan"));
    assert!(!result.to_string().contains("private-example-value"));
}

#[test]
fn malformed_create_stops_submission_without_wait_and_keeps_the_retry_key() {
    let server = MockServer::start(|r| match r.path() {
        CREATE if r.json()["recipe"]["seed"] == 2 => Reply::json(
            202,
            json!({"status":"queued","cost_usd":null,"error":"private-example-value"}),
        ),
        _ => reply(r),
    });
    let result = train(&server, SEEDS, &[], 1);
    assert_eq!(server.count("POST", CREATE), 2);
    assert_eq!(result["error"]["code"], "decode_error");
    assert!(result["error"]["message"]
        .as_str()
        .unwrap()
        .contains("POST /v1/runs"));
    let details = &result["error"]["details"];
    assert!(details["retry_key"].as_str().unwrap().starts_with("sweep-"));
    assert_eq!(details["runs"][0]["run_id"], "run_1");
    assert!(details["runs"][1]["run_id"].is_null());
    assert!(!result.to_string().contains("private-example-value"));
}

#[test]
fn terminal_replay_distinguishes_unreported_costs_from_zero() {
    let server = MockServer::start(|r| {
        if r.path() != CREATE {
            return reply(r);
        }
        let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
        let mut run = json!({"id":format!("run_{seed}"),"status":"completed"});
        match seed {
            1 => run["cost_usd"] = Value::Null,
            2 => run["cost_usd"] = json!(0.0),
            _ => {}
        }
        Reply::json(200, run)
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    let runs = &result["data"]["runs"];
    assert_eq!(runs[0].get("cost_usd"), Some(&Value::Null));
    assert_eq!(runs[1]["cost_usd"], 0.0);
    assert_eq!(runs[2].get("cost_usd"), Some(&Value::Null));
}

#[test]
fn cumulative_cost_survives_null_and_stale_observations() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = &r.json()["recipe"]["seed"];
            return Reply::json(
                202,
                json!({"id":format!("run_{seed}"),"status":"running","cost_usd":0.12}),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let cost = match id {
            "1" => Value::Null,
            "2" => json!(0.01),
            "3" => json!(0.0),
            _ => json!(0.2),
        };
        Reply::json(
            200,
            json!({"id":format!("run_{id}"),"status":"completed","cost_usd":cost}),
        )
    });
    let result = train(&server, "sweep: {seed: [1,2,3,4]}", &["--wait"], 0);
    let runs = &result["data"]["runs"];
    assert_eq!(runs[0]["cost_usd"], 0.12);
    assert_eq!(runs[1]["cost_usd"], 0.12);
    assert_eq!(runs[2]["cost_usd"], 0.12);
    assert_eq!(runs[3]["cost_usd"], 0.2);
}

#[test]
fn interim_nulls_preserve_nested_recipe_settings_and_terminal_nulls_clear_them() {
    let first = AtomicBool::new(true);
    let server = MockServer::start(move |r| {
        if r.path() == CREATE {
            let seed = &r.json()["recipe"]["seed"];
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"), "status":"queued",
                    "resolved_config":{"seed":seed,"lr":0.001,"split":{"seed":7},
                        "recipe_params":{"loss":{"beta":0.1}}}
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let interim = id == "1" && first.swap(false, Ordering::SeqCst);
        let mut run = json!({
            "id":format!("run_{id}"),"status":if interim {"running"} else {"completed"},
            "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
        });
        if interim || id == "3" {
            run["resolved_config"] = json!({"recipe_params":{"loss":{"beta":null}}});
        }
        Reply::json(200, run)
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    let groups = &result["data"]["metrics"];
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_2"]));
    assert_eq!(groups[1]["run_ids"], json!(["run_3"]));
}

fn pinned_eval(name: &str, dataset: &str, limit: Option<u64>) -> Value {
    json!({"name":name, "dataset":dataset,"dataset_version":2, "limit":limit,
        "rubric":[{"name":"quality","kind":"validator","validator":"exact_match"}]})
}

#[test]
fn named_evals_claim_their_slots_before_unnamed_evals_on_the_same_dataset() {
    let result = poll_settings(
        json!({"checkpoint_evals":[
            pinned_eval("a","d",Some(10)), pinned_eval("b","d",Some(20))
        ]}),
        vec![
            json!({}),
            json!({"checkpoint_evals":[{"name":"a"},{"dataset":"d"}]}),
            json!({"checkpoint_evals":[{"dataset":"d","name":null},{"name":"b"}]}),
            json!({"checkpoint_evals":[{"dataset":"d"},{"dataset":"d"}]}),
        ],
    );
    let groups = &result["data"]["metrics"];
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_2", "run_3"]));
    assert_eq!(groups.as_array().unwrap().len(), 1);
    assert_eq!(result["data"]["runs"][3]["metric_value"], 4.0);
    assert!(result["warnings"].to_string().contains("study-004"));
}

#[test]
fn only_unidentified_evaluations_and_rubrics_exclude_runs() {
    let result = poll_settings(
        json!({}),
        vec![
            json!({}),
            json!({"checkpoint_evals":[null]}),
            json!({"checkpoint_evals":[{"name":"quality","rubric":[{"kind":"regex"}]}]}),
            json!({"loggers":[{"project":"demo"}]}),
            json!({"loggers":[null]}),
        ],
    );
    let groups = &result["data"]["metrics"];
    assert_eq!(groups.as_array().unwrap().len(), 1);
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_4", "run_5"]));
    assert_eq!(result["warnings"].as_array().unwrap().len(), 2);
}

#[test]
fn incomplete_pinned_settings_never_group_runs_using_sdk_defaults() {
    let mut updates = vec![json!({"checkpoint_evals":[pinned_eval("a", "d", None)]})];
    for key in ["name", "dataset", "dataset_version", "rubric", "limit"] {
        let mut eval = pinned_eval("a", "d", None);
        eval.as_object_mut().unwrap().remove(key);
        updates.push(json!({"checkpoint_evals":[eval]}));
    }
    for rubric in [
        json!([]),
        json!([null]),
        json!([{"name":"r","kind":"regex"}]),
        json!([{"name":"v","kind":"validator"}]),
        json!([{"name":"j","kind":"judge"}]),
    ] {
        let mut eval = pinned_eval("a", "d", None);
        eval["rubric"] = rubric;
        updates.push(json!({"checkpoint_evals":[eval]}));
    }
    let count = updates.len();
    let result = poll_settings(json!({}), updates);
    let groups = &result["data"]["metrics"];
    assert_eq!(groups.as_array().unwrap().len(), 1);
    assert_eq!(groups[0]["run_ids"], json!(["run_1"]));
    assert_eq!(result["warnings"].as_array().unwrap().len(), count - 1);
    for (i, run) in result["data"]["runs"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(run["metric_value"], (i + 1) as f64);
    }
}

#[test]
fn partial_beta_pairs_keep_omitted_slots_and_use_new_numbers() {
    let result = poll_settings(
        json!({"optimizer":{"betas":[0.9,0.95]}}),
        vec![
            json!({}),
            json!({"optimizer":{"betas":[null]}}),
            json!({"optimizer":{"betas":[0.9]}}),
            json!({"optimizer":{"betas":[0.8]}}),
            json!({"optimizer":{"betas":[0.8,0.95]}}),
        ],
    );
    let groups = &result["data"]["metrics"];
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_2", "run_3"]));
    assert_eq!(groups[1]["run_ids"], json!(["run_4", "run_5"]));
}

// Each seed starts with the same settings, then receives one final update.
fn poll_settings(saved: Value, updates: Vec<Value>) -> Value {
    let seeds: Vec<_> = (1..=updates.len()).collect();
    let server = MockServer::start(move |r| {
        if r.path() == CREATE {
            let seed = &r.json()["recipe"]["seed"];
            let mut config = saved.clone();
            config["seed"] = seed.clone();
            config["lr"] = json!(0.001);
            config["split"] = json!({"seed":7});
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"),"status":"queued","resolved_config":config
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: usize = id.parse().unwrap();
        Reply::json(
            200,
            json!({
                "id":format!("run_{id}"),"status":"completed","resolved_config":updates[seed-1],
                "eval_report":{"metric_name":"eval_loss","eval_loss":seed}
            }),
        )
    });
    train(
        &server,
        &format!("sweep: {{seed: {seeds:?}}}"),
        &["--wait"],
        0,
    )
}

#[test]
fn checkpoint_evals_follow_names_across_reorders_and_null_slots() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            let a = pinned_eval("a", "d", Some(10));
            let b = pinned_eval("b", "d", None);
            let evals = if seed == 2 {
                json!([b, a])
            } else {
                json!([a, b])
            };
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"), "status":"queued",
                    "resolved_config":{"seed":seed,"lr":0.001,"split":{"seed":7},"checkpoint_evals":evals}
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let mut run = json!({"id":format!("run_{id}"),"status":"completed",
            "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}});
        let a = json!({"name":"a","dataset":"d"});
        let b = json!({"name":"b","dataset":"d"});
        run["resolved_config"] = match id {
            "1" => json!({"checkpoint_evals":[b,a]}),
            "3" => json!({"checkpoint_evals":[{"name":"a","limit":null}, null]}),
            "4" => json!({"checkpoint_evals":[{"name":"a","limit":null}, b]}),
            "5" => json!({"checkpoint_evals":[pinned_eval("new","d",None), b]}),
            "6" => json!({"checkpoint_evals":[pinned_eval("new","d",Some(10)), b]}),
            // The old first item moved. Its old slot must not use it again.
            "8" => json!({"checkpoint_evals":[null, a]}),
            // A new list with an unknown entry cannot be reconstructed.
            "9" => json!({"checkpoint_evals":[a, null, b]}),
            _ => json!({}),
        };
        Reply::json(200, run)
    });
    let result = train(
        &server,
        "sweep: {seed: [1,2,3,4,5,6,7,8,9]}",
        &["--wait"],
        0,
    );
    let groups = &result["data"]["metrics"];
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_2", "run_8"]));
    assert_eq!(groups[1]["run_ids"], json!(["run_3", "run_4"]));
    assert_eq!(groups[2]["run_ids"], json!(["run_5"]));
    assert_eq!(groups[3]["run_ids"], json!(["run_6"]));
    assert_eq!(groups[4]["run_ids"], json!(["run_7"]));
    assert_eq!(groups.as_array().unwrap().len(), 5);
    assert_eq!(result["data"]["runs"][8]["metric_value"], 1.0);
    assert!(result["warnings"].to_string().contains("study-009"));
}

#[test]
fn incomplete_poll_keeps_pinned_evaluations_available_for_later_named_updates() {
    let names = json!([{"name":"a"},{"name":"b"}]);
    let rules = json!([{"name":"a","rubric":[{"name":"quality"}]},{"name":"b"}]);
    let mixed = json!([{"name":"a","limit":20},null,null]);
    let hidden = json!([{"name":"b"},null,null]);
    let clear = json!([{"name":"a","limit":null},{"name":"b"}]);
    // Each sequence ends with the terminal poll. Value::Null means the
    // response omits checkpoint_evals entirely.
    let updates = [
        vec![Value::Null],
        vec![json!([null]), names.clone()],
        vec![json!([null]), Value::Null],
        vec![
            json!([{"name":"a","rubric":[null,null]},null]),
            rules.clone(),
        ],
        vec![mixed.clone(), names],
        vec![
            json!([{"name":"a","rubric":[{"name":"other"},null]},null]),
            rules,
        ],
        vec![mixed, Value::Null],
        vec![hidden.clone(), clear.clone(), Value::Null],
        vec![hidden, clear],
    ];
    let result = poll_evaluations(updates);
    let metrics = &result["data"]["metrics"];
    assert_eq!(
        metrics[0]["run_ids"],
        json!(["run_1", "run_2", "run_3", "run_4", "run_6", "run_8"])
    );
    assert_eq!(metrics[1]["run_ids"], json!(["run_5"]));
    assert_eq!(metrics[2]["run_ids"], json!(["run_9"]));
    assert_eq!(metrics.as_array().unwrap().len(), 3);
    assert_eq!(result["warnings"].as_array().unwrap().len(), 1);
    assert!(result["warnings"].to_string().contains("study-007"));
    assert_eq!(result["data"]["runs"][6]["metric_value"], 7.0);
}

#[test]
fn evaluation_updates_survive_an_incomplete_rubric_and_a_hidden_evaluation() {
    let partial = json!([{"name":"a","limit":20,"rubric":[{"name":"quality"},null]},null]);
    let hidden = json!([{"name":"b"},null,null]);
    let restored = json!([{"name":"a","rubric":[{"name":"quality"}]},{"name":"b"}]);
    let result = poll_evaluations([
        vec![Value::Null],
        vec![json!([{"name":"a","limit":20},{"name":"b"}])],
        vec![partial.clone(), hidden.clone(), restored.clone()],
        // A name alone cannot tell us whether the missing rule was removed.
        vec![partial, hidden.clone(), json!([{"name":"a"},{"name":"b"}])],
        vec![json!([{"name":"a","dataset_version":3,
            "rubric":[{"name":"quality","validator":"json"}]},null])],
        vec![
            json!([{"name":"a","dataset_version":3,
                "rubric":[{"name":"quality","validator":"json"},null]},null]),
            hidden.clone(),
            restored.clone(),
        ],
        // A replacement rule with no unidentified slots retires the old name.
        vec![
            json!([{"name":"a","rubric":[{"name":"new"}]},null]),
            hidden,
            restored,
        ],
    ]);
    let metrics = &result["data"]["metrics"];
    assert_eq!(metrics[0]["run_ids"], json!(["run_1"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_2", "run_3"]));
    assert_eq!(metrics[1]["mean"], 2.5);
    assert_eq!(metrics[2]["run_ids"], json!(["run_5", "run_6"]));
    assert_eq!(metrics.as_array().unwrap().len(), 3);
    assert_eq!(result["warnings"].as_array().unwrap().len(), 2);
    assert!(result["warnings"].to_string().contains("study-004"));
    assert!(result["warnings"].to_string().contains("study-007"));
    assert_eq!(result["data"]["runs"][3]["metric_value"], 4.0);
}

#[test]
fn progress_placeholders_do_not_pin_limits_or_discard_saved_lists_and_rules() {
    let new = json!([pinned_eval("new", "d", None)]);
    let changed = json!([{"name":"a","rubric":[{"name":"quality","kind":"judge"},null]},null]);
    let names = json!([{"name":"a","rubric":[{"name":"quality"}]},{"name":"b"}]);
    let result = poll_evaluations([
        vec![Value::Null],
        vec![json!([]), Value::Null],
        vec![json!([{"name":"a","rubric":[]},null]), Value::Null],
        vec![new.clone(), Value::Null],
        vec![new.clone(), new.clone()],
        vec![new],
        vec![changed.clone(), names.clone()],
        vec![changed.clone(), json!([{"name":"b"},null,null]), names],
        vec![changed, Value::Null],
        vec![json!([])],
    ]);
    let metrics = &result["data"]["metrics"];
    assert_eq!(
        metrics[0]["run_ids"],
        json!(["run_1", "run_2", "run_3", "run_7", "run_8"])
    );
    assert_eq!(metrics[1]["run_ids"], json!(["run_5", "run_6"]));
    assert_eq!(metrics[2]["run_ids"], json!(["run_10"]));
    assert_eq!(metrics.as_array().unwrap().len(), 3);
    assert_eq!(result["warnings"].as_array().unwrap().len(), 2);
    for name in ["study-004", "study-009"] {
        assert!(result["warnings"].to_string().contains(name));
    }
}

#[test]
fn a_progress_rubric_of_placeholders_preserves_a_hidden_evaluation() {
    let hidden = json!([{"name":"b"},null,null]);
    let empty = json!([{"name":"a","rubric":[]},{"name":"b"}]);
    let nulls = json!([{"name":"a","rubric":[null,null]},{"name":"b"}]);
    let named = json!([{"name":"a","rubric":[{"name":"quality"}]},{"name":"b"}]);
    let result = poll_evaluations([
        vec![Value::Null],
        vec![hidden.clone(), empty.clone(), named.clone()],
        vec![hidden.clone(), nulls.clone(), named],
        vec![hidden.clone(), empty.clone(), Value::Null],
        vec![hidden.clone(), nulls.clone(), Value::Null],
        // A terminal list or a concrete rule is evidence of a changed shape.
        vec![hidden.clone(), empty],
        vec![hidden.clone(), nulls],
        vec![
            hidden,
            json!([{"name":"a","rubric":[{"name":"quality"},null]},{"name":"b"}]),
            Value::Null,
        ],
    ]);
    assert_eq!(
        result["data"]["metrics"][0]["run_ids"],
        json!(["run_1", "run_2", "run_3", "run_4", "run_5"])
    );
    assert_eq!(result["warnings"].as_array().unwrap().len(), 3);
    for name in ["study-006", "study-007", "study-008"] {
        assert!(result["warnings"].to_string().contains(name));
    }
}

#[test]
fn a_nonterminal_replay_cannot_confirm_a_null_evaluation_limit() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_u64().unwrap();
            let mut run = json!({
                "id":format!("run_{seed}"),"status":"running",
                "resolved_config":{"seed":seed,"lr":0.001,"split":{"seed":7},
                    "checkpoint_evals":[pinned_eval("a","d",(seed == 5).then_some(50))]}
            });
            if seed == 4 {
                run["status"] = json!("completed");
                run["eval_report"] = json!({"metric_name":"eval_loss","eval_loss":seed});
            }
            let reply = Reply::json(202, run);
            return if seed == 1 {
                reply
            } else {
                reply.with_header("Idempotent-Replayed", "true")
            };
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let mut run = json!({"id":format!("run_{id}"),"status":"completed",
            "eval_report":{"metric_name":"eval_loss","eval_loss":id.parse::<u64>().unwrap()}});
        if id == "3" {
            run["resolved_config"] = json!({"checkpoint_evals":[{"name":"a","limit":null}]});
        }
        Reply::json(200, run)
    });
    let grid = "sweep: {seed: [1,2,3,4,5]}";
    let submitted = train(&server, grid, &[], 0);
    assert!(submitted["warnings"].is_null(), "{}", submitted["warnings"]);
    let result = train(&server, grid, &["--wait"], 0);
    let metrics = &result["data"]["metrics"];
    assert_eq!(metrics[0]["run_ids"], json!(["run_1", "run_3", "run_4"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_5"]));
    assert_eq!(result["warnings"].as_array().unwrap().len(), 1);
    assert!(result["warnings"].to_string().contains("study-002"));
    assert_eq!(result["data"]["runs"][1]["metric_value"], 2.0);
}

#[test]
fn partial_rule_replacements_keep_their_own_fields_until_confirmed() {
    let update = |rule: Value| json!([{"name":"a","rubric":[rule]},{"name":"b"}]);
    let partial = update(json!({"name":"quality","kind":"regex","flags":"i"}));
    let sensitive = update(json!({"name":"quality","kind":"regex","pattern":"yes"}));
    let insensitive = update(json!({"name":"quality","kind":"regex","pattern":"yes","flags":"i"}));
    let result = poll_evaluations([
        vec![sensitive.clone()],
        vec![insensitive],
        vec![partial.clone(), sensitive.clone()],
        vec![
            partial.clone(),
            json!([{"name":"b"},null,null]),
            sensitive.clone(),
        ],
        vec![
            partial.clone(),
            update(json!({"name":"quality","pattern":"yes"})),
        ],
        vec![partial.clone(), Value::Null],
        vec![Value::Null],
        vec![partial.clone(), update(json!({"name":"quality"}))],
        vec![
            partial.clone(),
            update(json!({"name":"quality","kind":"regex","pattern":"yes","flags":"m"})),
        ],
        vec![
            partial.clone(),
            update(json!({"name":"quality"})),
            sensitive.clone(),
        ],
        vec![
            partial.clone(),
            update(json!({"name":"quality","weight":2})),
            sensitive,
        ],
        vec![update(
            json!({"name":"quality","kind":"regex","pattern":"yes","flags":"i","weight":2}),
        )],
        vec![
            partial,
            update(json!({"name":"quality","kind":null,"pattern":null})),
            Value::Null,
        ],
    ]);
    let metrics = &result["data"]["metrics"];
    assert_eq!(metrics[0]["run_ids"], json!(["run_1"]));
    assert_eq!(
        metrics[1]["run_ids"],
        json!(["run_2", "run_3", "run_4", "run_5", "run_10"])
    );
    assert_eq!(metrics[2]["run_ids"], json!(["run_7", "run_8"]));
    assert_eq!(metrics[3]["run_ids"], json!(["run_9"]));
    assert_eq!(metrics[4]["run_ids"], json!(["run_11", "run_12"]));
    assert_eq!(metrics.as_array().unwrap().len(), 5);
    assert_eq!(result["warnings"].as_array().unwrap().len(), 2);
    assert!(result["warnings"].to_string().contains("study-006"));
    assert!(result["warnings"].to_string().contains("study-013"));
    assert_eq!(result["data"]["runs"][5]["metric_value"], 6.0);
}

#[test]
fn shared_weights_survive_a_rejected_rule_change() {
    let update = |rule: Value| json!([{"name":"a","rubric":[rule]},{"name":"b"}]);
    let old = update(json!({"name":"quality","kind":"validator","weight":1}));
    let pending = update(json!({"name":"quality","kind":"regex","flags":"i","weight":3}));
    let keep = update(json!({"name":"quality","kind":"validator"}));
    let weight = update(json!({"name":"quality","weight":2}));
    let placeholders = update(json!({"name":"quality","kind":null,"pattern":null,"weight":2}));
    let result = poll_evaluations([
        vec![old.clone()],
        vec![old.clone(), pending.clone(), keep.clone()],
        vec![weight.clone()],
        vec![old.clone(), pending.clone(), weight.clone(), keep.clone()],
        vec![old.clone(), pending.clone(), placeholders.clone(), keep],
        vec![old.clone(), pending.clone(), weight, old],
        vec![pending, placeholders, Value::Null],
    ]);
    let groups = &result["data"]["metrics"];
    assert_eq!(groups[0]["run_ids"], json!(["run_1", "run_2", "run_6"]));
    assert_eq!(groups[1]["run_ids"], json!(["run_3", "run_4", "run_5"]));
    assert_eq!(groups.as_array().unwrap().len(), 2);
    assert_eq!(result["warnings"].as_array().unwrap().len(), 1);
    assert!(result["warnings"].to_string().contains("study-007"));
}

fn poll_evaluations<const N: usize>(updates: [Vec<Value>; N]) -> Value {
    let polls = updates.each_ref().map(|_| AtomicUsize::new(0));
    let server = MockServer::start(move |r| {
        if r.path() == CREATE {
            let seed = &r.json()["recipe"]["seed"];
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"),"status":"running",
                    "resolved_config":{"seed":seed,"lr":0.001,"split":{"seed":7},
                        "checkpoint_evals":[
                            pinned_eval("a","d",Some(10)), pinned_eval("b","d",None)
                        ]}
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let seed: usize = id.parse().unwrap();
        let sequence = &updates[seed - 1];
        let index = polls[seed - 1].fetch_add(1, Ordering::SeqCst);
        let mut run = json!({"id":format!("run_{id}"),"status":"running"});
        if !sequence[index].is_null() {
            run["resolved_config"] = json!({"checkpoint_evals":sequence[index]});
        }
        if index + 1 == sequence.len() {
            run["status"] = json!("completed");
            run["eval_report"] = json!({"metric_name":"eval_loss","eval_loss":seed});
        }
        Reply::json(200, run)
    });
    let seeds: Vec<_> = (1..=N).collect();
    train(
        &server,
        &format!("sweep: {{seed: {seeds:?}}}"),
        &["--wait"],
        0,
    )
}

#[test]
fn partial_polls_cannot_erase_the_saved_context_limit_or_starting_artifact() {
    let first = AtomicBool::new(true);
    let server = MockServer::start(move |r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"),"status":"running","cost_usd":0.012,
                    "resolved_config":{"seed":seed,"split":{"seed":7},"lr":0.0002,
                    "max_seq_len":4096,"base_artifact":{"id":"a_original"},
                    "checkpoint_evals":[pinned_eval("quality","d",None),pinned_eval("other","e",None)],
                    "optimizer":{"grad_clip":0.5,"weight_decay":0.01,"betas":[0.9,0.95]}}
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        if id == "1" && first.swap(false, Ordering::SeqCst) {
            return Reply::json(
                200,
                json!({
                    "id":"run_1","status":"running","cost_usd":null,"resolved_config":{
                        "max_seq_len":null,"base_artifact":null,"split":{"seed":null},
                        "checkpoint_evals":[{"name":null,"dataset":"d"},null],
                        "optimizer":{"grad_clip":null,"weight_decay":0.01,"betas":[null,0.95]}}
                }),
            );
        }
        Reply::json(
            200,
            json!({
                "id":format!("run_{id}"),"status":"completed",
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        )
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    assert_eq!(server.count("GET", "/v1/runs/run_1"), 2);
    assert_eq!(result["data"]["runs"][0]["cost_usd"], 0.012);
    assert_eq!(
        result["data"]["metrics"][0]["run_ids"],
        json!(["run_1", "run_2", "run_3"])
    );
}

#[test]
fn terminal_nulls_clear_optional_settings_but_preserve_seeds_and_required_fields() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"),"status":"queued",
                    "resolved_config":{"seed":seed,"split":{"seed":7},"lr":0.0002,"max_seq_len":4096,
                        "reasoning_effort":"medium","checkpoint_evals":[pinned_eval("test","d",None)],
                        "optimizer":{"grad_clip":1.0}}
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let mut config = json!({"seed":null});
        match id {
            "1" => config["max_seq_len"] = Value::Null,
            "2" => config["reasoning_effort"] = Value::Null,
            "3" => config["checkpoint_evals"] = Value::Null,
            "4" => config["optimizer"] = json!({"grad_clip":null}),
            "5" => config = json!({"split":{"seed":null},"lr":null}),
            "7" => config["optimizer"] = json!({"grad_clip":0}),
            _ => {}
        }
        Reply::json(
            200,
            json!({
                "id":format!("run_{id}"),"status":"completed","resolved_config":config,
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        )
    });
    let result = train(&server, "sweep: {seed: [1,2,3,4,5,6,7]}", &["--wait"], 0);
    let metrics = result["data"]["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 5, "{metrics:?}");
    for (i, group) in metrics[..3].iter().enumerate() {
        assert_eq!(group["run_ids"], json!([format!("run_{}", i + 1)]));
    }
    assert_eq!(metrics[3]["run_ids"], json!(["run_4", "run_5", "run_6"]));
    assert_eq!(metrics[4]["run_ids"], json!(["run_7"]));
    assert!(!result["warnings"].to_string().contains("omitted seed"));
}

#[test]
fn null_artifact_fields_do_not_invent_a_starting_artifact() {
    let server = MockServer::start(|r| {
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let config = match id {
            "1" => json!({"base_artifact":{"id":null}}),
            "2" => json!({"base_artifact":null}),
            _ => json!({}),
        };
        Reply::json(
            200,
            json!({
                "id":format!("run_{id}"),"status":"completed","resolved_config":config,
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        )
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    assert_eq!(
        result["data"]["metrics"][0]["run_ids"],
        json!(["run_1", "run_2", "run_3"])
    );
}

#[test]
fn explicit_null_clears_an_optional_setting_without_erasing_the_saved_seed() {
    let server = MockServer::start(|r| {
        if r.path() == CREATE {
            let seed = r.json()["recipe"]["seed"].as_i64().unwrap();
            return Reply::json(
                202,
                json!({
                    "id":format!("run_{seed}"),"status":"queued",
                    "resolved_config":{"seed":seed,"split":{"seed":7},"lr":0.0002,"label_eval_id":"original"}
                }),
            );
        }
        let Some(id) = r.path().strip_prefix("/v1/runs/run_") else {
            return reply(r);
        };
        let mut settings = json!({"seed":null});
        if id == "1" {
            settings["label_eval_id"] = Value::Null;
        }
        Reply::json(
            200,
            json!({
                "id":format!("run_{id}"),"status":"completed","resolved_config":settings,
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        )
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    let metrics = &result["data"]["metrics"];
    assert_eq!(metrics[0]["run_ids"], json!(["run_1"]));
    assert_eq!(metrics[1]["run_ids"], json!(["run_2", "run_3"]));
    assert!(!result["warnings"].to_string().contains("omitted seed"));
}

#[test]
fn polling_rejects_conflicting_saved_seeds_and_preserves_the_specific_hint() {
    let server = MockServer::start(|r| match r.path() {
        CREATE => Reply::json(202, json!({"id":"run_1","status":"queued"})),
        "/v1/runs/run_1" => Reply::json(
            200,
            json!({
                "id":"run_1","status":"completed","resolved_config":{"seed":9,"split":{"seed":7}},
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {seed: [1]}", &["--wait"], 1);
    let error = &result["error"];
    assert_eq!(error["code"], "seed_mismatch");
    assert_eq!(error["details"]["metrics"], json!([]));
    assert_eq!(error["details"]["runs"][0]["run_id"], "run_1");
    assert!(!error["details"]["warnings"]
        .to_string()
        .contains("no saved configuration"));
    let hint = error["hint"].as_str().unwrap();
    assert!(hint.contains("Inspect the accepted run run_1"));
    assert!(hint.contains("dataset_snapshot"));
    assert!(hint.contains(error["details"]["retry_key"].as_str().unwrap()));
}

#[test]
fn polling_rejects_another_runs_settings_before_overwriting_the_accepted_run() {
    let server = MockServer::start(|r| match r.path() {
        "/v1/runs/run_1" => Reply::json(
            200,
            json!({
                "id":"different","status":"completed","resolved_config":{"seed":1},
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {seed: [1]}", &["--wait"], 1);
    let error = &result["error"];
    assert_eq!(error["code"], "run_mismatch");
    assert_eq!(error["details"]["metrics"], json!([]));
    assert_eq!(error["details"]["runs"][0]["run_id"], "run_1");
    assert_eq!(error["details"]["runs"][0]["status"], "queued");
}

#[test]
fn missing_poll_status_preserves_progress_and_does_not_interrupt_siblings() {
    let first = AtomicBool::new(true);
    let server = MockServer::start(move |r| match r.path() {
        "/v1/runs/run_1" if first.swap(false, Ordering::SeqCst) => Reply::json(
            200,
            json!({"id":"run_1","cost_usd":0.04,"artifact_id":"study@1","resolved_config":{"lr":0.0004}}),
        ),
        path if path.starts_with("/v1/runs/run_") => Reply::json(
            200,
            json!({
                "id":path.rsplit('/').next().unwrap(),"status":"completed",
                "eval_report":{"metric_name":"eval_loss","eval_loss":1.0}
            }),
        ),
        _ => reply(r),
    });
    let result = train(&server, SEEDS, &["--wait"], 0);
    assert_eq!(server.count("GET", "/v1/runs/run_1"), 2);
    assert_eq!(server.count("GET", "/v1/runs/run_2"), 1);
    assert_eq!(result["data"]["runs"][0]["cost_usd"], 0.04);
    assert_eq!(result["data"]["runs"][0]["artifact_id"], "study@1");
    assert_eq!(result["data"]["metrics"][0]["run_ids"], json!(["run_1"]));
    assert_eq!(
        result["data"]["metrics"][1]["run_ids"],
        json!(["run_2", "run_3"])
    );
}

#[test]
fn explicit_artifact_nulls_remove_stale_references_but_omissions_keep_them() {
    let first = AtomicBool::new(true);
    let server = MockServer::start(move |r| match r.path() {
        CREATE => {
            let seed = &r.json()["recipe"]["seed"];
            Reply::json(
                202,
                json!({"id":format!("run_{seed}"),"status":"running",
                "artifact_id":format!("study@{seed}"),"error":"retrying"}),
            )
        }
        "/v1/runs/run_1" => Reply::json(
            200,
            json!({"id":"run_1","status":"failed","artifact_id":null,"error":"out of memory"}),
        ),
        "/v1/runs/run_2" if first.swap(false, Ordering::SeqCst) => Reply::json(
            200,
            json!({"id":"run_2","status":"running","artifact_id":null}),
        ),
        "/v1/runs/run_2" => Reply::json(200, json!({"id":"run_2","status":"cancelled"})),
        "/v1/runs/run_3" => Reply::json(200, json!({"id":"run_3","status":"completed"})),
        "/v1/runs/run_4" => Reply::json(
            200,
            json!({"id":"run_4","status":"completed","artifact_id":"  "}),
        ),
        _ => reply(r),
    });
    let result = train(&server, "sweep: {seed: [1,2,3,4]}", &["--wait"], 7);
    let runs = &result["error"]["details"]["runs"];
    assert!(runs[0]["artifact_id"].is_null());
    assert!(runs[1]["artifact_id"].is_null());
    assert_eq!(runs[2]["artifact_id"], "study@3");
    assert!(runs[3]["artifact_id"].is_null());
    assert_eq!(runs[0]["error"], "out of memory");
    assert!(runs[1]["error"].is_null());
    assert!(runs[2]["error"].is_null());
}

#[test]
fn repeated_missing_status_respects_timeout_and_retains_running_state() {
    let server = MockServer::start(|r| match r.path() {
        CREATE => {
            let seed = &r.json()["recipe"]["seed"];
            Reply::json(
                202,
                json!({"id":format!("run_{seed}"),"status":"running",
            "artifact_id":format!("study@{seed}"),"error":"retrying"}),
            )
        }
        "/v1/runs/run_1" => Reply::json(200, json!({"id":"run_1","status":null})),
        "/v1/runs/run_2" => Reply::json(200, json!({"id":"run_2","error":null})),
        "/v1/runs/run_3" => Reply::json(200, json!({"id":"run_3","status":"running"})),
        "/v1/runs/run_4" => Reply::json(200, json!({"id":"run_4","status":"completed"})),
        _ => reply(r),
    });
    let result = train(
        &server,
        "sweep: {seed: [1,2,3,4]}",
        &["--wait", "--timeout", "1"],
        1,
    );
    assert_eq!(result["error"]["code"], "timeout");
    assert_eq!(result["error"]["details"]["runs"][0]["status"], "running");
    assert_eq!(
        result["error"]["details"]["runs"][0]["artifact_id"],
        "study@1"
    );
    assert_eq!(result["error"]["details"]["runs"][0]["error"], "retrying");
    assert!(result["error"]["details"]["runs"][1]["error"].is_null());
    assert_eq!(result["error"]["details"]["runs"][2]["error"], "retrying");
    assert!(result["error"]["details"]["runs"][3]["error"].is_null());
    assert_eq!(
        result["error"]["details"]["runs"][1]["artifact_id"],
        "study@2"
    );
}

#[test]
fn timeout_includes_other_results_and_the_slow_runs_latest_status() {
    let server = polling_server(&["running", "failed", "completed"]);
    let result = train(&server, SEEDS, &["--wait", "--timeout", "1"], 1);
    let error = &result["error"];
    assert_eq!(error["code"], "timeout");
    let details = &error["details"];
    assert!(details["retry_key"].is_string());
    let runs = &details["runs"];
    assert_eq!(runs[0]["status"], "running");
    assert_eq!(runs[1]["status"], "failed");
    assert_eq!(runs[2]["status"], "completed");
    assert_eq!(details["metrics"][0]["count"], 1);
    assert_eq!(details["metrics"][0]["run_ids"], json!(["run_3"]));
    assert_eq!(details["metrics"][0]["mean"], 3.0);
    assert_eq!(server.count("GET", "/v1/runs/run_3"), 1);
}

#[test]
fn wait_keeps_every_terminal_status_and_aggregates_only_completed_trials() {
    let statuses = &[
        "failed",
        "cancelled",
        "stopped_budget",
        "stopped_balance",
        "completed",
        "completed",
    ];
    let server = polling_server(statuses);
    let result = train(&server, "sweep: {seed: [1, 2, 3, 4, 5, 6]}", &["--wait"], 7);
    assert_eq!(result["error"]["code"], "sweep_failed");
    let details = &result["error"]["details"];
    for (i, status) in statuses.iter().enumerate() {
        assert_eq!(details["runs"][i]["status"], *status);
    }
    assert_eq!(details["metrics"][0]["count"], 2);
    assert_eq!(details["metrics"][0]["mean"], 5.5);
}
