//! Run-example CLI behavior over the same paged contract the console uses.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use mock::{MockServer, Reply};
use serde_json::{json, Value};
use std::time::Duration;

const EXAMPLES: &str = "/v1/runs/run_fixture/examples";
const PROMPT: &str =
    "Can you trace this request through the router? This is the detailed tail of the prompt.";

fn grad(server: &MockServer, args: &[&str]) -> String {
    let port = server.url.rsplit_once(':').unwrap().1;
    let sandbox =
        std::env::temp_dir().join(format!("grad-cli-examples-{}-{port}", std::process::id()));
    let output = assert_cmd::cargo::cargo_bin_cmd!("grad")
        .env("HOME", &sandbox)
        .env("XDG_CONFIG_HOME", &sandbox)
        .env_remove("GRADIATED_PROFILE")
        .env("GRAD_RETRY_BASE_MS", "1")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["--base-url", &server.url, "--api-key", "grad_cli_test"])
        .args(["runs", "examples", "run_fixture"])
        .args(args)
        .timeout(Duration::from_secs(5))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn grad_json(server: &MockServer, args: &[&str]) -> Value {
    let mut args = args.to_vec();
    args.push("--json");
    serde_json::from_str(&grad(server, &args)).unwrap()
}

fn routed(id: &str, fold: &str) -> Value {
    json!({
        "id": id, "record_id": "record_1", "session_id": "session_1", "fold": fold,
        "messages": [{"role": "system", "content": "Answer accurately."}, {"role": "user", "content": PROMPT}],
        "truncated": true,
        "router": {
            "scores": {"Strong": 1.0, "Terra": 0.9}, "probabilities": {"Strong": 0.92, "Terra": 0.85},
            "pick": "Terra", "oracle": "Strong", "quality_kept": false, "cheaper": true
        }
    })
}

fn page(available: bool, rows: Vec<Value>, total: usize, next: Option<&str>) -> Reply {
    Reply::json(
        200,
        json!({ "run_id": "run_fixture", "available": available, "data": rows, "total": total, "next_cursor": next }),
    )
}

#[test]
fn router_examples_forward_filters_and_server_cursor_and_keep_typed_results() {
    let server = MockServer::start(|r| {
        if r.path() != EXAMPLES {
            return Reply::problem(404, "not_found", "Expected only an examples request");
        }
        if r.query_map().contains_key("cursor") {
            page(true, vec![routed("e2", "report")], 2, None)
        } else {
            page(true, vec![routed("e1", "selection")], 2, Some("next-page"))
        }
    });
    let args = [
        "--filter",
        "quality_lost",
        "--search",
        "Trace Request",
        "--pick",
        "Terra",
        "--limit",
        "1",
    ];
    let first = grad_json(&server, &args);
    assert_eq!(
        first,
        json!({ "ok": true, "data": {
        "run_id": "run_fixture", "available": true, "total": 2,
        "data": [routed("e1", "selection")], "next_cursor": "next-page"
    } })
    );

    let mut args = args.to_vec();
    args.extend(["--cursor", first["data"]["next_cursor"].as_str().unwrap()]);
    let second = grad_json(&server, &args);
    assert_eq!(second["data"]["data"], json!([routed("e2", "report")]));
    assert!(second["data"]["next_cursor"].is_null());

    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        let query = request.query_map();
        assert_eq!(query["filter"], "quality_lost");
        assert_eq!(query["q"], "Trace Request");
        assert_eq!(query["pick"], "Terra");
        assert_eq!(query["limit"], "1");
    }
    assert_eq!(requests[1].query_map()["cursor"], "next-page");

    for filter in ["cheap", "strong", "disagree"] {
        grad_json(&server, &["--filter", filter]);
        assert_eq!(
            server.last("GET", EXAMPLES).unwrap().query_map()["filter"],
            filter
        );
    }
}

#[test]
fn fold_pages_and_exact_detail_keep_selection_and_report_separate() {
    let server = MockServer::start(|_| {
        page(
            true,
            vec![
                routed("e1", "selection"),
                routed("e2", "report"),
                routed("e3", "report"),
            ],
            3,
            None,
        )
    });
    let first = grad_json(&server, &["--fold", "report", "--limit", "1"]);
    assert_eq!(first["data"]["total"], 2);
    assert_eq!(first["data"]["data"][0]["id"], "e2");
    let cursor = first["data"]["next_cursor"].as_str().unwrap();
    let second = grad_json(
        &server,
        &["--fold", "report", "--limit", "1", "--cursor", cursor],
    );
    assert_eq!(second["data"]["data"][0]["id"], "e3");
    assert!(second["data"]["next_cursor"].is_null());
    assert_eq!(
        grad_json(&server, &["--fold", "selection"])["data"]["total"],
        1
    );
    assert_eq!(
        server.last("GET", EXAMPLES).unwrap().query_map()["limit"],
        "500"
    );

    let table = grad(&server, &[]);
    assert!(table.contains("Showing 3 of 3 matching examples"));
    assert!(table.contains("selection"));
    assert!(table.contains("Terra (oracle Strong)"));
    assert!(table.contains("--id EXAMPLE_ID"));
    assert!(!table.contains("detailed tail of the prompt"));

    let detail = grad(&server, &["--id", "e2"]);
    assert!(detail.contains(PROMPT));
    assert!(detail.contains("PREDICTED SUCCESS"));
    assert!(detail.contains("85.0%"));
    assert!(detail.contains("shortened or omitted"));
    let detail = grad_json(&server, &["--example", "e2"]);
    assert_eq!(detail["data"]["total"], 1);
    assert_eq!(detail["data"]["data"], json!([routed("e2", "report")]));
}

#[test]
fn decision_filters_distinguish_no_matches_from_no_recording() {
    let server = MockServer::start(|r| match r.query_map().get("filter").map(String::as_str) {
        None => page(false, vec![], 0, None),
        Some("wrong") => page(true, vec![], 0, None),
        _ => page(
            true,
            vec![json!({
                "id": "d1", "fold": "report", "messages": [{"role": "user", "content": "billing state"}],
                "decision": {"answers": {"category": {
                    "gold": "billing", "predicted": "refunds", "correct": false,
                    "confidence": 0.55, "probabilities": {"billing": 0.45, "refunds": 0.55}
                }}}
            })],
            1,
            None,
        ),
    });

    assert!(grad(&server, &[]).contains("no recorded held-out examples"));
    assert_eq!(grad_json(&server, &[])["data"]["available"], false);
    assert!(grad(&server, &["--filter", "wrong"]).contains("No matching examples"));
    let wrong = grad_json(&server, &["--filter", "wrong"]);
    assert_eq!(wrong["data"]["available"], true);
    assert_eq!(wrong["data"]["total"], 0);

    let low = grad_json(
        &server,
        &[
            "--filter",
            "low_confidence",
            "--question",
            "category",
            "--class",
            "billing",
        ],
    );
    let answers = &low["data"]["data"][0]["decision"]["answers"]["category"];
    assert_eq!(answers["gold"], "billing");
    assert_eq!(answers["predicted"], "refunds");
    assert_eq!(answers["confidence"], 0.55);
    let query = server.last("GET", EXAMPLES).unwrap().query_map();
    assert_eq!(query["filter"], "low_confidence");
    assert_eq!(query["question"], "category");
    assert_eq!(query["class"], "billing");
}
