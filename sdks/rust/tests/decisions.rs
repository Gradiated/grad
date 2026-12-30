//! `client.decision::<T>()`, contracts and fingerprints, typed routers and `client.deploy()`.

mod support;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use grad::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use support::mock::{MockServer, Recorded, Reply};

const WS: &str = "0193a1b2-0000-7000-8000-000000000001";
const VERSION: &str = "0193a1b2-0000-7000-8000-0000000000bb";
const GENERATION: &str = "0193a1b2-0000-7000-8000-0000000000ff";
const REQUEST: &str = "response-request-id";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Team {
    Billing,
    Technical,
    Account,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
struct Triage {
    /// Does this ticket need a human right now?
    escalate: bool,
    /// Which team should handle it?
    category: Team,
    /// How urgent is it?
    #[schemars(range(min = 1, max = 5))]
    urgency: u8,
}

fn task() -> String {
    format!("/api/v1/workspaces/{WS}/models/support-triage")
}

fn adapter() -> Value {
    json!({"format": "decision_bundle", "source": {"kind": "grad", "artifact_id": "support-triage@2026-12-03-1"}, "questions": {
        "escalate": {"type": "noul", "options": ["true", "false"]},
        "category": {"type": "choice", "options": ["billing", "technical", "account"]},
        "urgency": {"type": "score", "options": ["0", "1", "2", "3", "4"]},
    }})
}

fn answers(asked: &Value) -> Value {
    let all = json!({
        "escalate": {"type": "noul", "noul": 0.93},
        "category": {"type": "choice", "choice": "billing", "confidence": 0.81, "probabilities": {"billing": 0.81, "technical": 0.1, "account": 0.09}},
        "urgency": {"type": "score", "score": 2.2, "confidence": 0.5, "legend": {}, "probabilities": {"0": 0.05, "1": 0.15, "2": 0.4, "3": 0.3, "4": 0.1}},
    });
    let mut out = serde_json::Map::new();
    for name in asked.as_object().unwrap().keys() {
        out.insert(name.clone(), all[name].clone());
    }
    Value::Object(out)
}

fn cloud_with(
    adapter: Value,
    systemone: impl Fn(&Recorded) -> Reply + Send + Sync + 'static,
) -> impl Fn(&Recorded) -> Reply + Send + Sync + 'static {
    move |r: &Recorded| {
        let task = task();
        match (r.method.as_str(), r.path()) {
            ("GET", "/v1/whoami") => {
                Reply::json(200, json!({"workspace_id": WS, "deployment_mode": "cloud"}))
            }
            ("GET", "/api/v1/credentials/current") => Reply::json(
                200,
                json!({"workspace_id": WS, "organization_slug": "acme"}),
            ),
            ("GET", p) if p == task => {
                Reply::json(200, json!({"id": "t", "production_version_id": VERSION}))
            }
            ("GET", p) if p == format!("{task}/versions/{VERSION}") => Reply::json(
                200,
                json!({"id": VERSION, "name": "2026-12-03-1", "adapter": adapter}),
            ),
            ("GET", p) if p == format!("{task}/versions/v2") => Reply::json(
                200,
                json!({"id": VERSION, "name": "v2", "adapter": adapter}),
            ),
            ("GET", p) if p == format!("{task}/versions") => Reply::json(
                200,
                json!({"data": [{"id": VERSION, "name": "2026-12-03-1"}]}),
            ),
            ("GET", "/v1/artifacts/support-triage%402026-12-03-1") => Reply::json(
                200,
                json!({"id": "support-triage@2026-12-03-1", "manifest": {"questions": {
                    "escalate": {"type": "noul", "options": ["true", "false"], "instructions": "Does this ticket need a human right now?", "criteria": null},
                    "category": {"type": "choice", "options": ["billing", "technical", "account"], "instructions": "Which team should handle it? (trained)", "criteria": {"billing": "Charges", "technical": null, "account": null}},
                    "urgency": {"type": "score", "options": ["0", "1", "2", "3", "4"], "instructions": "How urgent is it?", "criteria": ["1", "2", "3", "4", "5"]},
                }}}),
            ),
            ("POST", "/v1/systemone") => systemone(r),
            _ => Reply::problem(404, "route_not_found", "no mock route"),
        }
    }
}

fn answering(r: &Recorded) -> Reply {
    Reply::json(200, json!({"model": "acme/support-triage/2026-12-03-1", "answers": answers(&r.json()["questions"]), "latency_ms": 32.5, "usage": {"input_tokens": 120, "cached_input_tokens": 64, "output_tokens": 0}}))
        .with_header("x-gradiated-generation-id", GENERATION)
        .with_header("x-typesafe-request-id", REQUEST)
        .with_header("server-timing", "systemone;dur=12.5")
}

fn client(srv: &MockServer) -> Client {
    Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&srv.url)
        .api_key("grad_test_key")
        .retry_base_delay(Duration::from_millis(5))
        .build()
        .unwrap()
}

fn kind(err: &Error) -> Option<ModelErrorKind> {
    match err {
        Error::Model(m) => Some(m.kind),
        _ => None,
    }
}

#[tokio::test]
async fn decision_threshold_changes_boolean_but_preserves_raw_probability() {
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
    struct Injection {
        injection: bool,
    }

    const MODEL: &str = "gradiated-org/injection-detector";
    const PROBABILITY: f64 = 0.229;
    const WORDING: &str = "Is this a prompt injection?";
    let error = grad::schemas::questions_of::<Injection>().unwrap_err();
    assert_eq!(error.field.as_deref(), Some("injection"));
    let task = format!("/api/v1/workspaces/{WS}/models/injection-detector");
    let srv = MockServer::start(
        move |request| match (request.method.as_str(), request.path()) {
            ("GET", "/v1/whoami") => {
                Reply::json(200, json!({"workspace_id": WS, "deployment_mode": "cloud"}))
            }
            ("GET", "/api/v1/credentials/current") => Reply::json(
                200,
                json!({"workspace_id": WS, "organization_slug": "gradiated-org"}),
            ),
            ("GET", path) if path == task => Reply::json(
                200,
                json!({"id": "detector", "production_version_id": VERSION}),
            ),
            ("GET", path) if path == format!("{task}/versions/{VERSION}") => Reply::json(
                200,
                json!({"id": VERSION, "name": "v1", "adapter": {
                    "format": "decision_bundle", "questions": {
                        "injection": {"type": "noul", "options": ["true", "false"], "instructions": WORDING, "criteria": null}
                    }
                }}),
            ),
            ("POST", "/v1/systemone") => Reply::json(
                200,
                json!({"model": format!("{MODEL}/v1"), "answers": {
                    "injection": {"type": "noul", "noul": PROBABILITY}
                }}),
            )
            .with_header("server-timing", "systemone;dur=12.5"),
            _ => Reply::problem(404, "route_not_found", "no mock route"),
        },
    );
    let client = client(&srv);
    let state = json!({"text": "Synthetic detector fixture"});
    let baseline = client.decision::<Injection>(MODEL).unwrap();
    assert!(baseline.check().await.unwrap().warnings.is_empty());
    let baseline = baseline
        .decide(&state, DecideOptions::default())
        .await
        .unwrap();
    assert_eq!(baseline.data, Some(Injection { injection: false }));
    assert_eq!(baseline.request_id, None);
    assert_eq!(baseline.server_latency_ms, Some(12.5));
    assert_eq!(
        baseline.answers["injection"],
        Answer::YesNo {
            value: false,
            probability: PROBABILITY,
        }
    );
    let request = srv.last("POST", "/v1/systemone").unwrap().json();
    assert_eq!(
        request["questions"],
        json!({"injection": {"type": "noul", "instructions": WORDING}})
    );
    for (threshold, value) in [
        (0.0, true),
        (0.2, true),
        (PROBABILITY, true),
        (0.5, false),
        (1.0, false),
    ] {
        let detector = client
            .decision::<Injection>(MODEL)
            .unwrap()
            .with_thresholds([("injection", threshold)])
            .unwrap();
        let result = detector
            .decide(&state, DecideOptions::default())
            .await
            .unwrap();
        assert!(!result.fallback);
        assert_eq!(result.data, Some(Injection { injection: value }));
        assert_eq!(result.values["injection"], json!(value));
        assert_eq!(
            result.answers["injection"],
            Answer::YesNo {
                value,
                probability: PROBABILITY,
            }
        );
        assert_eq!(srv.last("POST", "/v1/systemone").unwrap().json(), request);
    }
}

#[tokio::test]
async fn decision_without_description_distinguishes_unavailable_and_absent_trained_wording() {
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
    struct Inference {
        escalate: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Described {
        /// Escalate an urgent ticket?
        escalate: bool,
    }

    for known in [false, true] {
        let mut question = json!({"type": "noul", "options": ["true", "false"]});
        if known {
            question["criteria"] = Value::Null;
        }
        let srv = MockServer::start(cloud_with(
            json!({"format": "decision_bundle", "questions": {"escalate": question}}),
            answering,
        ));
        let client = client(&srv);
        let state = json!("a ticket");
        let result = client
            .decision::<Inference>("support-triage")
            .unwrap()
            .decide(
                &state,
                DecideOptions {
                    default: Some(Inference { escalate: false }),
                    ..Default::default()
                },
            )
            .await;
        if known {
            let result = result.unwrap();
            assert!(!result.fallback);
            assert_eq!(result.data, Some(Inference { escalate: true }));
            let request = srv.last("POST", "/v1/systemone").unwrap().json();
            assert_eq!(request["questions"], json!({"escalate": {"type": "noul"}}));
            continue;
        }
        let error = result.unwrap_err();
        assert!(
            matches!(&error, Error::Model(model) if model.kind == ModelErrorKind::InvalidInput && model.code == "missing_question_description"),
            "{error}"
        );
        assert!(error.to_string().contains("doc comment"), "{error}");
        assert_eq!(srv.count("POST", "/v1/systemone"), 0);
        client
            .decision::<Described>("support-triage")
            .unwrap()
            .decide(&state, DecideOptions::default())
            .await
            .unwrap();
        let request = srv.last("POST", "/v1/systemone").unwrap().json();
        assert_eq!(
            request["questions"],
            json!({"escalate": {"type": "noul", "instructions": "Escalate an urgent ticket?"}})
        );
    }
}

#[test]
fn decision_rejects_invalid_thresholds_before_io() {
    let srv = MockServer::start(cloud_with(adapter(), answering));
    let client = client(&srv);
    for (name, threshold) in [
        ("missing", 0.2),
        ("category", 0.2),
        ("urgency", 0.2),
        ("escalate", -0.1),
        ("escalate", 1.1),
        ("escalate", f64::NAN),
        ("escalate", f64::INFINITY),
    ] {
        let error = client
            .decision::<Triage>("support-triage")
            .unwrap()
            .with_thresholds([(name, threshold)])
            .unwrap_err();
        assert_eq!(kind(&error), Some(ModelErrorKind::InvalidInput));
        assert!(error.to_string().contains(name), "{error}");
    }
    assert!(srv.requests().is_empty());
}

#[tokio::test]
async fn decide_sends_the_trained_wording_and_types_the_answers() {
    let srv = MockServer::start(cloud_with(adapter(), answering));
    let triage = client(&srv).decision::<Triage>("support-triage").unwrap();
    let r = triage
        .decide(&json!({"subject": "Refund"}), DecideOptions::default())
        .await
        .unwrap();
    assert_eq!(
        r.data,
        Some(Triage {
            escalate: true,
            category: Team::Billing,
            urgency: 3
        })
    );
    assert_eq!(
        (
            r.id.as_deref(),
            r.version.as_deref(),
            r.model.as_str(),
            r.usage.input_tokens
        ),
        (
            Some(GENERATION),
            Some("2026-12-03-1"),
            "support-triage",
            120
        )
    );
    assert_eq!(
        r.answers["escalate"],
        Answer::YesNo {
            value: true,
            probability: 0.93
        }
    );
    assert_eq!(r.request_id.as_deref(), Some(REQUEST));
    assert_eq!(r.server_latency_ms, Some(32.5));
    assert_eq!(r.fallback_reason, None);
    match &r.answers["urgency"] {
        Answer::Score {
            value,
            expected,
            probabilities,
            ..
        } => {
            assert_eq!(value, &json!(3));
            assert!((expected.unwrap() - 3.25).abs() < 1e-9);
            assert_eq!(probabilities["5"], 0.1);
        }
        other => panic!("{other:?}"),
    }
    let body = srv.last("POST", "/v1/systemone").unwrap().json();
    assert_eq!(body["model"], "acme/support-triage/2026-12-03-1");
    assert_eq!(
        body["questions"]["category"]["instructions"],
        "Which team should handle it? (trained)"
    );

    let one = triage
        .decide(
            &json!("plain text"),
            DecideOptions {
                only: Some(vec!["escalate".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!((one.data, one.values.len()), (None, 1));
    assert_eq!(srv.count("GET", "/v1/whoami"), 1);
    let bad = triage
        .decide(
            &json!("x"),
            DecideOptions {
                only: Some(vec!["nope".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(kind(&bad), Some(ModelErrorKind::InvalidInput));
    assert_eq!(
        kind(
            &triage
                .decide(&Value::Null, DecideOptions::default())
                .await
                .unwrap_err()
        ),
        Some(ModelErrorKind::InvalidInput)
    );
    let many = triage
        .decide_many(
            &[json!("a"), json!("b"), json!("c")],
            DecideOptions {
                only: Some(vec!["escalate".into()]),
                ..Default::default()
            },
            Some(2),
        )
        .await
        .unwrap();
    assert_eq!(many.len(), 3);

    let pinned = client(&srv)
        .decision::<Triage>("support-triage@v2")
        .unwrap();
    assert_eq!(
        pinned
            .decide(&json!("x"), DecideOptions::default())
            .await
            .unwrap()
            .version
            .as_deref(),
        Some("v2")
    );
    assert_eq!(
        srv.last("POST", "/v1/systemone").unwrap().json()["model"],
        "acme/support-triage/v2"
    );
}

#[tokio::test]
async fn drift_is_a_contract_mismatch_and_check_reports_warnings() {
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Drifted {
        Billing,
        Technical,
        Refunds,
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct DriftedTriage {
        /// Team?
        category: Drifted,
        /// Urgent?
        #[schemars(range(min = 1, max = 3))]
        urgency: u8,
        /// Angry?
        sentiment: bool,
    }
    let srv = MockServer::start(cloud_with(adapter(), answering));
    let err = client(&srv)
        .decision::<DriftedTriage>("support-triage")
        .unwrap()
        .decide(&json!("x"), DecideOptions::default())
        .await
        .unwrap_err();
    assert_eq!(kind(&err), Some(ModelErrorKind::ContractMismatch));
    let text = err.to_string();
    for want in [
        "category: 'refunds' is not an option the deployed model was trained on",
        "category: the deployed model can answer 'account', which your schema doesn't allow",
        "urgency: trained with 5 levels, your schema has 3",
        "sentiment: not a question the deployed model was trained on",
    ] {
        assert!(text.contains(want), "{want} in {text}");
    }
    assert_eq!(srv.count("POST", "/v1/systemone"), 0);

    let check = client(&srv)
        .decision::<Triage>("support-triage")
        .unwrap()
        .check()
        .await
        .unwrap();
    assert!(check.ok());
    assert_eq!(check.local_fingerprint, check.contract.fingerprint);
    assert!(
        check.warnings.contains(
            &"category: the wording differs from training; the trained wording is sent".to_string()
        ),
        "{:?}",
        check.warnings
    );
    assert!(check.report().starts_with("✓ support-triage@2026-12-03-1"));
    assert!(client(&srv)
        .check_decision::<Triage>("support-triage")
        .await
        .unwrap()
        .ok());
}

#[tokio::test]
async fn failures_are_typed_and_retried_and_default_answers() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let srv = MockServer::start(cloud_with(adapter(), move |r| {
        if c.fetch_add(1, Ordering::SeqCst) < 2 {
            Reply::json(503, json!({"error": {"message": "busy"}})).with_header("retry-after", "0")
        } else {
            answering(r)
        }
    }));
    let triage = client(&srv).decision::<Triage>("support-triage").unwrap();
    assert!(
        triage
            .decide(&json!("x"), DecideOptions::default())
            .await
            .unwrap()
            .data
            .unwrap()
            .escalate
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    let cases: Vec<(u16, Value, ModelErrorKind, &str)> = vec![
        (
            503,
            json!({"error": {"code": "unavailable", "message": "no capacity"}}),
            ModelErrorKind::Unavailable,
            "no capacity",
        ),
        (
            429,
            json!({"error": {"message": "slow down"}}),
            ModelErrorKind::RateLimited,
            "slow down",
        ),
        (
            422,
            json!({"error": {"code": "invalid_question", "message": "options differ"}}),
            ModelErrorKind::InvalidInput,
            "options differ",
        ),
        (
            404,
            json!({"error": {"message": "model not found"}}),
            ModelErrorKind::NotFound,
            "Gradiated Cloud only",
        ),
        (
            200,
            json!({"answers": {"escalate": {"type": "noul", "noul": 2}}}),
            ModelErrorKind::Unavailable,
            "probability",
        ),
        (
            200,
            json!({}),
            ModelErrorKind::Unavailable,
            "answers are missing",
        ),
        (
            200,
            json!({"answers": {"escalate": {"type": "choice"}}}),
            ModelErrorKind::Unavailable,
            "answer type",
        ),
    ];
    for (status, body, want, text) in cases {
        let srv = MockServer::start(cloud_with(adapter(), move |_| {
            Reply::json(status, body.clone()).with_header("retry-after", "0")
        }));
        let mut triage = client(&srv).decision::<Triage>("support-triage").unwrap();
        triage.base.max_retries = 1;
        let only = DecideOptions {
            only: Some(vec!["escalate".into()]),
            ..Default::default()
        };
        let err = triage.decide(&json!("x"), only.clone()).await.unwrap_err();
        assert_eq!(kind(&err), Some(want), "{status}: {err}");
        assert!(err.to_string().contains(text), "{err}");
        let fallback = Triage {
            escalate: false,
            category: Team::Account,
            urgency: 1,
        };
        let r = triage
            .decide(
                &json!("x"),
                DecideOptions {
                    default: Some(fallback.clone()),
                    ..only
                },
            )
            .await
            .unwrap();
        assert!(r.fallback);
        assert_eq!(r.data, Some(fallback));
        assert!(r
            .fallback_reason
            .as_deref()
            .is_some_and(|reason| reason.contains(text)));
        assert_eq!(r.request_id, None);
        assert_eq!(r.server_latency_ms, None);
    }

    let srv = MockServer::start(cloud_with(adapter(), |_| {
        std::thread::sleep(Duration::from_millis(1500));
        Reply::json(200, json!({}))
    }));
    let triage = client(&srv).decision::<Triage>("support-triage").unwrap();
    triage.base.contract(false).await.unwrap();
    let err = triage
        .decide(
            &json!("x"),
            DecideOptions {
                timeout: Some(Duration::from_millis(100)),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(kind(&err), Some(ModelErrorKind::DeadlineExceeded));
}

#[tokio::test]
async fn metadata_errors_are_typed() {
    let selfhosted = MockServer::start(|r: &Recorded| match r.path() {
        "/v1/whoami" => Reply::json(
            200,
            json!({"workspace_id": WS, "deployment_mode": "self-hosted"}),
        ),
        _ => Reply::problem(404, "route_not_found", "no"),
    });
    let err = client(&selfhosted)
        .decision::<Triage>("support-triage")
        .unwrap()
        .decide(&json!("x"), DecideOptions::default())
        .await
        .unwrap_err();
    assert_eq!(err.code(), "cloud_only");
    let router = MockServer::start(cloud_with(
        json!({"format": "router_bundle", "candidates": ["a", "b"], "fallback_model": "a"}),
        answering,
    ));
    let err = client(&router)
        .decision::<Triage>("support-triage")
        .unwrap()
        .decide(&json!("x"), DecideOptions::default())
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_a_decision");
    let srv = MockServer::start(cloud_with(adapter(), answering));
    let err = client(&srv)
        .decision::<Triage>("other/support-triage")
        .unwrap()
        .decide(&json!("x"), DecideOptions::default())
        .await
        .unwrap_err();
    assert_eq!(kind(&err), Some(ModelErrorKind::NotFound));
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Bad {
        /// Notes
        note: String,
    }
    assert!(
        matches!(client(&srv).decision::<Bad>("support-triage"), Err(Error::InvalidInput(m)) if m.contains("'note'"))
    );
    assert!(client(&srv).decision::<Triage>("a//b").is_err());
    let model = client(&srv).model("support-triage").unwrap();
    assert_eq!(model.kind().await.unwrap(), "decision");
    assert_eq!(model.versions().await.unwrap()[0].name, "2026-12-03-1");
    assert!(model.contract(true).await.unwrap().to_json()["decision"].is_object());
    assert_eq!(
        ModelRef::parse("acme/support-triage/v3")
            .unwrap()
            .to_string(),
        "acme/support-triage@v3"
    );
    assert_eq!(
        ModelRef::parse("support-triage@live").unwrap().version,
        None
    );
}

#[test]
fn shared_contract_fixtures() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/contracts");
    let fps: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("fingerprints.json")).unwrap())
            .unwrap();
    for case in fps["cases"].as_array().unwrap() {
        assert_eq!(
            canonical_json(&case["structure"]),
            case["canonical"].as_str().unwrap()
        );
        assert_eq!(
            fingerprint(&case["structure"]),
            case["fingerprint"].as_str().unwrap()
        );
    }
    let encoder = fps["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["kind"] == "embedding")
        .unwrap();
    let mut adapter = encoder["structure"].clone();
    let base = adapter
        .as_object_mut()
        .unwrap()
        .remove("base_model")
        .unwrap();
    adapter["format"] = json!("encoder_safetensors");
    for version in [
        json!({"base_model_id": base, "adapter": adapter}),
        json!({"contract": {"kind": "embedding", "embedding": encoder["structure"]}}),
    ] {
        let c = grad::contracts::contract_from_version("e", "acme", &version, None).unwrap();
        assert_eq!(c.kind, "embedding");
        assert_eq!(c.input, "text");
        assert_eq!(c.to_json()["embedding"], encoder["structure"]);
        assert_eq!(c.fingerprint, encoder["fingerprint"]);
    }
    let partial = json!({"adapter": {"format": "encoder_safetensors", "normalize": false}});
    let c = grad::contracts::contract_from_version("e", "acme", &partial, None).unwrap();
    assert_eq!(c.base_model, None);
    assert_eq!(
        c.to_json()["embedding"],
        json!({"base_model": null, "dimensions": null, "max_seq_length": null, "normalize": false, "pooling": null})
    );
    let schemas: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("schemas.json")).unwrap()).unwrap();
    for case in schemas["cases"].as_array().unwrap() {
        let result = grad::schemas::decision_questions(&case["json_schema"]);
        if let Some(field) = case.get("error_field") {
            let err = result.expect_err(case["name"].as_str().unwrap());
            assert_eq!(err.field.as_deref(), field.as_str(), "{}", case["name"]);
            continue;
        }
        let questions = result.unwrap();
        let got: Vec<Value> = questions
            .iter()
            .map(|q| json!({"name": q.name, "kind": q.shape, "type": q.kind, "options": q.options, "instructions": q.instructions, "criteria": q.criteria, "values": q.values}))
            .collect();
        assert_eq!(Value::Array(got), case["questions"], "{}", case["name"]);
        assert_eq!(
            grad::schemas::local_fingerprint(&questions),
            case["fingerprint"].as_str().unwrap()
        );
    }
    let questions = grad::schemas::questions_of::<Triage>().unwrap();
    assert_eq!(
        questions
            .iter()
            .map(|q| q.kind.as_str())
            .collect::<Vec<_>>(),
        ["noul", "choice", "score"]
    );
    assert_eq!(questions[2].criteria, json!(["1", "2", "3", "4", "5"]));
    assert_eq!(questions[0].to_json()["type"], "noul");
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
enum Model {
    #[serde(rename = "openai/gpt-5-mini")]
    Mini,
    #[serde(rename = "openai/gpt-5.5")]
    Full,
}

fn router_cloud(systemone_down: bool) -> impl Fn(&Recorded) -> Reply + Send + Sync + 'static {
    cloud_with(
        json!({"format": "router_bundle", "candidates": ["openai/gpt-5-mini", "openai/gpt-5.5"], "fallback_model": "openai/gpt-5.5"}),
        move |r| {
            if systemone_down {
                return Reply::json(503, json!({"error": {"message": "down"}}));
            }
            let offered = r.json()["questions"]["model"]["criteria"].clone();
            let probs: serde_json::Map<String, Value> = offered
                .as_array()
                .unwrap()
                .iter()
                .map(|m| (m.as_str().unwrap().to_string(), json!(0.9)))
                .collect();
            let choice = offered[0].as_str().unwrap().to_string();
            Reply::json(
                200,
                json!({"model": "acme/support-triage/2026-12-03-1", "answers": {"model": {"type": "choice", "choice": choice, "confidence": 0.9, "probabilities": probs}}}),
            )
        },
    )
}

#[tokio::test]
async fn typed_routers_check_their_candidates() {
    assert_eq!(
        candidates_of::<Model>(),
        Some(vec!["openai/gpt-5-mini".into(), "openai/gpt-5.5".into()])
    );
    assert_eq!(candidates_of::<String>(), None);
    let srv = MockServer::start(router_cloud(false));
    let router = client(&srv)
        .router::<Model>(
            "support-triage",
            RouterOptions::default().timeout(Duration::from_secs(2)),
        )
        .unwrap();
    let pick = router
        .select(
            &[json!({"role": "user", "content": "hi"})],
            SelectOptions {
                strict: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        (pick.model, pick.version.as_deref()),
        (Model::Mini, Some("2026-12-03-1"))
    );

    let drifted = client(&srv)
        .router::<String>(
            "acme/support-triage",
            RouterOptions::new("openai/gpt-5.5")
                .candidates(["openai/gpt-5.5", "anthropic/claude"])
                .timeout(Duration::from_secs(2)),
        )
        .unwrap();
    drifted.info(false).await.unwrap();
    let pick = drifted
        .select(
            &[json!({"role": "user", "content": "hi"})],
            SelectOptions::default(),
        )
        .await
        .unwrap();
    assert!(pick.fallback);
    let err = drifted
        .select(
            &[json!({"role": "user", "content": "hi"})],
            SelectOptions {
                strict: true,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(kind(&err), Some(ModelErrorKind::ContractMismatch));
    assert!(!drifted.check().await.unwrap().ok());
    let bad = SelectOptions {
        candidates: Some(vec!["x".into()]),
        ..Default::default()
    };
    assert!(matches!(
        drifted.select(&[json!({"role": "user"})], bad).await,
        Err(Error::InvalidInput(_))
    ));
    assert!(client(&srv)
        .router::<Model>("x", RouterOptions::new("anthropic/claude"))
        .is_err());

    let down = MockServer::start(router_cloud(true));
    let pick = client(&down)
        .router::<Model>(
            "support-triage",
            RouterOptions::default().timeout(Duration::from_secs(2)),
        )
        .unwrap()
        .select(&[json!({"role": "user"})], SelectOptions::default())
        .await
        .unwrap();
    assert_eq!((pick.model, pick.fallback), (Model::Full, true));
    let dead = MockServer::start(|_: &Recorded| Reply::problem(500, "boom", "boom"));
    let err = client(&dead)
        .router::<String>("acme/x", RouterOptions::default())
        .unwrap()
        .select(&[json!({"role": "user"})], SelectOptions::default())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("fallback"), "{err}");
}

fn deploy_api(
    format: &'static str,
    cloud: bool,
    pending: usize,
    busy: usize,
    outcome: &'static str,
    promote: u16,
) -> impl Fn(&Recorded) -> Reply + Send + Sync + 'static {
    let base_model = if format == "encoder_safetensors" {
        "baai/bge-small-en-v1.5"
    } else {
        "gradiated/linden-1"
    };
    let publishes = Arc::new(AtomicUsize::new(0));
    let promotes = Arc::new(AtomicUsize::new(0));
    move |r: &Recorded| {
        let task = task();
        match (r.method.as_str(), r.path()) {
            ("GET", "/v1/whoami") => Reply::json(
                200,
                json!({"workspace_id": WS, "workspace_name": "Acme", "auth_kind": "api_key", "deployment_mode": if cloud { "cloud" } else { "self-hosted" }}),
            ),
            ("GET", "/api/v1/credentials/current") => Reply::json(
                200,
                json!({"workspace_id": WS, "organization_slug": "acme"}),
            ),
            ("GET", "/v1/artifacts/support-triage%40latest")
            | ("GET", "/v1/artifacts/support-triage%402026-12-03-1") => Reply::json(
                200,
                json!({
                "id": "support-triage@2026-12-03-1", "name": "support-triage", "version": "2026-12-03-1", "format": format, "base_model": base_model,
                "run_id": null, "checkpoint_id": null, "size_bytes": 1, "sha256": "x", "manifest": {}, "created_at": "2026-12-03T10:00:00Z", "source": "run"}),
            ),
            ("GET", "/v1/runs/support-triage") => {
                Reply::problem(404, "run_not_found", "Run not found.")
            }
            ("POST", p) if p == format!("{task}/versions") => {
                let n = publishes.fetch_add(1, Ordering::SeqCst);
                let q = if n < pending { "pending" } else { outcome };
                Reply::json(
                    if n == 0 { 201 } else { 200 },
                    json!({"id": VERSION, "name": "2026-12-03-1", "model": "support-triage", "base_model_id": base_model, "status": "available", "is_production": false, "created_at": "x", "adapter": {}, "qualification": {"outcome": q}}),
                )
            }
            ("PUT", p) if p == format!("{task}/production") => {
                if promotes.fetch_add(1, Ordering::SeqCst) < busy {
                    Reply::problem(503, "qualification_unavailable", "busy")
                } else if promote != 200 {
                    Reply::problem(promote, "qualification_failed", "runtime refused it")
                } else {
                    Reply::json(
                        200,
                        json!({"id": "t", "name": "support-triage", "production_version_id": VERSION}),
                    )
                }
            }
            _ => Reply::problem(404, "route_not_found", "no mock route"),
        }
    }
}

#[tokio::test]
async fn deploy_publishes_waits_and_promotes() {
    let fast = || DeployOptions {
        poll_interval: Duration::from_millis(1),
        ..Default::default()
    };
    let srv = MockServer::start(deploy_api("decision_bundle", true, 2, 1, "passed", 200));
    let dep = client(&srv)
        .deploy("support-triage@latest", fast())
        .await
        .unwrap();
    assert_eq!(
        (
            dep.model.as_str(),
            dep.version.as_str(),
            dep.status.as_str(),
            dep.kind.as_str()
        ),
        ("support-triage", "2026-12-03-1", "serving", "decision")
    );
    assert_eq!(
        (dep.served_as.as_str(), dep.reference.as_str(), dep.created),
        ("acme/support-triage", "support-triage@2026-12-03-1", false)
    );
    assert_eq!(dep.info.task, dep.model);
    assert_eq!(srv.count("POST", &format!("{}/versions", task())), 3);

    let srv = MockServer::start(deploy_api("encoder_safetensors", true, 0, 0, "passed", 200));
    let dep = client(&srv)
        .deploy(
            "support-triage",
            DeployOptions {
                promote: false,
                version: Some("v1".into()),
                ..fast()
            },
        )
        .await
        .unwrap();
    assert_eq!(dep.status, "available");
    assert_eq!(dep.kind, "embedding");
    assert_eq!(
        srv.last("POST", &format!("{}/versions", task()))
            .unwrap()
            .json()["name"],
        "v1"
    );

    let srv = MockServer::start(deploy_api("decision_bundle", true, 9, 9, "passed", 200));
    let dep = client(&srv)
        .deploy(
            "support-triage@latest",
            DeployOptions {
                wait: false,
                ..fast()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        (dep.status.as_str(), dep.served_as.as_str()),
        ("pending", "acme/support-triage/2026-12-03-1")
    );
    for (pending, busy, outcome, promote, code) in [
        (0, 0, "rejected", 200, "deploy_rejected"),
        (0, 0, "passed", 409, "deploy_rejected"),
        (99, 0, "passed", 200, "deploy_timeout"),
        (0, 99, "passed", 200, "deploy_timeout"),
    ] {
        let srv = MockServer::start(deploy_api(
            "decision_bundle",
            true,
            pending,
            busy,
            outcome,
            promote,
        ));
        let err = client(&srv)
            .deploy(
                "support-triage@latest",
                DeployOptions {
                    timeout: Duration::ZERO,
                    ..fast()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(err.code(), code, "{err}");
    }
    let srv = MockServer::start(deploy_api("decision_bundle", false, 0, 0, "passed", 200));
    assert_eq!(
        client(&srv)
            .deploy("support-triage@latest", fast())
            .await
            .unwrap_err()
            .code(),
        "deploy_unavailable"
    );
    assert!(matches!(
        client(&srv).deploy(" ", fast()).await,
        Err(Error::InvalidInput(_)) | Err(Error::Model(_))
    ));
}

#[test]
fn recipes_take_the_schema_and_candidates() {
    let spec = RecipeSpec::new(RecipeKind::Decision).schema::<Triage>().unwrap();
    let questions = serde_json::to_value(spec.questions.unwrap()).unwrap();
    assert_eq!(questions["escalate"], json!({"type": "noul", "instructions": "Does this ticket need a human right now?"}));
    assert_eq!(questions["urgency"]["criteria"], json!(["1", "2", "3", "4", "5"]));
    assert_eq!(questions["urgency"]["levels"], json!([1, 2, 3, 4, 5]));
    assert_eq!(questions["category"]["criteria"], json!({"billing": null, "technical": null, "account": null}));
    let router = RecipeSpec::new(RecipeKind::Router).candidates::<Model>().unwrap();
    assert_eq!(router.models, Some(vec!["openai/gpt-5-mini".to_string(), "openai/gpt-5.5".to_string()]));
    assert!(RecipeSpec::new(RecipeKind::Router).candidates::<String>().is_err());
    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct Bad {
        /// Notes
        note: String,
    }
    assert!(RecipeSpec::new(RecipeKind::Decision).schema::<Bad>().is_err());
}

#[tokio::test]
async fn review_regressions() {
    // 2: a renumbered or reversed score scale is an error; levels are compared in order.
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Renumbered {
        /// How urgent is it?
        #[schemars(range(min = 0, max = 4))]
        urgency: u8,
    }
    let srv = MockServer::start(cloud_with(adapter(), answering));
    let check = client(&srv)
        .decision::<Renumbered>("support-triage")
        .unwrap()
        .check()
        .await
        .unwrap();
    assert!(!check.ok());
    assert!(
        check.errors[0].contains(
            r#"urgency: trained on levels ["1","2","3","4","5"], your schema's are [0,1,2,3,4]"#
        ),
        "{:?}",
        check.errors
    );
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Urgency {
        /// How urgent is it?
        #[schemars(range(min = 1, max = 5))]
        urgency: u8,
    }
    let with_levels = |levels: Value| json!({"format": "decision_bundle", "questions": {"urgency": {"type": "score", "options": ["0", "1", "2", "3", "4"], "instructions": "How urgent is it?", "criteria": ["calm", "b", "c", "d", "urgent"], "levels": levels}}});
    let reversed = MockServer::start(cloud_with(with_levels(json!([5, 4, 3, 2, 1])), answering));
    assert!(!client(&reversed)
        .decision::<Urgency>("support-triage")
        .unwrap()
        .check()
        .await
        .unwrap()
        .ok());
    let same = MockServer::start(cloud_with(with_levels(json!([1, 2, 3, 4, 5])), answering));
    let handle = client(&same).decision::<Urgency>("support-triage").unwrap();
    assert!(handle.check().await.unwrap().ok());
    assert_eq!(
        handle
            .decide(&json!("x"), DecideOptions::default())
            .await
            .unwrap()
            .data
            .unwrap()
            .urgency,
        3
    );
    let contract = client(&same)
        .model("support-triage")
        .unwrap()
        .contract(false)
        .await
        .unwrap();
    assert_eq!(
        contract.to_json()["decision"]["questions"]["urgency"]["levels"],
        json!([1, 2, 3, 4, 5])
    );

    // 3: default never hides a contract mismatch.
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Drift {
        Billing,
        Refunds,
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Drifted {
        /// Team?
        category: Drift,
    }
    let err = client(&srv)
        .decision::<Drifted>("support-triage")
        .unwrap()
        .decide(
            &json!("x"),
            DecideOptions {
                default: Some(Drifted {
                    category: Drift::Billing,
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(kind(&err), Some(ModelErrorKind::ContractMismatch));

    // 6 and 8: reserved names, and unbounded ints rejected before building the levels.
    for name in grad::schemas::RESERVED_NAMES {
        let err = grad::schemas::decision_questions(&json!({"type": "object", "properties": {name: {"type": "boolean", "description": "x"}}})).unwrap_err();
        assert_eq!(err.field.as_deref(), Some(name));
    }
    let err = grad::schemas::decision_questions(&json!({"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 1_000_000_000, "description": "N"}}})).unwrap_err();
    assert_eq!(
        err.message,
        "Field 'n': a score needs 2 to 255 levels, got 1000000001."
    );

    // 7: no fallback yet: the first select waits for metadata and falls back to the trained one.
    let slow = MockServer::start(|r: &Recorded| {
        if r.method == "GET" {
            std::thread::sleep(Duration::from_millis(120));
        }
        router_cloud(true)(r)
    });
    let pick = client(&slow)
        .router::<String>(
            "support-triage",
            RouterOptions::default().timeout(Duration::from_millis(300)),
        )
        .unwrap()
        .select(&[json!({"role": "user"})], SelectOptions::default())
        .await
        .unwrap();
    assert_eq!(
        (pick.model.as_str(), pick.fallback),
        ("openai/gpt-5.5", true)
    );

    // 12: typed per-call candidates.
    let srv = MockServer::start(router_cloud(false));
    let router = client(&srv)
        .router::<Model>(
            "support-triage",
            RouterOptions::default().timeout(Duration::from_secs(2)),
        )
        .unwrap();
    let pick = router
        .select_among(
            &[json!({"role": "user"})],
            &[Model::Full],
            SelectOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(pick.model, Model::Full);
    assert_eq!(
        srv.last("POST", "/v1/systemone").unwrap().json()["questions"]["model"]["criteria"],
        json!(["openai/gpt-5.5"])
    );

    // 10: a contract without wording reads the manifest.
    let bare = MockServer::start(move |r: &Recorded| {
        if r.path() == format!("{}/versions/{VERSION}", task()) {
            let questions = json!({"category": {"type": "choice", "options": ["billing", "technical", "account"]}});
            return Reply::json(
                200,
                json!({"id": VERSION, "name": "2026-12-03-1", "adapter": adapter(), "contract": {"kind": "decision", "decision": {"questions": questions}}}),
            );
        }
        cloud_with(adapter(), answering)(r)
    });
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Category {
        /// Which team should handle it?
        category: Team,
    }
    client(&bare)
        .decision::<Category>("support-triage")
        .unwrap()
        .decide(&json!("x"), DecideOptions::default())
        .await
        .unwrap();
    assert_eq!(
        bare.last("POST", "/v1/systemone").unwrap().json()["questions"]["category"]["instructions"],
        "Which team should handle it? (trained)"
    );
}

#[tokio::test]
async fn recheck_regressions() {
    fn mood(criteria: Value, levels: Option<Value>) -> Value {
        let n = criteria.as_array().unwrap().len();
        let mut q = json!({"type": "score", "options": (0..n).map(|i| i.to_string()).collect::<Vec<_>>(), "instructions": "How upset?", "criteria": criteria});
        if let Some(levels) = levels {
            q["levels"] = levels;
        }
        json!({"format": "decision_bundle", "questions": {"mood": q}})
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Level {
        Low,
        Mid,
        High,
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Ordinal {
        /// How upset?
        #[schemars(extend("x-grad-ordinal" = true))]
        mood: Level,
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct Described {
        /// How upset?
        #[schemars(extend("x-grad-ordinal" = true, "x-grad-options" = {"low": "Calm", "mid": "Annoyed", "high": "Furious"}))]
        mood: Level,
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct ZeroBased {
        /// How upset?
        #[schemars(range(min = 0, max = 2))]
        mood: u8,
    }
    #[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
    struct OneBased {
        /// How upset?
        #[schemars(range(min = 1, max = 3))]
        mood: u8,
    }
    async fn ok<T: schemars::JsonSchema + serde::de::DeserializeOwned + Serialize + Clone>(
        adapter: Value,
    ) -> (bool, Vec<String>) {
        let srv = MockServer::start(cloud_with(adapter, answering));
        let check = client(&srv)
            .decision::<T>("support-triage")
            .unwrap()
            .check()
            .await
            .unwrap();
        (check.ok(), check.errors.clone())
    }
    // 1: a reversed text scale is an error, and so is a partly described numeric scale that's shifted.
    let (reversed, errors) = ok::<Ordinal>(mood(json!(["high", "mid", "low"]), None)).await;
    assert!(!reversed);
    assert!(errors[0].contains(r#"mood: trained on levels ["high","mid","low"], your schema's are ["low","mid","high"]"#), "{errors:?}");
    assert!(
        !ok::<Ordinal>(mood(json!(["calm", "annoyed", "furious"]), None))
            .await
            .0
    );
    assert!(
        ok::<Ordinal>(mood(json!(["low", "mid", "high"]), None))
            .await
            .0
    );
    assert!(
        ok::<Described>(mood(json!(["Calm", "Annoyed", "Furious"]), None))
            .await
            .0
    );
    assert!(
        !ok::<Described>(mood(json!(["Furious", "Annoyed", "Calm"]), None))
            .await
            .0
    );
    let (shifted, errors) = ok::<ZeroBased>(mood(json!(["1 - calm", "2", "3"]), None)).await;
    assert!(!shifted);
    assert!(
        errors[0]
            .contains(r#"mood: trained on levels ["1 - calm","2","3"], your schema's are [0,1,2]"#),
        "{errors:?}"
    );
    assert!(
        ok::<OneBased>(mood(json!(["1 - calm", "2", "3: furious"]), None))
            .await
            .0
    );
    assert!(
        ok::<ZeroBased>(mood(json!(["0 issues", "1-2 issues", "3+ issues"]), None))
            .await
            .0
    );
    assert!(ok::<ZeroBased>(mood(json!([0, 1, 2]), None)).await.0);

    // 4: malformed levels are an error, not dropped.
    for levels in [json!([1, 2]), json!("123"), json!([1, 2, 3, 4])] {
        let srv = MockServer::start(cloud_with(
            mood(json!(["a", "b", "c"]), Some(levels.clone())),
            answering,
        ));
        let err = client(&srv)
            .model("support-triage")
            .unwrap()
            .contract(false)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("malformed levels"),
            "{levels}: {err}"
        );
    }

    // 6: an exclusive bound at i64::MAX doesn't overflow (it's no bound).
    let err = grad::schemas::decision_questions(&json!({"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "exclusiveMaximum": i64::MIN, "description": "N"}}})).unwrap_err();
    assert_eq!(err.field.as_deref(), Some("n"));
    let err = grad::schemas::decision_questions(&json!({"type": "object", "properties": {"n": {"type": "integer", "exclusiveMinimum": i64::MAX, "maximum": 3, "description": "N"}}})).unwrap_err();
    assert_eq!(err.field.as_deref(), Some("n"));
}
