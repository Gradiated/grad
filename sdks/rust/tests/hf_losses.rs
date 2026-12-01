mod support;

use grad::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use support::mock::{MockServer, Reply};

fn client(url: &str) -> Client {
    Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(url)
        .api_key("grad_test_key")
        .retry_base_delay(Duration::from_millis(5))
        .build()
        .unwrap()
}

#[test]
fn hf_column_mapping_supports_all_expanded_fields_and_dotted_paths() {
    let mut cols = HfColumnMapping::default();
    assert!(cols.is_empty());
    for (k, v) in [
        ("messages", "data.messages"),
        ("system", "data.system"),
        ("prompt", "data.question"),
        ("completion", "data.completion"),
        ("input", "data.input"),
        ("output", "data.output"),
        ("chosen", "prefs.chosen"),
        ("rejected", "prefs.rejected"),
        ("answer", "eval.answer"),
        ("expected_output", "eval.expected"),
        ("tools", "meta.tools"),
        ("query", "ret.query"),
        ("positive", "ret.pos"),
        ("negatives", "ret.negs"),
        ("scores", "rm.scores"),
        ("label", "rm.label"),
        ("id", "meta.id"),
        ("group_id", "meta.group_id"),
        ("session_id", "meta.session_id"),
    ] {
        cols.set(k, v.to_string()).unwrap();
    }
    assert!(!cols.is_empty());
    assert_eq!(cols.system.as_deref(), Some("data.system"));
    assert_eq!(cols.expected_output.as_deref(), Some("eval.expected"));
    assert_eq!(cols.label.as_deref(), Some("rm.label"));
    assert_eq!(cols.group_id.as_deref(), Some("meta.group_id"));
    assert!(cols.set("unknown_col", "x".into()).is_err());
}

#[tokio::test]
async fn promoted_losses_and_ref_logprobs_wire_round_trip() {
    let seq = Arc::new(AtomicI64::new(0));
    let seq_c = Arc::clone(&seq);
    let srv = MockServer::start(move |req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/trainers") => Reply::json(
            202,
            json!({
                "id": "trn_p",
                "name": "trn_p",
                "model": "qwen/qwen3-8b",
                "mode": "train",
                "adapter": { "kind": "lora", "rank": 32, "alpha": 32 },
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
                "usage": { "tokens": 0, "cost_usd": 0.0 },
                "created_at": "2026-12-01T00:00:00Z"
            }),
        ),
        ("POST", "/v1/trainers/trn_p/forward_backward") => {
            let s = seq_c.fetch_add(1, Ordering::SeqCst) + 1;
            Reply::json(
                202,
                json!({
                    "id": format!("op_{s}"),
                    "seq": s,
                    "type": "forward_backward",
                    "status": "done",
                    "result": {
                        "type": "forward_backward",
                        "loss": 0.4,
                        "loss_sum": 0.8,
                        "weight_sum": 2.0,
                        "metrics": {
                            "tokens": 6,
                            "trained_tokens": 4,
                            "token_accuracy": 0.75,
                            "preference_accuracy": 1.0,
                            "kl_ref": 0.05
                        }
                    }
                }),
            )
        }
        other => panic!("unexpected {other:?}"),
    });

    let c = client(&srv.url);
    let trainer = c
        .trainers()
        .create("qwen/qwen3-8b", &TrainerOptions::new(5.0))
        .await
        .unwrap();

    let d = Datum::tokens(vec![1, 2, 3])
        .weights(vec![0.0, 1.0, 1.0])
        .ref_logprobs(vec![0.0, -0.5, -1.0])
        .advantages(vec![0.0, 1.0, 1.0]);

    let cases = vec![
        (
            Loss::Simpo {
                scale: Some(0.5),
                beta: Some(2.5),
                gamma: Some(0.4),
            },
            "simpo",
        ),
        (
            Loss::Orpo {
                scale: None,
                beta: Some(0.15),
            },
            "orpo",
        ),
        (
            Loss::Kto {
                scale: None,
                beta: Some(0.1),
                desirable_weight: Some(1.2),
                undesirable_weight: Some(0.8),
            },
            "kto",
        ),
        (
            Loss::Npo {
                scale: None,
                beta: Some(0.2),
            },
            "npo",
        ),
        (
            Loss::KlAnchor {
                scale: None,
                beta: Some(0.3),
                mode: Some("mse"),
            },
            "kl_anchor",
        ),
    ];

    for (loss, expected_type) in cases {
        let out = trainer
            .forward_backward(&[d.clone(), d.clone()], loss)
            .await
            .unwrap()
            .result()
            .await
            .unwrap();
        assert_eq!(out.metrics.preference_accuracy, Some(1.0));
        let last = srv.requests().last().unwrap().clone();
        let body: Value = serde_json::from_slice(&last.body).unwrap();
        assert_eq!(body["loss"]["type"], expected_type);
        assert!(body["data"][0].get("ref_logprobs").is_some());
    }
}
