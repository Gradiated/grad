mod support;

use grad::*;
use serde_json::{json, Map, Value};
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

#[tokio::test]
async fn stable_reinforce_sampling_client_and_checkpoint_update() {
    assert_eq!(ImportSourceBenchmark::Math500.as_str(), "math500");
    assert_eq!(ImportSourceBenchmark::Ifeval.as_str(), "ifeval");
    assert_eq!(
        EvalRubricItemValidator::MathEquivalence.as_str(),
        "math_equivalence"
    );
    assert_eq!(EvalRubricItemValidator::Ifeval.as_str(), "ifeval");

    let tok = int32_tensor(&[1, 2, 3]);
    let lp = float32_tensor(&[0.0, -0.5, -0.4]);
    let srv = MockServer::start(move |req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/trainers") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let mode = body.get("mode").and_then(Value::as_str).unwrap_or("train");
            let id = if mode == "sample" {
                "trn_smp"
            } else {
                "trn_sr"
            };
            Reply::json(
                202,
                json!({
                    "id": id,
                    "name": id,
                    "model": "qwen/qwen3-32b",
                    "mode": mode,
                    "adapter": { "kind": "lora", "rank": 32, "alpha": 32 },
                    "status": "ready",
                    "step": 0,
                    "next_seq": 1,
                    "pending_ops": 0,
                    "closing": false,
                    "max_cost_usd": 2.0,
                    "reserved_cost_usd": 0.0,
                    "price_per_million_tokens": 1.0,
                    "idle_timeout_s": 300,
                    "max_seq_len": 4096,
                    "usage": { "tokens": 10, "prompt_tokens": 4, "sampled_tokens": 6, "cost_usd": 1e-5 },
                    "console_url": format!("https://console.test/trainers/{id}"),
                    "created_at": "2026-11-30T00:00:00Z"
                }),
            )
        }
        ("POST", "/v1/trainers/trn_sr/forward_backward") => Reply::json(
            202,
            json!({
                "id": "op_1",
                "seq": 1,
                "type": "forward_backward",
                "status": "done",
                "result": {
                    "type": "forward_backward",
                    "loss": -0.25,
                    "loss_sum": -0.75,
                    "weight_sum": 3.0,
                    "metrics": {
                        "tokens": 4,
                        "trained_tokens": 3,
                        "token_accuracy": 0.8,
                        "entropy": 1.21,
                        "clip_fraction": 0.11
                    }
                }
            }),
        ),
        ("GET", "/v1/trainers/trn_smp") => Reply::json(
            200,
            json!({
                "id": "trn_smp",
                "name": "trn_smp",
                "model": "qwen/qwen3-32b",
                "mode": "sample",
                "adapter": { "kind": "lora", "rank": 32, "alpha": 32 },
                "status": "ready",
                "step": 0,
                "next_seq": 1,
                "pending_ops": 0,
                "closing": false,
                "max_cost_usd": 2.0,
                "reserved_cost_usd": 0.0,
                "price_per_million_tokens": 1.0,
                "idle_timeout_s": 300,
                "max_seq_len": 4096,
                "usage": { "tokens": 10, "prompt_tokens": 4, "sampled_tokens": 6, "cost_usd": 1e-5 },
                "console_url": "https://console.test/trainers/trn_smp",
                "created_at": "2026-11-30T00:00:00Z"
            }),
        ),
        ("POST", "/v1/trainers/trn_smp/sample") => Reply::json(
            202,
            json!({
                "id": "op_1",
                "seq": 1,
                "type": "sample",
                "status": "done",
                "result": {
                    "type": "sample",
                    "results": [{
                        "prompt_tokens": tok,
                        "reset": false,
                        "samples": [{ "tokens": tok, "logprobs": lp, "text": "hi", "finish_reason": "stop" }]
                    }]
                }
            }),
        ),
        ("POST", "/v1/trainers/trn_smp/forward") => Reply::json(
            202,
            json!({
                "id": "op_2",
                "seq": 2,
                "type": "forward",
                "status": "done",
                "result": { "type": "forward", "logprobs": [lp] }
            }),
        ),
        ("POST", "/v1/trainers/trn_smp/render") => Reply::json(
            202,
            json!({
                "id": "op_3",
                "seq": 3,
                "type": "render",
                "status": "done",
                "result": {
                    "type": "render",
                    "data": [{ "tokens": tok, "weights": lp, "truncated": false }]
                }
            }),
        ),
        ("POST", "/v1/trainers/trn_smp/snapshot") => Reply::json(
            202,
            json!({
                "id": "op_4",
                "seq": 4,
                "type": "snapshot",
                "status": "done",
                "result": { "type": "snapshot", "snapshot": { "seq": 4, "step": 0, "status": "live" } }
            }),
        ),
        ("GET", "/v1/trainers/trn_smp/snapshots") => Reply::json(
            200,
            json!({ "data": [{ "seq": 4, "step": 0, "status": "live" }] }),
        ),
        ("POST", "/v1/trainers/trn_smp/close") => Reply::json(
            200,
            json!({
                "id": "trn_smp",
                "name": "trn_smp",
                "model": "qwen/qwen3-32b",
                "mode": "sample",
                "adapter": { "kind": "lora", "rank": 32, "alpha": 32 },
                "status": "closed",
                "step": 0,
                "next_seq": 5,
                "pending_ops": 0,
                "closing": false,
                "max_cost_usd": 2.0,
                "reserved_cost_usd": 0.0,
                "price_per_million_tokens": 1.0,
                "idle_timeout_s": 300,
                "max_seq_len": 4096,
                "created_at": "2026-11-30T00:00:00Z"
            }),
        ),
        ("PATCH", "/v1/checkpoints/ckpt_1") => Reply::json(
            200,
            json!({
                "id": "ckpt_1",
                "run_id": "run_1",
                "step": 5,
                "expires_at": null,
                "metadata": { "stage": "kept" },
                "console_url": "https://console.test/artifacts?checkpoint=ckpt_1"
            }),
        ),
        _ => Reply::problem(404, "not_found", req.path()),
    });

    let c = client(&srv.url);
    let tr = c
        .trainers()
        .create("qwen/qwen3-8b", &TrainerOptions::new(1.0))
        .await
        .unwrap();
    assert_eq!(tr.trainer().mode, TrainerMode::Train);
    assert_eq!(
        tr.trainer().console_url.as_deref(),
        Some("https://console.test/trainers/trn_sr")
    );

    let datum = Datum::tokens(vec![1, 2, 3, 4])
        .weights(vec![0.0, 1.0, 1.0, 1.0])
        .sampling_logprobs(vec![0.0, -1.0, -1.0, -1.0])
        .advantages(vec![0.0, 0.5, 0.5, 0.5]);
    let fb = tr
        .forward_backward(
            &[datum],
            Loss::StableReinforce {
                scale: Some(0.5),
                clip_low: Some(0.15),
                clip_high: Some(0.3),
                kl_coef: Some(0.04),
            },
        )
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(fb.metrics.entropy, Some(1.21));
    assert_eq!(fb.metrics.clip_fraction, Some(0.11));

    let mut sampler = c
        .open_sampler("qwen/qwen3-32b", &TrainerOptions::new(2.0))
        .await
        .unwrap();
    assert_eq!(sampler.trainer().mode, TrainerMode::Sample);
    assert_eq!(sampler.session().trainer().id, "trn_smp");
    sampler.refresh().await.unwrap();
    let s = sampler
        .sample(&[Prompt::Tokens(vec![1, 2, 3])], &SampleOptions::new(4))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(s[0].samples[0].text, "hi");
    let f = sampler
        .forward(&[Datum::tokens(vec![1, 2, 3])], "current")
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(f.logprobs.len(), 1);
    let r = sampler
        .render(&[Datum::chat(vec![ChatMessage {
            role: ChatMessageRole::User,
            content: Some(json!("hi")),
            ..Default::default()
        }])])
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(r.len(), 1);
    let snap = sampler.snapshot().await.unwrap();
    assert_eq!(snap.step().await.unwrap(), 0);
    assert_eq!(sampler.snapshots().await.unwrap().len(), 1);
    sampler.close(false).await.unwrap();

    // open_sampler_from_checkpoint
    let from_ck = c
        .trainers()
        .open_sampler_from_checkpoint("ckpt_1", &TrainerOptions::new(1.0))
        .await
        .unwrap();
    assert_eq!(from_ck.trainer().mode, TrainerMode::Sample);

    // Checkpoints::update validation & PATCH
    assert!(c
        .checkpoints()
        .update("ckpt_1", &CheckpointUpdate::default())
        .await
        .is_err());
    let mut meta = Map::new();
    meta.insert("stage".into(), json!("kept"));
    let updated = c
        .checkpoints()
        .update(
            "ckpt_1",
            &CheckpointUpdate {
                ttl_s: Some(None),
                metadata: Some(meta),
            },
        )
        .await
        .unwrap();
    assert_eq!(updated.expires_at, None);
    assert_eq!(
        updated.console_url.as_deref(),
        Some("https://console.test/artifacts?checkpoint=ckpt_1")
    );
}
