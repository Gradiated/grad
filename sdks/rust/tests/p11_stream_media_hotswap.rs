mod support;

use grad::*;
use serde_json::{json, Value};
use std::time::Duration;
use support::mock::{MockServer, Reply};

const PNG_BYTES: &[u8] = &[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00];
const WAV_BYTES: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt ";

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
async fn media_upload_get_and_refs() {
    let img_id = format!("med_{}", "a".repeat(24));
    let aud_id = format!("med_{}", "b".repeat(24));
    let img_id_srv = img_id.clone();
    let aud_id_srv = aud_id.clone();

    let srv = MockServer::start(move |req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/media") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let id = if body["kind"] == "audio" {
                &aud_id_srv
            } else {
                &img_id_srv
            };
            Reply::json(
                201,
                json!({
                    "id": id,
                    "kind": body["kind"],
                    "mime": body["mime"],
                    "size_bytes": 16,
                    "sha256": "0".repeat(64),
                    "created_at": "2026-01-01T00:00:00Z"
                }),
            )
        }
        ("GET", p) if p == format!("/v1/media/{img_id_srv}") => Reply::json(
            200,
            json!({
                "id": img_id_srv,
                "kind": "image",
                "mime": "image/png",
                "size_bytes": 10,
                "sha256": "0".repeat(64),
                "created_at": "2026-01-01T00:00:00Z"
            }),
        ),
        _ => Reply::json(404, json!({ "detail": "not found" })),
    });

    let c = client(&srv.url);
    let img = c.media().upload_bytes(PNG_BYTES, None).await.unwrap();
    assert_eq!(img.id, img_id);
    assert_eq!(img.kind, MediaItemKind::Image);

    let aud = c.media().upload_bytes(WAV_BYTES, None).await.unwrap();
    assert_eq!(aud.id, aud_id);
    assert_eq!(aud.kind, MediaItemKind::Audio);

    let got = c.media().get(&img_id).await.unwrap();
    assert_eq!(got.id, img_id);

    assert!(c.media().upload_bytes(&[], None).await.is_err());
    assert!(c
        .media()
        .upload_bytes(b"notwav", Some("audio/wav"))
        .await
        .is_err());

    let items = extract_media(&[ChatMessage {
        role: ChatMessageRole::User,
        content: Some(json!([
            media_image_part(&img_id),
            media_audio_part(&aud_id)
        ])),
        ..Default::default()
    }]);
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].media_id.as_deref(), Some(img_id.as_str()));
    assert_eq!(items[1].media_id.as_deref(), Some(aud_id.as_str()));
}

#[tokio::test]
async fn sample_stream_and_hotswap_weights() {
    let final_op = json!({
        "id": "op_stream1",
        "seq": 1,
        "type": "sample",
        "status": "done",
        "result": {
            "type": "sample",
            "results": [{
                "prompt_tokens": int32_tensor(&[1, 2]),
                "reset": false,
                "samples": [{
                    "tokens": int32_tensor(&[10, 11]),
                    "logprobs": float32_tensor(&[-0.1, -0.2]),
                    "text": "Hello",
                    "finish_reason": "stop"
                }]
            }]
        },
        "usage": { "tokens": 4, "cost_usd": 0.001 }
    });
    let final_op_list = final_op.clone();

    let srv = MockServer::start(move |req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/trainers") => Reply::json(
            202,
            json!({
                "id": "trn_stream1",
                "name": "sampler",
                "model": "test/tiny-qwen3",
                "mode": "sample",
                "modalities": ["text"],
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
                "max_seq_len": 32768
            }),
        ),
        ("POST", "/v1/trainers/trn_stream1/sample") => Reply::json(
            202,
            json!({
                "id": "op_stream1",
                "seq": 1,
                "type": "sample",
                "status": "queued",
                "usage": { "tokens": 0, "cost_usd": 0.0 }
            }),
        ),
        ("GET", "/v1/trainers/trn_stream1/ops/op_stream1/stream") => {
            let sse = [
                "id: 1732971234567-0",
                "event: delta",
                r#"data: {"index":0,"delta_tokens":[10],"delta_text":"Hel","delta_logprobs":[-0.1]}"#,
                "",
                "id: 1732971234567-0",
                "event: delta",
                r#"data: {"index":0,"delta_tokens":[10],"delta_text":"Hel","delta_logprobs":[-0.1]}"#,
                "",
                "id: 1732971234567-1",
                "event: delta",
                r#"data: {"index":0,"delta_tokens":[11],"delta_text":"lo","delta_logprobs":[-0.2],"done":true}"#,
                "",
                "event: done",
                r#"data: {"id":"op_stream1","status":"done"}"#,
                "",
                "",
            ]
            .join("\n");
            Reply::bytes(
                200,
                vec![("content-type", "text/event-stream".into())],
                sse.into_bytes(),
            )
        }
        ("GET", "/v1/trainers/trn_stream1/ops") => {
            Reply::json(200, json!({ "data": [final_op_list] }))
        }
        _ => Reply::json(404, json!({ "detail": "not found" })),
    });

    let c = client(&srv.url);
    let sampler = c
        .open_sampler("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let mut opts = SampleOptions::new(8);
    opts.weights = Some("checkpoint:ckpt_1".into());
    let mut stream = sampler
        .sample_stream(&[Prompt::Tokens(vec![1, 2])], &opts)
        .await
        .unwrap();

    let mut text = String::new();
    let mut count = 0usize;
    while let Some(delta) = stream.next_delta().await.unwrap() {
        text.push_str(&delta.text);
        count += 1;
    }
    let groups = stream.result().await.unwrap();
    assert_eq!(count, 2);
    assert_eq!(text, "Hello");
    assert_eq!(groups[0].samples[0].text, "Hello");

    let recorded = srv.requests();
    let sample_req = recorded
        .iter()
        .find(|r| r.method == "POST" && r.path() == "/v1/trainers/trn_stream1/sample")
        .unwrap();
    let body: Value = serde_json::from_slice(&sample_req.body).unwrap();
    assert_eq!(body["weights"], "checkpoint:ckpt_1");
    assert_eq!(body["stream"], true);
}

#[tokio::test]
async fn train_multimodal_projector_create_and_resume_guard() {
    let srv = MockServer::start(|req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/trainers") => Reply::json(
            202,
            json!({
                "id": "trn_proj1",
                "name": "mm-proj",
                "model": "qwen/qwen3.5-4b",
                "mode": "train",
                "modalities": ["text", "image"],
                "adapter": {
                    "kind": "lora",
                    "rank": 16,
                    "alpha": 32,
                    "train_multimodal_projector": true
                },
                "status": "ready",
                "step": 0,
                "next_seq": 1,
                "pending_ops": 0,
                "closing": false,
                "max_cost_usd": 5.0,
                "reserved_cost_usd": 0.0,
                "price_per_million_tokens": 1.0,
                "idle_timeout_s": 300,
                "max_seq_len": 32768
            }),
        ),
        _ => Reply::json(404, json!({ "detail": "not found" })),
    });

    let c = client(&srv.url);
    let mut opts = TrainerOptions::new(5.0);
    opts.lora = Some((16, 32));
    opts.train_multimodal_projector = Some(true);

    let trainer = c.trainers().create("qwen/qwen3.5-4b", &opts).await.unwrap();
    assert_eq!(
        trainer.trainer().adapter.train_multimodal_projector,
        Some(true)
    );

    let recorded = srv.requests();
    let body: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    assert_eq!(body["adapter"]["train_multimodal_projector"], true);

    assert!(c.trainers().resume("ckpt_1", &opts).await.is_err());

    let adapter_spec = AdapterSpec {
        kind: AdapterSpecKind::Lora,
        rank: Some(16),
        alpha: Some(32),
        train_multimodal_projector: Some(true),
        ..Default::default()
    };
    let wire = serde_json::to_value(&adapter_spec).unwrap();
    assert_eq!(wire["train_multimodal_projector"], true);
}

#[tokio::test]
async fn trainer_endpoint_and_session_trajectories() {
    let tid = "trn_ep_rs";
    let srv = MockServer::start(move |req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/trainers") => Reply::json(
            202,
            json!({
                "id": tid,
                "name": "ep",
                "model": "test/tiny-qwen3",
                "mode": "train",
                "modalities": ["text"],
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
                "max_seq_len": 32768
            }),
        ),
        ("POST", "/v1/trainers/trn_ep_rs/endpoint-tokens") => Reply::json(
            201,
            json!({
                "token": "grad_ep_rs_token",
                "expires_at": "2026-12-02T00:00:00Z",
                "trainer_id": tid,
                "snapshot_seq": null,
                "openai_base_url": "/v1/trainers/trn_ep_rs/openai/v1",
                "anthropic_base_url": "/v1/trainers/trn_ep_rs/anthropic"
            }),
        ),
        ("GET", "/v1/trainers/trn_ep_rs/sessions/ep-1/trajectories") => Reply::json(
            200,
            json!({
                "data": [{
                    "rollout_id": "ep-1",
                    "session_id": "ep-1",
                    "messages": [
                        { "role": "user", "content": "hi" },
                        { "role": "assistant", "content": "hello" }
                    ],
                    "segments": [{
                        "tokens": grad::int32_tensor(&[1, 2, 10]),
                        "weights": grad::float32_tensor(&[0.0, 0.0, 1.0]),
                        "sampling_logprobs": grad::float32_tensor(&[0.0, 0.0, -0.25]),
                        "turn_ids": grad::int32_tensor(&[-1, -1, 0])
                    }],
                    "turns": 1,
                    "finish_reason": "done",
                    "policy": { "trainer_id": tid },
                    "sampling": { "temperature": 0.7 },
                    "usage": { "prompt_tokens": 2, "completion_tokens": 1, "cost_usd": 0.001 },
                    "metrics": { "resets": 0.0 }
                }]
            }),
        ),
        ("DELETE", "/v1/trainers/trn_ep_rs/sessions/ep-1") => {
            Reply::json(200, json!({ "cleared": 1 }))
        }
        _ => Reply::json(404, json!({ "detail": "not found" })),
    });

    let c = client(&srv.url);
    let trainer = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let ep = trainer
        .endpoint(&grad::EndpointOptions {
            ttl_s: Some(900),
            thinking: Some("on".into()),
            preserve_thinking: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(ep.api_key, "grad_ep_rs_token");
    assert!(ep.openai_base_url.ends_with("/v1/trainers/trn_ep_rs/openai/v1"));
    assert!(ep.anthropic_base_url.ends_with("/v1/trainers/trn_ep_rs/anthropic"));

    let trajs = trainer.trajectories(Some("ep-1")).await.unwrap();
    assert_eq!(trajs.len(), 1);
    assert_eq!(trajs[0].segments[0].tokens, vec![1, 2, 10]);
    assert_eq!(trajs[0].segments[0].weights, vec![0.0, 0.0, 1.0]);
    assert_eq!(trajs[0].segments[0].turn_ids, vec![-1, -1, 0]);
    assert_eq!(trainer.clear_sessions(Some("ep-1")).await.unwrap(), 1);
}
