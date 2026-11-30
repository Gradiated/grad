mod support;

use grad::*;
use serde_json::{json, Value};
use std::time::Duration;
use support::mock::{MockServer, Reply};

const PNG_BYTES: &[u8] = &[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00];
const JPEG_BYTES: &[u8] = &[0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10];
const WEBP_BYTES: &[u8] = b"RIFF\x10\x00\x00\x00WEBP";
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

#[test]
fn multimodal_part_builders_and_extract() {
    let png = image_part(PNG_BYTES, None).unwrap();
    assert!(png["image_url"]["url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    let jpg = image_part(JPEG_BYTES, None).unwrap();
    assert!(jpg["image_url"]["url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/jpeg;base64,"));

    let webp = image_part(WEBP_BYTES, None).unwrap();
    assert!(webp["image_url"]["url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/webp;base64,"));

    assert!(image_part(JPEG_BYTES, Some("image/jpg")).is_ok());
    assert!(image_part(&[], None).is_err());
    assert!(image_part(&[1, 2, 3, 4], None).is_err());
    assert!(image_part(PNG_BYTES, Some("image/gif")).is_err());

    let wav = audio_part(WAV_BYTES).unwrap();
    assert_eq!(wav["type"], "input_audio");
    assert_eq!(wav["input_audio"]["format"], "wav");
    assert!(audio_part(b"ID3notwav").is_err());

    let dir = std::env::temp_dir().join(format!("grad-mm-rust-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let png_path = dir.join("tiny.png");
    let wav_path = dir.join("tiny.wav");
    std::fs::write(&png_path, PNG_BYTES).unwrap();
    std::fs::write(&wav_path, WAV_BYTES).unwrap();
    assert!(image_part_from_file(&png_path, None).is_ok());
    assert!(image_part_from_file(dir.join("missing.png"), None).is_err());
    assert!(audio_part_from_file(&wav_path).is_ok());
    assert!(audio_part_from_file(dir.join("missing.wav")).is_err());
    let _ = std::fs::remove_dir_all(&dir);

    let msgs = vec![
        ChatMessage {
            role: ChatMessageRole::System,
            content: Some(json!("helpful")),
            ..Default::default()
        },
        ChatMessage {
            role: ChatMessageRole::User,
            content: Some(json!([
                { "type": "text", "text": "describe" },
                png,
                wav
            ])),
            ..Default::default()
        },
    ];
    let items = extract_media(&msgs);
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].kind, MediaItemKind::Image);
    assert_eq!(items[0].mime, MediaItemMime::ImagePng);
    assert_eq!(items[1].kind, MediaItemKind::Audio);
    assert_eq!(items[1].mime, MediaItemMime::AudioWav);
}

#[tokio::test]
async fn multimodal_trainer_sample_render_and_forward_backward() {
    let png = image_part(PNG_BYTES, None).unwrap();
    let want_media = extract_media(&[ChatMessage {
        role: ChatMessageRole::User,
        content: Some(json!([png.clone()])),
        ..Default::default()
    }]);
    let want_media_srv = want_media.clone();

    let srv = MockServer::start(move |req| match (req.method.as_str(), req.path()) {
        ("POST", "/v1/trainers") => Reply::json(
            202,
            json!({
                "id": "trn_mm",
                "name": "mm",
                "model": "qwen/qwen3.5-2b",
                "modalities": ["text", "image"],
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
                "created_at": "2026-11-30T00:00:00Z"
            }),
        ),
        ("POST", "/v1/trainers/trn_mm/render") => Reply::json(
            202,
            json!({
                "id": "op_1",
                "seq": 1,
                "type": "render",
                "status": "done",
                "result": {
                    "type": "render",
                    "data": [{
                        "tokens": int32_tensor(&[1, 2, 3]),
                        "weights": float32_tensor(&[0.0, 0.0, 1.0]),
                        "truncated": false,
                        "media": want_media_srv
                    }]
                }
            }),
        ),
        ("POST", "/v1/trainers/trn_mm/sample") => Reply::json(
            202,
            json!({
                "id": "op_2",
                "seq": 2,
                "type": "sample",
                "status": "done",
                "result": {
                    "type": "sample",
                    "results": [{
                        "prompt_tokens": int32_tensor(&[1, 2]),
                        "reset": false,
                        "samples": [{
                            "tokens": int32_tensor(&[3, 4]),
                            "logprobs": float32_tensor(&[-0.1, -0.2]),
                            "text": "cat",
                            "finish_reason": "stop"
                        }]
                    }]
                }
            }),
        ),
        ("POST", "/v1/trainers/trn_mm/forward_backward") => Reply::json(
            202,
            json!({
                "id": "op_3",
                "seq": 3,
                "type": "forward_backward",
                "status": "done",
                "result": {
                    "type": "forward_backward",
                    "loss": 0.4,
                    "loss_sum": 0.8,
                    "weight_sum": 2.0,
                    "metrics": { "tokens": 4, "trained_tokens": 2, "token_accuracy": 1.0 }
                }
            }),
        ),
        ("POST", "/v1/trainers/trn_mm/snapshot") => Reply::json(
            202,
            json!({
                "id": "op_4",
                "seq": 4,
                "type": "snapshot",
                "status": "done",
                "result": { "type": "snapshot", "snapshot": { "seq": 4, "step": 0 } }
            }),
        ),
        ("POST", "/v1/trainers/trn_mm/snapshots/4/sample") => Reply::json(
            202,
            json!({
                "id": "op_lane_1",
                "seq": null,
                "type": "sample",
                "status": "done",
                "result": {
                    "type": "sample",
                    "results": [{
                        "prompt_tokens": int32_tensor(&[10, 11]),
                        "reset": false,
                        "samples": [{
                            "tokens": int32_tensor(&[12]),
                            "logprobs": float32_tensor(&[-0.2]),
                            "text": "ok",
                            "finish_reason": "stop"
                        }]
                    }]
                }
            }),
        ),
        other => panic!("unexpected request: {other:?}"),
    });

    let c = client(&srv.url);
    let tr = c
        .trainers()
        .create("qwen/qwen3.5-2b", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    assert_eq!(tr.modalities, vec![Modality::Text, Modality::Image]);

    let rendered = tr
        .render(&[Datum::chat(vec![
            ChatMessage {
                role: ChatMessageRole::User,
                content: Some(json!([png.clone()])),
                ..Default::default()
            },
            ChatMessage {
                role: ChatMessageRole::Assistant,
                content: Some(json!("cat")),
                ..Default::default()
            },
        ])])
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(rendered[0].media, want_media);

    let sampled = tr
        .sample(
            &[Prompt::chat(vec![ChatMessage {
                role: ChatMessageRole::User,
                content: Some(json!([png])),
                ..Default::default()
            }])],
            &SampleOptions::new(16),
        )
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(sampled[0].media, want_media);

    let datum = Datum::from_sample_group(&sampled[0], &sampled[0].samples[0]);
    assert_eq!(datum.media.as_deref(), Some(want_media.as_slice()));
    tr.forward_backward(&[datum], Loss::CrossEntropy { scale: None })
        .await
        .unwrap()
        .result()
        .await
        .unwrap();

    let snap = tr.snapshot().await.unwrap();
    let lane_groups = snap
        .sample(
            &[Prompt::tokens_with_media(vec![10, 11], want_media.clone())],
            &SnapshotSampleOptions::new(8),
        )
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(lane_groups[0].media, want_media);

    let reqs = srv.requests();
    let fb_req = reqs
        .iter()
        .find(|r| r.path() == "/v1/trainers/trn_mm/forward_backward")
        .unwrap();
    let fb_body: Value = serde_json::from_slice(&fb_req.body).unwrap();
    assert_eq!(fb_body["data"][0]["media"].as_array().unwrap().len(), 1);
}
