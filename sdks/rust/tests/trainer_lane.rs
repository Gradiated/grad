//! Phase 2 trainer wire: RL losses, datum fields and temperature in the bodies; a snapshot, its
//! sample lane (request_key, deadline_s, continue prompts) resolved through ops/wait; release.

mod support;

use grad::*;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use support::mock::{MockServer, Recorded, Reply};

const TID: &str = "trn_0123456789abcdef01234567";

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

fn trainer(next_seq: i64) -> Value {
    json!({"id": TID, "name": "t", "model": "test/tiny-qwen3", "adapter": {"kind": "lora", "rank": 8, "alpha": 16}, "status": "ready", "step": 0,
        "next_seq": next_seq, "pending_ops": 0, "usage": {"tokens": 0, "cost_usd": 0.0}, "max_cost_usd": 5.0, "reserved_cost_usd": 0.0,
        "price_per_million_tokens": 0.5, "idle_timeout_s": 300, "max_seq_len": 8192, "last_checkpoint": null, "created_at": "2026-11-29T12:00:00.000Z"})
}

#[derive(Default)]
struct State {
    next_seq: i64,
    samples: Vec<(String, Value, bool)>,
    waits: Vec<Vec<String>>,
    snapshot_refused: bool,
}

fn sample_result() -> Value {
    json!({"type": "sample", "results": [{"prompt_tokens": int32_tensor(&[5, 6]), "reset": true, "samples": [{"tokens": int32_tensor(&[7]),
        "logprobs": float32_tensor(&[-0.5]), "text": "", "finish_reason": "stop", "parsed": true,
        "message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": "{}"}}]}}]}]})
}

fn lane_op(id: &str, done: bool) -> Value {
    let mut op = json!({"id": id, "trainer_id": TID, "seq": null, "lane": "sample", "snapshot_seq": 1, "type": "sample",
        "status": if done { "done" } else { "queued" }, "result_url": null, "error": null, "usage": {"tokens": 3, "cost_usd": 0.0}});
    if done {
        op["result"] = sample_result();
    }
    op
}

fn handle(st: &mut State, r: &Recorded) -> Reply {
    let base = format!("/v1/trainers/{TID}");
    let path = r.path().to_string();
    let body: Value = if r.body.is_empty() {
        Value::Null
    } else {
        r.json()
    };
    match (r.method.as_str(), path.as_str()) {
        ("POST", "/v1/trainers") => Reply::json(202, trainer(1)),
        ("POST", p) if p == format!("{base}/snapshot") => {
            if st.snapshot_refused {
                return Reply::problem(409, "too_many_snapshots", "full");
            }
            let seq = body["seq"].as_i64().unwrap();
            st.next_seq = seq + 1;
            Reply::json(
                202,
                json!({"id": format!("op_{seq:024}"), "trainer_id": TID, "seq": seq, "type": "snapshot", "status": "done",
                "result": {"type": "snapshot", "snapshot": {"seq": seq, "step": 2}}, "result_url": null, "error": null, "usage": {"tokens": 0, "cost_usd": 0.0}}),
            )
        }
        ("POST", p) if p == format!("{base}/snapshots/1/sample") => {
            let key = body["request_key"].clone();
            if let Some((id, _, done)) = st.samples.iter().find(|(_, b, _)| b["request_key"] == key)
            {
                return Reply::json(200, lane_op(id, *done));
            }
            let id = format!("op_lane{}", st.samples.len());
            st.samples.push((id.clone(), body, false));
            Reply::json(202, lane_op(&id, false))
        }
        ("POST", p) if p == format!("{base}/ops/wait") => {
            let ids: Vec<String> = body["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            st.waits.push(ids.clone());
            let mut data = vec![];
            for (id, _, done) in st.samples.iter_mut() {
                if ids.contains(id) {
                    *done = true;
                    data.push(lane_op(id, true));
                }
            }
            Reply::json(200, json!({ "data": data }))
        }
        ("DELETE", p) if p == format!("{base}/snapshots/1") => Reply::json(
            200,
            json!({"trainer_id": TID, "seq": 1, "step": 2, "status": "released",
            "created_at": "t", "last_sample_at": null, "released_at": "t"}),
        ),
        ("GET", p) if p == format!("{base}/snapshots") => Reply::json(
            200,
            json!({"data": [{"trainer_id": TID, "seq": 1, "step": 2, "status": "live",
            "created_at": "t", "last_sample_at": null, "released_at": null}], "next_cursor": null}),
        ),
        ("POST", p) if p.starts_with(&format!("{base}/")) => {
            let seq = body["seq"].as_i64().unwrap();
            st.next_seq = seq + 1;
            let kind = p.rsplit('/').next().unwrap();
            let result = match kind {
                "forward" => {
                    json!({"type": "forward", "logprobs": [float32_tensor(&[0.0, -0.5, -0.25])], "loss": null, "loss_sum": null, "weight_sum": null, "metrics": null})
                }
                _ => {
                    json!({"type": "forward_backward", "loss": 1.0, "loss_sum": 2.0, "weight_sum": 2.0,
                    "metrics": {"tokens": 3, "trained_tokens": 2, "token_accuracy": 0.5, "kl_sample_train": 0.0, "clip_fraction": 0.0}})
                }
            };
            Reply::json(
                202,
                json!({"id": format!("op_{seq:024}"), "trainer_id": TID, "seq": seq, "type": kind, "status": "done", "result": result,
                "result_url": null, "error": null, "usage": {"tokens": 3, "cost_usd": 0.0}}),
            )
        }
        _ => Reply::problem(404, "route_not_found", &path),
    }
}

fn start() -> (MockServer, Arc<Mutex<State>>) {
    let state = Arc::new(Mutex::new(State {
        next_seq: 1,
        ..Default::default()
    }));
    let st = state.clone();
    (
        MockServer::start(move |r| handle(&mut st.lock().unwrap(), r)),
        state,
    )
}

fn posted(srv: &MockServer, suffix: &str) -> Vec<Value> {
    srv.requests()
        .iter()
        .filter(|r| r.method == "POST" && r.path().ends_with(suffix))
        .map(|r| r.json())
        .collect()
}

#[tokio::test]
async fn rl_losses_datum_fields_and_temperature_on_the_wire() {
    let (srv, _) = start();
    let c = client(&srv.url);
    let t = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let d = Datum::tokens(vec![5, 6, 7])
        .weights(vec![0.0, 1.0, 1.0])
        .sampling_logprobs(vec![0.0, -0.5, -0.25])
        .advantages(vec![0.0, 1.0, 1.0]);
    let ppo = Loss::Ppo {
        scale: None,
        clip_low: Some(0.2),
        clip_high: Some(0.28),
    };
    let fb = t
        .forward_backward(std::slice::from_ref(&d), ppo)
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(fb.metrics.kl_sample_train, Some(0.0));
    t.forward_backward_with(
        std::slice::from_ref(&d),
        Loss::ImportanceSampling { scale: Some(0.5) },
        OpOptions {
            temperature: Some(0.7),
        },
    )
    .await
    .unwrap()
    .result()
    .await
    .unwrap();
    let fwd = t
        .forward_with(
            std::slice::from_ref(&d),
            "snapshot:3",
            OpOptions {
                temperature: Some(0.7),
            },
        )
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(fwd.logprobs[0], vec![0.0, -0.5, -0.25]);
    t.forward_backward(std::slice::from_ref(&d), Loss::default())
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    t.forward_backward(
        std::slice::from_ref(&d),
        Loss::Cispo {
            scale: None,
            clip_low: Some(0.15),
            clip_high: Some(0.25),
        },
    )
    .await
    .unwrap()
    .result()
    .await
    .unwrap();
    t.forward_backward_with(
        &[d],
        Loss::Dro {
            scale: None,
            beta: Some(0.1),
        },
        OpOptions {
            temperature: Some(0.8),
        },
    )
    .await
    .unwrap()
    .result()
    .await
    .unwrap();
    let fbs = posted(&srv, "/forward_backward");
    assert_eq!(
        fbs[3]["loss"],
        json!({"type": "cispo", "clip_low": 0.15, "clip_high": 0.25})
    );
    assert_eq!(fbs[3]["temperature"], json!(1.0));
    assert_eq!(fbs[4]["loss"], json!({"type": "dro", "beta": 0.1}));
    assert_eq!(fbs[4]["temperature"], json!(0.8));

    t.optim_step(AdamW::auto(Some("rl")))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    let opts = posted(&srv, "/optim_step");
    assert_eq!(opts.last().unwrap()["lr"], json!("auto"));
    assert_eq!(opts.last().unwrap()["objective"], json!("rl"));
    assert_eq!(
        fbs[0]["loss"],
        json!({"type": "ppo", "clip_low": 0.2, "clip_high": 0.28})
    );
    assert_eq!(fbs[0]["temperature"], json!(1.0));
    assert_eq!(
        fbs[0]["data"][0]["sampling_logprobs"],
        json!(float32_tensor(&[0.0, -0.5, -0.25]))
    );
    assert_eq!(
        fbs[0]["data"][0]["advantages"],
        json!(float32_tensor(&[0.0, 1.0, 1.0]))
    );
    assert_eq!(
        (
            fbs[1]["loss"]["type"].clone(),
            fbs[1]["temperature"].clone()
        ),
        (json!("importance_sampling"), json!(0.7))
    );
    assert!(fbs[2].get("temperature").is_none());
    let fwds = posted(&srv, "/forward");
    assert_eq!(
        (fwds[0]["weights"].clone(), fwds[0]["temperature"].clone()),
        (json!("snapshot:3"), json!(0.7))
    );
}

#[tokio::test]
async fn snapshot_samples_go_to_the_lane_and_resolve_through_ops_wait() {
    let (srv, state) = start();
    let c = client(&srv.url);
    let t = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let snap = t.snapshot().await.unwrap();
    assert_eq!((snap.seq, snap.weights()), (1, "snapshot:1".to_string()));
    let user = ChatMessage {
        role: ChatMessageRole::User,
        content: Some(json!("q")),
        ..Default::default()
    };
    let mut o = SnapshotSampleOptions::new(4);
    o.request_key = Some("k1".into());
    o.deadline_s = Some(60);
    let first = snap
        .sample(&[Prompt::chat(vec![user.clone()])], &o)
        .await
        .unwrap();
    let tool = ChatMessage {
        role: ChatMessageRole::Tool,
        content: Some(json!("4")),
        tool_call_id: Some("c1".into()),
        ..Default::default()
    };
    let cont = Prompt::Continue {
        tokens: vec![5, 6, 7],
        messages: vec![user, tool],
        tools: None,
        thinking: None,
        preserve_thinking: true,
        reasoning_effort: None,
    };
    let mut o2 = SnapshotSampleOptions::new(4);
    o2.sample.temperature = 0.7;
    let second = snap.sample(&[cont], &o2).await.unwrap();
    assert!(first.id().starts_with("op_lane"));
    let a = first.result().await.unwrap();
    let b = second.result().await.unwrap();
    assert!(a[0].reset);
    assert_eq!(a[0].prompt_tokens, vec![5, 6]);
    assert!(a[0].samples[0].parsed);
    assert_eq!(
        a[0].samples[0].message.tool_calls.as_ref().unwrap()[0]
            .function
            .name,
        "calc"
    );
    assert_eq!(b[0].samples[0].logprobs, vec![-0.5]);
    assert_eq!(snap.step().await.unwrap(), 2);
    {
        let st = state.lock().unwrap();
        let first_body = &st.samples[0].1;
        assert_eq!(
            (
                first_body["request_key"].clone(),
                first_body["deadline_s"].clone()
            ),
            (json!("k1"), json!(60))
        );
        let second_body = &st.samples[1].1;
        assert_eq!(
            second_body["prompts"][0]["continue"]["tokens"],
            json!(int32_tensor(&[5, 6, 7]))
        );
        assert_eq!(
            second_body["prompts"][0]["continue"]["preserve_thinking"],
            json!(true)
        );
        assert_eq!(
            second_body["prompts"][0]["continue"]["messages"][1]["tool_call_id"],
            json!("c1")
        );
        assert_eq!(
            (
                second_body["deadline_s"].clone(),
                second_body["temperature"].clone()
            ),
            (json!(900), json!(0.7))
        );
        assert_eq!(second_body["request_key"].as_str().unwrap().len(), 32);
        assert!(!st.waits.is_empty());
    }
    assert_eq!(t.snapshots().await.unwrap()[0].status, SnapshotStatus::Live);
    assert_eq!(
        snap.release().await.unwrap().unwrap().status,
        SnapshotStatus::Released
    );
    assert!(snap.release().await.unwrap().is_none());
    assert!(snap
        .sample(&[Prompt::Tokens(vec![1])], &SnapshotSampleOptions::new(1))
        .await
        .is_err());
    assert_eq!(
        srv.count("DELETE", &format!("/v1/trainers/{TID}/snapshots/1")),
        1
    );
}

#[tokio::test]
async fn a_refused_snapshot_is_the_error() {
    let (srv, state) = start();
    state.lock().unwrap().snapshot_refused = true;
    let c = client(&srv.url);
    let t = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let err = t.snapshot().await.err().unwrap();
    assert_eq!(err.code(), "too_many_snapshots");
}

#[tokio::test]
async fn snapshot_sample_sends_top_k_top_logprobs_and_prompt_logprobs() {
    let (srv, state) = start();
    let c = client(&srv.url);
    let t = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let snap = t.snapshot().await.unwrap();
    let mut o = SnapshotSampleOptions::new(4);
    o.sample.top_k = Some(40);
    o.sample.top_logprobs = Some(2);
    o.sample.prompt_logprobs = true;
    let fut = snap
        .sample(&[Prompt::Tokens(vec![5, 6])], &o)
        .await
        .unwrap();
    let _ = fut.result().await.unwrap();
    let st = state.lock().unwrap();
    let body = &st.samples[0].1;
    assert_eq!(body["top_k"], json!(40));
    assert_eq!(body["top_logprobs"], json!(2));
    assert_eq!(body["prompt_logprobs"], json!(true));
}

#[tokio::test]
async fn create_checkpoint_ttl_and_save_state_with_metadata() {
    let (srv, _) = start();
    let c = client(&srv.url);
    let mut opts = TrainerOptions::new(5.0);
    opts.checkpoint_ttl_s = Some(3600);
    let t = c.trainers().create("test/tiny-qwen3", &opts).await.unwrap();
    let create_req = srv.last("POST", "/v1/trainers").unwrap();
    let create_body: serde_json::Value = serde_json::from_slice(&create_req.body).unwrap();
    assert_eq!(create_body["checkpoint_ttl_s"], json!(3600));

    let mut meta = serde_json::Map::new();
    meta.insert("score".into(), json!(0.95));
    let _ = t
        .save_state_with(&SaveStateOptions {
            name: Some("best".into()),
            ttl_s: Some(600),
            metadata: Some(meta),
        })
        .await;
    let save_req = srv
        .last("POST", &format!("/v1/trainers/{TID}/save_state"))
        .unwrap();
    let save_body: serde_json::Value = serde_json::from_slice(&save_req.body).unwrap();
    assert_eq!(save_body["name"], json!("best"));
    assert_eq!(save_body["ttl_s"], json!(600));
    assert_eq!(save_body["metadata"], json!({"score": 0.95}));

    let mut bad_opt = grad::AdamW::auto(Some("rl"));
    bad_opt.lr = 1e-4;
    let err = t.optim_step(bad_opt).await.err().expect("expected error");
    assert!(matches!(err, grad::Error::InvalidInput(_)), "got {err:?}");
}
