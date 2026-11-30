//! TrainerSession against a fake trainer (seq order, retries, freed seqs, lost answers,
//! futures through the after_seq long-poll, result_url, errors) and the shared
//! tests/fixtures/wire/trainer-parity.json replay.

mod support;

use grad::*;
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use support::mock::{MockServer, Recorded, Reply};

fn fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/wire/trainer-parity.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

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

/// JSON numbers compared by value (`5` and `5.0` are the same number on the wire).
fn norm(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(n.as_f64().unwrap()),
        Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), norm(v))).collect()),
        other => other.clone(),
    }
}

enum Inject {
    /// Answer this instead of handling the POST.
    Reply(u16, &'static str),
    /// Create the op, then lose the answer (502).
    Lose,
    /// Create the op, then answer only after this long (the client may give up first).
    Slow(Duration),
}

#[derive(Default)]
struct State {
    next_seq: i64,
    ops: Vec<Value>,
    bodies: Vec<Vec<u8>>,
    inject: VecDeque<Inject>,
    /// Seqs that stay queued until the client long-polls them by id; they then fail.
    hold: HashSet<i64>,
    ops_list_404: bool,
    /// Ops stay queued; a waiting listing finishes the next one, a waiting by-id GET every one
    /// up to its op (like grad-server's long-polls on a busy worker).
    progressive: bool,
}

/// A trainer on the mock server: op POSTs check seq like grad-server (same seq and body: 200
/// with the kept op; any other: 409 seq_conflict), ops finish at once unless held.
struct Fake {
    srv: MockServer,
    state: Arc<Mutex<State>>,
    base: String,
}

fn wire_op(op: &Value) -> Value {
    let mut op = op.clone();
    if op["status"] != "done" {
        op.as_object_mut().unwrap().remove("result");
    }
    op
}

fn op_template(fx: &Value, kind: &str) -> Value {
    fx["ops"][kind].clone()
}

fn handle(fx: &Value, base: &str, st: &mut State, r: &Recorded) -> Reply {
    let path = r.path();
    match (r.method.as_str(), path) {
        ("POST", "/v1/trainers") => Reply::json(202, fx["trainer"].clone()),
        ("GET", p) if p == base => {
            let mut t = fx["trainer"].clone();
            t["next_seq"] = json!(st.next_seq);
            Reply::json(200, t)
        }
        ("POST", p) if p == format!("{base}/close") => {
            let mut t = fx["trainer"].clone();
            t["status"] = json!("closed");
            Reply::json(200, t)
        }
        ("GET", p) if p == format!("{base}/ops") => {
            if st.ops_list_404 {
                return Reply::problem(404, "not_found", "gone");
            }
            let after: i64 = r.query_map()["after_seq"].parse().unwrap();
            if st.progressive && r.query_map().contains_key("wait") {
                if let Some(op) = st.ops.iter_mut().find(|o| o["status"] == "queued") {
                    op["status"] = json!("done");
                }
            }
            let data: Vec<Value> = st
                .ops
                .iter()
                .filter(|o| o["seq"].as_i64().unwrap() > after && o["status"] != "queued")
                .map(wire_op)
                .collect();
            Reply::json(200, json!({ "data": data, "next_cursor": null }))
        }
        ("GET", p) if p.starts_with(&format!("{base}/ops/")) => {
            let id = p.rsplit('/').next().unwrap();
            if st.progressive {
                let upto = st
                    .ops
                    .iter()
                    .find(|o| o["id"] == id)
                    .map(|o| o["seq"].as_i64().unwrap())
                    .unwrap_or(0);
                for op in st
                    .ops
                    .iter_mut()
                    .filter(|o| o["seq"].as_i64().unwrap() <= upto)
                {
                    op["status"] = json!("done");
                }
            }
            let Some(op) = st.ops.iter_mut().find(|o| o["id"] == id) else {
                return Reply::problem(404, "not_found", id);
            };
            if op["status"] == "queued" {
                op["status"] = json!("failed");
                op["error"] = fx["ops"]["failed"]["error"].clone();
            }
            Reply::json(200, wire_op(op))
        }
        ("POST", p) if p.starts_with(&format!("{base}/")) => {
            let kind = p.rsplit('/').next().unwrap().to_string();
            let lose = match st.inject.pop_front() {
                Some(Inject::Reply(status, code)) => return Reply::problem(status, code, code),
                Some(Inject::Lose) => true,
                Some(Inject::Slow(delay)) => {
                    let reply = post_op(fx, st, &kind, &r.body);
                    std::thread::sleep(delay);
                    return reply;
                }
                None => false,
            };
            let reply = post_op(fx, st, &kind, &r.body);
            if lose {
                Reply::problem(502, "bad_gateway", "lost")
            } else {
                reply
            }
        }
        _ => Reply::problem(404, "route_not_found", path),
    }
}

fn post_op(fx: &Value, st: &mut State, kind: &str, body: &[u8]) -> Reply {
    let seq = serde_json::from_slice::<Value>(body).unwrap()["seq"]
        .as_i64()
        .unwrap();
    if let Some(i) = (seq - 1)
        .try_into()
        .ok()
        .filter(|i: &usize| *i < st.ops.len())
    {
        if st.bodies[i] == body {
            return Reply::json(200, wire_op(&st.ops[i]));
        }
    }
    if seq != st.next_seq {
        return Reply::problem(409, "seq_conflict", "expected another seq");
    }
    st.next_seq += 1;
    let mut op = op_template(fx, kind);
    op["id"] = json!(format!("op_{seq:024}"));
    op["seq"] = json!(seq);
    op["result_url"] = Value::Null;
    op["status"] = json!(if st.hold.contains(&seq) || st.progressive {
        "queued"
    } else {
        "done"
    });
    st.ops.push(op.clone());
    st.bodies.push(body.to_vec());
    // Answer "queued" so the client long-polls for the result.
    let mut answer = op;
    answer["status"] = json!("queued");
    Reply::json(202, wire_op(&answer))
}

impl Fake {
    fn start() -> Fake {
        let fx = fixture();
        let base = format!("/v1/trainers/{}", fx["trainer"]["id"].as_str().unwrap());
        let state = Arc::new(Mutex::new(State {
            next_seq: 1,
            ..Default::default()
        }));
        let (fx2, base2, st2) = (fx, base.clone(), state.clone());
        let srv = MockServer::start(move |r| handle(&fx2, &base2, &mut st2.lock().unwrap(), r));
        Fake { srv, state, base }
    }

    fn post_seqs(&self) -> Vec<i64> {
        self.srv
            .requests()
            .iter()
            .filter(|r| {
                r.method == "POST"
                    && r.path().starts_with(&format!("{}/", self.base))
                    && !r.path().ends_with("/close")
            })
            .map(|r| r.json()["seq"].as_i64().unwrap())
            .collect()
    }
}

#[test]
fn tensors_round_trip_little_endian() {
    let ints = [0, 1, -1, 151645, i32::MAX, i32::MIN];
    assert_eq!(decode_int32(&int32_tensor(&ints)).unwrap(), ints);
    let floats = [0.0f32, 1.0, 0.5, -2.25];
    assert_eq!(decode_float32(&float32_tensor(&floats)).unwrap(), floats);
    assert_eq!(int32_tensor(&[1]).b64, "AQAAAA==");
    assert_eq!(float32_tensor(&[1.0]).b64, "AACAPw==");
    assert_eq!(int32_tensor(&[1, 2]).b64, "AQAAAAIAAAA=");
    assert!(decode_int32(&float32_tensor(&floats)).is_err());
    assert!(decode_int32(&Tensor {
        dtype: TensorDtype::Int32,
        b64: "AQA=".into()
    })
    .is_err());
    assert!(decode_int32(&Tensor {
        dtype: TensorDtype::Int32,
        b64: "!!!!".into()
    })
    .is_err());
    let s = Sample {
        tokens: vec![7, 8, 9],
        logprobs: vec![],
        top_logprobs: None,
        text: String::new(),
        finish_reason: "stop".into(),
        message: SampledAssistantMessage::default(),
        parsed: true,
    };
    let d = Datum::from_sample(&[5, 6], &s);
    assert_eq!(d.tokens.unwrap(), vec![5, 6, 7, 8, 9]);
    assert_eq!(d.weights.unwrap(), vec![0.0, 0.0, 1.0, 1.0, 1.0]);
}

#[tokio::test]
async fn ops_go_in_seq_order_and_resolve_through_the_listing() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let fb = s
        .forward_backward(
            &[Datum::tokens(vec![5, 6, 7]).weights(vec![0.0, 1.0, 1.0])],
            Loss::default(),
        )
        .await
        .unwrap();
    let step = s.optim_step(AdamW::new(1e-4)).await.unwrap();
    let fwd = s
        .forward(&[Datum::tokens(vec![5, 6, 7])], "initial")
        .await
        .unwrap();
    let smp = s
        .sample(&[Prompt::Tokens(vec![5, 6])], &SampleOptions::new(4))
        .await
        .unwrap();
    let save = s.save_state(None).await.unwrap();
    let exp = s.export(Some("x")).await.unwrap();
    let ren = s
        .render(&[Datum::chat(vec![ChatMessage::user("hi")])])
        .await
        .unwrap();
    assert_eq!(fb.seq(), 1);
    assert!(!fb.done());

    let loss = fb.result().await.unwrap();
    assert_eq!(
        (loss.loss, loss.loss_sum, loss.metrics.trained_tokens),
        (1.25, 1.875, 3)
    );
    // One long-poll brought every finished op.
    assert!(step.done());
    let st = step.result().await.unwrap();
    assert_eq!((st.step, st.grad_norm, st.skipped), (1, Some(0.75), false));
    let fw = fwd.result().await.unwrap();
    assert_eq!(fw.logprobs, vec![vec![0.0, -1.5, -0.25]]);
    assert_eq!(fw.loss, None);
    let groups = smp.result().await.unwrap();
    assert_eq!(groups[0].prompt_tokens, vec![5, 6]);
    assert_eq!(groups[0].samples[0].tokens, vec![7, 8, 9]);
    assert_eq!(groups[0].samples[0].finish_reason, "length");
    assert_eq!(
        save.result().await.unwrap().checkpoint.id,
        "ckpt_0123456789abcdef01234567"
    );
    assert_eq!(exp.result().await.unwrap().artifact.name, "my-lora");
    assert_eq!(
        ren.result().await.unwrap()[0].weights,
        vec![0.0, 0.0, 1.0, 1.0]
    );

    assert_eq!(f.post_seqs(), vec![1, 2, 3, 4, 5, 6, 7]);
    let polls: Vec<_> = f
        .srv
        .requests()
        .into_iter()
        .filter(|r| r.method == "GET" && r.path() == format!("{}/ops", f.base))
        .collect();
    assert_eq!(polls.len(), 1, "one long-poll resolves every finished op");
    let q = polls[0].query_map();
    assert_eq!(
        (
            q["after_seq"].as_str(),
            q["wait"].as_str(),
            q["limit"].as_str()
        ),
        ("0", "30", "200")
    );
}

#[tokio::test]
async fn a_retried_post_reuses_its_seq_and_body() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    f.state
        .lock()
        .unwrap()
        .inject
        .push_back(Inject::Reply(503, "unavailable"));
    let fb = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .unwrap();
    s.optim_step(AdamW::new(1e-4)).await.unwrap();
    fb.result().await.unwrap();
    assert_eq!(f.post_seqs(), vec![1, 1, 2]);
    let keys: Vec<_> = f
        .srv
        .requests()
        .into_iter()
        .filter(|r| r.path().ends_with("/forward_backward"))
        .map(|r| r.header("idempotency-key").unwrap().to_string())
        .collect();
    assert_eq!(keys[0], keys[1]);
}

#[tokio::test]
async fn a_refused_post_frees_its_seq_and_a_lost_answer_reads_next_seq() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    f.state
        .lock()
        .unwrap()
        .inject
        .push_back(Inject::Reply(409, "budget_exceeded"));
    let err = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .err()
        .unwrap();
    assert_eq!(err.code(), "budget_exceeded");
    // Created, but every answer (the first and both retries) is lost.
    f.state
        .lock()
        .unwrap()
        .inject
        .extend([Inject::Lose, Inject::Lose, Inject::Lose]);
    let created = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .unwrap();
    let next = s.optim_step(AdamW::new(1e-4)).await.unwrap();
    assert_eq!(created.seq(), 1);
    assert_eq!(next.seq(), 2);
    assert_eq!(created.result().await.unwrap().loss, 1.25);
    next.result().await.unwrap();
    assert_eq!(f.state.lock().unwrap().ops.len(), 2);
}

#[tokio::test]
async fn seq_conflict_is_an_error() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    f.state.lock().unwrap().next_seq = 4;
    let err = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .err()
        .unwrap();
    assert!(matches!(err, Error::Conflict(_)));
    assert_eq!(err.code(), "seq_conflict");
}

#[tokio::test]
async fn a_failed_op_after_later_ones_finished_is_a_trainer_op_error() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    f.state.lock().unwrap().hold.insert(1);
    let a = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .unwrap();
    let b = s.optim_step(AdamW::new(1e-4)).await.unwrap();
    b.result().await.unwrap();
    let err = a.result().await.err().unwrap();
    assert_eq!(err.code(), "trainer_lost");
    let Error::TrainerOp(op) = &err else {
        panic!("{err:?}")
    };
    assert_eq!(op.seq, Some(1));
    assert_eq!(
        op.error.as_ref().unwrap().additional_properties["checkpoint_id"],
        "ckpt_0123456789abcdef01234567"
    );
    assert!(err.to_string().contains("trainer_lost"));
    let by_id = f
        .srv
        .requests()
        .into_iter()
        .find(|r| r.path().ends_with(&format!("/ops/op_{:024}", 1)))
        .unwrap();
    assert_eq!(by_id.query_map()["wait"], "30");
}

#[tokio::test]
async fn result_url_is_fetched_without_the_api_key() {
    let fx = fixture();
    let result = fx["ops"]["forward"]["result"].clone();
    let mut op = fx["ops"]["forward"].clone();
    op.as_object_mut().unwrap().remove("result");
    let url = Arc::new(Mutex::new(String::new()));
    let (fx2, url2) = (fx.clone(), url.clone());
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/trainers") => Reply::json(202, fx2["trainer"].clone()),
        ("POST", p) if p.ends_with("/forward") => {
            let mut o = op.clone();
            o["result_url"] = json!(url2.lock().unwrap().clone());
            Reply::json(202, o)
        }
        ("GET", "/bucket/ops/1.json") => Reply::json(200, result.clone()),
        _ => Reply::problem(404, "NoSuchKey", "gone"),
    });
    *url.lock().unwrap() = format!("{}/bucket/ops/1.json?X-Amz-Signature=abc", srv.url);
    let c = client(&srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    let out = s
        .forward(&[Datum::tokens(vec![1, 2, 3])], "current")
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(out.logprobs, vec![vec![0.0, -1.5, -0.25]]);
    assert_eq!(
        srv.last("GET", "/bucket/ops/1.json")
            .unwrap()
            .header("authorization"),
        None
    );
    *url.lock().unwrap() = "/bucket/gone.json".into();
    let err = s
        .forward(&[Datum::tokens(vec![1, 2, 3])], "current")
        .await
        .unwrap()
        .result()
        .await
        .err()
        .unwrap();
    assert_eq!(err.code(), "result_expired");
}

#[tokio::test]
async fn result_url_decodes_json_with_octet_stream_or_missing_content_type() {
    let fx = fixture();
    let result_bytes = serde_json::to_vec(&fx["ops"]["forward"]["result"]).unwrap();
    let mut op = fx["ops"]["forward"].clone();
    op.as_object_mut().unwrap().remove("result");

    for headers in [
        vec![(
            "Content-Type".to_string(),
            "application/octet-stream".to_string(),
        )],
        Vec::new(),
    ] {
        let url = Arc::new(Mutex::new(String::new()));
        let (fx2, op2, bytes2, headers2, url2) = (
            fx.clone(),
            op.clone(),
            result_bytes.clone(),
            headers.clone(),
            url.clone(),
        );
        let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
            ("POST", "/v1/trainers") => Reply::json(202, fx2["trainer"].clone()),
            ("POST", p) if p.ends_with("/forward") => {
                let mut o = op2.clone();
                o["result_url"] = json!(url2.lock().unwrap().clone());
                Reply::json(202, o)
            }
            ("GET", "/bucket/ops/octet.json") => Reply::Full {
                status: 200,
                headers: headers2.clone(),
                body: bytes2.clone(),
            },
            _ => Reply::problem(404, "NoSuchKey", "gone"),
        });
        *url.lock().unwrap() = format!("{}/bucket/ops/octet.json?X-Amz-Signature=abc", srv.url);
        let c = client(&srv.url);
        let s = c
            .trainers()
            .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
            .await
            .unwrap();
        let out = s
            .forward(&[Datum::tokens(vec![1, 2, 3])], "current")
            .await
            .unwrap()
            .result()
            .await
            .unwrap();
        assert_eq!(out.logprobs, vec![vec![0.0, -1.5, -0.25]]);
        assert_eq!(
            srv.last("GET", "/bucket/ops/octet.json")
                .unwrap()
                .header("authorization"),
            None
        );
    }
}

#[tokio::test]
async fn a_poll_error_that_wont_pass_is_the_waits_error() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    f.state.lock().unwrap().ops_list_404 = true;
    let fb = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .unwrap();
    assert_eq!(fb.result().await.err().unwrap().code(), "not_found");
}

#[tokio::test]
async fn bad_arguments_and_close() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let mut s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    assert!(matches!(
        s.forward_backward(&[Datum::default()], Loss::default())
            .await,
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        s.render(&[Datum::tokens(vec![1])]).await,
        Err(Error::InvalidInput(_))
    ));
    let resume = TrainerOptions {
        lora: Some((8, 8)),
        ..TrainerOptions::new(1.0)
    };
    assert!(matches!(
        c.trainers().resume("ckpt_x", &resume).await,
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(f.post_seqs(), Vec::<i64>::new());
    s.forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .unwrap();
    assert_eq!(s.close(true).await.unwrap().status, TrainerStatus::Closed);
    assert_eq!(
        f.srv
            .last("POST", &format!("{}/close", f.base))
            .unwrap()
            .json(),
        json!({"abort": true})
    );
    assert_eq!(s.status, TrainerStatus::Closed);
    let mut again = c.trainers().session(s.id.as_str()).await.unwrap();
    assert_eq!(again.trainer().next_seq, 2);
    again.refresh().await.unwrap();
}

#[tokio::test]
async fn shared_trainer_parity_fixture() {
    let fx = fixture();
    let base = format!("/v1/trainers/{}", fx["trainer"]["id"].as_str().unwrap());
    let (fx2, base2) = (fx.clone(), base.clone());
    let mode = Arc::new(Mutex::new("session"));
    let mode2 = mode.clone();
    let srv = MockServer::start(move |r| {
        let path = r.path();
        match (r.method.as_str(), path) {
            ("POST", "/v1/trainers") => Reply::json(202, fx2["trainer"].clone()),
            ("GET", "/v1/trainers") => Reply::json(200, json!({"data": [], "next_cursor": null})),
            ("POST", p) if p == format!("{base2}/close") => {
                let mut t = fx2["trainer"].clone();
                t["status"] = json!("closed");
                Reply::json(200, t)
            }
            ("POST", p) if p.starts_with(&format!("{base2}/")) => {
                let kind = p.rsplit('/').next().unwrap();
                match *mode2.lock().unwrap() {
                    "decode" => Reply::json(202, fx2["ops"][kind].clone()),
                    "fail" => Reply::json(202, fx2["ops"]["failed"].clone()),
                    "expired" => Reply::json(202, fx2["ops"]["expired"].clone()),
                    // Session ops answer done at once: nothing to poll.
                    _ => Reply::json(202, fx2["ops"]["forward_backward"].clone()),
                }
            }
            _ => Reply::problem(404, "route_not_found", path),
        }
    });
    let c = client(&srv.url);
    let o = |max: f64| TrainerOptions::new(max);

    // Requests.
    for case in fx["requests"].as_array().unwrap() {
        let before = srv.requests().len();
        match case["case"].as_str().unwrap() {
            "create" => {
                let opts = TrainerOptions {
                    lora: Some((8, 16)),
                    idle_timeout_s: Some(120),
                    autosave_every: Some(10),
                    name: Some("parity-trainer".into()),
                    idempotency_key: Some("parity-trainer-key".into()),
                    ..o(5.0)
                };
                c.trainers().create("test/tiny-qwen3", &opts).await.unwrap();
            }
            "create_from_artifact" => {
                c.trainers()
                    .create("support-sft@2026-11-27-1", &o(2.0))
                    .await
                    .unwrap();
            }
            "resume" => {
                let opts = TrainerOptions {
                    name: Some("resumed".into()),
                    ..o(3.0)
                };
                c.trainers()
                    .resume("ckpt_0123456789abcdef01234567", &opts)
                    .await
                    .unwrap();
            }
            "list" => {
                c.trainers()
                    .list(
                        Some("parity"),
                        &ListParams {
                            limit: Some(10),
                            cursor: None,
                        },
                    )
                    .await
                    .unwrap();
            }
            "close_abort" => {
                c.trainers()
                    .close(fx["trainer"]["id"].as_str().unwrap(), true)
                    .await
                    .unwrap();
            }
            other => panic!("no call for case {other}"),
        }
        let sent = srv.requests()[before..]
            .iter()
            .find(|r| r.method == case["method"] && r.path() == case["path"])
            .cloned()
            .unwrap_or_else(|| panic!("{}: not sent", case["case"]));
        if case["method"] == "GET" {
            let want: std::collections::BTreeMap<String, String> =
                serde_json::from_value(case["query"].clone()).unwrap();
            assert_eq!(sent.query_map(), want, "{}", case["case"]);
        } else {
            assert_eq!(norm(&sent.json()), norm(&case["body"]), "{}", case["case"]);
        }
        if let Some(key) = case["idempotency_key"].as_str() {
            assert_eq!(
                sent.header("idempotency-key"),
                Some(key),
                "{}",
                case["case"]
            );
        }
    }

    // The session, in seq order.
    let mut s = c
        .trainers()
        .create("test/tiny-qwen3", &o(5.0))
        .await
        .unwrap();
    let chat = vec![
        ChatMessage::user("What is 2 plus 2?"),
        ChatMessage::assistant("It is 4."),
    ];
    let before = srv.requests().len();
    for case in fx["session"].as_array().unwrap() {
        match case["case"].as_str().unwrap() {
            "forward_backward_tokens" => {
                let d = Datum::tokens(vec![5, 6, 7]).weights(vec![0.0, 1.0, 0.5]);
                s.forward_backward(&[d], Loss::CrossEntropy { scale: Some(0.5) })
                    .await
                    .map(drop)
                    .unwrap()
            }
            "forward_backward_linear" => {
                let d = Datum::tokens(vec![5, 6, 7]).coefficients(vec![0.0, -0.5, 2.25]);
                s.forward_backward(&[d], Loss::Linear { scale: None })
                    .await
                    .map(drop)
                    .unwrap()
            }
            "forward_backward_messages" => {
                let d = Datum::chat(chat.clone())
                    .train_on("all_assistant")
                    .thinking("off");
                s.forward_backward(&[d], Loss::default())
                    .await
                    .map(drop)
                    .unwrap()
            }
            "forward_base" => s
                .forward(&[Datum::tokens(vec![5, 6, 7])], "base")
                .await
                .map(drop)
                .unwrap(),
            "optim_step" => {
                let a = AdamW {
                    beta2: 0.99,
                    weight_decay: 0.01,
                    grad_clip_norm: 0.5,
                    ..AdamW::new(0.0001)
                };
                s.optim_step(a).await.map(drop).unwrap()
            }
            "optim_step_defaults" => s.optim_step(AdamW::new(0.0005)).await.map(drop).unwrap(),
            "sample" => {
                let opts = SampleOptions {
                    num_samples: 2,
                    temperature: 0.7,
                    top_p: 0.9,
                    stop: Some(vec![json!("\n"), json!(151645)]),
                    seed: Some(3),
                    ..SampleOptions::new(8)
                };
                s.sample(
                    &[Prompt::Tokens(vec![5, 6]), Prompt::chat(chat[..1].to_vec())],
                    &opts,
                )
                .await
                .map(drop)
                .unwrap()
            }
            "sample_defaults" => s
                .sample(&[Prompt::Tokens(vec![5, 6])], &SampleOptions::new(4))
                .await
                .map(drop)
                .unwrap(),
            "save_state" => s.save_state(Some("step-1")).await.map(drop).unwrap(),
            "export" => s.export(None).await.map(drop).unwrap(),
            "render" => s
                .render(&[Datum::chat(chat.clone()).train_on("last")])
                .await
                .map(drop)
                .unwrap(),
            "forward_backward_from_sample" => {
                let sample = Sample {
                    tokens: vec![7, 8, 9],
                    logprobs: vec![],
                    top_logprobs: None,
                    text: String::new(),
                    finish_reason: "stop".into(),
                    message: SampledAssistantMessage::default(),
                    parsed: true,
                };
                s.forward_backward(&[Datum::from_sample(&[5, 6], &sample)], Loss::default())
                    .await
                    .map(drop)
                    .unwrap()
            }
            "optim_step_no_clip" => {
                let a = AdamW {
                    grad_clip_norm: 0.0,
                    ..AdamW::new(0.0005)
                };
                s.optim_step(a).await.map(drop).unwrap()
            }
            "sample_no_stop" => {
                let opts = SampleOptions {
                    stop: Some(vec![]),
                    ..SampleOptions::new(4)
                };
                s.sample(&[Prompt::Tokens(vec![5, 6])], &opts)
                    .await
                    .map(drop)
                    .unwrap()
            }
            "close" => {
                s.close(false).await.unwrap();
            }
            other => panic!("no call for session case {other}"),
        }
    }
    let sent: Vec<_> = srv.requests()[before..]
        .iter()
        .filter(|r| r.method == "POST" && r.path().starts_with(&format!("{base}/")))
        .cloned()
        .collect();
    let session = fx["session"].as_array().unwrap();
    assert_eq!(sent.len(), session.len());
    for (r, case) in sent.iter().zip(session) {
        assert_eq!(r.path(), case["path"], "{}", case["case"]);
        assert_eq!(norm(&r.json()), norm(&case["body"]), "{}", case["case"]);
    }

    // Decoding.
    *mode.lock().unwrap() = "decode";
    let d = c
        .trainers()
        .create("test/tiny-qwen3", &o(5.0))
        .await
        .unwrap();
    let one = [Datum::tokens(vec![1])];
    let fb = d
        .forward_backward(&one, Loss::default())
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    let fw = d
        .forward(&one, "current")
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    let st = d
        .optim_step(AdamW::new(1e-4))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    let sm = d
        .sample(&[Prompt::Tokens(vec![1])], &SampleOptions::new(1))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    let sv = d.save_state(None).await.unwrap().result().await.unwrap();
    let ex = d.export(None).await.unwrap().result().await.unwrap();
    let rn = d
        .render(&[Datum::chat(chat.clone())])
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    *mode.lock().unwrap() = "fail";
    let failed = d
        .forward_backward(&one, Loss::default())
        .await
        .unwrap()
        .result()
        .await
        .err()
        .unwrap();
    let Error::TrainerOp(failed_op) = &failed else {
        panic!("{failed:?}")
    };
    *mode.lock().unwrap() = "expired";
    let expired = d
        .forward(&one, "current")
        .await
        .unwrap()
        .result()
        .await
        .err()
        .unwrap();
    let Error::TrainerOp(_) = &expired else {
        panic!("{expired:?}")
    };
    let s0 = &sm[0].samples[0];
    let got = json!({
        "forward_backward.loss": fb.loss,
        "forward_backward.loss_sum": fb.loss_sum,
        "forward_backward.weight_sum": fb.weight_sum,
        "forward_backward.metrics.trained_tokens": fb.metrics.trained_tokens,
        "forward_backward.metrics.token_accuracy": fb.metrics.token_accuracy,
        "forward.logprobs[0]": fw.logprobs[0],
        "forward.loss": fw.loss,
        "optim_step.step": st.step,
        "optim_step.grad_norm": st.grad_norm,
        "optim_step.skipped": st.skipped,
        "sample.results[0].prompt_tokens": sm[0].prompt_tokens,
        "sample.results[0].samples[0].tokens": s0.tokens,
        "sample.results[0].samples[0].logprobs": s0.logprobs,
        "sample.results[0].samples[0].text": s0.text,
        "sample.results[0].samples[0].finish_reason": s0.finish_reason,
        "save_state.checkpoint.id": sv.checkpoint.id,
        "save_state.checkpoint.step": sv.checkpoint.step,
        "export.artifact.name": ex.artifact.name,
        "export.artifact.version": ex.artifact.version,
        "render.data[0].tokens": rn[0].tokens,
        "render.data[0].weights": rn[0].weights,
        "render.data[0].truncated": rn[0].truncated,
        "failed.code": failed.code(),
        "failed.checkpoint_id": failed_op.error.as_ref().unwrap().additional_properties["checkpoint_id"],
        "expired.code": expired.code(),
    });
    assert_eq!(norm(&got), norm(&fx["expect"]));
}

#[tokio::test]
async fn a_seq_conflict_or_a_post_dropped_mid_flight_makes_the_next_op_resync() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    // Another sender took 1..3: the conflict is this op's error, and the next op resyncs.
    f.state.lock().unwrap().next_seq = 4;
    let err = s
        .forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
        .await
        .err()
        .unwrap();
    assert_eq!(err.code(), "seq_conflict");
    s.optim_step(AdamW::new(1e-4))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    // A POST the caller gives up on (timeout, select!) after it landed on the server.
    f.state
        .lock()
        .unwrap()
        .inject
        .push_back(Inject::Slow(Duration::from_millis(300)));
    let dropped = tokio::time::timeout(
        Duration::from_millis(50),
        s.forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default()),
    )
    .await;
    assert!(dropped.is_err(), "the POST outlives the timeout");
    let next = s.optim_step(AdamW::new(1e-4)).await.unwrap();
    assert_eq!(next.seq(), 6);
    next.result().await.unwrap();
    assert_eq!(f.post_seqs(), vec![1, 4, 5, 6]);
}

#[tokio::test]
async fn awaiting_the_last_of_many_ops_long_polls_it_not_one_listing_per_op() {
    let f = Fake::start();
    let c = client(&f.srv.url);
    let mut s = c
        .trainers()
        .create("test/tiny-qwen3", &TrainerOptions::new(5.0))
        .await
        .unwrap();
    f.state.lock().unwrap().progressive = true;
    let mut futures = Vec::new();
    for _ in 0..9 {
        futures.push(
            s.forward_backward(&[Datum::tokens(vec![1, 2])], Loss::default())
                .await
                .unwrap(),
        );
    }
    let last = s.optim_step(AdamW::new(1e-4)).await.unwrap();
    let before = f.srv.requests().len();
    assert_eq!(last.result().await.unwrap().step, 1);
    let gets = f.srv.requests()[before..]
        .iter()
        .filter(|r| r.method == "GET" && r.path().starts_with(&format!("{}/ops", f.base)))
        .count();
    assert_eq!(
        gets, 2,
        "one long-poll of the last op, one listing for the rest"
    );
    assert!(futures.iter().all(|fut| fut.done()));
    for fut in futures {
        fut.result().await.unwrap();
    }
    assert_eq!(
        s.step(),
        1,
        "step() follows the optim_step result without a refresh"
    );
    // close waits until the server reports the trainer closed.
    s.close(false).await.unwrap();
    assert_eq!(s.status, TrainerStatus::Closed);
}
