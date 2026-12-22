use super::*;

fn trainer() -> Value {
    json!({"mode":"train","task":"language","max_seq_len":16,"calibrated_lrs":{"sft":0.001}})
}

#[test]
fn encoder_auto_lr_uses_embedding_calibration() {
    let t = json!({"model":"baai/bge-small-en-v1.5","task":"embedding","adapter":{"kind":"encoder_full"},
        "max_seq_len":512,"calibrated_lrs":{"embedding":0.00004}});
    let mut opt = json!({"lr":"auto"});
    assert_eq!(prepare("optim_step", &t, &mut opt).unwrap(), 0);
    assert_eq!(opt["lr"], 0.00004);
}

fn tokens(n: usize) -> Value {
    json!({"dtype":"int32","b64":STANDARD.encode(vec![0u8;4*n])})
}

fn floats(n: usize) -> Value {
    json!({"dtype":"float32","b64":STANDARD.encode(vec![0u8;4*n])})
}

#[test]
fn raw_tensors_cover_each_loss_and_check_alignment() {
    let t = trainer();
    let row = json!({"tokens":tokens(3),"weights":floats(3),"coefficients":floats(3),
        "sampling_logprobs":floats(3),"advantages":floats(3),"ref_logprobs":floats(3)});
    for loss in [
        "cross_entropy",
        "linear",
        "importance_sampling",
        "ppo",
        "cispo",
        "dro",
        "stable_reinforce",
        "kto",
        "npo",
        "kl_anchor",
        "simpo",
        "orpo",
    ] {
        let mut batch = json!({"data":[row,row],"loss":{"type":loss,"scale":1.}});
        assert_eq!(prepare("forward_backward", &t, &mut batch).unwrap(), 6);
        assert_eq!(batch["temperature"], 1.);
        batch["data"][0]["weights"] = floats(2);
        assert!(prepare("forward_backward", &t, &mut batch).is_err());
    }
    let mut batch =
        json!({"data":[{"tokens":tokens(2),"weights":floats(2)}],"loss":{"type":"ppo"}});
    assert!(prepare("forward_backward", &t, &mut batch).is_err());
    for loss in [
        json!({"type":"bad"}),
        json!({"type":"npo","beta":-1}),
        json!({"type":"kl_anchor","mode":"?"}),
        json!({"type":"cross_entropy","extra":0}),
        json!({"type":"cispo","clip_high":1.1}),
        json!({"type":"linear","scale":0}),
    ] {
        let mut batch = json!({"data":[row],"loss":loss});
        assert!(prepare("forward_backward", &t, &mut batch).is_err());
    }
    for n in [0, 17] {
        assert!(prepare("forward", &t, &mut json!({"data":[{"tokens":tokens(n)}]})).is_err());
    }
    assert!(prepare("forward", &t, &mut json!({"data":[{"tokens":floats(1)}]})).is_err());
}

#[test]
fn chat_render_and_preference_pairs() {
    let t = trainer();
    let row = json!({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}],"tools":[]});
    let mut chat = json!({"data":[row]});
    assert_eq!(prepare("render", &t, &mut chat).unwrap(), 0);
    assert_eq!(chat["data"][0]["train_on"], "last");
    assert_eq!(chat["data"][0]["thinking"], "auto");
    chat["data"][0]["reasoning_effort"] = json!("high");
    assert!(prepare("render", &t, &mut chat).is_err());
    chat["data"][0]["reasoning_effort"] = json!("low");
    assert!(prepare("forward", &t, &mut chat).unwrap() > 1024);
    assert_eq!(chat["weights"], "current");
    assert!(prepare(
        "forward_backward",
        &t,
        &mut json!({"data":[row,row],"loss":{"type":"simpo"}})
    )
    .is_ok());
    for loss in ["orpo", "linear", "ppo"] {
        assert!(prepare(
            "forward_backward",
            &t,
            &mut json!({"data":[row],"loss":{"type":loss}})
        )
        .is_err());
    }
    for data in [
        json!([]),
        json!([{"tokens":tokens(1)}]),
        json!([{"messages":[]}]),
        json!([{"messages":[{"role":"unknown"}]}]),
    ] {
        assert!(prepare("render", &t, &mut json!({"data":data})).is_err());
    }
}

#[test]
fn sampling_controls_and_bounded_generation() {
    let mut t = trainer();
    t["mode"] = "sample".into();
    let mut req = json!({"prompts":[{"tokens":tokens(3)}],"max_tokens":5,"num_samples":2,
        "stop":["done",5],"top_k":5,"top_logprobs":2,"stream":true,"prompt_logprobs":true,"seed":3});
    assert_eq!(prepare("sample", &t, &mut req).unwrap(), 16);
    for (field, value) in [
        ("temperature", json!(3)),
        ("stop", json!([""])),
        ("stream", json!(1)),
        ("top_k", json!(0)),
        ("max_tokens", json!(14)),
        ("max_tokens", json!(1_048_577)),
        ("prompts", json!([])),
    ] {
        let mut bad = req.clone();
        bad[field] = value;
        assert!(prepare("sample", &t, &mut bad).is_err());
    }
    req["prompts"] = json!([{"continue":{"tokens":tokens(1),"messages":[{"role":"assistant","content":"hi"},{"role":"user","content":"next"}]}}]);
    assert!(prepare("sample", &t, &mut req).is_ok());
    req["prompts"][0]["continue"]["messages"] = json!([]);
    assert!(prepare("sample", &t, &mut req).is_err());
    for op in ["forward_backward", "optim_step", "save_state", "export"] {
        assert!(prepare(op, &t, &mut json!({})).is_err());
    }
}

#[test]
fn optimizer_and_state_constraints() {
    let t = trainer();
    let mut req = json!({"lr":"auto"});
    prepare("optim_step", &t, &mut req).unwrap();
    assert_eq!(req["lr"], 0.001);
    for mut bad in [
        json!({"lr":"auto","objective":"rl"}),
        json!({"lr":0}),
        json!({"lr":0.5,"beta1":1}),
    ] {
        assert!(prepare("optim_step", &t, &mut bad).is_err());
    }
    assert!(prepare(
        "save_state",
        &t,
        &mut json!({"ttl_s":300,"metadata":{"step":4}})
    )
    .is_ok());
    for mut bad in [
        json!({"ttl_s":299}),
        json!({"name":"bad\nname"}),
        json!({"metadata":[]}),
    ] {
        assert!(prepare("save_state", &t, &mut bad).is_err());
    }
    assert!(deadline(30.).is_ok());
    assert!(deadline(f64::NAN).is_err());
}

#[test]
fn encoder_batches_are_typed_and_charge_all_inputs() {
    let t = json!({"mode":"train","task":"embedding","adapter":{"kind":"encoder_full"},"max_seq_len":512});
    let mut pair =
        json!({"data":[{"query":"q","positive":"a"}],"loss":{"type":"infonce","temp":0.05}});
    assert!(prepare("forward_backward", &t, &mut pair).is_err());
    pair["data"][0]["negatives"] = json!(["b"]);
    assert_eq!(prepare("forward_backward", &t, &mut pair).unwrap(), 1536);
    let mut explicit = pair.clone();
    explicit["temperature"] = json!(1);
    assert_eq!(
        prepare("forward_backward", &t, &mut explicit).unwrap(),
        1536
    );
    assert_eq!(pair, explicit);
    explicit["temperature"] = json!(0.5);
    assert!(prepare("forward_backward", &t, &mut explicit).is_err());
    assert!(prepare("forward_backward", &trainer(), &mut pair).is_err());
    assert!(prepare("sample", &t, &mut json!({})).is_err());
    let mut defaults = json!({"data":[{"query":"q"}],"weights":"current","temperature":1});
    assert_eq!(prepare("forward", &t, &mut defaults).unwrap(), 512);
    defaults["weights"] = json!("base");
    assert!(prepare("forward", &t, &mut defaults).is_err());
    assert_eq!(
        prepare("forward", &t, &mut json!({"data":[{"query":"q"}]})).unwrap(),
        512
    );
}

#[test]
fn encoder_documents_and_queries_are_distinct_and_duplicates_fail_before_admission() {
    let t = json!({"model":"baai/bge-small-en-v1.5","task":"embedding","adapter":{"kind":"encoder_full"},"max_seq_len":512});
    let mut both = json!({"data":[{"query":"q"},{"document":"d"}]});
    assert_eq!(prepare("forward", &t, &mut both).unwrap(), 1024);
    for row in [
        json!({"query":"q","document":"d"}),
        json!({"document":" "}),
        json!({"query":" \u{1c}\u{1f}"}),
        json!({}),
    ] {
        assert!(prepare("forward", &t, &mut json!({"data":[row]})).is_err());
    }
    let mut batch = json!({"data":[{"query":"a","positive":"US"},{"query":"b","positive":"us"}],"loss":{"type":"infonce","temp":0.05}});
    // A self-hosted tokenizer may be cased even for a BGE model ID.
    assert_eq!(prepare("forward_backward", &t, &mut batch).unwrap(), 2048);
    batch["data"][1]["positive"] = json!("US");
    assert!(prepare("forward_backward", &t, &mut batch).is_err());
    batch["data"][1]["negatives"] = json!(["scratch repair kit"]);
    assert_eq!(prepare("forward_backward", &t, &mut batch).unwrap(), 2560);
}

#[test]
fn encoder_admission_preserves_possible_prefix_boundaries_and_control_characters() {
    let mut t = json!({"model":"baai/bge-small-en-v1.5","task":"embedding","adapter":{"kind":"encoder_full"},"max_seq_len":512});
    let mut batch = json!({"data":[{"query":"a","positive":"sea\u{b}food"},{"query":"b","positive":"sea food"}],"loss":{"type":"infonce","temp":0.05}});
    assert_eq!(prepare("forward_backward", &t, &mut batch).unwrap(), 2048);
    batch["data"][0]["positive"] = json!("[CLS]");
    batch["data"][1]["positive"] = json!("[cls]");
    assert_eq!(prepare("forward_backward", &t, &mut batch).unwrap(), 2048);
    t["from_artifact"] = json!("artifact-with-prefix");
    batch["data"][0]["positive"] = json!("food");
    batch["data"][1]["positive"] = json!(" food");
    assert_eq!(prepare("forward_backward", &t, &mut batch).unwrap(), 2048);
    batch["data"][1]["positive"] = json!("food");
    assert!(prepare("forward_backward", &t, &mut batch).is_err());
}

#[test]
fn inkling_endpoint_preserves_user_stop_budget_while_loading() {
    let mut t = trainer();
    t["model"] = "thinkingmachines/inkling-2-mini".into();
    let stops: Vec<_> = (0..16).map(|i| format!("stop{i}")).collect();
    let mut req = json!({"prompts":[{"tokens":tokens(3)}],"max_tokens":5,"stop":stops});
    let mut defaults = json!({"prompts":[{"tokens":tokens(3)}],"max_tokens":5});
    prepare_submission("sample", &t, &mut defaults, Submission::Endpoint).unwrap();
    assert_eq!(defaults["include_native_stops"], true);
    let mut endpoint = req.clone();
    prepare_submission("sample", &t, &mut endpoint, Submission::Endpoint).unwrap();
    assert_eq!(endpoint["include_native_stops"], true);
    assert_eq!(endpoint["stop"], json!(stops));
    prepare_submission("sample", &t, &mut req, Submission::Client("sample")).unwrap();
    assert!(req.get("include_native_stops").is_none());
    req["stop"].as_array_mut().unwrap().push(json!("extra"));
    assert!(prepare_submission("sample", &t, &mut req, Submission::Endpoint).is_err());
}
