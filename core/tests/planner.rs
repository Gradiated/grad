use grad_core::{models, plan, preview};
use serde_json::{json, Value};

fn request(recipe: Value) -> Value {
    json!({"name":"example","dataset":"local","recipe":recipe})
}

fn record() -> Value {
    json!({"prompt":"What is two plus two?","completion":"Four."})
}

#[test]
fn public_catalog_hides_calibrations_and_dev_models() {
    let public = models(false);
    assert!(!public.is_empty());
    assert!(public
        .iter()
        .all(|m| !m["id"].as_str().unwrap().starts_with("test/")));
    let all = models(true);
    assert!(all.len() > public.len());
    for model in all {
        for internal in ["profile", "dev", "chars_per_token", "param_billions"] {
            assert!(model.get(internal).is_none());
        }
    }
}

#[test]
fn split_groups_stay_together_and_snapshot_version_survives() {
    let records = ["a", "b", "a", "b"].map(|s| json!({"session_id":s,"prompt":"Q","completion":s}));
    let mut req = request(json!({"kind":"sft"}));
    req["split"] = json!({"seed":75,"eval_fraction":0.1});
    let p = plan(&req, &records, 7).unwrap();
    let config = &p["resolved_config"];
    assert_eq!(p["dataset_version"], 7);
    assert_eq!(config["dataset_version"], 7);
    assert_eq!(config["split"]["eval_records"], 2);
    assert_eq!(config["split"]["train_records"], 2);
    assert_eq!(p, plan(&req, &records, 7).unwrap());
}

#[test]
fn training_seed_is_independent_of_the_holdout() {
    let rows = vec![record(); 24];
    let mut req = request(json!({"kind":"sft"}));
    req["split"] = json!({"seed":75});
    let original = plan(&req, &rows, 1).unwrap();
    assert!(original["resolved_config"].get("seed").is_none());
    for seed in [0, 123, (1_i64 << 53) - 1] {
        req["recipe"]["seed"] = json!(seed);
        let mut expected = original.clone();
        expected["resolved_config"]["seed"] = json!(seed);
        assert_eq!(plan(&req, &rows, 1).unwrap(), expected);
    }
    for bad in [json!(-1), json!(1_i64 << 53), json!(0.5), json!(null)] {
        req["recipe"]["seed"] = bad;
        assert!(plan(&req, &rows, 1).is_err());
    }
}

#[test]
fn sft_auto_batch_targets_steps_after_the_split_without_adding_epochs() {
    let records: Vec<_> = (0..1000)
        .map(|i| json!({"id":format!("42-{i}"), "prompt":"Q", "completion":"A"}))
        .collect();
    let resolve = |recipe| plan(&request(recipe), &records, 1).unwrap();
    let auto = resolve(json!({"kind":"sft"}));
    let config = &auto["resolved_config"];
    assert_eq!(config["split"]["train_records"], 900);
    assert_eq!(config["rule_version"], "auto@3");
    assert_eq!(config["batch_size"], 8);
    assert_eq!(config["epochs"], 1);
    assert_eq!(auto["estimated_steps"], 113);
    assert!(!auto["warnings"].to_string().contains("below the 100 steps"));

    let large = resolve(json!({"kind":"sft","batch_size":128}));
    assert_eq!(large["resolved_config"]["rule_version"], "auto@3");
    assert_eq!(large["estimated_steps"], 8);
    assert!(large["warnings"]
        .to_string()
        .contains("below the 100 steps"));
    assert_eq!(large["estimated_tokens"], auto["estimated_tokens"]);
    assert_eq!(large["estimated_cost_usd"], auto["estimated_cost_usd"]);
    let explicit = resolve(json!({"kind":"sft","batch_size":8}));
    assert_eq!(config["lr"], explicit["resolved_config"]["lr"]);

    let twice = resolve(json!({"kind":"sft","epochs":2,"lr":0.001}));
    assert_eq!(twice["resolved_config"]["batch_size"], 16);
    assert_eq!(twice["resolved_config"]["lr"], 0.001);
    assert_eq!(twice["estimated_steps"], 114);
}

#[test]
fn sft_auto_batch_respects_the_floor_and_counts_partial_batches() {
    for (n, epochs, batch, steps) in [
        (792, 1, 8, 99),
        (793, 1, 8, 100),
        (1584, 1, 8, 198),
        (1585, 1, 16, 100),
        (12673, 1, 128, 100),
        (392, 2, 8, 98),
        (393, 2, 8, 100),
        (784, 2, 8, 196),
        (785, 2, 16, 100),
    ] {
        let mut req = request(json!({"kind":"sft","epochs":epochs}));
        req["split"] = json!({"eval_fraction":0.0});
        let p = plan(&req, &vec![record(); n], 1).unwrap();
        assert_eq!(p["resolved_config"]["batch_size"], batch);
        assert_eq!(p["estimated_steps"], steps);
        assert_eq!(
            p["warnings"].to_string().contains("below the 100 steps"),
            steps < 100
        );
    }
}

#[test]
fn sft_warning_distinguishes_the_auto_floor_from_a_manual_batch() {
    let rows = vec![record(); 500];
    let mut req = request(json!({"kind":"sft"}));
    req["split"] = json!({"eval_fraction":0.0});
    let auto = plan(&req, &rows, 1).unwrap();
    assert_eq!(auto["estimated_steps"], 63);
    let warnings = auto["warnings"].to_string();
    assert!(warnings.contains("minimum automatic batch size of 8"));
    assert!(!warnings.contains("use batch_size="));

    req["recipe"]["batch_size"] = json!(8);
    let manual = plan(&req, &rows, 1).unwrap();
    assert!(manual["warnings"].to_string().contains("use batch_size=5"));
}

#[test]
fn sft_counts_only_trainable_rows_and_replays_the_old_schedule() {
    let mut req = request(json!({"kind":"sft"}));
    req["split"] = json!({"eval_fraction":0.0});
    let mut rows = vec![record(); 900];
    let clean = plan(&req, &rows, 1).unwrap();
    rows.resize(1599, json!({"prompt":"Unanswered"}));
    rows.push(json!({"messages":[
        {"role":"user","content":"Q"},
        {"role":"assistant","content":"A","train":false}
    ]}));
    let p = plan(&req, &rows, 1).unwrap();
    assert_eq!(p["usable_records"], 900);
    assert_eq!(p["resolved_config"]["batch_size"], 8);
    assert_eq!(p["estimated_steps"], 113);
    assert_eq!(p["estimated_tokens"], clean["estimated_tokens"]);
    assert!(p["warnings"].to_string().contains("700 of 1600"));
    assert!(!p["warnings"].to_string().contains("below the 100 steps"));
    assert_eq!(
        p,
        grad_core::plan_with_rule(&req, &rows, 1, Some("auto@3")).unwrap()
    );

    let legacy = grad_core::plan_with_rule(&req, &rows, 1, Some("auto@2")).unwrap();
    assert_eq!(legacy["resolved_config"]["rule_version"], "auto@2");
    assert_eq!(legacy["resolved_config"]["batch_size"], 128);
    assert_eq!(legacy["estimated_steps"], 13);
    req["recipe"]["batch_size"] = json!(16);
    let explicit = plan(&req, &rows, 1).unwrap();
    assert_eq!(explicit["estimated_steps"], 57);
    assert!(explicit["warnings"]
        .to_string()
        .contains("900 training examples at batch 16"));
    let resumed = grad_core::plan_with_rule(&req, &rows, 1, Some("auto@2")).unwrap();
    assert_eq!(resumed["resolved_config"]["batch_size"], 16);
    assert_eq!(resumed["estimated_steps"], 100);
}

#[test]
fn saved_rules_must_be_supported_by_the_recipe() {
    for rule in ["auto@1", "auto@4", "auto@5"] {
        let req = request(json!({"kind":"sft"}));
        let err = grad_core::plan_with_rule(&req, &[record()], 1, Some(rule)).unwrap_err();
        assert!(err.to_string().contains("Unsupported saved SFT rule"));
    }
    let req = request(json!({"kind":"dpo"}));
    let rows = [json!({"prompt":"Q","chosen":"yes","rejected":"no"})];
    let legacy = grad_core::plan_with_rule(&req, &rows, 1, Some("auto@2")).unwrap();
    assert_eq!(legacy["resolved_config"]["rule_version"], "auto@2");
    assert_eq!(
        grad_core::plan_with_rule(&req, &rows, 1, Some("auto@5")).unwrap(),
        plan(&req, &rows, 1).unwrap()
    );
    for rule in ["auto@1", "auto@3", "invalid"] {
        let err = grad_core::plan_with_rule(&req, &rows, 1, Some(rule)).unwrap_err();
        assert!(err.to_string().contains("Unsupported saved DPO rule"));
    }
}

#[test]
fn dpo_replays_the_previous_schedule_for_blank_preferences() {
    let mut req = request(json!({"kind":"dpo","model":"test/tiny-qwen3"}));
    req["split"] = json!({"eval_fraction":0});
    let mut records = vec![json!({"prompt":"2+2?","chosen":"","rejected":"3"}); 100];
    records[0]["chosen"] = json!("4");

    let saved = grad_core::plan_with_rule(&req, &records, 1, Some("auto@2")).unwrap();
    assert_eq!(saved["usable_records"], 100);
    assert_eq!(saved["resolved_config"]["rule_version"], "auto@2");
    assert_eq!(saved["resolved_config"]["batch_size"], 25);
    assert_eq!(saved["estimated_steps"], 4);

    let current = plan(&req, &records, 1).unwrap();
    assert_eq!(current["usable_records"], 1);
    assert_eq!(current["resolved_config"]["rule_version"], "auto@5");
    assert_eq!(current["resolved_config"]["batch_size"], 8);
    assert_eq!(current["estimated_steps"], 1);
    assert_ne!(
        saved["resolved_config"]["lr"],
        current["resolved_config"]["lr"]
    );
    assert_eq!(
        current,
        grad_core::plan_with_rule(&req, &records, 1, Some("auto@5")).unwrap()
    );
}

#[test]
fn sft_counts_only_loss_tokens_inside_the_context_window() {
    let mut req = request(json!({"kind":"sft","model":"test/tiny-qwen3"}));
    req["split"] = json!({"eval_fraction":0.0});
    let long = "x ".repeat(3000);
    let mut rows = vec![record(); 900];
    let clean = plan(&req, &rows, 1).unwrap();
    rows.resize(1600, json!({"prompt":long,"completion":"A"}));
    let p = plan(&req, &rows, 1).unwrap();
    // Estimates inform sizing, but cannot prove a record is unusable.
    assert_eq!(p["usable_records"], 1600);
    assert_eq!(p["resolved_config"]["batch_size"], 8);
    assert_eq!(p["estimated_steps"], 113);
    assert_eq!(p["estimated_tokens"], clean["estimated_tokens"]);
    assert!(p["warnings"].to_string().contains("700 of 1600"));
    let old = grad_core::plan_with_rule(&req, &rows, 1, Some("auto@2")).unwrap();
    assert_eq!(old["usable_records"], 1600);
    assert_eq!(old["estimated_steps"], 13);

    let system = json!({"messages":[{"role":"system","content":long},
        {"role":"user","content":"Q"},{"role":"assistant","content":"A"}]});
    let p = plan(&req, &[system], 1).unwrap();
    assert!(p["warnings"]
        .to_string()
        .contains("All eligible training rows are uncertain"));
    let multi = json!({"messages":[{"role":"user","content":"Q"},
        {"role":"assistant","content":"A"},{"role":"user","content":long},
        {"role":"assistant","content":"B"}]});
    let p = plan(&req, std::slice::from_ref(&multi), 1).unwrap();
    assert_eq!(p["trained_token_fraction"], 0.);
    req["recipe"]["train_on"] = json!("all_assistant");
    let kept = plan(&req, &[multi], 1).unwrap();
    assert_eq!(kept["estimated_tokens"], 2048);
    assert_eq!(kept["trained_token_fraction"], 0.001);
}

#[test]
fn sft_estimates_cannot_veto_trainable_prompts() {
    for prompt in [
        "<think>\n</think>\n".repeat(200),
        "<|fim_pad|>".repeat(300),
        "a".repeat(4000),
    ] {
        let rows = vec![json!({"prompt":prompt, "completion":"A"}); 17];
        for batch in [None, Some(16)] {
            let mut req = request(json!({"kind":"sft","model":"test/tiny-qwen3"}));
            req["split"] = json!({"eval_fraction":0.0});
            if let Some(size) = batch {
                req["recipe"]["batch_size"] = json!(size);
            }
            let p = plan(&req, &rows, 1).unwrap();
            assert_eq!(p["usable_records"], 17);
            assert_eq!(p["estimated_steps"], if batch.is_some() { 2 } else { 3 });
            assert!(p["estimated_tokens"].as_u64().unwrap() > 0);
        }
    }
}

#[test]
fn sft_distinguishes_empty_answers_from_missing_loss() {
    let req = request(json!({"kind":"sft","model":"test/tiny-qwen3"}));
    let p = plan(&req, &[json!({"prompt":"Q","completion":""})], 1).unwrap();
    assert_eq!(p["usable_records"], 1);
    assert!(p["warnings"]
        .to_string()
        .contains("empty assistant answers"));
    let multi = json!({"messages":[{"role":"user","content":"Q"},
        {"role":"assistant","content":"A"},{"role":"user","content":"Q2"},
        {"role":"assistant","content":""}]});
    let p = plan(&req, &[multi], 1).unwrap();
    assert!(p["warnings"]
        .to_string()
        .contains("empty assistant answers"));
    let long = "x ".repeat(3000);
    for row in [
        json!({"prompt":long}),
        json!({"messages":[{"role":"user","content":long},{"role":"assistant","content":"A","train":false}]}),
    ] {
        let err = plan(&req, &[row], 1).unwrap_err().to_string();
        assert!(err.contains("no trained assistant tokens"));
        assert!(!err.contains("truncation"));
    }
}

fn vision_catalog(template: &str) -> grad_core::Catalog {
    let models = json!([{
        "id":"test/vision","family":"llm","adapters":["lora"],"calibrated_lrs":{"sft":0.0007,"distill":0.0007},
        "price_per_million_tokens_usd":0.4,"max_context_tokens":1024,
        "modalities":["text","image"],"template_revision":template
    }]);
    grad_core::Catalog::configured(true, Some(&models.to_string())).unwrap()
}

#[test]
fn sft_estimates_lost_media_separately_from_trailing_text() {
    let mut req = request(
        json!({"kind":"sft","model":"test/vision","train_on":"all_assistant","batch_size":1}),
    );
    req["split"] = json!({"eval_fraction":0.0});
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}});
    let long = json!({"type":"text","text":"x ".repeat(3000)});
    let literal = json!({"type":"text","text":"<|vision_start|>"});
    let padding = json!({"type":"text","text":"<|audio|><|image_pad|>"});
    let audio = json!({"type":"text","text":"<|audio|>"});
    for (template, parts, steps) in [
        ("qwen3.5@1", json!([long, image]), 1),
        ("qwen3.5@1", json!([image, long, literal]), 1),
        ("qwen3.5@1", json!([image, long, padding]), 1),
        ("qwen3.5@1", json!([long, padding]), 2),
        ("qwen3.5@1", json!([image, long, audio]), 2),
        ("qwen3.5@1", json!([long, literal]), 2),
        ("gemma4-e@1", json!([long, audio]), 2),
        ("gemma4-e@1", json!([image, long]), 2),
        ("gemma4-e@1", json!([image, long, audio]), 1),
    ] {
        let row = json!({"messages":[{"role":"user","content":"Q"},
            {"role":"assistant","content":"A"},{"role":"user","content":parts},
            {"role":"assistant","content":"B"}]});
        let p = vision_catalog(template)
            .plan(&req, &[record(), row], 1)
            .unwrap();
        assert_eq!(p["estimated_steps"], steps, "{template}");
    }
}

#[test]
fn qwen_checks_vision_markers_in_later_rendered_segments() {
    let mut req = request(
        json!({"kind":"sft","model":"test/vision","train_on":"all_assistant","batch_size":1}),
    );
    req["split"] = json!({"eval_fraction":0.0});
    let catalog = vision_catalog("qwen3.5@1");
    for tail in [
        json!({"role":"tool","content":"<|vision_start|>"}),
        json!({"role":"assistant","content":"<|vision_end|>"}),
        json!({"role":"assistant","reasoning_content":"<|vision_start|>","content":"B"}),
    ] {
        let row = json!({"messages":[
            {"role":"user","content":"Q"},{"role":"assistant","content":"A"},
            {"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}},
                {"type":"text","text":"x ".repeat(3000)}
            ]},tail
        ]});
        let p = catalog.plan(&req, &[record(), row], 1).unwrap();
        assert_eq!(p["estimated_steps"], 1, "{tail}");
    }
}

#[test]
fn sft_expands_only_structured_media() {
    let mut req = request(json!({"kind":"sft","model":"test/vision","batch_size":1}));
    req["split"] = json!({"eval_fraction":0.0});
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}});
    for (template, parts, images) in [
        (
            "qwen3.5@1",
            json!([{"type":"text","text":"<|image_pad|>".repeat(3)}]),
            0,
        ),
        (
            "gemma4-e@1",
            json!([{"type":"text","text":"<|image|>".repeat(3)}]),
            0,
        ),
        (
            "gemma4-e@1",
            json!([image, {"type":"text","text":"<|audio|><|audio|>"}]),
            1,
        ),
    ] {
        let row = json!({"messages":[{"role":"user","content":parts},{"role":"assistant","content":"A"}]});
        let catalog = vision_catalog(template);
        let rows = [record(), row];
        let p = catalog.plan(&req, &rows, 1).unwrap();
        assert_eq!(p["estimated_steps"], 2, "{template}");
        let legacy = catalog
            .plan_with_rule(&req, &rows, 1, Some("auto@2"))
            .unwrap();
        assert!(legacy["estimated_tokens"].as_u64().unwrap() > 1024);
        let preview = catalog.preview_options(&rows[1], &req["recipe"]).unwrap();
        let tokens = preview["estimated_tokens"].as_u64().unwrap();
        assert!(
            (images * 512..images * 512 + 64).contains(&tokens),
            "{template}: {tokens}"
        );
    }
}

#[test]
fn gemma_warns_only_for_an_empty_rendered_turn_with_a_trained_stop() {
    let catalog = vision_catalog("gemma4-e@1");
    let req = request(json!({"kind":"sft","model":"test/vision","train_on":"all_assistant"}));
    for (a, b, warn) in [("", "A", false), ("A", "", false), ("", "", true)] {
        let row = json!({"messages":[{"role":"user","content":"Q"},
            {"role":"assistant","content":a},{"role":"assistant","content":b}]});
        let p = catalog.plan(&req, &[row], 1).unwrap();
        assert_eq!(
            p["warnings"]
                .to_string()
                .contains("empty assistant answers"),
            warn,
            "{a:?} {b:?}"
        );
    }
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}});
    let row = json!({"messages":[{"role":"user","content":[image,image]},
        {"role":"assistant","content":""}]});
    let warnings = catalog.plan(&req, &[row], 1).unwrap()["warnings"].to_string();
    assert!(warnings.contains("empty assistant answers"));
    assert!(warnings.contains("All eligible training rows are uncertain"));
}

#[test]
fn sft_warns_when_an_earlier_trained_thought_is_stripped_and_only_the_stop_remains() {
    let row = json!({"messages":[{"role":"user","content":"Q"},
        {"role":"assistant","reasoning_content":"thinking","content":""},
        {"role":"user","content":"Q2"},{"role":"assistant","content":"B"}]});
    for (template, preserve, warn) in [
        ("qwen3@3", false, true),
        ("qwen3.5@1", false, true),
        ("qwen3.5@1", true, false),
        ("qwen3.8@1", false, false),
        ("gemma4-e@1", false, true),
    ] {
        let req = request(
            json!({"kind":"sft","model":"test/vision","train_on":"all_assistant",
            "preserve_thinking":preserve}),
        );
        let p = vision_catalog(template)
            .plan(&req, std::slice::from_ref(&row), 1)
            .unwrap();
        assert_eq!(
            p["warnings"]
                .to_string()
                .contains("empty assistant answers"),
            warn,
            "{template}"
        );
    }
}

#[test]
fn sft_keeps_reasoning_and_truncation_warnings_consistent() {
    let mut req = request(json!({"kind":"sft","model":"test/tiny-qwen3","batch_size":1}));
    req["split"] = json!({"eval_fraction":0.0});
    let uncertain = json!({"messages":[{"role":"user","content":"x ".repeat(3000)},
        {"role":"assistant","content":"A","reasoning_content":"Thinking."}]});
    let p = plan(&req, &[record(), uncertain], 1).unwrap();
    assert_eq!(p["estimated_steps"], 1);
    let warnings = p["warnings"].to_string();
    assert!(warnings.contains("estimated to exceed 2048 tokens"));
    assert!(!warnings.contains("0% of assistant turns"));
}

#[test]
fn qwen_special_tokens_count_in_all_prompt_segments() {
    let mut req = request(json!({"kind":"sft","model":"test/tiny-qwen3","batch_size":1}));
    req["split"] = json!({"eval_fraction":0.0});
    let tags = "<|fim_pad|>".repeat(300);
    let row = json!({"messages":[
        {"role":"system","content":tags},
        {"role":"user","content":"Q"},
        {"role":"assistant","content":tags,"reasoning_content":tags},
        {"role":"user","content":"Q2"},
        {"role":"assistant","content":"A"}
    ]});
    let rows = [record(), row];
    let p = plan(&req, &rows, 1).unwrap();
    assert_eq!(p["estimated_steps"], 2);
    assert!(p["estimated_tokens"].as_u64().unwrap() < 1100);
    let legacy = grad_core::plan_with_rule(&req, &rows, 1, Some("auto@2")).unwrap();
    assert!(legacy["estimated_tokens"].as_u64().unwrap() > 2048);
}

#[test]
fn sft_retains_assistant_reasoning_without_visible_answer_text() {
    let req = request(json!({"kind":"sft","model":"test/tiny-qwen3"}));
    let row = json!({"messages":[{"role":"user","content":"Q"},
        {"role":"assistant","content":null,"reasoning_content":"Working it out."}]});
    let p = plan(&req, &[row], 1).unwrap();
    assert_eq!(p["usable_records"], 1);
    assert!(p["trained_token_fraction"].as_f64().unwrap() > 0.0);
}

#[test]
fn preference_training_keeps_its_existing_auto_batch() {
    let records = vec![json!({"prompt":"Q","chosen":"yes","rejected":"no"}); 1000];
    let p = plan(&request(json!({"kind":"dpo"})), &records, 1).unwrap();
    assert_eq!(p["resolved_config"]["batch_size"], 128);
    assert_eq!(p["resolved_config"]["rule_version"], "auto@5");
}

#[test]
fn preview_mask_matches_the_plan_and_explicit_turn_overrides() {
    let row = json!({"messages":[
        {"role":"system","content":"Be brief."},
        {"role":"user","content":"Hi."},
        {"role":"assistant","content":"hello","train":true},
        {"role":"user","content":"Bye."},
        {"role":"assistant","content":"goodbye","train":false}
    ]});
    for model in ["test/tiny-qwen3", "qwen/qwen3.5-2b", "qwen/qwen3.8-27b"] {
        let view = preview(&row, model).unwrap();
        let segments = view["segments"].as_array().unwrap();
        assert!(segments[0]["text"].as_str().unwrap().contains("Be brief."));
        let trained: String = segments
            .iter()
            .filter(|s| s["train"] == true)
            .map(|s| s["text"].as_str().unwrap())
            .collect();
        assert!(trained.contains("hello"));
        assert!(!trained.contains("goodbye"));
        let sum: u64 = segments
            .iter()
            .map(|s| s["estimated_tokens"].as_u64().unwrap())
            .sum();
        let trained: u64 = segments
            .iter()
            .filter(|s| s["train"] == true)
            .map(|s| s["estimated_tokens"].as_u64().unwrap())
            .sum();
        assert_eq!(sum, view["estimated_tokens"]);
        assert_eq!(trained, view["estimated_trained_tokens"]);
        let p = plan(
            &request(json!({"kind":"sft","model":model})),
            std::slice::from_ref(&row),
            1,
        )
        .unwrap();
        assert_eq!(p["estimated_tokens"], sum);
    }
    assert!(preview(&json!({"prompt":"No response"}), "").is_err());
}

#[test]
fn image_preview_counts_one_image_and_omits_payload() {
    fn image(url: &str) -> Value {
        json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]},{"role":"assistant","content":"white"}]})
    }
    let row = image("data:image/png;base64,ABCD");
    let view = preview(&row, "qwen/qwen3.5-2b").unwrap();
    assert!(view["estimated_tokens"].as_u64().unwrap() >= 512);
    assert!(!view.to_string().contains("ABCD"));
    assert!(preview(&row, "test/tiny-qwen3").is_err());
    for url in [
        "https://example.test/x.png",
        "data:image/jpg;base64,...=",
        "data:image/png;base64,=",
    ] {
        assert!(preview(&image(url), "qwen/qwen3.5-2b").is_err());
    }
    let mut bad_role = row.clone();
    bad_role["messages"][0]["role"] = json!("assistant");
    assert!(preview(&bad_role, "qwen/qwen3.5-2b").is_err());
    let mut too_many = row.clone();
    too_many["messages"][0]["content"] =
        Value::Array(vec![row["messages"][0]["content"][0].clone(); 9]);
    assert!(preview(&too_many, "qwen/qwen3.5-2b").is_err());
}

#[test]
fn nf4_is_opt_in_and_does_not_claim_measured_memory() {
    let ordinary = plan(&request(json!({"kind":"sft"})), &[record()], 1).unwrap();
    assert!(ordinary["resolved_config"]["adapter"]
        .get("quantization")
        .is_none());
    assert!(ordinary["min_gpu_memory_gb"].is_number());
    let req = request(json!({"kind":"sft","adapter":{"kind":"lora","quantization":"nf4"}}));
    let p = plan(&req, &[record()], 1).unwrap();
    assert_eq!(p["resolved_config"]["adapter"]["quantization"], "nf4");
    assert!(p["min_gpu_memory_gb"].is_null());
    assert!(p["warnings"].to_string().contains("NF4"));
    assert_eq!(p["estimated_tokens"], ordinary["estimated_tokens"]);
}

#[test]
fn malformed_recipes_are_never_silently_downgraded() {
    let cases = [
        json!({"kind":"unknown"}),
        json!({"kind":"sft","model":"typo"}),
        json!({"kind":"sft","extra":false}),
        json!({"kind":"sft","lr":null}),
        json!({"kind":"sft","lr":0}),
        json!({"kind":"sft","epochs":0}),
        json!({"kind":"sft","batch_size":4097}),
        json!({"kind":"sft","max_steps":10}),
        json!({"kind":"sft","sft_v3":false}),
        json!({"kind":"sft","optimizer":{"betas":[0.9,1]}}),
        json!({"kind":"sft","checkpoint_ttl_days":0}),
        json!({"kind":"sft","warmup":0.55}),
        json!({"kind":"sft","eval_every":"never"}),
        json!({"kind":"sft","train_on":"everything"}),
        json!({"kind":"sft","thinking":"on"}),
        json!({"kind":"sft","adapter":{"kind":"lora","rank":0}}),
        json!({"kind":"sft","adapter":{"kind":"lora","quantization":"nf8"}}),
        json!({"kind":"sft","adapter":{"kind":"lora","quantization":"nf4","merge_on_export":true}}),
        json!({"kind":"dpo","adapter":{"kind":"lora","quantization":"nf4"}}),
        json!({"kind":"sft","beta":0.1}),
        json!({"kind":"sft","query_prefix":"query:"}),
        json!({"kind":"sft","teacher":"test/tiny-qwen3-teacher"}),
        json!({"kind":"sft","loss":{"kind":"dpo"}}),
        json!({"kind":"dpo","beta":0.1,"loss":{"kind":"dpo","beta":0.2}}),
        json!({"kind":"reward","rubric":""}),
        json!({"kind":"grpo","validator":"regex","validator_pattern":"["}),
        json!({"kind":"grpo","group_size":1}),
        json!({"kind":"grpo","max_tokens":9000}),
        json!({"kind":"grpo","kl_coef":-1}),
        json!({"kind":"distill","model":"test/tiny-qwen3","teacher":"test/tiny-qwen3"}),
        json!({"kind":"cartridge","model":"test/tiny-qwen3","num_tokens":1}),
        json!({"kind":"decision","questions":{"ok":{"type":"choice","criteria":["only"]}}}),
        json!({"kind":"router","score_range":[1,0]}),
        json!({"kind":"embedding","model":"test/tiny-bert","matryoshka_dims":[32,32]}),
    ];
    for recipe in cases {
        let req = request(recipe);
        let err = plan(&req, &[record()], 1).expect_err(&req.to_string());
        assert!(!err.is_unsupported(), "{req}");
    }
}

#[test]
fn registry_and_service_only_requests_are_explicit() {
    for recipe in [
        json!({"kind":"sft","model":"example@latest"}),
        json!({"kind":"sft","evals":[{"name":"quality"}]}),
        json!({"kind":"distill","model":"test/tiny-qwen3","rollout":{"kind":"off_policy"}}),
    ] {
        assert!(plan(&request(recipe), &[record()], 1)
            .unwrap_err()
            .is_unsupported());
    }
}

fn trajectory(role: &str, answer: &str) -> Value {
    json!({
        "schema":"grad.trajectory/1",
        "group_id":"pair",
        "role":role,
        "input":{"messages":[{"role":"user","content":"How many?"}]},
        "output":{"turns":[{"role":"assistant","content":answer}]}
    })
}

#[test]
fn preference_groups_require_both_sides_and_scored_answers_require_a_target() {
    let chosen = trajectory("chosen", "Two");
    let rejected = trajectory("rejected", "One");
    let dpo = request(json!({"kind":"dpo"}));
    assert!(plan(&dpo, std::slice::from_ref(&chosen), 1).is_err());
    let planned = plan(&dpo, &[chosen, rejected], 1).unwrap();
    assert_eq!(planned["usable_records"], 1);
    assert!(planned["estimated_tokens"].as_u64().unwrap() > 0);
    let reward = request(json!({"kind":"reward","rubric":"grade"}));
    for row in [
        json!({"prompt":"Q","scores":{"grade":0.2}}),
        json!({"prompt":"Q","scores":{"grade":1.1},"completion":"A"}),
        record(),
    ] {
        assert!(plan(&reward, &[row], 1).is_err());
    }
}

#[test]
fn preference_pairs_strip_a_repeated_prompt_before_estimation() {
    let req = request(json!({"kind":"dpo"}));
    let simple = json!({"prompt":"Q","chosen":"yes","rejected":"no"});
    let repeated = json!({
        "prompt":"Q",
        "chosen":[{"role":"user","content":"Q"},{"role":"assistant","content":"yes"}],
        "rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"no"}]
    });
    let p = plan(&req, &[simple], 1).unwrap();
    assert_eq!(p, plan(&req, std::slice::from_ref(&repeated), 1).unwrap());
    let implicit = json!({"chosen":repeated["chosen"],"rejected":repeated["rejected"]});
    assert_eq!(p, plan(&req, &[implicit], 1).unwrap());

    for identical in [
        json!({"prompt":"Q","chosen":"yes","rejected":"yes"}),
        json!({"chosen":repeated["chosen"],"rejected":repeated["chosen"]}),
    ] {
        let error = plan(&req, &[identical], 1).unwrap_err().to_string();
        assert!(error.contains("are identical"), "{error}");
    }
}

#[test]
fn dpo_counts_a_trajectory_group_only_when_a_pair_survives() {
    let mut req = request(json!({"kind":"dpo"}));
    req["split"] = json!({"eval_fraction":0});
    let mut rows = vec![trajectory("chosen", "Two"), trajectory("rejected", "Two")];
    let error = plan(&req, &rows, 1).unwrap_err().to_string();
    assert!(error.contains("are identical"), "{error}");

    rows.push(json!({"prompt":"2+2?","chosen":"4","rejected":"3"}));
    let mixed = plan(&req, &rows, 1).unwrap();
    assert_eq!(mixed["usable_records"], 1);
    assert!(mixed["warnings"].to_string().contains("2 of 3 records"));
    let saved = grad_core::plan_with_rule(&req, &rows, 1, Some("auto@2")).unwrap();
    assert_eq!(saved["usable_records"], 2);

    rows.push(trajectory("rejected", "One"));
    let partial = plan(&req, &rows, 1).unwrap();
    assert_eq!(partial["usable_records"], 2);
    assert!(partial["warnings"].to_string().contains("1 of 4 records"));
    rows.remove(1);
    let clean = plan(&req, &rows, 1).unwrap();
    assert_eq!(partial["estimated_tokens"], clean["estimated_tokens"]);
    assert_eq!(partial["estimated_steps"], clean["estimated_steps"]);

    rows[2]["input"]["messages"][0]["content"] = json!("Another question");
    let error = plan(&req, &rows, 1).unwrap_err().to_string();
    assert!(error.contains("different prompts"), "{error}");
}

#[test]
fn dpo_validates_completions_after_extracting_messages() {
    let mut req = request(json!({"kind":"dpo"}));
    req["split"] = json!({"eval_fraction":0});
    for content in [
        json!("  "),
        json!(null),
        json!([{"type":"text","text":" "}]),
    ] {
        let row =
            json!({"prompt":"Q","chosen":[{"role":"assistant","content":content}],"rejected":"no"});
        let error = plan(&req, std::slice::from_ref(&row), 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-empty 'chosen'"), "{error}");
        assert!(grad_core::plan_with_rule(&req, &[row], 1, Some("auto@2")).is_ok());
    }
    let reasoning = json!({"prompt":"Q","chosen":[{"role":"assistant","content":"","reasoning_content":"think"}],"rejected":"no"});
    assert_eq!(plan(&req, &[reasoning], 1).unwrap()["usable_records"], 1);

    let numeric = json!({"prompt":"Q","chosen":[{"role":"assistant","content":[{"type":"text","text":42}]}],"rejected":"no"});
    let blank = json!({"prompt":"Q","chosen":"","rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]});
    assert_eq!(
        plan(&req, &[numeric, blank], 1).unwrap()["usable_records"],
        1
    );

    let mut rows = vec![trajectory("chosen", "Two"), trajectory("rejected", " ")];
    let error = plan(&req, &rows, 1).unwrap_err().to_string();
    assert!(error.contains("non-empty 'rejected'"), "{error}");
    rows.push(trajectory("rejected", "One"));
    rows.push(json!({"group_id":"pair","role":"rejected","prompt":"unrelated"}));
    let mixed = plan(&req, &rows, 1).unwrap();
    assert_eq!(mixed["usable_records"], 1);
    assert!(mixed["warnings"].to_string().contains("2 of 4 records"));
}

#[test]
fn dpo_checks_ambiguous_numbers_after_stripping_shared_turns() {
    let mut req = request(json!({"kind":"dpo"}));
    req["split"] = json!({"eval_fraction":0});
    let user = json!({"role":"user","content":"Q"});
    let answer = |v: Value| json!({"role":"assistant","content":[{"type":"text","text":v}]});
    let digits = "[18446744073709551616]";
    let mut row = json!({
        "chosen":[user, answer(serde_json::from_str(digits).unwrap())],
        "rejected":[user, answer(json!(digits)), answer(json!("extra"))]
    });
    let err = plan(&req, &[row.clone()], 1).unwrap_err().to_string();
    assert!(err.contains("Quote large numbers"), "{err}");

    // With an explicit prompt, the shared assistant answer is retained.
    row["prompt"] = json!("Q");
    assert_eq!(plan(&req, &[row.clone()], 1).unwrap()["usable_records"], 1);
    row["chosen"]
        .as_array_mut()
        .unwrap()
        .push(answer(json!(" ")));
    let err = plan(&req, &[row.clone()], 1).unwrap_err().to_string();
    assert!(err.contains("Quote large numbers"), "{err}");
    row["chosen"][2] = answer(json!("different"));
    assert_eq!(plan(&req, &[row], 1).unwrap()["usable_records"], 1);
}

#[test]
fn dpo_skips_pairs_unusable_under_both_numeric_spellings() {
    let mut req = request(json!({"kind":"dpo"}));
    req["split"] = json!({"eval_fraction":0});
    let valid = json!({"prompt":"Q","chosen":"yes","rejected":"no"});
    let clean = plan(&req, std::slice::from_ref(&valid), 1).unwrap();
    let answer = |v: Value| json!({"role":"assistant","content":[{"type":"text","text":v}]});
    let digits = "[18446744073709551616]";
    let mut row = json!({
        "chosen":[answer(serde_json::from_str(digits).unwrap())],
        "rejected":[answer(json!(digits)), answer(json!("extra"))]
    });
    let mixed = plan(&req, &[valid.clone(), row.clone()], 1).unwrap();
    assert_eq!(mixed["usable_records"], 1);
    assert_eq!(mixed["estimated_tokens"], clean["estimated_tokens"]);

    // A shared first turn would now supply a prompt for two distinct replies.
    row["chosen"]
        .as_array_mut()
        .unwrap()
        .push(answer(json!("different")));
    let err = plan(&req, &[valid, row], 1).unwrap_err().to_string();
    assert!(err.contains("Quote large numbers"), "{err}");
}

#[test]
fn local_dpo_snapshot_preserves_source_integer_text() {
    for (token, expected) in [
        ("18446744073709551615", None),
        ("-9223372036854775808", None),
        ("-9223372036854775809", Some("-9223372036854775809")),
        ("-0", Some("0")),
        ("-0.0", Some("-0.0")),
        (
            r#"{"b":[18446744073709551617,1e20],"a":-0}"#,
            Some("{'b': [18446744073709551617, 1e+20], 'a': 0}"),
        ),
        (r#"{"18446744073709551616":"18446744073709551616"}"#, None),
        ("18446744073709551616.0", Some("1.8446744073709552e+19")),
        ("1e20", Some("1e+20")),
        (
            r#"[18446744073709551617,"\ud83e\udee9"]"#,
            Some(r"[18446744073709551617, '\U0001fae9']"),
        ),
    ] {
        let line = r#"{"schema":"grad.trajectory/1","group_id":"pair","role":"chosen",
            "metadata":{"id":"18446744073709551617"},
            "output":{"turns":[{"role":"assistant","content":[{"type":"text","text":TOKEN}]}]}}"#
            .replace("TOKEN", token);
        let mut expected_row: Value = serde_json::from_str(&line).unwrap();
        if let Some(text) = expected {
            expected_row["output"]["turns"][0]["content"][0]["text"] = json!(text);
        }
        let row = grad_core::prepare_dpo_snapshot(&line).unwrap();
        assert_eq!(row, expected_row, "{token}");
    }
}

#[test]
fn dpo_detects_a_partial_numeric_prefix_that_supplies_a_prompt() {
    let mut req = request(json!({"kind":"dpo","model":"test/tiny-qwen3"}));
    req["split"] = json!({"eval_fraction":0});
    let answer = |v: Value| json!({"role":"assistant","content":[{"type":"text","text":v}]});
    let digits = "[18446744073709551616]";
    let first = answer(serde_json::from_str(digits).unwrap());
    let last = answer(json!([1e20]));
    for middle in [vec![], vec![answer(json!("shared"))]] {
        let mut chosen = vec![first.clone()];
        let mut rejected = vec![answer(json!(digits))];
        chosen.extend_from_slice(&middle);
        rejected.extend_from_slice(&middle);
        chosen.push(last.clone());
        rejected.push(answer(json!("[100000000000000000000]")));
        let mut row = json!({"chosen":chosen, "rejected":rejected});
        let err = plan(&req, &[row.clone()], 1).unwrap_err().to_string();
        assert!(err.contains("Quote large numbers"), "{err}");

        // Production templates require a user message. Don't silently skip
        // the ambiguous row in a mixed dataset and fail later during rendering.
        let mut production = request(json!({"kind":"dpo"}));
        production["split"] = req["split"].clone();
        let valid = json!({"prompt":"Q","chosen":"yes","rejected":"no"});
        let err = plan(&production, &[valid, row.clone()], 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Quote large numbers"), "{err}");

        // Quoting each value as rendered by the trainer removes the ambiguity.
        row["chosen"][0] = answer(json!(digits));
        row["chosen"][middle.len() + 1] = answer(json!("[1e+20]"));
        assert_eq!(plan(&req, &[row], 1).unwrap()["usable_records"], 1);
    }
}

#[test]
fn dpo_normalizes_text_parts_before_comparing_and_estimating() {
    let mut req = request(json!({"kind":"dpo"}));
    req["split"] = json!({"eval_fraction":0});
    let answer = |v: Value| json!([{"role":"assistant","content":[{"type":"text","text":v}]}]);
    let row = |a, b| json!({"prompt":"Q","chosen":answer(a),"rejected":answer(b)});
    let same = row(json!(42), json!("42"));
    assert!(plan(&req, &[same], 1)
        .unwrap_err()
        .to_string()
        .contains("identical"));
    for (value, rendered) in [
        (json!(1.2e-5), "1.2e-05"),
        (json!(1e20), "1e+20"),
        (
            json!(["\u{200b}", "\u{ad}", "\u{e0001}"]),
            r"['\u200b', '\xad', '\U000e0001']",
        ),
        (json!(["\u{1fae9}"]), r"['\U0001fae9']"),
        (json!({"é": ["水"]}), r"{'\xe9': ['\u6c34']}"),
        (json!([1e-8]), "[1e-08]"),
        (json!(-1e-9), "-1e-09"),
        (
            json!({"z":[true,null],"a":"it's a test"}),
            r#"{'z': [True, None], 'a': "it's a test"}"#,
        ),
        (
            json!(["a\nb", "a\tb", "a\\b"]),
            r#"['a\nb', 'a\tb', 'a\\b']"#,
        ),
    ] {
        let identical = row(value, json!(rendered));
        let error = plan(&req, &[identical], 1).unwrap_err().to_string();
        assert!(error.contains("identical"), "{error}");
    }
    let literal = row(json!(["\u{1fae9}"]), json!("['\u{1fae9}']"));
    assert_eq!(plan(&req, &[literal], 1).unwrap()["usable_records"], 1);
    for (value, rendered) in [
        (json!(true), "True"),
        (json!(false), "False"),
        (Value::Null, "None"),
    ] {
        let distinct = row(value.clone(), json!(value.to_string()));
        assert_eq!(plan(&req, &[distinct], 1).unwrap()["usable_records"], 1);
        let same = row(value, json!(rendered));
        assert!(plan(&req, &[same], 1)
            .unwrap_err()
            .to_string()
            .contains("identical"));
    }
    // Parse the payload just like a stored dataset segment. The original
    // integer's digits are no longer recoverable from a rounded f64.
    let large: Value = serde_json::from_str(r#"{"prompt":"Q","chosen":[{"role":"assistant","content":[{"type":"text","text":18446744073709551616}]}],"rejected":[{"role":"assistant","content":[{"type":"text","text":"18446744073709551616"}]}]}"#).unwrap();
    let err = plan(&req, &[large], 1).unwrap_err().to_string();
    assert!(err.contains("Quote large numbers"), "{err}");
    for (payload, rendered) in [
        ("[18446744073709551616]", "[18446744073709551616]"),
        (
            r#"{"a":[-18446744073709551616,18446744073709551617]}"#,
            "{'a': [-18446744073709551616, 18446744073709551617]}",
        ),
    ] {
        let nested: Value = serde_json::from_str(payload).unwrap();
        for pair in [
            row(nested.clone(), json!(rendered)),
            row(json!(rendered), nested.clone()),
        ] {
            let err = plan(&req, &[pair], 1).unwrap_err().to_string();
            assert!(err.contains("Quote large numbers"), "{err}");
        }
        let different = row(nested, json!(format!("{rendered} more")));
        assert_eq!(plan(&req, &[different], 1).unwrap()["usable_records"], 1);
    }
    for value in [1e20, -1e20, 1e30] {
        let float = row(json!(value), json!("different"));
        assert_eq!(plan(&req, &[float], 1).unwrap()["usable_records"], 1);
    }
    let mut multipart: Value = serde_json::from_str(r#"{
        "prompt":"Q",
        "chosen":[{"role":"assistant","content":[{"type":"text","text":[18446744073709551616]},{"type":"text","text":"yes"}]}],
        "rejected":[{"role":"assistant","content":[{"type":"text","text":"[18446744073709551616]"},{"type":"text","text":"no"}]}]
    }"#).unwrap();
    assert_eq!(
        plan(&req, std::slice::from_ref(&multipart), 1).unwrap()["usable_records"],
        1
    );
    multipart["rejected"][0]["content"][1]["text"] = json!("yes");
    let err = plan(&req, &[multipart], 1).unwrap_err().to_string();
    assert!(err.contains("Quote large numbers"), "{err}");
    let quoted = row(json!("18446744073709551616"), json!("18446744073709551617"));
    assert_eq!(plan(&req, &[quoted], 1).unwrap()["usable_records"], 1);
    let exact = row(json!(u64::MAX), json!(u64::MAX.to_string()));
    assert!(plan(&req, &[exact], 1)
        .unwrap_err()
        .to_string()
        .contains("identical"));
    let distinct = row(json!(1), json!(1.0));
    let clean = plan(&req, std::slice::from_ref(&distinct), 1).unwrap();
    let user = json!({"role":"user","content":"Q"});
    let blank =
        json!({"messages":[],"chosen":[user],"rejected":[user,{"role":"assistant","content":"x"}]});
    let mixed = plan(&req, &[distinct, blank], 1).unwrap();
    assert_eq!(mixed["usable_records"], 1);
    assert_eq!(mixed["estimated_tokens"], clean["estimated_tokens"]);
    let object = json!({"answer":"x".repeat(512)});
    let string = json!(format!("{{'answer': '{}'}}", "x".repeat(512)));
    let structured = plan(&req, &[row(object, json!("no"))], 1).unwrap();
    let plain = plan(&req, &[row(string, json!("no"))], 1).unwrap();
    assert_eq!(structured["estimated_tokens"], plain["estimated_tokens"]);
    assert!(
        structured["estimated_tokens"].as_u64().unwrap()
            > clean["estimated_tokens"].as_u64().unwrap()
    );
}

#[test]
fn dpo_mixed_dataset_counts_only_valid_preference_pairs() {
    let mut req = request(json!({"kind":"dpo"}));
    req["split"] = json!({"eval_fraction":0});
    let valid = json!({"prompt":"2+2?","chosen":"4","rejected":"3"});
    let clean = plan(&req, std::slice::from_ref(&valid), 1).unwrap();
    let records = [
        valid,
        json!({"prompt":"2+2?","chosen":"4","rejected":"4"}),
        json!({"prompt":"2+2?","chosen":"4","rejected":"  "}),
    ];
    assert_eq!(plan(&req, &records[..2], 1).unwrap()["usable_records"], 1);
    let mixed = plan(&req, &records, 1).unwrap();
    assert_eq!(mixed["usable_records"], 1);
    assert_eq!(mixed["estimated_steps"], clean["estimated_steps"]);
    assert_eq!(mixed["estimated_tokens"], clean["estimated_tokens"]);
    let warnings = mixed["warnings"].to_string();
    assert!(warnings.contains("2 of 3 records"), "{warnings}");
    assert!(warnings.contains("are identical"), "{warnings}");
    assert!(
        warnings.contains("non-empty 'rejected' response"),
        "{warnings}"
    );
}

#[test]
fn mixed_inputs_report_skipped_rows_and_infer_targets() {
    let mut req = request(json!({"kind":"sft","model":"test/tiny-qwen3"}));
    req["split"] = json!({"eval_fraction":0});
    let records = [
        json!({"prompt":"Q","expected_output":42}),
        json!({"prompt":"Q","expected_output":{"content":"yes"}}),
        json!({"prompt":"Q","expected_output":{"label":"A"}}),
        json!({"prompt":"Q","expected_output":{"messages":[{"role":"assistant","content":"A"}]}}),
        trajectory("chosen", "Two"),
        json!({"id":"missing","prompt":"No target"}),
        json!({"messages":[{"role":"assistant","content":"No prompt"}]}),
    ];
    let p = plan(&req, &records, 1).unwrap();
    assert_eq!(p["usable_records"], 5);
    assert!(p["warnings"].to_string().contains("2 of 7 records"));
    assert!(p["warnings"].to_string().contains("missing"));
    assert!(plan(&req, &records[5..], 1).is_err());
}

#[test]
fn standalone_grpo_accepts_unicode_regex_validators() {
    for pattern in [r"####\s*\d+", r"\p{L}+"] {
        let req = request(json!({"kind":"grpo","validator":"regex","validator_pattern":pattern}));
        plan(&req, &[json!({"prompt":"Q","expected_output":"42"})], 1).unwrap();
    }
}

#[test]
fn grpo_uses_references_across_record_shapes_and_caps_steps() {
    let mut req =
        request(json!({"kind":"grpo","batch_size":1,"max_steps":2,"system_prompt":"Be precise."}));
    req["split"] = json!({"eval_fraction":0});
    let records = [
        json!({"prompt":"Q","expected_output":42}),
        json!({"prompt":"Q","expected_output":{"label":"A"}}),
        json!({"prompt":"Q","expected_output":{"target":"A"}}),
        trajectory("chosen", "Two"),
        json!({"messages":[{"role":"system","content":"Help."},{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}),
        json!({"prompt":"No reference"}),
        json!({"messages":[{"role":"system","content":"No user."}]}),
    ];
    let limited = plan(&req, &records, 1).unwrap();
    assert_eq!(limited["usable_records"], 5);
    assert_eq!(limited["estimated_steps"], 2);
    req["recipe"]["max_steps"] = json!(100);
    let all = plan(&req, &records, 1).unwrap();
    assert!(all["estimated_tokens"].as_u64() > limited["estimated_tokens"].as_u64());
}

#[test]
fn grpo_admits_user_images_only_on_image_models() {
    let catalog = |modalities: Value| {
        let models = json!([{
            "id":"test/vision","family":"llm","adapters":["lora"],"calibrated_lrs":{"grpo":0.00002},
            "price_per_million_tokens_usd":0.4,"max_context_tokens":1024,
            "modalities":modalities,"template_revision":"qwen3.5@1"
        }]);
        grad_core::Catalog::configured(true, Some(&models.to_string())).unwrap()
    };
    let mut req = request(
        json!({"kind":"grpo","model":"test/vision","validator":"exact_match","batch_size":1,"max_tokens":16}),
    );
    req["split"] = json!({"eval_fraction":0.0});
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}});
    let asked = json!({"messages":[{"role":"user","content":[image, {"type":"text","text":"Top bar?"}]}],
        "expected_output":"42"});
    let vision = catalog(json!(["text", "image"]));
    assert_eq!(
        vision.plan(&req, std::slice::from_ref(&asked), 1).unwrap()["usable_records"],
        1
    );

    let answered = json!({"messages":[{"role":"user","content":"Q"},
        {"role":"assistant","content":[image]}],"expected_output":"42"});
    let err = vision.plan(&req, &[answered], 1).unwrap_err().to_string();
    assert!(err.contains("Only user and tool messages"), "{err}");

    let err = catalog(json!(["text"]))
        .plan(&req, &[asked], 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("image-capable model"), "{err}");
}

#[test]
fn grpo_warns_that_oversized_image_prompts_are_skipped_not_truncated() {
    let models = json!([{
        "id":"test/vision","family":"llm","adapters":["lora"],"calibrated_lrs":{"grpo":0.00002},
        "price_per_million_tokens_usd":0.4,"max_context_tokens":1024,
        "modalities":["text","image"],"template_revision":"qwen3.5@1"
    }]);
    let catalog = grad_core::Catalog::configured(true, Some(&models.to_string())).unwrap();
    let mut req = request(
        json!({"kind":"grpo","model":"test/vision","validator":"exact_match","batch_size":1,"max_tokens":16}),
    );
    req["split"] = json!({"eval_fraction":0.0});
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}});
    let ask = |text: String, with_image: bool| {
        let mut content = vec![json!({"type":"text","text":text})];
        if with_image {
            content.insert(0, image.clone());
        }
        json!({"messages":[{"role":"user","content":content}],"expected_output":"42"})
    };
    let short = ask("Top bar?".into(), true);
    let long_image = ask("x ".repeat(3000), true);
    let long_text = ask("x ".repeat(3000), false);
    let words = |p: &Value| p["warnings"].to_string();

    let fits = catalog.plan(&req, std::slice::from_ref(&short), 1).unwrap();
    let mixed = catalog
        .plan(
            &req,
            &[short.clone(), long_image.clone(), long_text.clone()],
            1,
        )
        .unwrap();
    // The oversized image record stays usable (only the trainer knows its real size) ...
    assert_eq!(mixed["usable_records"], 3);
    let w = words(&mixed);
    assert!(
        w.contains("1 training image records are estimated to exceed 1024 tokens"),
        "{w}"
    );
    assert!(
        w.contains("skips an image prompt that does not fit instead of truncating it"),
        "{w}"
    );
    assert!(w.contains("Step and token estimates exclude them"), "{w}");
    // ... the text record keeps the ordinary truncation warning, counted without the image one ...
    assert!(
        w.contains("1 training records exceed 1024 tokens and will be truncated"),
        "{w}"
    );
    // ... and the schedule covers the two rows that will train.
    assert_eq!(mixed["estimated_steps"], 2);
    let text_only = catalog
        .plan(&req, &[short.clone(), long_text.clone()], 1)
        .unwrap();
    assert_eq!(mixed["estimated_tokens"], text_only["estimated_tokens"]);
    assert!(!words(&fits).contains("image records"));
    assert!(!words(&text_only).contains("image records"));

    // When every training row may be skipped, the plan still stands but says so.
    let only = catalog
        .plan(&req, std::slice::from_ref(&long_image), 1)
        .unwrap();
    assert_eq!(only["usable_records"], 1);
    assert_eq!(only["estimated_steps"], 1);
    assert!(words(&only).contains("Training may have no usable examples"));

    // Held-out image prompts that may not fit are reported too.
    req["split"] = json!({"eval_fraction":0.5,"seed":3});
    let held: Vec<Value> = (0..8)
        .map(|i| {
            let mut r = if i % 2 == 0 {
                long_image.clone()
            } else {
                short.clone()
            };
            r["id"] = json!(format!("r{i}"));
            r
        })
        .collect();
    let split = catalog.plan(&req, &held, 1).unwrap();
    assert_eq!(split["usable_records"], 8);
    assert!(
        words(&split).contains("held-out image records"),
        "{}",
        words(&split)
    );

    // Only held-out records oversized: no training-records sentence.
    let rows: Vec<Value> = (0..12)
        .map(|i| {
            let mut r = if i < 6 {
                short.clone()
            } else {
                long_image.clone()
            };
            r["id"] = json!(format!("r{i}"));
            r
        })
        .collect();
    let plans: Vec<Value> = (0..40)
        .filter_map(|seed| {
            req["split"] = json!({"eval_fraction":0.5,"seed":seed});
            catalog.plan(&req, &rows, 1).ok()
        })
        .collect();
    let eval_only = plans.iter().find(|p| {
        !words(p).contains("training image records") && words(p).contains("held-out image records")
    });
    assert!(
        eval_only.is_some(),
        "no split put every oversized record in held-out"
    );
    assert!(!words(eval_only.unwrap()).contains("0 training image records"));
}

#[test]
fn grpo_plans_the_prompt_the_trainer_samples_including_a_final_tool_result() {
    let models = json!([{
        "id":"test/vision","family":"llm","adapters":["lora"],"calibrated_lrs":{"grpo":0.00002},
        "price_per_million_tokens_usd":0.4,"max_context_tokens":1024,
        "modalities":["text","image"],"template_revision":"qwen3.5@1"
    }]);
    let catalog = grad_core::Catalog::configured(true, Some(&models.to_string())).unwrap();
    let mut req = request(
        json!({"kind":"grpo","model":"test/vision","validator":"exact_match","batch_size":1,"max_tokens":16}),
    );
    req["split"] = json!({"eval_fraction":0.0});
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,ABCD"}});
    let call = json!({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function",
        "function":{"name":"screenshot","arguments":"{}"}}]});
    // The tool result carries the image and a long caption: the trainer samples from it.
    let ends_in_tool = json!({"messages":[{"role":"user","content":"What does it show?"}, call,
        {"role":"tool","tool_call_id":"c1","content":[image, {"type":"text","text":"x ".repeat(3000)}]}],
        "expected_output":"42"});
    let p = catalog.plan(&req, &[ends_in_tool], 1).unwrap();
    let w = p["warnings"].to_string();
    assert!(
        w.contains("1 training image records are estimated to exceed"),
        "{w}"
    );
}

#[test]
fn decision_tasks_check_label_ranges_schema_conflicts_and_missing_answers() {
    let questions = json!({"rating":{"type":"score","score_range":[1,5]}});
    let req = request(json!({"kind":"decision"}));
    let row = json!({"questions":questions,"state":{"case":1},"expected_output":{"rating":4}});
    assert_eq!(
        plan(&req, std::slice::from_ref(&row), 1).unwrap()["usable_records"],
        1
    );
    for invalid in [
        json!({"questions":questions,"state":{},"expected_output":{"rating":6}}),
        json!({"questions":questions,"state":{},"expected_output":{"other":true}}),
        json!({"questions":questions,"state":{},"expected_output":"no"}),
        json!({"questions":{"rating":{"type":"noul"}},"state":{},"expected_output":{"rating":true}}),
        json!({"questions":{"rating":{"type":"score","score_range":[1,150]}},"state":{},"expected_output":{"rating":2}}),
    ] {
        assert!(plan(&req, &[row.clone(), invalid], 1).is_err());
    }
    let schema = request(json!({"kind":"decision","questions":{
        "score":{"type":"score","criteria":["bad","good"]},
        "tag":{"type":"choice","instructions":"Pick one","criteria":["x","y"]},
        "ok":{"type":"noul"}
    }}));
    let partial = json!({"state":{},"expected_output":{"score":1,"tag":"x"}});
    let p = plan(&schema, &[partial], 1).unwrap();
    assert!(p["warnings"].to_string().contains("answers are missing"));
    for question in [
        json!({"type":"score","criteria":["a","b"],"levels":[1,"1"]}),
        json!({"type":"score","criteria":["a","b"],"levels":[false,"ok"]}),
        json!({"type":"choice","levels":["a","b"]}),
        json!({"type":"noul","criteria":{"other":"unknown"}}),
        json!({"type":"noul","typo":1}),
        json!({"type":"invalid"}),
    ] {
        let schema = request(json!({"kind":"decision","questions":{"rating":question}}));
        assert!(plan(&schema, std::slice::from_ref(&row), 1).is_err());
    }
}

#[test]
fn router_reports_missing_fallback_scores_and_session_skew() {
    let mut req = request(json!({
        "kind":"router","model":"test/tiny-qwen3","candidates":["m/a","m/b"],
        "fallback":"m/b","score_range":[1,5],"batch_size":1,"epochs":2,"lr":0.001
    }));
    req["split"] = json!({"eval_fraction":0});
    let rows = [
        json!({"prompt":"Q","group_id":"1","session_id":"x","metadata":{"model":"m/a"},"scores":{"quality":4}}),
        json!({"prompt":"R","group_id":"2","session_id":"y","scores":{"m/a":3,"m/b":5}}),
    ];
    let p = plan(&req, &rows, 1).unwrap();
    let summary = &p["router_summary"];
    assert_eq!(summary["missing_fallback_groups"], 1);
    assert_eq!(summary["partial_groups"], 1);
    assert_eq!(summary["session_skew"]["unique_sessions"], 2);
    assert!(p["warnings"].to_string().contains("ignores"));
    req["recipe"]["fallback"] = json!("not-a-candidate");
    assert!(plan(&req, &rows, 1).is_err());
}

#[test]
fn off_policy_prices_only_the_student_and_never_reserves_a_teacher_gpu() {
    let mut req = request(json!({"kind":"distill","model":"test/tiny-qwen3",
        "teacher":"external/teacher","rollout":{"kind":"off_policy","max_new_tokens":8}}));
    req["split"] = json!({"eval_fraction":0});
    let records = [json!({"prompt":"What is two?"})];
    assert!(plan(&req, &records, 2).unwrap_err().is_unsupported());
    let p = grad_core::plan_with_labels(req, &records, 2).unwrap();
    assert!(p["teacher"].is_null());
    assert_eq!(p["cost_breakdown"]["teacher_usd"], 0.);
    assert_eq!(
        p["resolved_config"]["recipe_params"]["rollout"],
        json!({"kind":"off_policy","max_new_tokens":8})
    );
    assert!(p["resolved_config"]["recipe_params"]["teacher_token_weight"].is_null());
    let model = models(true)
        .into_iter()
        .find(|m| m["id"] == "test/tiny-qwen3")
        .unwrap();
    assert_eq!(p["min_gpu_memory_gb"], model["min_gpu_memory_gb"]);
}

#[test]
fn label_recipes_reject_incompatible_settings() {
    for recipe in [
        json!({"kind":"distill","model":"test/tiny-qwen3","teacher":"external/teacher","rollout":{"kind":"off_policy","max_new_tokens":"auto"}}),
        json!({"kind":"router","model":"test/tiny-qwen3","models":["a","b"],"rubric":[{"kind":"validator","validator":"non_empty"}],"score_range":[1,5]}),
    ] {
        let err = grad_core::plan_with_labels(request(recipe), &[record()], 2).unwrap_err();
        assert!(!err.is_unsupported());
    }
}

#[test]
fn effort_reaches_training_and_preview_without_changing_defaults() {
    let row = json!({"messages":[{"role":"user","content":"Hi."},
        {"role":"assistant","reasoning_content":"Think.","content":"Hello."}]});
    let mut recipe = json!({"kind":"sft","model":"qwen/qwen3.8-27b","thinking":"on"});
    let default = grad_core::preview_options(&row, &recipe).unwrap();
    let rows = [row.clone(), row.clone()];
    let config =
        |r: &Value| plan(&request(r.clone()), &rows, 1).unwrap()["resolved_config"].clone();
    assert!(config(&recipe).get("reasoning_effort").is_none());
    for effort in ["low", "medium", "xhigh"] {
        recipe["reasoning_effort"] = json!(effort);
        assert_eq!(config(&recipe)["reasoning_effort"], effort);
        let preview = grad_core::preview_options(&row, &recipe).unwrap();
        assert_eq!(preview == default, effort == "xhigh");
    }
    recipe["reasoning_effort"] = json!("high");
    assert!(grad_core::preview_options(&row, &recipe).is_err());
    assert!(plan(&request(recipe), &rows, 1).is_err());
}

#[test]
fn embedding_checks_temperature_before_queueing() {
    let rows = [json!({"query":"chair", "positive":"felt pads","negatives":["hammer"]})];
    for temp in [1e-25, 5e-7, 1e-6, 0.05] {
        for recipe in [
            json!({"kind":"embedding","temp":temp}),
            json!({"kind":"embedding","loss":{"kind":"infonce","temp":temp}}),
        ] {
            let result = plan(&request(recipe), &rows, 1);
            assert_eq!(result.is_ok(), temp >= 1e-6, "{result:?}");
        }
    }
}

#[test]
fn embedding_uses_catalog_encoder_and_native_pooling() {
    let rows: Vec<_> = (0..32)
        .map(|i| json!({"query":format!("problem {i}"), "positive":format!("product {i}")}))
        .collect();
    for (recipe, size) in [
        (json!({"kind":"embedding"}), "small"),
        (
            json!({"kind":"embedding","model":"baai/bge-base-en-v1.5"}),
            "base",
        ),
    ] {
        let p = plan(&request(recipe), &rows, 1).unwrap();
        let config = &p["resolved_config"];
        assert_eq!(config["model"], format!("baai/bge-{size}-en-v1.5"));
        assert_eq!(config["recipe_params"]["pool"], "cls");
        assert_eq!(config["adapter"]["kind"], "encoder_full");
    }
}

#[test]
fn inkling_rejects_nf4_before_execution() {
    let req = request(
        json!({"kind":"sft","model":"thinkingmachines/inkling-2-mini",
        "adapter":{"kind":"lora","quantization":"nf4"}}),
    );
    assert!(plan(&req, &[record()], 1)
        .unwrap_err()
        .to_string()
        .contains("NF4"));
}

#[test]
fn inkling_rejects_unservable_ranks_before_execution() {
    let req = request(
        json!({"kind":"sft","model":"thinkingmachines/inkling-2-mini",
        "adapter":{"kind":"lora","rank":64}}),
    );
    assert!(plan(&req, &[record()], 1)
        .unwrap_err()
        .to_string()
        .contains("rank at most 32"));
}

#[test]
fn qwen_inline_image_grid_drives_preview_and_plan_cost() {
    // Headers of synthetic 1280x2240 images. JPEG dimensions come after the first probe.
    let headers = [
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg",
        "data:image/webp;base64,UklGRiAUAABXRUJQVlA4IBQUAADwXQKdASoABcAIPm02mUmk",
        "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAjABQADASIAAhEBAxEB/8QA",
    ];
    let row = |url: &str| {
        json!({"messages":[
            {"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]},
            {"role":"assistant","content":"ok"}
        ]})
    };
    let model = "qwen/qwen3.5-2b";
    let req = request(json!({"kind":"sft","model":model}));
    let fallback = plan(&req, &[row("data:image/png;base64,ABCD")], 1).unwrap();
    for header in headers {
        let invoice = row(header);
        let view = preview(&invoice, model).unwrap();
        let p = plan(&req, &[invoice], 1).unwrap();
        assert_eq!(view["estimated_tokens"], p["estimated_tokens"]);
        assert_eq!(p["resolved_config"]["rule_version"], "auto@4");
        assert_eq!(
            p,
            grad_core::plan_with_rule(&req, &[row(header)], 1, Some("auto@4")).unwrap()
        );
        let old = grad_core::plan_with_rule(&req, &[row(header)], 1, Some("auto@3")).unwrap();
        assert_eq!(old["resolved_config"]["rule_version"], "auto@3");
        assert_eq!(old["estimated_tokens"], fallback["estimated_tokens"]);
        assert_eq!(
            p["estimated_tokens"].as_u64().unwrap(),
            fallback["estimated_tokens"].as_u64().unwrap() + 2800 - 512,
            "{header}"
        );
        assert!(
            p["estimated_cost_usd"].as_f64().unwrap()
                > fallback["estimated_cost_usd"].as_f64().unwrap()
        );
    }
}

#[test]
fn dpo_replays_the_old_image_rule_without_rejecting_blank_preference_strings() {
    let mut req = request(json!({"kind":"dpo","model":"qwen/qwen3.5-2b"}));
    req["split"] = json!({"eval_fraction":0});
    let row = json!({"prompt":[{"role":"user","content":[{
        "type":"image_url","image_url":{
            "url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg"
        }
    }]}],"chosen":"yes","rejected":"no"});
    let mut blank = row.clone();
    blank["rejected"] = json!("");
    let records = [row, blank];

    let old = grad_core::plan_with_rule(&req, &records, 1, Some("auto@4")).unwrap();
    let new = grad_core::plan_with_rule(&req, &records, 1, Some("auto@5")).unwrap();
    assert_eq!(old["resolved_config"]["rule_version"], "auto@4");
    assert_eq!(old["usable_records"], 2);
    assert_eq!(new["resolved_config"]["rule_version"], "auto@5");
    assert_eq!(new["usable_records"], 1);
    assert_eq!(new, plan(&req, &records, 1).unwrap());
    assert!(old["estimated_tokens"].as_u64().unwrap() > new["estimated_tokens"].as_u64().unwrap());
}

#[test]
fn qwen_grid_counts_each_image_and_preserves_legacy_replay() {
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg"}});
    let invoice = json!({"messages":[{"role":"user","content":[image,image]},{"role":"assistant","content":"ok"}]});
    let req = request(json!({"kind":"sft","model":"test/vision"}));
    for template in ["qwen3.5@1", "qwen3.6@1", "qwen3.8@1"] {
        let catalog = vision_catalog(template);
        let view = catalog.preview_options(&invoice, &req["recipe"]).unwrap();
        assert!((5600..5700).contains(&view["estimated_tokens"].as_u64().unwrap()));
        let saved = catalog
            .plan_with_rule(&req, std::slice::from_ref(&invoice), 1, Some("auto@2"))
            .unwrap();
        assert!((1024..1124).contains(&saved["estimated_tokens"].as_u64().unwrap()));
    }
}

#[test]
fn image_grid_reaches_preference_rollout_and_distillation_estimates() {
    let model = "qwen/qwen3.5-2b";
    let row = |data: &str| {
        json!({"prompt":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{data}")}}
    ]}],"chosen":"yes","rejected":"no","expected_output":"yes"})
    };
    let invoice = [row("iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg")];
    let fallback = [row("ABCD")];
    for (recipe, repeats) in [
        (json!({"kind":"dpo","model":model}), 2),
        (json!({"kind":"reward","model":model}), 2),
        (
            json!({"kind":"grpo","model":model,"group_size":4,"max_tokens":16,"kl_coef":0.0}),
            8,
        ),
        (
            json!({"kind":"distill","model":model,"teacher":"external/teacher","rollout":{"kind":"off_policy","max_new_tokens":8}}),
            1,
        ),
    ] {
        let req = request(recipe);
        let catalog = grad_core::Catalog::configured(true, None).unwrap();
        let run = |rows: &[Value], rule: Option<&str>| {
            if req["recipe"]["kind"] == "distill" {
                catalog.plan_with_labels_and_rule(req.clone(), rows, 1, rule)
            } else {
                catalog.plan_with_rule(&req, rows, 1, rule)
            }
            .unwrap()
        };
        let current = run(&invoice, None);
        let old = run(&invoice, Some("auto@2"));
        let current_rule = if req["recipe"]["kind"] == "dpo" {
            "auto@5"
        } else {
            "auto@4"
        };
        assert_eq!(current, run(&invoice, Some(current_rule)));
        assert_eq!(
            old["estimated_tokens"],
            run(&fallback, None)["estimated_tokens"]
        );
        assert_eq!(
            current["estimated_tokens"].as_u64().unwrap(),
            old["estimated_tokens"].as_u64().unwrap() + repeats * (2800 - 512),
            "{req}"
        );
    }
}

#[test]
fn gemma_uses_pooled_patches_for_image_plans() {
    let invoice = json!({"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg"}}
    ]},{"role":"assistant","content":"ok"}]});
    let req = request(json!({"kind":"sft","model":"test/vision"}));
    for template in ["gemma4@1", "gemma4-e@1"] {
        let catalog = vision_catalog(template);
        let rows = std::slice::from_ref(&invoice);
        let current = catalog.plan(&req, rows, 1).unwrap();
        let old = catalog
            .plan_with_rule(&req, rows, 1, Some("auto@3"))
            .unwrap();
        assert_eq!(
            current["estimated_tokens"].as_u64().unwrap() + 512 - 266,
            old["estimated_tokens"].as_u64().unwrap()
        );
    }
}

#[test]
fn off_policy_image_history_respects_training_overrides() {
    let catalog = vision_catalog("qwen3.5@1");
    let fraction = |mode: &str, flag: Option<bool>| {
        let mut req = request(
            json!({"kind":"distill","model":"test/vision","train_on":mode,
            "teacher":"external/teacher","rollout":{"kind":"off_policy","max_new_tokens":8}}),
        );
        req["split"] = json!({"eval_fraction":0.0});
        let mut row = json!({"prompt":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAIAAADTED8x"}}
        ]},{"role":"assistant","content":"the previous answer"}]});
        if let Some(flag) = flag {
            row["prompt"][1]["train"] = json!(flag);
        }
        catalog
            .plan_with_labels_and_rule(req, &[row], 1, None)
            .unwrap()["trained_token_fraction"]
            .as_f64()
            .unwrap()
    };
    let last = fraction("last", None);
    let all = fraction("all_assistant", None);
    assert!(all > last);
    assert_eq!(fraction("last", Some(true)), all);
    assert_eq!(fraction("all_assistant", Some(false)), last);
}

#[test]
fn off_policy_excludes_truncated_images_from_mixed_student_estimates() {
    let catalog = vision_catalog("qwen3.5@1");
    let mut req = request(json!({"kind":"distill","model":"test/vision",
        "teacher":"external/teacher","rollout":{"kind":"off_policy","max_new_tokens":8}}));
    req["split"] = json!({"eval_fraction":0.0});
    let image = json!({"prompt":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg"}}
    ]}],"expected_output":"yes"});
    let plan = |rows: &[Value]| {
        catalog
            .plan_with_labels_and_rule(req.clone(), rows, 1, None)
            .unwrap()
    };
    let system = json!({"role":"system","content":"instructions"});
    for bad in [
        json!({"prompt":[system]}),
        json!({"input":{"messages":[system]}}),
    ] {
        let err = catalog
            .plan_with_labels_and_rule(req.clone(), &[image.clone(), bad], 1, None)
            .unwrap_err();
        assert!(err.to_string().contains("no user message"));
    }
    for skipped in [json!({"messages":[system]}), json!({"prompt":[]})] {
        assert_eq!(
            plan(&[image.clone(), skipped])["estimated_tokens"],
            plan(std::slice::from_ref(&image))["estimated_tokens"]
        );
    }
    let mut small = image.clone();
    small["prompt"][0]["content"][0]["image_url"]["url"] =
        json!("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAIAAADTED8x");
    let fitting = plan(std::slice::from_ref(&small));
    assert!(fitting["trained_token_fraction"].as_f64().unwrap() > 0.0);
    let mut full = small.clone();
    full["prompt"][0]["content"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"text","text":"long prompt ".repeat(2048)}));
    let with_full = plan(&[small.clone(), full]);
    assert_eq!(with_full["estimated_tokens"], fitting["estimated_tokens"]);
    assert_eq!(with_full["estimated_steps"], fitting["estimated_steps"]);
    assert!(with_full["warnings"]
        .to_string()
        .contains("exclude those rows"));
    small["tools"] = json!([{"type":"function","function":{"name":"lookup"}}]);
    assert_eq!(
        fitting["estimated_tokens"],
        plan(&[small])["estimated_tokens"]
    );
    let mixed = plan(&[record(), image.clone()]);
    assert_eq!(
        mixed["estimated_tokens"],
        plan(&[record()])["estimated_tokens"]
    );
    assert!(mixed["warnings"].to_string().contains("exclude those rows"));
    let assistant = json!({"role":"assistant","content":"previous"});
    let valid = plan(std::slice::from_ref(&image));
    assert!(valid["estimated_tokens"].as_u64().unwrap() > 0);
    for skipped in [
        json!({"messages":[assistant]}),
        json!({"prompt":[assistant]}),
        json!({"input":{"messages":[assistant]}}),
    ] {
        let with_skipped = plan(&[image.clone(), skipped]);
        assert_eq!(with_skipped["estimated_tokens"], valid["estimated_tokens"]);
        assert_eq!(with_skipped["estimated_steps"], valid["estimated_steps"]);
    }
    let user = json!({"role":"user","content":"question"});
    let trailing = json!({"messages":[user, assistant, image["prompt"][0]]});
    let labeled = json!({"messages":[user, assistant]});
    let actual = plan(&[record(), trailing]);
    let expected = plan(&[record(), labeled]);
    assert_eq!(actual["estimated_tokens"], expected["estimated_tokens"]);
    assert_eq!(actual["estimated_steps"], expected["estimated_steps"]);
}
