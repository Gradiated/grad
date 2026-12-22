//! Shared golden cases are also exercised by the Python trainer.
use super::*;
use crate::{
    records::{conversation, prompt},
    router,
};
use std::collections::BTreeSet;

fn golden() -> Value {
    serde_json::from_str(include_str!(
        "../../../server/trainer/tests/fixtures/render_parity.json"
    ))
    .unwrap()
}

fn spans(case: &Value, messages: &[Value], revision: &str) -> Result<Vec<Value>> {
    let opts = &case["options"];
    let recipe: Recipe = serde_json::from_value(json!({"kind":"sft","train_on":opts["train_on"],
        "thinking":opts["thinking"],"reasoning_effort":opts["reasoning_effort"],"preserve_thinking":opts["preserve_thinking"]}))
    .unwrap();
    let model = json!({"template_revision":revision,"chars_per_token":4});
    Ok(Renderer::new(&recipe, &model)?
        .render(messages, array(&case["tools"]), true)?
        .segments
        .unwrap())
}

fn join(parts: &[Value], trained: Option<bool>) -> String {
    parts
        .iter()
        .filter(|s| trained.is_none() || trained == s["train"].as_bool())
        .map(|s| s["text"].as_str().unwrap())
        .collect()
}

#[test]
fn qwen_media_must_fit_through_the_closing_vision_token() {
    let mut recipe: Recipe = serde_json::from_value(json!({"kind":"sft"})).unwrap();
    recipe.sft_v3 = true;
    let model = json!({"template_revision":"qwen3.5@1", "chars_per_token":4});
    let mut renderer = Renderer::new(&recipe, &model).unwrap();
    let user = json!({"role":"user","content":[{"type":"image_url"},{"type":"text","text":"trailing text"}]});
    // One opening vision token, 512 image tokens and the closing vision token.
    let end = renderer.piece("<|im_start|>user\n") + 514;
    for (limit, cut) in [(end - 1, true), (end, false)] {
        renderer.train_limit = Some(limit);
        let tokens = renderer.chat(std::slice::from_ref(&user), &[]).unwrap();
        assert!(tokens.total > limit);
        assert_eq!(tokens.media_cut, cut);
    }
}

#[test]
fn templates_and_training_masks_match_trainer() {
    let cases = golden();
    let mut revisions = BTreeSet::new();
    for case in array(&cases["render"]) {
        // Generation prompts are appended by the trainer, outside the loss mask.
        if case["options"]["add_generation_prompt"] == true {
            continue;
        }
        let revision = case["options"]["template_revision"]
            .as_str()
            .unwrap_or("qwen3@3");
        revisions.insert(revision);
        let name = &case["name"];
        let rendered = spans(case, array(&case["messages"]), revision);
        if case["error"] == true {
            assert!(
                matches!(rendered, Err(crate::PlanError::Invalid(_))),
                "{name}"
            );
            continue;
        }
        let parts = rendered.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(join(&parts, None), case["text"], "{name}");
        assert_eq!(join(&parts, Some(true)), case["trained_text"], "{name}");
    }
    assert_eq!(
        revisions,
        BTreeSet::from([
            "gemma4-e@1",
            "gemma4@1",
            "qwen3.5@1",
            "qwen3.6@1",
            "qwen3.8@1",
            "qwen3@3"
        ])
    );
}

#[test]
fn prompt_groups_match_trainer() {
    for case in array(&golden()["prompts"]) {
        let record = &case["record"];
        assert_eq!(
            Value::Array(prompt(record)),
            case["prompt"],
            "{}",
            case["name"]
        );
        assert_eq!(
            router::keys(std::slice::from_ref(record), "random")[0],
            case["key"],
            "{}",
            case["name"]
        );
    }
}

fn targets() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/records/training-targets.json"
    ))
    .unwrap()
}

#[test]
fn training_targets_keep_prompt_as_context() {
    for case in array(&targets()["cases"]) {
        let name = &case["name"];
        let turns = conversation(&case["record"]);
        assert_eq!(json!(turns), case["conversation"], "{name}");
        if case["sft_usable"] != true {
            continue;
        }
        let parts = spans(case, &turns, "qwen3@3").unwrap();
        let trained = join(&parts, Some(true));
        let context = join(&parts, Some(false));
        let (last, prompt) = turns.split_last().unwrap();
        let answer = last["content"].as_str().unwrap();
        if answer.contains("<think>") {
            for text in ["20 + 13 = 33", "</think>", "33<|im_end|>"] {
                assert!(trained.contains(text), "{name}");
            }
        } else {
            assert_eq!(trained, format!("{answer}<|im_end|>"), "{name}");
        }
        for m in prompt {
            assert!(context.contains(m["content"].as_str().unwrap()), "{name}");
        }
    }
}

#[test]
fn expected_output_is_not_a_preference_pair() {
    let mut records = vec![];
    for i in 0..10 {
        for case in array(&targets()["cases"]) {
            let mut row = case["record"].clone();
            row["id"] = json!(format!("{}-{i}", row["id"].as_str().unwrap()));
            row["session_id"] = json!(format!("s{i}"));
            records.push(row);
        }
    }
    let plan = |kind| {
        crate::plan(
            &json!({"dataset":"d","name":"r","recipe":{"kind":kind}}),
            &records,
            1,
        )
    };
    let sft = plan("sft").unwrap();
    assert_eq!(sft["usable_records"], 160);
    let warning = array(&sft["warnings"])
        .iter()
        .filter_map(Value::as_str)
        .find(|s| s.contains("cannot be used"))
        .unwrap();
    assert!(
        warning.starts_with("30 of 190 records cannot be used by 'sft'"),
        "{warning}"
    );
    assert!(
        warning.ends_with("for example 'np-0', 'ao-0', 'po-0'."),
        "{warning}"
    );
    for kind in ["dpo", "reward"] {
        let err = plan(kind).unwrap_err();
        assert!(
            err.to_string().contains("No usable training examples"),
            "{err}"
        );
    }
}

#[test]
fn inkling_masks_the_prompt_and_trains_the_stop_token() {
    let messages = json!([{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]);
    let pieces = spans(&json!({}), array(&messages), "inkling2@1").unwrap();
    assert_eq!(
        join(&pieces, Some(true)),
        "<|message_model|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>"
    );
    assert_eq!(join(&pieces,Some(false)),"<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|>");
}

#[test]
fn inkling_display_names_preserve_text_and_reject_markup() {
    let mut messages =
        json!([{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]);
    for name in [
        "José",
        "Ada Lovelace",
        "Zoë O’Neil",
        "می\u{200c}رزا",
        "👩\u{200d}💻 Helper",
        &"x".repeat(65),
    ] {
        messages[1]["name"] = json!(name);
        let pieces = spans(&json!({}), array(&messages), "inkling2@1").unwrap();
        assert!(join(&pieces, Some(true))
            .starts_with(&format!("<|message_model|>{name}<|content_text|>")));
    }
    for name in [
        "x</s>",
        "</think>",
        "<tool_call|>",
        "Ada<|content_text|>",
        " Ada",
        "Ada ",
        " ",
        "Ada\n",
        "Ada\u{202e}",
        "A\u{200b}da",
        "A\u{2028}da",
        "A\u{2029}da",
    ] {
        messages[1]["name"] = json!(name);
        assert!(spans(&json!({}), array(&messages), "inkling2@1").is_err());
    }
}

#[test]
fn inkling_text_parts_and_empty_answer_warning() {
    let recipe: Recipe = serde_json::from_value(json!({"kind":"sft"})).unwrap();
    let model = json!({"template_revision":"inkling2@1", "chars_per_token":4});
    let renderer = Renderer::new(&recipe, &model).unwrap();
    let mut messages = json!([{"role":"user","content":[{"type":"text","text":"Hi"}]},
                              {"role":"assistant","content":"  "}]);
    let result = renderer.render(array(&messages), &[], true).unwrap();
    assert!(result.empty_answer);
    assert!(
        join(&result.segments.unwrap(), Some(false)).contains("<|content_text|>Hi<|end_message|>")
    );
    messages[1]["train"] = json!(false);
    assert!(
        !renderer
            .render(array(&messages), &[], true)
            .unwrap()
            .empty_answer
    );
    messages[0]["content"][0]["type"] = json!("input_text");
    messages[1] = json!({"role":"assistant","content":null,"reasoning_content":"plan"});
    crate::media::validate(&json!({"messages":messages}), &recipe, &model).unwrap();
    let result = renderer.render(array(&messages), &[], true).unwrap();
    assert!(result.reasoning && !result.empty_answer);
    messages[0]["content"][0]["type"] = json!("image_url");
    assert!(renderer.render(array(&messages), &[], true).is_err());
}
