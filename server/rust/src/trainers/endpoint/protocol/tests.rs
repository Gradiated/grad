use super::*;

fn turn(protocol: Protocol, body: Value) -> Result<Turn> {
    turn_with_template(protocol, body, "qwen3@3")
}

fn turn_with_template(protocol: Protocol, body: Value, revision: &str) -> Result<Turn> {
    let grant = Grant {
        ws: "ws".into(),
        trainer: "trainer".into(),
        snapshot: Some(1),
        thinking: "auto".into(),
        reasoning_effort: None,
        preserve: false,
    };
    Turn::new(
        protocol,
        &json!({"model":"example","step":12,"template_revision":revision,"stop_token_ids":[42]}),
        &grant,
        &body,
        "demo",
        Some(1),
    )
}

fn answer(message: Value, reason: &str) -> Value {
    let tokens = json!({"dtype":"int32","b64":"AQAAAAIAAAA="});
    json!({"prompt_tokens":tokens,"samples":[{"tokens":tokens,"text":"answer","message":message,"finish_reason":reason}]})
}

#[test]
fn messages_and_tools_round_trip() {
    let mut t=turn(Protocol::Messages,json!({
        "system":[{"type":"text","text":"Reply."}],
        "messages":[
            {"role":"user","content":"q"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"plan"},{"type":"text","text":"checking"},
                {"type":"tool_use","id":"a","name":"read","input":{"n":3}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}
        ],
        "thinking":{"type":"enabled"},"stop_sequences":["stop"],"stream":true,
        "max_completion_tokens":55,"tools":[{"name":"read","input_schema":{"type":"object"}}]
    })).unwrap();
    assert_eq!(t.messages.len(), 4);
    assert_eq!(t.messages[0], json!({"role":"system","content":"Reply."}));
    assert_eq!(t.messages[2]["reasoning_content"], "plan");
    assert_eq!(
        t.messages[2]["tool_calls"][0]["function"]["arguments"],
        r#"{"n":3}"#
    );
    assert_eq!(t.messages[3]["tool_call_id"], "a");
    assert_eq!(t.tools[0]["function"]["parameters"]["type"], "object");
    assert_eq!(t.policy["snapshot_seq"], 1);
    assert_eq!(t.request["max_tokens"], 55);
    assert_eq!(t.request["stop"], json!(["stop"]));
    assert_eq!(t.start().len(), 1);
    assert!(t
        .delta(&json!({"index":0,"delta_text":"text before tool use"}))
        .is_empty());
    let message = json!({"reasoning_content":"think","content":"checking","tool_calls":[{"id":"a","function":{"name":"read","arguments":"{\"n\":3}"}}]});
    let reply = t.finish(&answer(message, "stop")).unwrap();
    assert_eq!(reply["stop_reason"], "tool_use");
    assert_eq!(reply["content"][0]["type"], "thinking");
    assert_eq!(reply["content"][2]["input"], json!({"n":3}));
    assert!(reply["content"][2]["id"]
        .as_str()
        .unwrap()
        .starts_with("toolu_"));
    assert_eq!(reply["usage"], json!({"input_tokens":2,"output_tokens":2}));
    assert_eq!(t.end(&reply).len(), 9);
}

#[test]
fn streaming_text_handles_split_markup_and_final_tail() {
    for protocol in [Protocol::Messages, Protocol::Chat] {
        let mut t = turn(
            protocol,
            json!({"messages":[{"role":"developer","content":[{"type":"text","text":"q"}]}],
            "stream":true,"thinking":"off","seed":13,"top_p":0.95}),
        )
        .unwrap();
        assert_eq!(t.messages[0]["role"], "system");
        assert_eq!(t.messages[0]["content"], "q");
        assert!(t.streaming());
        assert_eq!(t.start().len(), 1);
        assert!(t.delta(&json!({"delta_text":"x"})).is_empty());
        assert!(t.delta(&json!({"index":0})).is_empty());
        assert_eq!(
            t.delta(&json!({"index":0,"delta_text":"a"})).len(),
            if protocol == Protocol::Chat { 1 } else { 2 }
        );
        assert_eq!(t.delta(&json!({"index":0,"delta_text":"n"})).len(), 1);
        for text in ["<", "tag", ">"] {
            assert!(t.delta(&json!({"index":0,"delta_text":text})).is_empty());
        }
        assert_eq!(t.emitted[0], "an");
        let reply = t.finish(&answer(Value::Null, "length")).unwrap();
        if protocol == Protocol::Chat {
            assert_eq!(reply["choices"][0]["message"]["content"], "answer");
            assert_eq!(reply["choices"][0]["finish_reason"], "length");
            assert_eq!(t.end(&reply).len(), 2);
        } else {
            assert_eq!(reply["stop_reason"], "max_tokens");
            assert_eq!(t.end(&reply).len(), 4);
        }
    }
}

#[test]
fn chat_with_multiple_choices_formats_tool_calls() {
    let mut t = turn(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"q"}],"n":2,
        "tools":[{"type":"function","function":{"name":"check"}}]}),
    )
    .unwrap();
    assert_eq!(t.start().len(), 2);
    let mut group = answer(
        json!({"tool_calls":[{"id":"b","function":{"name":"check","arguments":"{}"}}]}),
        "stop",
    );
    group["samples"]
        .as_array_mut()
        .unwrap()
        .push(answer(Value::Null, "stop")["samples"][0].clone());
    let reply = t.finish(&group).unwrap();
    assert_eq!(reply["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(reply["choices"][1]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["total_tokens"], 6);
    assert_eq!(t.end(&reply).len(), 3);
}

#[test]
fn invalid_options_and_protocol_errors_are_distinct() {
    for bad in [
        json!({"messages":[]}),
        json!({"messages":[{}]}),
        json!({"messages":[{"role":"user","content":[{"type":"unknown"}]}]}),
        json!({"messages":[{"role":"user"}],"tools":[{}]}),
        json!({"messages":[{"role":"user"}],"thinking":"bad"}),
        json!({"messages":[{"role":"user"}],"n":2}),
    ] {
        assert!(turn(Protocol::Messages, bad).is_err());
    }
    for p in [Protocol::Messages, Protocol::Chat] {
        assert_eq!(
            p.error(Problem::invalid("bad")).status(),
            StatusCode::BAD_REQUEST
        );
        for status in [
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::NOT_FOUND,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::SERVICE_UNAVAILABLE,
        ] {
            assert_eq!(
                p.error(Problem::new(status, "test", "test", "test"))
                    .status(),
                status
            );
        }
        let _ = p.stream_error();
    }
}

#[test]
fn fallback_parses_truncated_generations_without_exposing_markup() {
    let mut t = turn(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"q"}],"stop":"END"}),
    )
    .unwrap();
    let raw = |text: &str| json!({"parsed":false,"text":text});
    for tag in ["<think>", "<|channel>thought"] {
        let msg = answer::normalize(&t, &raw(&format!("{tag}analysis")));
        assert_eq!(msg["reasoning_content"], "analysis");
        assert_eq!(msg["content"], "");
    }
    for text in [
        "okEND",
        "ok<|im_end|>",
        "ok<tool_call>partial",
        "ok<thi",
        "ok<tool_call>bad</tool_call>",
    ] {
        assert_eq!(answer::normalize(&t, &raw(text))["content"], "ok");
    }
    let xml = "<function=read>\n<parameter=n>\n3\n</parameter>\n</function>";
    for body in [xml, r#"{"name":"read","arguments":{"n":3}}"#] {
        let msg = answer::normalize(
            &t,
            &raw(&format!(
                "<think>thought</think>\nok<tool_call>{body}</tool_call>"
            )),
        );
        assert_eq!(msg["content"], "ok");
        assert_eq!(msg["tool_calls"][0]["function"]["arguments"], r#"{"n":3}"#);
    }
    t.starts_in_think = true;
    let msg = answer::normalize(&t, &raw("thought<channel|>\n2 < 3"));
    assert_eq!(msg["content"], "2 < 3");
    assert_eq!(msg["reasoning_content"], "thought");
}

#[test]
fn compatibility_effort_overrides() {
    for (alias, expected) in [("high", "xhigh"), ("minimal", "low"), ("none", "low")] {
        assert_eq!(
            endpoint_effort(Protocol::Chat, &json!({"reasoning_effort":alias})).unwrap(),
            Some(expected)
        );
    }
    assert_eq!(
        endpoint_effort(
            Protocol::Messages,
            &json!({"output_config":{"effort":"low"}})
        )
        .unwrap(),
        Some("low")
    );
    assert!(endpoint_effort(Protocol::Messages, &json!({"output_config":{"effort":42}})).is_err());
}

#[test]
fn effort_survives_continuation_for_both_protocols() {
    for protocol in [Protocol::Chat, Protocol::Messages] {
        let mut body = json!({"messages":[{"role":"user","content":"first"},{"role":"assistant","content":"reply"},{"role":"user","content":"next"}],"reasoning_effort":"low"});
        let mut t = turn(protocol, body.clone()).unwrap();
        let mut history =
            History::from_rows(vec![json!({"messages": &t.messages[..2], "tools":t.tools,
            "finish_reason":"done","segments":[{"tokens":[1,2]}]})]);
        let request = history.prepare(&mut t, true);
        assert_eq!(request["prompts"][0]["continue"]["reasoning_effort"], "low");
        body["reasoning_effort"] = json!("invalid");
        assert!(turn(protocol, body).is_err());
    }
}

#[test]
fn inkling_stream_defers_unmarked_deltas_until_channels_are_parsed() {
    let mut t = turn_with_template(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"q"}],"stream":true}),
        "inkling2@1",
    )
    .unwrap();
    for text in ["plan", "answer"] {
        assert!(t.delta(&json!({"index":0,"delta_text":text})).is_empty());
    }
    assert!(t.emitted[0].is_empty());
    let mut group = answer(
        json!({"content":"answer","reasoning_content":"plan"}),
        "stop",
    );
    let reply = t.finish(&group).unwrap();
    let message = &reply["choices"][0]["message"];
    assert_eq!(message["content"], "answer");
    assert_eq!(message["reasoning_content"], "plan");
    assert_eq!(t.end(&reply).len(), 2);
    let mut batch = turn_with_template(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"q"}],"n":2,"stop":"custom"}),
        "inkling2@1",
    )
    .unwrap();
    assert_eq!(batch.request["stop"], json!(["custom"]));
    let stops: Vec<_> = (0..16).map(|i| format!("stop{i}")).collect();
    let full = turn_with_template(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"q"}],"stop":stops}),
        "inkling2@1",
    )
    .unwrap();
    assert_eq!(full.request["stop"], json!(stops));
    group["samples"][0]["parsed"] = json!(true);
    group["samples"][0]["logprobs"] = group["samples"][0]["tokens"].clone();
    let mut bad = group["samples"][0].clone();
    bad["parsed"] = json!(false);
    bad["text"] = json!("private");
    group["samples"].as_array_mut().unwrap().push(bad);
    let result = batch.finish(&group).unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "answer");
    assert_eq!(result["choices"][1]["message"]["content"], "");
    assert_eq!(batch.answers.len(), 2);
    let mut history = History::default();
    history.record(&batch, &json!({}), &group).unwrap();
    assert_eq!(history.rows[0]["finish_reason"], "stop");
    group["samples"][0]["native_turn_end"] = json!(true);
    group["samples"][1]["native_turn_end"] = json!(true);
    let mut history = History::default();
    history.record(&batch, &json!({}), &group).unwrap();
    assert_eq!(history.rows[0]["finish_reason"], "done");
    assert_eq!(history.rows[1]["finish_reason"], "stop");
}

#[test]
fn inkling_messages_preserve_empty_replies_and_literal_tags_without_history() {
    for content in [
        "",
        "Use </think> to close and <think> to open.",
        "Use <think> to open and </think> to close.",
        "<think>literal</think>answer",
    ] {
        let user = json!({"role":"user","content":"Hi"});
        let make = |messages: Value| {
            turn_with_template(
                Protocol::Messages,
                json!({"messages":messages}),
                "inkling2@1",
            )
            .unwrap()
        };
        let mut t = make(json!([user]));
        let mut message = json!({"content":content});
        if !content.is_empty() {
            message["reasoning_content"] = json!("");
        }
        let reply = t.finish(&answer(message, "stop")).unwrap();
        let replay = make(json!([user,{"role":"assistant","content":reply["content"]},user]));
        assert_eq!(replay.messages.len(), 3);
        assert_eq!(replay.messages[1], t.answers[0]);
    }
}

#[test]
fn inkling_messages_replay_matches_literal_answer_branch() {
    let user = json!({"role":"user","content":"Hi"});
    let mut t =
        turn_with_template(Protocol::Messages, json!({"messages":[user]}), "inkling2@1").unwrap();
    let group = answer(
        json!({"content":"use </think> tags","reasoning_content":""}),
        "stop",
    );
    let reply = t.finish(&group).unwrap();
    let mut next = turn_with_template(
        Protocol::Messages,
        json!({"messages":[user,
        {"role":"assistant","content":reply["content"]},{"role":"user","content":"next"}]}),
        "inkling2@1",
    )
    .unwrap();
    assert_eq!(next.messages[1], t.answers[0]);
    let row = |msg: Value, id: u32| {
        json!({"messages":[user,msg],"tools":t.tools,
        "finish_reason":"done","segments":[{"tokens":[id]}]})
    };
    let mut history = History::from_rows(vec![
        row(t.answers[0].clone(), 1),
        row(json!({"role":"assistant","content":"other"}), 2),
    ]);
    assert_eq!(
        history.prepare(&mut next, true)["prompts"][0]["continue"]["tokens"],
        json!([1])
    );
}

#[test]
fn inkling_chat_replay_restores_only_empty_reasoning() {
    for name in [None, Some("Ada")] {
        let user = json!({"role":"user","content":"Hi"});
        let sent = json!({"role":"assistant","content":"use </think> tags"});
        let mut stored = sent.clone();
        if let Some(name) = name {
            stored["name"] = json!(name);
        }
        let mut t = turn_with_template(
            Protocol::Chat,
            json!({"messages":[user,sent,{"role":"user","content":"next"}]}),
            "inkling2@1",
        )
        .unwrap();
        let row = |msg: &Value| {
            json!({"messages":[user,msg],"tools":null,
            "finish_reason":"done","segments":[{"tokens":[42]}]})
        };
        stored["reasoning_content"] = json!("private");
        let mut other = History::from_rows(vec![row(&stored)]);
        assert!(other.prepare(&mut t, true)["prompts"][0]["continue"].is_null());
        stored["reasoning_content"] = json!("");
        let mut history = History::from_rows(vec![row(&stored)]);
        let request = history.prepare(&mut t, true);
        assert_eq!(request["prompts"][0]["continue"]["tokens"], json!([42]));
        assert_eq!(request["prompts"][0]["continue"]["messages"][1], stored);
    }
}

#[test]
fn inkling_preserves_inline_thinking_and_normalizes_literal_replays() {
    for protocol in [Protocol::Chat, Protocol::Messages] {
        let user = json!({"role":"user","content":"Hi"});
        let make = |msg: Value| {
            turn_with_template(protocol, json!({"messages":[user,msg,user]}), "inkling2@1").unwrap()
        };
        for content in [
            "<think>plan</think>answer",
            "Assistant:\n<think>plan</think>answer",
        ] {
            let inline = json!({"role":"assistant","content":content});
            assert_eq!(make(inline.clone()).messages[1], inline);
        }
        let literal = json!({"role":"assistant","content":"use </think> tags"});
        let row = |msg: Value| json!({"messages":[user,msg],"tools":null,"finish_reason":"done","segments":[{"tokens":[42]}]});
        let mut t = make(literal.clone());
        assert_eq!(t.messages[1]["reasoning_content"], "");
        let mut old = History::from_rows(vec![row(literal.clone())]);
        let request = old.prepare(&mut t, true);
        assert_eq!(
            request["prompts"][0]["continue"]["messages"][1]["reasoning_content"],
            ""
        );
        let named = |name: &str| {
            row(
                json!({"role":"assistant","name":name,"content":"use </think> tags","reasoning_content":""}),
            )
        };
        let mut tied = History::from_rows(vec![named("Ada"), named("Sam")]);
        let request = tied.prepare(&mut t, true);
        assert_eq!(
            request["prompts"][0]["messages"][1]["reasoning_content"],
            ""
        );
        assert!(t.messages[1].get("name").is_none());
        t.messages[1]["name"] = Value::Null;
        let mut unique = History::from_rows(vec![named("Ada")]);
        assert!(unique.prepare(&mut t, true)["prompts"][0]["continue"].is_null());
        assert!(t.messages[1]["name"].is_null());
    }
}

#[test]
fn inkling_named_reply_survives_history() {
    let mut t = turn_with_template(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","name":"Ada Lovelace","content":"Hello"},{"role":"user","content":"next"}]}),
        "inkling2@1",
    ).unwrap();
    let reply = json!({"name":"Ada Lovelace","content":"use </think> tags","reasoning_content":""});
    let mut group = answer(reply.clone(), "stop");
    let sample = &mut group["samples"][0];
    sample["parsed"] = json!(true);
    sample["native_turn_end"] = json!(true);
    sample["logprobs"] = sample["tokens"].clone();
    let result = t.finish(&group).unwrap();
    assert_eq!(result["choices"][0]["message"]["name"], "Ada Lovelace");
    let mut history = History::default();
    history.record(&t, &json!({}), &group).unwrap();
    for message in [
        &result["choices"][0]["message"],
        &history.rows[0]["messages"][3],
    ] {
        assert_eq!(message["name"], "Ada Lovelace");
        assert_eq!(message["reasoning_content"], "");
        assert_eq!(message["content"], reply["content"]);
    }
}

#[test]
fn inkling_followup_omitting_a_name_selects_only_a_unique_choice() {
    let mut t = turn_with_template(
        Protocol::Chat,
        json!({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"second"},{"role":"user","content":"next"}]}),
        "inkling2@1",
    ).unwrap();
    let row = |name: &str, content: &str| json!({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","name":name,"content":content}],"tools":t.tools,"finish_reason":"done","segments":[{"tokens":[name]}]});
    let mut ambiguous = History::from_rows(vec![row("Ada", "second"), row("José", "second")]);
    let mut unique = History::from_rows(vec![row("Ada", "first"), row("José", "second")]);
    assert!(ambiguous.prepare(&mut t, true)["prompts"][0]["continue"].is_null());
    let request = unique.prepare(&mut t, true);
    assert_eq!(request["prompts"][0]["continue"]["tokens"], json!(["José"]));
    assert_eq!(t.messages[1]["name"], "José");
}

#[test]
fn inkling_longest_named_history_and_assistant_prefill() {
    let messages = json!([
        {"role":"user","content":"Hi"}, {"role":"assistant","content":"same"},
        {"role":"user","content":"next"}, {"role":"assistant","content":"extended"},
        {"role":"user","content":"more"}
    ]);
    let mut t =
        turn_with_template(Protocol::Chat, json!({"messages":messages}), "inkling2@1").unwrap();
    let mut long = json!({"messages": &t.messages[..4], "tools":t.tools,
                         "finish_reason":"done","segments":[{"tokens":[4]}]});
    long["messages"][1]["name"] = json!("Ada");
    let short = json!({"messages": &t.messages[..2], "tools":t.tools,
                     "finish_reason":"done","segments":[{"tokens":[2]}]});
    let mut named = short.clone();
    named["messages"][1]["name"] = json!("José");
    let mut sibling = long.clone();
    sibling["messages"][1]["name"] = json!("José");
    for rows in [
        vec![short.clone(), long.clone(), sibling.clone()],
        vec![sibling, long.clone(), short.clone()],
    ] {
        let mut tied = History::from_rows(rows);
        let req = tied.prepare(&mut t, true);
        assert_eq!(req["prompts"][0]["continue"]["tokens"], json!([2]));
        assert_eq!(req["prompts"][0]["continue"]["messages"], messages);

        let mut prefill =
            turn_with_template(Protocol::Chat, json!({"messages":messages}), "inkling2@1").unwrap();
        prefill.messages[4]["role"] = json!("assistant");
        let before = tied.rows.clone();
        assert!(tied.prepare(&mut prefill, true)["prompts"][0]["continue"].is_null());
        let mut group = answer(json!({"content":"reply"}), "stop");
        group["samples"][0]["logprobs"] = group["samples"][0]["tokens"].clone();
        prefill.finish(&group).unwrap();
        tied.record(&prefill, &json!({}), &group).unwrap();
        assert_eq!(&tied.rows[1..], before.as_slice());
        let next = tied.prepare(&mut t, true);
        assert_eq!(next["prompts"][0]["continue"]["tokens"], json!([2]));
    }
    let mut history = History::from_rows(vec![short, named, long]);
    let req = history.prepare(&mut t, true);
    assert_eq!(req["prompts"][0]["continue"]["tokens"], json!([4]));
    assert_eq!(t.messages[1]["name"], "Ada");
    t.messages[1].as_object_mut().unwrap().remove("name");
    t.messages[4]["role"] = json!("assistant");
    let prefill = history.prepare(&mut t, true);
    assert!(prefill["prompts"][0]["continue"].is_null());
    assert_eq!(prefill["prompts"][0]["messages"][1]["name"], "Ada");
}
