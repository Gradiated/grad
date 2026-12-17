"""File formats and provider file rows: parsing and auto-detection."""

from __future__ import annotations

import unittest

from grad_trainer.import_runner import detect_source, normalize_traces, normalize_traces_with_stats, parse_row


class ConnectorTests(unittest.TestCase):
    def test_all_seven_connectors_auto_detect_and_normalize(self) -> None:
        samples = [
            (
                "grad_trajectories",
                {
                    "id": "g1",
                    "session_id": "s1",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello"},
                    ],
                    "scores": {"helpful": 1.0},
                },
            ),
            (
                "gradiated",
                {
                    "id": "prx1",
                    "trace_id": "tr_1",
                    "model": "qwen/qwen3-8b",
                    "request": {"messages": [{"role": "user", "content": "ping"}]},
                    "response": {
                        "choices": [
                            {"message": {"role": "assistant", "content": "pong"}}
                        ]
                    },
                },
            ),
            (
                "otel",
                {
                    "span_id": "sp1",
                    "trace_id": "ot1",
                    "attributes": {
                        "gen_ai.request.model": "qwen/qwen3-8b",
                        "gen_ai.prompt.0.role": "user",
                        "gen_ai.prompt.0.content": "2+2?",
                        "gen_ai.completion.0.role": "assistant",
                        "gen_ai.completion.0.content": "4",
                    },
                },
            ),
            (
                "langfuse",
                {
                    "id": "lf1",
                    "sessionId": "lf_sess",
                    "input": [{"role": "user", "content": "summarize"}],
                    "output": "short summary",
                    "scores": [{"name": "quality", "value": 0.9}],
                },
            ),
            (
                "posthog",
                {
                    "uuid": "ph1",
                    "event": "$ai_generation",
                    "properties": {
                        "$ai_trace_id": "ph_tr",
                        "$ai_model": "gpt-4o-mini",
                        "$ai_input": [{"role": "user", "content": "help"}],
                        "$ai_output_choices": [
                            {"role": "assistant", "content": "sure"}
                        ],
                    },
                },
            ),
            (
                "braintrust",
                {
                    "id": "bt1",
                    "root_span_id": "bt_root",
                    "input": "translate hello",
                    "output": "bonjour",
                    "expected": "bonjour",
                    "scores": {"exact": 1.0},
                },
            ),
            (
                "langsmith",
                {
                    "id": "ls1",
                    "session_id": "ls_sess",
                    "inputs": {"messages": [{"role": "user", "content": "sql?"}]},
                    "outputs": {
                        "generations": [[{"text": "SELECT 1;"}]]
                    },
                    "feedback_stats": {"correctness": {"avg": 1.0}},
                },
            ),
        ]

        for expected_source, row in samples:
            self.assertEqual(detect_source(row), expected_source)
            normalized = normalize_traces([row], source="auto")
            self.assertEqual(len(normalized), 1, expected_source)
            msgs = normalized[0]["messages"]
            self.assertGreaterEqual(len(msgs), 2, expected_source)
            self.assertEqual(msgs[0]["role"], "user")
            self.assertEqual(msgs[-1]["role"], "assistant")


class ConnectorEdgeCaseTests(unittest.TestCase):
    def test_from_extension_must_match_speaker(self) -> None:
        for sender in ("inference-worker", "human", 42, {"id": 7}):
            turns = [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": None, "from": sender, "value": "generation timed out"},
            ]
            for source, row in (
                ("openai_chat", {"messages": turns}),
                ("auto", {"schema": "grad.trajectory/1", "messages": turns}),
                ("auto", {"messages": turns}),
            ):
                with self.subTest(source=source, sender=sender):
                    self.assertEqual(normalize_traces([row], source=source)[0]["messages"][1]["content"], "")

    def test_content_only_aliases_do_not_enable_later_metadata(self) -> None:
        row = {"messages": [
            {"role": "human", "content": "Question", "value": None},
            {"role": "gpt", "content": "Answer", "value": None},
            {"role": "user", "content": "Another", "value": None},
            {"role": "assistant", "content": None, "value": "internal-label"},
        ]}
        self.assertEqual(normalize_traces([row])[0]["messages"][-1]["content"], "")

    def test_openai_connector_accepts_uniform_sharegpt_values(self) -> None:
        row = {"conversations": [
            {"role": "user", "content": None, "value": "Question"},
            {"role": "assistant", "content": None, "value": "Answer"},
        ]}
        messages = normalize_traces([row], source="openai_chat")[0]["messages"]
        self.assertEqual([msg["content"] for msg in messages], ["Question", "Answer"])

    def test_confirmed_value_prompt_preserves_non_assistant_turns(self) -> None:
        row = {"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": None, "value": "Question"},
            {"role": "system", "content": None, "value": "Use metric units"},
            {"role": "function", "content": None, "value": "Result"},
        ]}
        messages = normalize_traces([row])[0]["messages"]
        self.assertEqual([m["content"] for m in messages[-2:]], ["Use metric units", "Result"])

    def test_native_speaker_names_can_switch_text_columns(self) -> None:
        row = {"messages": [
            {"role": "user", "content": None, "value": "Question"},
            {"role": "assistant", "content": "Answer", "value": None},
            {"role": "user", "content": None, "value": "Next"},
            {"role": "assistant", "content": None, "value": "Reply"},
        ]}
        messages = normalize_traces([row])[0]["messages"]
        self.assertEqual([m["content"] for m in messages], ["Question", "Answer", "Next", "Reply"])

    def test_padded_sharegpt_switches_fields_without_losing_replies(self) -> None:
        row = {"messages": [
            {"role": "human", "content": None, "value": "Question"},
            {"role": "assistant", "content": None, "value": "Answer", "reasoning_content": "notes"},
            {"role": "gpt", "content": None, "value": "Extra"},
            {"role": "user", "content": "Next", "value": None},
            {"role": "assistant", "content": None, "value": "Reply"},
        ]}
        messages = normalize_traces([row])[0]["messages"]
        self.assertEqual([m["content"] for m in messages], ["Question", "Answer", "Extra", "Next", "Reply"])
        self.assertEqual(messages[1]["reasoning_content"], "notes")

    def test_uniform_value_column_includes_leading_turns(self) -> None:
        for empty in (None, "", "  "):
            with self.subTest(empty=empty):
                row = {"messages": [
                    {"role": "system", "content": None, "value": "Be terse"},
                    {"role": "assistant", "content": None, "value": "Hello"},
                    {"role": "user", "content": empty, "value": "Question"},
                    {"role": "assistant", "content": None, "value": "Answer"},
                ]}
                messages = normalize_traces([row])[0]["messages"]
                self.assertEqual([m["content"] for m in messages], ["Be terse", "Hello", "Question", "Answer"])

    def test_native_system_extension_is_not_an_instruction(self) -> None:
        row = {"messages": [
            {"role": "human", "content": "Hi"},
            {"role": "system", "content": None, "value": "internal-label"},
        ]}
        self.assertEqual(normalize_traces([row])[0]["messages"][1]["content"], "")

    def test_explicit_native_layouts_only_use_populated_sharegpt_speakers(self) -> None:
        turns = [
            {"role": "user", "content": None, "from": "human", "value": "Question"},
            {"role": "assistant", "content": None, "from": "gpt", "value": "Answer"},
            {"role": "assistant", "content": None, "from": None, "value": "metadata"},
        ]
        for source, row in (
            ("openai_chat", {"conversations": turns}),
            ("openai_chat", {"messages": turns}),
            ("auto", {"schema": "grad.trajectory/1", "messages": turns}),
        ):
            with self.subTest(source=source):
                messages = normalize_traces([row], source=source)[0]["messages"]
                self.assertEqual([m["content"] for m in messages], ["Question", "Answer", ""])

    def test_sharegpt_prompt_only_affects_its_own_replies(self) -> None:
        row = {"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": None, "value": "internal-label-7"},
            {"role": "human", "content": "Question", "value": None},
            {"role": "assistant", "content": None, "value": "Answer"},
            {"role": "user", "content": None, "value": "Next"},
            {"role": "assistant", "content": None, "value": "Reply"},
            {"role": "user", "content": "Another"},
            {"role": "assistant", "content": None, "value": "metadata"},
        ]}
        messages = normalize_traces([row])[0]["messages"]
        self.assertEqual([msg["content"] for msg in messages], [
            "Hi", "", "Question", "Answer", "Next", "Reply", "Another", "",
        ])

    def test_mixed_alias_prompt_with_content_and_null_value(self) -> None:
        row = {"messages": [
            {"role": "human", "content": "Question", "value": None},
            {"role": "assistant", "content": None, "value": "Answer"},
        ]}
        self.assertEqual(normalize_traces([row])[0]["messages"][1]["content"], "Answer")

    def test_native_structured_turns_keep_extensions_out_after_value_prompt(self) -> None:
        turns = [
            {"role": "user", "content": None, "value": "Hi"},
            {"role": "assistant", "content": None, "refusal": "no", "value": "metadata"},
            {"role": "assistant", "from": None, "content": None, "function_call": {"name": "lookup"}, "value": "metadata"},
            {"role": "assistant", "content": None, "reasoning_content": "notes", "value": "metadata"},
            {"role": "tool", "content": None, "tool_call_id": "c1", "value": "metadata"},
        ]
        for column in ("conversations", "messages"):
            messages = normalize_traces([{column: turns}])[0]["messages"]
            self.assertEqual([msg["content"] for msg in messages], ["Hi", "", "", "", ""])

    def test_explicit_openai_chat_recognizes_sharegpt_speakers(self) -> None:
        row = {"messages": [
            {"role": "human", "content": None, "value": "Question"},
            {"role": "gpt", "content": None, "value": "Answer"},
        ]}
        messages = normalize_traces([row], source="openai_chat")[0]["messages"]
        self.assertEqual([msg["content"] for msg in messages], ["Question", "Answer"])

    def test_explicit_openai_chat_preserves_nulls_with_padded_columns(self) -> None:
        row = {"messages": [
            {"role": "user", "content": "Hi", "from": None},
            {"role": "assistant", "content": None, "from": None, "value": "generation timed out"},
        ]}
        messages = normalize_traces([row], source="openai_chat")[0]["messages"]
        self.assertEqual(messages[1]["content"], "")

    def test_mapped_hf_conversations_preserve_layout(self) -> None:
        from grad_trainer.sources import _map_hf_columns

        row = {"conversations": [
            {"role": "user", "content": "Hi", "value": None},
            {"role": "assistant", "content": None, "value": "Hello"},
        ]}
        mapped = _map_hf_columns(row, {"messages": "conversations"}, repo="test/chat")
        self.assertEqual(normalize_traces([mapped])[0]["messages"], normalize_traces([row])[0]["messages"])

    def test_native_null_content_is_not_filled_from_extensions(self) -> None:
        for source in ("auto", "grad_trajectories", "openai_chat"):
            for role in ("assistant", "tool"):
                with self.subTest(source=source, role=role):
                    row = {"messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": role, "content": None, "value": "internal-label-7"},
                    ]}
                    self.assertEqual(normalize_traces([row], source=source)[0]["messages"][1]["content"], "")

    def test_sharegpt_text_survives_reasoning_and_tool_metadata(self) -> None:
        turns = [
            {"from": None, "role": "gpt", "content": None, "value": "Answer", "reasoning_content": "thinking"},
            {"from": None, "role": "tool", "content": None, "value": "Result", "tool_call_id": "c1"},
            {"role": "gpt", "content": None, "value": "Reply", "reasoning": "notes"},
            {"role": "bot", "content": "", "value": "Done"},
            {"role": "observation", "content": " ", "value": "Output"},
        ]
        for column in ("conversations", "messages"):
            messages = normalize_traces([{column: turns}])[0]["messages"]
            self.assertEqual([msg["content"] for msg in messages], ["Answer", "Result", "Reply", "Done", "Output"])
            self.assertEqual(messages[0]["reasoning_content"], "thinking")
            self.assertEqual(messages[1]["tool_call_id"], "c1")
            self.assertEqual(messages[2]["reasoning"], "notes")

    def test_unsupported_reasoning_shape_does_not_hide_sharegpt_text(self) -> None:
        for reasoning in ({"summary": "notes"}, ["notes"]):
            turn = {"role": "assistant", "content": None, "value": "Answer", "reasoning": reasoning}
            self.assertEqual(normalize_traces([{"conversations": [turn]}])[0]["messages"][0]["content"], "Answer")

    def test_sharegpt_turns_keep_content_when_exporters_mix_field_names(self) -> None:
        row = {
            "conversations": [
                {"from": "human", "content": "What happens next?"},
                {"role": "assistant", "value": "Review the report."},
                {"role": "user", "content": "Do I need another run?"},
                {"from": "gpt", "value": "Use the existing report."},
            ],
        }
        self.assertEqual(
            normalize_traces([row])[0]["messages"],
            [
                {"role": "user", "content": "What happens next?"},
                {"role": "assistant", "content": "Review the report."},
                {"role": "user", "content": "Do I need another run?"},
                {"role": "assistant", "content": "Use the existing report."},
            ],
        )

    def test_nullable_sharegpt_columns_preserve_roles_and_content(self) -> None:
        row = {
            "conversations": [
                {"from": "human", "role": None, "value": None, "content": "Question"},
                {"from": None, "role": "gpt", "value": "Answer", "content": None},
                {"from": "human", "role": None, "value": "Next", "content": None},
                {"from": None, "role": "assistant", "value": "Fallback", "content": ""},
                {"role": None, "content": "Still here"},
                {"role": "  ", "from": "gpt", "value": "Answer", "content": ""},
                {"role": "human", "value": "Question", "content": "  "},
                {"role": "assistant", "content": ""},
            ],
        }
        self.assertEqual(
            normalize_traces([row])[0]["messages"],
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer"},
                {"role": "user", "content": "Next"},
                {"role": "assistant", "content": "Fallback"},
                {"role": "user", "content": "Still here"},
                {"role": "assistant", "content": "Answer"},
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": ""},
            ],
        )

    def test_messages_with_only_role_aliases_and_padded_columns(self) -> None:
        row = {"messages": [
            {"from": None, "role": "human", "value": "Question", "content": None},
            {"from": None, "role": "gpt", "value": "Answer", "content": None},
            {"role": "observation", "content": "Result"},
            {"role": "model", "content": "Done"},
        ]}
        self.assertEqual(normalize_traces([row])[0]["messages"], [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
            {"role": "tool", "content": "Result"},
            {"role": "assistant", "content": "Done"},
        ])

    def test_sharegpt_nullable_content_without_from_column(self) -> None:
        for prompt_role in ("user", "human"):
            turns = [
                {"role": prompt_role, "content": None, "value": "Question"},
                {"role": "assistant", "content": None, "value": "Answer"},
            ]
            messages = normalize_traces([{"conversations": turns}])[0]["messages"]
            self.assertEqual(messages, [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer"},
            ])

    def test_padded_tool_output(self) -> None:
        for column in ("conversations", "messages"):
            turns = [
                {"from": None, "role": "tool", "content": None, "value": "Result"},
                {"from": None, "role": "assistant", "content": "Done", "value": None},
            ]
            messages = normalize_traces([{column: turns}])[0]["messages"]
            self.assertEqual(messages[0], {"role": "tool", "content": "Result"})

    def test_sharegpt_fallback_depends_on_turn_shape_in_both_columns(self) -> None:
        turns = [
            {"role": "human", "content": "", "value": "Question"},
            {"role": "gpt", "content": "  ", "value": "Answer"},
            {"role": "user", "content": None, "value": "Next"},
            {"role": "assistant", "function_call": {"name": "lookup"}, "value": "Calling lookup"},
            {"role": "tool", "content": None, "value": "Result"},
            {"role": "assistant", "refusal": "no", "value": "No thanks"},
            {"role": "assistant", "content": None, "value": "Final"},
        ]
        for column in ("conversations", "messages"):
            with self.subTest(column=column):
                messages = normalize_traces([{column: turns}])[0]["messages"]
                self.assertEqual([msg["content"] for msg in messages], [
                    "Question", "Answer", "Next", "Calling lookup", "Result", "No thanks", "Final",
                ])

    def test_reasoning_is_not_replaced_by_metadata(self) -> None:
        turn = {"role": "assistant", "content": None, "reasoning_content": "thinking", "value": "metadata"}
        for column in ("conversations", "messages"):
            messages = normalize_traces([{column: [{"from": "human", "value": "Hi"}, turn]}])[0]["messages"]
            self.assertEqual(messages[1], {"role": "assistant", "content": "", "reasoning_content": "thinking"})

    def test_native_alias_with_empty_content_keeps_it(self) -> None:
        row = {"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "model", "content": "", "value": "metadata"},
        ]}
        messages = normalize_traces([row], source="openai_chat")[0]["messages"]
        self.assertEqual(messages[1], {"role": "assistant", "content": ""})

    def test_native_content_wins_over_extensions_in_mixed_turns(self) -> None:
        for column in ("messages", "conversations"):
            turns = [
                {"from": "human", "value": "Hi"},
                {"role": "assistant", "content": "", "value": "metadata"},
                {"role": "assistant", "content": "  ", "value": "metadata"},
                {"role": "assistant", "content": None, "function_call": {"name": "lookup"}, "value": "metadata"},
                {"role": "tool", "content": None, "value": "metadata"},
                {"role": "tool", "content": None, "tool_call_id": "lookup", "value": "metadata"},
                {"role": "assistant", "content": None, "refusal": "no", "value": "metadata"},
            ]
            messages = normalize_traces([{column: turns}])[0]["messages"]
            self.assertEqual([msg["content"] for msg in messages], ["Hi", "", "  ", "", "", "", ""])

    def test_native_tool_call_does_not_import_extension_as_text(self) -> None:
        turn = {"role": "assistant", "content": None, "value": "metadata",
                "tool_calls": [{"id": "call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}
        for prompt in ({"role": "user", "content": "Hi"}, {"from": "human", "value": "Hi"}):
            row = {"messages": [prompt, turn]}
            message = normalize_traces([row], source="openai_chat")[0]["messages"][1]
            self.assertIsNone(message["content"])
            self.assertEqual(message["tool_calls"], turn["tool_calls"])

    def test_openinference_and_otlp_list_attributes(self) -> None:
        openinference = {
            "span_id": "s",
            "attributes": {
                "llm.model_name": "gpt-x",
                "llm.input_messages.0.message.role": "user",
                "llm.input_messages.0.message.content": "hi",
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.content": "hello",
            },
        }
        rec = normalize_traces([openinference])[0]
        self.assertEqual([m["content"] for m in rec["messages"]], ["hi", "hello"])
        self.assertEqual(rec["metadata"]["model"], "gpt-x")
        otlp = {
            "traceId": "t1",
            "spanId": "s1",
            "attributes": [
                {"key": "gen_ai.request.model", "value": {"stringValue": "m"}},
                {"key": "gen_ai.prompt.0.role", "value": {"stringValue": "user"}},
                {"key": "gen_ai.prompt.0.content", "value": {"stringValue": "q"}},
                {"key": "gen_ai.completion.0.content", "value": {"stringValue": "a"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "3"}},
                {"key": "tags", "value": {"arrayValue": {"values": [{"stringValue": "x"}]}}},
            ],
        }
        self.assertEqual(detect_source(otlp), "otel")
        rec = normalize_traces([otlp])[0]
        self.assertEqual((rec["session_id"], rec["id"]), ("t1", "s1"))
        self.assertEqual(rec["messages"][1], {"role": "assistant", "content": "a"})

    def test_genai_semconv_json_messages(self) -> None:
        row = {
            "attributes": {
                "gen_ai.input.messages": '[{"role": "user", "parts": [{"type": "text", "content": "q"}]}]',
                "gen_ai.output.messages": [{"role": "assistant", "content": "a"}],
                "gen_ai.conversation.id": "c1",
            }
        }
        rec = normalize_traces([row])[0]
        self.assertEqual([m["content"] for m in rec["messages"]], ["q", "a"])
        self.assertEqual(rec["session_id"], "c1")
        plain = {"attributes": {"gen_ai.input.messages": "just text"}}
        self.assertEqual(normalize_traces([plain])[0]["messages"], [{"role": "user", "content": "just text"}])

    def test_tool_calls_and_anthropic_blocks_are_kept(self) -> None:
        call = [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
        row = {
            "request": {"messages": [{"role": "user", "content": "go"}], "tools": [{"type": "function"}]},
            "response": {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": call}}]},
        }
        rec = normalize_traces([row])[0]
        self.assertEqual(rec["messages"][1]["tool_calls"], call)
        self.assertEqual(rec["tools"], [{"type": "function"}])
        anthropic = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "q"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {"a": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "res"}]},
            ]
        }
        msgs = normalize_traces([anthropic])[0]["messages"]
        self.assertEqual(msgs[1]["tool_calls"][0]["function"], {"name": "f", "arguments": {"a": 1}})
        self.assertEqual((msgs[2]["role"], msgs[2]["content"]), ("tool", "res"))
        # OpenAI's developer role is a system prompt; the record schema and renderer know only system.
        dev = {"request": {"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": "hi"}]}, "response": {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}}
        self.assertEqual([m["role"] for m in normalize_traces([dev])[0]["messages"]], ["system", "user", "assistant"])

    def test_native_records_pass_through(self) -> None:
        rows = [
            {"prompt": "p", "chosen": "c", "rejected": "r", "group_id": 7},
            {"query": "q", "positive": "d", "negatives": ["n"]},
            {"state": {"t": 1}, "questions": {"x": {"type": "noul"}}, "expected_output": {"x": 1}},
            {"schema": "grad.trajectory/1", "group_id": "g", "role": "chosen", "input": {"messages": []}, "output": {"turns": []}},
        ]
        recs = normalize_traces(rows)
        self.assertEqual(len(recs), 4)
        self.assertEqual(recs[0]["group_id"], "7")
        self.assertEqual(recs[3]["schema"], "grad.trajectory/1")

    def test_detection_edge_cases_and_skip_stats(self) -> None:
        self.assertEqual(detect_source({"root_span_id": "r", "input": "x", "output": "y"}), "braintrust")
        self.assertEqual(detect_source({"traceId": "t", "input": "x"}), "langfuse")
        self.assertEqual(detect_source({"$ai_input": []}), "posthog")
        records, skipped = normalize_traces_with_stats(["text", {"messages": []}, {"inputs": {}, "outputs": {}}])
        self.assertEqual(records, [])
        self.assertEqual(skipped, {"not_an_object": 1, "grad_trajectories:no_messages": 1, "langsmith:no_messages": 1})
        openai = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "tools": [{"type": "function"}]}
        self.assertEqual(parse_row(openai, "openai_chat")[0], openai)
        with self.assertRaisesRegex(ValueError, "Unknown trace connector"):
            parse_row({}, "splunk")
        deep: dict = {"role": "user", "content": "x"}
        for _ in range(20):
            deep = {"message": deep}
        self.assertEqual(normalize_traces([{"input": deep, "output": "y"}])[0]["messages"], [{"role": "assistant", "content": "y"}])
        flat = {"inputs": {"q": 1}, "outputs": {"generations": [{"text": "a"}]}}
        self.assertEqual(normalize_traces([flat], source="langsmith")[0]["messages"][-1]["content"], "a")
        scores = normalize_traces([{"messages": [{"role": "user", "content": "x"}], "scores": [{"name": "a", "value": 1}, {"name": "b", "value": True}]}])
        self.assertEqual(scores[0]["scores"], {"a": 1.0})

    def test_standard_public_dataset_layouts_auto_detect(self) -> None:
        sharegpt = {
            "conversations": [
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi there"},
            ]
        }
        alpaca = {"instruction": "Translate", "input": "Cat", "output": "Chat"}
        qa = {"question": "2+2?", "answer": "4"}
        math_row = {"problem": "3*3?", "solution": "9"}
        for row in (sharegpt, alpaca, qa, math_row):
            self.assertEqual(detect_source(row), "grad_trajectories")
        recs = normalize_traces([sharegpt, alpaca, qa, math_row])
        self.assertEqual(recs[0]["messages"], [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}])
        self.assertEqual((recs[1]["prompt"], recs[1]["completion"]), ("Translate\n\nCat", "Chat"))
        self.assertEqual((recs[2]["prompt"], recs[2]["expected_output"]), ("2+2?", "4"))
        self.assertEqual((recs[3]["prompt"], recs[3]["expected_output"]), ("3*3?", "9"))

    def test_import_preserves_train_name_reasoning_and_media_identically_to_push(self) -> None:
        native = {
            "id": "trace-1",
            "messages": [
                {"role": "system", "content": "You are a tool-using assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compute 20 + 13 from this image."},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a": 20, "b": 13}'},
                        }
                    ],
                    "train": False,
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "add",
                    "content": "33",
                },
                {
                    "role": "assistant",
                    "content": "33",
                    "reasoning_content": "The calculator returned 33.",
                    "train": True,
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "add", "description": "Add two numbers"},
                }
            ],
            "expected_output": "33",
        }
        for connector in ("auto", "grad_trajectories", "openai_chat"):
            with self.subTest(connector=connector):
                parsed, reason = parse_row(native, connector)
                self.assertIsNone(reason)
                self.assertEqual(parsed, native)

        # Tool-call turn without a content key and with reasoning alias are preserved identically too.
        no_content_turn = {
            "id": "trace-2",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
                    "train": False,
                },
                {"role": "tool", "tool_call_id": "c1", "name": "ping", "content": "pong"},
                {"role": "assistant", "content": "done", "reasoning": "checked"},
            ],
        }
        self.assertEqual(parse_row(no_content_turn, "auto")[0], no_content_turn)


if __name__ == "__main__":
    unittest.main()
