"""File formats and provider file rows: parsing and auto-detection."""

from __future__ import annotations

import base64
import json
import struct
import unittest
from unittest import mock

from grad_trainer.import_runner import detect_source, normalize_traces, normalize_traces_with_stats, parse_row
from grad_trainer.records import coerce_messages
from grad_trainer.templates import render_chat


PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
# 0.1 s of silence, 8 kHz mono PCM16.
WAV = base64.b64encode(
    struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 1636, b"WAVE", b"fmt ", 16, 1, 1, 8000, 16000, 2, 16, b"data", 1600) + bytes(1600)
).decode()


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


def _otlp(value: object) -> dict:
    if isinstance(value, dict):
        return {"kvlistValue": {"values": [{"key": k, "value": _otlp(v)} for k, v in value.items()]}}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_otlp(v) for v in value]}}
    return {"stringValue": value}


class ConnectorEdgeCaseTests(unittest.TestCase):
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

    def test_sharegpt_turns_read_past_padded_columns(self) -> None:
        for column in ("conversations", "messages"):
            for pad in (None, "", "  "):
                with self.subTest(column=column, pad=pad):
                    turns = [
                        {"from": pad, "role": "system", "value": "Be terse", "content": pad},
                        {"from": "human", "role": pad, "value": pad, "content": "Question"},
                        {"from": pad, "role": "gpt", "value": "Answer", "content": pad},
                        {"from": pad, "role": "user", "value": "Next", "content": pad},
                        {"from": "gpt-4o", "role": "assistant", "value": "Reply", "content": pad},
                        {"from": pad, "role": "tool", "value": "Result", "content": pad},
                        {"from": pad, "role": "assistant", "value": pad, "content": "Done"},
                    ]
                    self.assertEqual(normalize_traces([{column: turns}])[0]["messages"], [
                        {"role": "system", "content": "Be terse"},
                        {"role": "user", "content": "Question"},
                        {"role": "assistant", "content": "Answer"},
                        {"role": "user", "content": "Next"},
                        {"role": "assistant", "content": "Reply"},
                        {"role": "tool", "content": "Result"},
                        {"role": "assistant", "content": "Done"},
                    ])

    def test_numeric_value_beside_empty_content_is_not_a_reply(self) -> None:
        row = {"messages": [
            {"role": "user", "content": "Hi", "value": 1},
            {"role": "assistant", "content": "", "value": 0.8},
            {"role": "assistant", "content": None, "value": 0.2},
        ]}
        for source in ("auto", "openai_chat"):
            messages = normalize_traces([row], source=source)[0]["messages"]
            self.assertEqual([m["content"] for m in messages], ["Hi", "", ""])

    def test_value_can_hold_content_parts_or_a_numeric_answer(self) -> None:
        row = {"conversations": [
            {"role": "user", "content": None, "value": [{"type": "text", "text": "6*7?"}]},
            {"role": "assistant", "value": 42},
            {"from": "human", "value": "Are you sure?"},
            {"from": "gpt", "content": "Yes, 42", "value": 0.9},
        ]}
        messages = normalize_traces([row])[0]["messages"]
        self.assertEqual([m["content"] for m in messages], ["6*7?", "42", "Are you sure?", "Yes, 42"])

    def test_native_content_is_not_replaced_by_a_value_extension(self) -> None:
        calls = [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
        row = {"messages": [
            {"role": "user", "content": "Hi", "value": "label"},
            {"role": "assistant", "content": None, "tool_calls": calls, "value": "label"},
            {"role": "assistant", "content": None, "function_call": {"name": "lookup"}, "value": "label"},
            {"role": "assistant", "content": "", "refusal": "no", "value": "label"},
        ]}
        for source in ("auto", "openai_chat"):
            messages = normalize_traces([row], source=source)[0]["messages"]
            self.assertEqual([m["content"] for m in messages], ["Hi", None, "", ""])
            self.assertEqual(messages[1]["tool_calls"], calls)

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

    def test_otel_genai_semconv_tool_calls(self) -> None:
        """Every part of a tool-calling exchange is mapped (semantic conventions v1.37+)."""
        inputs = [
            {"role": "user", "parts": [{"type": "text", "content": "Weather in Paris?"}]},
            {"role": "assistant", "parts": [{"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}]},
            {"role": "tool", "parts": [
                {"type": "tool_call_response", "id": "c1", "response": {"sky": "pluie légère"}},
                {"type": "tool_call_response", "id": "c0", "result": "ok"},  # Pydantic AI's key
            ]},
        ]
        outputs = [{"role": "assistant", "finish_reason": "tool_call", "parts": [
            {"type": "text", "content": "Checking again."},
            {"type": "tool_call", "id": "c2", "name": "get_weather", "arguments": '{"city": "Lyon"}'},
            {"type": "tool_call", "name": "get_time"},
        ]}]
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
        definitions = [
            {"type": "function", "name": "get_weather", "description": "Weather", "parameters": parameters},
            {"name": "get_time", "input_schema": parameters},
            {"type": "web_search", "name": "web_search"},
        ]
        system = [{"type": "text", "content": "Be brief."}, {"type": "text", "content": "Use tools."}]
        structured = {
            "gen_ai.system_instructions": system,
            "gen_ai.input.messages": inputs,
            "gen_ai.output.messages": outputs,
            "gen_ai.tool.definitions": definitions,
        }

        encodings = {
            "structured": structured,
            "json": {k: json.dumps(v) for k, v in structured.items()},
            "otlp": [{"key": k, "value": _otlp(v)} for k, v in structured.items()],
        }

        def call(name: str, arguments: object, **ids: str) -> dict:
            return {**ids, "type": "function", "function": {"name": name, "arguments": arguments}}

        for encoding, attributes in encodings.items():
            with self.subTest(encoding=encoding):
                rec = normalize_traces([{"attributes": attributes}])[0]
                self.assertEqual(
                    rec["messages"],
                    [
                        {"role": "system", "content": "Be brief.\nUse tools."},
                        {"role": "user", "content": "Weather in Paris?"},
                        {"role": "assistant", "content": None, "tool_calls": [call("get_weather", {"city": "Paris"}, id="c1")]},
                        {"role": "tool", "content": '{"sky": "pluie légère"}', "tool_call_id": "c1"},
                        {"role": "tool", "content": "ok", "tool_call_id": "c0"},
                        {
                            "role": "assistant",
                            "content": "Checking again.",
                            "tool_calls": [call("get_weather", '{"city": "Lyon"}', id="c2"), call("get_time", {})],
                        },
                    ],
                )
                self.assertEqual(
                    rec["tools"],
                    [
                        {"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": parameters}},
                        {"type": "function", "function": {"name": "get_time", "parameters": parameters}},
                    ],
                )

    def test_otel_system_instructions_do_not_repeat_or_stand_alone(self) -> None:
        chat = [{"role": "system", "content": "from history"}, {"role": "user", "content": "q"}]
        rec = normalize_traces([{"attributes": {"gen_ai.system_instructions": "s", "gen_ai.input.messages": chat}}])[0]
        self.assertEqual(rec["messages"], chat)
        self.assertEqual(normalize_traces([{"attributes": {"gen_ai.system_instructions": "s"}}]), [])

    def test_otel_indexed_tool_calls(self) -> None:
        """OpenLLMetry and OpenInference write one attribute per field of each tool call."""
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
        tool = {"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": parameters}}
        arguments = '{"city": "Paris"}'
        openllmetry = {
            "gen_ai.prompt.0.role": "user",
            "gen_ai.prompt.0.content": "Weather?",
            "gen_ai.prompt.1.role": "assistant",
            "gen_ai.prompt.1.tool_calls.0.id": "c1",
            "gen_ai.prompt.1.tool_calls.0.name": "get_weather",
            "gen_ai.prompt.1.tool_calls.0.arguments": arguments,
            "gen_ai.prompt.2.role": "tool",
            "gen_ai.prompt.2.content": "rain",
            "gen_ai.prompt.2.tool_call_id": "c1",
            "gen_ai.completion.0.finish_reason": "tool_calls",
            "gen_ai.completion.0.tool_calls.0.id": "c2",
            "gen_ai.completion.0.tool_calls.0.name": "get_weather",
            "gen_ai.completion.0.tool_calls.0.arguments": arguments,
            "llm.request.functions.0.name": "get_weather",
            "llm.request.functions.0.description": "Weather",
            "llm.request.functions.0.parameters": json.dumps(parameters),
        }
        call = "message.tool_calls.0.tool_call"
        openinference = {
            "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.contents.0.message_content.type": "text",
            "llm.input_messages.0.message.contents.0.message_content.text": "Weather?",
            f"llm.input_messages.1.{call}.id": "c1",
            f"llm.input_messages.1.{call}.function.name": "get_weather",
            f"llm.input_messages.1.{call}.function.arguments": arguments,
            "llm.input_messages.1.message.role": "assistant",
            "llm.input_messages.2.message.role": "tool",
            "llm.input_messages.2.message.content": "rain",
            "llm.input_messages.2.message.tool_call_id": "c1",
            "llm.output_messages.0.message.role": "assistant",
            f"llm.output_messages.0.{call}.id": "c2",
            f"llm.output_messages.0.{call}.function.name": "get_weather",
            f"llm.output_messages.0.{call}.function.arguments": arguments,
            "llm.tools.0.tool.json_schema": json.dumps(tool),
        }

        def nested_call(call_id: str) -> dict:
            return {"role": "assistant", "tool_calls": [{"tool_call": {"id": call_id, "function": {"name": "get_weather", "arguments": arguments}}}]}

        nested = {
            "llm": {
                "input_messages": [
                    {"message": {"role": "user", "contents": [{"message_content": {"type": "text", "text": "Weather?"}}]}},
                    {"message": nested_call("c1")},
                    {"message": {"role": "tool", "content": "rain", "tool_call_id": "c1"}},
                ],
                "output_messages": [{"message": nested_call("c2")}],
                "tools": [{"tool": {"json_schema": tool}}],
            }
        }
        nested_openllmetry = {
            "gen_ai": {
                "prompt": [
                    {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": arguments}]},
                    {"role": "tool", "content": "rain", "tool_call_id": "c1"},
                ],
                "completion": [{"tool_calls": [{"id": "c2", "name": "get_weather", "arguments": arguments}]}],
            },
            "llm": {"request": {"functions": [tool["function"]]}},
        }
        exporters = {
            "openllmetry": openllmetry,
            "openinference": openinference,
            "nested openllmetry": nested_openllmetry,
            "nested openinference": nested,
            "otlp openinference": [{"key": f"llm.{k}", "value": _otlp(v)} for k, v in nested["llm"].items()],
        }
        for exporter, attributes in exporters.items():
            with self.subTest(exporter=exporter):
                rec = normalize_traces([{"attributes": attributes}])[0]
                user, asked, result, answer = rec["messages"]
                self.assertEqual(user, {"role": "user", "content": "Weather?"})
                self.assertEqual(result, {"role": "tool", "content": "rain", "tool_call_id": "c1"})
                for msg, call_id in ((asked, "c1"), (answer, "c2")):
                    self.assertEqual(msg["role"], "assistant")
                    self.assertEqual(
                        msg["tool_calls"],
                        [{"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": arguments}}],
                    )
                self.assertEqual(rec["tools"], [tool])
        # With content capture off, a completion is only its finish reason: still no messages.
        self.assertEqual(normalize_traces([{"attributes": {"gen_ai.completion.0.finish_reason": "stop"}}]), [])
        # A call cut off before its name was not captured either.
        cut = {"gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.tool_calls.0.id": "c1"}
        self.assertEqual(normalize_traces([{"attributes": cut}]), [])

    def test_otel_anthropic_blocks_in_indexed_content(self) -> None:
        """OpenLLMetry writes Anthropic content blocks as a JSON string."""
        blocks = [
            [{"type": "text", "text": "First."}, {"type": "text", "text": "Second."}],
            [{"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}, {"type": "tool_use", "id": "t2", "name": "f", "input": {}}],
            [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "one"}]},
                {"type": "tool_result", "tool_use_id": "t2", "content": "two"},
                {"type": "text", "text": "Go on."},
            ],
        ]
        attrs: dict = {"gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": '[{"type": "fruit"}]'}
        for i, role in enumerate(("user", "assistant", "user")):
            attrs |= {f"gen_ai.prompt.{i}.role": role, f"gen_ai.prompt.{i}.content": json.dumps(blocks[i])}
        attrs["gen_ai.system_instructions"] = "Be brief."
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool", "tool", "user", "assistant"])
        self.assertEqual(messages[1]["content"], "First.\nSecond.")
        self.assertEqual([c["function"]["arguments"] for c in messages[2]["tool_calls"]], [{"a": 1}, {}])
        self.assertEqual([(m["tool_call_id"], m["content"]) for m in messages[3:5]], [("t1", "one"), ("t2", "two")])
        self.assertEqual(messages[5]["content"], "Go on.")
        self.assertEqual(messages[6]["content"], '[{"type": "fruit"}]')  # a reply that is JSON stays text

    def test_otel_indexed_content_keeps_literal_json_and_complete_calls(self) -> None:
        literal = '[{"type": "text", "text": "hello"}]'
        openinference = {"llm.output_messages.0.message.role": "assistant", "llm.output_messages.0.message.content": literal}
        self.assertEqual(normalize_traces([{"attributes": openinference}])[0]["messages"], [{"role": "assistant", "content": literal}])
        # The indexed copy of t1 lost its name; t2 is only indexed.
        partial = {
            "gen_ai.completion.0.content": json.dumps([{"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]),
            "gen_ai.completion.0.tool_calls.0.id": "t1",
            "gen_ai.completion.0.tool_calls.1.id": "t2",
            "gen_ai.completion.0.tool_calls.1.name": "g",
            "gen_ai.completion.0.tool_calls.1.arguments": {},
        }
        calls = normalize_traces([{"attributes": partial}])[0]["messages"][0]["tool_calls"]
        self.assertEqual([(c["id"], c["function"]) for c in calls], [("t1", {"name": "f", "arguments": {"a": 1}}), ("t2", {"name": "g", "arguments": {}})])
        # Without IDs, an equal call is the same one and a different call is kept.
        partial = {
            "gen_ai.completion.0.content": json.dumps([{"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]),
            "gen_ai.completion.0.tool_calls.0.name": "f",
            "gen_ai.completion.0.tool_calls.0.arguments": '{"a": 1}',
            "gen_ai.completion.0.tool_calls.1.name": "g",
            "gen_ai.completion.0.tool_calls.1.arguments": {},
        }
        calls = normalize_traces([{"attributes": partial}])[0]["messages"][0]["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in calls], ["f", "g"])

    def test_otel_reasoning_only_reply_is_not_an_empty_message(self) -> None:
        question = {"role": "user", "parts": [{"type": "text", "content": "q"}]}
        thinking = [{"type": "thinking", "thinking": "hm"}, {"type": "redacted_thinking", "data": "x"}]
        block = "llm.output_messages.0.message.contents.0.message_content"
        for attrs in (
            {"gen_ai.prompt.0.content": "q", "gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": json.dumps(thinking)},
            {"llm.input_messages.0.message.content": "q", f"{block}.type": "reasoning", f"{block}.text": "hm"},
            {"gen_ai.input.messages": [question], "gen_ai.output.messages": [{"role": "assistant", "parts": [{"type": "reasoning", "content": "hm"}]}]},
        ):
            with self.subTest(attrs=attrs):
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "q"}])

    def test_otel_reasoning_is_kept_beside_the_reply(self) -> None:
        block = "llm.output_messages.0.message.contents"
        parts = [{"type": "thinking", "content": "hm"}, {"type": "text", "content": "a"}]
        for attrs in (
            {"gen_ai.completion.0.content": json.dumps([{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "a"}])},
            {f"{block}.0.message_content.type": "reasoning", f"{block}.0.message_content.text": "hm", f"{block}.1.message_content.text": "a"},
            {"gen_ai.input.messages": [], "gen_ai.output.messages": [{"role": "assistant", "parts": parts}]},
        ):
            with self.subTest(attrs=attrs):
                expected = [{"role": "assistant", "content": "a", "reasoning_content": "hm"}]
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], expected)

    def test_otel_spans_with_a_cut_off_call_or_missing_media_are_skipped(self) -> None:
        """What is left would teach the wrong reply: a result without its call, or an answer about an unseen image."""
        call = "gen_ai.prompt.1.tool_calls.0"
        history = {
            "gen_ai.prompt.0.content": "q",
            "gen_ai.prompt.1.role": "assistant",
            f"{call}.id": "c1",
            f"{call}.name": "f",
            f"{call}.arguments": '{"city": "Paris"}',
            "gen_ai.prompt.2.role": "tool",
            "gen_ai.prompt.2.content": "rain",
            "gen_ai.prompt.2.tool_call_id": "c1",
            "gen_ai.completion.0.content": "It rains.",
        }
        self.assertEqual(len(normalize_traces([{"attributes": history}])[0]["messages"]), 4)
        image = [{"type": "image", "source": {"type": "base64", "data": "aGk="}}, {"type": "text", "text": "What is this?"}]
        blob = [{"role": "user", "parts": [{"type": "blob", "modality": "image", "content": "aGk="}, {"type": "text", "content": "What is this?"}]}]
        for attrs in (
            {**history, f"{call}.arguments": '{"city": "Par'},
            {**history, f"{call}.name": None},
            {**history, "gen_ai.prompt.0.content": json.dumps(image)},
            {"gen_ai.input.messages": blob, "gen_ai.output.messages": [{"role": "assistant", "content": "a"}]},
            # The same in messages with the provider's own fields instead of parts.
            {"gen_ai.input.messages": [{"role": "user", "content": image}], "gen_ai.output.messages": [{"role": "assistant", "content": "a"}]},
            {
                "gen_ai.input.messages": "q",
                "gen_ai.output.messages": [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": '{"a":'}}]}],
            },
            {"gen_ai.system_instructions": blob[0]["parts"], "gen_ai.input.messages": "q", "gen_ai.output.messages": "a"},
        ):
            with self.subTest(attrs=attrs):
                self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_semconv_messages_in_provider_format(self) -> None:
        """Some exporters put OpenAI or Anthropic messages in the semantic conventions attributes."""
        fn = {"name": "f", "arguments": {"a": 1}}
        call = {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": fn}]}
        results = [{"role": "tool", "content": "7", "tool_call_id": "t1"}, {"role": "user", "content": "go on"}]
        anthropic = [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "7"}, {"type": "text", "text": "go on"}]},
        ]
        for history in ([call, *results], anthropic):
            with self.subTest(history=history):
                attrs = {"gen_ai.input.messages": json.dumps(history), "gen_ai.output.messages": [{**call, "reasoning_content": "hm"}]}
                messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
                self.assertEqual(messages, [call, *results, {**call, "reasoning_content": "hm"}])
        for content, expected in (
            (["a", "b"], "a\nb"),
            ([{"type": "input_text", "text": "a"}, {"type": "text", "text": "b"}, {"text": "c"}], "a\nb\nc"),
            ({"k": 1}, '{"k": 1}'),
        ):
            with self.subTest(content=content):
                attrs = {"gen_ai.input.messages": [{"role": "user", "content": content}], "gen_ai.output.messages": "a"}
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], expected)
        # A refusal is a reply, and an image must not disappear from its question.
        attrs = {"gen_ai.input.messages": "q", "gen_ai.output.messages": [{"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][-1], {"role": "assistant", "content": "no"})
        attrs = {"gen_ai.input.messages": [{"role": "user", "content": [{"type": "input_image", "image_url": PNG}]}], "gen_ai.output.messages": "a"}
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_single_message_with_parts(self) -> None:
        attrs = {
            "gen_ai.input.messages": {"role": "user", "parts": [{"type": "text", "content": "q"}]},
            "gen_ai.output.messages": json.dumps({"role": "assistant", "parts": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "content": "a"}]}),
        }
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(messages, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "hm"}])

    def test_otel_only_the_first_of_several_choices_is_kept(self) -> None:
        choices = [{"role": "assistant", "parts": [{"type": "text", "content": t}], "finish_reason": "stop"} for t in ("one", "two")]
        for value in (choices, json.dumps(choices), "\n " + json.dumps(choices)):
            attrs = {"gen_ai.input.messages": "q", "gen_ai.output.messages": value}
            messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
            self.assertEqual([m["content"] for m in messages], ["q", "one"])

    def test_otel_spans_with_media_the_trainer_cannot_load_are_skipped(self) -> None:
        """Dataset training takes inline media it can decode, in user and tool messages only."""

        def attrs(role: str, url: str) -> dict[str, str]:
            blocks = [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}]
            return {"gen_ai.prompt.0.role": role, "gen_ai.prompt.0.content": json.dumps(blocks), "gen_ai.completion.0.content": "A cat."}

        def audio(value: object) -> dict[str, object]:
            content = [{"type": "input_audio", "input_audio": value}]
            return {"gen_ai.input.messages": [{"role": "user", "content": content}], "gen_ai.output.messages": [{"role": "assistant", "content": "a"}]}

        for row in (attrs("user", PNG), audio({"format": "wav", "data": WAV})):
            with self.subTest(row=row):
                records, skipped = normalize_traces_with_stats([{"attributes": row}])
                self.assertEqual((len(records), skipped), (1, {}))
        for row in (
            attrs("user", "https://example.com/cat.png"),
            attrs("user", ""),
            attrs("user", "data:image/gif;base64,aGk="),
            attrs("user", "grad://media/med_0123456789abcdef01234567"),
            attrs("assistant", PNG),
            attrs("user", "data:image/png;base64,aGk="),  # not an image
            audio({"format": "wav", "data": "aGk="}),  # not a WAV file
            audio("aGk="),
            audio({"format": "mp3", "data": "aGk="}),
            audio({"format": "wav", "media_id": "med_0123456789abcdef01234567"}),
        ):
            with self.subTest(row=row):
                self.assertEqual(normalize_traces_with_stats([{"attributes": row}]), ([], {"otel:incomplete": 1}))

    def test_otel_decoder_errors_skip_only_the_affected_span(self) -> None:
        good = {"attributes": {"gen_ai.input.messages": "ok"}}
        image = {"type": "image_url", "image_url": {"url": PNG}}
        audio = {"type": "input_audio", "input_audio": {"format": "wav", "data": WAV}}
        for part, decoder, error in (
            (image, "decode_image", SyntaxError("broken PNG")),
            (image, "decode_image", EOFError("short image")),
            (audio, "decode_wav_bytes", struct.error("short header")),
        ):
            bad = {"attributes": {"gen_ai.input.messages": [{"role": "user", "parts": [part]}]}}
            with self.subTest(error=error), mock.patch(f"grad_trainer.multimodal.{decoder}", side_effect=error):
                self.assertEqual(normalize_traces_with_stats([bad, good]), (normalize_traces([good]), {"otel:incomplete": 1}))

    def test_otel_message_text_and_media(self) -> None:
        # Semantic conventions parts are joined as they are.
        parts = [{"type": "text", "content": "Hel"}, {"type": "text", "content": "lo"}]
        rec = normalize_traces([{"attributes": {"gen_ai.input.messages": [{"role": "user", "parts": parts}]}}])[0]
        self.assertEqual(rec["messages"], [{"role": "user", "content": "Hello"}])
        # Media the templates support stays in the message, a result of 0 is not empty, and a JSON reply is text.
        blocks = [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": PNG}}]
        reply = '[{"type": "image", "count": 2}]'
        attrs = {
            "gen_ai.prompt.0.role": "user",
            "gen_ai.prompt.0.content": json.dumps(blocks),
            "gen_ai.prompt.1.role": "tool",
            "gen_ai.prompt.1.content": 0,
            "gen_ai.completion.0.content": reply,
        }
        self.assertEqual([m["content"] for m in normalize_traces([{"attributes": attrs}])[0]["messages"]], [blocks, "0", reply])

    def test_otel_tool_results_follow_their_calls(self) -> None:
        """Pydantic AI writes a built-in tool's call and result as parts of one assistant message."""
        parts = [
            {"type": "tool_call", "id": "b1", "name": "f", "arguments": {}},
            {"type": "tool_call_response", "id": "b1", "result": "r"},
            {"type": "text", "content": "Answer"},
        ]
        attrs = {"gen_ai.input.messages": "q", "gen_ai.output.messages": [{"role": "assistant", "parts": parts}]}
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool", "assistant"])
        self.assertEqual((messages[1]["tool_calls"][0]["id"], messages[2]["tool_call_id"], messages[3]["content"]), ("b1", "b1", "Answer"))

    def test_otel_uncaptured_replies_are_not_trained(self) -> None:
        attrs = {
            "gen_ai.prompt.0.content": "q",
            "gen_ai.prompt.1.role": "assistant",
            "gen_ai.prompt.2.content": "go on",
            "gen_ai.completion.0.role": "assistant",
            "gen_ai.completion.0.finish_reason": "stop",
        }
        self.assertEqual(
            normalize_traces([{"attributes": attrs}])[0]["messages"],
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "train": False}, {"role": "user", "content": "go on"}],
        )

    def test_otel_cut_off_copy_of_a_call_gives_way_to_the_complete_one(self) -> None:
        def call(block: dict[str, object], attr: dict[str, object]) -> list[tuple[str, object]]:
            reply = {"role": "assistant", "content": json.dumps([{"type": "tool_use", **block}]), "tool_calls": [attr]}
            attrs = {"gen_ai.prompt": [{"role": "user", "content": "q"}], "gen_ai.completion": [reply]}
            calls = normalize_traces([{"attributes": attrs}])[0]["messages"][-1]["tool_calls"]
            return [(c["function"]["name"], c["function"]["arguments"]) for c in calls]

        openai = {"id": "t1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
        self.assertEqual(call({"id": "t1", "input": '{"a":'}, openai), [("f", '{"a": 1}')])
        self.assertEqual(call({"name": "f", "input": {"a": 1}}, {"function": {"name": "f", "arguments": '{"a":'}}), [("f", {"a": 1})])

    def test_otel_call_takes_its_id_from_the_other_copy(self) -> None:
        attrs = {
            "gen_ai.prompt.0.content": "q",
            "gen_ai.completion.0.content": json.dumps([{"type": "tool_use", "name": "f", "input": {"a": 1}}]),
            "gen_ai.completion.0.tool_calls.0.id": "t1",
            "gen_ai.completion.0.tool_calls.0.name": "f",
            "gen_ai.completion.0.tool_calls.0.arguments": '{"a": 1}',
        }
        calls = normalize_traces([{"attributes": attrs}])[0]["messages"][-1]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["t1"])

    def test_otel_object_tool_result(self) -> None:
        prompt = [{"role": "tool", "tool_call_id": "t1", "content": {"temperature": 7}}]
        attrs = {"gen_ai.prompt": prompt, "gen_ai.completion.0.content": "a"}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], '{"temperature": 7}')

    def test_openinference_audio_is_skipped(self) -> None:
        contents = [
            {"message_content": {"type": "text", "text": "What was said?"}},
            {"message_content": {"type": "audio", "audio": {"audio": {"url": "https://example.com/a.wav"}}}},
        ]
        attrs = {
            "llm.input_messages": [{"message": {"role": "user", "contents": contents}}],
            "llm.output_messages": [{"message": {"role": "assistant", "content": "hi"}}],
        }
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        # Nor is it lost when the exporter also writes the text as plain content, which is kept once.
        attrs["llm.input_messages"] = [{"message": {"role": "user", "content": "What was said?", "contents": contents}}]
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        attrs["llm.input_messages"] = [{"message": {"role": "user", "content": "What was said?", "contents": contents[:1]}}]
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], "What was said?")

    def test_otel_tool_result_media(self) -> None:
        def row(result: list[dict[str, object]], semconv: bool) -> dict[str, object]:
            if semconv:
                parts = [{"type": "tool_call_response", "id": "t1", "response": result}]
                return {"gen_ai.input.messages": [{"role": "tool", "parts": parts}], "gen_ai.output.messages": [{"role": "assistant", "content": "a"}]}
            blocks = [{"type": "tool_result", "tool_use_id": "t1", "content": result}]
            return {"gen_ai.prompt.0.content": json.dumps(blocks), "gen_ai.completion.0.content": "a"}

        image = [{"type": "image_url", "image_url": {"url": PNG}}]
        for semconv in (False, True):
            with self.subTest(semconv=semconv):
                self.assertEqual(normalize_traces([{"attributes": row(image, semconv)}])[0]["messages"][0]["content"], image)
                unsupported = row([{"type": "image", "source": {"type": "base64", "data": "aGk="}}], semconv)
                self.assertEqual(normalize_traces_with_stats([{"attributes": unsupported}]), ([], {"otel:incomplete": 1}))
                for field in ("file_data", "file_url"):
                    result = row([{"type": "input_file", field: "document"}], semconv)
                    self.assertEqual(normalize_traces_with_stats([{"attributes": result}]), ([], {"otel:incomplete": 1}))

    def test_otel_tool_result_shapes(self) -> None:
        image = {"type": "image_url", "image_url": {"url": PNG}}
        text = {"type": "text", "content": "Sunny"}
        for result, expected in (
            ([{"type": "text", "text": "Sunny"}], "Sunny"),
            ([text], "Sunny"),
            ([text, image], [{"type": "text", "text": "Sunny"}, image]),
            ({"temp": 21}, '{"temp": 21}'),
            ([1, 2], "[1, 2]"),
            ([{"type": "file", "path": "README.md"}], '[{"type": "file", "path": "README.md"}]'),
        ):
            for msg in (
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "t", "response": result}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": result}]},
            ):
                with self.subTest(msg=msg):
                    row = {"attributes": {"gen_ai.input.messages": [msg]}}
                    self.assertEqual(normalize_traces([row])[0]["messages"], [{"role": "tool", "tool_call_id": "t", "content": expected}])

    def test_otel_unsupported_or_malformed_parts_skip_only_their_span(self) -> None:
        good = {"attributes": {"gen_ai.input.messages": "ok"}}
        for kind in (["text"], {}, "server_tool_use", "web_search_tool_result", "mcp_tool_use", "unknown"):
            with self.subTest(kind=kind):
                parts = [{"type": kind, "name": "lookup"}, {"type": "text", "text": "Answer"}]
                for field in ("parts", "content"):
                    row = {"attributes": {"gen_ai.input.messages": "q", "gen_ai.output.messages": [{"role": "assistant", field: parts}]}}
                    self.assertEqual(normalize_traces_with_stats([row, good]), (normalize_traces([good]), {"otel:incomplete": 1}))

    def test_openinference_image_and_reasoning(self) -> None:
        block = "llm.input_messages.0.message.contents.0.message_content"
        reply = "llm.output_messages.0.message"
        attrs = {
            f"{block}.type": "image",
            f"{block}.image.image.url": PNG,
            f"{reply}.content": "4",
            f"{reply}.contents.0.message_content.type": "reasoning",
            f"{reply}.contents.0.message_content.text": "2+2 is 4.",
        }
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(messages[0]["content"], [{"type": "image_url", "image_url": {"url": PNG}}])
        self.assertEqual(messages[1], {"role": "assistant", "content": "4", "reasoning_content": "2+2 is 4."})
        attrs[f"{block}.image.image.url"] = "https://example.com/image.png"
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_indexed_and_semantic_choices(self) -> None:
        for prefix in ("gen_ai.completion", "llm.output_messages"):
            attrs = {prefix: [{"content": x, "finish_reason": "stop"} for x in ("a", "b")]}
            self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "assistant", "content": "a"}])
        attrs = {"gen_ai.input.messages": "q", "gen_ai.output.messages": "a", "gen_ai.completion.0.tool_calls.0.name": "f"}
        self.assertEqual([m["content"] for m in normalize_traces([{"attributes": attrs}])[0]["messages"]], ["q", "a"])

    def test_otel_metadata_does_not_hide_a_captured_reply(self) -> None:
        for key in ("tool_calls.count", "tool_calls.0", "contents.count", "contents.0"):
            attrs = {
                "gen_ai.input.messages": "q", "gen_ai.output.messages": "a",
                "gen_ai.prompt.0.content": "prompt", f"gen_ai.completion.0.{key}": None,
            }
            with self.subTest(key=key):
                self.assertEqual([m["content"] for m in normalize_traces([{"attributes": attrs}])[0]["messages"]], ["q", "a"])

    def test_otel_missing_arguments_need_a_schema_permitting_empty_input(self) -> None:
        attrs = {"gen_ai.completion.0.tool_calls.0.name": "get_weather"}
        row = {"attributes": attrs}
        for schema in (None, {"type": "object", "required": ["city"]}, {"type": "object", "minProperties": 1}):
            if schema:
                attrs["gen_ai.tool.definitions"] = [{"name": "get_weather", "parameters": schema}]
            with self.subTest(schema=schema):
                self.assertEqual(normalize_traces_with_stats([row]), ([], {"otel:incomplete": 1}))
        attrs["gen_ai.tool.definitions"] = [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}]
        calls = normalize_traces([row])[0]["messages"][0]["tool_calls"]
        self.assertEqual(calls[0]["function"]["arguments"], {})
        del attrs["gen_ai.tool.definitions"]
        attrs["gen_ai.completion.0.tool_calls.0.arguments"] = "{}"
        self.assertTrue(normalize_traces([row]))

    def test_otel_incomplete_message_envelopes(self) -> None:
        for value in ('[{"role":"assistant","parts":[{"type":"text"', [{"type": "function_call", "name": "lookup"}], {"type": "function_call_output"}):
            attrs = {"gen_ai.input.messages": "q", "gen_ai.output.messages": value}
            self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        attrs = {"gen_ai.completion": [{"role": "thinking", "content": "work"}, {"role": "assistant", "content": "answer"}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "assistant", "content": "answer", "reasoning_content": "work"}])

    def test_otel_gap_in_indexed_history(self) -> None:
        attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.prompt.2.role": "tool", "gen_ai.prompt.2.content": "rain", "gen_ai.completion.0.content": "a"}
        for fragment in ({}, {"gen_ai.prompt.1.tool_call_id": "t"}):
            with self.subTest(fragment=fragment):
                self.assertEqual(normalize_traces_with_stats([{"attributes": {**attrs, **fragment}}]), ([], {"otel:incomplete": 1}))

    def test_otel_ambiguous_same_source_ids(self) -> None:
        call = {"id": "search", "name": "search", "arguments": {"q": "a"}}
        for query in ("a", "b"):
            calls = [call, {**call, "arguments": {"q": query}}]
            row = {"attributes": {"gen_ai.completion": [{"tool_calls": calls}]}}
            self.assertEqual(normalize_traces_with_stats([row]), ([], {"otel:incomplete": 1}))

    def test_otel_repeated_indexed_call_id(self) -> None:
        reply = {
            "content": json.dumps([{"type": "tool_use", "id": "t", "name": "", "input": {"x": 1}}]),
            "tool_calls": [{"id": "t"}, {"id": "t", "name": "lookup", "arguments": {"x": 1}}],
        }
        row = {"attributes": {"gen_ai.completion": [reply]}}
        calls = normalize_traces([row])[0]["messages"][0]["tool_calls"]
        self.assertEqual([c["function"] for c in calls], [{"name": "lookup", "arguments": {"x": 1}}])
        reply["tool_calls"].append({"id": "t", "name": "different"})
        self.assertEqual(normalize_traces_with_stats([row]), ([], {"otel:incomplete": 1}))

    def test_otel_indexed_call_ids(self) -> None:
        calls = [{"id": str(i), "name": "lookup", "arguments": {} if i else None} for i in range(50)]
        reply = {"tool_calls": calls + [{"id": "0", "arguments": {"x": 1}}]}
        row = {"attributes": {"gen_ai.completion": [reply]}}
        parsed = normalize_traces([row])[0]["messages"][0]["tool_calls"]
        self.assertEqual([c["id"] for c in parsed], [c["id"] for c in calls])
        self.assertEqual(parsed[0]["function"]["arguments"], {"x": 1})
        reply["tool_calls"].append({"id": [], "name": "lookup"})
        self.assertEqual(normalize_traces_with_stats([row]), ([], {"otel:incomplete": 1}))

    def test_openinference_first_captured_choice_and_split_text(self) -> None:
        blocks = [{"message_content": {"type": "text", "text": t}} for t in ("Hello ", "world")]
        msg = {"content": "Hello world", "contents": blocks, "finish_reason": "stop"}
        for choices in ([msg], [{"finish_reason": "stop"}, msg]):
            attrs = {"llm.output_messages": [{"message": choice} for choice in choices]}
            self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "assistant", "content": "Hello world"}])

    def test_openllmetry_split_tool_completion(self) -> None:
        reply = {"role": "assistant", "finish_reason": "tool_use"}
        attrs = {"gen_ai.completion": [
            {**reply, "content": "Let me check"},
            {**reply, "tool_calls": [{"name": "lookup", "arguments": {}}]},
        ]}
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["content"], "Let me check")
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["name"], "lookup")

    def test_otel_incomplete_streamed_reply_is_not_a_training_target(self) -> None:
        for reason in ("tool_use", "end_turn", "max_tokens", "stop_sequence", "pause_turn"):
            text = {"role": "assistant", "content": "Let me check", "finish_reason": reason}
            missing = {"role": "assistant", "finish_reason": reason}
            for fragments in ([text, missing], [missing, text], [text, {**missing, "content": None}]):
                with self.subTest(fragments=fragments):
                    attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.completion": fragments}
                    self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        for reason in ("tool_use", "tool_calls"):
            attrs = {"gen_ai.completion.0.content": "Let me check", "gen_ai.completion.0.finish_reason": reason}
            self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_missing_tool_response_is_not_an_empty_result(self) -> None:
        call = {"type": "tool_call", "name": "lookup", "arguments": {}, "id": "c1"}
        response = {"type": "tool_call_response", "id": "c1"}
        prompt = [{"role": "user", "content": "q"}, {"role": "assistant", "parts": [call]}, {"role": "tool", "parts": [response]}]
        attrs = {"gen_ai.input.messages": prompt, "gen_ai.output.messages": "It is sunny"}
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        for key in ("response", "result"):
            prompt[-1] = {"role": "tool", "parts": [{**response, key: ""}]}
            self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][2]["content"], "")
        for msg in ({"role": "tool", "content": []}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": []}]}):
            prompt[-1] = msg
            self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][2]["content"], "")

    def test_otel_named_calls_with_blank_arguments_and_reused_ids(self) -> None:
        full = {"id": "c1", "name": "get_time", "arguments": {"tz": "UTC"}}
        for blank in ("", None, "  "):
            partial = {**full, "arguments": blank}
            for calls in ([partial, full], [full, partial]):
                with self.subTest(calls=calls):
                    attrs = {"gen_ai.completion": [{"tool_calls": calls}]}
                    self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
            block = {"type": "tool_use", "id": "c1", "name": "get_time", "input": full["arguments"]}
            attrs = {"gen_ai.completion": [{"content": json.dumps([block]), "tool_calls": [partial]}]}
            calls = normalize_traces([{"attributes": attrs}])[0]["messages"][0]["tool_calls"]
            self.assertEqual([c["function"]["arguments"] for c in calls], [full["arguments"]])

    def test_otel_parallel_calls_and_truncated_copies(self) -> None:
        blocks = [{"type": "tool_use", "name": "lookup", "id": cid, "input": {}} for cid in ("a", "b")]
        for copies in ([{"name": "lookup"}, {"name": "lookup"}], [{"arguments": '{"x":'}]):
            with self.subTest(copies=copies):
                attrs = {"gen_ai.completion": [{"content": json.dumps(blocks), "tool_calls": copies}]}
                calls = normalize_traces([{"attributes": attrs}])[0]["messages"][0]["tool_calls"]
                self.assertEqual([c["id"] for c in calls], ["a", "b"])

    def test_otel_fallback_between_exporters(self) -> None:
        attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.input.messages": [{"parts": [{"type": "server_tool_call"}]}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "q"}])
        attrs["gen_ai.completion.0.tool_calls.0.arguments"] = "{"
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        attrs.update({"llm.input_messages.0.message.content": "question", "llm.output_messages.0.message.content": "answer"})
        self.assertEqual([m["content"] for m in normalize_traces([{"attributes": attrs}])[0]["messages"]], ["question", "answer"])

    def test_otel_structured_results_and_spaced_blocks(self) -> None:
        files = [{"type": "file", "name": "a.py"}, {"type": "directory", "name": "src"}, {"type": "document", "title": "doc"}]
        prompt = {"role": "tool", "parts": [{"type": "tool_call_response", "id": "t", "response": files}]}
        result = normalize_traces([{"attributes": {"gen_ai.input.messages": [prompt]}}])[0]["messages"][0]
        self.assertEqual(json.loads(result["content"]), files)
        blocks = [{"message_content": {"type": "text", "text": t}} for t in ("Hello", "world")]
        msg = {"content": "Hello world", "contents": blocks}
        attrs = {"llm.output_messages": [{"message": msg}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], "Hello world")

    def test_otel_missing_or_ambiguous_call_arguments(self) -> None:
        call = {"type": "tool_use", "id": "t", "name": "lookup"}
        attrs = {
            "gen_ai.completion.0.content": json.dumps([call]),
            "gen_ai.completion.0.tool_calls.0.name": "lookup",
            "gen_ai.completion.0.tool_calls.0.id": "t",
            "gen_ai.completion.0.tool_calls.0.arguments": '{"city":"Paris"}',
        }
        calls = normalize_traces([{"attributes": attrs}])[0]["messages"][0]["tool_calls"]
        self.assertEqual([c["function"]["arguments"] for c in calls], ['{"city":"Paris"}'])
        del call["id"]
        attrs["gen_ai.completion.0.content"] = json.dumps([{**call, "input": {"city": city}} for city in ("Rome", "Paris")])
        attrs["gen_ai.completion.0.tool_calls.0.arguments"] = '{"city":'
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otlp_undecodable_prompt_cannot_train_an_answer(self) -> None:
        reply = {"key": "gen_ai.completion.0.content", "value": {"stringValue": "answer"}}
        good = {"attributes": [{"key": "gen_ai.prompt.0.content", "value": {"stringValue": "question"}}, reply]}
        for value in ({"bytesValue": "cQ=="}, {}, {"intValue": "bad"}):
            with self.subTest(value=value):
                bad = {"attributes": [{"key": "gen_ai.prompt.0.content", "value": value}, reply]}
                self.assertEqual(normalize_traces_with_stats([bad, good]), (normalize_traces([good]), {"otel:incomplete": 1}))

    def test_otel_null_fragment_does_not_promote_partial_replies(self) -> None:
        text = {"content": "Let me check"}
        for fragments in (
            [{"content": None, "finish_reason": "tool_calls"}],
            [{"finish_reason": "tool_calls"}],
            [{"content": None, "finish_reason": "stop"}, {"content": "other answer", "finish_reason": "stop"}],
            [{"content": None, "finish_reason": "tool_use"}, text],
            [text, {"finish_reason": "tool_use"}],
            [{"role": "tool", "content": None}, text],
        ):
            with self.subTest(fragments=fragments):
                attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.completion": fragments}
                self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

        # A null text field is valid when the call itself was captured.
        call = {"name": "lookup", "arguments": {}}
        attrs = {"gen_ai.completion": [{"content": None, "finish_reason": "tool_calls", "tool_calls": [call]}]}
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(messages[0]["tool_calls"][0]["function"], call)
        choices = [{"content": "first", "finish_reason": "stop"}, {"content": None, "finish_reason": "stop"}]
        self.assertEqual(normalize_traces([{"attributes": {"gen_ai.completion": choices}}])[0]["messages"][0]["content"], "first")

    def test_otlp_null_role_and_container(self) -> None:
        attrs = [
            {"key": "gen_ai.prompt.0.role", "value": {}},
            {"key": "gen_ai.prompt.0.content", "value": {"stringValue": "hi"}},
            {"key": "other", "value": {"kvlistValue": None}},
        ]
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "hi"}])

    def test_otel_undecoded_content_lists(self) -> None:
        prompt = [{"role": "user", "content": [{"type": "text", "content": "hello"}]}]
        attrs = {"gen_ai.prompt": prompt, "gen_ai.completion": [{"role": "assistant", "content": []}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "hello"}])

    def test_otel_missing_final_reply_does_not_promote_an_earlier_answer(self) -> None:
        attrs = {
            "gen_ai.prompt.0.content": "q",
            "gen_ai.prompt.1.role": "assistant",
            "gen_ai.prompt.1.content": "earlier",
            "gen_ai.prompt.2.content": "go on",
            "gen_ai.completion.0.role": "assistant",
        }
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(messages[1], {"role": "assistant", "content": "earlier"})
        self.assertEqual(messages[-1], {"role": "assistant", "content": "", "train": False})

    def test_otel_metadata_only_final_reply_masks_prior_targets(self) -> None:
        from grad_trainer.templates import render_chat

        history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "earlier"}, {"role": "user", "content": "again"}]
        for field in ("tool_calls.count", "contents.count", "finish_reason", "role"):
            attrs = {"gen_ai.prompt": history, f"gen_ai.completion.0.{field}": "assistant" if field == "role" else "0"}
            with self.subTest(field=field):
                messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
                self.assertEqual(render_chat(messages).trained_text, "")
                self.assertEqual(messages[-1], {"role": "assistant", "content": "", "train": False})
                attrs.update({"gen_ai.input.messages": history, "gen_ai.output.messages": "captured"})
                messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
                self.assertIn("captured", render_chat(messages).trained_text)
                self.assertNotIn("earlier", render_chat(messages).trained_text)

        # A placeholder with no input history cannot supersede a usable prompt either.
        attrs = {"gen_ai.completion.0.tool_calls.count": 0, "llm.input_messages.0.message.content": "prompt"}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "prompt"}])

        # The final reply marker and the history may come from different exporters.
        for prompt, marker in (
            ("llm.input_messages", "gen_ai.completion.0.tool_calls.count"),
            ("gen_ai.prompt", "llm.output_messages.0.message.finish_reason"),
            ("gen_ai.input.messages", "gen_ai.completion.0.contents.count"),
        ):
            with self.subTest(prompt=prompt):
                attrs = {prompt: history, marker: 0}
                messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
                self.assertEqual(messages[:-1], history)
                self.assertEqual(render_chat(messages).trained_text, "")
                self.assertFalse(messages[-1]["train"])

    def test_otel_recover_truncated_call_and_sparse_choices(self) -> None:
        call = {"id": "t", "name": "lookup", "arguments": '{"a":1}'}
        cut = {**call, "arguments": '{"a":'}
        for copies in ([cut, call], [call, cut]):
            with self.subTest(copies=copies):
                attrs = {"gen_ai.completion": [{"tool_calls": copies}]}
                calls = normalize_traces([{"attributes": attrs}])[0]["messages"][0]["tool_calls"]
                self.assertEqual([c["function"]["arguments"] for c in calls], ['{"a":1}'])
        for prefix in ("gen_ai.completion", "llm.output_messages"):
            with self.subTest(prefix=prefix):
                prompt = "gen_ai.prompt" if prefix == "gen_ai.completion" else "llm.input_messages"
                attrs = {f"{prompt}.0.content": "q", f"{prefix}.1.content": "answer", f"{prefix}.1.finish_reason": "stop"}
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][-1]["content"], "answer")
        split = {"gen_ai.completion.1.content": "fragment", "gen_ai.completion.1.finish_reason": "tool_use"}
        self.assertEqual(normalize_traces_with_stats([{"attributes": split}]), ([], {"otel:incomplete": 1}))

    def test_otel_input_only_history_has_no_default_target(self) -> None:
        from grad_trainer.templates import render_chat

        history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "earlier"}, {"role": "user", "content": "again"}]
        for key in ("gen_ai.prompt", "llm.input_messages", "gen_ai.input.messages"):
            with self.subTest(key=key):
                messages = normalize_traces([{"attributes": {key: history}}])[0]["messages"]
                self.assertEqual(render_chat(messages).trained_text, "")
                self.assertEqual(messages[:-1], history)

    def test_otel_combine_complementary_exporters(self) -> None:
        for attrs in (
            {"gen_ai.completion.0.content": "a", "gen_ai.input.messages": "q"},
            {"gen_ai.prompt.0.content": "q", "gen_ai.output.messages": "a"},
            {"llm.input_messages.0.message.content": "q", "gen_ai.completion.0.content": "a"},
        ):
            with self.subTest(attrs=attrs):
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])

    def test_otel_join_keeps_tool_results_before_the_answer(self) -> None:
        from grad_trainer.templates import render_chat

        call = {"id": "t", "name": "lookup", "arguments": {}}
        result = {"role": "tool", "tool_call_id": "t", "content": "rain"}
        attrs = {
            "gen_ai.prompt": [{"role": "user", "content": "weather?"}, {"role": "assistant", "tool_calls": [call]}],
            "gen_ai.completion": [result],
            "gen_ai.output.messages": "Take an umbrella.",
        }
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(messages[2], result)
        self.assertIn("Take an umbrella.", render_chat(messages).trained_text)
        answer = {"role": "assistant", "content": "Take an umbrella."}
        attrs["gen_ai.output.messages"] = [result, answer]
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], messages)
        attrs["gen_ai.output.messages"] = [{**result, "content": "sunny"}, answer]
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        del attrs["gen_ai.output.messages"]
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(messages[2], result)
        self.assertEqual(render_chat(messages).trained_text, "")

    def test_otel_output_only_with_bad_duplicate(self) -> None:
        attrs = {"llm.output_messages.0.message.content": "ok", "gen_ai.output.messages": '[{"role":'}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "assistant", "content": "ok"}])
        attrs["gen_ai.input.messages"] = '[{"role":'
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_literal_braces_and_mixed_tool_text(self) -> None:
        tool = {"role": "tool", "content": ["header", {"type": "text", "text": "body"}]}
        for answer in ("{{ user.name }}", "{example}", "{'name': 'x', 'n': 1}", "[{foo: 1}]"):
            with self.subTest(answer=answer):
                attrs = {"gen_ai.input.messages": [tool], "gen_ai.output.messages": answer}
                self.assertEqual([m["content"] for m in normalize_traces([{"attributes": attrs}])[0]["messages"]], ["header\nbody", answer])

    def test_otel_escaped_call_prefix_and_duplicate_tool_source(self) -> None:
        call = {"id": "t", "name": "lookup", "arguments": {"city": "São Paulo"}}
        cut = {**call, "arguments": r'{"city": "S\u00'}
        definition = {"name": "lookup", "parameters": {"type": "object"}}
        attrs = {"gen_ai.completion": [{"tool_calls": [call, cut]}]}
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["arguments"], call["arguments"])
        attrs.update({"gen_ai.tool.definitions": [definition, "{"], "llm.tools.0.tool.json_schema": json.dumps(definition)})
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["tools"][0]["function"], definition)

    def test_otel_streamed_text_blocks(self) -> None:
        for reason in ("end_turn", "max_tokens", "stop_sequence", "pause_turn"):
            attrs = {"gen_ai.completion": [{"role": "assistant", "content": t, "finish_reason": reason} for t in ("Here is", " the answer [1]")]}
            with self.subTest(reason=reason):
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "assistant", "content": "Here is the answer [1]"}])

    def test_otel_structured_tool_message_and_cut_off_envelopes(self) -> None:
        files = [{"type": "file", "name": "a.py"}, {"type": "directory", "name": "src"}]
        attrs = {"gen_ai.input.messages": [{"role": "tool", "content": files, "tool_call_id": "t"}], "gen_ai.output.messages": "ok"}
        messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
        self.assertEqual(json.loads(messages[0]["content"]), files)
        self.assertEqual(messages[0]["tool_call_id"], "t")
        for key in ("content", "type", "tool_calls", "id", "name", "other"):
            with self.subTest(key=key):
                attrs["gen_ai.output.messages"] = '[{"' + key + '":"cut off'
                self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_zero_id_and_split_conflict(self) -> None:
        attrs = {
            "gen_ai.completion.0.content": json.dumps([{"type": "tool_use", "name": "lookup", "id": 0, "input": None}]),
            "gen_ai.completion.0.tool_calls.0.id": 0,
            "gen_ai.completion.0.tool_calls.0.arguments": {"q": "abc"},
        }
        calls = normalize_traces([{"attributes": attrs}])[0]["messages"][0]["tool_calls"]
        self.assertEqual(calls, [{"type": "function", "id": "0", "function": {"name": "lookup", "arguments": {"q": "abc"}}}])
        attrs["gen_ai.completion.0.finish_reason"] = "tool_use"
        attrs["gen_ai.completion.1.finish_reason"] = "tool_use"
        attrs["gen_ai.completion.1.tool_calls.0.id"] = 0
        attrs["gen_ai.completion.1.tool_calls.0.name"] = "other"
        attrs["gen_ai.completion.1.tool_calls.0.arguments"] = {}
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_openinference_repeated_text(self) -> None:
        blocks = [{"message_content": {"type": "text", "text": t}} for t in ("OK", "OK", "Continue.")]
        msg = {"content": "OK\nContinue.", "contents": blocks}
        attrs = {"llm.output_messages": [{"message": msg}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], "OK\nOK\nContinue.")

    def test_otlp_single_message_object(self) -> None:
        turns = {"gen_ai.input.messages": {"role": "user", "content": "q"}, "gen_ai.output.messages": {"role": "assistant", "content": "a"}}
        attrs = [{"key": k, "value": _otlp(v)} for k, v in turns.items()]
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], list(turns.values()))

    def test_otel_tool_definitions(self) -> None:
        schema = {"type": "object", "properties": {}}

        def tools(attributes: object) -> object:
            chat = {"gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": "q"}
            return normalize_traces([{"attributes": {**chat, **attributes}}])[0].get("tools")  # type: ignore[dict-item]

        def function(**fields: object) -> list:
            return [{"type": "function", "function": {"name": "f", **fields}}]

        cases = (
            ({"name": "f", "parameters": f"\n {json.dumps(schema)}"}, function(parameters=schema)),
            ({"type": "function", "function": {"name": "f", "parameters": json.dumps(schema), "strict": True}}, function(parameters=schema, strict=True)),
            ({"type": "function", "function": {"name": "f", "response": {"type": "string"}}}, function(response={"type": "string"})),
            ({"type": "function", "function": {"name": "f", "response": '{"type": "string"}'}}, function(response={"type": "string"})),
            ({"type": "function", "name": "f", "parameters": schema, "strict": True}, function(parameters=schema, strict=True)),
            ({"name": "f", "parameters": None, "input_schema": schema}, function(parameters=schema)),
            ({"type": "custom", "name": "f", "input_schema": schema}, function(parameters=schema)),  # Anthropic
            ({"type": "custom", "name": "f", "format": {"type": "text"}}, None),  # OpenAI free-form input
        )
        for definition, expected in cases:
            with self.subTest(definition=definition):
                self.assertEqual(tools({"gen_ai.tool.definitions": [definition]}), expected)
        # An OpenInference tool with no schema, or one that was cut off, doesn't hide OpenLLMetry's definitions.
        openllmetry = {"llm.request.functions.0.name": "f", "llm.request.functions.0.input_schema": json.dumps(schema)}
        for tool in ({"llm.tools.0.tool.name": "f"}, {"llm.tools.0.tool.json_schema": '{"type": "function", "fu'}):
            self.assertEqual(tools({**tool, **openllmetry}), function(parameters=schema))

    def test_otel_truncated_tool_definitions(self) -> None:
        for fragment in (
            {"llm.request.functions.0.name": "f", "llm.request.functions.0.parameters": '{"type":"object","prop'},
            {"llm.tools.0.tool.json_schema": '{"type":"function","fu'},
            {"gen_ai.tool.definitions": [{"name": "f", "parameters": '{"type": "obj'}]},
            {"gen_ai.tool.definitions": '[{"name":"f","parameters":'},
        ):
            attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.completion.0.content": "hello", **fragment}
            with self.subTest(fragment=fragment):
                record = normalize_traces([{"attributes": attrs}])[0]
                self.assertEqual(record["messages"][-1]["content"], "hello")
                self.assertNotIn("tools", record)
            with self.subTest(fragment=fragment, used=True):
                attrs.update({"gen_ai.completion.0.tool_calls.0.name": "f", "gen_ai.completion.0.tool_calls.0.arguments": "{}"})
                self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_anonymous_call_needs_matching_arguments(self) -> None:
        attrs = {
            "gen_ai.completion.0.content": json.dumps([{"type": "tool_use", "name": "f", "id": "t", "input": {"a": 1}}]),
            "gen_ai.completion.0.tool_calls.0.arguments": '{"z":9}',
        }
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        attrs["gen_ai.completion.0.tool_calls.0.arguments"] = '{"a":1}'
        calls = normalize_traces([{"attributes": attrs}])[0]["messages"][0]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["t"])

    def test_otel_distinct_text_fragments(self) -> None:
        for texts in (["The result is 42.", "42"], ["42"]):
            blocks = [{"message_content": {"type": "text", "text": t}} for t in texts]
            msg = {"content": "The result is 42.", "contents": blocks}
            attrs = {"llm.output_messages": [{"message": msg}]}
            self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], "The result is 42.\n42")

    def test_openllmetry_responses_text(self) -> None:
        attrs = {"gen_ai.prompt.0.content": '[{"type":"input_text","text":"hi"}]', "gen_ai.completion.0.content": '[{"type":"output_text","text":"bye"}]'}
        self.assertEqual([m["content"] for m in normalize_traces([{"attributes": attrs}])[0]["messages"]], ["hi", "bye"])

    def test_otel_recover_only_missing_tool_schemas(self) -> None:
        lookup = {"name": "lookup", "parameters": {"type": "object"}}
        attrs = {
            "gen_ai.input.messages": "q",
            "gen_ai.output.messages": [{"role": "assistant", "parts": [{"type": "tool_call", "name": "other", "arguments": {}}]}],
            "gen_ai.tool.definitions": [lookup, {"name": "other", "parameters": '{"type":'}],
            "llm.tools.0.tool.json_schema": json.dumps({"name": "other", "parameters": {"type": "object"}}),
        }
        record = normalize_traces([{"attributes": attrs}])[0]
        self.assertEqual([tool["function"]["name"] for tool in record["tools"]], ["lookup", "other"])
        attrs["llm.tools.0.tool.json_schema"] = json.dumps(lookup)
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_recovered_tools_cover_captured_calls(self) -> None:
        lookup = {"name": "lookup", "parameters": {"type": "object"}}
        attrs = {
            "gen_ai.prompt.0.content": "q",
            "gen_ai.completion.0.tool_calls.0.name": "other",
            "gen_ai.completion.0.tool_calls.0.arguments": "{}",
            "gen_ai.tool.definitions": [lookup, '{"name":"other","parameters":'],
            "llm.tools.0.tool.json_schema": json.dumps(lookup),
        }
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        attrs["llm.request.functions.0.name"] = "other"
        attrs["llm.request.functions.0.parameters"] = {"type": "object"}
        record = normalize_traces([{"attributes": attrs}])[0]
        self.assertEqual([tool["function"]["name"] for tool in record["tools"]], ["lookup", "other"])

    def test_otel_complementary_tool_schemas(self) -> None:
        lookup = {"name": "lookup", "parameters": {"type": "object"}}
        other = {**lookup, "name": "other"}
        attrs = {
            "gen_ai.completion": [{"tool_calls": [{"name": name, "arguments": {}} for name in ("lookup", "other")]}],
            "gen_ai.tool.definitions": [lookup, {**other, "parameters": "{"}],
            "llm.tools.0.tool.json_schema": json.dumps({**lookup, "parameters": "{"}),
            "llm.tools.1.tool.json_schema": json.dumps(other),
        }
        tools = normalize_traces([{"attributes": attrs}])[0]["tools"]
        self.assertEqual([t["function"] for t in tools], [lookup, other])

        # A damaged duplicate can be ignored only when we already have that field.
        attrs["gen_ai.tool.definitions"][0] = {"name": "lookup"}
        self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        attrs["llm.request.functions.0.name"] = "lookup"
        attrs["llm.request.functions.0.parameters"] = lookup["parameters"]
        tools = normalize_traces([{"attributes": attrs}])[0]["tools"]
        self.assertEqual([t["function"] for t in tools], [lookup, other])

    def test_otel_join_requires_matching_assistant_calls(self) -> None:
        call = {"name": "lookup", "arguments": {}}
        b = {"role": "tool", "tool_call_id": "b", "content": "rain"}
        c = {"role": "tool", "tool_call_id": "c", "content": "sun"}
        answer = {"role": "assistant", "content": "summary"}
        question = {"role": "user", "content": "q"}
        for history in (
            [question],
            [question, {"role": "assistant", "tool_calls": [{**call, "id": "a"}, call]}],
            [{**question, "tool_calls": [{**call, "id": "b"}, {**call, "id": "c"}]}],
        ):
            with self.subTest(history=history):
                attrs = {"gen_ai.prompt": history, "gen_ai.completion": [b], "gen_ai.output.messages": [c, answer]}
                self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_parallel_tool_results_across_exporters(self) -> None:
        calls = [{"id": cid, "name": "lookup", "arguments": {"q": cid}} for cid in ("a", "b")]
        a = {"role": "tool", "tool_call_id": "a", "content": "rain"}
        b = {"role": "tool", "tool_call_id": "b", "content": "sun"}
        answer = {"role": "assistant", "content": "summary"}
        attrs = {"gen_ai.prompt": [{"role": "assistant", "tool_calls": calls}], "gen_ai.completion": [a]}
        for results in ([{**a, "name": "lookup"}, b], [b], [b, a]):
            with self.subTest(results=results):
                attrs["gen_ai.output.messages"] = [*results, answer]
                messages = normalize_traces([{"attributes": attrs}])[0]["messages"]
                self.assertEqual([m["content"] for m in messages[1:]], ["rain", "sun", "summary"])
        attrs["gen_ai.output.messages"] = [a, b, answer]
        messages = normalize_traces([{"attributes": {**attrs, "gen_ai.completion": [b]}}])[0]["messages"]
        self.assertEqual([m["content"] for m in messages[1:]], ["rain", "sun", "summary"])
        for bad in ([a], [{**a, "content": "snow"}, b], [{**a, "name": "wrong"}, b], [{**b, "tool_call_id": "unknown"}]):
            attrs["gen_ai.output.messages"] = [*bad, answer]
            self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_otel_system_history_takes_precedence_over_cut_off_copy(self) -> None:
        history = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"}]
        attrs = {"gen_ai.input.messages": history, "gen_ai.system_instructions": '[{"type":"text","text":"Be'}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], history)

    def test_otel_json_example_followed_by_prose(self) -> None:
        for field in ("gen_ai.completion.0.content", "gen_ai.output.messages"):
            for text in ('[{"id": 1}] is an array.', '  {"type":"example"} followed by prose', '{"type":"file","name":"a"}\n{"type":"file","name":"b"}'):
                with self.subTest(field=field, text=text):
                    attrs = {"gen_ai.prompt.0.content": "q", field: text}
                    self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][-1]["content"], text)

    def test_otel_conflicting_truncated_arguments(self) -> None:
        full = {"name": "city", "id": "c", "arguments": '{"city":"Berlin"}'}
        cut = {**full, "arguments": '{"city":"Pari'}
        for copies in ([full, cut], [cut, full]):
            attrs = {"gen_ai.completion": [{"tool_calls": copies}]}
            self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))

    def test_openinference_multiline_duplicate(self) -> None:
        blocks = [{"message_content": {"type": "text", "text": t}} for t in ("Title\nAnswer", "More")]
        msg = {"content": "Title\nAnswer", "contents": blocks}
        attrs = {"llm.output_messages": [{"message": msg}]}
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], "Title\nAnswer\nMore")

    def test_otel_truncated_block_json_is_not_training_text(self) -> None:
        for field in ("gen_ai.system_instructions", "gen_ai.prompt.0.content", "gen_ai.completion.0.content"):
            with self.subTest(field=field):
                attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.completion.0.content": "a", field: '  [{"type":"text","text":"cut'}
                self.assertEqual(normalize_traces_with_stats([{"attributes": attrs}]), ([], {"otel:incomplete": 1}))
        for text in ("[draft] notes", "{placeholder}", '{"key": "literal"}'):
            attrs = {"gen_ai.prompt.0.content": text, "gen_ai.completion.0.content": "a"}
            self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0]["content"], text)

    def test_otel_system_instruction_shapes(self) -> None:
        part = {"type": "text", "content": "Be brief."}
        anthropic = json.dumps([{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}])
        for value in ("Be brief.", ["Be brief."], anthropic, part, [part], json.dumps(part), json.dumps([part])):
            with self.subTest(value=value):
                attrs = {"gen_ai.system_instructions": value, "gen_ai.input.messages": "q"}
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0], {"role": "system", "content": "Be brief."})
        for value, expected in (  # a prompt that is itself JSON
            ('{"persona": "x"}', '{"persona": "x"}'),
            ({"persona": "x"}, '{"persona": "x"}'),
            ("[1, 2]", "[1, 2]"),
            ([{"rule": "x"}], '[{"rule": "x"}]'),
            ([{"type": "input_text", "text": "Be brief."}], "Be brief."),  # OpenAI's Responses API
        ):
            with self.subTest(value=value):
                attrs = {"gen_ai.system_instructions": value, "gen_ai.input.messages": "q"}
                self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"][0], {"role": "system", "content": expected})

    def test_otlp_malformed_kvlist_entries_are_skipped(self) -> None:
        values = [None, {"value": {"stringValue": "x"}}, {"key": "role", "value": {"stringValue": "user"}}, {"key": "content", "value": {"stringValue": "q"}}]
        attrs = [{"key": "gen_ai.input.messages", "value": {"arrayValue": {"values": [{"kvlistValue": {"values": values}}]}}}]
        self.assertEqual(normalize_traces([{"attributes": attrs}])[0]["messages"], [{"role": "user", "content": "q"}])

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

    def test_anthropic_tool_results_stay_separate_messages(self) -> None:
        turns = [
            {"role": "user", "content": "Compare Paris and Rome."},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "t2", "name": "population", "input": {"city": "Rome"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "18C"},
                    {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "2.7M"}]},
                    {"type": "text", "text": "Answer in one line."},
                ],
            },
        ]
        expected = [
            {"role": "tool", "content": "18C", "tool_call_id": "t1"},
            {"role": "tool", "content": "2.7M", "tool_call_id": "t2"},
            {"role": "user", "content": "Answer in one line."},
        ]
        answer = {"role": "assistant", "content": "Paris 18C, Rome 2.7M."}
        rows = {
            "native": {"messages": [*turns, answer]},
            "langfuse": {"traceId": "t", "input": {"messages": turns}, "output": answer},
            "gateway": {"request": {"messages": turns}, "response": {"choices": [{"message": answer}]}},
        }
        for source, row in rows.items():
            with self.subTest(source):
                messages = normalize_traces([row])[0]["messages"]
                self.assertEqual(messages[2:-1], expected)
                self.assertEqual([c["id"] for c in messages[1]["tool_calls"]], ["t1", "t2"])
        # A result without content is still an answer to its call.
        empty = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1"}]}
        self.assertEqual(coerce_messages([empty]), [{"role": "tool", "content": "", "tool_call_id": "t1"}])

        # Templates name each result after its call, so an unmatched one renders as "unknown".
        messages = normalize_traces([rows["native"]])[0]["messages"]
        text = "".join(s.text for s in render_chat(messages, template_revision="gemma4@1").segments)
        self.assertIn("response:weather", text)
        self.assertIn("response:population", text)

    def test_anthropic_results_inside_an_assistant_turn_follow_their_call(self) -> None:
        use = {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris"}}
        result = {"type": "tool_result", "tool_use_id": "t1", "content": "18C"}
        text = {"type": "text", "text": "It is 18C."}
        call = {"id": "t1", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}}
        for name, fields in {
            "in content": {"content": [use, result, text]},
            "in tool_calls": {"tool_calls": [call], "content": [result, text]},
            "in both": {"tool_calls": [call], "content": [use, result, text]},
        }.items():
            with self.subTest(name):
                turn = {"role": "assistant", "train": True, "reasoning_content": "Look it up.", **fields}
                messages = coerce_messages([{"role": "user", "content": "Weather?"}, turn])
                self.assertEqual(
                    messages[1:],
                    [
                        {"role": "assistant", "content": "", "tool_calls": [call], "train": True, "reasoning_content": "Look it up."},
                        {"role": "tool", "content": "18C", "tool_call_id": "t1"},
                        {"role": "assistant", "content": "It is 18C.", "train": True},
                    ],
                )
                # The turn's train flag stays off the result: only assistant turns can be trained.
                trained = render_chat(messages).trained_text
                self.assertIn("weather", trained)
                self.assertIn("It is 18C.", trained)
                self.assertNotIn("<tool_response>", trained)

    def test_mirrored_calls_keep_their_positions_and_explicit_arguments(self) -> None:
        def call(cid: str) -> dict:
            return {"id": cid, "type": "function", "function": {"name": cid, "arguments": {"query": cid}}}

        blocks = [
            {"type": "tool_use", "id": "a", "name": "a", "input": {}},
            {"type": "tool_result", "tool_use_id": "a", "content": "first"},
            {"type": "text", "text": "Next."},
            {"type": "tool_use", "id": "b", "name": "b", "input": {}},
            {"type": "tool_result", "tool_use_id": "b", "content": "second"},
        ]
        for calls in ([call("b"), call("a")], [call("b")]):
            with self.subTest(calls=calls):
                turn = {"role": "assistant", "tool_calls": calls, "content": blocks}
                messages = coerce_messages([{"role": "user", "content": "Go."}, turn])
                self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool", "assistant", "tool"])
                self.assertEqual([c["id"] for c in messages[1]["tool_calls"]], ["a"])
                self.assertEqual(messages[3]["tool_calls"], [call("b")])
                self.assertEqual(messages[3]["content"], "Next.")
                text = "".join(s.text for s in render_chat(messages, template_revision="gemma4@1").segments)
                self.assertIn("response:a", text)
                self.assertIn("response:b", text)
                self.assertLess(text.index("first"), text.index("second"))

    def test_partially_mirrored_calls_follow_their_result_group_in_explicit_order(self) -> None:
        def call(cid: str) -> dict:
            return {"id": cid, "type": "function", "function": {"name": cid, "arguments": {}}}

        def use(cid: str) -> dict:
            return {"type": "tool_use", "id": cid, "name": cid, "input": {}}

        def result(cid: str) -> dict:
            return {"type": "tool_result", "tool_use_id": cid, "content": cid.upper()}

        for ids, blocks, expected in (
            ("bc", [use("a"), use("c"), result("b"), result("a"), result("c")], ["bac"]),
            ("bc", [use("a"), use("c"), result("a"), result("b"), result("c")], ["abc"]),
            ("abc", [use("a"), use("b"), result("a"), {"type": "text", "text": ""}, result("b"), result("c")], ["abc"]),
            ("abc", [use("a"), result("a"), use("b"), result("b"), result("c")], ["a", "bc"]),
            ("abc", [use("a"), result("a"), result("b"), result("c")], ["abc"]),
            ("b", [use("a"), use("b"), use("c"), result("a"), result("b"), result("c")], ["abc"]),
            ("abc", [use("c"), result("c"), result("b"), result("a")], ["abc"]),
            ("abc", [result("a"), {"type": "text", "text": "Next."}, result("b"), result("c")], ["a", "bc"]),
        ):
            with self.subTest(blocks=blocks):
                turn = {"role": "assistant", "tool_calls": [call(x) for x in ids], "content": blocks}
                messages = coerce_messages([{"role": "user", "content": "Go."}, turn])
                self.assertEqual(
                    [m["tool_calls"] for m in messages if "tool_calls" in m],
                    [[call(cid) for cid in group] for group in expected],
                )
                text = "".join(s.text for s in render_chat(messages, template_revision="gemma4@1").segments)
                for cid in "abc":
                    self.assertIn(f"response:{cid}", text)

    def test_wrapped_tool_results_retain_explicit_tool_names(self) -> None:
        result = {"type": "tool_result", "content": "sunny"}
        turn = {"role": "tool", "name": "weather", "content": [result]}
        self.assertEqual(coerce_messages([turn]), [{"role": "tool", "name": "weather", "content": "sunny"}])
        self.assertNotIn("name", coerce_messages([{**turn, "role": "assistant"}])[0])

    def test_anthropic_result_data_is_kept_as_json(self) -> None:
        for content, expected in (
            (0, "0"),
            (False, "false"),
            ({"city": "Zürich", "temp": 18}, '{"city": "Zürich", "temp": 18}'),
            ([{"temp": 18}], '[{"temp": 18}]'),
            ([{"type": "file", "name": "README.md"}], '[{"type": "file", "name": "README.md"}]'),
            (["results", {"type": "file", "name": "a"}], '["results", {"type": "file", "name": "a"}]'),
            ([{"type": "text", "text": "caption"}, {"type": "image", "data": "YWJj", "mimeType": "image/png"}], "caption"),
            ([{"type": "image", "data": {"width": 640}}], '[{"type": "image", "data": {"width": 640}}]'),
            ([{"type": "image", "data": "image-id"}], '[{"type": "image", "data": "image-id"}]'),
            ([{"type": "audio", "data": "YWJj", "mimeType": "audio/wav"}], ""),
            (["first", {"type": "text", "text": "second"}], "first\nsecond"),
            ([], ""),
            (None, ""),
        ):
            with self.subTest(content=content):
                turn = {"role": "user", "name": "alice", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}]}
                self.assertEqual(coerce_messages([turn]), [{"role": "tool", "content": expected, "tool_call_id": "t1"}])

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
        self.assertEqual(scores[0]["scores"], {"a": 1.0, "b": 1.0})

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
