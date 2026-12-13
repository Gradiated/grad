"""Import runner: file sources through the connectors, HF sources, batching, per-row errors."""

from __future__ import annotations

import gzip
import json
import os
import sys
from unittest import mock

from helpers import TempDirCase, fake_hf_datasets

from grad_trainer import import_runner
from grad_trainer.errors import SourceUnavailableError


class ImportRunnerTests(TempDirCase):
    def test_binary_score_payloads_are_reported_without_losing_valid_rows(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        for scores in (b"unreadable-score", [b"unreadable-score"]):
            with self.subTest(scores=scores):
                path = self.tmpdir() / "binary-scores.parquet"
                pq.write_table(pa.Table.from_pylist([
                    {"prompt": "bad", "scores": scores},
                    {"prompt": "keep", "scores": None},
                ]), path)
                summary, batches = self.run_import({"kind": "file", "path": str(path)})
                self.assertEqual((summary.skipped, summary.records), (1, 1))
                self.assertIn("binary content", summary.errors[0])
                self.assertNotIn("unreadable-score", summary.errors[0])
                self.assertEqual(batches[0][0]["prompt"], "keep")

        valid = [{"name": "quality", "value": 0.75, "comment": b"unused"}]
        rows = [{"prompt": "q", "ratings": value} for value in (b"", [b"score"], valid, [*valid, b"score"])]
        fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
            os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
        ):
            summary, batches = self.run_import({
                "kind": "hf", "repo": "org/data", "columns": {"prompt": "prompt", "scores": "ratings"},
            })
        self.assertEqual((summary.skipped, summary.records), (3, 1))
        self.assertTrue(all("binary content" in error for error in summary.errors))
        self.assertEqual(batches[0][0]["scores"], {"quality": 0.75})

    def test_only_selected_score_fields_reject_binary_data(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "scores.parquet"
        scores = {"helpfulness": {"avg": 0.75, "comment": b"unused"}, "debug": [b"unused"]}
        pq.write_table(pa.Table.from_pylist([{"prompt": "keep", "scores": scores}]), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(summary.records, 1, summary.errors)
        self.assertEqual(batches[0][0]["scores"], {"helpfulness": 0.75})
        for value in ({"trace": b"unused"}, [b"unused"], (b"unused",)):
            row = {"prompt": "keep", "scores": [{"name": "debug", "value": value}, {"name": "q", "value": 1}]}
            record, error = import_runner.parse_row(row)
            self.assertIsNone(error)
            self.assertEqual(record["scores"], {"q": 1.0})
        for source, row in [("langfuse", {"input": "q"}), ("braintrust", {"input": "q"}),
                            ("gradiated", {"type": "trace", "messages": [{"role": "user", "content": "q"}]})]:
            record, error = import_runner.parse_row({**row, "scores": scores}, source)
            self.assertIsNone(error)
            self.assertEqual(record["scores"], {"helpfulness": 0.75})
            invalid = {**row, "scores": {"helpfulness": {"avg": b"value"}}}
            self.assertEqual(import_runner.parse_row(invalid, source), (None, "binary_content"))
        for bad in [{b"name": 1}, {"score": {"avg": b"value"}}, [{"name": "score", "value": b"value"}],
                    [{"name": b"", "value": 1}], bytearray(b"score"), [memoryview(b"score")]]:
            self.assertEqual(import_runner.parse_row({"prompt": "q", "scores": bad}), (None, "binary_content"))

    def test_nested_otlp_model_bytes_rejected_only_in_selected_candidate(self) -> None:
        def kv(value):
            return {"kvlistValue": {"values": [{"key": "label", "value": value}]}}

        binary = kv({"arrayValue": {"values": [kv({"bytesValue": "YQ=="})]}})
        attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.request.model": binary, "gen_ai.response.model": "fallback"}
        for data in (attrs, list(attrs.items()), [{"key": k, "value": v} for k, v in attrs.items()]):
            self.assertEqual(import_runner.parse_row({"attributes": data}), (None, "binary_model_label"))
        attrs.update({"gen_ai.request.model": "selected", "gen_ai.response.model": binary})
        record, reason = import_runner.parse_row({"attributes": attrs}, decoded_json=True)
        self.assertIsNone(reason)
        self.assertEqual(record["metadata"]["model"], "selected")

    def test_hf_structured_context_does_not_replace_text(self) -> None:
        for media in ({"image": b"unused"}, [b"unused"]):
            rows = [{"instruction": "question", "input": media, "output": "answer", "system": media},
                    {"conversations": [{"from": "human", "value": "question"}], "system": media}]
            fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
            with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ):
                summary, batches = self.run_import({"kind": "hf", "repo": "org/data"})
            self.assertEqual((summary.records, summary.skipped), (2, 0), summary.errors)
            self.assertEqual(batches[0][0]["prompt"], "question")
            self.assertEqual(batches[0][1]["messages"], [{"role": "user", "content": "question"}])

    def test_binary_system_fallback_is_checked_only_when_needed(self) -> None:
        turns = [{"from": "system", "value": "keep"}, {"from": "human", "value": "question"}]
        rows = [{"conversations": chat, "system": b"unused"} for chat in (turns, turns[1:])]
        record, error = import_runner.parse_row(rows[0])
        self.assertIsNone(error)
        self.assertEqual(record["messages"][0], {"role": "system", "content": "keep"})
        self.assertEqual(import_runner.parse_row(rows[1]), (None, "binary_content"))
        for columns in ({}, {"system": "system", "messages": "conversations"}):
            fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
            with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ):
                summary, batches = self.run_import({"kind": "hf", "repo": "org/data", "columns": columns})
            self.assertEqual((summary.records, summary.skipped), (1, 1))
            self.assertEqual(batches[0][0]["messages"], record["messages"])

    def test_arrow_span_ids_are_hex_and_model_validation_precedes_flattening(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "spans.parquet"
        trace = bytes(range(16))
        span = bytes(range(8))
        attrs = pa.array([[("gen_ai.prompt.0.content", "q")]], type=pa.map_(pa.string(), pa.string()))
        pq.write_table(pa.table({
            "trace_id": pa.array([trace], type=pa.binary(16)),
            "span_id": pa.array([span], type=pa.binary(8)),
            "attributes": attrs,
        }), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(summary.records, 1, summary.errors)
        self.assertEqual(batches[0][0]["session_id"], trace.hex())
        self.assertEqual(batches[0][0]["id"], span.hex())
        for field in ("spanId", "traceId"):
            self.assertEqual(import_runner.parse_row({
                field: [b"bad"], "attributes": {"gen_ai.prompt.0.content": "q"},
            }), (None, "binary_content"))

        row = {"attributes": [("gen_ai.prompt.0", {"content": "q"}),
                              ("gen_ai.request.model", {"data": b"private"})]}
        self.assertEqual(import_runner.parse_row(row), (None, "binary_model_label"))

    def test_arrow_bytes_value_stays_at_the_selected_attribute(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "bytes.parquet"
        value = pa.struct([("stringValue", pa.string()), ("bytesValue", pa.binary())])
        attrs = pa.array([[
            ("gen_ai.prompt.0.role", {"stringValue": "user"}),
            ("gen_ai.prompt.0.content", {"bytesValue": b"private"}),
        ]], type=pa.map_(pa.string(), value))
        pq.write_table(pa.table({"attributes": attrs}), path)
        row, = pq.read_table(path).to_pylist()
        self.assertEqual(import_runner.parse_row(row, "otel"), (None, "binary_content"))
        for field, reason in [("gen_ai.prompt.0.content", "binary_content"),
                              ("gen_ai.request.model", "binary_model_label")]:
            attrs = {"gen_ai.prompt.0.content": "q", field: {"bytesValue": "YQ=="}}
            self.assertEqual(import_runner.parse_row({"attributes": attrs}, "otel", decoded_json=True),
                             (None, reason))

    def test_otel_parquet_binary_ids_preserve_ascii_hex_and_opaque_bytes(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "binary-ids.parquet"
        trace = b"0af7651916cd43dd8448eb211c80319c"
        span = b"b7ad6b7169203331"
        attrs = {"gen_ai.prompt.0.content": "q"}
        pairs = [(trace, span), (b"\x00\xff", b"raw"), (b"a" * 16, b"b" * 8), (b"x" * 32, b"z" * 16)]
        pq.write_table(pa.Table.from_pylist([
            {"trace_id": t, "span_id": s, "attributes": attrs} for t, s in pairs
        ]), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual((summary.records, summary.skipped), (4, 0), summary.errors)
        expected = [(trace.decode(), span.decode()), *((t.hex(), s.hex()) for t, s in pairs[1:])]
        self.assertEqual([(r["session_id"], r["id"]) for batch in batches for r in batch], expected)
        row = {"traceId": memoryview(trace), "spanId": bytearray(span), "attributes": attrs}
        record, error = import_runner.parse_row(row, "otel")
        self.assertIsNone(error)
        self.assertEqual((record["session_id"], record["id"]), expected[0])

    def test_otel_text_ids_keep_case_and_binary_ids_use_hex(self) -> None:
        span = "aBcDeF0123456789"
        trace = span * 2
        attrs = {"gen_ai.prompt.0.content": "q"}
        for encode in (bytes.fromhex, str.encode, str):
            with self.subTest(encode=encode):
                row = {"traceId": encode(trace), "spanId": encode(span), "attributes": attrs}
                record, error = import_runner.parse_row(row)
                self.assertIsNone(error)
                expected = (trace, span) if encode is str else (trace.lower(), span.lower())
                self.assertEqual((record["session_id"], record["id"]), expected)

        row = {"traceId": "ABCD", "spanId": "Z" * 16, "attributes": attrs}
        record, error = import_runner.parse_row(row)
        self.assertIsNone(error)
        self.assertEqual((record["session_id"], record["id"]), ("ABCD", "Z" * 16))
        attrs["session.id"] = trace
        self.assertEqual(import_runner.parse_row(row)[0]["session_id"], trace)

    def test_otel_binary_int_values_are_never_cast_to_prompt_text(self) -> None:
        for data in (b"123", b"private"):
            value = {"intValue": data}
            for attrs in ([("gen_ai.prompt.0.content", value)],
                          [{"key": "gen_ai.prompt.0.content", "value": value}]):
                with self.subTest(data=data, attrs=attrs):
                    self.assertEqual(import_runner.parse_row({"attributes": attrs}), (None, "binary_content"))
            attrs = [("gen_ai.prompt.0.content", {"intValue": "123"}), ("unrelated", value)]
            record, error = import_runner.parse_row({"attributes": attrs})
            self.assertIsNone(error)
            self.assertEqual(record["messages"][0]["content"], "123")

    def test_otel_keeps_structured_message_values_under_dotted_keys(self) -> None:
        for key, value, expected in (
            ("gen_ai.input.messages", {"messages": [{"role": "user", "content": "question"}]}, "question"),
            ("gen_ai.prompt.0.content", {"text": "question"}, '{"text":"question"}'),
            ("llm.input_messages.0.message.content", {"text": "question"}, '{"text":"question"}'),
        ):
            for attrs in ({key: value}, [(key, value)], [{"key": key, "value": value}]):
                with self.subTest(key=key, attrs=attrs):
                    record, error = import_runner.parse_row({"attributes": attrs})
                    self.assertIsNone(error)
                    self.assertEqual(record["messages"], [{"role": "user", "content": expected}])

    def test_otel_ignores_unused_any_values_during_detection_and_mapping(self) -> None:
        fields = {"vendor": {"intValue": "label"}, "gen_ai.prompt.0.content": {"stringValue": "keep"},
                  "gen_ai.input.messages": {"intValue": "unused"}, "session.id": {"stringValue": "s"},
                  "gen_ai.conversation.id": {"intValue": "unused"}}
        for attrs in (fields, list(fields.items()), [{"key": k, "value": v} for k, v in fields.items()]):
            for source in ("auto", "otel"):
                record, error = import_runner.parse_row({"attributes": attrs}, source)
                self.assertIsNone(error)
                self.assertEqual(record["messages"], [{"role": "user", "content": "keep"}])
                self.assertEqual(record["session_id"], "s")

    def test_otel_openinference_array_keeps_selected_any_values(self) -> None:
        message = {"message": {"content": {"stringValue": "keep"}, "vendor": {"intValue": "label"}}}
        attrs = {"llm.input_messages": {"arrayValue": {"values": [message]}}}
        record, error = import_runner.parse_row({"attributes": attrs})
        self.assertIsNone(error)
        self.assertEqual(record["messages"], [{"role": "user", "content": "keep"}])

    def test_otel_kvlist_messages_and_invalid_integer_fallback(self) -> None:
        pairs = [{"key": "message.role", "value": {"stringValue": "assistant"}},
                 {"key": "message.content", "value": {"stringValue": "keep"}}]
        messages = {"arrayValue": {"values": [{"kvlistValue": {"values": pairs}}]}}
        fields = {"llm.output_messages": messages, "gen_ai.conversation.id": {"intValue": "invalid-id"}}
        for attrs in (fields, list(fields.items()), [{"key": k, "value": v} for k, v in fields.items()]):
            row = {"traceId": "fallback", "attributes": attrs}
            record, error = import_runner.parse_row(row)
            self.assertIsNone(error)
            self.assertEqual(record["messages"], [{"role": "assistant", "content": "keep"}])
            self.assertEqual(record["session_id"], "fallback")
            pairs[1]["value"] = {"bytesValue": "YQ=="}
            self.assertEqual(import_runner.parse_row(row), (None, "binary_content"))
            pairs[1]["value"] = {"stringValue": "keep"}

    def test_empty_otel_message_fields_do_not_hide_later_messages(self) -> None:
        text = {"stringValue": "keep"}
        pairs = [{"kvlistValue": {"values": [{"key": "message.content", "value": v}]}} for v in ({}, text)]
        for attrs in (
            {"gen_ai.prompt.0.content": {}, "gen_ai.prompt.1.content": text},
            {"gen_ai.prompt.0.role": {}, "gen_ai.prompt.1.content": text},
            {"llm.input_messages": [{"message": {"content": {}}}, {"message": {"content": text}}]},
            {"llm.input_messages": {"arrayValue": {"values": pairs}}},
        ):
            with self.subTest(attrs=attrs):
                record, error = import_runner.parse_row({"attributes": attrs})
                self.assertIsNone(error)
                self.assertEqual(len(record["messages"]), 2)
                self.assertEqual(record["messages"][1], {"role": "user", "content": "keep"})

    def test_otel_empty_any_value_preserves_detection(self) -> None:
        row = {"attributes": [{"key": "gen_ai.x", "value": {}}]}
        self.assertEqual(import_runner.parse_row(row), (None, "otel:no_messages"))

    def test_empty_attribute_groups_do_not_override_native_messages(self) -> None:
        messages = [{"role": "user", "content": "keep"}]
        for attrs in (
            {"llm": {"extra": {}}},
            {"gen_ai": {"request": {"model": {}}}},
            {"llm.extra": {}},
            {"gen_ai": {"input": {"messages": {}}}},
            {"gen_ai.output.messages": {}},
            {"gen_ai": {"input": {"messages": {"0": {}}}}},
            {"gen_ai.output.messages": {"0": {"nested": {}}}},
        ):
            with self.subTest(attrs=attrs):
                row = {"attributes": attrs, "messages": messages}
                self.assertEqual(import_runner.detect_source(row), "grad_trajectories")
                self.assertEqual(import_runner.parse_row(row)[0]["messages"], messages)

    def test_otel_indexed_structured_content_is_decoded_json(self) -> None:
        values = [{"boolValue": False}, {"intValue": "3"}, {"stringValue": "text"}]
        content = {"kvlistValue": {"values": [{"key": "a", "value": {"arrayValue": {"values": values}}}]}}
        key = "llm.output_messages.0.message.content"
        for attrs in ({key: content}, [(key, content)], [{"key": key, "value": content}]):
            record, error = import_runner.parse_row({"attributes": attrs})
            self.assertIsNone(error)
            self.assertEqual(json.loads(record["messages"][0]["content"]), {"a": [False, 3, "text"]})

    def test_otel_nested_binary_prompt_maps_are_not_text(self) -> None:
        binary = {"kvlistValue": {"values": [{"key": "data", "value": {"bytesValue": "YQ=="}}]}}
        prompt = "gen_ai.prompt.0.content"
        for value in (binary, {"arrayValue": {"values": [binary]}}):
            for attrs in ({prompt: value}, [(prompt, value)], [{"key": prompt, "value": value}]):
                self.assertEqual(import_runner.parse_row({"attributes": attrs}, "otel"), (None, "binary_content"))
            attrs = {prompt: "keep", "unused": value}
            record, error = import_runner.parse_row({"attributes": attrs})
            self.assertIsNone(error)
            self.assertEqual(record["messages"][0]["content"], "keep")

    def test_otel_empty_decoded_model_falls_back_in_order(self) -> None:
        attrs = [
            {"key": "gen_ai.prompt.0.content", "value": {"stringValue": "q"}},
            {"key": "gen_ai.request.model", "value": {"stringValue": ""}},
            {"key": "gen_ai.response.model", "value": {"stringValue": "response"}},
            {"key": "llm.model_name", "value": {"stringValue": "fallback"}},
        ]
        record, error = import_runner.parse_row({"attributes": attrs})
        self.assertIsNone(error)
        self.assertEqual(record["metadata"]["model"], "response")
        for structured in ({"arrayValue": {"values": [{"stringValue": "bad"}]}},
                           {"kvlistValue": {"values": [{"key": "k", "value": {"stringValue": "bad"}}]}}):
            attrs[1]["value"] = structured
            self.assertEqual(import_runner.parse_row({"attributes": attrs})[0]["metadata"]["model"], "response")
        attrs[1]["value"] = {"stringValue": ""}
        attrs[2]["value"] = {"stringValue": ""}
        self.assertEqual(import_runner.parse_row({"attributes": attrs})[0]["metadata"]["model"], "fallback")
        attrs[2]["value"] = {"intValue": b"123"}
        self.assertEqual(import_runner.parse_row({"attributes": attrs}), (None, "binary_model_label"))

    def test_parquet_any_value_maps_keep_messages_session_and_fallback_model(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "any-values.parquet"
        dtype = pa.struct([("stringValue", pa.string()), ("intValue", pa.int64())])
        values = [("gen_ai.prompt.0.content", {"stringValue": "question"}),
                  ("session.id", {"stringValue": "conversation"}),
                  ("gen_ai.request.model", {"stringValue": None, "intValue": None}),
                  ("gen_ai.response.model", {"stringValue": "answer-model"})]
        attrs = pa.array([values], type=pa.map_(pa.string(), dtype))
        pq.write_table(pa.table({"attributes": attrs}), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(summary.records, 1, summary.errors)
        record = batches[0][0]
        self.assertEqual(record["messages"][0]["content"], "question")
        self.assertEqual(record["session_id"], "conversation")
        self.assertEqual(record["metadata"]["model"], "answer-model")

        values.append(("unused", {"arrayValue": {"values": None}}))
        for attributes in (dict(values), [{"key": k, "value": v} for k, v in values]):
            decoded, error = import_runner.parse_row({"attributes": attributes})
            self.assertIsNone(error)
            self.assertEqual(decoded, record)

    def test_langfuse_files_validate_only_selected_ids(self) -> None:
        row = {"input": "question", "id": b"unused", "traceId": "trace", "trace_id": b"unused",
               "sessionId": "session", "session_id": b"unused"}
        record, error = import_runner.parse_row(row, "langfuse")
        self.assertIsNone(error)
        self.assertEqual((record["id"], record["session_id"]), ("trace", "session"))
        for value in ({"traceId": None}, {"sessionId": b"selected"}, {"traceId": b"selected"}):
            self.assertEqual(import_runner.parse_row({**row, **value}, "langfuse"), (None, "binary_content"))

    def test_otel_model_precedence_before_decoding(self) -> None:
        for value in ({"intValue": b"123"}, {"intValue": b"private"}, {"intValue": None}):
            fields = {"gen_ai.prompt.0.content": "q", "gen_ai.request.model": "keep", "gen_ai.response.model": value}
            for attrs in (fields, list(fields.items()), [{"key": k, "value": v} for k, v in fields.items()]):
                record, error = import_runner.parse_row({"attributes": attrs})
                self.assertIsNone(error)
                self.assertEqual(record["metadata"]["model"], "keep")
            if value["intValue"] is not None:
                del fields["gen_ai.request.model"]
                self.assertEqual(import_runner.parse_row({"attributes": fields}), (None, "binary_model_label"))

    def test_parquet_numeric_maps_and_langsmith_metadata_fallback(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "data.parquet"
        values = pa.array([[("accuracy", 0.9)]], type=pa.map_(pa.string(), pa.float64()))
        pq.write_table(pa.table({"prompt": ["q"], "scores": values, "metrics": values}), path)
        _, batches = self.run_import({"kind": "file", "path": str(path)})
        for field in ("scores", "metrics"):
            self.assertEqual(batches[0][0][field], {"accuracy": 0.9})

        pq.write_table(pa.table({
            "inputs": ["q", "r"], "metadata": pa.array([[], None], type=pa.map_(pa.string(), pa.string())),
            "extra": [{"metadata": {"thread_id": "keep", "ls_model_name": "model"}}] * 2,
        }), path)
        _, batches = self.run_import({"kind": "file", "path": str(path)}, connector="langsmith")
        empty, missing = batches[0]
        self.assertNotIn("session_id", empty)
        self.assertNotIn("model", empty["metadata"])
        self.assertEqual(missing["session_id"], "keep")
        self.assertEqual(missing["metadata"]["model"], "model")

    def test_empty_langsmith_metadata_overrides_extra(self) -> None:
        for model in ("unused", b"private"):
            row = {"inputs": "q", "metadata": {}, "extra": {"metadata": {"thread_id": "unused", "model": model}}}
            record, reason = import_runner.parse_row(row, "langsmith")
            self.assertIsNone(reason)
            self.assertNotIn("model", record["metadata"])
            self.assertNotIn("session_id", record)

    def test_otel_empty_binary_session_cannot_fall_back(self) -> None:
        for value in ({"bytesValue": ""}, {"kvlistValue": {"values": [{"value": {"bytesValue": "AAE="}}]}}):
            attrs = {"gen_ai.prompt.0.content": "q", "session.id": value, "gen_ai.conversation.id": "other"}
            self.assertEqual(import_runner.parse_row({"attributes": attrs}, "otel"), (None, "binary_content"))

    def test_only_selected_model_labels_reject_binary_values(self) -> None:
        attrs = {"gen_ai.prompt.0.content": "q", "gen_ai.request.model": "keep", "gen_ai.response.model": b"unused"}
        for connector, row in [
            ("otel", {"attributes": attrs}),
            ("langfuse", {"input": "q", "metadata": {"model": "keep"}, "provided_model_name": b"unused"}),
        ]:
            with self.subTest(connector=connector):
                record, reason = import_runner.parse_row(row, connector)
                self.assertIsNone(reason)
                self.assertEqual(record["metadata"]["model"], "keep")

    def test_otel_parts_check_binary_type_before_filtering(self) -> None:
        parts = [{"type": b"text", "content": "answer"}]
        attrs = {"gen_ai.input.messages": [{"content": "q"}], "gen_ai.output.messages": [{"parts": parts}]}
        self.assertEqual(import_runner.parse_row({"attributes": attrs}), (None, "binary_content"))

        parts[:] = [{"type": "image", "content": b"unused"}, {"type": "text", "content": "a"}]
        record, reason = import_runner.parse_row({"attributes": attrs})
        self.assertIsNone(reason)
        self.assertEqual(record["messages"][-1]["content"], "a")

    def test_parquet_preserves_empty_maps_and_detects_otel_attributes(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "data.parquet"
        strings = pa.map_(pa.string(), pa.string())
        metadata = pa.array([[], [("model", "keep")]], type=strings)
        pq.write_table(pa.table({"prompt": ["a", "b"], "metadata": metadata}), path)
        _, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual([r["metadata"] for r in batches[0]], [{}, {"model": "keep"}])
        self.assertEqual(import_runner.parse_row({"prompt": "keep", "metadata": []})[0]["metadata"], [])

        empty = pa.array([[]], type=pa.map_(pa.int64(), pa.string()))
        pq.write_table(pa.table({"prompt": ["a"], "metadata": empty}), path)
        _, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(batches[0][0]["metadata"], {})

        attrs = pa.array([[("gen_ai.prompt.0.content", "q"), ("gen_ai.request.model", "keep")]], type=strings)
        pq.write_table(pa.table({"attributes": attrs}), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(summary.records, 1, summary.errors)
        self.assertEqual(batches[0][0]["metadata"]["model"], "keep")
        binary = {"attributes": [("gen_ai.request.model", b"private"), ("gen_ai.prompt.0.content", "q")]}
        self.assertEqual(import_runner.parse_row(binary), (None, "binary_model_label"))

    def test_otel_null_message_fields_use_defaults(self) -> None:
        missing = {"stringValue": None, "intValue": None}
        attrs = [("gen_ai.prompt.0.role", missing), ("gen_ai.prompt.0.content", {"stringValue": "question"}),
                 ("gen_ai.completion.0.role", {"stringValue": "assistant"}), ("gen_ai.completion.0.content", missing)]
        record, reason = import_runner.parse_row({"attributes": attrs})
        self.assertIsNone(reason)
        self.assertEqual(record["messages"], [{"role": "user", "content": "question"},
                                               {"role": "assistant", "content": ""}])

    def test_decimal_scores_and_metrics_remain_numeric(self) -> None:
        from decimal import Decimal
        from grad_trainer.sources import _coerce_label

        self.assertEqual(_coerce_label(Decimal("1.25")), 1.25)
        self.assertIsNone(_coerce_label(Decimal("NaN")))
        from grad_trainer.parts import record_error

        row = {"prompt": "q", "metrics": {"rate": Decimal("0.95")}, "scores": {"ok": Decimal("1.0")}}
        record, reason = import_runner.parse_row(row)
        self.assertIsNone(reason)
        self.assertEqual(record["metrics"], {"rate": 0.95})
        for invalid in ("NaN", "Infinity", "-Infinity", "1e400"):
            row["metrics"]["invalid"] = Decimal(invalid)
            kept, error = import_runner.parse_row(row)
            self.assertIsNone(error)
            self.assertEqual(kept["metrics"], {"rate": 0.95})
        self.assertEqual(record["scores"], {"ok": 1})
        self.assertIsNone(record_error(record))

    def test_parquet_and_hub_keep_text_next_to_ignored_images_and_preserve_pair_lists(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        blocks = [{"type": "image", "image": {"bytes": b"private"}}, {"type": "text", "text": "Describe"}]
        pairs = [["en", "fr"], ["de", "es"]]
        rows = [{"messages": [{"role": "user", "content": blocks}]}, {"prompt": "keep", "metadata": pairs}]
        path = self.tmpdir() / "data.parquet"
        pq.write_table(pa.Table.from_pylist([dict(prompt=None, metadata=None, **rows[0]), rows[1]]), path)

        for source in [{"kind": "file", "path": str(path)}, {"kind": "hf", "repo": "org/data"}]:
            fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
            with self.subTest(source=source), mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ):
                summary, batches = self.run_import(source)
                self.assertEqual((summary.records, summary.skipped), (2, 0), summary.errors)
                self.assertEqual(batches[0][0]["messages"], [{"role": "user", "content": "Describe"}])
                self.assertEqual(batches[0][1]["metadata"], pairs)
                self.assertNotIn("private", json.dumps(batches))

    def test_pair_lists_are_not_arrow_maps(self) -> None:
        pairs = [["en", "fr"], ["de", "es"], ["en", "nl"]]
        row = {"prompt": "keep", "metadata": pairs}
        self.assertEqual(import_runner.parse_row(row), (row, None))

    def test_preserved_message_parts_must_be_text_or_json(self) -> None:
        for block in [
            b"private",
            {"type": "text", "text": b"private"},
            {"type": "tool_result", "content": [{"text": b"private"}]},
            {"type": "tool_use", "name": b"private"},
            {"type": b"tool_use", "name": "lookup", "input": {}},
            {"type": "tool_result", "content": [{"type": b"text", "text": "value"}]},
            {"type": "tool_use", "input": {"value": b"private"}},
            {"type": "image_url", "image_url": {"url": b"private"}},
            {"type": "input_audio", "input_audio": {"data": b"private"}},
        ]:
            row = {"messages": [{"role": "user", "content": ["keep", block]}]}
            with self.subTest(block=type(block)):
                self.assertEqual(import_runner.parse_row(row), (None, "binary_content"))

        attrs = {"gen_ai.input.messages": [{"role": "user", "content": "q"}], "gen_ai.output.messages": [b"private"]}
        self.assertEqual(import_runner.parse_row({"attributes": attrs}, "otel"), (None, "binary_content"))

    def test_provider_arrow_maps_are_detected_and_json_serializable(self) -> None:
        from datetime import datetime
        from decimal import Decimal

        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "rows.parquet"
        props = pa.array([[("$ai_input", "hello")]], type=pa.map_(pa.string(), pa.string()))
        pq.write_table(pa.table({"properties": props}), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(summary.records, 1, summary.errors)
        self.assertEqual(batches[0][0]["metadata"]["source"], "posthog")

        for value, dtype in [(Decimal("1.20"), pa.decimal128(8, 2)), (datetime(2026, 1, 2), pa.timestamp("us"))]:
            meta = pa.array([[("detail", value)]], type=pa.map_(pa.string(), dtype))
            pq.write_table(pa.table({"input": ["hello"], "metadata": meta}), path)
            summary, batches = self.run_import({"kind": "file", "path": str(path)}, "braintrust")
            self.assertEqual(summary.records, 1, summary.errors)
            expected = "2026-01-02T00:00:00+00:00" if isinstance(value, datetime) else "1.20"
            self.assertEqual(json.loads(json.dumps(batches))[0][0]["metadata"]["detail"], expected)

    def test_timestamp_offsets_on_parquet_and_hub_rows(self) -> None:
        from datetime import datetime, timedelta, timezone

        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "timestamps.parquet"
        stamp = datetime(2026, 1, 2, 12, 0, 0, 123456)
        pq.write_table(pa.table({"prompt": ["q"], "timestamp": [stamp]}), path)
        _, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual(batches[0][0]["timestamp"], "2026-01-02T12:00:00.123456+00:00")

        aware = stamp.replace(tzinfo=timezone(timedelta(hours=-4)))
        rows = [{"prompt": "q", "timestamp": aware, "metadata": {"day": stamp.date(), "time": stamp.time()}}]
        fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
            os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
        ):
            _, batches = self.run_import({"kind": "hf", "repo": "org/data"})
        self.assertEqual(batches[0][0]["timestamp"], "2026-01-02T12:00:00.123456-04:00")
        self.assertEqual(batches[0][0]["metadata"], {"day": "2026-01-02", "time": "12:00:00.123456"})

    def test_arrow_values_outside_metadata_are_json_safe_without_masking_binary_content(self) -> None:
        from datetime import datetime
        from decimal import Decimal

        timestamp = datetime(2026, 1, 2)
        row = {"prompt": "keep", "state": {"at": timestamp}, "expected_output": {"price": Decimal("1.20")}}
        record, reason = import_runner.parse_row(row)

        self.assertIsNone(reason)
        self.assertEqual(json.loads(json.dumps(record))["state"], {"at": "2026-01-02T00:00:00+00:00"})
        self.assertEqual(record["expected_output"], {"price": "1.20"})
        self.assertEqual(import_runner.parse_row({**row, "state": {"raw": b"data"}}), (None, "binary_content"))
        self.assertEqual(import_runner.parse_row({**row, "metadata": [timestamp]}), (None, "invalid_metadata"))
        for key in (timestamp, Decimal("1.20")):
            with self.subTest(key=key):
                keyed = {**row, "state": {key: 1, str(key): 2}}
                self.assertEqual(import_runner.parse_row(keyed), (None, "invalid_record"))

    def test_parquet_provider_metadata_and_unused_columns_are_not_training_content(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        for connector, row in [
            ("langsmith", {"inputs": "q", "outputs": "a", "extra": {"metadata": {"thumb": b"abc"}}}),
            ("posthog", {"properties": {"$ai_input": "q", "thumb": b"abc"}}),
            ("braintrust", {"input": "q", "metadata": {"thumb": b"abc"}}),
            ("gradiated", {"request": {"messages": [{"role": "user", "content": "q"}]}, "metadata": {"thumb": b"abc"}}),
        ]:
            with self.subTest(connector=connector):
                path = self.tmpdir() / "provider.parquet"
                pq.write_table(pa.Table.from_pylist([{**row, "photo": b"ignored"}]), path)
                summary, batches = self.run_import({"kind": "file", "path": str(path)}, connector)
                self.assertEqual((summary.records, summary.skipped), (1, 0), summary.errors)
                self.assertEqual(batches[0][0]["metadata"]["thumb"], "<3 bytes omitted>")
                self.assertEqual(batches[0][0]["messages"][0]["content"], "q")
                json.dumps(batches)

    def test_provider_import_keeps_structured_arrow_messages_and_rejects_binary_labels(self) -> None:
        from datetime import datetime
        from decimal import Decimal

        payload = {"query": "q", "created": datetime(2026, 1, 2, 3, 4), "cost": Decimal("1.230")}
        for connector, key in (("langfuse", "input"), ("langsmith", "inputs")):
            row = {key: payload, "metadata": {"thumb": b"unused"}}
            record, error = import_runner.parse_row(row, connector)
            self.assertIsNone(error)
            self.assertEqual(json.loads(record["messages"][0]["content"]),
                             {"query": "q", "created": "2026-01-02T03:04:00+00:00", "cost": "1.230"})
            self.assertEqual(record["metadata"]["thumb"], "<6 bytes omitted>")
            self.assertEqual(import_runner.parse_row({key: {**payload, "blob": b"bad"}}, connector),
                             (None, "binary_content"))
            for label in ("version", "release", "environment", "user_id", "tags"):
                with self.subTest(connector=connector, label=label):
                    raw = {key: "q", "metadata": {label: [b"bad"] if label == "tags" else b"bad"}}
                    self.assertEqual(import_runner.parse_row(raw, connector), (None, "binary_metadata"))
        row = {"input": "q", "version": "keep", "metadata": {"version": b"unused"}}
        self.assertEqual(import_runner.parse_row(row, "langfuse")[0]["metadata"]["version"], "keep")

    def test_provider_labels_and_selected_binary_fields_keep_their_skip_codes(self) -> None:
        for connector, row in [
            ("langsmith", {"inputs": "q", "extra": {"metadata": {"ls_model_name": b"private"}}}),
            ("posthog", {"properties": {"$ai_input": "q", "$ai_model": b"private"}}),
            ("gradiated", {"request": {"messages": ["q"]}, "model": b"private"}),
            ("braintrust", {"input": "q", "metadata": {"model": b"private"}}),
        ]:
            with self.subTest(connector=connector):
                self.assertEqual(import_runner.parse_row(row, connector), (None, "binary_model_label"))
        for connector, row in [
            ("langsmith", {"inputs": "q", "extra": {"metadata": {"thread_id": b"private"}}}),
            ("posthog", {"properties": {"$ai_input": b"private"}}),
            ("gradiated", {"request": {"messages": ["q"]}, "trace_id": b"private"}),
            ("braintrust", {"input": "q", "root_span_id": b"private"}),
        ]:
            with self.subTest(connector=connector):
                self.assertEqual(import_runner.parse_row(row, connector), (None, "binary_content"))

    def test_only_selected_message_fields_can_reject_text_turns(self) -> None:
        turns = [{"from": "human", "value": "q", "metadata": {"photo": b"ignored"}}]
        for row in [
            {"attributes": {"gen_ai.prompt.0.content": "q", "gen_ai.prompt.0.attachment": b"ignored"}},
            {"conversations": turns},
            {"messages": turns},
        ]:
            record, error = import_runner.parse_row(row)
            self.assertIsNone(error)
            self.assertEqual(record["messages"], [{"role": "user", "content": "q"}])

        for source, row in [
            ({}, {"conversations": turns}),
            ({"columns": {"system": "sys", "prompt": "p", "completion": "c", "output": "fallback"}},
             {"sys": "s", "p": "q", "c": "a", "fallback": b"ignored"}),
            ({"benchmark": "mmlu"}, {"question": "q", "choices": ["a", "b"], "answer": 0, "photo": b"ignored"}),
        ]:
            fake = fake_hf_datasets(lambda *args, **kwargs: iter([row]))
            with self.subTest(source=source), mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ):
                summary, batches = self.run_import({"kind": "hf", "repo": "org/data", **source})
                self.assertEqual((summary.records, summary.skipped), (1, 0), summary.errors)
                self.assertNotIn("ignored", json.dumps(batches))

    def test_map_metadata_preserves_values_and_rejects_binary_keys(self) -> None:
        for connector, row in [
            ("auto", {"prompt": "q", "metadata": [("thumb", b"abc")]}),
            ("langsmith", {"inputs": "q", "extra": {"metadata": [("thumb", b"abc")]}}),
            ("posthog", {"properties": [("$ai_input", "q"), ("thumb", b"abc")]}),
        ]:
            record, reason = import_runner.parse_row(row, connector)
            self.assertIsNone(reason)
            self.assertEqual(record["metadata"]["thumb"], "<3 bytes omitted>")
        for metadata, reason in [
            ([("model", b"private")], "binary_model_label"),
            ([(b"key", "x"), (b"two", "y")], "binary_metadata"),
        ]:
            self.assertEqual(import_runner.parse_row({"prompt": "q", "metadata": metadata}), (None, reason))

    def test_incompatible_benchmark_fails_without_exposing_values(self) -> None:
        for row in ({"renamed": "private"}, {"question": "q", "choices": ["a"], "answer": "private"},
                    {"question": b"private", "choices": ["a"], "answer": 0}):
            rows = [row, {"question": "q", "choices": ["a"], "answer": 0}]
            fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
            with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ), self.assertRaisesRegex(SourceUnavailableError, "expected columns.*pinned revision") as error:
                self.run_import({"kind": "hf", "repo": "org/data", "benchmark": "mmlu", "limit": 1})
            self.assertNotIn("private", str(error.exception))

    def test_a_bad_benchmark_row_fails_even_after_a_valid_batch(self) -> None:
        valid = {"question": "q", "choices": ["a", "b"], "answer": 1}
        source = {"kind": "hf", "repo": "org/data", "benchmark": "mmlu", "batch_size": 1}
        for bad in ({**valid, "answer": 3}, {**valid, "question": b"private"}):
            rows = [valid, bad, valid]
            fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
            with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ):
                with self.assertRaisesRegex(SourceUnavailableError, "pinned revision") as error:
                    self.run_import(source)
                self.assertNotIn("private", str(error.exception))
                summary, _ = self.run_import({**source, "limit": 1})
                self.assertEqual((summary.records, summary.skipped), (1, 0))
                with self.assertRaisesRegex(SourceUnavailableError, r"benchmark row .*row \d+: skipped"):
                    self.run_import({**source, "limit": 1}, "otel")

    def test_hub_map_values_are_checked_before_conversion(self) -> None:
        rows = [{"prompt": "q", "metadata": [("model", b"private")]},
                {"prompt": "q", "metadata": [("photo", b"abc")]}]
        fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
            os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
        ):
            summary, batches = self.run_import({"kind": "hf", "repo": "org/data"})
        self.assertEqual((summary.records, summary.skipped), (1, 1))
        self.assertIn("binary model label", summary.errors[0])
        self.assertNotIn("private", json.dumps(batches))
        self.assertEqual(batches[0][0]["metadata"]["photo"], "<3 bytes omitted>")

    def test_benchmark_mapping_checks_only_values_that_are_read(self) -> None:
        from grad_trainer.records import BinaryContentError
        from grad_trainer.sources import _BenchmarkRow

        row = _BenchmarkRow({"question": "keep", "photo": b"private"})
        self.assertIn("photo", row)
        self.assertEqual(row.get("question"), "keep")
        for read in (lambda: list(row.items()), lambda: list(row.values()), lambda: dict(row), lambda: {**row}, row.copy):
            with self.assertRaises(BinaryContentError):
                read()

    def test_binary_fields_are_checked_before_text_conversion(self) -> None:
        chat = [{"role": "user", "content": b"private"}]
        rows = [
            {"messages": chat},
            {"conversations": [{"from": "human", "value": bytearray(b"private")}]},
            {"prompt": "bad score", "scores": [{"name": b"private", "value": 1}]},
            *[{"prompt": "bad id", field: memoryview(b"private")} for field in ("id", "session_id", "group_id")],
            {"attributes": {"gen_ai.prompt.0.content": b"private"}},
            {"attributes": {"gen_ai.prompt.0.content": "p", "gen_ai.request.model": b"private"}},
            {"prompt": "keep", "photo": b"unselected"},
        ]

        records, skipped = import_runner.normalize_traces_with_stats(rows)

        self.assertEqual(skipped, {"binary_content": 7, "binary_model_label": 1})
        self.assertEqual(records, [{"prompt": "keep"}])
        self.assertEqual(import_runner.parse_row(rows[0], "openai_chat"), (None, "binary_content"))
        self.assertEqual(import_runner.parse_row({"input": "p", "model": b"private"}, "langfuse"), (None, "binary_model_label"))
        self.assertEqual(import_runner.parse_row({"input": b"private"}, "langfuse"), (None, "binary_content"))

    def test_hub_ignores_unused_structured_input_only_with_text_prompt(self) -> None:
        attachment = {"image": b"unused"}
        rows = [{"p": "keep", "ctx": attachment}, {"p": "append", "ctx": "text"},
                {"p": None, "ctx": attachment}]
        fake = fake_hf_datasets(lambda *args, **kwargs: iter(rows))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
            os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
        ):
            summary, batches = self.run_import({
                "kind": "hf", "repo": "org/data", "columns": {"prompt": "p", "input": "ctx"},
            })
        self.assertEqual((summary.records, summary.skipped), (2, 1))
        self.assertEqual([row["prompt"] for row in batches[0]], ["keep", "append\n\ntext"])
        self.assertIn("row 2: binary content", summary.errors[0])

    def test_hub_conversions_never_stringify_binary_content(self) -> None:
        for columns, bad, good in [
            ({"prompt": "instr", "label": "target"},
             {"instr": "q", "target": b"private"}, {"instr": "q", "target": 1}),
            ({"prompt": "instr", "input": "ctx"},
             {"instr": "q", "ctx": b"private"}, {"instr": "q", "ctx": "text"}),
            ({}, {"instruction": "q", "input": b"private", "output": "a"},
             {"instruction": "q", "input": "text", "output": "a"}),
            ({"messages": "turns", "system": "sys"},
             {"turns": [{"role": "user", "content": b"private"}], "sys": "system"},
             {"turns": [{"role": "user", "content": "keep"}], "sys": "system"}),
            ({"query": "q", "positive": "p", "negatives": "n"},
             {"q": "q", "p": "p", "n": [b"private"]}, {"q": "q", "p": "p", "n": [1]}),
            ({}, {"conversations": [{"from": "human", "value": b"private"}]},
             {"conversations": [{"from": "human", "value": "keep"}]}),
        ]:
            fake = fake_hf_datasets(lambda *args, **kwargs: iter([bad, {**good, "photo": b"unused"}]))
            with self.subTest(columns=columns), mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(
                os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""},
            ):
                summary, batches = self.run_import({"kind": "hf", "repo": "org/data", "columns": columns})

                self.assertEqual((summary.records, summary.skipped), (1, 1))
                self.assertIn("row 0: binary content", summary.errors[0])
                self.assertNotIn("private", summary.errors[0])
                self.assertNotIn("unused", json.dumps(batches))

    def test_bad_binary_metadata_skips_one_row_and_keeps_context(self) -> None:
        nested = b"private"
        for _ in range(sys.getrecursionlimit() + 10):
            nested = [nested]
        rows = [
            {"prompt": "deep", "metadata": {"thumb": nested}},
            {"prompt": "key", "metadata": {b"private": "value"}},
            {"prompt": "list", "metadata": [b"private"]},
            {"prompt": "keep"},
        ]

        records, skipped = import_runner.normalize_traces_with_stats(rows)

        self.assertEqual(skipped, {"binary_metadata": 3})
        self.assertEqual(records, rows[-1:])

        summary = import_runner.emit_rows(
            ((f"row {i}", row, None) for i, row in enumerate(rows)), None, emit_batch=lambda batch: None,
        )

        self.assertEqual((summary.records, summary.skipped), (1, 3))
        for i, error in enumerate(summary.errors):
            self.assertIn(f"row {i}: binary metadata", error)
            self.assertNotIn("private", error)

        fake = fake_hf_datasets(lambda *args, **kwargs: iter([rows[0], rows[-1]]))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            summary, _ = self.run_import({"kind": "hf", "repo": "org/deep", "split": "sample"})

        self.assertEqual((summary.records, summary.skipped), (1, 1))
        self.assertIn("row 0: Hugging Face dataset 'org/deep' split 'sample': binary metadata", summary.errors[0])

    def test_json_file_decoders_bypass_the_binary_scan(self) -> None:
        path = self.tmpdir() / "data"
        for fmt, data in [("json", '[{"prompt":"a"}]'), ("jsonl", '{"prompt":"a"}')]:
            path.write_text(data)
            for mode in ("auto", fmt):
                with mock.patch.object(import_runner, "contains_binary", side_effect=AssertionError) as scan:
                    summary, _ = self.run_import({"path": str(path), "format": mode})

                scan.assert_not_called()
                self.assertEqual(summary.records, 1)

    def test_binary_skip_codes_and_deep_json_model(self) -> None:
        nested = json.loads("[" * 550 + '"label"' + "]" * 550)
        rows = [
            {"prompt": "keep", "metadata": {"model": nested}},
            {"prompt": "bad label", "metadata": {"model": [b"private"]}},
            {"prompt": "bad answer", "expected_output": {"data": b"private"}},
        ]

        records, skipped = import_runner.normalize_traces_with_stats(rows)

        self.assertEqual(skipped, {"binary_model_label": 1, "binary_content": 1})
        self.assertEqual(json.dumps(records), json.dumps(rows[:1]))

    def run_import(self, source, connector=None):
        batches: list[list[dict]] = []
        summary = import_runner.run(source, connector, emit_batch=batches.append, workdir=self.tmpdir())
        return summary, batches

    def test_jsonl_with_mixed_connectors_and_bad_lines(self) -> None:
        path = self.tmpdir() / "traces.jsonl"
        lines = [
            json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}),
            "{not json",
            "",
            json.dumps({"event": "$ai_generation", "properties": {"$ai_input": "q", "$ai_output_choices": [{"role": "assistant", "content": "a"}]}}),
            json.dumps([1, 2]),
            json.dumps({"messages": []}),
        ] + [json.dumps({"prompt": f"p{i}", "chosen": "c", "rejected": "r"}) for i in range(5)]
        path.write_text("\n".join(lines))
        summary, batches = self.run_import({"type": "file", "path": str(path), "batch_size": 3})
        self.assertEqual((summary.records, summary.skipped), (7, 3))
        self.assertEqual([len(b) for b in batches], [3, 3, 1])
        self.assertEqual(summary.errors[0], "line 2: invalid JSON (Expecting property name enclosed in double quotes)")
        self.assertIn("line 5: skipped (not_an_object)", summary.errors)
        self.assertEqual(batches[0][1]["metadata"]["source"], "posthog")

    def test_raw_attachments_get_size_markers_without_masking_training_content(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "export.parquet"
        raw = {"attachments": [b"private"], "label": "keep"}
        row = {"messages": [{"role": "user", "content": "q"}], "raw": raw}
        pq.write_table(pa.Table.from_pylist([row]), path)
        summary, batches = self.run_import({"kind": "file", "path": str(path)})
        self.assertEqual((summary.records, summary.skipped), (1, 0), summary.errors)
        self.assertEqual(batches[0][0]["raw"], {"attachments": ["<7 bytes omitted>"], "label": "keep"})
        self.assertEqual(batches[0][0]["messages"], row["messages"])
        for field, reason in [({"prompt": b"bad"}, "binary_content"),
                              ({"metadata": {"model": b"bad"}}, "binary_model_label")]:
            self.assertEqual(import_runner.parse_row({**row, **field}), (None, reason))
        self.assertEqual(raw["attachments"], [b"private"])

    def test_langsmith_parquet_feedback_maps_preserve_averages_and_check_binary_fields(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "feedback.parquet"

        def parse(key_type, value_type, pairs):
            feedback = pa.array([pairs], type=pa.map_(key_type, value_type))
            pq.write_table(pa.table({"inputs": ["q"], "feedback_stats": feedback}), path)
            row, = pq.read_table(path).to_pylist()
            return import_runner.parse_row(row, "langsmith")

        aggregate = pa.struct([("avg", pa.float64()), ("comment", pa.binary())])
        record, reason = parse(pa.string(), aggregate, [("helpful", {"avg": 0.75, "comment": b"ignored"})])
        self.assertIsNone(reason)
        self.assertEqual(record["scores"], {"helpful": 0.75})
        record, reason = parse(pa.string(), pa.map_(pa.string(), pa.float64()), [("helpful", [("avg", 0.5)])])
        self.assertIsNone(reason)
        self.assertEqual(record["scores"], {"helpful": 0.5})
        self.assertEqual(parse(pa.binary(), aggregate, [(b"name", {"avg": 1})]), (None, "binary_content"))
        binary = pa.struct([("avg", pa.binary())])
        self.assertEqual(parse(pa.string(), binary, [("score", {"avg": b"value"})]), (None, "binary_content"))

    def test_langsmith_feedback_checks_the_average_and_ignores_comments(self) -> None:
        row = {"inputs": "q", "feedback_stats": {"helpful": {"avg": 0.75, "comment": b"ignored"}}}
        record, reason = import_runner.parse_row(row, "langsmith")
        self.assertIsNone(reason)
        self.assertEqual(record["scores"], {"helpful": 0.75})
        for feedback in [{b"name": {"avg": 1}}, {"score": {"avg": b"value"}}]:
            self.assertEqual(import_runner.parse_row({**row, "feedback_stats": feedback}, "langsmith"),
                             (None, "binary_content"))

    def test_an_export_with_raw_provider_payloads_imports_them_again(self) -> None:
        from grad_trainer import segments
        from grad_trainer.parts import record_error
        from grad_trainer.providers.langfuse import LangfuseProvider

        provider = LangfuseProvider()
        observation = {"traceId": "t", "id": "root", "projectId": "p", "startTime": "2026-12-01T10:00:00Z",
                       "input": "Question", "output": "Answer", "model": "m"}
        record = provider.map_objects([provider.trace_object(observation)])
        row = segments.record_to_row(record, 0)
        exported = segments.row_to_record(row, admitted=True, include_raw=True)
        path = self.tmpdir() / "export.jsonl"
        path.write_text(json.dumps(exported) + "\n" + json.dumps({**exported, "id": "other", "raw": "text column"}) + "\n")
        summary, batches = self.run_import({"type": "file", "path": str(path)})
        self.assertEqual(summary.records, 2)
        imported, other = batches[0]
        self.assertEqual(imported["raw"], record["raw"])
        self.assertNotIn("raw", other)
        self.assertIsNone(record_error(imported))

    def test_a_bad_row_drops_that_row_not_the_import(self) -> None:
        # Bad bytes, a BOM (Windows editors) and a row nested past the parser's limit.
        path = self.tmpdir() / "traces.jsonl"
        good = json.dumps({"prompt": "p", "chosen": "c", "rejected": "r"}).encode()
        path.write_bytes(b"\n".join([b"\xef\xbb\xbf" + good, b'{"prompt": "\xff\xfe"}', b"[" * 100_000, good]))
        summary, batches = self.run_import({"type": "file", "path": str(path)})
        self.assertEqual((summary.records, summary.skipped), (2, 2))
        self.assertEqual(summary.errors, ["line 2: invalid UTF-8", "line 3: invalid JSON (nested too deeply)"])
        array = self.tmpdir() / "rows.json"
        array.write_bytes(b"\xef\xbb\xbf[" + good + b"]")
        self.assertEqual(self.run_import({"type": "file", "path": str(array)})[0].records, 1)

    def test_json_array_gzip_and_forced_connector(self) -> None:
        path = self.tmpdir() / "rows.json.gz"
        rows = [{"input": "q", "output": "a", "sessionId": "s"}] * 2
        with gzip.open(path, "wt") as fh:
            json.dump(rows, fh)
        summary, batches = self.run_import({"path": str(path)}, connector="langfuse")
        self.assertEqual(summary.records, 2)
        self.assertEqual(batches[0][0]["session_id"], "s")

    def test_error_cap_and_parser_exceptions(self) -> None:
        path = self.tmpdir() / "bad.jsonl"
        path.write_text("\n".join(["x"] * 150 + [json.dumps({"attributes": {"gen_ai.input.messages": 5}})]))
        with mock.patch.object(import_runner, "parse_row", side_effect=[RuntimeError("boom")]):
            summary, _ = self.run_import({"path": str(path)})
        self.assertEqual(summary.skipped, 151)
        self.assertEqual(len(summary.errors), import_runner.MAX_ERRORS + 1)
        self.assertEqual(summary.errors[-1], "further errors omitted")

    def test_source_errors(self) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, "does not exist"):
            self.run_import({"type": "file", "path": "/nope.jsonl"})
        with self.assertRaisesRegex(SourceUnavailableError, "needs a local 'path'"):
            self.run_import({"type": "file"})
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown import source"):
            self.run_import({"type": "ftp"})
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown connector"):
            self.run_import({"path": "x"}, connector="splunk")
        bad = self.tmpdir() / "bad.json"
        bad.write_text("[1, 2")
        with self.assertRaisesRegex(SourceUnavailableError, "not a valid JSON array"):
            self.run_import({"path": str(bad)})

    def test_huggingface_source_with_column_mapping(self) -> None:
        rows = [{"conv": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}], "other": i} for i in range(5)]
        calls = []

        def load_dataset(repo, config, **kwargs):
            calls.append((repo, config, kwargs))
            return iter(rows)

        fake = fake_hf_datasets(load_dataset)
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            summary, batches = self.run_import(
                {"type": "hf", "repo": "org/chats", "split": "train_sft", "messages": "conv", "limit": 3}
            )
            self.assertEqual(summary.records, 3)
            self.assertEqual(batches[0][0]["id"], "org/chats:train_sft:0")
            self.assertEqual(batches[0][0]["messages"][0]["content"], "q0")
            self.assertEqual(calls[0][2]["split"], "train_sft")
            self.assertIs(calls[0][2]["token"], False, "no secret: never the worker's own HF login")
            # A gated dataset: the token from the workspace secret reaches the Hub client only.
            self.run_import({"type": "hf", "repo": "org/gated", "messages": "conv", "token": "hf_secret_token"})
            self.assertEqual(calls[-1][2]["token"], "hf_secret_token")
            fake.load_dataset = mock.Mock(side_effect=ValueError("401 for token hf_secret_token"))
            with self.assertRaises(SourceUnavailableError) as raised:
                self.run_import({"type": "hf", "repo": "org/gated", "token": "hf_secret_token"})
            self.assertNotIn("hf_secret_token", str(raised.exception))
            fake.load_dataset = load_dataset
            # Without a mapping, only DatasetRecord fields are kept.
            fake.load_dataset = lambda *a, **k: iter([{"query": "q", "positive": "d", "junk": 1}])
            _, batches = self.run_import({"type": "hf", "repo": "org/pairs"})
            self.assertNotIn("junk", batches[0][0])
            with self.assertRaisesRegex(SourceUnavailableError, "no column"):
                self.run_import({"type": "hf", "repo": "org/pairs", "columns": {"messages": "missing"}})
            # r8 P2-19: a repo that names a directory on the worker is never loaded.
            local = self.tmpdir() / "workerstate"
            (local / "data").mkdir(parents=True)
            (local / "data.jsonl").write_text('{"messages": []}\n')
            loads = len(calls)
            fake.load_dataset = load_dataset
            cwd = os.getcwd()
            os.chdir(local)
            self.addCleanup(os.chdir, cwd)
            for repo in ("workerstate/..", "../etc", ".hidden", "a/./b", "a..b/c", "/abs/path", "a/b/c", str(local), "data"):
                with self.subTest(repo=repo), self.assertRaisesRegex(SourceUnavailableError, "not a Hugging Face dataset id"):
                    self.run_import({"type": "hf", "repo": repo})
            self.assertEqual(len(calls), loads)
            fake.load_dataset = mock.Mock(side_effect=ValueError("404"))
            with self.assertRaisesRegex(SourceUnavailableError, "Can't load"):
                self.run_import({"type": "hf", "repo": "org/missing"})
            with self.assertRaisesRegex(SourceUnavailableError, "needs 'repo'"):
                self.run_import({"type": "hf"})
            # Regression: completion= and answer= mappings used to be dropped.
            fake.load_dataset = lambda *a, **k: iter([{"question": "2+2?", "solution": "4", "final": "4"}])
            _, batches = self.run_import(
                {"type": "hf", "repo": "org/math", "prompt": "question", "completion": "solution", "answer": "final"}
            )
            self.assertEqual(
                {k: batches[0][0][k] for k in ("prompt", "completion", "expected_output")},
                {"prompt": "2+2?", "completion": "4", "expected_output": "4"},
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/math", "columns": {"prompt": "question", "answer": "final"}})
            self.assertEqual(batches[0][0]["expected_output"], "4")
            # Optional metadata_columns (list or dict) and keep_extra_metadata preserve non-native HF columns.
            fake.load_dataset = lambda *a, **k: iter(
                [{"question": "2+2?", "final": "4", "difficulty": "easy", "topic": "math", "extra": 7}]
            )
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/math",
                    "prompt": "question",
                    "answer": "final",
                    "metadata_columns": ["difficulty", "topic"],
                }
            )
            self.assertEqual(batches[0][0]["metadata"], {"difficulty": "easy", "topic": "math"})
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/math",
                    "prompt": "question",
                    "answer": "final",
                    "metadata_columns": {"level": "difficulty"},
                }
            )
            self.assertEqual(batches[0][0]["metadata"], {"level": "easy"})
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/math",
                    "prompt": "question",
                    "answer": "final",
                    "keep_extra_metadata": True,
                }
            )
            self.assertEqual(batches[0][0]["metadata"], {"difficulty": "easy", "topic": "math", "extra": 7})
            with self.assertRaisesRegex(SourceUnavailableError, "no column"):
                self.run_import(
                    {"type": "hf", "repo": "org/math", "prompt": "question", "metadata_columns": ["missing_meta"]}
                )
        with mock.patch.dict(os.environ, {"GRAD_OFFLINE": "1"}):
            with self.assertRaisesRegex(SourceUnavailableError, "offline mode"):
                self.run_import({"type": "hf", "repo": "org/chats"})
        with mock.patch.dict(sys.modules, {"datasets": None}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            with self.assertRaisesRegex(SourceUnavailableError, "datasets"):
                self.run_import({"type": "hf", "repo": "org/chats"})

    def test_huggingface_nested_columns_expanded_fields_and_auto_detect(self) -> None:
        fake = fake_hf_datasets(lambda *a, **k: iter([]))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            # 1. Dotted nested paths + system + prompt/completion + label + id/group_id/session_id + metadata
            nested_rows = [
                {
                    "data": {"sys": "Be concise.", "question": "2+2?", "answer": "4"},
                    "meta": {"source": "custom", "rid": "r1", "gid": "g1", "sid": "s1"},
                    "is_good": True,
                    "extra": "keep-me",
                },
                {
                    "data": {"sys": "Be concise.", "question": "3+3?", "answer": "7"},
                    "meta": {"source": "custom", "rid": "r2", "gid": "g1", "sid": "s1"},
                    "is_good": False,
                    "extra": "keep-me-2",
                },
            ]
            fake.load_dataset = lambda *a, **k: iter(nested_rows)
            summary, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/nested",
                    "columns": {
                        "system": "data.sys",
                        "prompt": "data.question",
                        "completion": "data.answer",
                        "label": "is_good",
                        "id": "meta.rid",
                        "group_id": "meta.gid",
                        "session_id": "meta.sid",
                    },
                    "metadata_columns": {"origin": "meta.source"},
                    "keep_extra_metadata": True,
                }
            )
            self.assertEqual(summary.records, 2)
            r0, r1 = batches[0]
            self.assertEqual(r0["id"], "r1")
            self.assertEqual(r0["group_id"], "g1")
            self.assertEqual(r0["session_id"], "s1")
            self.assertEqual(
                r0["messages"],
                [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": "4"},
                ],
            )
            self.assertEqual(r0["scores"], {"label": 1.0})
            self.assertEqual(r1["scores"], {"label": 0.0})
            self.assertEqual(r0["metadata"], {"extra": "keep-me", "origin": "custom"})

            # Missing nested segment raises clear error
            with self.assertRaisesRegex(SourceUnavailableError, "missing segment 'nope' under 'data'"):
                self.run_import({"type": "hf", "repo": "org/nested", "columns": {"prompt": "data.nope"}})
            # Unsafe path rejected
            with self.assertRaisesRegex(SourceUnavailableError, "Invalid Hugging Face column path"):
                self.run_import({"type": "hf", "repo": "org/nested", "columns": {"prompt": "data..question"}})

            # 2. system + messages prepends system only when missing
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {"sys": "You are helpful.", "chat": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]},
                    {"sys": "Ignored.", "chat": [{"role": "system", "content": "Already set."}, {"role": "user", "content": "hi"}]},
                ]
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/sysmsg", "columns": {"system": "sys", "messages": "chat"}})
            self.assertEqual(batches[0][0]["messages"][0], {"role": "system", "content": "You are helpful."})
            self.assertEqual(batches[0][1]["messages"][0], {"role": "system", "content": "Already set."})

            # 3. input/output/expected_output/tools/negatives explicit mapping + scores overrides label
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {
                        "instr": "Translate",
                        "ctx": "Hello",
                        "resp": "Bonjour",
                        "gold": "Bonjour",
                        "tool_defs": [{"type": "function"}],
                        "negs": ["Hola", "Ciao"],
                        "sc": {"quality": 0.9},
                        "lbl": False,
                    }
                ]
            )
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/allfields",
                    "columns": {
                        "prompt": "instr",
                        "input": "ctx",
                        "output": "resp",
                        "expected_output": "gold",
                        "tools": "tool_defs",
                        "negatives": "negs",
                        "scores": "sc",
                        "label": "lbl",
                    },
                }
            )
            rec = batches[0][0]
            self.assertEqual(rec["prompt"], "Translate\n\nHello")
            self.assertEqual(rec["completion"], "Bonjour")
            self.assertEqual(rec["expected_output"], "Bonjour")
            self.assertEqual(rec["tools"], [{"type": "function"}])
            self.assertEqual(rec["negatives"], ["Hola", "Ciao"])
            self.assertEqual(rec["scores"], {"quality": 0.9})

            # 4. Auto-detect: ShareGPT / OpenHermes conversations
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {
                        "conversations": [
                            {"from": "system", "value": "Sys"},
                            {"from": "human", "value": "Hi"},
                            {"from": "gpt", "value": "Hello!"},
                        ],
                        "source_tag": "openhermes",
                    }
                ]
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/sharegpt", "keep_extra_metadata": True})
            self.assertEqual(
                batches[0][0]["messages"],
                [
                    {"role": "system", "content": "Sys"},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ],
            )
            self.assertEqual(batches[0][0]["metadata"], {"source_tag": "openhermes"})

            # 5. Auto-detect: Alpaca (non-empty and empty input)
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {"instruction": "Summarize", "input": "Long text", "output": "Short"},
                    {"instruction": "Say hi", "input": "", "output": "Hi!"},
                ]
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/alpaca"})
            self.assertEqual(batches[0][0]["prompt"], "Summarize\n\nLong text")
            self.assertEqual(batches[0][0]["completion"], "Short")
            self.assertEqual(batches[0][1]["prompt"], "Say hi")
            self.assertEqual(batches[0][1]["completion"], "Hi!")

            # 6. Auto-detect: QA (question+answer) and Math (problem+solution)
            fake.load_dataset = lambda *a, **k: iter([{"question": "1+1?", "answer": "2"}])
            _, batches = self.run_import({"type": "hf", "repo": "org/gsm8k"})
            self.assertEqual((batches[0][0]["prompt"], batches[0][0]["expected_output"]), ("1+1?", "2"))

            fake.load_dataset = lambda *a, **k: iter([{"problem": "Solve x=1", "solution": "1"}])
            _, batches = self.run_import({"type": "hf", "repo": "org/math"})
            self.assertEqual((batches[0][0]["prompt"], batches[0][0]["expected_output"]), ("Solve x=1", "1"))

            # 7. Explicit columns ALWAYS take precedence over auto-detect
            fake.load_dataset = lambda *a, **k: iter(
                [{"instruction": "auto-instr", "output": "auto-out", "my_q": "custom-q", "my_a": "custom-a"}]
            )
            _, batches = self.run_import(
                {"type": "hf", "repo": "org/override", "columns": {"prompt": "my_q", "completion": "my_a"}}
            )
            self.assertEqual((batches[0][0]["prompt"], batches[0][0]["completion"]), ("custom-q", "custom-a"))


class FileFormatDetectionTests(TempDirCase):
    """Uploads reach the worker without an extension, so formats are detected by content."""

    RECORD = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}

    def run_import(self, path, fmt=None):
        batches: list[list[dict]] = []
        source = {"kind": "file", "path": str(path)}
        if fmt is not None:
            source["format"] = fmt
        summary = import_runner.run(source, None, emit_batch=batches.append, workdir=self.tmpdir())
        return summary, [r for b in batches for r in b]

    def test_gzip_without_suffix_is_detected_by_magic_bytes(self) -> None:
        path = self.tmpdir() / "import-input"
        path.write_bytes(gzip.compress((json.dumps(self.RECORD) + "\n").encode()))
        summary, records = self.run_import(path)
        self.assertEqual((summary.records, summary.skipped), (1, 0))
        self.assertEqual(records[0]["messages"][1]["content"], "a")

    def test_parquet_is_detected_by_magic_bytes(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")
        path = self.tmpdir() / "import-input"
        pq.write_table(pa.Table.from_pylist([self.RECORD, self.RECORD]), path)
        summary, records = self.run_import(path)
        self.assertEqual(summary.records, 2)
        self.assertEqual(records[0]["messages"][0]["role"], "user")

    def test_parquet_chat_bytes_are_never_training_text(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.tmpdir() / "chat.parquet"
        rows = [{"messages": [{"role": "user", "content": b"private"}]}, {"messages": None, "prompt": "keep"}]
        pq.write_table(pa.table({key: [row.get(key) for row in rows] for key in ("messages", "prompt")}), path)

        summary, records = self.run_import(path)

        self.assertEqual((summary.records, summary.skipped), (1, 1))
        self.assertEqual(records, [{"prompt": "keep"}])
        self.assertIn("row 0: binary content", summary.errors[0])
        self.assertNotIn("private", summary.errors[0])

    def test_parquet_skips_only_the_row_with_a_binary_model(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")

        path = self.tmpdir() / "import-input"
        rows = [{**self.RECORD, "metadata": {"model": value, "thumb": b"abc"}} for value in (None, b"private", None)]
        pq.write_table(pa.Table.from_pylist(rows), path)

        summary, records = self.run_import(path)

        self.assertEqual((summary.records, summary.skipped, len(records)), (2, 1, 2))
        self.assertIn("row 1:", summary.errors[0])
        self.assertIn("binary model label", summary.errors[0])
        self.assertNotIn("private", summary.errors[0])
        self.assertNotIn("Map a", summary.errors[0])
        self.assertEqual([r["metadata"]["thumb"] for r in records], ["<3 bytes omitted>"] * 2)
        json.dumps(records)

    def test_explicit_json_format_requires_an_array(self) -> None:
        path = self.tmpdir() / "import-input"
        path.write_text(json.dumps(self.RECORD))
        with self.assertRaises(SourceUnavailableError):
            self.run_import(path, "json")

    def test_unknown_format_is_rejected(self) -> None:
        path = self.tmpdir() / "import-input"
        path.write_text("{}")
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown import file format"):
            self.run_import(path, "csv")

    def test_invalid_parquet_reports_a_clear_error(self) -> None:
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow not installed")
        path = self.tmpdir() / "import-input"
        path.write_bytes(b"PAR1garbage")
        with self.assertRaisesRegex(SourceUnavailableError, "not a valid Parquet file"):
            self.run_import(path)
