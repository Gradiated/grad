from __future__ import annotations

import gzip
import ipaddress
import json
import shutil
import unittest
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from fixtures.provider_server import FakeProviderServer
from fixtures.providers import LangfuseFixture, PostHogFixture
from fixtures.providers.base import NOW, iso
from grad_trainer.errors import InvalidManifestError, SourceAPIChangedError
from grad_trainer.import_runner import run
from grad_trainer.providers.base import SourceSpec, parse_time
from grad_trainer.providers.braintrust import BraintrustProvider
from grad_trainer.providers.http import EgressPolicy
from grad_trainer.providers.langfuse import LangfuseProvider
from grad_trainer.providers.langfuse_manifest import LangfuseManifestProvider
from grad_trainer.providers.posthog import PostHogProvider
from grad_trainer.providers.raw import merge_objects, read_objects


def root(**extra):
    return {
        "id": "ob-root", "traceId": "trace", "projectId": "project", "startTime": iso(NOW),
        "updatedAt": iso(NOW), "isRootObservation": True, "type": "GENERATION", "model": "candidate",
        "input": '[{"role":"user","content":"Question"}]', "output": "Answer", "sessionId": "session",
        "inputUsage": 21, "outputUsage": 9, "totalCost": 0.001, "future_field": ["kept"], **extra,
    }


def score(score_id, data_type, value, **extra):
    return {
        "id": score_id, "projectId": "project", "name": "review", "dataType": data_type, "value": value,
        "timestamp": iso(NOW), "updatedAt": iso(NOW), "subject": {"kind": "trace", "id": "trace"}, **extra,
    }


class ProviderMappingTests(unittest.TestCase):
    def test_usage_raw_children_and_provider_fields(self):
        p = LangfuseProvider()
        original = root()
        child = root(id="ob-child", type="TOOL", isRootObservation=False, parentObservationId="ob-root", input={"query": "g"})
        categorical = score("s-category", "CATEGORICAL", "correct")
        text = score("s-text", "TEXT", "private feedback")
        flag = score("s-flag", "BOOLEAN", True)
        correction = score("s-correction", "CORRECTION", "Better answer")
        objects = [p.trace_object(original), p.trace_object(child), *map(p.score_object, [categorical, text, flag, correction])]
        record = p.map_objects(objects)
        self.assertEqual(record["session_id"], "session")
        self.assertEqual(record["metadata"]["model"], "candidate")
        self.assertEqual(record["metrics"], {
            "input_tokens": 21, "output_tokens": 9, "total_tokens": 30, "cost_usd": 0.001,
            "trace_input_tokens": 21, "trace_output_tokens": 9, "trace_total_tokens": 30, "trace_cost_usd": 0.001,
        })
        self.assertEqual(record["scores"], {"review": 1})
        self.assertEqual(record["expected_output"], "Better answer")
        self.assertEqual(record["messages"], [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}])
        self.assertEqual({obj.id: obj.payload for obj in read_objects(record["raw"])}, {
            row["id"]: row for row in [original, child, categorical, text, flag, correction]
        })
        self.assertEqual(p.map_stored(record["raw"], record_id="existing"), {**record, "id": "existing"})

    def test_latest_revision_by_id_missing_rows_and_project_scope(self):
        p = LangfuseProvider()
        newer = p.score_object(score("edit", "NUMERIC", 0.9, updatedAt=iso(NOW + timedelta(minutes=5))))
        older = p.score_object(score("edit", "NUMERIC", 0.1))
        old_correction = p.score_object(score("fix", "CORRECTION", "edited away"))
        removed_correction = p.score_object(score("fix", "CORRECTION", "", updatedAt=iso(NOW + timedelta(minutes=2))))
        self.assertIsNone(p.map_objects([newer]))
        objects = merge_objects([newer, removed_correction], [older, old_correction, p.trace_object(root())])
        merged = p.map_objects(objects)
        self.assertEqual(merge_objects(objects, []), objects)
        self.assertEqual(merge_objects(objects, [older, removed_correction]), objects)
        self.assertEqual(merged["scores"], {"review": 0.9})
        self.assertNotIn("expected_output", merged)
        foreign = p.trace_object(root(projectId="another"))
        self.assertNotEqual(p.record_id(foreign.trace_id, project=foreign.project), merged["id"])
        with self.assertRaisesRegex(ValueError, "one provider project"):
            p.map_objects([foreign, *objects])

    def test_trace_totals_do_not_become_a_candidate_price(self):
        p = LangfuseProvider()
        span = root(type="SPAN", model=None, inputUsage=None, outputUsage=None, totalCost=100)
        first = root(id="ob-1", isRootObservation=False, parentObservationId="ob-root", model="m1", totalCost=0.001)
        second = root(id="ob-2", isRootObservation=False, parentObservationId="ob-root", model="m2", totalCost=0.002)
        objects = [p.trace_object(row) for row in (span, first, second)]
        record = p.map_objects(objects)
        self.assertEqual(record["metrics"], {
            "trace_input_tokens": 42, "trace_output_tokens": 18, "trace_total_tokens": 60, "trace_cost_usd": 0.003,
        })
        self.assertNotIn("model", record["metadata"])
        one = p.map_objects(objects[:2])
        self.assertEqual(one["metadata"]["model"], "m1")
        self.assertEqual(one["metrics"]["cost_usd"], 0.001)
        self.assertIsNone(p.map_objects(objects[1:]))

    def test_metadata_truncation_marker(self):
        p = LangfuseProvider()
        original = root(metadata={"short": "value", "possibly_cut": "a" * 200})
        obj = p.trace_object(original)
        self.assertEqual(obj.omissions, ("metadata_values_may_be_truncated",))
        self.assertEqual(obj.payload, original)

    def test_braintrust_uses_transaction_revisions_and_scopes_root_rollups(self):
        p = BraintrustProvider()
        raw = {"id": "bt", "input": "question", "output": "answer", "metadata": {"model": "m"},
               "metrics": {"prompt_tokens": 21, "completion_tokens": 9, "estimated_cost": 0.001}}
        old = p.trace_object({**raw, "_xact_id": "10", "output": "stale"})
        new = p.trace_object({**raw, "_xact_id": "100"})
        self.assertEqual(merge_objects([new], [old]), [new])
        self.assertEqual(p.map_objects([new])["metrics"], {
            "trace_input_tokens": 21, "trace_output_tokens": 9, "trace_cost_usd": 0.001,
        })
        llm = p.trace_object({**raw, "span_attributes": {"type": "llm"}})
        self.assertEqual(p.map_objects([llm])["metrics"]["cost_usd"], 0.001)

    def test_posthog_pages_same_timestamp_and_finds_late_feedback_by_ingestion_time(self):
        fixture = PostHogFixture()
        for i in range(3):
            fixture.add_trace(i, NOW)
        fixture.add_score(fixture.trace_id(0), "quality", 1, NOW + timedelta(minutes=5))
        fixture.scores[0]["timestamp"] = iso(NOW - timedelta(days=30))
        fixture.scores[0]["properties"]["$survey_response_why"] = "raw text only"
        with FakeProviderServer(fixture) as server:
            p = PostHogProvider(SourceSpec(host=server.url, project=fixture.project, secret=fixture.secret),
                               policy=EgressPolicy(allow=(ipaddress.ip_network("127.0.0.0/8"),)), sleep=lambda _: None)
            p.page_size = 2
            p.set_sync_window(NOW + timedelta(minutes=30))
            first = p.fetch_traces(iso(NOW), None)
            second = p.fetch_traces(iso(NOW), first.cursor)
            self.assertEqual([row["uuid"] for row in first.items + second.items], ["evt-0", "evt-1", "evt-2"])
            self.assertIsNone(second.cursor)
            feedback = p.fetch_scores(iso(NOW), None)
            raw = p.score_object(feedback.items[0])
            self.assertEqual(raw.trace_id, fixture.trace_id(0))
            self.assertEqual(json.loads(raw.payload["properties"])["$survey_response_why"], "raw text only")


    def test_langfuse_pushes_environment_down_and_reads_child_observations(self):
        calls = []

        class Http:
            def get(self, path, **params):
                calls.append(params)
                return {"data": [], "meta": {}}

        p = LangfuseProvider(SourceSpec(filters={"environment": ["prod", "staging"], "model": "m", "version": "v1"}))
        p.__dict__["http"] = Http()
        p.whole_traces = True  # a merge sync
        p.fetch_traces(None, None)
        self.assertEqual(calls[0]["environment"], ["prod", "staging"])
        self.assertIsNone(calls[0]["isRootObservation"])
        self.assertIsNone(calls[0]["filter"], "model and version are judged on the mapped trace")
        p = LangfuseProvider(SourceSpec())  # the legacy SyncEngine maps each row on its own
        p.__dict__["http"] = Http()
        p.fetch_traces(None, None)
        self.assertEqual((calls[1]["environment"], calls[1]["isRootObservation"]), (None, "true"))

    def test_posthog_converts_offset_bounds_to_utc(self):
        queries = []

        class Http:
            def post(self, path, body):
                queries.append(body["query"]["query"])
                return {"results": [], "columns": []}

        p = PostHogProvider(SourceSpec(project="1"))
        p.__dict__["http"] = Http()
        p.set_sync_window(parse_time("2026-12-01T12:00:00+02:00"))
        p.fetch_traces("2026-12-01T10:00:00+02:00", None)
        self.assertIn("timestamp >= '2026-12-01 08:00:00.000000'", queries[0])
        self.assertIn("timestamp < '2026-12-01 10:00:00.000000'", queries[0])


class ManifestTests(unittest.TestCase):
    def test_select_binary_fields_after_spooling_the_whole_trace(self):
        from grad_trainer.providers.merge_sync import Spool

        with TemporaryDirectory() as directory:
            files, paths = [], {}
            for ident, fields in [
                ("root", {"input": "hello", "type": "SPAN", "metadata": {"model": "keep"},
                          "trace_name": "trace", "name": b"unused", "usage_details": {"input": b"unused"}}),
                ("span", {"parent_observation_id": "root", "type": "SPAN", "provided_model_name": b"unused"}),
                ("gen", {"parent_observation_id": "root", "type": "GENERATION",
                         "provided_model_name": b"unused", "usage_details": {"input": 21}}),
            ]:
                key = f"exports/project/observations_v2/{ident}.parquet"
                path = paths[key] = Path(directory) / f"{ident}.parquet"
                pq.write_table(pa.Table.from_pylist([{"id": ident, "trace_id": "t", **fields}]), path)
                files.append({"key": key, "table": "observations_v2", "format": "parquet",
                              "rowCount": 1, "sizeBytes": path.stat().st_size})
            manifest = {"version": 1, "projectId": "project", "files": files,
                        "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW + timedelta(hours=1))}}
            provider = LangfuseManifestProvider(
                SourceSpec(), "exports/project/manifests/export.json", manifest, paths.__getitem__,
            )
            provider.page_size = 1
            spool = Spool(Path(directory) / "spool.db")
            try:
                cursor = None
                while True:
                    page = provider.fetch_traces(None, cursor)
                    for row in page.items:
                        spool.add("t", provider.trace_object(row))
                    cursor = page.cursor
                    if not cursor:
                        break
                (_, objects), = spool.groups()
            finally:
                spool.close()
            record = provider.map_objects(objects)
            self.assertEqual(record["metadata"]["model"], "keep")
            self.assertEqual(record["metadata"]["name"], "trace")
            self.assertEqual(record["metrics"], {"trace_input_tokens": 21})
            wire = json.dumps(record["raw"])
            self.assertNotIn("unused", wire)
            self.assertEqual(wire.count("<6 bytes omitted>"), 4)
            replay = read_objects(json.loads(wire))
            self.assertEqual(provider.map_objects(replay), record)
            with self.assertRaisesRegex(InvalidManifestError, "usage"):
                provider.map_trace([obj for obj in replay if obj.id == "root"])
            replacement = provider.trace_object({"id": "root", "trace_id": "t", "metadata": {"model": "keep"},
                                                 "usage_details": {"input": 5}})
            merged = merge_objects(replay, [replacement])
            self.assertEqual(provider.map_trace([obj for obj in merged if obj.id == "root"])["metrics"]["input_tokens"], 5)

    def test_binary_names_only_rejected_when_used(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        for kind in ("NUMERIC", "BOOLEAN"):
            for value in (None, "invalid", float("nan")):
                score = {"trace_id": "t", "data_type": kind, "name": b"unused", "value": value}
                row = _parquet_object(score, "scores", "row 0")
                self.assertIsNone(provider.to_score_update(row))
                self.assertEqual(row["name"], "<6 bytes omitted>")
        root = {"id": "o", "project_id": "project", "input": "q"}
        for field in ("name", "trace_name", "traceName"):
            row = _parquet_object({**root, field: b"bad"}, "observations_v2", "row 0")
            with self.assertRaisesRegex(InvalidManifestError, "Binary name"):
                provider.map_trace([provider.trace_object(row)])
        literal = provider.trace_object({**root, "name": "<3 bytes omitted>"})
        self.assertEqual(provider.map_trace([literal])["metadata"]["name"], "<3 bytes omitted>")

    def test_parquet_usage_validates_only_selected_counters(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        root = {"id": "o", "project_id": "project", "input": "hello", "type": "GENERATION"}
        for usage, cost in (("usage_details", "cost_details"), ("usageDetails", "costDetails")):
            raw = {**root, usage: {"input": 21, "output": 9, "vendor": b"unused"},
                   cost: {"total": 0.25, "input": b"unused", "vendor": b"unused"}}
            row = _parquet_object(raw, "observations_v2", "row 0")
            metrics = provider.map_trace([provider.trace_object(row)])["metrics"]
            self.assertEqual((metrics["input_tokens"], metrics["output_tokens"], metrics["total_tokens"]), (21, 9, 30))
            self.assertEqual(metrics["cost_usd"], 0.25)
            self.assertEqual(row[usage]["vendor"], "<6 bytes omitted>")
            self.assertEqual(row[cost]["vendor"], "<6 bytes omitted>")
            override = {**root, usage: [("input", b"unused")], "inputUsage": 0, "totalCost": 0, "inputCost": b"unused"}
            row = _parquet_object(override, "observations_v2", "row 0")
            self.assertEqual(provider.map_trace([provider.trace_object(row)])["metrics"]["input_tokens"], 0)
            for fields in ({usage: {"input": b"123"}}, {usage: [("total", b"bad")]},
                           {cost: {"output": b"bad"}}, {"total_cost": b"bad"}, {"outputUsage": b"bad"}):
                with self.assertRaisesRegex(InvalidManifestError, "Binary content .* usage"):
                    row = _parquet_object({**root, **fields}, "observations_v2", "row 0")
                    provider.map_trace([provider.trace_object(row)])

    def test_parquet_raw_only_scores_keep_binary_size_markers(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        for kind in ("CATEGORICAL", "TEXT"):
            raw = {"trace_id": "t", "name": b"unused", "data_type": kind,
                   "string_value": b"unused", "value": b"unused"}
            row = _parquet_object(raw, "scores", "row 0")
            self.assertIsNone(provider.to_score_update(row))
            for key in ("name", "string_value", "value"):
                self.assertEqual(row[key], "<6 bytes omitted>")
        for key in ("value", "name"):
            raw = {"trace_id": "t", "dataType": "BOOLEAN", "name": "quality", "value": True, key: b"bad"}
            staged = _parquet_object(raw, "scores", "row 0")
            with self.assertRaisesRegex(InvalidManifestError, "Binary content .*scores export at row 0"):
                provider.to_score_update(staged)

    def test_parquet_model_selection_matches_trace_mapping(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        root = {"id": "o", "trace_id": "t", "input": "hello", "project_id": "project"}
        for field in ("provided_model_name", "model"):
            for meta in ({"model": "keep"}, [("model", "keep")]):
                raw = {**root, "type": "SPAN", "metadata": meta, field: b"unused"}
                row = _parquet_object(raw, "observations_v2", "row 0")
                self.assertEqual(row[field], "<6 bytes omitted>")
                self.assertEqual(provider.map_trace([provider.trace_object(row)])["metadata"]["model"], "keep")
            for generation in ({"type": "GENERATION"}, {"usage_details": {"input": 1}}):
                raw = {**root, **generation, "metadata": {"model": b"unused"}, field: "selected"}
                row = _parquet_object(raw, "observations_v2", "row 0")
                self.assertEqual(provider.map_trace([provider.trace_object(row)])["metadata"]["model"], "selected")
                for invalid in (b"bad", b""):
                    raw = {**root, **generation, "metadata": {"model": "fallback"}, field: invalid}
                    with self.assertRaisesRegex(InvalidManifestError, "Binary model"):
                        row = _parquet_object(raw, "observations_v2", "row 0")
                        provider.map_trace([provider.trace_object(row)])

    def test_parquet_child_event_time_only_used_for_revision_or_root_selection(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        parent = provider.trace_object(root())
        for field in ("start_time", "startTime", "timestamp"):
            with self.subTest(field=field):
                child = {"id": "child", "trace_id": "trace", "project_id": "project", "type": "SPAN",
                         "parent_observation_id": "ob-root", field: b"unused"}
                row = _parquet_object({**child, "updated_at": iso(NOW)}, "observations_v2", "row 3")
                obj = provider.trace_object(row)
                self.assertEqual(obj.revision, iso(NOW))
                record = provider.map_objects([parent, obj])
                self.assertEqual(record["timestamp"], iso(NOW))
                self.assertEqual(row[field], "<6 bytes omitted>")
                self.assertEqual(provider.map_objects(read_objects(json.loads(json.dumps(record["raw"])))), record)
                with self.assertRaisesRegex(InvalidManifestError, "Binary content .* at row 3"):
                    provider.map_trace([parent, provider.trace_object({**row, "is_root_observation": True})])
                with self.assertRaisesRegex(InvalidManifestError, "Binary content"):
                    _parquet_object(child, "observations_v2", "row 3")

    def test_parquet_metadata_keys_checked_only_on_selected_root(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        keys = pa.array([[(b"one", "a"), (b"two", "b")]], type=pa.map_(pa.binary(), pa.string()))
        child = {"id": "child", "trace_id": "trace", "project_id": "project", "type": "SPAN",
                 "parent_observation_id": "ob-root",
                 "metadata": keys[0].as_py(), "start_time": iso(NOW + timedelta(seconds=1))}
        row = _parquet_object(child, "observations_v2", "row 4")
        parent = provider.trace_object(root(metadata={"owner": "keep"}))
        self.assertEqual(row["metadata"], [["<3 bytes omitted>", "a"], ["<3 bytes omitted>", "b"]])
        for is_root in (False, True):
            obj = provider.trace_object({**row, "is_root_observation": is_root})
            record = provider.map_objects([parent, obj])
            self.assertEqual(record["metadata"]["owner"], "keep")
            replay = read_objects(json.loads(json.dumps(record["raw"])))
            self.assertEqual(provider.map_objects(replay), record)
            if is_root:
                with self.assertRaisesRegex(InvalidManifestError, "Binary metadata key .* at row 4"):
                    provider.map_trace([o for o in replay if o.id == "child"])
        literal = provider.to_record(root(metadata=[["<3 bytes omitted>", "literal"]]))
        self.assertEqual(literal["metadata"]["<3 bytes omitted>"], "literal")

    def test_parquet_revision_checks_fallback_alias_before_removal(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        for key, alias in (("updatedAt", "updated_at"), ("createdAt", "created_at"), ("startTime", "start_time")):
            data = {"id": "ob", "trace_id": "t", alias: b"binary"}
            for missing in (None, "invalid"):
                with self.subTest(alias=alias, missing=missing), self.assertRaisesRegex(InvalidManifestError, "Binary content"):
                    _parquet_object({**data, key: missing}, "observations_v2", "row 2")
            row = _parquet_object({**data, key: iso(NOW)}, "observations_v2", "row 2")
            self.assertNotIn(alias, row)
            self.assertEqual(LangfuseProvider().object_revision(row), iso(NOW))

    def test_parquet_score_timestamp_only_when_selected_for_revision(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        score = {"id": "s", "project_id": "project", "trace_id": "t", "name": "quality",
                 "value": 0.75, "timestamp": b"unused"}
        row = _parquet_object({**score, "updated_at": iso(NOW)}, "scores", "row 0")
        self.assertEqual(row["timestamp"], "<6 bytes omitted>")
        self.assertEqual(LangfuseProvider().score_object(row).revision, iso(NOW))
        with self.assertRaisesRegex(InvalidManifestError, "Binary content"):
            _parquet_object({**score, "updated_at": "invalid"}, "scores", "row 0")

    def test_parquet_score_payload_requires_a_supported_trace(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        for target in ({"subject": {"kind": "session", "id": "s"}, "trace_id": "shadowed"},
                       {"subject": {"kind": "observation"}}, {"trace_id": ""}):
            for kind in ("NUMERIC", "CORRECTION", b"unused"):
                with self.subTest(target=target, kind=kind):
                    raw = {**target, "data_type": kind, "value": b"unused", "name": "review"}
                    row = _parquet_object(raw, "scores", "row 1")
                    self.assertIsNone(provider.score_object(row))
                    self.assertEqual(row["value"], "<6 bytes omitted>")
        for subject in ({"kind": b"bad"}, {"kind": "trace", "id": b"bad"}):
            with self.assertRaisesRegex(InvalidManifestError, "Binary content"):
                _parquet_object({"subject": subject}, "scores", "row 2")

    def test_fallback_trace_ignores_observation_root_flags(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        for field in ("parent_observation_id", "is_root_observation"):
            payload = {"id": "trace", "project_id": "project", "input": "fallback", field: b"unused"}
            row = _parquet_object(payload, "observations_v2", "row 0")
            record = provider.map_objects([provider.trace_object(row)])
            self.assertEqual(record["messages"][0]["content"], "fallback")
            self.assertIn("<6 bytes omitted>", json.dumps(record["raw"]))
            with self.assertRaises(InvalidManifestError):
                _parquet_object({**payload, "trace_id": "trace"}, "observations_v2", "row 1")

    def test_parquet_observation_root_supersedes_trace_before_time_selection(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        row = _parquet_object({"id": "trace", "project_id": "project", "updated_at": iso(NOW),
                               "start_time": b"unused", "input": "fallback"}, "observations_v2", "row 2")
        fallback, preferred = provider.trace_object(row), provider.trace_object(root())
        for pair in ([fallback, preferred], [preferred, fallback]):
            record = provider.map_objects(pair)
            self.assertEqual(record["timestamp"], iso(NOW))
            self.assertEqual(record["messages"][0]["content"], "Question")
            self.assertEqual(provider.map_objects(read_objects(json.loads(json.dumps(record["raw"])))), record)
        with self.assertRaisesRegex(InvalidManifestError, "Binary content .* at row 2"):
            provider.map_trace([fallback])

    def test_parquet_score_uses_only_selected_subject_identity(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        for kind, field in (("trace", "id"), ("observation", "traceId")):
            subject = {"kind": kind, field: "t", "extra": b"unused"}
            raw = {"name": "quality", "value": 0.75, "subject": subject}
            row = _parquet_object(raw, "scores", "row 0")
            self.assertEqual(provider.score_trace_id(row), "t")
            self.assertEqual(provider.to_score_update(row).scores, {"quality": 0.75})
            self.assertIn("<6 bytes omitted>", str(row))
            for key in ("kind", field):
                with self.assertRaisesRegex(InvalidManifestError, "Binary content"):
                    _parquet_object({**raw, "subject": {**subject, key: b"private"}}, "scores", "row 0")

    def test_parquet_scores_validate_only_mapped_values(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        provider = LangfuseProvider()
        for scores in ({"quality": {"avg": 0.75, "comment": b"unused"}},
                       [{"name": "quality", "value": 0.75, "comment": b"unused"}]):
            row = _parquet_object({"scores": scores}, "observations_v2", "row 0")
            self.assertEqual(provider.to_record(row)["scores"], {"quality": 0.75})
            self.assertIn("<6 bytes omitted>", str(row))
        numeric = {"trace_id": "t", "name": "quality", "data_type": "NUMERIC", "value": 0.75}
        row = _parquet_object({**numeric, "string_value": b"unused"}, "scores", "row 0")
        self.assertEqual(provider.to_score_update(row).scores, {"quality": 0.75})
        correction = {**numeric, "data_type": "CORRECTION", "string_value": "answer", "value": b"unused"}
        row = _parquet_object(correction, "scores", "row 0")
        self.assertEqual(provider.to_score_update(row).expected_output, "answer")
        for table, fields in [
            ("observations_v2", {"scores": {"quality": {"avg": b"private"}}}),
            ("scores", {**numeric, "value": b"private"}),
            ("scores", {**correction, "string_value": b"private"}),
        ]:
            with self.assertRaisesRegex(InvalidManifestError, "Binary content .* at row 0"):
                row = _parquet_object(fields, table, "row 0")
                if table == "observations_v2":
                    provider.to_record(row)
                else:
                    provider.to_score_update(row)

    def test_arrow_binary_fields_are_checked_before_string_conversion(self):
        key = "exports/project/observations_v2/export.parquet"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "export.parquet"

            def read(**fields):
                pq.write_table(pa.table({"id": ["ob-root"], **fields}), path)
                manifest = {
                    "version": 1, "projectId": "project",
                    "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW + timedelta(hours=1))},
                    "files": [{"key": key, "table": "observations_v2", "format": "parquet", "rowCount": 1,
                               "sizeBytes": path.stat().st_size}],
                }
                provider = LangfuseManifestProvider(
                    SourceSpec(), "exports/project/manifests/export.json", manifest, {key: path}.__getitem__,
                )
                row = provider.fetch_traces(None, None).items[0]
                provider.map_trace([provider.trace_object(row)])
                return row

            for fields in [
                {"provided_model_name": [b"private"]},
                {"metadata": [{"model": b"private"}]},
                {"metadata": pa.array([[("model", b"private")]], type=pa.map_(pa.string(), pa.binary()))},
                {"metadata": pa.array([[(b"foo", "a"), (b"bar", "b")]], type=pa.map_(pa.binary(), pa.string()))},
                {"input": [b"private"]},
                {"output": [{"role": "assistant", "content": "answer", "reasoning_content": b"private"}]},
                {"output": [{"role": "assistant", "content": "answer", "reasoning": b"private"}]},
                {"input": [{"role": "user", "content": [{"type": "text", "text": b"private"}]}]},
                {"output": [{"role": "assistant", "content": [{"type": "image_url", "image_url": b"private"}]}]},
                {"input": [{"role": "assistant", "tool_calls": [{"function": {"arguments": b"private"}}]}]},
                {"session_id": [b"private"]},
                {"scores": [{"accuracy": b"private"}]},
            ]:
                with self.assertRaisesRegex(InvalidManifestError, "Binary .* (at row 0|selected Langfuse observation)") as error:
                    read(**fields)
                self.assertNotIn("private", str(error.exception))

            self.assertEqual(read(metadata=[{"photo": b"abc"}])["metadata"], {"photo": "<3 bytes omitted>"})
            mixed = [{"type": "text", "text": "keep"}, {"type": "image", "data": b"unused"}]
            row = read(input=[{"messages": [{"role": "user", "content": mixed}]}],
                       output=[{"role": "assistant", "content": mixed}])
            self.assertEqual(LangfuseProvider().to_record(row)["messages"], [
                {"role": "user", "content": "keep"}, {"role": "assistant", "content": "keep"},
            ])
            self.assertEqual(row["output"]["content"][1]["data"], "<6 bytes omitted>")
            row = read(input=["question"], output=["answer"], attachment=[b"private"])
            self.assertEqual(row["attachment"], "<7 bytes omitted>")
            self.assertEqual(row["output"], "answer")
            self.assertEqual(read(model=["keep"], provided_model_name=[b"unused"])["model"], "keep")
            shadowed = read(sessionId=["keep"], session_id=[b"unused"])
            self.assertEqual(shadowed["sessionId"], "keep")
            self.assertNotIn("session_id", shadowed)
            duplicate = pa.array([[("tag", b"a"), ("tag", b"bc")]], type=pa.map_(pa.string(), pa.binary()))
            self.assertEqual(dict(read(metadata=duplicate)["metadata"]), {"tag": "<2 bytes omitted>"})

    def test_replaying_a_failed_manifest_page_cannot_skip_retained_binary_media(self):
        key = "exports/project/observations_v2/export.parquet"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "export.parquet"
            pq.write_table(pa.table({
                "id": ["first", "second"],
                "input": [{"role": "user", "content": [{"type": "text", "text": "ok"}]},
                          {"role": "user", "content": [{"type": "image_url", "image_url": b"private"}]}],
            }), path)
            manifest = {
                "version": 1, "projectId": "project",
                "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW + timedelta(hours=1))},
                "files": [{"key": key, "table": "observations_v2", "format": "parquet", "rowCount": 2,
                           "sizeBytes": path.stat().st_size}],
            }
            provider = LangfuseManifestProvider(
                SourceSpec(), "exports/project/manifests/export.json", manifest, {key: path}.__getitem__,
            )
            provider.page_size = 1
            first = provider.fetch_traces(None, None)
            self.assertEqual([item["id"] for item in first.items], ["first"])
            self.assertIsNotNone(first.cursor)
            self.assertIsNone(first.resume)
            for attempt in range(2):
                with self.subTest(attempt=attempt), self.assertRaisesRegex(InvalidManifestError, "at row 1"):
                    page = provider.fetch_traces(None, first.cursor)
                    provider.map_trace([provider.trace_object(row) for row in page.items])

    def test_unused_attachment_does_not_break_a_decimal_message(self):
        from grad_trainer.providers.langfuse_manifest import _parquet_object

        nested = {"message": {"amount": Decimal("1.20")}, "attachment": b"unused"}
        raw = _parquet_object({"input": nested}, "observations_v2", "row 1")
        self.assertEqual(raw["input"], {"message": {"amount": "1.20"}, "attachment": "<6 bytes omitted>"})

    def test_arrow_maps_and_decimal_usage_in_parquet_exports(self):
        prefix = "exports/project"
        key = f"{prefix}/observations_v2/export.parquet"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "export.parquet"
            pq.write_table(pa.table({
                "id": ["ob-root"], "trace_id": ["trace"], "project_id": ["project"], "type": ["GENERATION"],
                "start_time": [NOW], "is_root_observation": [True], "provided_model_name": ["model"], "input": ["prompt"],
                "usage_details": pa.array([[('input', 21), ('output', 9)]], type=pa.map_(pa.string(), pa.int64())),
                "total_cost": pa.array([Decimal("0.001")], type=pa.decimal128(8, 3)),
            }), path)
            manifest = {
                "version": 1, "projectId": "project",
                "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW + timedelta(hours=1))},
                "files": [{"key": key, "table": "observations_v2", "format": "parquet", "rowCount": None,
                           "sizeBytes": path.stat().st_size}],
            }
            provider = LangfuseManifestProvider(SourceSpec(), f"{prefix}/manifests/export.json", manifest, {key: path}.__getitem__)
            raw = provider.fetch_traces(None, None).items[0]
            record = provider.map_objects([provider.trace_object(raw)])
            self.assertEqual(record["metrics"]["input_tokens"], 21)
            self.assertEqual(record["metrics"]["output_tokens"], 9)
            self.assertEqual(record["metrics"]["cost_usd"], 0.001)
            self.assertEqual(record["raw"]["objects"][0]["payload"], raw)

    def test_enriched_export_resumes_and_maps_through_the_api_mapper(self):
        key = "exports/project/manifests/2026-11-27T13-00-00.json"
        data = {
            "observations_v2": [
                {"id": "ob-root", "trace_id": "trace", "project_id": "project", "type": "GENERATION", "start_time": iso(NOW),
                 "updated_at": iso(NOW), "is_root_observation": True, "provided_model_name": "candidate", "input": "Question", "output": "Answer",
                 "usage_details": {"input": 21, "output": 9}, "total_cost": 0.001},
                {"id": "child", "trace_id": "trace", "project_id": "project", "type": "TOOL", "is_root_observation": False,
                 "start_time": iso(NOW), "parent_observation_id": "ob-root", "args": {"q": "Question"}},
            ],
            "scores": [{"id": "score", "trace_id": "trace", "project_id": "project", "data_type": "NUMERIC", "name": "review",
                        "value": 0.4, "timestamp": iso(NOW), "updated_at": iso(NOW)}],
        }
        with TemporaryDirectory() as directory:
            paths = {}
            files = []
            for table, rows in data.items():
                path = Path(directory) / f"{table}.jsonl.gz"
                path.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode()))
                file_key = f"exports/project/{table}/2026-11-27T13-00-00.jsonl.gz"
                paths[file_key] = path
                files.append({"key": file_key, "table": table, "format": "jsonl-gzip", "sizeBytes": path.stat().st_size, "rowCount": len(rows)})
            manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW + timedelta(hours=1))}, "files": files}
            p = LangfuseManifestProvider(SourceSpec(), key, manifest, paths.__getitem__)
            p.page_size = 1
            first = p.fetch_traces(None, None)
            self.assertEqual(first.items, data["observations_v2"][:1])
            self.assertIsNone(first.resume)
            self.assertIsNotNone(first.cursor)
            resumed = LangfuseManifestProvider(SourceSpec(), key, manifest, paths.__getitem__)
            rest = resumed.fetch_traces(None, first.cursor)
            self.assertEqual(rest.items, data["observations_v2"][1:])
            self.assertIsNotNone(rest.resume)
            self.assertEqual(resumed.fetch_traces(rest.resume, None).items, [])

            feedback = resumed.fetch_scores(None, None)
            mapped = resumed.map_objects([*map(resumed.trace_object, first.items + rest.items), resumed.score_object(feedback.items[0])])
            api = LangfuseProvider()
            self.assertEqual(mapped["id"], api.record_id("trace", project="project"))
            self.assertEqual(mapped["metrics"]["cost_usd"], 0.001)
            self.assertEqual(mapped["scores"], {"review": 0.4})
            self.assertEqual([obj.payload for obj in read_objects(mapped["raw"]) if obj.id == "child"], data["observations_v2"][1:])

            wrong_size = {**manifest, "files": [{**files[0], "sizeBytes": 1}, files[1]]}
            invalid = LangfuseManifestProvider(SourceSpec(), key, wrong_size, paths.__getitem__)
            with self.assertRaisesRegex(SourceAPIChangedError, "differs from the completed manifest"):
                invalid.fetch_traces(None, None)

            manifest_path = Path(directory) / "fixture-manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            paths[key] = manifest_path
            claim = {
                "kind": "provider", "provider": "langfuse", "dataset_version": 0, "source_id": "source",
                "watermark": {"format": 2, "traces": iso(NOW), "scores": iso(NOW)},
                "manifest": {"key": key, "upload_id": "fixture", "download_url": key, "size_bytes": manifest_path.stat().st_size,
                             "files": [{"key": file["key"], "upload_id": f"fixture-{file['table']}", "download_url": file["key"],
                                        "size_bytes": file["sizeBytes"]} for file in files]},
            }
            downloads = []

            def download(url, destination):
                downloads.append(url)
                shutil.copyfile(paths[url], destination)

            def lookup(*_):
                return {"records": [], "cursor": None}

            records = []
            for attempt, watermark in enumerate((claim["watermark"], None)):
                work = Path(directory) / f"work-{attempt}"
                work.mkdir()
                summary = run({**claim, "watermark": published if watermark is None else watermark}, None,
                              emit_batch=records.extend, workdir=work, source_records=lookup, manifest_download=download)
                if attempt == 0:
                    published = summary.watermark
                    self.assertEqual(published["traces"], claim["watermark"]["traces"])
                    self.assertEqual(published["scores"], claim["watermark"]["scores"])
                    self.assertIn("manifest_traces", published)
                    self.assertEqual(summary.records, 1, summary.errors)
                    self.assertEqual(summary.traces, 1)
                    self.assertEqual(records[0]["metrics"]["cost_usd"], 0.001)
                else:
                    self.assertEqual(summary.records, 0)
                    self.assertEqual(summary.watermark, published)
            self.assertEqual(downloads.count(key), 2)
            self.assertEqual([url for url in downloads if url != key], [file["key"] for file in files])

            cancelled = Path(directory) / "cancelled"
            cancelled.mkdir()
            downloads.clear()
            records.clear()

            def check_stop():
                if len(downloads) > 1:
                    raise RuntimeError("lease lost after staging first file")

            with self.assertRaisesRegex(RuntimeError, "lease lost"):
                run(claim, None, emit_batch=records.extend, workdir=cancelled, source_records=lookup,
                    manifest_download=download, check_stop=check_stop)

            self.assertEqual(len(downloads), 2)
            self.assertEqual(records, [])

    def test_a_continuation_does_not_reopen_completed_export_files(self):
        with TemporaryDirectory() as directory:
            paths, files = {}, []
            for name, count in (("a", 1), ("b", 2)):
                path = Path(directory) / f"{name}.jsonl"
                rows = [{"id": f"{name}{i}", "trace_id": f"{name}{i}", "project_id": "project", "start_time": iso(NOW)} for i in range(count)]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                key = f"exports/project/observations_v2/{name}.jsonl"
                paths[key] = path
                files.append({"key": key, "table": "observations_v2", "format": "jsonl-raw", "rowCount": count, "sizeBytes": path.stat().st_size})
            manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)}, "files": files}
            opened = []

            def provider():
                p = LangfuseManifestProvider(SourceSpec(), "exports/project/manifests/m.json", manifest, lambda key: opened.append(key) or paths[key])
                p.page_size = 1
                return p

            cursor, ids, per_page = None, [], []
            for _ in range(3):
                opened.clear()
                page = provider().fetch_traces(None, cursor)
                ids += [row["id"] for row in page.items]
                per_page.append(list(opened))
                cursor = page.cursor
            self.assertEqual(ids, ["a0", "b0", "b1"])
            self.assertEqual(per_page[1:], [[files[1]["key"]]] * 2)
            self.assertIsNone(provider().fetch_traces(None, cursor).cursor)
            legacy = json.dumps({**json.loads(cursor), "offset": 2, "file": None})
            self.assertEqual([row["id"] for row in provider().fetch_traces(None, legacy).items], ["a0"])

    def test_a_continuation_reads_a_file_to_its_end_before_passing_it(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "a.jsonl"
            rows = [{"id": f"a{i}", "trace_id": f"a{i}", "project_id": "project", "start_time": iso(NOW)} for i in range(2)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            key = "exports/project/observations_v2/a.jsonl"
            files = [{"key": key, "table": "observations_v2", "format": "jsonl-raw", "rowCount": 1, "sizeBytes": path.stat().st_size}]
            manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)}, "files": files}

            def provider():
                p = LangfuseManifestProvider(SourceSpec(), "exports/project/manifests/m.json", manifest, {key: path}.__getitem__)
                p.page_size = 1
                return p

            first = provider().fetch_traces(None, None)
            self.assertEqual([row["id"] for row in first.items], ["a0"])
            with self.assertRaisesRegex(SourceAPIChangedError, "row count differs"):
                provider().fetch_traces(None, first.cursor)

    def test_non_finite_numbers_in_provider_objects_become_null(self):
        from grad_trainer.providers.raw import ProviderObject

        payload = {"total_cost": float("nan"), "usage": [float("inf"), 1.0], "nested": {"x": float("-inf")}}
        obj = ProviderObject.create(provider="langfuse", project="p", trace_id="t", kind="observation", object_id="o",
                                    revision=None, payload=payload)
        self.assertEqual(obj.payload, {"total_cost": None, "usage": [None, 1.0], "nested": {"x": None}})
        json.dumps(obj.to_wire(), allow_nan=False)

    def test_manifest_scores_add_to_the_api_score_of_the_same_revision(self):
        from grad_trainer.providers.raw import merge_objects

        manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)},
                    "files": [{"key": "exports/project/observations_v2/a.jsonl", "table": "observations_v2", "format": "jsonl-raw",
                               "rowCount": 0, "sizeBytes": 0}]}
        export = LangfuseManifestProvider(SourceSpec(), "exports/project/manifests/m.json", manifest, lambda key: None)
        api_score = LangfuseProvider().score_object(score("score", "NUMERIC", 0.4, comment="api only", authorUserId="u1"))
        file_score = export.score_object({"id": "score", "trace_id": "trace", "project_id": "project", "name": "review",
                                          "data_type": "NUMERIC", "value": 0.4, "timestamp": iso(NOW), "updated_at": iso(NOW)})
        self.assertEqual(api_score.revision, file_score.revision)
        (merged,) = merge_objects([api_score], [file_score])
        self.assertEqual((merged.payload["comment"], merged.payload["authorUserId"], merged.payload["dataType"]),
                         ("api only", "u1", "NUMERIC"))
        self.assertNotIn("data_type", merged.payload)

    def test_a_corrupt_export_file_of_the_declared_size_is_an_invalid_manifest(self):
        rows = gzip.compress(b'{"id": "a", "trace_id": "a", "project_id": "project"}\n' * 50)
        for name, body in (("truncated", rows[:-12]), ("garbled", rows[:10] + b"\xff" * (len(rows) - 10))):
            with self.subTest(name), TemporaryDirectory() as directory:
                path = Path(directory) / "a.jsonl.gz"
                path.write_bytes(body)
                key = "exports/project/observations_v2/a.jsonl.gz"
                manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)},
                            "files": [{"key": key, "table": "observations_v2", "format": "jsonl-gzip", "rowCount": 50,
                                       "sizeBytes": path.stat().st_size}]}
                p = LangfuseManifestProvider(SourceSpec(), "exports/project/manifests/m.json", manifest, {key: path}.__getitem__)
                with self.assertRaisesRegex(SourceAPIChangedError, "corrupt"):
                    p.fetch_traces(None, None)

    def test_gradiated_feedback_keeps_its_score_id_across_revisions(self):
        from grad_trainer.providers.gradiated import GradiatedProvider
        from grad_trainer.providers.raw import merge_objects

        p = GradiatedProvider()
        row = {"type": "score", "trace_id": "t", "name": "review", "value": 0.2, "updated_at": iso(NOW), "score_id": "s1"}
        first = p.score_object(row)
        edited = p.score_object({**row, "value": 0.9, "updated_at": iso(NOW + timedelta(minutes=1))})
        self.assertEqual((first.id, edited.id), ("s1", "s1"))
        self.assertEqual(merge_objects([first], [edited]), [edited])
        record = p.map_objects([p.trace_object({"type": "trace", "trace_id": "t", "messages": [{"role": "user", "content": "q"}]}),
                                first, edited])
        self.assertEqual(record["scores"], {"review": 0.9})
        self.assertEqual(LangfuseProvider().score_object(score("ls", "NUMERIC", 1)).id, "ls")

    def test_a_field_limited_export_updates_the_api_spelling_of_a_field(self):
        from grad_trainer.providers.raw import merge_objects

        api = LangfuseProvider().trace_object(root(totalCost=0.001))
        manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)},
                    "files": [{"key": "exports/project/observations_v2/a.jsonl", "table": "observations_v2", "format": "jsonl-raw",
                               "rowCount": 0, "sizeBytes": 0}]}
        export = LangfuseManifestProvider(SourceSpec(), "exports/project/manifests/m.json", manifest, lambda key: None)
        row = {"id": "ob-root", "trace_id": "trace", "project_id": "project", "start_time": iso(NOW), "updated_at": iso(NOW),
               "total_cost": 0.002, "export_only": 1}
        (merged,) = merge_objects([api], [export.trace_object(row)])
        self.assertEqual((merged.payload["totalCost"], merged.payload["export_only"]), (0.002, 1))
        self.assertNotIn("total_cost", merged.payload)
        self.assertEqual(LangfuseProvider().map_objects([merged])["metrics"]["cost_usd"], 0.002)

    def test_an_unreadable_parquet_export_is_an_invalid_manifest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "a.parquet"
            path.write_bytes(b"PAR1" + b"\0" * 64 + b"PAR1")
            key = "exports/project/observations_v2/a.parquet"
            manifest = {"version": 1, "projectId": "project", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)},
                        "files": [{"key": key, "table": "observations_v2", "format": "parquet", "rowCount": 1,
                                   "sizeBytes": path.stat().st_size}]}
            p = LangfuseManifestProvider(SourceSpec(), "exports/project/manifests/m.json", manifest, {key: path}.__getitem__)
            with self.assertRaises(InvalidManifestError):
                p.fetch_traces(None, None)
        with self.assertRaises(InvalidManifestError):
            run({"kind": "provider", "provider": "langfuse", "manifest": {"key": "k", "files": []}}, None,
                emit_batch=lambda _: None, workdir=Path("."))

    def test_api_and_export_objects_without_a_project_share_the_keys_project_record(self):
        fixture = LangfuseFixture()
        with FakeProviderServer(fixture) as server:
            api = LangfuseProvider(SourceSpec(host=server.url, secret=fixture.secret, project_scope="integration-1"),
                                   policy=EgressPolicy(allow=(ipaddress.ip_network("127.0.0.0/8"),)), sleep=lambda _: None)
            feedback = api.score_object({"id": "s", "subject": {"kind": "trace", "id": "t"}, "name": "review",
                                         "dataType": "NUMERIC", "value": 1, "timestamp": iso(NOW)})
            self.assertEqual(feedback.project, "proj")
            self.assertEqual(api.score_object({"id": "s2", "projectId": "proj", "subject": {"kind": "trace", "id": "t"}}).project, "proj")
            self.assertEqual([r.path for r in server.requests].count("/api/public/projects"), 1, "resolved once")
        manifest = {"version": 1, "projectId": "proj", "window": {"minTimestamp": iso(NOW), "maxTimestamp": iso(NOW)},
                    "files": [{"key": "exports/proj/observations_v2/a.jsonl", "table": "observations_v2", "format": "jsonl-raw",
                               "rowCount": 0, "sizeBytes": 0}]}
        export = LangfuseManifestProvider(SourceSpec(host=server.url), "exports/proj/manifests/m.json", manifest, lambda key: None)
        row = export.trace_object({"id": "root", "trace_id": "t", "start_time": iso(NOW), "input": "q", "output": "a"})
        self.assertEqual(export.record_id("t", project=row.project), api.record_id("t", project=feedback.project))

    def test_a_merge_sync_fails_when_the_langfuse_project_is_unknown(self):
        from grad_trainer.errors import SourceUnreachableError
        from grad_trainer.providers.merge_sync import MergeSync

        for projects in ({"data": []}, SourceAPIChangedError("HTTP 500")):
            class Http:
                def get(self, path, **params):
                    if path == "/api/public/projects":
                        if isinstance(projects, Exception):
                            raise projects
                        return projects
                    if path.endswith("/observations"):
                        return {"data": [{"id": "root", "traceId": "t", "startTime": iso(NOW), "input": "q", "output": "a"}]}
                    return {"data": []}

            p = LangfuseProvider(SourceSpec(project_scope="integration-1"))
            p.__dict__["http"] = Http()
            with self.subTest(projects=projects), TemporaryDirectory() as directory:
                sync = MergeSync(p, {"source_id": "s", "from": iso(NOW - timedelta(hours=1)), "to": iso(NOW + timedelta(hours=1))},
                                 lambda *_: {"records": [], "cursor": None}, lambda _: None, Path(directory))
                with self.assertRaisesRegex(SourceUnreachableError, "project"):
                    sync.run()
