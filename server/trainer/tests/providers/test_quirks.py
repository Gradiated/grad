"""Provider-specific quirks the shared contract does not cover."""

from __future__ import annotations

import ipaddress
import os
import json
import unittest
from datetime import timedelta
from typing import Any
from unittest import mock

from fixtures.provider_server import FakeProviderServer
from fixtures.providers import BraintrustFixture, LangfuseFixture, LangSmithFixture, PostHogFixture
from fixtures.providers.base import NOW, iso

from grad_trainer.errors import SourceAPIChangedError, SourceAuthError, SourceUnavailableError
from grad_trainer.import_runner import detect_source, normalize_traces, parse_row
from grad_trainer.providers import PROVIDERS, SourceSpec, SyncEngine, build_provider
from grad_trainer.providers.braintrust import BraintrustProvider
from grad_trainer.providers.gradiated import GradiatedProvider
from grad_trainer.providers.http import EgressPolicy, _PinnedHTTPSConnection
from grad_trainer.providers.langfuse import LangfuseProvider
from grad_trainer.providers.langsmith import LangSmithProvider
from grad_trainer.providers.posthog import PostHogProvider
from grad_trainer.records import merge_records

LOOPBACK = EgressPolicy(allow=(ipaddress.ip_network("127.0.0.0/8"),))


class Served(unittest.TestCase):
    def serve(self, fixture: Any, *, traces: int = 2) -> tuple[Any, FakeProviderServer]:
        server = FakeProviderServer(fixture).__enter__()
        self.addCleanup(server.__exit__)
        for i in range(traces):
            fixture.add_trace(i, NOW - timedelta(hours=1) + timedelta(minutes=i))
        return fixture, server

    def provider(self, fixture: Any, server: FakeProviderServer, **source: Any) -> Any:
        spec = {"provider": fixture.name, "host": server.url, "secret": fixture.secret, "project": fixture.project, **source}
        return build_provider(spec, policy=LOOPBACK, sleep=lambda _s: None)

    def sync(self, provider: Any, watermark: Any = None, now: Any = NOW) -> tuple[list[dict], Any]:
        batches: list[list[dict]] = []
        result = SyncEngine(provider, emit_batch=batches.append, now=lambda: now).run(watermark)
        return [r for b in batches for r in b], result


class LangfuseQuirks(Served):
    def test_secret_must_be_a_key_pair(self) -> None:
        with self.assertRaisesRegex(SourceAuthError, "PUBLIC_KEY:SECRET_KEY"):
            LangfuseProvider(SourceSpec(secret="sk-lf-only")).http  # noqa: B018

    def test_edited_score_with_an_old_timestamp_lands_through_the_rescan_window(self) -> None:
        fx, server = self.serve(LangfuseFixture())
        fx.add_score("tr-0", "resolved", 1.0, NOW - timedelta(minutes=35))
        first, wm = self.sync(self.provider(fx, server))
        fx.scores[0].update(value=0.0, updatedAt=iso(NOW + timedelta(minutes=5)))  # edited later, same timestamp
        # The re-scan window (GRAD_SOURCES_RESCAN_SECONDS, 1 h) still reaches its timestamp.
        second, _ = self.sync(self.provider(fx, server), wm.watermark, now=NOW + timedelta(minutes=20))
        merged = {r["id"]: r for r in merge_records(first + second)}
        self.assertEqual(merged["tr-0"]["scores"], {"resolved": 0.0})

    def test_feedback_is_re_read_over_a_bounded_window(self) -> None:
        from grad_trainer.providers.base import RESCAN_WINDOW

        self.assertEqual(RESCAN_WINDOW, timedelta(hours=1))
        fx, server = self.serve(LangfuseFixture())
        self.sync(self.provider(fx, server), {"traces": iso(NOW - timedelta(days=3)), "scores": iso(NOW - timedelta(days=3))})
        since = [r.arg("fromTimestamp") for r in server.requests if r.path == "/api/public/v3/scores"]
        self.assertEqual(since, [iso(NOW - timedelta(days=3))], "an older watermark is used as is")
        server.requests.clear()
        # A recent watermark: one window back, not the 7 days it used to be.
        later = NOW + timedelta(minutes=5)
        self.sync(self.provider(fx, server), {"traces": iso(NOW), "scores": iso(NOW)}, now=later)
        since = [r.arg("fromTimestamp") for r in server.requests if r.path == "/api/public/v3/scores"]
        self.assertEqual(since, [iso(later - RESCAN_WINDOW)])
        # Re-scanned under 15 min ago (GRAD_SOURCES_RESCAN_EVERY_SECONDS): scores from the watermark.
        server.requests.clear()
        _, result = self.sync(self.provider(fx, server), {"traces": iso(NOW), "scores": iso(NOW), "rescanned": iso(NOW)}, now=later)
        since = [r.arg("fromTimestamp") for r in server.requests if r.path == "/api/public/v3/scores"]
        self.assertEqual((since, result.watermark["rescanned"]), ([iso(NOW)], iso(NOW)))

    def test_requests_per_minute_can_be_raised_for_a_bigger_plan(self) -> None:
        fx, server = self.serve(LangfuseFixture())
        self.assertEqual(self.provider(fx, server).http.requests_per_minute, 30)
        with mock.patch.dict(os.environ, {"GRAD_SOURCES_LANGFUSE_REQUESTS_PER_MINUTE": "1000"}):
            self.assertEqual(self.provider(fx, server).http.requests_per_minute, 1000)

    def test_score_types(self) -> None:
        p = LangfuseProvider()
        obs = {"subject": {"kind": "observation", "id": "o1", "traceId": "t1"}, "updatedAt": "2026-11-27T10:00:00Z"}
        self.assertEqual(p.to_score_update({**obs, "name": "ok", "dataType": "BOOLEAN", "value": True}).scores, {"ok": 1.0})
        fix = p.to_score_update({**obs, "name": "fix", "dataType": "CORRECTION", "value": "Billing > Invoices"})
        self.assertEqual((fix.trace_id, fix.expected_output, fix.scores), ("t1", "Billing > Invoices", {}))
        self.assertIsNone(p.to_score_update({**obs, "name": "c", "dataType": "CATEGORICAL", "value": "good"}))
        self.assertIsNone(p.to_score_update({"subject": {"kind": "session", "id": "s"}, "name": "n", "value": 1}))
        self.assertEqual(p.to_score_update({"traceId": "t2", "name": "q", "value": 0.5}).trace_id, "t2")  # v1 export

    def test_v1_trace_export_rows_still_import(self) -> None:
        row = {"id": "lf1", "timestamp": "2026-11-01T00:00:00Z", "sessionId": "s", "input": [{"role": "user", "content": "q"}], "output": "a",
               "scores": [{"name": "quality", "value": 0.9}], "release": "r1", "version": "v9", "tags": ["x"], "metadata": {"model": "m"}}  # fmt: skip
        self.assertEqual(detect_source(row), "langfuse")
        rec = normalize_traces([row])[0]
        self.assertEqual((rec["id"], rec["scores"], rec["metadata"]["release"], rec["metadata"]["model"]), ("lf1", {"quality": 0.9}, "r1", "m"))


class LangSmithQuirks(Served):
    def test_project_lookup(self) -> None:
        fx, server = self.serve(LangSmithFixture())
        with self.assertRaisesRegex(SourceUnavailableError, "no tracing project named 'other'"):
            self.sync(self.provider(fx, server, project="other"))
        server.requests.clear()
        self.sync(self.provider(fx, server, project="6f1c1a52-3f0e-4a4e-9b55-3d1d7c4e2a10"))
        self.assertNotIn("/api/v1/sessions", server.paths())

    def test_feedback_offset_paging_and_corrections(self) -> None:
        fx, server = self.serve(LangSmithFixture())
        for n in range(3):
            fx.add_score("tr-0", f"k{n}", 1.0, NOW - timedelta(minutes=30 - n))
        fx.scores[1]["correction"] = {"outputs": {"answer": "fixed"}}
        provider = self.provider(fx, server)
        provider.page_size = 2
        records, _ = self.sync(provider)
        merged = {r["id"]: r for r in merge_records(records)}
        self.assertEqual(merged["tr-0"]["scores"], {"k0": 1.0, "k1": 1.0, "k2": 1.0})
        # The correction's fixed outputs, unwrapped as the logged outputs are: SFT trains on it.
        self.assertEqual(merged["tr-0"]["expected_output"], "fixed")
        offsets = [r.arg("offset") for r in server.requests if r.path == "/api/v1/feedback"]
        self.assertEqual(offsets, ["0", "2"])

    def test_named_outputs_and_structured_corrections(self) -> None:
        from grad_trainer.providers.langsmith import _correction

        provider = build_provider({"provider": "langsmith", "secret": "k"})
        record = provider.to_record({"id": "r1", "inputs": {"question": "q"}, "outputs": {"answer": "a"}})
        self.assertEqual(record["messages"][-1], {"role": "assistant", "content": "a"})
        two = [{"role": "assistant", "content": "x"}, {"role": "assistant", "content": "y"}]
        self.assertEqual(_correction({"outputs": {"messages": two}}), two)
        self.assertEqual(_correction({"outputs": {"answer": "a", "sources": ["s"]}}), '{"answer": "a", "sources": ["s"]}')
        self.assertIsNone(_correction({}))

    def test_thread_comes_from_metadata_not_the_project_session(self) -> None:
        run = {"id": "r1", "session_id": "project-uuid", "inputs": {"q": 1}, "outputs": {"generations": [[{"text": "a"}]]},
               "extra": {"metadata": {"thread_id": "th-1", "ls_model_name": "gpt-x"}}, "feedback_stats": {"correctness": {"avg": 1.0}}}  # fmt: skip
        rec = LangSmithProvider().to_record(run)
        self.assertEqual((rec["session_id"], rec["metadata"]["model"], rec["scores"]), ("th-1", "gpt-x", {"correctness": 1.0}))
        self.assertIsNone(LangSmithProvider().to_score_update({"key": "k", "score": 1}))


    def test_own_filter_expression_is_anded_with_the_rest(self) -> None:
        fx, server = self.serve(LangSmithFixture(), traces=4)
        records, _ = self.sync(self.provider(fx, server, filters={"filter": 'has(tags, "beta")', "name": ["answer"]}))
        self.assertEqual(sorted(r["id"] for r in records), ["tr-1", "tr-3"])
        body = next(r.body for r in server.requests if r.path == "/api/v2/runs/query")
        self.assertEqual(body["filter"], 'and(in(name, ["answer"]), has(tags, "beta"))')

    def test_metrics_and_provider_mapping(self) -> None:
        llm_run = {
            "id": "r-llm",
            "run_type": "llm",
            "inputs": {"messages": [{"role": "user", "content": "hi"}]},
            "outputs": {"answer": "hello"},
            "metadata": {"ls_model_name": "gpt-4o-mini", "ls_provider": "openai"},
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "total_tokens": 25,
            "total_cost": 0.0005,
        }
        rec = LangSmithProvider().to_record(llm_run)
        self.assertEqual(rec["metadata"]["provider"], "openai")
        self.assertEqual(
            rec["metrics"],
            {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25, "cost_usd": 0.0005},
        )
        chain_rec = LangSmithProvider().to_record(
            {**llm_run, "id": "r-chain", "run_type": "chain", "total_cost": "0.000135"}
        )
        self.assertEqual(
            chain_rec["metrics"],
            {"trace_input_tokens": 20, "trace_output_tokens": 5, "trace_total_tokens": 25, "trace_cost_usd": 0.000135},
        )
        # Missing run_type (e.g. JSONL file export) uses trace_* prefix matching Braintrust.
        no_type_run = {k: v for k, v in llm_run.items() if k != "run_type"}
        no_type_rec = LangSmithProvider().to_record(no_type_run)
        self.assertEqual(no_type_rec["metrics"]["trace_input_tokens"], 20)

    def test_min_start_time_respects_langsmith_401_day_limit(self) -> None:
        from grad_trainer.providers.base import parse_time

        fx, server = self.serve(LangSmithFixture(), traces=1)
        self.sync(self.provider(fx, server))
        body = next(r.body for r in server.requests if r.path == "/api/v2/runs/query")
        start = parse_time(body["min_start_time"])
        assert start is not None
        self.assertLessEqual(NOW - start, timedelta(days=400))

        server.requests.clear()
        p_clipped = self.provider(fx, server, filters={"from": "2020-01-01T00:00:00Z"})
        self.sync(p_clipped)
        body2 = next(r.body for r in server.requests if r.path == "/api/v2/runs/query")
        start2 = parse_time(body2["min_start_time"])
        assert start2 is not None
        self.assertLessEqual(NOW - start2, timedelta(days=400))
        self.assertTrue(any("400 days" in n for n in p_clipped.notes))

        # Future `to` filter does not push min_start_time floor into the future.
        p_future = self.provider(fx, server, filters={"to": "2099-01-01T00:00:00Z"})
        p_future.set_sync_window(NOW)
        future_min = parse_time(p_future._min_start_time(None))
        assert future_min is not None
        self.assertLessEqual(future_min, NOW)

        # Unwrapped pre-upgrade cursor restarts cleanly instead of sending a mismatched cursor.
        server.requests.clear()
        p_old_cur = self.provider(fx, server)
        p_old_cur.set_sync_window(NOW)
        p_old_cur.fetch_traces(None, "legacy-raw-cursor")
        q_old = next(r.body for r in server.requests if r.path == "/api/v2/runs/query")
        self.assertNotIn("cursor", q_old)

        # When min_start_time >= max_start_time (e.g. a bounded window already synced), return empty
        # instead of sending an invalid range that LangSmith rejects with HTTP 400.
        server.requests.clear()
        p = self.provider(fx, server, filters={"to": "2026-11-27T11:30:00Z"})
        p.set_sync_window(NOW)
        page = p.fetch_traces("2026-11-27T11:30:00Z", None)
        self.assertEqual(page.items, [])
        self.assertNotIn("/api/v2/runs/query", server.paths())

        # Continuation cursor preserves pinned min_start_time across fresh provider instances,
        # and selects include EXTRA/STATUS/ERROR/END_TIME for raw fidelity.
        fx2, server2 = self.serve(LangSmithFixture(), traces=3)
        ls_a = self.provider(fx2, server2)
        ls_a.page_size = 2
        ls_a.set_sync_window(NOW)
        pg1 = ls_a.fetch_traces(None, None)
        self.assertIsNotNone(pg1.cursor)
        q1 = next(r.body for r in server2.requests if r.path == "/api/v2/runs/query")
        for col in ("STATUS", "ERROR", "END_TIME", "EXTRA"):
            self.assertIn(col, q1["selects"])
        server2.requests.clear()
        ls_b = self.provider(fx2, server2)
        ls_b.page_size = 2
        ls_b.set_sync_window(NOW + timedelta(days=5))
        pg2 = ls_b.fetch_traces(None, pg1.cursor)
        q2 = next(r.body for r in server2.requests if r.path == "/api/v2/runs/query")
        self.assertEqual(q2["min_start_time"], q1["min_start_time"])
        self.assertEqual(len(pg1.items) + len(pg2.items), 3)


class BraintrustQuirks(Served):
    def test_filters_are_quoted_sql(self) -> None:
        fx, server = self.serve(BraintrustFixture())
        self.sync(self.provider(fx, server, filters={"tags": ["it's"], "metadata": {"tier": "a'b", "bad key": "x"}}))
        sql = next(r.body["query"] for r in server.requests if r.path == "/btql")
        self.assertIn("tags IN ('it''s')", sql)
        self.assertIn("metadata.tier = 'a''b'", sql)
        self.assertNotIn("bad key", sql, "a key that isn't an identifier is applied after fetching only")

    def test_project_is_required_and_resolved_by_name(self) -> None:
        fx, server = self.serve(BraintrustFixture())
        with self.assertRaisesRegex(SourceUnavailableError, "needs a project"):
            self.sync(self.provider(fx, server, project=None))
        with self.assertRaisesRegex(SourceUnavailableError, "no project named 'nope'"):
            self.sync(self.provider(fx, server, project="nope"))
        server.requests.clear()
        self.sync(self.provider(fx, server, project="1b2c3d4e-5f60-4a7b-8c9d-0e1f2a3b4c5d"))
        self.assertNotIn("/v1/project", server.paths())

    def test_watermark_must_be_an_xact_id(self) -> None:
        fx, server = self.serve(BraintrustFixture())
        with self.assertRaises(SourceAPIChangedError):
            self.sync(self.provider(fx, server), {"traces": "1' OR 1=1 --"})

    def test_expected_from_feedback_becomes_expected_output(self) -> None:
        rec = BraintrustProvider().to_record({"id": "b1", "input": "q", "output": "a", "expected": "right", "metadata": {"session_id": "s"}})
        self.assertEqual((rec["expected_output"], rec["session_id"]), ("right", "s"))


class PostHogQuirks(Served):
    def test_project_must_be_numeric(self) -> None:
        fx, server = self.serve(PostHogFixture())
        for project, message in ((None, "needs a project"), ("@current", "numeric project id")):
            with self.assertRaisesRegex(SourceUnavailableError, message):
                self.sync(self.provider(fx, server, project=project))

    def test_survey_responses(self) -> None:
        p = PostHogProvider()
        base = {"created_at": "2026-11-27T10:00:00Z", "properties": {"$ai_trace_id": "t", "$survey_id": "srv"}}
        score = lambda **props: p.to_score_update({**base, "properties": {**base["properties"], **props}}).scores  # noqa: E731
        # posthog-js lists the questions: the first is the LLM feedback survey's thumbs question.
        questions = [{"id": "q-thumbs", "question": "Was this helpful?"}, {"id": "q-why", "question": "What went wrong?"}]
        self.assertEqual(score(**{"$survey_questions": questions, "$survey_response": 2, "$survey_response_q-thumbs": 2, "$survey_response_q-why": "hedgehogs"}), {"thumbs": 0.0})
        self.assertEqual(score(**{"$survey_questions": json.dumps(questions), "$survey_response_q-thumbs": "1"}), {"thumbs": 1.0})
        # A manual capture (docs: user-feedback/manual-event-capture): the only numeric answer.
        self.assertEqual(score(**{"$survey_response_0193": 1, "$survey_response_0194": "great"}), {"thumbs": 1.0})
        self.assertEqual(score(**{"$survey_response": 2}), {"thumbs": 0.0})
        # A 2 on a rating scale is not a thumbs down: other answers keep their value by question id.
        rating = [{"id": "q-thumbs"}, {"id": "q-stars"}]
        self.assertEqual(score(**{"$survey_questions": rating, "$survey_response_q-thumbs": 1, "$survey_response_q-stars": 2}), {"thumbs": 1.0, "q-stars": 2.0})
        self.assertEqual(score(**{"$survey_response_a": 2, "$survey_response_b": 4}), {"a": 2.0, "b": 4.0})
        self.assertEqual(score(**{"$survey_questions": rating, "$survey_response_q-thumbs": 4}), {"q-thumbs": 4.0})
        self.assertEqual(score(**{"$survey_response": 0.5}), {"srv": 0.5})
        self.assertIsNone(p.to_score_update({"properties": {"$survey_response_x": 1}}))
        self.assertIsNone(p.to_score_update({**base, "properties": {"$ai_trace_id": "t", "$survey_response_x": "meh"}}))

    def test_a_trace_is_its_latest_generation(self) -> None:
        fx, server = self.serve(PostHogFixture(), traces=1)
        fx.traces.append({**fx.traces[0], "uuid": "evt-later", "timestamp": iso(NOW - timedelta(minutes=30)),
                          "properties": {**fx.traces[0]["properties"], "$ai_output_choices": [{"role": "assistant", "content": "final"}]}})  # fmt: skip
        records, _ = self.sync(self.provider(fx, server))
        merged = merge_records(records)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["messages"][-1]["content"], "final")

    def test_filters_are_quoted_hogql(self) -> None:
        fx, server = self.serve(PostHogFixture())
        self.sync(self.provider(fx, server, filters={"model": ["m-'1"], "to": "2026-11-27T11:30:00Z"}))
        sql = next(r.body["query"]["query"] for r in server.requests if "$ai_generation" in r.body["query"]["query"])
        self.assertIn("coalesce(nullIf(model, ''), properties.$ai_model) IN ('m-\\'1')", sql)
        self.assertIn("timestamp < '2026-11-27 11:30:00.000000'", sql)

    def test_unexpected_response_shape_is_typed(self) -> None:
        fx, server = self.serve(PostHogFixture())
        fx.respond = lambda req: (200, {"error": "nope"}, {})
        with self.assertRaisesRegex(SourceAPIChangedError, "results"):
            self.sync(self.provider(fx, server))

    def test_ai_events_columns_force_blocking_and_events_fallback(self) -> None:
        from grad_trainer.providers.raw import merge_objects

        # 1. PostHog Cloud moves $ai_input/$ai_output_choices out of events.properties into posthog.ai_events columns.
        ai_row = {
            "uuid": "evt-ai-1",
            "event": "$ai_generation",
            "timestamp": "2026-12-09T17:28:10Z",
            "distinct_id": "user-1",
            "trace_id": "tr-ai-1",
            "session_id": "sess-1",
            "span_name": "answer",
            "model": "gpt-4o-mini",
            "provider": "openai",
            "input_tokens": 35,
            "output_tokens": 12,
            "total_tokens": 0,  # ClickHouse default 0 should derive 35 + 12 = 47
            "total_cost_usd": 0.00071,
            "latency": 0.42,
            "input": json.dumps([{"role": "user", "content": "Capital of France?"}]),
            "output_choices": "[]",  # empty choices should fall back to output
            "output": json.dumps([{"role": "assistant", "content": "Paris."}]),
            "properties": "",  # empty properties must not leak raw columns into metadata
        }
        self.assertEqual(detect_source(ai_row), "posthog")
        rec = normalize_traces([ai_row])[0]
        self.assertEqual(rec["id"], "tr-ai-1")
        self.assertEqual(rec["session_id"], "sess-1")
        self.assertEqual(rec["messages"], [{"role": "user", "content": "Capital of France?"}, {"role": "assistant", "content": "Paris."}])
        self.assertEqual(rec["metadata"]["provider"], "openai")
        self.assertEqual(rec["metadata"]["model"], "gpt-4o-mini")
        self.assertNotIn("input", rec["metadata"])
        self.assertNotIn("output", rec["metadata"])
        self.assertEqual(
            rec["metrics"],
            {"input_tokens": 35.0, "output_tokens": 12.0, "total_tokens": 47.0, "cost_usd": 0.00071, "latency_s": 0.42},
        )

        # 2. An ai_events row with messages supersedes a previously-stored events row even when
        # created_at > timestamp, while an empty ai_events row does not overwrite stored messages.
        p = PostHogProvider()
        old_events_obj = p.trace_object({
            "uuid": "evt-ai-1",
            "event": "$ai_generation",
            "timestamp": "2026-12-09T17:28:10Z",
            "created_at": "2026-12-09T17:46:10Z",
            "distinct_id": "user-1",
            "properties": json.dumps({"$ai_trace_id": "tr-ai-1"}),
        })
        new_ai_obj = p.trace_object(ai_row)
        assert old_events_obj is not None and new_ai_obj is not None
        merged_objs = merge_objects([old_events_obj], [new_ai_obj])
        repaired = p.map_objects(merged_objs)
        assert repaired is not None
        self.assertEqual(len(repaired["messages"]), 2)

        old_with_msgs = p.trace_object({
            "uuid": "evt-ai-2",
            "event": "$ai_generation",
            "timestamp": "2026-12-09T17:28:10Z",
            "created_at": "2026-12-09T17:46:10Z",
            "properties": json.dumps({
                "$ai_trace_id": "tr-ai-2",
                "$ai_input": [{"role": "user", "content": "hi"}],
                "$ai_output_choices": [{"role": "assistant", "content": "hello"}],
            }),
        })
        empty_ai_obj = p.trace_object({**ai_row, "uuid": "evt-ai-2", "trace_id": "tr-ai-2", "input": "", "output": "", "output_choices": ""})
        assert old_with_msgs is not None and empty_ai_obj is not None
        preserved = p.map_objects(merge_objects([old_with_msgs], [empty_ai_obj]))
        assert preserved is not None
        self.assertEqual(len(preserved["messages"]), 2)

        # Flat JSONL upload with top-level $ai_* fields (even with properties: null or raw input/output
        # columns) imports cleanly without leaking raw prompts into metadata.
        flat_row = {
            "event": "$ai_generation",
            "properties": None,
            "$ai_trace_id": "tr-flat-1",
            "$ai_model": "gpt-4o-mini",
            "$ai_input": [{"role": "user", "content": "ping"}],
            "$ai_output_choices": [{"role": "assistant", "content": "pong"}],
            "$ai_input_tokens": 0,
            "$ai_output_tokens": 0,
            "input": "raw-prompt-must-not-leak",
            "custom_tag": "keep-me",
        }
        self.assertEqual(detect_source(flat_row), "posthog")
        flat_rec = normalize_traces([flat_row])[0]
        self.assertEqual(flat_rec["id"], "tr-flat-1")
        self.assertEqual(len(flat_rec["messages"]), 2)
        self.assertEqual(flat_rec["metadata"].get("custom_tag"), "keep-me")
        self.assertNotIn("input", flat_rec["metadata"])
        self.assertEqual(flat_rec["metrics"], {"input_tokens": 0.0, "output_tokens": 0.0, "total_tokens": 0.0})

        # Empty posthog.ai_events table on self-hosted falls back to legacy events with $ai_input.
        fx3, server3 = self.serve(PostHogFixture(), traces=1)
        fx3.legacy_traces = list(fx3.traces)
        orig3 = fx3.respond

        def empty_ai_events(req: Any) -> tuple[int, Any, dict[str, str]]:
            if "FROM posthog.ai_events" in req.body["query"]["query"]:
                return 200, {"results": [], "columns": []}, {}
            return orig3(req)

        fx3.respond = empty_ai_events
        recs3, _ = self.sync(self.provider(fx3, server3))
        self.assertEqual(len(recs3), 1)

        # Partial ai_events row (input only) must not overwrite a pre-upgrade complete events row
        # even when created_at == timestamp, while a complete ai_events row supersedes a complete
        # legacy events copy (preserving enriched tools/metrics).
        from dataclasses import replace

        pre_upgrade_complete = replace(old_with_msgs, revision="2026-12-09T17:28:10.000000Z")
        partial_ai_obj = p.trace_object({**ai_row, "uuid": "evt-ai-2", "trace_id": "tr-ai-2", "output": "", "output_choices": ""})
        assert partial_ai_obj is not None
        preserved_partial = p.map_objects(p.merge_objects([pre_upgrade_complete], [partial_ai_obj]))
        assert preserved_partial is not None
        self.assertEqual(len(preserved_partial["messages"]), 2)

        # Conversely, a pre-upgrade stripped row (ISO revision, 0 messages) IS repaired by a partial ai_events row.
        pre_upgrade_stripped = replace(old_events_obj, id="evt-ai-2", trace_id="tr-ai-2", revision="2026-12-09T17:46:10.000000Z")
        repaired_partial = p.map_objects(p.merge_objects([pre_upgrade_stripped], [partial_ai_obj]))
        assert repaired_partial is not None
        self.assertEqual(len(repaired_partial["messages"]), 1)

        enriched_ai_obj = p.trace_object({**ai_row, "uuid": "evt-ai-2", "trace_id": "tr-ai-2"})
        assert enriched_ai_obj is not None
        kept_enriched = p.map_objects(merge_objects([enriched_ai_obj], [old_with_msgs]))
        assert kept_enriched is not None
        self.assertEqual(kept_enriched["metadata"].get("provider"), "openai")

        # Across different generations of one trace, newer timestamp wins regardless of revision tier.
        older_ai_gen1 = p.trace_object({
            **ai_row,
            "uuid": "evt-gen-1",
            "trace_id": "tr-multi-gen",
            "timestamp": "2026-12-09T17:00:00Z",
            "output": json.dumps([{"role": "assistant", "content": "turn 1"}]),
        })
        newer_legacy_gen2 = p.trace_object({
            "uuid": "evt-gen-2",
            "event": "$ai_generation",
            "timestamp": "2026-12-09T17:05:00Z",
            "created_at": "2026-12-09T17:05:00Z",
            "properties": json.dumps({
                "$ai_trace_id": "tr-multi-gen",
                "$ai_input": [{"role": "user", "content": "q2"}],
                "$ai_output_choices": [{"role": "assistant", "content": "turn 2"}],
            }),
        })
        assert older_ai_gen1 is not None and newer_legacy_gen2 is not None
        multi_mapped = p.map_objects(merge_objects([older_ai_gen1], [newer_legacy_gen2]))
        assert multi_mapped is not None
        self.assertEqual(multi_mapped["messages"][-1]["content"], "turn 2")

        # Flat PostHog JSONL row without $ai_* keys still preserves custom fields (environment/release).
        flat_no_ai_keys = normalize_traces([{"event": "$ai_generation", "input": "hi", "output": "ok", "environment": "prod", "release": "v2"}])[0]
        self.assertEqual(flat_no_ai_keys["metadata"].get("environment"), "prod")
        self.assertEqual(flat_no_ai_keys["metadata"].get("release"), "v2")

        # ClickHouse non-nullable 0 defaults on posthog.ai_events must not invent zero metrics
        # when properties carry no matching $ai_* value.
        zero_defaults_rec = p.to_record({
            **ai_row,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "total_cost_usd": 0,
            "latency": 0,
            "properties": "",
        })
        assert zero_defaults_rec is not None
        self.assertNotIn("metrics", zero_defaults_rec)

        # Non-dict items in $ai_tools are ignored so invalid tool lists don't drop the trace,
        # while valid object tool schemas map into record["tools"].
        bad_tools_rec = p.to_record({**ai_row, "tools": json.dumps(["lookup"])})
        assert bad_tools_rec is not None
        self.assertNotIn("tools", bad_tools_rec)
        good_tools_rec = p.to_record({**ai_row, "tools": json.dumps([{"type": "function", "function": {"name": "lookup"}}])})
        assert good_tools_rec is not None
        self.assertEqual(good_tools_rec["tools"], [{"type": "function", "function": {"name": "lookup"}}])

        # Fresh PostHogProvider instance can resume a saved cursor without AttributeError,
        # and bare pre-upgrade 2-element cursors resume on posthog.ai_events.
        fx4, server4 = self.serve(PostHogFixture(), traces=3)
        p4_a = self.provider(fx4, server4)
        p4_a.page_size = 2
        page1 = p4_a.fetch_traces(None, None)
        self.assertIsNotNone(page1.cursor)
        p4_b = self.provider(fx4, server4)
        p4_b.page_size = 2
        page2 = p4_b.fetch_traces(None, page1.cursor)
        self.assertEqual(len(page1.items) + len(page2.items), 3)
        self.assertIsNone(page2.cursor)

        server4.requests.clear()
        p4_legacy = self.provider(fx4, server4)
        p4_legacy.fetch_traces(None, json.dumps(["2026-11-27T10:00:00.000000Z", "evt-0"]))
        legacy_sql = server4.requests[0].body["query"]["query"]
        self.assertIn("FROM posthog.ai_events ", legacy_sql)
        self.assertNotIn("evt-0", legacy_sql)

        # Non-finite score values (NaN / Inf) are rejected across all providers and file imports.
        from grad_trainer.records import coerce_scores, score_value

        self.assertIsNone(score_value(float("nan")))
        self.assertIsNone(score_value(float("inf")))
        self.assertIsNone(score_value(float("-inf")))
        self.assertIsNone(score_value(10**400))
        self.assertEqual(
            coerce_scores({"nan": float("nan"), "inf": float("inf"), "huge": 10**400, "avg_nan": {"avg": float("nan")}, "ok": 0.5}),
            {"ok": 0.5},
        )
        huge_ls = LangSmithProvider().to_record({"id": "r-huge", "inputs": "q", "outputs": "a", "total_tokens": 10**400})
        assert huge_ls is not None
        self.assertNotIn("metrics", huge_ls)

        # 3. Older self-hosted PostHog rejecting posthog.ai_events and refresh=force_blocking falls back cleanly.
        fx, server = self.serve(PostHogFixture(), traces=1)
        seen_bodies: list[dict[str, Any]] = []
        orig_respond = fx.respond

        def reject_ai_events_and_refresh(req: Any) -> tuple[int, Any, dict[str, str]]:
            seen_bodies.append(req.body)
            sql = req.body["query"]["query"]
            if req.body.get("refresh") == "force_blocking":
                return 400, {"detail": "Invalid refresh value"}, {}
            if "FROM posthog.ai_events" in sql:
                return 400, {"detail": "Unknown table posthog.ai_events"}, {}
            if "LIMIT 0" in sql:
                return 200, {"results": [], "columns": ["1"]}, {}
            return orig_respond(req)

        fx.respond = reject_ai_events_and_refresh
        provider = self.provider(fx, server)
        records, _ = self.sync(provider)
        self.assertEqual(len(records), 1)
        self.assertTrue(getattr(provider, "_no_force_refresh", False))
        self.assertTrue(getattr(provider, "_use_events_fallback", False))

        # Subsequent calls reuse the cached fallbacks cleanly.
        seen_bodies.clear()
        provider.fetch_traces(None, None)
        self.assertEqual(len(seen_bodies), 1)
        self.assertNotIn("refresh", seen_bodies[0])
        self.assertIn("FROM events", seen_bodies[0]["query"]["query"])

        # 4. When posthog.ai_events IS supported, a query 400 (e.g. bad filter) raises instead of silently falling back.
        fx2, server2 = self.serve(PostHogFixture(), traces=1)

        def reject_query_only(req: Any) -> tuple[int, Any, dict[str, str]]:
            sql = req.body["query"]["query"]
            if "LIMIT 0" in sql:
                return 200, {"results": [], "columns": ["1"]}, {}
            return 400, {"detail": "Bad filter"}, {}

        fx2.respond = reject_query_only
        with self.assertRaises(SourceAPIChangedError):
            self.sync(self.provider(fx2, server2))

        # 5. When posthog.ai_events exists with core message columns but lacks optional columns
        # (e.g. input_state/output_state), retry against posthog.ai_events with the available subset.
        fx3, server3 = self.serve(PostHogFixture(), traces=1)
        reduced_cols = ["uuid", "event", "timestamp", "distinct_id", "properties", "trace_id", "model", "input", "output_choices"]
        orig_respond3 = fx3.respond

        def reject_optional_cols(req: Any) -> tuple[int, Any, dict[str, str]]:
            sql = req.body["query"]["query"]
            if "SELECT * FROM posthog.ai_events LIMIT 0" in sql:
                return 200, {"results": [], "columns": reduced_cols}, {}
            if "input_state" in sql:
                return 400, {"detail": "Unknown column input_state"}, {}
            return orig_respond3(req)

        fx3.respond = reject_optional_cols
        p3 = self.provider(fx3, server3)
        recs3, _ = self.sync(p3)
        self.assertEqual(len(recs3), 1)
        self.assertFalse(p3._use_events_fallback)
        self.assertEqual(getattr(p3, "_ai_events_columns", ()), tuple(reduced_cols))

    def test_sync_engine_skips_empty_messages(self) -> None:
        fx, server = self.serve(PostHogFixture(), traces=1)
        fx.traces[0]["properties"].pop("$ai_input", None)
        fx.traces[0]["properties"].pop("$ai_output_choices", None)
        records, result = self.sync(self.provider(fx, server))
        self.assertEqual(records, [])
        self.assertEqual(result.skipped, 1)


class GradiatedQuirks(unittest.TestCase):
    def test_self_hosted_has_no_gradiated_source(self) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, "only available on Gradiated Cloud"):
            SyncEngine(GradiatedProvider(), emit_batch=lambda b: None).run(None)

    def test_gateway_export_rows_import_and_score_rows_are_skipped(self) -> None:
        row = {"id": "prx1", "trace_id": "tr_1", "model": "qwen/qwen3-8b", "request": {"messages": [{"role": "user", "content": "ping"}], "tools": [{"type": "function"}]},
               "response": {"choices": [{"message": {"role": "assistant", "content": "pong"}}]}, "scores": {"thumbs": 1}}  # fmt: skip
        self.assertEqual(detect_source(row), "gradiated")
        rec = normalize_traces([row])[0]
        self.assertEqual((rec["id"], rec["metadata"]["model"], rec["tools"], rec["scores"]), ("tr_1", "qwen/qwen3-8b", [{"type": "function"}], {"thumbs": 1.0}))
        self.assertEqual(parse_row({"type": "score", "trace_id": "t"}, "gradiated"), (None, "gradiated:no_messages"))
        self.assertIsNone(GradiatedProvider().to_score_update({"name": "x", "value": 1}))


class RegistryAndTlsTests(unittest.TestCase):
    def test_unknown_provider(self) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown source provider 'helicone'"):
            build_provider({"provider": "helicone"})
        self.assertEqual(list(PROVIDERS)[-1], "langfuse")

    def test_https_connects_to_the_vetted_ip_with_sni(self) -> None:
        conn = _PinnedHTTPSConnection("api.example.com", 443, "93.184.216.34", 5)
        with mock.patch("socket.create_connection") as connect, mock.patch.object(conn._context, "wrap_socket") as wrap:
            conn.connect()
        connect.assert_called_once_with(("93.184.216.34", 443), 5)
        self.assertEqual(wrap.call_args.kwargs["server_hostname"], "api.example.com")


if __name__ == "__main__":
    unittest.main()
