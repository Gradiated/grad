"""Integrations and observability sources: request shapes, typed results, and errors."""

from __future__ import annotations

import datetime
import json
import unittest

from _fakes import fixture, json_reply, make_client

import grad
from grad import sources

PARITY = fixture("sdk-parity.json")
SOURCE = PARITY["responses"]["source"]
INTEGRATION = PARITY["responses"]["integration"]
DATASET = {"id": "ds_1", "workspace_id": "ws", "name": "support-prod", "version": 2, "record_count": 10, "metadata": {}}
JOB = {"id": "imp_7c1d", "dataset": "support-prod", "status": "queued", "source": {"kind": "provider", "source_id": "src_01J9X", "full": False}}
PROBLEM = {"type": "https://gradiated.com/problems/x", "title": "t", "status": 0, "detail": "d", "code": "x", "request_id": "req_1"}


def problem(status: int, code: str, detail: str = "nope", **extra: object) -> dict[str, object]:
    return {**PROBLEM, "status": status, "code": code, "detail": detail, **extra}


class IntegrationsTests(unittest.TestCase):
    def test_create_test_rotate_list_delete(self) -> None:
        pending = {**INTEGRATION, "status": "pending", "last_error": None, "last_checked_at": None}
        client, sender, _ = make_client(
            {
                "POST /v1/integrations": json_reply(pending, 201),
                "POST /v1/integrations/langfuse-prod/test": json_reply({**INTEGRATION, "status": "active", "last_error": None}),
                "PATCH /v1/integrations/langfuse-prod": json_reply(pending),
                "GET /v1/integrations/langfuse-prod": json_reply(INTEGRATION),
                "GET /v1/integrations": json_reply({"data": [INTEGRATION], "next_cursor": None}),
                "DELETE /v1/integrations/langfuse-prod": json_reply(None, 204),
            }
        )
        lf = client.integrations.create(
            "langfuse",
            name="langfuse-prod",
            host="https://cloud.langfuse.com",
            credentials={"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake"},
        )
        self.assertIsInstance(lf, grad.Integration)
        self.assertEqual((str(lf), lf.provider, lf.status), ("langfuse-prod", "langfuse", "pending"))
        self.assertEqual(
            sender.sent[-1].json,
            {"provider": "langfuse", "name": "langfuse-prod", "host": "https://cloud.langfuse.com", "credentials": {"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake"}},
        )
        self.assertNotIn("sk-lf-fake", json.dumps(lf.raw) + repr(lf))

        self.assertIs(lf.test(), lf)
        self.assertEqual(lf.status, "active")
        # Rotation sends only the fields given; the rest keep their value server-side.
        client.integrations.update("langfuse-prod", credentials={"secret_key": "sk-lf-new"})
        self.assertEqual(sender.sent[-1].json, {"credentials": {"secret_key": "sk-lf-new"}})
        self.assertIs(lf.update(host=None), lf)
        self.assertEqual(sender.sent[-1].json, {"host": None})
        self.assertEqual(lf.status, "pending")

        got = client.integrations.get(lf)
        self.assertEqual((got.used_by.count, got.used_by.sources[0]["dataset"], got.last_error), (2, "support-prod", "langfuse: 401 Unauthorized"))
        self.assertEqual(client.integrations.test("langfuse-prod").status, "active")
        self.assertIs(lf.refresh(), lf)
        self.assertEqual([i.name for i in client.integrations.list(provider="langfuse")], ["langfuse-prod"])
        self.assertEqual(sender.sent[-1].query, {"provider": ["langfuse"]})
        lf.delete()
        client.integrations.delete("langfuse-prod")
        self.assertEqual((sender.sent[-1].method, sender.sent[-1].path), ("DELETE", "/v1/integrations/langfuse-prod"))

        with self.assertRaises(ValueError):
            client.integrations.create("langfuse", name="Bad Name")
        with self.assertRaises(ValueError):
            client.integrations.create("langfuse", credentials={"value": "pk:sk"})
        with self.assertRaises(ValueError):
            client.integrations.update("x", credentials={"api_key": ""})
        with self.assertRaises(TypeError):
            client.integrations.create("langfuse", credentials="pk:sk")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            client.integrations.delete(42)

    def test_delete_in_use_is_409_with_used_by(self) -> None:
        client, _, _ = make_client({"DELETE /v1/integrations/used": json_reply(problem(409, "integration_in_use", used_by=INTEGRATION["used_by"]), 409)})
        with self.assertRaises(grad.ConflictError) as raised:
            client.integrations.delete("used")
        self.assertEqual(raised.exception.code, "integration_in_use")
        used_by = raised.exception.used_by or {}
        self.assertEqual((used_by["count"], [s["id"] for s in used_by["sources"]]), (2, ["src_01J9X"]))
        self.assertIsNone(raised.exception.integrations)

    def test_default_resolution_is_the_servers(self) -> None:
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/one/sources": json_reply(SOURCE, 201),
                "POST /v1/datasets/several/sources": json_reply(problem(422, "integration_ambiguous", integrations=["langfuse", "langfuse-2"]), 422),
                "POST /v1/datasets/none/sources": json_reply(problem(422, "integration_required"), 422),
            }
        )
        client.sources.create("one", sources.Langfuse())
        self.assertEqual(sender.sent[-1].json, {"provider": {"kind": "langfuse"}})
        with self.assertRaises(grad.ValidationError) as several:
            client.sources.create("several", sources.Langfuse())
        self.assertEqual((several.exception.code, several.exception.integrations), ("integration_ambiguous", ["langfuse", "langfuse-2"]))
        self.assertIsNone(several.exception.used_by)
        with self.assertRaises(grad.ValidationError) as none:
            client.sources.create("none", sources.Langfuse())
        self.assertEqual(none.exception.code, "integration_required")


class SourcesTests(unittest.TestCase):
    def test_repairs_and_inspects_a_published_feedback_version(self) -> None:
        version = {"version": 2, "state": "ready", "kind": "sync", "job_id": JOB["id"],
                   "record_count": 10, "record_count_exact": True, "counts": {"new_rows": 0, "updated_rows": 1}}
        done = {**JOB, "status": "completed", "dataset_version": 2, "imported_count": 0,
                "sync": {"new_rows": 0, "updated_rows": 1}}
        client, sender, _ = make_client({
            "GET /v1/integrations/langfuse-prod": json_reply(INTEGRATION),
            "POST /v1/datasets/support-prod/sources": json_reply(SOURCE, 201),
            "POST /v1/sources/src_01J9X/sync": json_reply({**JOB, "sync_request": {"disposition": "queued", "retry_after_seconds": None}}, 202),
            "GET /v1/imports/imp_7c1d": json_reply(done),
            "GET /v1/datasets/support-prod": json_reply(DATASET),
            "GET /v1/datasets/support-prod/versions": json_reply({"data": [version], "next_cursor": None}),
            "GET /v1/datasets/support-prod/records": json_reply({"data": [{"id": "trace-1", "raw": {"mapper_version": 1}}]}),
        })
        source = client.sources.create("support-prod", integration=client.integrations.get("langfuse-prod"))
        start, end = "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z"
        job = source.sync(from_time=start, to_time=end)
        self.assertEqual(sender.sent[-1].json, {"full": False, "from": start, "to": end})
        outcome = job.wait()
        self.assertEqual(outcome.sync_request.disposition, "queued")
        self.assertEqual(outcome.sync.updated_rows, 1)
        dataset = outcome.get_dataset()
        self.assertEqual(dataset.versions().data[0].counts.updated_rows, 1)
        self.assertEqual(dataset.record("trace-1", version=2, include_raw=True)["raw"], {"mapper_version": 1})
        self.assertEqual(sender.sent[-1].query, {"id": ["trace-1"], "version": ["2"], "limit": ["1"], "include_raw": ["true"]})
        source.sync(replay=True)
        self.assertEqual(sender.sent[-1].json, {"full": False, "replay": True})

    def test_providers_serialise_integrations_and_filters(self) -> None:
        ref = grad.Integration.from_api(INTEGRATION)
        self.assertEqual(
            sources.Braintrust(integration=ref, project="support-bot").to_api(),
            {"kind": "braintrust", "integration": "langfuse-prod", "project": "support-bot"},
        )
        self.assertEqual(sources.LangSmith(integration="ls").to_api(), {"kind": "langsmith", "integration": "ls"})
        self.assertEqual(sources.PostHog(filters={"event": "$ai_generation"}).to_api()["filters"], {"event": "$ai_generation"})
        self.assertEqual(
            sources.Gradiated(models=("a/m",), tasks=("support",), versions=("v1",), filters={"trainable_only": True}).to_api(),
            {"kind": "gradiated", "filters": {"trainable_only": True, "models": ["a/m"], "tasks": ["support"], "versions": ["v1"]}},
        )
        self.assertEqual(sources.Gradiated().to_api(), {"kind": "gradiated"})
        with self.assertRaises(TypeError):
            sources.Langfuse(integration=42).to_api()

    def test_add_source_from_an_integration_sync_and_remove_through_the_dataset(self) -> None:
        client, sender, _ = make_client(
            {
                "GET /v1/datasets/support-prod": json_reply(DATASET),
                "GET /v1/integrations/langfuse-prod": json_reply(INTEGRATION),
                "POST /v1/datasets/support-prod/sources": json_reply(SOURCE, 201),
                "POST /v1/sources/src_01J9X/sync": json_reply(JOB, 202),
                "GET /v1/sources/src_01J9X": json_reply(SOURCE),
                "GET /v1/sources": json_reply({"data": [SOURCE], "next_cursor": None}),
                "DELETE /v1/sources/src_01J9X": json_reply(None, 204),
            }
        )
        dataset = client.datasets.get("support-prod")
        source = dataset.add_source(integration="langfuse-prod", filters={"tags": ["prod"], "has_feedback": True}, schedule="*/15 * * * *")
        self.assertIsInstance(source, grad.Source)
        self.assertEqual((source.kind, source.provider.integration, source.dataset), ("langfuse", "langfuse-prod", "support-prod"))
        self.assertEqual(
            sender.sent[-1].json,
            {"provider": {"integration": "langfuse-prod", "filters": {"tags": ["prod"], "has_feedback": True}}, "schedule": "*/15 * * * *"},
        )
        # An Integration object works too.
        dataset.add_source(integration=client.integrations.get("langfuse-prod"), project="p")
        self.assertEqual(sender.sent[-1].json, {"provider": {"integration": "langfuse-prod", "project": "p"}})
        with self.assertRaises(TypeError):
            dataset.add_source()

        job = source.sync()
        self.assertIsInstance(job, grad.ImportJob)
        self.assertEqual(sender.sent[-1].json, {"full": False})
        self.assertEqual(client.sources.sync("src_01J9X", full=True).id, "imp_7c1d")
        self.assertEqual(sender.sent[-1].json, {"full": True})

        self.assertIs(source.refresh(), source)
        self.assertEqual([s.id for s in dataset.sources()], ["src_01J9X"])
        self.assertEqual(sender.sent[-1].query.get("dataset"), ["support-prod"])
        self.assertEqual(len(client.sources.list().to_list()), 1)
        source.delete()
        self.assertEqual((sender.sent[-1].method, sender.sent[-1].path), ("DELETE", "/v1/sources/src_01J9X"))
        client.sources.delete("src_01J9X")
        with self.assertWarns(DeprecationWarning):
            client.sources.remove("src_01J9X")
        with self.assertWarns(DeprecationWarning):
            source.remove()

    def test_filters_sampling_caps_and_update(self) -> None:
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/support-prod/sources": json_reply(SOURCE, 201),
                "PATCH /v1/sources/src_01J9X": json_reply({**SOURCE, "sample_rate": 0.5}),
                "PATCH /v1/sources/bad": json_reply(problem(422, "source_filter_unsupported", "no filter 'tag'"), 422),
            }
        )
        source = client.sources.create(
            "support-prod", sources.Langfuse(integration="lf", filters={"tags": ["prod"]}), filters={"min_score": 0.5}, sample_rate=0.1, max_records_per_sync=500
        )
        self.assertEqual(
            sender.sent[-1].json,
            {"provider": {"kind": "langfuse", "integration": "lf", "filters": {"tags": ["prod"], "min_score": 0.5}}, "sample_rate": 0.1, "max_records_per_sync": 500},
        )
        self.assertEqual((source.filters, source.sample_rate, source.max_records_per_day, source.records_today), ({"environment": ["production"]}, 0.1, 100000, 4200))
        self.assertIn("filters={'environment': ['production']}", repr(source))
        self.assertIs(source.update(max_records_per_day=None, schedule="*/5 * * * *"), source)
        self.assertEqual(sender.sent[-1].json, {"schedule": "*/5 * * * *", "max_records_per_day": None})
        self.assertEqual(source.sample_rate, 0.5)
        client.sources.update("src_01J9X", filters={})
        self.assertEqual(sender.sent[-1].json, {"filters": {}})
        # The server refuses null for these three, so None keeps them (like leaving them out).
        client.sources.update("src_01J9X", filters=None, sample_rate=None, version_interval=None, max_records_per_sync=None)
        self.assertEqual(sender.sent[-1].json, {"max_records_per_sync": None})
        self.assertIsNone(sender.sent[-1].header("Idempotency-Key"))
        with self.assertRaises(grad.ValidationError) as raised:
            client.sources.update("bad", filters={"tag": ["prod"]})
        self.assertEqual(raised.exception.code, "source_filter_unsupported")
        self.assertEqual(repr(sources.UNSET), "UNSET")

    def test_mapping_provider_and_typed_errors(self) -> None:
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/d/sources": json_reply(problem(422, "source_provider_unsupported", "grad can't sync from 'helicone'"), 422),
                "POST /v1/datasets/c/sources": json_reply(problem(501, "source_unavailable", "Cloud only"), 501),
            }
        )
        with self.assertRaises(grad.ValidationError) as raised:
            client.sources.create("d", {"kind": "helicone", "integration": grad.Integration.from_api(INTEGRATION)})
        self.assertEqual(raised.exception.code, "source_provider_unsupported")
        self.assertEqual(sender.sent[-1].json, {"provider": {"kind": "helicone", "integration": "langfuse-prod"}})
        with self.assertRaises(grad.FeatureUnavailableError):
            client.sources.create("c", sources.Gradiated())
        with self.assertRaises(TypeError):
            client.sources.create("d", "langfuse")

    def test_from_hf_sends_the_integration_name_only(self) -> None:
        job = {**JOB, "source": {"kind": "hf"}, "status": "queued"}
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/gated/imports": json_reply(job, 202),
                "GET /v1/datasets/gated": json_reply({**DATASET, "name": "gated"}),
            }
        )
        client.datasets.from_hf("org/gated", prompt="q", name="gated", integration=grad.Integration.from_api({"name": "hf"}), wait=False)
        self.assertEqual(sender.sent[0].json["source"]["integration"], "hf")
        client.datasets.from_hf("org/gated", prompt="q", name="gated", wait=False)
        self.assertNotIn("integration", sender.sent[-2].json["source"])


class UsageTests(unittest.TestCase):
    def test_lists_usage_pages(self) -> None:
        page = PARITY["responses"]["usage_page"]
        client, sender, _ = make_client(
            {"GET /v1/usage": [json_reply({**page, "next_cursor": "c1"}), json_reply({"data": [], "next_cursor": None})]}
        )
        records = client.usage.list(limit=5).to_list()
        self.assertEqual([(r.kind, r.tokens, r.cost_usd) for r in records], [("training", 84, 0.000084)])
        self.assertIsInstance(records[0], grad.UsageRecord)
        self.assertEqual(sender.sent[-1].query, {"limit": ["5"], "cursor": ["c1"]})

    def test_filters_follow_every_page_and_take_native_times(self) -> None:
        page = PARITY["responses"]["usage_page"]
        client, sender, _ = make_client(
            {"GET /v1/usage": [json_reply({**page, "next_cursor": "c1"}), json_reply({"data": [], "next_cursor": None})]}
        )
        ev = grad.Eval.from_api({"id": "eval_1"})
        noon = datetime.datetime(2026, 11, 2, 12, 30)  # naive: UTC
        client.usage.list(from_=noon, eval_id=ev, kind="eval").to_list()
        want = {"from": ["2026-11-02T12:30:00+00:00"], "eval_id": ["eval_1"], "kind": ["eval"]}
        self.assertEqual(sender.sent[0].query, want)
        self.assertEqual(sender.sent[1].query, {**want, "cursor": ["c1"]})

    def test_summary_is_typed_and_prints_a_report(self) -> None:
        body = PARITY["responses"]["usage_summary"]
        client, sender, _ = make_client({"GET /v1/usage/summary": [json_reply(body), json_reply({**body, "records": 0, "by_kind": [], "top_runs": [], "top_evals": [], "group_by": None, "groups": []})]})
        summary = client.usage.summary(group_by="model")
        self.assertEqual(sender.sent[0].query, {"group_by": ["model"]})
        self.assertIsInstance(summary, grad.UsageSummary)
        self.assertEqual((summary.from_, summary["from"]), ("2026-11-01T00:00:00.000Z", "2026-11-01T00:00:00.000Z"))
        self.assertIsInstance(summary.top_runs[0], grad.UsageTotal)
        text = str(summary)
        self.assertIn("Usage from 2026-11-01 00:00 to 2026-12-01 00:00 UTC: $0.0046", text)
        self.assertIn("support-sft  run_015437ae0c01e09a573e4811  training", text)
        self.assertIn("By model", text)
        self.assertIn("qwen/qwen3-32b", text)
        self.assertIn("(nothing billed in this period)", str(client.usage.summary(from_=datetime.date(2026, 1, 1))))
        self.assertEqual(sender.sent[1].query, {"from": ["2026-01-01"]})
        self.assertIn("UsageSummary(from_=", repr(summary))


if __name__ == "__main__":
    unittest.main()
