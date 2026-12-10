"""Live source syncs against the shared harness: a real grad-server, a real trainer worker and the
fake Langfuse (tests/fixtures/fake-langfuse.ts) or the fake Cloud API (the ``gradiated`` source).

Covers initial sync, incremental updates, recent-window reconciliation, repair, mapping replay,
and the integration's credentials staying out of logs, API responses and dataset records.
"""

from __future__ import annotations

import json
import os
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar
from unittest import mock

from _stack import Stack, live_skip_reason

import grad
from grad import Grad, sources


def _post(url: str, body: Any) -> Any:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read() or b"null")


def _ago(minutes: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _trace(i: int, minutes_ago: float, *, version: str = "v41") -> dict[str, Any]:
    return {
        "id": f"trace-{i}",
        "timestamp": _ago(minutes_ago),
        "name": "answer",
        "input": [{"role": "user", "content": f"Where is invoice #{i}?"}],
        "output": {"role": "assistant", "content": f"Invoice #{i} is under Billing."},
        "sessionId": f"sess-{i}",
        "userId": "user-7",
        "version": version,
        "release": "support-bot@2026-11-27",
        "tags": ["prod"],
        "metadata": {"model": "your-org/support-sft"},
        "inputUsage": 21,
        "outputUsage": 9,
        "totalCost": 0.001,
    }


def _score(i: int, trace: int, value: float, minutes_ago: float) -> dict[str, Any]:
    return {"id": f"score-{i}", "traceId": f"trace-{trace}", "name": "resolved", "value": value, "timestamp": _ago(minutes_ago)}


class _SourcesLive(unittest.TestCase):
    cloud: ClassVar[bool] = False
    stack: ClassVar[Stack]
    env: ClassVar[Any]

    @classmethod
    def setUpClass(cls) -> None:
        reason = live_skip_reason("reference")
        if reason:
            raise unittest.SkipTest(reason)
        # Exercise scheduled reconciliation without waiting for the production interval.
        with mock.patch.dict(os.environ, {"GRAD_SOURCES_RESCAN_EVERY_SECONDS": "0"}):
            cls.stack = Stack(cloud=cls.cloud, worker="reference")
        cls.env = mock.patch.dict(os.environ, {"GRADIATED_API_KEY": cls.stack.api_key, "GRADIATED_BASE_URL": cls.stack.base_url})
        cls.env.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.stop()
        cls.stack.close()


class LangfuseSyncLiveTests(_SourcesLive):
    def control(self, route: str, body: Any) -> Any:
        return _post(f"{self.stack.info['langfuse_url']}/_control/{route}", body)

    def records(self, client: Grad, name: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        ids: set[str] = set()
        for record in client.datasets.records(name):
            self.assertNotIn(record["id"], ids, "a trace appears once in a dataset version")
            self.assertNotIn("raw", record)
            ids.add(record["id"])
            out[record["session_id"].replace("sess-", "trace-")] = record
        return out

    def test_sync_lifecycle(self) -> None:
        client = Grad()
        key = str(self.stack.info["langfuse_secret"])
        public, private = key.split(":")
        # A self-hosted Langfuse: the integration's host is where its keys go.
        integration = client.integrations.create(
            "langfuse",
            name="langfuse-prod",
            host=str(self.stack.info["langfuse_url"]),
            credentials={"public_key": public, "secret_key": private},
        )
        self.assertEqual((integration.name, integration.status), ("langfuse-prod", "pending"))
        # The connection test authenticates against the fake Langfuse.
        self.assertEqual(integration.test().status, "active")
        self.assertNotIn(private, json.dumps([i.raw for i in client.integrations.list()]))

        self.control("traces", [_trace(1, 90), _trace(2, 80), _trace(3, 70)])
        self.control("scores", [_score(1, 1, 1.0, 60)])

        source = client.sources.create("support-prod", integration=integration, filters={"tags": ["prod"]})
        self.assertEqual((source.kind, source.provider.integration), ("langfuse", "langfuse-prod"))

        # First sync: every trace, its score and the provider metadata.
        first = source.sync().wait(timeout=120)
        self.assertEqual(first.status, "completed")
        self.assertEqual((first.sync.new_rows, first.sync.updated_rows), (3, 0))
        records = self.records(client, "support-prod")
        self.assertEqual(sorted(records), ["trace-1", "trace-2", "trace-3"])
        self.assertEqual(records["trace-1"]["scores"], {"resolved": 1.0})
        meta = records["trace-2"]["metadata"]
        self.assertEqual((meta["model"], meta["version"], meta["release"], meta["tags"]), ("your-org/support-sft", "v41", "support-bot@2026-11-27", ["prod"]))
        self.assertEqual(records["trace-2"]["session_id"], "sess-2")
        dataset = first.get_dataset()
        v1 = dataset.version
        record = dataset.record(records["trace-1"]["id"], version=v1, include_raw=True)
        self.assertEqual(record["raw"]["trace_id"], "trace-1")
        self.assertEqual({obj["id"] for obj in record["raw"]["objects"]}, {"obs_trace-1", "score-1"})
        metrics = record["metrics"]
        self.assertEqual((metrics["input_tokens"], metrics["output_tokens"], metrics["cost_usd"]), (21, 9, 0.001))

        # Re-sync of the same window: nothing new, no duplicates.
        again = client.sources.sync(source.id).wait(timeout=120)
        self.assertEqual(again.status, "completed")
        self.assertIsNone(again.dataset_version)
        self.assertEqual(sorted(self.records(client, "support-prod")), ["trace-1", "trace-2", "trace-3"])

        # A feedback-only sync publishes an updated row, with the original ID.
        self.control("scores", [_score(2, 2, 1.0, 0)])
        feedback = source.sync().wait(timeout=120)
        self.assertEqual((feedback.sync.new_rows, feedback.sync.updated_rows), (0, 1))
        old = dataset.record(records["trace-2"]["id"], version=v1)
        self.assertNotIn("scores", old)
        latest = dataset.record(records["trace-2"]["id"], version=feedback.dataset_version)
        self.assertEqual(latest["scores"], {"resolved": 1.0})
        summary = dataset.versions().data[0]
        self.assertEqual((summary.job_id, summary.counts.updated_rows), (feedback.id, 1))

        # A trace appears in a previously checkpointed startTime window.
        self.control("traces", [_trace(4, 30, version="v42")])
        append = source.sync().wait(timeout=120)
        self.assertEqual((append.sync.new_rows, append.sync.updated_rows), (1, 0))
        self.assertIsNotNone(append.sync.reconciled_from)
        records = self.records(client, "support-prod")
        self.assertEqual(sorted(records), ["trace-1", "trace-2", "trace-3", "trace-4"])
        self.assertEqual(records["trace-2"]["scores"], {"resolved": 1.0}, "a late score lands on its trace")
        self.assertEqual(records["trace-4"]["metadata"]["version"], "v42")
        v2 = client.datasets.get("support-prod").version
        self.assertGreater(v2, v1)
        good = [name for name, r in records.items() if (r.get("scores") or {}).get("resolved", 0) >= 1.0]
        self.assertEqual(sorted(good), ["trace-1", "trace-2"])

        # A failure mid-sync keeps the watermark: the next sync picks up the missed traces.
        self.control("traces", [_trace(5, 0)])
        self.control("fail", {"path": "/api/public/v3/scores", "status": 401, "count": 1})
        failed = source.sync()
        with self.assertRaises(grad.ImportFailedError):
            failed.wait(timeout=120)
        self.assertEqual(source.refresh().last_sync.status, "failed")
        self.assertNotIn("trace-5", self.records(client, "support-prod"))
        source.sync().wait(timeout=120)
        self.assertIn("trace-5", self.records(client, "support-prod"))

        # Absence on a rescan leaves the previously synced entries untouched.
        self.control("reset", {})
        self.control("traces", [_trace(1, 90), _trace(3, 70)])
        rebuilt = source.sync(full=True).wait(timeout=120)
        self.assertEqual(rebuilt.status, "completed")
        self.assertEqual(sorted(self.records(client, "support-prod")), ["trace-1", "trace-2", "trace-3", "trace-4", "trace-5"])
        self.assertEqual(source.refresh().last_sync.full, True)
        repaired = source.sync(from_time=_ago(110), to_time=_ago(60)).wait(timeout=120)
        self.assertIsNone(repaired.dataset_version)
        replayed = source.sync(replay=True).wait(timeout=120)
        self.assertIsNone(replayed.dataset_version)

        # The keys never leave the server's store: not in responses, records or logs.
        seen = json.dumps([source.raw, [s.raw for s in client.sources.list()], [j.raw for j in client.imports.list()], list(client.datasets.records("support-prod"))])
        log = self.stack.log_path.read_text(errors="replace")
        for text in (seen, log):
            self.assertNotIn(private, text)
            self.assertNotIn(public, text)
        requests = urllib.request.urlopen(f"{self.stack.info['langfuse_url']}/_control/requests", timeout=10)
        self.assertTrue(all(r["authorized"] for r in json.loads(requests.read()) if r["path"] != "/api/public/v3/scores"))

        # The integration can't be deleted while the source uses it.
        with self.assertRaises(grad.ConflictError) as in_use:
            integration.delete()
        self.assertEqual([s["id"] for s in (in_use.exception.used_by or {}).get("sources", [])], [source.id])
        source.delete()
        integration.delete()

    def test_filters_sampling_caps_and_update(self) -> None:
        client = Grad()
        url = str(self.stack.info["langfuse_url"])
        public, private = str(self.stack.info["langfuse_secret"]).split(":")
        client.integrations.create("langfuse", name="langfuse-filtered", host=url, credentials={"public_key": public, "secret_key": private})
        self.addCleanup(self.control, "reset", {})
        self.control("traces", [_trace(11, 90), _trace(12, 80, version="v42"), _trace(13, 70, version="v42"), _trace(14, 60, version="v42")])
        with self.assertRaises(grad.ValidationError) as bad:
            client.sources.create("filtered", integration="langfuse-filtered", filters={"tag": "prod"})
        self.assertEqual(bad.exception.code, "source_filter_unsupported")

        source = client.datasets.create("filtered").add_source(
            provider=sources.Langfuse(integration="langfuse-filtered", filters={"version": "v42", "tags": ["prod"]}),
            max_records_per_sync=2,
        )
        self.assertEqual(source.filters, {"version": ["v42"], "tags": ["prod"]})
        job = source.sync().wait(timeout=120)
        records = self.records(client, "filtered")
        self.assertEqual(len(records), 2)
        self.assertTrue(set(records) <= {"trace-12", "trace-13", "trace-14"})
        self.assertEqual(job.sync.capped_rows, 1)
        self.assertTrue(job.sync.has_more)
        self.assertEqual(source.refresh().records_today, 2)

        source.update(max_records_per_sync=None)
        backlog = source.sync().wait(timeout=120)
        self.assertEqual(backlog.sync.new_rows, 1)
        self.assertEqual(sorted(self.records(client, "filtered")), ["trace-12", "trace-13", "trace-14"])

        source.update(filters={"version": "v41"}, sample_rate=1)
        self.assertEqual((source.filters, source.max_records_per_sync), ({"version": ["v41"]}, None))
        self.assertEqual(source.sync(full=True).wait(timeout=120).status, "completed")
        # A full rescan applies the new filters to what it rereads: the v42 traces are hidden.
        self.assertEqual(sorted(self.records(client, "filtered")), ["trace-11"])
        source.delete()
        client.integrations.delete("langfuse-filtered")

    def test_typed_errors(self) -> None:
        client = Grad()
        with self.assertRaises(grad.ValidationError) as unsupported:
            client.sources.create("errors", {"kind": "helicone"})
        self.assertEqual(unsupported.exception.code, "source_provider_unsupported")
        with self.assertRaises(grad.FeatureUnavailableError) as cloud_only:
            client.sources.create("errors", sources.Gradiated())
        self.assertEqual(cloud_only.exception.code, "source_unavailable")
        with self.assertRaises(grad.ValidationError) as missing:
            client.sources.create("errors", integration="no-such-integration")
        self.assertEqual(missing.exception.code, "integration_not_found")
        client.integrations.create("braintrust", name="bt", credentials={"api_key": "fake-braintrust-key"})
        with self.assertRaises(grad.ValidationError) as project:
            client.sources.create("errors", sources.Braintrust(integration="bt"))
        self.assertEqual(project.exception.code, "source_project_required")
        with self.assertRaises(grad.ValidationError) as cron:
            client.sources.create("errors", sources.Braintrust(integration="bt", project="p"), schedule="every hour")
        self.assertEqual(cron.exception.code, "invalid_schedule")
        scheduled = client.sources.create("errors", sources.Braintrust(integration="bt", project="p"), schedule="*/15 * * * *")
        self.assertIsNotNone(scheduled.next_sync_at)


class GradiatedSyncLiveTests(_SourcesLive):
    cloud = True

    def test_gradiated_source_reads_gateway_traces_and_feedback(self) -> None:
        ws = self.stack.info["workspace_id"]
        trace = {"type": "trace", "trace_id": "gw-1", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "metadata": {"model": "acme/support", "version": "v1"}}
        other = {**trace, "trace_id": "gw-2", "metadata": {"model": "acme/other"}}
        score = {"type": "score", "trace_id": "gw-1", "name": "thumbs", "value": 1.0, "updated_at": _ago(1), "score_id": "s1"}
        _post(f"{self.stack.info['cloud_url']}/_control/gateway-records", {"workspace_id": ws, "records": [trace, other, score]})

        client = Grad()
        source = client.datasets.create("gateway").add_source(provider=sources.Gradiated(models=("acme/support",)))
        self.assertEqual(source.sync().wait(timeout=120).status, "completed")
        records = list(client.datasets.records("gateway"))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["scores"], {"thumbs": 1.0})
        self.assertEqual(records[0]["metadata"]["version"], "v1")

        # Late feedback: the Cloud cursor is the watermark, so only the new row is read.
        late = {**score, "value": 0.0, "updated_at": _ago(0), "score_id": "s2"}
        _post(f"{self.stack.info['cloud_url']}/_control/gateway-records", {"workspace_id": ws, "records": [late]})
        source.sync().wait(timeout=120)
        self.assertEqual(client.datasets.record("gateway", records[0]["id"])["scores"], {"thumbs": 0.0})


if __name__ == "__main__":
    unittest.main()
