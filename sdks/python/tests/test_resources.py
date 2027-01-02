"""Every public resource method of ``Grad`` against the fake transport and the shared wire fixtures."""

from __future__ import annotations

import copy
import datetime
import io
import json
import tarfile
import tempfile
import unittest
import urllib.parse
import warnings
from unittest import mock
from pathlib import Path
from typing import Any, Iterator

from _fakes import Reply, fixture, fixture_reply, json_reply, make_client, problem, refused

import grad
from grad import Judge, Rubric, Scorer, validators
from grad.recipes import SFTRecipe

RUN_Q = fixture("python-run-queued.json")
RUN_C = fixture("python-run-completed.json")
RUN_ID = RUN_Q["id"]
DATASET = fixture("python-dataset.json")


def with_status(run: dict[str, Any], status: str, **extra: Any) -> dict[str, Any]:
    out = copy.deepcopy(run)
    out.update(status=status, **extra)
    return out


class ModelsAndKeysTests(unittest.TestCase):
    def test_models(self) -> None:
        client, _, _ = make_client({"GET /v1/base-models": json_reply(fixture("python-models.json"))})
        models = client.models.list()
        self.assertTrue(any(m.id == "test/tiny-qwen3" for m in models))
        tiny = client.models.get("test/tiny-qwen3")
        self.assertEqual(str(tiny), "test/tiny-qwen3")
        self.assertIn("sft", tiny.calibrated_lrs)
        with self.assertRaises(grad.NotFoundError) as ctx:
            client.models.get("nope/model")
        self.assertEqual(ctx.exception.code, "model_not_found")

    def test_keys(self) -> None:
        created = fixture("python-keys-created.json")
        client, sender, _ = make_client(
            {
                "POST /v1/keys": json_reply(created, 201),
                "GET /v1/keys": json_reply({"data": [created["key"]], "next_cursor": None}),
                f"DELETE /v1/keys/{created['key']['id']}": json_reply({**created["key"], "revoked_at": "2026-11-27T00:00:00Z"}),
            }
        )
        key = client.keys.create(name="ci", scopes=["runs:read"])
        self.assertEqual(key.key.scopes, ["runs:read"])  # type: ignore[union-attr]
        self.assertTrue(key.secret)
        self.assertNotIn(key.secret, repr(key))
        self.assertEqual(sender.sent[0].json, {"name": "ci", "scopes": ["runs:read"]})
        self.assertEqual([k.name for k in client.keys.list()], ["ci"])
        self.assertIsNotNone(client.keys.revoke(created["key"]["id"]).revoked_at)
        client.keys.create(name="cloud", expires_at="2099-01-01T00:00:00Z")
        self.assertEqual(sender.sent[-1].json, {"name": "cloud", "expires_at": "2099-01-01T00:00:00Z"})
        with self.assertRaises(ValueError):
            client.keys.create(name="Bad Name", scopes=["admin"])


class DatasetTests(unittest.TestCase):
    def test_push_returns_a_dataset_usable_as_dataset_arg(self) -> None:
        client, sender, _ = make_client({"POST /v1/datasets/support/records": json_reply(DATASET), "POST /v1/runs/plan": json_reply(fixture("python-plan.json"))})
        ds = client.datasets.push("support", [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}, grad.Trajectory.from_messages([{"role": "user", "content": "x"}])], metadata={"src": "test"})
        self.assertIsInstance(ds, grad.Dataset)
        self.assertEqual((ds.name, ds.version, ds.record_count), ("support", 1, 2))
        self.assertEqual(str(ds), "support")
        self.assertEqual(ds["record_count"], 2)
        self.assertEqual(ds.get("missing", 7), 7)
        self.assertEqual(ds.to_dict(), DATASET)
        body = sender.sent[0].json
        self.assertEqual(body["metadata"], {"src": "test"})
        self.assertEqual(len(body["records"]), 2)
        plan = client.runs.plan(dataset=ds, name="support-sft", recipe=SFTRecipe(model="test/tiny-qwen3"))
        self.assertEqual(sender.sent[1].json["dataset"], "support")
        self.assertIsInstance(plan, grad.Plan)

    def test_push_exceeding_one_chunk_stages_gzip_upload_atomically(self) -> None:
        import gzip as gzip_mod

        ticket = fixture("python-upload-ticket.json")
        put_path = ticket["url"].split("?")[0]
        client, sender, _ = make_client(
            {
                "POST /v1/uploads": json_reply(ticket, status=201),
                f"PUT {put_path}": json_reply({"upload_id": ticket["upload_id"]}),
                "POST /v1/datasets/big/records": json_reply({**DATASET, "name": "big", "version": 1, "record_count": 5}),
            }
        )
        records = ({"messages": [{"role": "user", "content": str(i)}]} for i in range(5))
        ds = client.datasets.push(
            "big",
            records,
            chunk_size=3,
            metadata={"source": "unit"},
            idempotency_key="push-atomic-key-1",
        )
        self.assertEqual(ds.version, 1)
        self.assertEqual(ds.record_count, 5)
        self.assertEqual([f"{s.method} {s.path}" for s in sender.sent], [
            "POST /v1/uploads",
            f"PUT {put_path}",
            "POST /v1/datasets/big/records",
        ])
        self.assertEqual(sender.sent[0].json["purpose"], "dataset_import")
        self.assertIsNone(sender.sent[1].header("Authorization"))
        self.assertEqual(sender.sent[2].json, {
            "upload_id": ticket["upload_id"],
            "format": "jsonl.gz",
            "metadata": {"source": "unit"},
        })
        self.assertEqual(sender.sent[2].header("Idempotency-Key"), "push-atomic-key-1")
        assert sender.sent[1].body is not None
        decompressed = gzip_mod.decompress(sender.sent[1].body).decode("utf-8").strip().splitlines()
        self.assertEqual(len(decompressed), 5)

        # Validation error renumbering helper still works cleanly.
        from grad._helpers import renumber_validation
        from grad._errors import FieldError

        exc = grad.ValidationError(
            status=422,
            code="validation_error",
            title="Validation failed",
            detail="records.1.messages.0.role: Invalid option",
            request_id="req_1",
            method="POST",
            url="https://api.test/v1/datasets/big/records",
            errors=[FieldError("records.1.messages.0.role", "Invalid option")],
        )
        shifted = renumber_validation(exc, 3, 2)
        self.assertIn("records.4.messages.0.role", shifted.detail)
        self.assertEqual(shifted.errors[0].path, "records.4.messages.0.role")

    def test_whoami(self) -> None:
        client, sender, _ = make_client(
            {
                "GET /v1/whoami": json_reply(
                    {
                        "workspace_id": "ws_abc",
                        "workspace_name": "Acme",
                        "auth_kind": "api_key",
                        "deployment_mode": "cloud",
                    }
                )
            }
        )
        me = client.whoami()
        self.assertIsInstance(me, grad.Whoami)
        self.assertEqual(me.workspace_id, "ws_abc")
        self.assertEqual(me.workspace_name, "Acme")
        self.assertEqual(me.auth_kind, "api_key")
        self.assertEqual(me.deployment_mode, "cloud")
        self.assertEqual(sender.sent[0].path, "/v1/whoami")

    def test_push_byte_budget_splits_chunks(self) -> None:
        from grad._helpers import chunk_records

        chunks = list(chunk_records(({"prompt": "x" * 100} for _ in range(10)), max_records=100, max_bytes=300))
        self.assertTrue(all(len(c) <= 3 for _, c in chunks))
        self.assertEqual(sum(len(c) for _, c in chunks), 10)
        with self.assertRaises(ValueError):
            list(chunk_records([], max_records=0))

    def test_push_input_errors(self) -> None:
        client, _, _ = make_client({})
        with self.assertRaises(ValueError):
            client.datasets.push("empty", [])
        with self.assertRaises(TypeError):
            client.datasets.push("x", "not-a-file")
        with self.assertRaises(TypeError):
            client.datasets.push("x", {"messages": []})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.datasets.push("Bad Name", [{"prompt": "x"}])
        with self.assertRaises(TypeError):
            client.datasets.push("x", [object()])

    def test_push_file_goes_through_upload_and_import(self) -> None:
        ticket = fixture("python-upload-ticket.json")
        job = fixture("python-import-queued.json")
        done = {**job, "status": "completed", "imported_count": 1, "dataset_version": 1, "error": None, "dataset": "from-file"}
        client, sender, clock = make_client(
            {
                "POST /v1/uploads": json_reply(ticket, 201),
                f"PUT {ticket['url'].split('?')[0]}": json_reply({"upload_id": ticket["upload_id"]}),
                "POST /v1/datasets/from-file/imports": json_reply({**job, "dataset": "from-file"}, 202),
                f"GET /v1/imports/{job['id']}": [json_reply({**job, "status": "running"}), refused(), json_reply(done)],
                "GET /v1/datasets/from-file": json_reply({**DATASET, "name": "from-file", "record_count": 1}),
            },
            max_retries=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text('{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]}\n')
            for _ in range(2):
                ds = client.datasets.push("from-file", str(path), metadata={"source_name": "demo"}, idempotency_key="retry-42")
        imports = [r for r in sender.sent if r.path.endswith("/imports")]
        self.assertEqual([r.header("Idempotency-Key") for r in imports], ["retry-42", "retry-42"])
        for request in imports:
            self.assertEqual(request.json["metadata"], {"source_name": "demo"})
        self.assertNotEqual(sender.sent[0].header("Idempotency-Key"), "retry-42")
        self.assertEqual(ds.record_count, 1)
        upload = sender.sent[0].json
        self.assertEqual(upload["purpose"], "dataset_import")
        self.assertEqual(upload["filename"], "train.jsonl")
        self.assertEqual(len(upload["sha256"]), 64)
        put = sender.sent[1]
        self.assertIsNone(put.header("Authorization"))
        self.assertEqual(put.header("Content-Type"), "application/octet-stream")
        self.assertEqual(sender.sent[2].json["source"], {"kind": "upload", "upload_id": ticket["upload_id"], "format": "jsonl"})
        self.assertEqual(sender.sent[2].json["connector"], "auto")
        self.assertTrue(clock.sleeps)

    def test_import_file_failure_and_timeout(self) -> None:
        ticket = fixture("python-upload-ticket.json")
        job = fixture("python-import-queued.json")
        failed = fixture("python-imports-page.json")["data"][0]
        routes = {
            "POST /v1/uploads": json_reply(ticket, 201),
            f"PUT {ticket['url'].split('?')[0]}": json_reply({}),
            "POST /v1/datasets/d/imports": json_reply(job, 202),
            f"GET /v1/imports/{job['id']}": json_reply(failed),
        }
        client, sender, _ = make_client(routes)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.parquet"
            path.write_bytes(b"PAR1")
            job_obj = client.datasets.get_import = None  # noqa: F841 - attribute absent by design
            imp = grad.Dataset.from_api({**DATASET, "name": "d"}, client).import_file(path, connector="langfuse")
            self.assertEqual(sender.sent[2].json["source"]["format"], "parquet")
            self.assertEqual(sender.sent[2].json["connector"], "langfuse")
            self.assertTrue(sender.sent[2].header("Idempotency-Key"))
            self.assertNotIn("metadata", sender.sent[2].json)
            with self.assertRaises(grad.ImportFailedError) as ctx:
                imp.wait()
            self.assertIn("offline mode", str(ctx.exception))
            self.assertEqual(ctx.exception.job.status, "failed")
            client, _, clock = make_client({**routes, f"GET /v1/imports/{job['id']}": json_reply(job)})
            imp = client.datasets.import_file("d", path)
            with self.assertRaises(grad.WaitTimeoutError) as tctx:
                imp.wait(timeout=3)
            self.assertIn("trainer worker", str(tctx.exception))
            with self.assertRaises(ValueError):
                client.datasets.import_file("d", path, connector="nope")
            with self.assertRaises(ValueError):
                client.datasets.import_file("d", path, format="csv")
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("")
            with self.assertRaises(ValueError):
                client.datasets.import_file("d", empty)
            with self.assertRaises(FileNotFoundError):
                client.datasets.import_file("d", Path(tmp) / "missing.jsonl")

    def test_score_waits_then_returns_the_scored_dataset(self) -> None:
        queued, done = fixture("eval-scoring-queued.json"), fixture("eval-scoring-completed.json")
        awaiting = {**queued, "status": "awaiting_scores", "local_scorers": ["short"]}
        output = {
            "id": "evout_1", "eval_id": queued["id"], "task_id": "rec_a", "model": "record", "sample_index": 0,
            "input": [{"role": "user", "content": "hi"}], "output": "hello there", "expected_output": None,
            "record": {"id": "rec_a"}, "scores": {}, "error": None, "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }
        records = {"dataset": "support-logs", "version": 1, "total": 1, "data": [{"id": "rec_a", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there"}]}], "next_cursor": None}
        client, sender, _ = make_client(
            {
                "GET /v1/datasets/support-logs/records": json_reply(records),
                "POST /v1/datasets/support-logs/score": json_reply(queued, 202),
                f"GET /v1/evals/{queued['id']}": [json_reply(awaiting), json_reply(awaiting), json_reply(done)],
                f"GET /v1/evals/{queued['id']}/outputs": [json_reply({"data": [output], "next_cursor": None}), json_reply({"data": [], "next_cursor": None})],
                f"POST /v1/evals/{queued['id']}/scores": json_reply({"accepted": 1, "status": "completed", "pending_local_scores": 0}),
                "GET /v1/datasets/support-logs": json_reply({**DATASET, "name": "support-logs", "version": 2}),
            }
        )
        dataset = grad.Dataset.from_api({**DATASET, "name": "support-logs"}, client)
        short = Scorer("short", fn=lambda t: 1.0 if len(t.text) < 20 else 0.0)
        job = dataset.score(Rubric([Judge(name="resolved", model="qwen/qwen3-32b", prompt="ok?"), short]))
        self.assertIsInstance(job, grad.DatasetScoring)
        self.assertEqual((job.id, job.status, job.total_cost_usd), (queued["id"], "queued", 0))
        self.assertIn("DatasetScoring", repr(job))
        scored = job.wait(timeout=5)
        self.assertEqual((scored.name, scored.version), ("support-logs", 2))
        self.assertEqual(job.eval.scored_dataset_version, 2)
        body = next(s.json for s in sender.sent if s.path.endswith("/score"))
        self.assertEqual([i["kind"] for i in body["rubric"]], ["judge", "code"])
        posted = next(s.json for s in sender.sent if s.path.endswith("/scores"))
        self.assertEqual(posted, {"scores": [{"output_id": "evout_1", "scorer": "short", "score": 1.0}]})
        with self.assertRaises(ValueError):
            client.datasets.score("support-logs", [])

    def test_filter_by_fields_or_a_local_function(self) -> None:
        page = {
            "dataset": "support-logs", "version": 3, "total": 3, "next_cursor": None,
            "data": [
                {"id": "a", "messages": [{"role": "user", "content": "short"}]},
                {"id": "b", "messages": [{"role": "user", "content": "x"}] * 8},
                {"messages": [{"role": "user", "content": "no id"}]},
            ],
        }
        view = {**DATASET, "name": "support-logs-f-0123456789", "metadata": {"view": {}}}
        client, sender, _ = make_client(
            {
                "GET /v1/datasets/support-logs": json_reply({**DATASET, "name": "support-logs", "version": 3}),
                "GET /v1/datasets/support-logs/records": json_reply(page),
                "POST /v1/datasets/support-logs/filter": json_reply(view, 201),
            }
        )
        dataset = grad.Dataset.from_api({**DATASET, "name": "support-logs"}, client)
        got = dataset.filter(lambda t: len(t.input.messages) <= 6)
        self.assertEqual(got.name, "support-logs-f-0123456789")
        self.assertEqual(sender.sent[-1].json, {"ids": ["a"], "version": 3})
        dataset.filter(scores={"resolved": ">=0.8", "exact": 1}, created_after=datetime.datetime(2026, 11, 1), created_before="2026-12-01")
        self.assertEqual(
            sender.sent[-1].json,
            {"scores": {"resolved": ">=0.8", "exact": 1}, "created_after": "2026-11-01T00:00:00+00:00", "created_before": "2026-12-01"},
        )
        with self.assertRaises(ValueError):
            dataset.filter(lambda t: True, scores={"x": ">0"})
        with self.assertRaises(TypeError):
            dataset.filter({"resolved": ">=0.8"})

    def test_from_benchmark(self) -> None:
        job = fixture("python-import-queued.json")
        done = {**job, "status": "completed", "imported_count": 200}
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/gsm8k-200/imports": json_reply(job, 202),
                f"GET /v1/imports/{job['id']}": json_reply(done),
                "GET /v1/datasets/gsm8k-200": json_reply({**DATASET, "name": "gsm8k-200", "record_count": 200}),
                "POST /v1/datasets/mmlu/imports": json_reply(job, 202),
                "GET /v1/datasets/mmlu": json_reply({**DATASET, "name": "mmlu"}),
            }
        )
        gsm8k = client.datasets.from_benchmark("gsm8k", limit=200)
        self.assertEqual((gsm8k.name, gsm8k.record_count), ("gsm8k-200", 200))
        self.assertEqual(sender.sent[0].json, {"source": {"kind": "benchmark", "benchmark": "gsm8k", "limit": 200}, "connector": "auto"})
        client.datasets.from_benchmark("mmlu", wait=False)
        self.assertEqual(sender.sent[-2].json["source"], {"kind": "benchmark", "benchmark": "mmlu"})

    def test_from_hf(self) -> None:
        job = fixture("python-import-queued.json")
        done = {**job, "status": "completed", "imported_count": 2000}
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/openai-gsm8k-main/imports": json_reply(job, 202),
                f"GET /v1/imports/{job['id']}": json_reply(done),
                "GET /v1/datasets/openai-gsm8k-main": json_reply({**DATASET, "name": "openai-gsm8k-main", "record_count": 2000}),
                "POST /v1/datasets/ultrachat/imports": json_reply(job, 202),
                "GET /v1/datasets/ultrachat": json_reply({**DATASET, "name": "ultrachat"}),
            }
        )
        tasks = client.datasets.from_hf("openai/gsm8k", subset="main", split="train", prompt="question", answer="answer", limit=2000)
        self.assertEqual(tasks.count(), 2000)
        self.assertEqual(
            sender.sent[0].json,
            {"source": {"kind": "hf", "repo": "openai/gsm8k", "split": "train", "config": "main", "columns": {"prompt": "question", "answer": "answer"}, "limit": 2000}, "connector": "auto"},
        )
        client.datasets.from_hf("HuggingFaceH4/ultrachat_200k", split="train_sft", columns={"messages": "messages"}, revision="abc", name="ultrachat", wait=False)
        self.assertEqual(sender.sent[-2].json["source"]["revision"], "abc")
        client.datasets.from_hf(
            "HuggingFaceH4/ultrachat_200k",
            split="train_sft",
            columns={"messages": "messages"},
            metadata_columns={"source": "dataset_src"},
            keep_extra_metadata=True,
            name="ultrachat",
            wait=False,
        )
        self.assertEqual(sender.sent[-2].json["source"]["metadata_columns"], {"source": "dataset_src"})
        self.assertIs(sender.sent[-2].json["source"]["keep_extra_metadata"], True)
        with self.assertRaises(ValueError):
            client.datasets.from_hf("a/b", config="x", subset="y")
        with self.assertRaises(ValueError):
            client.datasets.from_hf("a/b", columns={"bogus": "c"})
        with self.assertRaises(ValueError):
            client.datasets.from_hf("a/b", columns={"prompt": "x"}, prompt="y")
        from grad._helpers import hf_dataset_name

        self.assertEqual(hf_dataset_name("HuggingFaceH4/ultrachat_200k", "train_sft", None), "huggingfaceh4-ultrachat_200k-train_sft")
        self.assertEqual(len(hf_dataset_name("a" * 100 + "/b", "train", None)), 64)

    def test_get_list_count_records_render_create(self) -> None:
        page = fixture("python-dataset-records-page.json")
        page2 = {**page, "next_cursor": None, "data": [{"prompt": "second"}]}
        client, sender, _ = make_client(
            {
                "GET /v1/datasets/support": json_reply(DATASET),
                "GET /v1/datasets": [json_reply({"data": [DATASET], "next_cursor": "c2"}), json_reply({"data": [{**DATASET, "name": "other"}], "next_cursor": None})],
                "GET /v1/datasets/support/records": [json_reply({**page, "next_cursor": "n1"}), json_reply(page2)],
                "POST /v1/datasets/support/render": json_reply(fixture("python-render.json")),
                "POST /v1/datasets": [json_reply(DATASET, 201), problem(409, "dataset_exists")],
            }
        )
        ds = client.datasets.get("support")
        self.assertEqual(ds.count(), 2)
        self.assertEqual(client.datasets.count(ds), 2)
        pager = client.datasets.list(limit=1)
        self.assertTrue(pager.has_more)
        self.assertEqual([d.name for d in pager], ["support", "other"])
        self.assertIn("Page(", repr(pager))
        self.assertEqual(sender.sent[-1].query["cursor"], ["c2"])
        records = list(ds.records(page_size=1))
        self.assertEqual(len(records), 2)
        self.assertIsInstance(records[0], grad.AttrDict)
        self.assertEqual(records[0].id, records[0]["id"])
        capped = list(ds.records(limit=1))
        self.assertEqual(len(capped), 1)
        self.assertEqual(list(ds.records(limit=0)), [])
        with self.assertRaises(ValueError):
            list(ds.records(limit=-1))
        with self.assertRaises(ValueError):
            list(ds.records(page_size=0))
        # limit > 1000 clamps the default server page size to 1000.
        client_big, sender_big, _ = make_client(
            {"GET /v1/datasets/support/records": json_reply(page2)}
        )
        self.assertEqual(len(list(client_big.datasets.records("support", limit=5000))), 1)
        self.assertEqual(sender_big.sent[-1].query["limit"], ["1000"])
        preview = ds.render(model="test/tiny-qwen3", train_on="last", thinking="off", preserve_thinking=False, limit=1)
        self.assertEqual(sender.sent[-1].json, {"model": "test/tiny-qwen3", "train_on": "last", "thinking": "off", "preserve_thinking": False, "limit": 1})
        text = str(preview)
        self.assertIn("[[", text)
        self.assertIn("tokens trained", text)
        self.assertEqual(client.datasets.create("support", metadata={"a": 1}).name, "support")
        with self.assertRaises(grad.ConflictError):
            client.datasets.create("support")
        ds.push = ds.push  # bound method exists
        with self.assertRaises(TypeError):
            client.datasets.get(123)

    def test_dataset_push_method_updates_in_place(self) -> None:
        client, _, _ = make_client({"POST /v1/datasets/support/records": json_reply({**DATASET, "version": 2, "record_count": 3})})
        ds = grad.Dataset.from_api(DATASET, client)
        self.assertIs(ds.push([{"prompt": "x"}]), ds)
        self.assertEqual((ds.version, ds.record_count), (2, 3))

    def test_dataset_delete(self) -> None:
        client, sender, _ = make_client({"DELETE /v1/datasets/support": Reply(204)})
        client.datasets.delete("support")
        ds = grad.Dataset.from_api(DATASET, client)
        ds.delete()
        self.assertEqual([(r.method, r.path) for r in sender.sent], [("DELETE", "/v1/datasets/support"), ("DELETE", "/v1/datasets/support")])


class RunTests(unittest.TestCase):
    def test_plan_readout(self) -> None:
        client, sender, _ = make_client({"POST /v1/runs/plan": json_reply(fixture("python-plan.json"))})
        plan = client.runs.plan(dataset="support", name="support-sft", recipe=SFTRecipe(model="test/tiny-qwen3"), max_cost_usd=5)
        self.assertEqual(sender.sent[0].json, {"dataset": "support", "name": "support-sft", "recipe": {"kind": "sft", "model": "test/tiny-qwen3"}, "max_cost_usd": 5})
        text = str(plan)
        for needle in ("Dataset     support v1", "BySession(0.1", "LoRA(rank=32, alpha=32)", "qwen3@3 (pinned)", "AdamW(lr=0.001", "Estimate", "cap max_cost_usd=5", "Warnings    2", "! The eval split is empty"):
            self.assertIn(needle, text)
        self.assertIn("Duration    ~66s\n", text)
        local = grad.Plan.from_api({**fixture("python-plan.json"), "estimated_duration_s": 0}, client)
        self.assertNotIn("Duration", str(local))
        self.assertNotIn("GPU", text)  # the CPU test model needs none
        self.assertEqual((plan.estimated_duration_s, plan.min_gpu_memory_gb), (66, None))
        # Optimizer line reflects actual resolved optimizer settings (never hardcoded grad_clip=1.0).
        base_plan = fixture("python-plan.json")
        custom_opt = grad.Plan.from_api(
            {
                **base_plan,
                "resolved_config": {
                    **base_plan["resolved_config"],
                    "optimizer": {"kind": "adamw", "betas": [0.8, 0.9], "weight_decay": 0.01, "grad_clip": 0.5},
                },
            },
            client,
        )
        custom_text = str(custom_opt)
        self.assertIn("betas=(0.8, 0.9), weight_decay=0.01, grad_clip=0.5", custom_text)
        self.assertNotIn("grad_clip=1.0", custom_text)
        # Embedding plans omit irrelevant LLM template/thinking/train_on fields.
        emb_plan = grad.Plan.from_api(
            {
                **base_plan,
                "resolved_config": {
                    **base_plan["resolved_config"],
                    "recipe_kind": "embedding",
                    "model": "baai/bge-small-en-v1.5",
                    "adapter": {"kind": "encoder_full"},
                    "recipe_params": {"pool": "cls", "loss": {"kind": "infonce", "temp": 0.05}},
                },
            },
            client,
        )
        emb_text = str(emb_plan)
        self.assertIn("Recipe      embedding · model baai/bge-small-en-v1.5 · full encoder", emb_text)
        self.assertNotIn("Template", emb_text)
        self.assertNotIn("thinking=", emb_text)
        self.assertNotIn("train_on=", emb_text)
        sized = grad.Plan.from_api({**fixture("python-plan.json"), "estimated_duration_s": 1700, "min_gpu_memory_gb": 44}, client)
        self.assertIn("Duration    ~28 min", str(sized))
        self.assertNotIn("Device      ", str(sized))
        long = grad.Plan.from_api({**fixture("python-plan.json"), "estimated_duration_s": 9000}, client)
        self.assertIn("Duration    ~2.5 h\n", str(long))
        self.assertIs(plan.resolved_recipe, plan.resolved_config)
        self.assertEqual(plan.resolved_config.adapter.rank, 32)
        self.assertEqual(plan.resolved_config["model"], "test/tiny-qwen3")
        with self.assertRaises(AttributeError) as ctx:
            plan.resolved_config.nope  # noqa: B018
        self.assertIn("fields:", str(ctx.exception))
        self.assertIn("Plan(", repr(plan))

    def test_plan_readout_variants(self) -> None:
        data = fixture("python-plan.json")
        data = copy.deepcopy(data)
        data["resolved_config"]["adapter"] = {"kind": "prefix_kv", "num_tokens": 512}
        data["resolved_config"]["thinking"] = True
        data["resolved_config"]["recipe_params"] = {"context_text": "x" * 50, "teacher": "t"}
        data["estimated_tokens"] = 38_000_000
        data["estimated_cost_usd"] = 15.2
        plan = grad.Plan.from_api(data)
        text = str(plan)
        self.assertIn("PrefixKV(num_tokens=512)", text)
        self.assertIn("thinking=on", text)
        self.assertIn("context_text=<50 chars>", text)
        self.assertIn("~38.0M tokens (~$15.20", text)
        self.assertNotIn("Teacher", text)
        data["teacher"] = {"model": "qwen/qwen3-32b", "price_per_million_tokens": 1.2, "estimated_tokens": 2_000_000, "estimated_cost_usd": 2.4}
        data["labeling"] = {"estimated_model_calls": 1200, "estimated_judge_calls": 0, "estimated_cost_usd": 0.42}
        text = str(grad.Plan.from_api(data))
        self.assertIn("Teacher     qwen/qwen3-32b: ~2.0M tokens, ~$2.40", text)
        self.assertIn("Labeling    1,200 model · 0 judge calls, ~$0.42", text)
        for adapter, expected in (({"kind": "encoder_full"}, "full encoder"), ({"kind": "lora", "rank": 8, "alpha": 32, "merge_on_export": True}, "merge_on_export"), (None, "—"), ({"kind": "frozen_head"}, "frozen_head")):
            data["resolved_config"]["adapter"] = adapter
            self.assertIn(expected, str(grad.Plan.from_api(data)))

    def test_create_surfaces_the_plan_warnings(self) -> None:
        dup = "run support-sft is already running (run_abc); this starts a second one."
        client, _, _ = make_client({"POST /v1/runs": json_reply({**RUN_Q, "warnings": [dup]}, 202)})
        with self.assertWarns(UserWarning) as caught:
            run = client.runs.create("support", name="support-sft", recipe={"kind": "sft"})
        self.assertEqual(str(caught.warning), dup)
        self.assertEqual(run.warnings, [dup])
        quiet, _, _ = make_client({"POST /v1/runs": json_reply(RUN_Q, 202)})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(quiet.runs.create("support", name="a", recipe={"kind": "sft"}).warnings, [])
        text = str(grad.Plan.from_api({**fixture("python-plan.json"), "cost_breakdown": {"train_usd": 2.61, "teacher_usd": 0, "eval_usd": 0.004}}))
        self.assertIn("Breakdown   train ~$2.61 · teacher ~$0.00 · evals ~$0.0040 (held-out evals during training aren't billed)", text)

    def test_run_arguments(self) -> None:
        client, sender, _ = make_client({"POST /v1/runs": json_reply(RUN_Q, 202)})
        run = client.runs.create(dataset=grad.Dataset.from_api(DATASET), name="support-sft", recipe={"kind": "sft"}, split=grad.splits.ByGroup(0.2))
        self.assertEqual(sender.sent[0].json["split"], {"strategy": "by_group", "eval_fraction": 0.2})
        self.assertIsInstance(run, grad.Run)
        self.assertFalse(run.done)
        self.assertIsNone(run.artifact)
        for bad in ({"max_cost_usd": 0}, {"max_cost_usd": True}, {"max_cost_usd": float("inf")}):
            with self.assertRaises(ValueError):
                client.runs.create("support", name="a", recipe={"kind": "sft"}, **bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            client.runs.create(name="a", recipe={"kind": "sft"})
        with self.assertRaises(TypeError):
            client.runs.create("support", name="a", recipe=None)
        with self.assertRaises(TypeError):
            client.runs.create([{"prompt": "x"}], name="a", recipe={"kind": "sft"})
        with self.assertRaises(ValueError):
            client.runs.create("support", name="Bad Name", recipe={"kind": "sft"})
        self.assertEqual(client.runs.create("support", name="a", recipe=grad.GRPORecipe(validator="math")).id, RUN_ID)
        self.assertEqual(len(sender.sent), 2)
        self.assertEqual(client.runs.create({"name": "support"}, name="b", recipe={"kind": "sft"}).id, RUN_ID)

    def test_poll_waits_bound_cli_renewal(self) -> None:
        client, _, _ = make_client({})
        login = mock.Mock()
        login.token.side_effect = TimeoutError
        with mock.patch.object(client._transport, "_login_for", return_value=login):
            for wait in (
                lambda: client.runs.wait(RUN_ID, timeout=1, progress=False),
                lambda: client.runs.wait(RUN_ID, timeout=1, progress=False, on_event=lambda _: None),
                lambda: client.evals.wait("eval_1", timeout=1),
            ):
                with self.assertRaises(grad.WaitTimeoutError):
                    wait()
                self.assertIn("deadline", login.token.call_args.kwargs)
                self.assertIsNone(client._transport._poll_deadline.get())
                login.reset_mock()

    def test_wait_polls_with_backoff_and_tolerates_transient_errors(self) -> None:
        running = with_status(RUN_Q, "running")
        client, sender, clock = make_client({f"GET /v1/runs/{RUN_ID}": [json_reply(RUN_Q), json_reply(running), problem(502, "bad"), refused(), json_reply(running), json_reply(RUN_C)]}, max_retries=0)
        statuses: list[str] = []
        run = client.runs.create  # silence unused
        run = client.runs.wait(RUN_ID, on_status=lambda r: statuses.append(r.status))
        self.assertEqual(run.status, "completed")
        self.assertEqual(statuses, ["queued", "running", "completed"])
        self.assertEqual(clock.sleeps, [0.5, 0.75, 1.125, 1.6875, 2.53125])
        self.assertEqual(len(sender.sent), 6)
        self.assertEqual(run.artifact_id, RUN_C["artifact_id"])
        self.assertEqual(run.eval_report.metric_name, "eval_loss")  # type: ignore[union-attr]
        self.assertEqual(run.latest_metric.step, 1)  # type: ignore[union-attr]
        self.assertTrue(run.succeeded)

    def test_eval_report_and_metric_points_are_typed(self) -> None:
        report = {
            "metric_name": "eval_loss",
            "selected_step": 3,
            "best_step": 3,
            "final_step": 4,
            "train_records": 90,
            "eval_records": 10,
            "warnings": [],
            "eval_loss": 0.41,
            "candidates": ["a", "b"],
            "fallback_model": "b",
            "pareto_summary": {"target_max_drop": 0.02, "quality_drop": 0.008, "quality_drop_ci95": [-0.004, 0.019], "temperature": 1.3},
            "heads": {"intent": {"type": "choice", "accuracy": 0.9}},
            "future_field": 1,
        }
        metric = {"seq": 1, "attempt": 1, "step": 4, "loss": 0.5, "tokens": 1, "cost_usd": 0.0, "timestamp": "now", "eval_metrics": {"eval_loss": 0.41}}
        body = {**RUN_C, "eval_report": report, "latest_metric": metric}
        client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}": json_reply(body)})
        run = client.runs.get(RUN_ID)
        ev = run.eval_report
        assert isinstance(ev, grad.EvalReport)
        self.assertEqual((ev.selected_step, ev.eval_loss, ev.metric, ev.candidates), (3, 0.41, 0.41, ["a", "b"]))
        assert isinstance(ev.pareto_summary, grad.RouterParetoSummary)
        self.assertEqual(ev.pareto_summary.quality_drop_ci95, [-0.004, 0.019])
        self.assertIsNone(ev.pareto_summary.offload_rate)
        self.assertEqual(ev.heads.intent.accuracy, 0.9)  # type: ignore[union-attr]
        self.assertEqual((ev["future_field"], ev.future_field), (1, 1))
        self.assertIsNone(ev.preference_accuracy)
        self.assertIn("pareto_summary=RouterParetoSummary(quality_drop=0.008", repr(ev))
        self.assertEqual(run.latest_metric.eval_metrics, {"eval_loss": 0.41})  # type: ignore[union-attr]
        self.assertIsNone(grad.EvalReport.from_api({"metric_name": "x"}).metric)

    def test_wait_backoff_caps_at_five_seconds(self) -> None:
        client, _, clock = make_client({f"GET /v1/runs/{RUN_ID}": [*[json_reply(RUN_Q)] * 12, json_reply(RUN_C)]})
        client.runs.wait(RUN_ID)
        self.assertEqual(max(clock.sleeps), 5.0)

    def test_wait_without_timeout_still_gives_up(self) -> None:
        from grad import _resources

        self.assertEqual(_resources.DEFAULT_WAIT_TIMEOUT, 24 * 3600)
        client, _, clock = make_client({f"GET /v1/runs/{RUN_ID}": json_reply(RUN_Q)})
        with mock.patch.object(_resources, "DEFAULT_WAIT_TIMEOUT", 60.0):
            with self.assertRaises(grad.WaitTimeoutError) as ctx:
                client.runs.wait(RUN_ID)
        self.assertIn("after 60s", str(ctx.exception))
        self.assertAlmostEqual(sum(clock.sleeps), 60, delta=0.01)

    def test_wait_timeout_and_failure(self) -> None:
        client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}": json_reply(RUN_Q)})
        with self.assertRaises(grad.WaitTimeoutError) as ctx:
            client.runs.wait(RUN_ID, timeout=10)
        self.assertIsInstance(ctx.exception, TimeoutError)
        self.assertEqual(ctx.exception.resource.status, "queued")
        self.assertIn("keeps running", str(ctx.exception))
        failed = with_status(RUN_Q, "failed", error="DPORunner requires preference pairs")
        client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}": json_reply(failed)})
        with self.assertRaises(grad.RunFailedError) as fctx:
            client.runs.wait(RUN_ID)
        self.assertEqual(fctx.exception.error, "DPORunner requires preference pairs")
        self.assertEqual(fctx.exception.run.status, "failed")
        self.assertEqual(client.runs.wait(RUN_ID, raise_on_failure=False).status, "failed")
        # Like every SDK: cancelled and stopped_budget raise too (a partial run never deploys silently).
        for status in ("cancelled", "stopped_budget"):
            client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}": json_reply(with_status(RUN_Q, status))})
            with self.assertRaises(grad.RunFailedError) as sctx:
                client.runs.wait(RUN_ID)
            self.assertEqual((sctx.exception.run.status, sctx.exception.code), (status, f"run_{status}"))
            self.assertEqual(client.runs.wait(RUN_ID, raise_on_failure=False).status, status)
            run = client.runs.get(RUN_ID)
            run.status = "running"
            with self.assertRaises(grad.RunFailedError):
                run.wait()
            self.assertEqual(run.status, status)
        self.assertIn("run.resume(max_cost_usd=", str(sctx.exception))
        client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}": problem(404, "run_not_found")})
        with self.assertRaises(grad.NotFoundError):
            client.runs.wait(RUN_ID)

    def test_run_wait_updates_in_place_and_chains(self) -> None:
        client, _, _ = make_client({"POST /v1/runs": json_reply(RUN_Q, 202), f"GET /v1/runs/{RUN_ID}": json_reply(RUN_C)})
        run = client.runs.create("support", name="support-sft", recipe=SFTRecipe())
        same = run.wait()
        self.assertIs(same, run)
        self.assertEqual(run.status, "completed")
        self.assertIs(run.refresh(), run)

    def test_wait_with_on_metric_streams_sse(self) -> None:
        stream = fixture("run-events.sse")
        rid = fixture("run-events-page.json")["run_id"]
        client, sender, _ = make_client({f"GET /v1/runs/{rid}/events": Reply(200, stream, {"content-type": "text/event-stream"})})
        seen: list[grad.MetricPoint] = []
        run = client.runs.wait(rid, on_metric=seen.append)
        self.assertEqual([m.step for m in seen], [1, 2, 3])
        self.assertEqual(run.status, "completed")
        self.assertEqual(sender.sent[0].header("Accept"), "text/event-stream")
        self.assertGreater(seen[0].loss or 0, 0)
        self.assertIsNone(seen[0].eval_metrics)
        self.assertEqual(seen[1].eval_metrics, {"eval_loss": 0.52})

    def test_sse_reconnects_with_last_event_id_and_dedupes(self) -> None:
        def metric(seq: int, step: int) -> str:
            point = {"seq": seq, "attempt": 1, "step": step, "loss": 0.5, "tokens": 1, "cost_usd": 0.0, "timestamp": "now"}
            event = {"type": "metric", "run_id": RUN_ID, "seq": seq, "attempt": 1, "timestamp": "now", "step": step, "metric": point}
            return f"event: metric\nid: {seq}\ndata: {json.dumps(event)}\n\n"

        done = {"type": "completed", "run_id": RUN_ID, "seq": 3, "attempt": 1, "timestamp": "now", "run": RUN_C}
        status = f"event: completed\ndata: {json.dumps(done)}\n\n"
        first = Reply(200, headers={"content-type": "text/event-stream"}, chunks=[(": hi\n\nretry: 200\n\n" + metric(1, 1) + metric(2, 2)).encode()], error=ConnectionResetError("drop"))
        second = Reply(200, (metric(2, 2) + metric(3, 3) + status), {"content-type": "text/event-stream"})
        client, sender, clock = make_client({f"GET /v1/runs/{RUN_ID}/events": [first, problem(503, "busy"), second]}, max_retries=0)
        steps = [m.step for m in client.runs.metrics(RUN_ID, follow=True)]
        self.assertEqual(steps, [1, 2, 3])
        self.assertEqual([s.header("Last-Event-ID") for s in sender.sent], [None, "2", "2"])
        self.assertTrue(all(0 < s <= 10 for s in clock.sleeps))
        after = [m.step for m in client.runs.metrics(RUN_ID, follow=True, after_step=1)]
        self.assertEqual(after, [2, 3], "after_step drops earlier steps (the fake replays its last reply)")

    def test_sse_stream_ending_without_completed_reconnects(self) -> None:
        empty = Reply(200, ": ping\n\n", {"content-type": "text/event-stream"})
        done = {"type": "completed", "run_id": RUN_ID, "seq": 1, "attempt": 1, "timestamp": "now", "run": RUN_C}
        final = Reply(200, f"event: completed\ndata: {json.dumps(done)}\n\n", {"content-type": "text/event-stream"})
        client, sender, _ = make_client({f"GET /v1/runs/{RUN_ID}/events": [empty, final]})
        self.assertEqual(list(client.runs.metrics(RUN_ID, follow=True, after_step=0)), [])
        self.assertEqual(len(sender.sent), 2)

    def test_sse_gives_up_after_repeated_failures(self) -> None:
        client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}/events": refused()}, max_retries=0)
        with self.assertRaises(grad.APIConnectionError):
            list(client.runs.metrics(RUN_ID, follow=True))
        bad = Reply(200, ": ping\n\n", {"content-type": "text/event-stream"})
        client, _, _ = make_client({f"GET /v1/runs/{RUN_ID}/events": bad})
        with self.assertRaises(grad.APIConnectionError) as ctx:
            list(client.runs.metrics(RUN_ID, follow=True))
        self.assertIn("Lost the event stream", str(ctx.exception))

    def test_sse_falls_back_to_polling_when_a_proxy_strips_the_stream(self) -> None:
        page = fixture("run-events-page.json")
        rid, data = page["run_id"], page["data"]
        half = {**page, "data": data[:9], "status": "running", "tail_cursor": "tail-9"}
        client, sender, _ = make_client(
            {
                f"GET /v1/runs/{rid}/events": [
                    json_reply({"data": [], "next_cursor": None, "tail_cursor": "tail-0", "status": "queued", "run_id": rid}),
                    json_reply(half),
                    json_reply(half),  # a repeat: deduplicated by seq
                    refused(),
                    json_reply({**page, "data": data[5:]}),
                ],
            },
            max_retries=0,
        )
        seen: list[int] = []
        run = client.runs.wait(rid, on_metric=lambda m: seen.append(m.step))
        self.assertEqual(seen, [1, 2, 3])
        self.assertEqual(run.status, "completed")
        cursors = [s.query.get("cursor") for s in sender.sent if s.path.endswith("/events")]
        self.assertIn(["tail-9"], cursors, "polling tails with tail_cursor")

    def test_wait_timeout_while_streaming(self) -> None:
        client, _, clock = make_client({f"GET /v1/runs/{RUN_ID}/events": Reply(200, ": ping\n\n", {"content-type": "text/event-stream"}), f"GET /v1/runs/{RUN_ID}": json_reply(RUN_Q)})
        with self.assertRaises(grad.WaitTimeoutError):
            client.runs.wait(RUN_ID, timeout=5, on_metric=lambda m: None)
        self.assertGreaterEqual(clock.now, 1005)

    def test_metrics_pages(self) -> None:
        page = fixture("python-metrics-page.json")
        client, sender, _ = make_client({f"GET /v1/runs/{RUN_ID}/metrics": [json_reply({**page, "next_cursor": "c2"}), json_reply(page)]})
        run = grad.Run.from_api(RUN_C, client)
        points = list(run.metrics())
        self.assertEqual([p.step for p in points], [1, 1])
        self.assertEqual(len(sender.sent), 2, "next_cursor is null on the last page")
        self.assertEqual(sender.sent[1].query["cursor"], ["c2"])
        self.assertIn("MetricPoint(", repr(points[0]))

    def test_examples_page_through_with_filters(self) -> None:
        example = {"id": "e0", "record_id": "r0", "session_id": None, "fold": "report", "messages": [{"role": "user", "content": "hi"}], "truncated": False, "router": {"scores": {"a": 1.0}, "probabilities": {"a": 0.9}, "pick": "a", "oracle": "a", "quality_kept": True, "cheaper": None}, "decision": None}
        pages = [
            json_reply({"run_id": RUN_ID, "available": True, "total": 2, "data": [example], "next_cursor": "c2"}),
            json_reply({"run_id": RUN_ID, "available": True, "total": 2, "data": [{**example, "id": "e1"}], "next_cursor": None}),
        ]
        client, sender, _ = make_client({f"GET /v1/runs/{RUN_ID}/examples": pages})
        examples = grad.Run.from_api(RUN_Q, client).examples(filter="disagree", q="hi", pick="a")
        self.assertEqual([e.id for e in examples], ["e0", "e1"])
        self.assertEqual(examples[0].router.pick, "a")
        self.assertEqual(sender.sent[0].query["filter"], ["disagree"])
        self.assertEqual(sender.sent[0].query["pick"], ["a"])
        self.assertEqual(sender.sent[0].query["limit"], ["500"])
        self.assertEqual(sender.sent[1].query["cursor"], ["c2"])

    def test_cancel_resume_checkpoints_promote(self) -> None:
        ckpts = fixture("python-checkpoints-page.json")
        art = fixture("python-artifact.json")
        client, sender, _ = make_client(
            {
                f"POST /v1/runs/{RUN_ID}/cancel": json_reply(with_status(RUN_Q, "cancelled")),
                f"POST /v1/runs/{RUN_ID}/resume": json_reply(with_status(RUN_Q, "queued")),
                f"GET /v1/runs/{RUN_ID}/checkpoints": json_reply(ckpts),
                f"POST /v1/checkpoints/{ckpts['data'][0]['id']}/promote": json_reply(art, 201),
            }
        )
        run = grad.Run.from_api(RUN_Q, client)
        self.assertEqual(run.cancel().status, "cancelled")
        self.assertEqual(run.resume(max_cost_usd=40).status, "queued")
        self.assertEqual(sender.sent[1].json, {"max_cost_usd": 40})
        self.assertEqual(client.runs.resume(RUN_ID).status, "queued")
        self.assertEqual(sender.sent[2].json, {})
        checkpoints = run.checkpoints()
        self.assertEqual(checkpoints[0].step, 1)
        promoted = checkpoints[-1].promote(name="fast-diff-merge")
        self.assertEqual(sender.sent[-1].json, {"name": "fast-diff-merge"})
        self.assertIsInstance(promoted, grad.Artifact)
        client.checkpoints.promote(ckpts["data"][0]["id"])
        self.assertEqual(sender.sent[-1].json, {})

    def test_run_artifact_and_list(self) -> None:
        art = fixture("python-artifact.json")
        client, sender, _ = make_client(
            {
                f"GET /v1/artifacts/{RUN_C['artifact_id']}": json_reply(art),
                "GET /v1/runs": json_reply(fixture("python-runs-page.json")),
            }
        )
        run = grad.Run.from_api(RUN_C, client)
        artifact = run.artifact
        assert artifact is not None
        self.assertEqual(artifact.ref, f"{art['name']}@{art['version']}")
        self.assertEqual(artifact.provenance.source, "run")
        self.assertEqual(artifact.provenance.run_id, art["run_id"])
        self.assertEqual([r.id for r in client.runs.list(limit=1)], [RUN_ID])
        no_art = grad.Run.from_api(RUN_Q, client)
        self.assertIsNone(no_art.artifact)
        with self.assertRaises(RuntimeError) as ctx:
            no_art.download("x")
        self.assertIn("wait()", str(ctx.exception))
        with self.assertRaises(AttributeError):
            run.url  # noqa: B018


class ArtifactRegistryTests(unittest.TestCase):
    IMPORT: dict[str, Any] = {
        "id": "imp_1",
        "workspace_id": "ws_a",
        "status": "queued",
        "name": "my-lora",
        "base_model": "test/tiny-qwen3",
        "format": "peft_lora",
        "source": {"kind": "upload", "upload_id": "a" * 64, "repo": None, "revision": None},
        "artifact_id": None,
        "error": None,
        "error_code": None,
        "attempt": 0,
        "created_at": "t",
        "updated_at": "t",
    }
    ARTIFACT = {"id": "my-lora@2026-11-27-1", "name": "my-lora", "version": "2026-11-27-1"}

    def upload_routes(self, final: dict[str, Any]) -> dict[str, Any]:
        ticket = fixture("python-upload-ticket.json")
        return {
            "POST /v1/uploads": json_reply(ticket, 201),
            f"PUT {urllib.parse.urlsplit(ticket['url']).path}": json_reply({}),
            "POST /v1/artifact-imports": json_reply(self.IMPORT, 202),
            "GET /v1/artifact-imports/imp_1": [json_reply({**self.IMPORT, "status": "running"}), json_reply(final)],
            "GET /v1/artifacts/my-lora@2026-11-27-1": json_reply({**fixture("python-artifact.json"), **self.ARTIFACT}),
        }

    def test_upload_tars_a_directory_and_waits_for_the_artifact(self) -> None:
        ticket = fixture("python-upload-ticket.json")
        client, sender, _ = make_client(self.upload_routes({**self.IMPORT, "status": "completed", "artifact_id": self.ARTIFACT["id"]}))
        with tempfile.TemporaryDirectory() as tmp:
            lora = Path(tmp) / "My LoRA"
            (lora / "sub").mkdir(parents=True)
            (lora / "adapter_config.json").write_text("{}")
            (lora / "sub" / "x.bin").write_bytes(b"x")
            job = client.artifacts.upload(lora, base="test/tiny-qwen3")
            self.assertIsInstance(job, grad.ArtifactImport)
            self.assertFalse(job.done)
            art = job.wait()
        self.assertEqual(art.id, "my-lora@2026-11-27-1")
        up = sender.sent[0].json
        self.assertEqual((up["purpose"], up["filename"]), ("artifact_import", "upload.tar.gz"))
        with tarfile.open(fileobj=io.BytesIO(sender.sent[1].body or b""), mode="r:gz") as tar:
            self.assertEqual(sorted(tar.getnames()), ["adapter_config.json", "sub/x.bin"])
            self.assertEqual({m.mtime for m in tar.getmembers()}, {0})
        self.assertEqual(
            sender.sent[2].json,
            {"base_model": "test/tiny-qwen3", "format": "peft_lora", "name": "my-lora", "source": {"kind": "upload", "upload_id": ticket["upload_id"]}},
        )
        self.assertRegex(sender.sent[2].header("Idempotency-Key") or "", r"^[0-9a-f-]{36}$")

    def test_upload_failure_raises_a_422_naming_the_file(self) -> None:
        failed = {**self.IMPORT, "status": "failed", "error": "adapter_model.safetensors: tensor shape mismatch", "error_code": "invalid_artifact"}
        client, sender, _ = make_client(self.upload_routes(failed))
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bad-lora.tar.gz"
            archive.write_bytes(b"not really a tar")
            with self.assertRaises(grad.ArtifactImportFailedError) as ctx:
                client.artifacts.upload(archive, base="test/tiny-qwen3", format="peft_lora").wait()
            self.assertEqual(sender.sent[1].body, b"not really a tar")
            self.assertEqual(sender.sent[2].json["name"], "bad-lora")
            with self.assertRaises(ValueError):
                client.artifacts.upload(archive, base="b", format="onnx")
            with self.assertRaises(FileNotFoundError):
                client.artifacts.upload(Path(tmp) / "missing", base="b")
        err = ctx.exception
        self.assertEqual((err.code, err.status), ("invalid_artifact", 422))
        self.assertIn("adapter_model.safetensors", str(err))
        self.assertEqual(err.job.name, "my-lora")

    def test_from_hf_pins_and_delete(self) -> None:
        hf = {**self.IMPORT, "source": {"kind": "hf", "upload_id": None, "repo": "acme/lora", "revision": "main"}}
        client, sender, _ = make_client(
            {
                "POST /v1/artifact-imports": json_reply(hf, 202),
                "GET /v1/artifact-imports/imp_1": json_reply({**hf, "status": "running"}),
            }
        )
        job = client.artifacts.from_hf("hf://acme/lora@main", base="test/tiny-qwen3", integration="hf")
        self.assertEqual(job.source.repo, "acme/lora")
        self.assertEqual(sender.sent[0].json["source"], {"kind": "hf", "repo": "acme/lora", "revision": "main", "integration": "hf"})
        client.artifacts.from_hf("acme/lora", base="test/tiny-qwen3", revision="v1", name="x")
        self.assertEqual(
            sender.sent[-1].json, {"source": {"kind": "hf", "repo": "acme/lora", "revision": "v1"}, "base_model": "test/tiny-qwen3", "format": "peft_lora", "name": "x"}
        )
        with self.assertRaises(ValueError):
            client.artifacts.from_hf("hf://acme/lora@a", base="b", revision="b")
        with self.assertRaises(ValueError):
            client.artifacts.from_hf("hf://../x", base="b")
        with self.assertRaises(grad.WaitTimeoutError):
            job.wait(timeout=3)

    def test_artifacts_list(self) -> None:
        client, sender, _ = make_client(
            {
                "GET /v1/artifacts": json_reply(fixture("python-artifacts-page.json")),
                "GET /v1/artifact-imports": json_reply({"data": [self.IMPORT], "next_cursor": None}),
                "GET /v1/checkpoints/ckpt_1": json_reply({"id": "ckpt_1", "step": 10, "size_bytes": 1024, "created_at": "2026-11-28T00:00:00Z"}),
                "GET /v1/keys/key_1": json_reply({"id": "key_1", "name": "ci", "prefix": "grad_1234", "scopes": ["runs:read"], "created_at": "2026-11-28T00:00:00Z", "revoked_at": None}),
            }
        )
        arts = list(client.artifacts.list(name="support-sft"))
        self.assertEqual(sender.sent[0].query["name"], ["support-sft"])
        self.assertTrue(arts)
        self.assertEqual(str(arts[0]), arts[0].ref)
        imports = list(client.artifacts.list_imports(status="queued"))
        self.assertEqual([i.id for i in imports], ["imp_1"])
        self.assertEqual(sender.sent[-1].query["status"], ["queued"])
        self.assertEqual(client.checkpoints.get("ckpt_1").id, "ckpt_1")
        self.assertEqual(client.keys.get("key_1").id, "key_1")

class EvalTests(unittest.TestCase):
    def rubric(self) -> Rubric:
        return Rubric([validators.NonEmpty(), Scorer("short", fn=lambda t: 1.0 if len(t.text) < 200 else 0.0)])

    def test_plan_body_and_readout(self) -> None:
        client, sender, _ = make_client({"POST /v1/evals/plan": json_reply(fixture("python-eval-plan.json"))})
        art = grad.Artifact.from_api(fixture("python-artifact.json"))
        plan = client.evals.plan(models=["test/tiny-qwen3", art], dataset="support", rubric=self.rubric(), samples=4, temperature=0.7, baseline="test/tiny-qwen3", pass_threshold=0.5, max_tokens=256, limit=10, name="sql-eval", dataset_version=1)
        body = sender.sent[0].json
        self.assertEqual(body["models"], ["test/tiny-qwen3", art.ref])
        self.assertEqual(body["rubric"][1], {"name": "short", "kind": "code", "runtime": "local", "weight": 1.0})
        self.assertEqual((body["samples"], body["temperature"], body["baseline"]), (4, 0.7, "test/tiny-qwen3"))
        text = str(plan)
        self.assertIn("short", text)
        self.assertIn("run in this process", text)

    def test_post_scores_chunks_and_sums_accepted(self) -> None:
        def handler(sent: Any) -> Any:
            return json_reply({"accepted": len(sent.json["scores"]), "status": "awaiting_scores", "pending_local_scores": 0})

        client, sender, _ = make_client(handler=handler)
        scores = [{"output_id": f"out_{i}", "scorer": "short", "score": 1.0} for i in range(2500)]
        result = client.evals.post_scores("eval_1", scores)
        self.assertEqual([len(s.json["scores"]) for s in sender.sent], [1000, 1000, 500])
        self.assertEqual(result["accepted"], 2500)

    def test_eval_inputs(self) -> None:
        client, sender, _ = make_client({"POST /v1/evals/plan": json_reply(fixture("python-eval-plan.json"))})
        client.evals.plan(models="test/tiny-qwen3", dataset="support", rubric=[{"name": "x", "kind": "validator", "validator": "json"}])
        body = sender.sent[0].json
        self.assertEqual(body, {"models": ["test/tiny-qwen3"], "dataset": "support", "rubric": [{"name": "x", "kind": "validator", "validator": "json"}]})
        with self.assertRaises(ValueError):
            client.evals.plan(models=[], dataset="d")
        with self.assertRaises(TypeError):
            client.evals.plan(models=["m"], dataset="d", max_cost_usd=1)  # type: ignore[call-arg]

    def test_local_scorer_sample_uses_eval_dataset_version(self) -> None:
        for version in (2, None):
            with self.subTest(version=version):
                client, sender, _ = make_client({
                    "GET /v1/datasets/support/records": json_reply(fixture("python-dataset-records-page.json")),
                    "POST /v1/evals": json_reply(fixture("python-eval-queued.json"), 202),
                })
                client.evals.create(models=["m"], dataset="support", dataset_version=version, rubric=self.rubric())
                sample, create = sender.sent
                self.assertEqual(sample.query.get("version"), ["2"] if version else None)
                self.assertEqual(create.json.get("dataset_version"), version)

    def test_create_dry_runs_local_scorers_first(self) -> None:
        def broken(traj: grad.Trajectory) -> float:
            return traj.metadata["missing"]  # type: ignore[no-any-return]

        client, sender, _ = make_client({"GET /v1/datasets/support/records": json_reply(fixture("python-dataset-records-page.json"))})
        with self.assertRaises(grad.ScorerError) as ctx:
            client.evals.create(models=["m"], dataset="support", rubric=Rubric([Scorer("broken", fn=broken)]))
        self.assertIn("dry run", str(ctx.exception))
        self.assertEqual(sender.paths(), ["GET /v1/datasets/support/records"])

    def test_full_local_scorer_flow(self) -> None:
        queued = fixture("python-eval-queued.json")
        awaiting = fixture("python-eval-awaiting.json")
        completed = fixture("python-eval-completed.json")
        outputs = fixture("python-eval-outputs-page.json")
        eid = queued["id"]
        client, sender, clock = make_client(
            {
                "GET /v1/datasets/support/records": json_reply(fixture("python-dataset-records-page.json")),
                "POST /v1/evals": json_reply(queued, 202),
                f"GET /v1/evals/{eid}": [json_reply(queued), json_reply(awaiting), json_reply(awaiting), json_reply(completed)],
                f"GET /v1/evals/{eid}/outputs": [json_reply(outputs), json_reply({"data": [], "next_cursor": None})],
                f"POST /v1/evals/{eid}/scores": json_reply(fixture("python-eval-scores-response.json")),
                f"GET /v1/evals/{eid}/failures": json_reply(fixture("python-eval-failures-nonempty.json")),
                "POST /v1/datasets/sql-hard-cases/records": json_reply({**DATASET, "name": "sql-hard-cases"}),
                f"GET /v1/evals/{eid}/results": json_reply(fixture("python-eval-results-page.json")),
            }
        )
        ev = client.evals.create(name="support-eval", models=["test/tiny-qwen3"], dataset="support", rubric=self.rubric()).wait()
        self.assertEqual(ev.status, "completed")
        posted = [s for s in sender.sent if s.path.endswith("/scores")]
        self.assertEqual(len(posted), 1)
        scores = posted[0].json["scores"]
        self.assertEqual({s["output_id"] for s in scores}, {o["id"] for o in outputs["data"]})
        self.assertTrue(all(s["scorer"] == "short" and s["score"] == 1.0 for s in scores))
        outputs_q = [s for s in sender.sent if s.path.endswith("/outputs")][0]
        self.assertEqual(outputs_q.query["missing_scorer"], ["short"])
        table = ev.summary_table()
        self.assertIn("overall (95% CI)", table)
        self.assertIn("test/tiny-qwen3", table)
        self.assertIn("pass@1", table)
        self.assertEqual(str(ev), table)
        with self.assertRaises(grad.NotAvailableInV0Error):
            ev.summary_table(by="check")
        failures = ev.failures(model="test/tiny-qwen3", threshold=1.0)
        self.assertEqual(len(failures), 2)
        self.assertIsInstance(failures[0], grad.EvalResult)
        self.assertEqual([f.score for f in failures], [0.4, 0.4])
        hard = failures.to_dataset("sql-hard-cases", metadata={"round": 2})
        self.assertEqual(hard.name, "sql-hard-cases")
        pushed = sender.sent[-1].json
        self.assertEqual(pushed["metadata"], {"mined_from_eval": eid, "round": 2})
        self.assertEqual(len(pushed["records"]), 2)
        with self.assertRaises(ValueError):
            grad.EvalFailures(eid, [], client).to_dataset("empty")
        results = list(ev.results())
        self.assertTrue(results)
        self.assertIn("EvalFailures", repr(failures))
        self.assertLessEqual(max(clock.sleeps), 5)

    def test_truncated_score_response_rechecks_eval_before_another_submission(self) -> None:
        awaiting = fixture("python-eval-awaiting.json")
        eid = awaiting["id"]
        status = f"GET /v1/evals/{eid}"
        scores = f"POST /v1/evals/{eid}/scores"
        client, sender, _ = make_client({
            status: [awaiting, awaiting, fixture("python-eval-completed.json")],
            f"{status}/outputs": fixture("python-eval-outputs-page.json"),
            scores: [Reply(chunks=[b'{"accepted":'], error=ConnectionResetError()), problem(409, "eval_not_awaiting_scores")],
        })
        with client:
            self.assertEqual(client.evals.wait(eid, timeout=5, rubric=self.rubric()).status, "completed")
        self.assertEqual(sender.paths(), [status, status, f"{status}/outputs", scores, status])

    def test_score_poll_retries_before_headers_and_preserves_a_truncated_conflict(self) -> None:
        awaiting = fixture("python-eval-awaiting.json")
        eid = awaiting["id"]
        status = f"GET /v1/evals/{eid}"
        scores = f"POST /v1/evals/{eid}/scores"
        client, sender, _ = make_client({
            status: awaiting,
            f"{status}/outputs": fixture("python-eval-outputs-page.json"),
            scores: [refused(), Reply(status=409, error=ConnectionResetError())],
        })
        with client, self.assertRaises(grad.ConflictError):
            client.evals.wait(eid, timeout=5, rubric=self.rubric())
        self.assertEqual(sender.paths().count(scores), 2)

    def test_score_submission_gets_normal_http_timeout_after_slow_scoring(self) -> None:
        from grad.deployed import timed_request

        awaiting = fixture("python-eval-awaiting.json")
        eid = awaiting["id"]
        status = f"GET /v1/evals/{eid}"
        outputs = fixture("python-eval-outputs-page.json")["data"][:1]
        client, sender, clock = make_client({
            status: [awaiting, awaiting, fixture("python-eval-completed.json")],
            f"{status}/outputs": [{"data": outputs}, {"data": []}],
            f"POST /v1/evals/{eid}/scores": {"accepted": 1},
        }, timeout=15)

        def score(_trajectory: Any) -> float:
            clock.sleep(599)
            return 1.0

        with client, mock.patch("grad.deployed.timed_request", wraps=timed_request) as request:
            self.assertEqual(client.evals.wait(eid, timeout=600, rubric=Rubric([Scorer("short", fn=score)])).status, "completed")
        self.assertEqual([call.kwargs["attempt_timeout"] for call in request.call_args_list if call.args[1] == "POST"], [15])
        self.assertEqual(sender.paths().count(f"POST /v1/evals/{eid}/scores"), 1)

    def test_score_slot_admission_uses_wait_deadline_before_http_timeout(self) -> None:
        from grad.deployed import timed_request

        awaiting = fixture("python-eval-awaiting.json")
        eid = awaiting["id"]
        status = f"GET /v1/evals/{eid}"
        scores = f"POST /v1/evals/{eid}/scores"
        for queued in (0.75, 1.0, 1.25):
            client, sender, clock = make_client({
                status: [awaiting, awaiting, fixture("python-eval-completed.json")],
                f"{status}/outputs": [fixture("python-eval-outputs-page.json"), {"data": []}],
                scores: {"accepted": 1},
            }, timeout=15)
            slots = client._transport._poll_slots
            acquire = slots.acquire

            wait_until = clock.now + 1

            def delayed_acquire(*, deadline: float) -> float:
                self.assertEqual(deadline, wait_until)
                clock.sleep(queued)
                return acquire(deadline=deadline)

            def request(http: Any, method: str, url: str, **kwargs: Any) -> Any:
                if method != "POST":
                    return timed_request(http, method, url, **kwargs)
                with mock.patch.object(slots, "acquire", side_effect=delayed_acquire):
                    response, until = timed_request(http, method, url, **kwargs)
                self.assertEqual(until, clock.now + 15)
                return response, until

            with self.subTest(queued=queued), client, mock.patch("grad._transport.time", clock), mock.patch(
                "grad.deployed.time", clock
            ), mock.patch("grad.deployed.timed_request", side_effect=request):
                if queued >= 1:
                    with self.assertRaises(grad.WaitTimeoutError):
                        client.evals.wait(eid, timeout=1, rubric=self.rubric())
                else:
                    self.assertEqual(client.evals.wait(eid, timeout=1, rubric=self.rubric()).status, "completed")
                self.assertEqual(sender.paths().count(scores), int(queued < 1))
                self.assertEqual(slots.in_use, 0)

    def test_eval_wait_bounds_login_renewal_while_scoring_locally(self) -> None:
        awaiting = fixture("python-eval-awaiting.json")
        eid = awaiting["id"]
        status = f"GET /v1/evals/{eid}"
        outputs = f"{status}/outputs"
        scores = f"POST /v1/evals/{eid}/scores"
        for rejected in [outputs, scores]:
            with self.subTest(rejected=rejected):
                client, sender, _ = make_client({
                    status: awaiting,
                    outputs: problem(401, "unauthorized") if rejected == outputs else fixture("python-eval-outputs-page.json"),
                    scores: problem(401, "unauthorized"),
                })
                login = mock.Mock()

                def token(previous: str | None, *, deadline: float | None = None) -> str:
                    self.assertIsNotNone(deadline)
                    if previous is not None:
                        raise TimeoutError
                    return "grant"

                login.token.side_effect = token
                with client, mock.patch.object(client._transport, "_login_for", return_value=login), self.assertRaises(grad.WaitTimeoutError) as ctx:
                    client.evals.wait(eid, timeout=1, rubric=self.rubric())
                self.assertEqual(ctx.exception.resource.status, "awaiting_scores")
                self.assertEqual(sender.paths()[-1], rejected)
                login.reject.assert_called_once_with("grant")

    def test_awaiting_scores_without_rubric_is_a_clear_error(self) -> None:
        awaiting = fixture("python-eval-awaiting.json")
        client, _, _ = make_client({f"GET /v1/evals/{awaiting['id']}": json_reply(awaiting)})
        with self.assertRaises(grad.GradError) as ctx:
            client.evals.get(awaiting["id"]).wait()
        self.assertIn("wait(rubric=", str(ctx.exception))
        with self.assertRaises(grad.GradError) as ctx:
            client.evals.wait(awaiting["id"], rubric=Rubric([validators.JSON()]))
        self.assertIn("does not define them", str(ctx.exception))

    def test_scores_not_accepted_and_scorer_errors(self) -> None:
        awaiting = fixture("python-eval-awaiting.json")
        outputs = fixture("python-eval-outputs-page.json")
        eid = awaiting["id"]
        client, _, _ = make_client({f"GET /v1/evals/{eid}": json_reply(awaiting), f"GET /v1/evals/{eid}/outputs": json_reply(outputs), f"POST /v1/evals/{eid}/scores": json_reply({})})
        with self.assertRaises(grad.GradAPIError) as ctx:
            client.evals.score_pending(eid, self.rubric())
        self.assertEqual(ctx.exception.code, "scores_not_accepted")
        client, _, _ = make_client({f"GET /v1/evals/{eid}": json_reply(awaiting), f"GET /v1/evals/{eid}/outputs": json_reply(outputs)})
        with self.assertRaises(grad.ScorerError) as sctx:
            client.evals.score_pending(eid, Rubric([Scorer("short", fn=lambda t: 2.0)]))
        self.assertIn("output", str(sctx.exception))
        completed = fixture("python-eval-completed.json")
        client, _, _ = make_client({f"GET /v1/evals/{eid}": json_reply(completed)})
        self.assertEqual(client.evals.score_pending(eid, self.rubric()), 0)

    def test_eval_failed_cancelled_timeout_list(self) -> None:
        completed = fixture("python-eval-completed.json")
        eid = completed["id"]
        failed = {**completed, "status": "failed", "error": "inference endpoint returned 503"}
        client, _, _ = make_client({f"GET /v1/evals/{eid}": json_reply(failed)})
        with self.assertRaises(grad.EvalFailedError) as ctx:
            client.evals.wait(eid)
        self.assertIn("503", str(ctx.exception))
        self.assertEqual(ctx.exception.eval.status, "failed")
        self.assertEqual(ctx.exception.code, "eval_failed")
        self.assertEqual(client.evals.wait(eid, raise_on_failure=False).status, "failed")
        cancelled = {**completed, "status": "cancelled"}
        client, _, _ = make_client({f"GET /v1/evals/{eid}": json_reply(cancelled)})
        ev = grad.Eval.from_api({**completed, "status": "running"}, client)
        with self.assertRaises(grad.EvalFailedError) as ctx:
            ev.wait()
        self.assertIn("ended cancelled", str(ctx.exception))
        self.assertEqual(ctx.exception.code, "eval_cancelled")
        self.assertEqual(ev.status, "cancelled")
        self.assertEqual(client.evals.wait(eid, raise_on_failure=False).status, "cancelled")
        queued = fixture("python-eval-queued.json")
        client, _, _ = make_client(
            {
                f"GET /v1/evals/{eid}": [problem(503, "busy"), json_reply(queued)],
                f"POST /v1/evals/{eid}/cancel": json_reply({**completed, "status": "cancelled"}),
                "GET /v1/evals": json_reply({"data": [completed], "next_cursor": None}),
                f"GET /v1/evals/{eid}/outputs": json_reply(fixture("python-eval-outputs-page.json")),
            },
            max_retries=0,
        )
        with self.assertRaises(grad.WaitTimeoutError):
            client.evals.wait(eid, timeout=2)
        ev = grad.Eval.from_api(queued, client)
        self.assertEqual(ev.cancel().status, "cancelled")
        self.assertTrue(ev.done)
        self.assertEqual([e.id for e in client.evals.list()], [eid])
        outs = list(ev.outputs(model="test/tiny-qwen3"))
        traj = outs[0].trajectory()
        self.assertEqual(traj.messages[-1]["role"], "assistant")
        self.assertEqual(traj.text, outs[0].output)
        self.assertIn("(no summary yet", grad.Eval.from_api(queued).summary_table())

    def test_summary_table_with_baseline(self) -> None:
        completed = copy.deepcopy(fixture("python-eval-completed.json"))
        base = completed["summary"][0]
        completed["summary"] = [base, {**base, "model": "sql@latest", "vs_baseline": {"delta": 0.276, "ci_low": 0.24, "ci_high": 0.311}, "pass_at_k": {"1": 0.9, "4": 0.97}, "cost_per_1k_tasks_usd": None}]
        table = grad.Eval.from_api(completed).summary_table()
        self.assertIn("+27.6 (+24.0–+31.1)", table)
        self.assertIn("pass@4", table)


class ObjectTests(unittest.TestCase):
    def test_equality_repr_and_unbound(self) -> None:
        a = grad.Run.from_api(RUN_Q)
        b = grad.Run.from_api(RUN_Q)
        self.assertEqual(a, b)
        self.assertNotEqual(a, grad.Run.from_api(RUN_C))
        self.assertIn(RUN_ID, repr(a))
        with self.assertRaises(RuntimeError):
            a.refresh()
        with self.assertRaises(AttributeError):
            a._private  # noqa: B018
        self.assertEqual(grad.AttrDict({"a": {"b": 1}}).a.b, 1)
        with self.assertRaises(AttributeError):
            grad.AttrDict({}).__missing_dunder__  # noqa: B018
        created = grad.CreatedApiKey.from_api({"key": None, "secret": "grad_abcdefghijkl"})
        self.assertIn("grad_abc", repr(created))

    def test_page_next_page(self) -> None:
        page = grad.Page([1], None)
        self.assertIsNone(page.next_page())
        self.assertFalse(page.has_more)
        self.assertEqual(list(page.iter_pages()), [page])


if __name__ == "__main__":
    unittest.main()


class ParquetDatasetTests(unittest.TestCase):
    """Datasets stored as Parquet (docs/DATASET_STORAGE.md): readiness, samples and downloads."""

    def test_filter_samples_and_waits_for_the_view(self) -> None:
        view = {**DATASET, "name": "logs-f-1", "version": 1, "ready_version": 0}
        ready = {**view, "ready_version": 1}
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/logs/filter": json_reply(view, 201),
                "GET /v1/datasets/logs-f-1": json_reply(ready),
            }
        )
        got = client.datasets.filter("logs", metadata={"env": "prod"}, sample=10, seed=4)
        self.assertEqual((got.name, got.ready_version), ("logs-f-1", 1))
        self.assertEqual(sender.sent[0].json, {"metadata": {"env": "prod"}, "sample": {"size": 10, "seed": 4}})
        with self.assertRaises(ValueError):
            client.datasets.filter("logs", sample=0)

    def test_download_refetches_urls_after_the_first_file(self) -> None:
        import gzip as gz

        stale = {"id": "dsj_1", "dataset": "logs", "version": 2, "format": "jsonl", "status": "completed", "error": None, "created_at": "x", "finished_at": "x",
                 "files": [{"url": "https://s3.test/a", "bytes": 3, "rows": 1}, {"url": "https://s3.test/b-expired", "bytes": 3, "rows": 1}]}  # fmt: skip
        fresh = {**stale, "files": [{"url": "https://s3.test/a2", "bytes": 3, "rows": 1}, {"url": "https://s3.test/b", "bytes": 3, "rows": 1}]}
        client, sender, _ = make_client({"POST /v1/datasets/logs/exports": json_reply(stale, 202), "GET /v1/datasets/logs/exports/dsj_1": json_reply(fresh)})
        fetched: list[str] = []
        bodies = {"https://s3.test/a": gz.compress(b'{"id":"a"}\n'), "https://s3.test/b": gz.compress(b'{"id":"b"}\n')}

        class _Resp:
            def __init__(self, url: str) -> None:
                fetched.append(url)
                self.body = bodies[url]

            def __enter__(self) -> "_Resp":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self) -> Iterator[bytes]:
                yield self.body

        with tempfile.TemporaryDirectory() as tmp, mock.patch("grad._resources.httpx.stream", lambda _m, url, **_: _Resp(url)):
            out = client.datasets.download("logs", Path(tmp) / "logs.jsonl")
            self.assertEqual(out.read_text(), '{"id":"a"}\n{"id":"b"}\n')
        # An export's URLs last an hour: the second file's comes from a fresh GET.
        self.assertEqual(fetched, ["https://s3.test/a", "https://s3.test/b"])

    def test_import_wait_includes_the_fold(self) -> None:
        job = {"id": "imp_1", "dataset": "logs", "status": "completed", "dataset_version": 2, "source": {}, "connector": "auto"}
        pending = {**DATASET, "name": "logs", "version": 2, "ready_version": 1}
        ready = {**pending, "ready_version": 2}
        replies = iter([json_reply(pending), json_reply(ready)])
        client, _, _ = make_client(
            {
                "GET /v1/imports/imp_1": json_reply(job),
                "GET /v1/datasets/logs": lambda req: next(replies),
            }
        )
        self.assertEqual(client.imports.wait("imp_1").id, "imp_1")

    def test_download_waits_for_the_export(self) -> None:
        import gzip as gz

        queued = {"id": "dsj_1", "dataset": "logs", "version": 2, "format": "jsonl", "status": "queued", "files": [], "error": None, "created_at": "x", "finished_at": None}
        done = {**queued, "status": "completed", "files": [{"url": "https://s3.test/a", "bytes": 3, "rows": 1}, {"url": "https://s3.test/b", "bytes": 3, "rows": 1}]}
        client, sender, _ = make_client(
            {
                "POST /v1/datasets/logs/exports": json_reply(queued, 202),
                "GET /v1/datasets/logs/exports/dsj_1": json_reply(done),
            }
        )
        bodies = {"https://s3.test/a": gz.compress(b'{"id":"a"}\n'), "https://s3.test/b": gz.compress(b'{"id":"b"}\n'), "https://s3.test/p": b"PAR1"}

        class _Resp:
            def __init__(self, url: str) -> None:
                self.body = bodies[url]

            def __enter__(self) -> "_Resp":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self) -> Iterator[bytes]:
                yield self.body[:5]
                yield self.body[5:]

        with tempfile.TemporaryDirectory() as tmp, mock.patch("grad._resources.httpx.stream", lambda _m, url, **_: _Resp(url)):
            out = client.datasets.download("logs", Path(tmp) / "logs.jsonl", timeout=0.25)
            self.assertEqual(out.read_text(), '{"id":"a"}\n{"id":"b"}\n')
            self.assertEqual(sender.sent[0].json, {"format": "jsonl"})
            gzipped = client.datasets.download("logs", Path(tmp) / "logs.jsonl.gz", version=2)
            self.assertEqual(gz.decompress(gzipped.read_bytes()), b'{"id":"a"}\n{"id":"b"}\n')
            (Path(tmp) / "pq").mkdir()
            (Path(tmp) / "pq" / "part-00007.parquet").write_bytes(b"stale")  # an earlier, bigger download's
            many = client.datasets.download("logs", Path(tmp) / "pq", format="parquet")
            self.assertEqual(sorted(p.name for p in many.iterdir()), ["part-00000.parquet", "part-00001.parquet"])
            with self.assertRaises(ValueError):
                client.datasets.download("logs", Path(tmp) / "x", format="csv")
        failed = {**queued, "status": "failed", "error": "boom"}
        client, _, _ = make_client({"POST /v1/datasets/logs/exports": json_reply(failed, 202)})
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(grad.GradError):
            client.datasets.download("logs", Path(tmp) / "x.jsonl")
