"""Agent evals (mode=env), gates, resume and the ``grad.cli env-eval`` runner."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import _fakes  # noqa: F401
from _fakes import Sent, json_reply, make_client, problem
from test_rollouts import CalcPolicy, TASKS, calc_env, calculator, correct

import grad
from grad import Environment, Gate, GateResult, Judge, Observation, Rubric, Scorer, Task, Trajectory, environments
from grad import cli as grad_cli
from grad._env_evals import EXIT_ERROR_RATE, EXIT_REGRESSION
from grad.policies import OpenAI, TurnRequest, TurnResult


class FakeEnvEvalServer:
    """In-memory server implementing the mode=env eval protocol, idempotency, resume, judges and gates."""

    def __init__(self, *, datasets: dict[str, list[dict[str, Any]]] | None = None, judge_transition: bool = False) -> None:
        self.datasets: dict[str, list[dict[str, Any]]] = dict(datasets or {})
        self.evals: dict[str, dict[str, Any]] = {}
        self.by_key: dict[str, str] = {}
        self.push_keys: set[tuple[str, str]] = set()
        self.outputs: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {}
        self.judge_transition = judge_transition
        self.create_bodies: list[dict[str, Any]] = []
        self.post_batches: list[list[dict[str, Any]]] = []
        self.completes: list[str] = []
        self.gate_override: dict[str, Any] | None = None
        self.named_baselines: list[dict[str, Any]] = []
        self._polls: dict[str, int] = {}

    def _eval_view(self, ev: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(ev))

    def _finalize(self, ev: dict[str, Any]) -> None:
        ev_id = ev["id"]
        outs = list(self.outputs.get(ev_id, {}).values())
        rubric = ev["rubric"]
        samples = ev["samples"]
        by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in ev["models"]}
        for o in outs:
            by_model.setdefault(o["model"], []).append(o)
        summary = []
        means: dict[str, float] = {}
        for m in ev["models"]:
            rows = by_model.get(m, [])
            errors = sum(1 for r in rows if r.get("error"))
            scores = []
            for r in rows:
                if r.get("error"):
                    scores.append(0.0)
                else:
                    sc = dict(r.get("scores") or {})
                    for item in rubric:
                        if item.get("kind") == "judge" and item["name"] not in sc:
                            sc[item["name"]] = 1.0
                    scores.append(grad.combine(rubric, sc))
            mean = sum(scores) / len(scores) if scores else 0.0
            means[m] = mean
            tasks_n = max(1, len(rows) // max(1, samples))
            summary.append(
                {
                    "model": m,
                    "overall": mean,
                    "ci_low": max(0.0, mean - 0.05),
                    "ci_high": min(1.0, mean + 0.05),
                    "tasks": tasks_n,
                    "errors": errors,
                    "pass_at_k": {},
                }
            )
        base = ev.get("baseline")
        if base and base in means:
            for s in summary:
                if s["model"] != base:
                    d = s["overall"] - means[base]
                    s["vs_baseline"] = {"delta": d, "ci_low": d - 0.02, "ci_high": d + 0.02}
        ev["summary"] = summary
        if self.gate_override is not None:
            ev["gate"] = dict(self.gate_override)
        elif ev.get("gate_spec"):
            spec = ev["gate_spec"]
            regressed = []
            for s in summary:
                vs = s.get("vs_baseline")
                if not vs:
                    continue
                val = vs["delta"] if spec["rule"] == "delta" else vs["ci_high"]
                if val < -spec["max_drop"]:
                    regressed.append(s["model"])
            ev["gate"] = {
                "max_drop": spec["max_drop"],
                "rule": spec["rule"],
                "passed": not regressed,
                "regressed": regressed,
                "paired_tasks": summary[0]["tasks"] if summary else 0,
                "min_detectable_drop": 0.02,
            }
        ev["status"] = "completed"

    def handle(self, req: Sent) -> Any:
        p = req.path
        if req.method == "POST" and p == "/v1/datasets":
            name = req.json["name"]
            self.datasets.setdefault(name, [])
            return json_reply({"id": f"ds_{name}", "name": name, "latest_version": 1, "record_count": len(self.datasets[name])}, 201)
        if req.method == "POST" and p.startswith("/v1/datasets/") and p.endswith("/records"):
            name = p.split("/")[3]
            rows = req.json["records"]
            push_key = req.header("idempotency-key")
            if not push_key or (name, push_key) not in self.push_keys:
                self.datasets.setdefault(name, []).extend(rows)
                if push_key:
                    self.push_keys.add((name, push_key))
            return json_reply({"name": name, "version": 1, "added": len(rows), "record_count": len(self.datasets[name])}, 201)
        if req.method == "GET" and p.startswith("/v1/datasets/") and p.endswith("/records"):
            name = p.split("/")[3]
            recs = self.datasets.get(name, [])
            limit = int(req.query.get("limit", [len(recs) or 100])[0])
            return json_reply({"data": recs[:limit], "next_cursor": None})
        if req.method == "GET" and p == "/v1/evals":
            q = (req.query.get("q") or [""])[0]
            items = [e for e in self.named_baselines + list(self.evals.values()) if not q or q in e["name"]]
            return json_reply({"data": items, "next_cursor": None})
        if req.method == "POST" and p == "/v1/evals":
            body = req.json
            self.create_bodies.append(body)
            key = req.header("idempotency-key")
            if key and key in self.by_key:
                return json_reply(self._eval_view(self.evals[self.by_key[key]]), 200)
            ev_id = f"ev_{len(self.evals) + 1}"
            ds_len = len(self.datasets.get(body["dataset"], []))
            req_limit = body.get("limit")
            task_count = min(ds_len, req_limit) if isinstance(req_limit, int) else ds_len
            samples = int(body.get("samples") or 1)
            ev: dict[str, Any] = {
                "id": ev_id,
                "workspace_id": "ws_test",
                "name": body.get("name") or f"eval-{len(self.evals) + 1}",
                "mode": "env" if body.get("env") else "eval",
                "status": "awaiting_outputs" if body.get("env") else "completed",
                "models": list(body["models"]),
                "baseline": body.get("baseline"),
                "baseline_eval": body.get("baseline_eval"),
                "samples": samples,
                "temperature": body.get("temperature", 0.7),
                "max_tokens": body.get("max_tokens", 256),
                "rubric": body.get("rubric") or [],
                "env": body.get("env"),
                "gate_spec": body.get("gate"),
                "gate": None,
                "task_source": {"kind": "dataset", "dataset": body["dataset"], "version": body.get("dataset_version") or 1},
                "progress": {"generated": 0, "total_outputs": task_count * len(body["models"]) * samples, "pending_local_scores": 0},
                "summary": [],
                "total_cost_usd": 0.0,
            }
            self.evals[ev_id] = ev
            self.outputs[ev_id] = {}
            if key:
                self.by_key[key] = ev_id
            return json_reply(self._eval_view(ev), 201)
        if req.method == "GET" and p.startswith("/v1/evals/") and p.count("/") == 3:
            ev_id = p.split("/")[3]
            ev = self.evals.get(ev_id) or next((e for e in self.named_baselines if e["id"] == ev_id), None)
            if ev is None:
                return problem(404, "not_found")
            if ev["status"] == "running":
                self._polls[ev_id] = self._polls.get(ev_id, 0) + 1
                if self._polls[ev_id] >= 2:
                    self._finalize(ev)
            return json_reply(self._eval_view(ev))
        if req.method == "GET" and p.endswith("/outputs"):
            ev_id = p.split("/")[3]
            fields = (req.query.get("fields") or [None])[0]
            model_filter = (req.query.get("model") or [None])[0]
            stored = self.outputs.get(ev_id, {})
            items = []
            for (m, t, s) in sorted(stored):
                if model_filter and m != model_filter:
                    continue
                if fields == "key":
                    items.append({"model": m, "task_index": t, "sample_index": s})
                else:
                    items.append(dict(stored[(m, t, s)]))
            return json_reply({"data": items, "next_cursor": None})
        if req.method == "POST" and p.endswith("/outputs"):
            ev_id = p.split("/")[3]
            batch = list(req.json.get("outputs") or [])
            self.post_batches.append(batch)
            store = self.outputs.setdefault(ev_id, {})
            for o in batch:
                store[(o["model"], int(o["task_index"]), int(o["sample_index"]))] = o
            return json_reply({"accepted": len(batch), "generated": len(store)})
        if req.method == "POST" and p.endswith("/complete"):
            ev_id = p.split("/")[3]
            self.completes.append(ev_id)
            ev = self.evals[ev_id]
            if self.judge_transition:
                ev["status"] = "running"
            else:
                self._finalize(ev)
            return json_reply(self._eval_view(ev))
        return problem(404, "not_found", f"unhandled {req.method} {p}")


def wire_env_eval_client(server: FakeEnvEvalServer) -> tuple[grad.Grad, Any]:
    """Build a Grad client backed by ``server`` using the real generated eval wire methods."""
    client, sender, _ = make_client(handler=server.handle)
    return client, sender


class Gates(unittest.TestCase):
    def test_gate_validation_and_exit_codes(self) -> None:
        self.assertEqual(Gate().to_wire(), {"max_drop": 0.0, "rule": "significant"})
        self.assertEqual(Gate(max_drop=0.05, rule="delta", max_error_rate=0.1).to_wire(), {"max_drop": 0.05, "rule": "delta"})
        for bad in (
            {"max_drop": -0.1},
            {"max_drop": 1.1},
            {"max_drop": True},
            {"max_drop": float("nan")},
            {"rule": "other"},
            {"max_error_rate": -0.01},
            {"max_error_rate": 2.0},
            {"max_error_rate": False},
            {"max_error_rate": float("inf")},
        ):
            with self.assertRaises(ValueError):
                Gate(**bad)  # type: ignore[arg-type]

        passed = GateResult(passed=True, regressed=[], errored=[], error_rates={"a": 0.0})
        self.assertEqual(passed.exit_code, 0)
        regressed = GateResult(passed=False, regressed=["cand"], errored=[], error_rates={"cand": 0.0})
        self.assertEqual(regressed.exit_code, EXIT_REGRESSION)
        both = GateResult(passed=False, regressed=["cand"], errored=["cand"], error_rates={"cand": 0.2})
        # Error rate (exit 9) wins over regression (exit 8): a broken env is not a regression.
        self.assertEqual(both.exit_code, EXIT_ERROR_RATE)


class EnvEvalClient(unittest.TestCase):
    def test_local_benchmark_pins_only_the_selected_tasks_and_restores_seeds(self) -> None:
        server = FakeEnvEvalServer()
        client, _ = wire_env_eval_client(server)
        env = calc_env()
        seen = []
        original = env.setup

        def setup(task, rollout_id):
            seen.append((task.id, task.seed["fixture"], rollout_id == "ro_dryrun"))
            return original(task, rollout_id)

        with mock.patch.object(env, "setup", side_effect=setup):
            for index in range(2):
                task = Task.from_dict(TASKS[index].to_dict(), id=f"row-{index}")
                task.seed = {"fixture": index}
                benchmark = grad.Benchmark("b" * 64, env=env, tasks=[task])
                benchmark.run(client, [CalcPolicy()]).wait()
                body = server.create_bodies[-1]
                self.assertEqual(body["dataset_version"], 1)
                self.assertEqual(len(server.datasets[body["dataset"]]), 1)
                self.assertEqual(seen[-2:], [(task.id, index, True), (task.id, index, False)])
        self.assertEqual(len(server.datasets), 2)

    def test_benchmark_exposes_the_wire_thinking_mode(self) -> None:
        for enabled, mode in [(True, "on"), (False, "off")]:
            benchmark = grad.Benchmark("calc", dataset="calc", env=calc_env(), thinking=enabled)
            self.assertEqual(benchmark.thinking, mode)

    def test_benchmark_rejects_unsupported_thinking_before_execution(self) -> None:
        with self.assertRaisesRegex(ValueError, "thinking requires"):
            grad.Benchmark("calc", dataset="calc", thinking="off")
        with self.assertRaisesRegex(ValueError, "thinking must"):
            grad.Benchmark("calc", dataset="calc", env=calc_env(), thinking="high")

    def test_invalid_task_metadata_reports_the_row_before_upload(self) -> None:
        server = FakeEnvEvalServer()
        client, _ = wire_env_eval_client(server)
        invalid = [
            float("nan"), Decimal("NaN"), {"a", "b"}, b"blob", object(),
            {1: "a", "1": "b"}, {True: 1, "true": 2}, {None: 1, "null": 2},
        ]
        for value in invalid:
            with self.subTest(value=value):
                task = Task(prompt="p", metadata={"nested": [{"field": value}]})
                with self.assertRaisesRegex(ValueError, "Task 2 cannot be encoded"):
                    grad.Benchmark("calc", env=calc_env(), tasks=[TASKS[0], task]).run(client, [CalcPolicy()])
                self.assertFalse(server.datasets)

    def test_local_task_retries_reuse_the_upload(self) -> None:
        server = FakeEnvEvalServer()
        client, _ = wire_env_eval_client(server)
        with mock.patch.object(client.datasets, "push", wraps=client.datasets.push) as push:
            for keys in (("x", "y"), ("y", "x")):
                task = Task.from_dict(TASKS[0].to_dict())
                task.metadata = {k: {v: v for v in keys} for k in keys}
                task.metadata["paths"] = {1: Path("fixture"), "other": "ok"}
                task.metadata["created"] = datetime(2026, 1, 2)
                task.metadata["weight"] = Decimal("1.20")
                test = grad.Benchmark("calc", env=calc_env(), tasks=[task, *TASKS[1:]])
                test.run(client, [CalcPolicy()], idempotency_key="ci-42")
            first, retry = push.call_args_list
            self.assertEqual(first.args[1][0]["metadata"]["paths"]["1"], "fixture")
            self.assertEqual(first.args[1][0]["metadata"]["created"], "2026-01-02 00:00:00")
            self.assertEqual(first.args[1][0]["metadata"]["weight"], "1.20")
            self.assertEqual(first, retry)
            self.assertEqual(json.dumps(first.args[1]), json.dumps(retry.args[1]))
        self.assertEqual(len(server.datasets), 1)
        self.assertEqual(len(next(iter(server.datasets.values()))), len(TASKS))

    def test_create_runs_rollouts_posts_outputs_and_evaluates_gate(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        env = calc_env()
        good = CalcPolicy()
        good.label = "base"
        bad = CalcPolicy(wrong={"all"})
        bad.label = "cand"

        seen: list[tuple[int, int]] = []
        ev = client.evals.create(
            env=env,
            dataset="calc",
            models=[good, bad],
            baseline="base",
            samples=2,
            gate=Gate(max_drop=0.02, rule="delta", max_error_rate=0.05),
            seed=1,
        )
        self.assertEqual(ev.status, "awaiting_outputs")
        ev.wait(on_progress=lambda d, tot: seen.append((d, tot)))
        self.assertEqual(ev.status, "completed")
        self.assertEqual(len(server.outputs[ev.id]), 2 * len(TASKS) * 2)
        self.assertEqual(server.completes, [ev.id])
        self.assertEqual(seen[0][1], 12)
        self.assertEqual(seen[-1], (12, 12))
        self.assertIs(ev.gate.passed, False)
        self.assertEqual(ev.gate.regressed, ["cand"])
        self.assertEqual(ev.gate.exit_code, EXIT_REGRESSION)
        self.assertEqual(ev.gate.errored, [])
        # Verify trajectory & usage payload shape posted to server
        sample_out = next(iter(server.outputs[ev.id].values()))
        self.assertIn("trajectory", sample_out)
        self.assertEqual(sample_out["trajectory"]["finish_reason"], "done")
        self.assertGreater(sample_out["usage"]["completion_tokens"], 0)

    def test_judge_rubric_waits_for_server_scoring_after_complete(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS[:2]]
        server = FakeEnvEvalServer(datasets={"calc": records}, judge_transition=True)
        client, _ = wire_env_eval_client(server)
        env = environments.Tools([calculator], rubric=Rubric([Scorer("correct", fn=correct), Judge(model="qwen/qwen3-32b")]), max_turns=4)
        p = CalcPolicy()
        p.label = "m1"
        ev = client.evals.create(env=env, dataset="calc", models=[p], samples=1).wait()
        self.assertEqual(ev.status, "completed")
        out = next(iter(server.outputs[ev.id].values()))
        self.assertEqual(out["scores"], {"correct": 1.0})  # judge left to server
        self.assertAlmostEqual(ev.summary[0].overall, 1.0)

    def test_idempotency_key_and_resume_skip_already_posted_cells(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        env = calc_env()
        p = CalcPolicy()
        p.label = "m1"

        # First run creates the eval and posts 2 of 3 outputs, then "crashes" before complete.
        ev1 = client.evals.create(env=env, dataset="calc", models=[p], samples=1, idempotency_key="ci-run-42")
        server.outputs[ev1.id][("m1", 0, 0)] = {
            "model": "m1",
            "task_index": 0,
            "task_id": "t0",
            "sample_index": 0,
            "scores": {"correct": 1.0},
            "error": None,
        }
        server.outputs[ev1.id][("m1", 1, 0)] = {
            "model": "m1",
            "task_index": 1,
            "task_id": "t1",
            "sample_index": 0,
            "scores": {"correct": 1.0},
            "error": None,
        }

        # Re-running with the same idempotency_key gets the same eval and runs ONLY task 2.
        p_resume = CalcPolicy()
        p_resume.label = "m1"
        ev2 = client.evals.create(env=env, dataset="calc", models=[p_resume], samples=1, idempotency_key="ci-run-42")
        self.assertEqual(ev2.id, ev1.id)
        ev2.wait()
        self.assertEqual(ev2.status, "completed")
        self.assertEqual(p_resume.calls, 2)  # 1 task * 2 turns (tool + answer)
        self.assertEqual(len(server.outputs[ev1.id]), 3)

        # Explicit evals.resume(id, ...) also works for an awaiting_outputs eval.
        ev3 = client.evals.create(env=env, dataset="calc", models=[p], samples=1)
        server.outputs[ev3.id][("m1", 0, 0)] = {"model": "m1", "task_index": 0, "task_id": "t0", "sample_index": 0, "scores": {"correct": 1.0}, "error": None}
        p3 = CalcPolicy()
        p3.label = "m1"
        resumed = client.evals.resume(ev3.id, env=env, models=[p3]).wait()
        self.assertEqual(resumed.status, "completed")
        self.assertEqual(p3.calls, 4)  # 2 remaining tasks * 2 turns

    def test_thinking_and_preserve_thinking_forwarded_in_env_evals(self) -> None:
        from grad.policies import TurnRequest, TurnResult

        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS[:1]]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        seen: list[tuple[str | None, bool | None, str | None]] = []

        class RecordingPolicy(CalcPolicy):
            def turn(self, request: TurnRequest) -> TurnResult:
                seen.append((request.thinking, request.preserve_thinking, request.reasoning_effort))
                return super().turn(request)

        p = RecordingPolicy()
        p.label = "m1"
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[p], samples=1, thinking="off", preserve_thinking=False, reasoning_effort="low").wait()
        self.assertEqual(ev.status, "completed")
        self.assertTrue(seen and all(x == ("off", False, "low") for x in seen))
        self.assertEqual(server.post_batches[-1][0]["thinking"], "off")
        self.assertIs(server.post_batches[-1][0]["preserve_thinking"], False)

        # Resume forwards thinking/preserve_thinking too, and invalid values or non-env evals raise.
        ev2 = client.evals.create(env=calc_env(), dataset="calc", models=[p], samples=1, thinking=True, preserve_thinking=True, reasoning_effort="medium")
        seen.clear()
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            client.evals.resume(ev2.id, env=calc_env(), models=[p], reasoning_effort="low")
        client.evals.resume(ev2.id, env=calc_env(), models=[p]).wait()
        self.assertTrue(seen and all(x == ("on", True, "medium") for x in seen))
        with self.assertRaises(ValueError):
            client.evals.create(env=calc_env(), dataset="calc", models=[p], preserve_thinking="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.evals.resume(ev2.id, env=calc_env(), models=[p], preserve_thinking="bad")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "agent evals"):
            client.evals.create(models=["m1"], dataset="calc", thinking="off")

    def test_legacy_resume_preserves_caller_confirmed_mode_and_explicit_defaults(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        for mode, preserve in [("off", True), ("auto", False)]:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            server.evals[ev.id]["env"].pop("thinking")
            server.evals[ev.id]["env"].pop("preserve_thinking")
            with mock.patch.object(policy, "turn", wraps=policy.turn) as turn:
                client.evals.resume(ev.id, env=calc_env(), models=[policy], thinking=mode, preserve_thinking=preserve).wait()
            self.assertEqual(turn.call_args.args[0].thinking, mode)
            self.assertIs(turn.call_args.args[0].preserve_thinking, preserve)
            self.assertNotIn("thinking", server.post_batches[-1][0])
            self.assertNotIn("preserve_thinking", server.post_batches[-1][0])

    def test_legacy_resume_leaves_unspecified_settings_untouched(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
        server.evals[ev.id]["env"].pop("thinking")
        server.evals[ev.id]["env"].pop("preserve_thinking")
        with mock.patch.object(policy, "turn", wraps=policy.turn) as turn:
            client.evals.resume(ev.id, env=calc_env(), models=[policy]).wait()
        self.assertGreater(turn.call_count, 0)
        for call in turn.call_args_list:
            self.assertIsNone(call.args[0].thinking)
            self.assertIsNone(call.args[0].preserve_thinking)
        self.assertNotIn("thinking", server.post_batches[-1][0])
        self.assertNotIn("preserve_thinking", server.post_batches[-1][0])

    def test_openai_legacy_resume_accepts_original_options_without_pinning(self) -> None:
        from test_policies import completion, endpoint

        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        transport, seen = endpoint([completion({"role": "assistant", "content": "2"})])
        with OpenAI("m", base_url="http://x/v1", transport=transport) as policy:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            config = server.evals[ev.id]["env"]
            config.pop("thinking")
            config.pop("preserve_thinking")
            for mode in ("on", "off"):
                with self.assertRaisesRegex(ValueError, "OpenAI cannot enforce"):
                    client.evals.resume(ev.id, env=calc_env(), models=[policy], thinking=mode, preserve_thinking=True)
            self.assertFalse(seen)
            self.assertFalse(server.post_batches)
            resumed = client.evals.resume(ev.id, env=calc_env(), models=[policy], preserve_thinking=True).wait()
        self.assertEqual(resumed.status, "completed")
        self.assertEqual(len(seen), 1)
        body = json.loads(seen[0].content)
        self.assertEqual(body["model"], "m")
        self.assertNotIn("thinking", body)
        self.assertNotIn("preserve_thinking", body)
        self.assertNotIn("thinking", server.post_batches[-1][0])
        self.assertNotIn("preserve_thinking", server.post_batches[-1][0])
        self.assertNotIn("thinking", resumed.raw["env"])
        self.assertNotIn("preserve_thinking", resumed.raw["env"])

    def test_legacy_resume_validates_adapter_with_unset_and_explicit_options(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        with OpenAI("m", base_url="http://x/v1") as policy:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            server.evals[ev.id]["env"].pop("thinking")
            server.evals[ev.id]["env"].pop("preserve_thinking")
            with mock.patch.object(policy, "validate_eval_settings", side_effect=ValueError("unsupported")) as validate:
                for preserve in (None, False, True):
                    with self.assertRaisesRegex(ValueError, "unsupported"):
                        client.evals.resume(ev.id, env=calc_env(), models=[policy], preserve_thinking=preserve)
                    validate.assert_called_with(thinking=None, preserve_thinking=preserve, pinned=False)
        self.assertFalse(server.post_batches)

    def test_legacy_nulls_and_invalid_fields_do_not_pin_default_settings(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        for saved in (
            {"thinking": None}, {"preserve_thinking": None}, {"thinking": None, "preserve_thinking": None},
            {"thinking": True, "preserve_thinking": "false"}, {"thinking": "high"}, ["malformed"],
            {"thinking": "high", "preserve_thinking": False}, {"thinking": "auto", "preserve_thinking": 1},
        ):
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            server.evals[ev.id]["env"] = saved
            with mock.patch.object(policy, "turn", wraps=policy.turn) as turn:
                client.evals.resume(ev.id, env=calc_env(), models=[policy]).wait()
            self.assertIsNone(turn.call_args.args[0].thinking)
            self.assertIsNone(turn.call_args.args[0].preserve_thinking)
            self.assertNotIn("thinking", server.post_batches[-1][0])
            self.assertNotIn("preserve_thinking", server.post_batches[-1][0])

    def test_partial_pins_default_only_the_missing_setting(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        for mode, preserve, expected in [(None, False, "auto"), ("on", None, "on")]:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            server.evals[ev.id]["env"].update(thinking=mode, preserve_thinking=preserve)
            client.evals.resume(ev.id, env=calc_env(), models=[policy]).wait()
            row = server.post_batches[-1][0]
            self.assertEqual(row["thinking"], expected)
            self.assertIs(row["preserve_thinking"], False)

    def test_missing_create_env_recovers_on_refresh(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        with mock.patch.object(server, "_eval_view", side_effect=lambda e: {k: v for k, v in e.items() if k != "env"}):
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy], thinking="off", reasoning_effort="medium")
        self.assertIn(ev.id, server.evals)
        with mock.patch.object(policy, "turn", wraps=policy.turn) as turn:
            self.assertEqual(ev.wait().status, "completed")
        self.assertEqual(turn.call_args.args[0].reasoning_effort, "medium")
        self.assertEqual(turn.call_args.args[0].thinking, "off")
        self.assertIs(turn.call_args.args[0].preserve_thinking, False)
        self.assertEqual(server.post_batches[-1][0]["thinking"], "off")
        self.assertIs(server.post_batches[-1][0]["preserve_thinking"], False)

    def test_hidden_env_blocks_only_missing_work_and_recovers_saved_effort(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        args = dict(env=calc_env(), dataset="calc", models=[policy], samples=2, idempotency_key="hidden",
                    thinking="off", reasoning_effort="medium")
        ev = client.evals.create(**args)
        server.outputs[ev.id][(ev.models[0], 0, 0)] = {"model": ev.models[0], "scores": {"correct": 1.0}}
        with mock.patch.object(server, "_eval_view", side_effect=lambda e: {k: v for k, v in e.items() if k != "env"}):
            with self.assertRaisesRegex(ValueError, "omitted env"):
                client.evals.create(**args).wait()
            with self.assertRaisesRegex(ValueError, "omitted env"):
                client.evals.resume(ev.id, env=calc_env(), models=[policy], thinking="off",
                                    preserve_thinking=False, reasoning_effort="medium").wait()
            resumed = client.evals.resume(ev.id, env=calc_env(), models=[policy])
            self.assertEqual(policy.calls, 0)
            self.assertFalse(server.post_batches)
        with mock.patch.object(policy, "turn", wraps=policy.turn) as turn:
            self.assertEqual(resumed.wait().status, "completed")
        self.assertEqual(turn.call_args.args[0].reasoning_effort, "medium")
        row, = server.post_batches[-1]
        self.assertEqual(row["sample_index"], 1)
        self.assertEqual(row["thinking"], "off")
        self.assertIs(row["preserve_thinking"], False)
        calls = policy.calls
        with mock.patch.object(server, "_eval_view", side_effect=lambda e: {k: v for k, v in e.items() if k != "env"}):
            self.assertEqual(client.evals.resume(ev.id, env=calc_env(), models=[policy]).wait().status, "completed")
        self.assertEqual(policy.calls, calls)

    def test_missing_env_refresh_validates_legacy_options_before_sampling(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        with OpenAI("m", base_url="http://x/v1") as policy:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            server.evals[ev.id]["env"] = {}
            with mock.patch.object(policy, "validate_eval_settings", side_effect=ValueError("unsupported")) as validate:
                with mock.patch.object(server, "_eval_view", side_effect=lambda e: {k: v for k, v in e.items() if k != "env"}):
                    resumed = client.evals.resume(ev.id, env=calc_env(), models=[policy])
                validate.assert_not_called()
                with self.assertRaisesRegex(ValueError, "unsupported"):
                    resumed.wait()
                validate.assert_called_once_with(thinking=None, preserve_thinking=None, pinned=False)
        self.assertFalse(server.post_batches)

    def test_turn_limit_recovered_on_refresh_and_idempotent_replay(self) -> None:
        from grad._env_evals import run_rollouts

        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        args = dict(env=calc_env(), models=[policy])
        for replay in (False, True):
            key = f"turns-{replay}"
            ev = client.evals.create(**args, dataset="calc", max_turns=2, reasoning_effort="medium", idempotency_key=key)
            with self.assertRaisesRegex(ValueError, "max_turns=2"):
                client.evals.resume(ev.id, **args, max_turns=4)
            if replay:
                resumed = client.evals.create(**args, dataset="calc", idempotency_key=key)
            else:
                with mock.patch.object(server, "_eval_view", side_effect=lambda e: {**e, "env": {"thinking": "auto"}}):
                    resumed = client.evals.resume(ev.id, **args)
            with mock.patch("grad._env_evals.run_rollouts", wraps=run_rollouts) as rollouts:
                resumed.wait()
            self.assertEqual(rollouts.call_args.kwargs["max_turns"], 2)
            self.assertEqual(rollouts.call_args.kwargs["reasoning_effort"], "medium")

    def test_per_task_max_turns_survives_eval_upload_and_resume(self) -> None:
        tasks = [replace(TASKS[0], max_turns=1), replace(TASKS[1], max_turns=3)]
        for resume in (False, True):
            server = FakeEnvEvalServer()
            client, _ = wire_env_eval_client(server)
            policy = CalcPolicy()
            ev = client.evals.create(env=calc_env(), tasks=tasks, models=[policy], idempotency_key="mixed-limits")
            records = next(iter(server.datasets.values()))
            self.assertEqual([record["metadata"]["_grad_task_max_turns"] for record in records], [1, 3])
            for record in records:
                self.assertNotIn("max_turns", record)  # DatasetRecord rejects unknown top-level fields.
            if resume:
                ev = client.evals.resume(ev.id, env=calc_env(), models=[policy])
            ev.wait()
            rows = sorted(server.outputs[ev.id].values(), key=lambda row: row["task_index"])
            self.assertEqual(
                [(row["trajectory"]["turns"], row["trajectory"]["finish_reason"], row["scores"]) for row in rows],
                [(1, "max_turns", {"correct": 0.0}), (2, "done", {"correct": 1.0})],
            )

    def test_task_turn_limit_is_part_of_the_upload_identity(self) -> None:
        server = FakeEnvEvalServer()
        client, _ = wire_env_eval_client(server)
        for limit in (1, 1, 3):
            client.evals.create(
                env=calc_env(), tasks=[replace(TASKS[0], max_turns=limit)],
                models=[CalcPolicy()], idempotency_key="retry",
            )
        first, retry, changed = [body["dataset"] for body in server.create_bodies]
        self.assertEqual(first, retry)
        self.assertNotEqual(first, changed)

    def test_confirmed_pin_survives_incomplete_refresh_but_rejects_conflict(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy], samples=2, thinking="off")
        server.outputs[ev.id][(ev.models[0], 0, 0)] = {"model": ev.models[0], "scores": {"correct": 1.0}}
        with mock.patch.object(server, "_eval_view", side_effect=lambda e: {**e, "env": {}}):
            ev.wait()
        self.assertEqual(server.post_batches[-1][0]["thinking"], "off")
        conflict = client.evals.create(env=calc_env(), dataset="calc", models=[policy], thinking="off")
        server.evals[conflict.id]["env"]["thinking"] = "on"
        before = policy.calls
        with self.assertRaisesRegex(ValueError, "settings changed"):
            conflict.wait()
        self.assertEqual(policy.calls, before)

    def test_legacy_replay_with_no_outputs_never_stamps_unverified_options(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        args = dict(env=calc_env(), dataset="calc", models=[policy], thinking="off", idempotency_key="old")
        ev = client.evals.create(**args)
        server.evals[ev.id]["env"] = {}
        with mock.patch.object(policy, "turn", wraps=policy.turn) as turn:
            retry = client.evals.create(**args).wait()
        self.assertIsNone(turn.call_args.args[0].preserve_thinking)
        self.assertEqual(retry.id, ev.id)
        self.assertNotIn("thinking", server.post_batches[-1][0])
        self.assertNotIn("preserve_thinking", server.post_batches[-1][0])

    def test_unpinned_create_replay_requires_explicit_resume(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy], samples=2, idempotency_key="old")
        server.evals[ev.id]["env"].pop("thinking")
        server.evals[ev.id]["env"]["preserve_thinking"] = None
        server.outputs[ev.id][(ev.models[0], 0, 0)] = {"model": ev.models[0], "scores": {"correct": 1.0}}
        retry = client.evals.create(env=calc_env(), dataset="calc", models=[policy], samples=2, idempotency_key="old")
        self.assertEqual(retry.id, ev.id)
        with self.assertRaisesRegex(ValueError, f"{ev.id}.*Resume it by ID"):
            retry.wait()
        self.assertEqual(policy.calls, 0)
        self.assertFalse(server.post_batches)
        resumed = client.evals.resume(ev.id, env=calc_env(), models=[policy], preserve_thinking=True).wait()
        self.assertEqual(resumed.status, "completed")
        self.assertEqual([row["sample_index"] for row in server.post_batches[-1]], [1])

    def test_openai_pinned_resume_requires_a_capable_endpoint_adapter(self) -> None:
        from test_policies import completion, endpoint

        class HistoryEndpoint(OpenAI):
            def validate_eval_settings(
                self, *, thinking: str | None, preserve_thinking: bool | None, pinned: bool
            ) -> None:
                if thinking != "auto" or not preserve_thinking or not (self.extra_body or {}).get("preserve_thinking"):
                    raise ValueError("This endpoint always preserves history")

        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        transport, seen = endpoint([completion({"role": "assistant", "content": "2"})])
        with OpenAI("m", base_url="http://x/v1", transport=transport) as policy:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            config = server.evals[ev.id]["env"]
            config.pop("thinking")
            config["preserve_thinking"] = True
            with self.assertRaisesRegex(ValueError, "To resume"):
                client.evals.resume(ev.id, env=calc_env(), models=[policy])
            self.assertFalse(seen)
        with HistoryEndpoint(
            "m", base_url="http://x/v1", transport=transport, extra_body={"preserve_thinking": True}
        ) as adapter:
            resumed = client.evals.resume(ev.id, env=calc_env(), models=[adapter]).wait()
        self.assertEqual(resumed.status, "completed")
        self.assertIs(json.loads(seen[0].content)["preserve_thinking"], True)
        self.assertIs(server.post_batches[-1][0]["preserve_thinking"], True)

    def test_openai_keeps_tool_reasoning_without_pinning_prior_user_turns(self) -> None:
        from test_policies import completion, endpoint

        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        call = {"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression":"1+1"}'}}
        transport, seen = endpoint([
            completion({"role": "assistant", "tool_calls": [call], "reasoning_content": "calculate"}, "tool_calls"),
            completion({"role": "assistant", "content": "2"}),
        ])
        with OpenAI("m", base_url="http://x/v1", transport=transport) as policy:
            ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
            client.evals.resume(ev.id, env=calc_env(), models=[policy]).wait()

        self.assertEqual(len(seen), 2)
        history = json.loads(seen[1].content)["messages"]
        self.assertEqual(history[-2]["reasoning_content"], "calculate")
        self.assertEqual(history[-1]["role"], "tool")
        self.assertIs(server.post_batches[-1][0]["preserve_thinking"], False)
        self.assertEqual(server.post_batches[-1][0]["scores"]["correct"], 1.0)

    def test_default_eval_cannot_change_modes_on_resume(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy])
        self.assertEqual(server.create_bodies[-1]["env"]["thinking"], "auto")
        self.assertIs(server.create_bodies[-1]["env"]["preserve_thinking"], False)
        with self.assertRaisesRegex(ValueError, "thinking='auto'"):
            client.evals.resume(ev.id, env=calc_env(), models=[policy], thinking="off")
        with self.assertRaisesRegex(ValueError, "preserve_thinking=False"):
            client.evals.resume(ev.id, env=calc_env(), models=[policy], preserve_thinking=True)
        self.assertEqual(policy.calls, 0)

    def test_openai_cannot_confirm_unsupported_modes(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        with OpenAI("m", base_url="http://x/v1") as policy:
            for mode, preserve in [("off", False), ("on", False), ("auto", True), (None, True)]:
                with self.assertRaisesRegex(ValueError, "OpenAI cannot enforce"):
                    client.evals.create(env=calc_env(), dataset="calc", models=[policy], thinking=mode, preserve_thinking=preserve)
            self.assertFalse(server.create_bodies)
            for mode, preserve in [("off", False), ("auto", True)]:
                supported = CalcPolicy()
                supported.label = policy.label
                ev = client.evals.create(env=calc_env(), dataset="calc", models=[supported], thinking=mode, preserve_thinking=preserve)
                with self.assertRaisesRegex(ValueError, "OpenAI cannot enforce"):
                    client.evals.resume(ev.id, env=calc_env(), models=[policy])
        self.assertFalse(server.post_batches)

    def test_thinking_is_pinned_on_benchmark_retry_and_resume(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        benchmark = grad.Benchmark("calc", dataset="calc", env=calc_env(), thinking="off")
        ev = benchmark.run(client, [policy], idempotency_key="same")
        self.assertEqual(server.create_bodies[-1]["env"]["thinking"], "off")
        changed = grad.Benchmark("calc", dataset="calc", env=calc_env(), thinking="on")
        with self.assertRaisesRegex(ValueError, "thinking='off'"):
            changed.run(client, [policy], idempotency_key="same")
        with self.assertRaisesRegex(ValueError, "thinking='off'"):
            client.evals.resume(ev.id, env=calc_env(), models=[policy], thinking=True)
        with self.assertRaisesRegex(ValueError, "preserve_thinking=False"):
            client.evals.resume(ev.id, env=calc_env(), models=[policy], preserve_thinking=True)
        self.assertEqual(policy.calls, 0)

    def test_eval_effort_cannot_change_from_default_on_resume_or_retry(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        policy = CalcPolicy()
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy], idempotency_key="same")
        with self.assertRaisesRegex(ValueError, "reasoning_effort=None"):
            client.evals.resume(ev.id, env=calc_env(), models=[policy], reasoning_effort="low")
        with self.assertRaisesRegex(ValueError, "reasoning_effort=None"):
            client.evals.create(env=calc_env(), dataset="calc", models=[policy], idempotency_key="same", reasoning_effort="low")

    def test_eval_warns_when_openai_drops_effort(self) -> None:
        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        with OpenAI("m", base_url="http://x/v1") as policy:
            with self.assertWarnsRegex(UserWarning, "forward_reasoning_effort"):
                ev = client.evals.create(env=calc_env(), dataset="calc", models=[policy], reasoning_effort="low")
            with self.assertWarnsRegex(UserWarning, "forward_reasoning_effort"):
                client.evals.resume(ev.id, env=calc_env(), models=[policy])

    def test_group_scorer_in_env_evals(self) -> None:
        records = [
            {"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output, "category": "arith"}
            for t in TASKS[:2]
        ]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)

        seen_groups: list[tuple[str, int, str]] = []

        async def group_bonus(task: Any, trajs: list[Trajectory]) -> list[float | None]:
            seen_groups.append((str(task["id"]), len(trajs), str(task["category"])))
            return [0.5 if i == 0 else None for i in range(len(trajs))]

        rubric = Rubric([Scorer("correct", fn=correct, weight=1.0), grad.GroupScorer(group_bonus, weight=1.0)])
        env = environments.Tools([calculator], rubric=rubric, max_turns=4)
        p1 = CalcPolicy()
        p1.label = "m1"
        p2 = CalcPolicy(wrong={"all"})
        p2.label = "m2"

        seen_progress: list[tuple[int, int]] = []
        ev = client.evals.create(env=env, dataset="calc", models=[p1, p2], samples=2, seed=1).wait(
            on_progress=lambda d, tot: seen_progress.append((d, tot))
        )
        self.assertEqual(ev.status, "completed")
        self.assertEqual(seen_progress[-1], (8, 8))
        self.assertEqual(
            server.create_bodies[-1]["rubric"],
            [
                {"name": "correct", "kind": "code", "runtime": "local", "weight": 1.0},
                {"name": "group_bonus", "kind": "code", "runtime": "local", "weight": 1.0},
            ],
        )
        self.assertEqual(len(seen_groups), 4)
        self.assertTrue(all(cnt == 2 and cat == "arith" for _, cnt, cat in seen_groups))
        self.assertEqual(server.outputs[ev.id][("m1", 0, 0)]["scores"], {"correct": 1.0, "group_bonus": 0.5})
        self.assertEqual(server.outputs[ev.id][("m1", 0, 1)]["scores"], {"correct": 1.0})
        self.assertEqual(server.outputs[ev.id][("m2", 0, 0)]["scores"], {"correct": 0.0, "group_bonus": 0.5})
        self.assertEqual(server.outputs[ev.id][("m2", 0, 1)]["scores"], {"correct": 1.0})

        # samples=1 invokes GroupScorer cleanly, and Judge + GroupScorer works together.
        server_j = FakeEnvEvalServer(datasets={"calc": records[:1]}, judge_transition=True)
        client_j, _ = wire_env_eval_client(server_j)
        env_j = environments.Tools(
            [calculator],
            rubric=Rubric(
                [Scorer("correct", fn=correct), grad.GroupScorer(lambda ts: [0.6] * len(ts), name="grp"), Judge(model="qwen/qwen3-32b")]
            ),
            max_turns=4,
        )
        ev_j = client_j.evals.create(env=env_j, dataset="calc", models=[p1], samples=1).wait()
        self.assertEqual(ev_j.status, "completed")
        self.assertEqual(server_j.outputs[ev_j.id][("m1", 0, 0)]["scores"], {"correct": 1.0, "grp": 0.6})

        # Error in a GroupScorer during env eval raises ScorerError and tears down live handles.
        torn: list[str] = []

        class ErrGroupEnv(Environment[str]):
            def __init__(self) -> None:
                super().__init__(rubric=Rubric([grad.GroupScorer(lambda ts: [float("nan")] * len(ts), name="bad_grp")]))

            def setup(self, task: Task, rollout_id: str) -> str:
                return rollout_id

            def teardown(self, handle: str) -> None:
                torn.append(handle)

        server_e = FakeEnvEvalServer(datasets={"calc": records[:1]})
        client_e, _ = wire_env_eval_client(server_e)
        ev_e = client_e.evals.create(env=ErrGroupEnv(), dataset="calc", models=[p1], samples=2)
        torn.clear()
        with self.assertRaisesRegex(grad.ScorerError, "bad_grp"):
            ev_e.wait()
        self.assertEqual(len(torn), 2)

    def test_group_scorer_resume_reconstructs_partially_posted_group(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS[:1]]
        records[0]["metadata"] = {"max_turns": 9, "_grad_task_max_turns": 3}
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)

        seen_groups: list[list[tuple[int | None, str]]] = []

        def consensus(trajs: list[Trajectory]) -> list[float]:
            self.assertEqual([t.metadata for t in trajs], [{"max_turns": 9}] * 3)
            seen_groups.append([(t.sample_index, t.text) for t in trajs])
            texts = [t.text for t in trajs]
            return [texts.count(t.text) / len(trajs) for t in trajs]

        rubric = Rubric([Scorer("correct", fn=correct, weight=1.0), grad.GroupScorer(consensus, weight=1.0)])
        env = environments.Tools([calculator], rubric=rubric, max_turns=4)
        p = CalcPolicy()
        p.label = "m1"

        # Create the eval, then simulate a crash that left sample 0 of 3 already posted on the server.
        ev = client.evals.create(env=env, dataset="calc", models=[p], samples=3, seed=1, idempotency_key="grp-resume-1")
        server.outputs[ev.id][("m1", 0, 0)] = {
            "model": "m1",
            "task_index": 0,
            "task_id": records[0]["id"],
            "sample_index": 0,
            # A posted output can have arbitrary extra fields, unlike a dataset task.
            "record": {**records[0], "seed": "fixture-42", "messages": ["stored text"]},
            "input": [{"role": "user", "content": records[0]["prompt"]}],
            "output": "prior-answer",
            "expected_output": records[0]["expected_output"],
            "scores": {"correct": 0.0, "consensus": 0.3333},
            "error": None,
            "trajectory": {
                "messages": [
                    {"role": "user", "content": records[0]["prompt"]},
                    {"role": "assistant", "content": "prior-answer"},
                ],
                "turns": 1,
                "finish_reason": "done",
                "error": None,
            },
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.0},
        }

        resumed = client.evals.create(env=env, dataset="calc", models=[p], samples=3, seed=1, idempotency_key="grp-resume-1").wait()
        self.assertEqual(resumed.status, "completed")
        # GroupScorer must have seen ALL 3 samples (including reconstructed sample 0!) in order [0, 1, 2].
        self.assertEqual(records[0]["metadata"], {"max_turns": 9, "_grad_task_max_turns": 3})
        self.assertEqual(len(seen_groups), 1)
        self.assertEqual([idx for idx, _ in seen_groups[0]], [0, 1, 2])
        self.assertEqual(seen_groups[0][0][1], "prior-answer")
        # Only the 2 missing cells (samples 1 and 2) were posted, with consensus computed over all 3 (2/3 each).
        posted_indices = sorted(o["sample_index"] for b in server.post_batches for o in b)
        self.assertEqual(posted_indices, [1, 2])
        self.assertAlmostEqual(server.outputs[ev.id][("m1", 0, 1)]["scores"]["consensus"], 2.0 / 3.0, places=4)
        self.assertAlmostEqual(server.outputs[ev.id][("m1", 0, 2)]["scores"]["consensus"], 2.0 / 3.0, places=4)

    def test_baseline_eval_with_at_in_model_label_and_name_lookup(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS[:1]]
        server = FakeEnvEvalServer(datasets={"calc": records})
        server.named_baselines.append({"id": "ev_base99", "name": "nightly", "status": "completed", "models": ["calc-agent@3"]})
        client, _ = wire_env_eval_client(server)
        p = CalcPolicy()
        p.label = "calc-agent@4"
        client.evals.create(
            env=calc_env(),
            dataset="calc",
            models=[p],
            baseline_eval="name:nightly@calc-agent@3",
            gate=Gate(max_drop=0.02),
        )
        self.assertEqual(server.create_bodies[-1]["baseline_eval"], {"id": "ev_base99", "model": "calc-agent@3"})
        # Mapping form with name: also resolves the baseline eval id.
        client.evals.create(
            env=calc_env(),
            dataset="calc",
            models=[p],
            baseline_eval={"id": "name:nightly", "model": "calc-agent@3"},
            gate=Gate(max_drop=0.02),
        )
        self.assertEqual(server.create_bodies[-1]["baseline_eval"], {"id": "ev_base99", "model": "calc-agent@3"})

    def test_dry_run_failure_prevents_create_and_releases_owned_snapshot(self) -> None:
        records = [{"id": "t0", "prompt": "hi"}]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)

        class BrokenEnv(Environment[None]):
            def setup(self, task: Task, rollout_id: str) -> None:
                raise RuntimeError("missing sandbox binary")

        released = []

        class FakeSnap:
            step = 1
            label = "trn_1@1"

            def turn(self, req: TurnRequest) -> TurnResult:
                raise AssertionError("not called")

            def release(self) -> None:
                released.append(True)

        class FakeTrainer(grad.Trainer):
            def __init__(self) -> None:
                pass

            def snapshot(self) -> Any:
                return FakeSnap()

        with self.assertRaisesRegex(RuntimeError, "missing sandbox binary"):
            client.evals.create(env=BrokenEnv(rubric=Rubric([Scorer("ok", fn=lambda _t: 1.0)])), dataset="calc", models=[FakeTrainer()])
        self.assertEqual(server.create_bodies, [])
        self.assertEqual(released, [True])

    def test_error_rate_exceeding_max_error_rate_exits_9(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        release = threading.Event()

        class HungOne(Environment[str]):
            def setup(self, task: Task, rollout_id: str) -> str:
                return str(task.id)

            def step(self, handle: str, action: grad.Action) -> Observation:
                if handle == "t1":
                    release.wait(5)
                return Observation(done=True)

            def evaluate(self, handle: str, trajectory: Trajectory) -> dict[str, float]:
                return {"ok": 1.0}

        env = HungOne(rubric=Rubric([Scorer("ok", fn=lambda _t: 1.0)]))
        p = CalcPolicy()
        p.label = "m1"
        ev = client.evals.create(
            env=env,
            dataset="calc",
            models=[p],
            samples=1,
            timeout_s=0.15,
            max_concurrency=3,
        )
        ev._gate = Gate(max_error_rate=0.05)
        ev.wait()
        release.set()
        self.assertEqual(ev.gate.errored, ["m1"])
        self.assertAlmostEqual(ev.gate.error_rates["m1"], 1 / 3)
        self.assertEqual(ev.gate.exit_code, EXIT_ERROR_RATE)
        err_out = server.outputs[ev.id][("m1", 1, 0)]
        self.assertEqual(err_out["scores"], {})
        self.assertIn("timeout", err_out["error"] or "")

    def test_multi_model_eval_runs_policies_concurrently(self) -> None:
        records = [{"id": "t0", "prompt": "1+1", "expected_output": "2"}]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        barrier = threading.Barrier(2, timeout=2.0)

        class BarrierPolicy:
            def __init__(self, label: str) -> None:
                self.label = label

            def turn(self, req: TurnRequest) -> TurnResult:
                barrier.wait()
                return TurnResult(message={"role": "assistant", "content": "2"}, text="2")

        env: Environment[None] = Environment(rubric=Rubric([Scorer("ok", fn=lambda _t: 1.0)]))
        ev = client.evals.create(
            env=env,
            dataset="calc",
            models=[BarrierPolicy("a"), BarrierPolicy("b")],
            samples=1,
            max_concurrency=2,
        )
        ev.wait()
        self.assertEqual(len(server.outputs[ev.id]), 2)

    def test_done_cells_uses_api_max_limit_and_detects_cursor_loops(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS[:1]]
        seen_limits: list[int] = []
        loop_mode = [False]

        class CheckingServer(FakeEnvEvalServer):
            def handle(self, req: Sent) -> Any:
                if req.method == "GET" and req.path.endswith("/outputs"):
                    lim = int(req.query.get("limit", ["0"])[0])
                    seen_limits.append(lim)
                    if lim > 200:
                        return problem(422, "validation_error", "limit must be <= 200")
                    if loop_mode[0]:
                        return json_reply({"data": [{"model": "m1", "task_index": 0, "sample_index": 0}], "next_cursor": "same-cursor"})
                return super().handle(req)

        server = CheckingServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        p = CalcPolicy()
        p.label = "m1"
        ev = client.evals.create(env=calc_env(), dataset="calc", models=[p], samples=1).wait()
        self.assertEqual(ev.status, "completed")
        self.assertEqual(seen_limits, [200])

        loop_mode[0] = True
        ev2 = client.evals.create(env=calc_env(), dataset="calc", models=[p], samples=1)
        with self.assertRaises(grad.PaginationLoopError):
            ev2.wait()

    def test_duplicate_snapshot_labels_and_invalid_max_turns_are_rejected(self) -> None:
        from grad.trainers import Snapshot

        records = [{"id": "t0", "prompt": "hi"}]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)
        env: Environment[None] = Environment(rubric=Rubric([Scorer("ok", fn=lambda _t: 1.0)]))

        class FakeSameStepSnap(Snapshot):
            def __init__(self, seq: int) -> None:
                self.seq = seq
                self._resolved: int | None = None

            @property
            def step(self) -> int:
                self._resolved = 5
                return 5

            @property
            def label(self) -> str:
                return f"trn_1@{self._resolved}" if self._resolved is not None else f"trn_1@snapshot:{self.seq}"

            def turn(self, req: TurnRequest) -> TurnResult:
                raise AssertionError("not called")

        with self.assertRaisesRegex(ValueError, "unique"):
            client.evals.create(env=env, dataset="calc", models=[FakeSameStepSnap(1), FakeSameStepSnap(2)])

        p = CalcPolicy()
        p.label = "m1"
        with self.assertRaises(ValueError):
            client.evals.create(env=env, dataset="calc", models=[p], max_turns=0)
        with self.assertRaises(ValueError):
            client.evals.create(env=env, dataset="calc", models=[p], baseline="m1", baseline_eval="ev_1@m1")


class EnvEvalCLI(unittest.TestCase):
    def test_cli_forwards_only_configured_or_restored_effort(self) -> None:
        from test_policies import completion, endpoint

        server = FakeEnvEvalServer(datasets={"calc": [{"prompt": "1+1", "expected_output": "2"}]})
        client, _ = wire_env_eval_client(server)
        transport, sent = endpoint([completion({"role": "assistant", "content": "2"})])

        def policy(model: str, **kwargs: Any) -> OpenAI:
            return OpenAI(model, transport=transport, **kwargs)

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("grad.client.Grad", return_value=client),
            mock.patch("grad.cli.load_env", return_value=calc_env()),
            mock.patch("grad.policies.OpenAI", side_effect=policy),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            args = ["env-eval", "--env", "calc:env", "--models", "m", "--inference-url", "http://inf.test/v1", "--json"]
            self.assertEqual(grad_cli.main([*args, "--dataset", "calc"]), 0)
            self.assertNotIn("reasoning_effort", json.loads(sent[-1].content))
            self.assertEqual(grad_cli.main([*args, "--dataset", "calc", "--reasoning-effort", "low"]), 0)
            self.assertEqual(json.loads(sent[-1].content)["reasoning_effort"], "low")
            with OpenAI("m", base_url="http://inf.test/v1", forward_reasoning_effort=True) as base:
                saved = client.evals.create(env=calc_env(), models=[base], dataset="calc", reasoning_effort="medium")
            self.assertEqual(grad_cli.main([*args, "--resume", saved.id]), 0)
            self.assertEqual(json.loads(sent[-1].content)["reasoning_effort"], "medium")

            with OpenAI("m", base_url="http://inf.test/v1", forward_reasoning_effort=True) as base:
                partial = client.evals.create(
                    env=calc_env(), models=[base], dataset="calc", reasoning_effort="medium", samples=2,
                )
            server.outputs[partial.id][("m", 0, 0)] = {"model": "m", "scores": {"correct": 1.0}}
            view = server._eval_view
            first = True

            def hide_first_env(ev: dict[str, Any]) -> dict[str, Any]:
                nonlocal first
                result = view(ev)
                if first:
                    result.pop("env")
                    first = False
                return result

            before = len(sent)
            with mock.patch.object(server, "_eval_view", side_effect=hide_first_env):
                self.assertEqual(grad_cli.main([*args, "--resume", partial.id]), 0)
            self.assertEqual(len(sent), before + 1)
            self.assertEqual(json.loads(sent[-1].content)["reasoning_effort"], "medium")
            self.assertEqual([row["sample_index"] for row in server.post_batches[-1]], [1])

    def test_cli_step_summary_json_github_run_id_and_exit_codes(self) -> None:
        records = [{"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output} for t in TASKS]
        server = FakeEnvEvalServer(datasets={"calc": records})
        client, _ = wire_env_eval_client(server)

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "my_env.py"
            env_file.write_text(
                "import grad\n"
                "def calculator(expression: str) -> str:\n"
                "    return str(eval(expression, {'__builtins__': {}}))\n"
                "def ok(t):\n"
                "    return t.text.rsplit(' ', 1)[-1] == t.expected_output\n"
                "env = grad.environments.Tools([calculator], rubric=grad.Rubric([grad.Scorer('ok', fn=ok)]), max_turns=4)\n",
                encoding="utf-8",
            )
            summary_file = Path(tmp) / "summary.md"

            def fake_openai(model: str, **_kw: Any) -> CalcPolicy:
                self.assertTrue(_kw["forward_reasoning_effort"])
                pol = CalcPolicy(wrong={"all"} if model == "cand" else None)
                pol.label = model
                return pol

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            env_vars = {
                "GITHUB_RUN_ID": "gh-run-999",
                "GITHUB_STEP_SUMMARY": str(summary_file),
                "INFERENCE_KEY": "sk-test",
            }
            with (
                mock.patch.dict(os.environ, env_vars, clear=False),
                mock.patch("grad.client.Grad", return_value=client),
                mock.patch("grad.policies.OpenAI", side_effect=fake_openai),
                contextlib.redirect_stdout(out_buf),
                contextlib.redirect_stderr(err_buf),
            ):
                code = grad_cli.main(
                    [
                        "env-eval",
                        "--env",
                        f"{env_file}:env",
                        "--models",
                        "base,cand",
                        "--dataset",
                        "calc",
                        "--inference-url",
                        "http://inf.test/v1",
                        "--inference-key-env",
                        "INFERENCE_KEY",
                        "--reasoning-effort",
                        "low",
                        "--baseline",
                        "base",
                        "--max-drop",
                        "0.02",
                        "--gate-rule",
                        "delta",
                        "--samples",
                        "2",
                        "--seed",
                        "1",
                        "--json",
                    ]
                )
            self.assertEqual(code, EXIT_REGRESSION, err_buf.getvalue())
            doc = json.loads(out_buf.getvalue())
            self.assertEqual(doc["error"]["code"], "eval_regressed")
            self.assertEqual(doc["error"]["regressed"], ["cand"])
            self.assertEqual(doc["gate"]["exit_code"], EXIT_REGRESSION)
            self.assertIn("gh-run-999", server.by_key)
            self.assertEqual(server.evals[server.by_key["gh-run-999"]]["env"]["reasoning_effort"], "low")
            md = summary_file.read_text(encoding="utf-8")
            self.assertIn("**regressed**", md)
            self.assertIn("| cand ✗ |", md)

            # Usage error in --json mode emits JSON envelope on stderr and exits 2.
            err_buf2 = io.StringIO()
            with contextlib.redirect_stderr(err_buf2):
                code2 = grad_cli.main(["env-eval", "--env", "badref", "--models", "a", "--inference-url", "http://x/v1", "--json"])
            self.assertEqual(code2, 2)
            self.assertEqual(json.loads(err_buf2.getvalue())["error"]["code"], "usage_error")

            # Invalid flag values / argparse errors in --json mode also exit 2 with clean JSON (not tracebacks).
            for bad_argv in (
                ["env-eval", "--unknown-flag", "--json"],
                ["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--baseline", "a", "--max-drop", "2.0", "--json"],
                ["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--max-error-rate", "1.5", "--json"],
                ["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--timeout-s", "0", "--json"],
                ["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--baseline", "a", "--baseline-eval", "ev_1@a", "--json"],
                ["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--baseline", "a", "--gate-rule", "delta", "--json"],
                ["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--baseline-eval", "ev_1@", "--json"],
            ):
                eb = io.StringIO()
                ob = io.StringIO()
                with mock.patch("grad.client.Grad", return_value=client), contextlib.redirect_stdout(ob), contextlib.redirect_stderr(eb):
                    rc = grad_cli.main(bad_argv)
                self.assertEqual(rc, 2, f"{bad_argv} -> {rc}: {eb.getvalue()}")
                self.assertEqual(ob.getvalue(), "", f"unexpected stdout for {bad_argv}")
                self.assertEqual(json.loads(eb.getvalue())["error"]["code"], "usage_error")

            # GradAPIError subclasses map to standard CLI exit codes (e.g. NotFound -> 4, Auth -> 3).
            for exc, want_rc in (
                (grad.AuthenticationError(method="POST", url="/v1/evals", status=401, code="unauthorized", title="Unauthorized", detail="bad key", request_id=None, errors=[]), 3),
                (grad.NotFoundError(method="GET", url="/v1/evals/ev_1", status=404, code="not_found", title="Not Found", detail="missing", request_id=None, errors=[]), 4),
                (grad.ValidationError(method="POST", url="/v1/evals", status=422, code="validation_error", title="Unprocessable", detail="bad", request_id=None, errors=[]), 5),
                (grad.GradConfigError("no key"), 2),
            ):
                eb = io.StringIO()
                with mock.patch("grad.client.Grad", side_effect=exc), contextlib.redirect_stderr(eb):
                    rc = grad_cli.main(["env-eval", "--env", f"{env_file}:env", "--models", "a", "--inference-url", "http://x/v1", "--json"])
                self.assertEqual(rc, want_rc)
                self.assertEqual(json.loads(eb.getvalue())["error"]["exit_code"], want_rc)

            # step_summary escapes markdown pipes, backticks, and newlines in names/models.
            fake_ev = mock.Mock(
                name="ev",
                id="ev_1",
                summary=[mock.Mock(model="a|b\nc`d", overall=0.5, ci_low=0.4, ci_high=0.6, vs_baseline=None, tasks=10)],
            )
            fake_ev.name = "eval`name\ninject"
            fake_gate = GateResult(passed=True, regressed=[], errored=[], error_rates={"a|b\nc`d": 0.0})
            md_safe = grad_cli.step_summary(fake_ev, fake_gate)
            self.assertNotIn("a|b", md_safe)
            self.assertIn(r"a\|b", md_safe)
            self.assertNotIn("\ninject", md_safe)
            for line in md_safe.splitlines():
                if line.startswith("| ") and "a\\|b" in line:
                    self.assertEqual(line.count("|") - line.count(r"\|"), 7)


if __name__ == "__main__":
    unittest.main()
