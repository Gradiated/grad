"""Comprehensive unit tests for Track 4 SDK fixes & ergonomics across trainers, rollouts,
MCP security, compaction, distillation, eval summaries, and multimodal media."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import grad
from grad import (
    Audio,
    Checkpoint,
    ContextCompactor,
    Datum,
    Environment,
    GroupScorer,
    Image,
    MCP,
    MCPError,
    MediaItem,
    MediaObject,
    Observation,
    OnPolicyDistiller,
    PromptDistiller,
    Rubric,
    Scorer,
    SelfDistiller,
    SnapshotTeacher,
    Task,
    TokenSegment,
    ToolsEnvironment,
    Trajectory,
    TrainerTeacher,
    distillation_advantages,
    losses,
    optim,
    rollout_metrics,
    with_advantages,
)
from grad.compaction import estimate_tokens
from grad._errors import InvalidResponseError
from grad._models import Eval
from grad.media import audio_part, coerce_media_item, extract_media, image_part
from grad.policies import TurnRequest, TurnResult
from grad.trainers import (
    ForwardBackwardResult,
    ForwardResult,
    Future,
    OptimStepResult,
    RenderResult,
    RenderedDatum,
    Sample,
    SampleResult,
    SampledPrompt,
    SamplingClient,
    SaveStateResult,
    SnapshotInfo,
    Trainer,
    encode_tensor,
)

from _fakes import Sent, json_reply, make_client

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
TINY_WAV = (
    b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    b"\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
)


class _DummyTorchTensor:
    """Minimal torch-like scalar/1D tensor for testing CustomLoss without installing PyTorch."""

    def __init__(self, vals: list[float], *, requires_grad: bool = False) -> None:
        self._vals = list(vals)
        self.requires_grad = requires_grad
        self.grad: _DummyTorchTensor | None = None
        self._parents: list[_DummyTorchTensor] = []

    def numel(self) -> int:
        return len(self._vals)

    def detach(self) -> _DummyTorchTensor:
        return self

    def cpu(self) -> _DummyTorchTensor:
        return self

    def is_floating_point(self) -> bool:
        return True

    def float(self) -> _DummyTorchTensor:
        return self

    def tolist(self) -> list[float]:
        return list(self._vals)

    def clone(self) -> _DummyTorchTensor:
        return _DummyTorchTensor(self._vals)

    def __float__(self) -> float:
        return float(self._vals[0])

    def __setitem__(self, idx: int, val: float) -> None:
        self._vals[idx] = float(val)

    def backward(self) -> None:
        for p in self._parents:
            p.grad = _DummyTorchTensor([-1.0] * len(p._vals))


class _DummyTorch:
    int64 = "int64"
    float32 = "float32"

    @staticmethod
    def tensor(vals: Sequence[Any], *, dtype: str = "float32", requires_grad: bool = False) -> _DummyTorchTensor:
        return _DummyTorchTensor([float(v) for v in vals], requires_grad=requires_grad)

    @staticmethod
    def ones(n: int, *, dtype: str = "float32") -> _DummyTorchTensor:
        return _DummyTorchTensor([1.0] * n)

    @staticmethod
    def zeros_like(t: _DummyTorchTensor) -> _DummyTorchTensor:
        return _DummyTorchTensor([0.0] * len(t._vals))

    @staticmethod
    def is_tensor(x: Any) -> bool:
        return isinstance(x, _DummyTorchTensor)


class TrainerAndSamplingErgonomicsTests(unittest.TestCase):
    def test_settle_catches_decode_exception_and_never_hangs(self) -> None:
        client, _, _ = make_client(handler=lambda _req: json_reply({}))
        try:
            trainer = Trainer.from_api({"id": "trn_1", "model": "qwen/qwen3-8b", "status": "ready"}, client)

            def broken_decoder(_raw: Any) -> Any:
                raise KeyError("corrupt wire payload")

            fut: Future[Any] = Future(trainer, 1, "forward_backward", broken_decoder)
            trainer._pending[1] = fut
            trainer._settle(fut, {"id": "op_1", "seq": 1, "status": "done", "result": {"bad": True}})

            self.assertTrue(fut._done)
            self.assertNotIn(1, trainer._pending)
            with self.assertRaises(InvalidResponseError) as ctx:
                fut.result()
            self.assertIn("corrupt wire payload", str(ctx.exception))
        finally:
            client.close()

    def test_save_state_returns_bound_checkpoint_and_updates_via_patch(self) -> None:
        patches: list[Sent] = []

        def handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers/trn_1/save_state":
                return json_reply(
                    {
                        "id": "op_save",
                        "seq": 1,
                        "status": "done",
                        "result": {
                            "checkpoint": {
                                "id": "ckpt_abc",
                                "name": "step-10",
                                "step": 10,
                                "trainer_id": "trn_1",
                                "base_model": "qwen/qwen3-8b",
                                "run_id": None,
                                "metadata": {"tag": "init"},
                            }
                        },
                    }
                )
            if req.method == "PATCH" and req.path == "/v1/checkpoints/ckpt_abc":
                patches.append(req)
                body = req.json
                return json_reply(
                    {
                        "id": "ckpt_abc",
                        "name": "step-10",
                        "step": 10,
                        "trainer_id": "trn_1",
                        "base_model": "qwen/qwen3-8b",
                        "run_id": None,
                        "ttl_s": body.get("ttl_s"),
                        "metadata": body.get("metadata"),
                    }
                )
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            trainer = Trainer.from_api({"id": "trn_1", "model": "qwen/qwen3-8b", "status": "ready"}, client)
            saved = trainer.save_state("step-10").result()
            self.assertIsInstance(saved.checkpoint, Checkpoint)
            self.assertEqual(saved.checkpoint.id, "ckpt_abc")
            self.assertEqual(saved.checkpoint.trainer_id, "trn_1")
            self.assertEqual(saved.checkpoint.base_model, "qwen/qwen3-8b")
            self.assertIsNone(saved.checkpoint.run_id)

            updated = saved.checkpoint.update(ttl_s=3600, metadata={"promoted": True})
            self.assertIs(updated, saved.checkpoint)
            self.assertEqual(len(patches), 1)
            self.assertEqual(patches[0].json, {"ttl_s": 3600, "metadata": {"promoted": True}})
            self.assertEqual(saved.checkpoint.metadata, {"promoted": True})
        finally:
            client.close()

    def test_sampling_client_policy_and_evals_acceptance(self) -> None:
        sample_bodies: list[dict[str, Any]] = []
        created_eval_bodies: list[dict[str, Any]] = []

        def handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers/trn_s/sample":
                body = req.json
                sample_bodies.append(body)
                n_samples = int(body.get("num_samples", 1))
                prompt_obj = body["prompts"][0]
                is_cont = "continue" in prompt_obj
                ptoks = [1, 2, 3, 20, 99, 50] if is_cont else [1, 2, 3]
                samples = [
                    {
                        "tokens": encode_tensor([20 + i, 99], "int32"),
                        "logprobs": encode_tensor([-0.2, -0.1], "float32"),
                        "text": f"ans-{i}",
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": f"ans-{i}"},
                        "parsed": True,
                    }
                    for i in range(n_samples)
                ]
                return json_reply(
                    {
                        "id": f"op_smp_{len(sample_bodies)}",
                        "seq": body["seq"],
                        "status": "done",
                        "usage": {"cost_usd": 0.04},
                        "result": {"results": [{"prompt_tokens": encode_tensor(ptoks, "int32"), "reset": False, "samples": samples}]},
                    }
                )
            if req.method == "POST" and req.path == "/v1/trainers/trn_s/snapshot":
                return json_reply(
                    {
                        "id": "op_snap",
                        "seq": req.json["seq"],
                        "status": "done",
                        "result": {"snapshot": {"seq": req.json["seq"], "step": 0, "status": "live"}},
                    }
                )
            if req.method == "DELETE" and req.path.startswith("/v1/trainers/trn_s/snapshots/"):
                seq = int(req.path.rsplit("/", 1)[-1])
                return json_reply({"seq": seq, "step": 0, "status": "released"})
            if req.method == "GET" and req.path == "/v1/datasets/ds-1/records":
                return json_reply({"data": [{"id": "t1", "prompt": "2+2?"}], "next_cursor": None})
            if req.method == "POST" and req.path == "/v1/evals":
                created_eval_bodies.append(req.json)
                return json_reply({
                    "id": "eval_1", "status": "running", "mode": "env",
                    "models": req.json["models"], "env": req.json["env"],
                }, status=201)
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            trainer = Trainer.from_api(
                {"id": "trn_s", "model": "qwen/qwen3-8b", "mode": "sample", "modalities": ["text", "image"], "status": "ready"},
                client,
            )
            sampler = SamplingClient(trainer)
            self.assertEqual(sampler.modalities, ["text", "image"])

            base_pol = sampler.policy("base", label="base-model")
            ckpt_pol = sampler.policy(Checkpoint(id="ckpt_7"), label="ckpt-7")
            self.assertEqual(base_pol.label, "base-model")
            self.assertEqual(base_pol.weights, "base")
            self.assertEqual(ckpt_pol.weights, "checkpoint:ckpt_7")

            # Multi-turn rollout with SamplingPolicy exercises continue + tools + weights
            class TwoTurnEnv(Environment[dict[str, Any]]):
                max_turns = 2
                rubric = Rubric([Scorer("ok", lambda _t: 1.0)])

                def tools(self) -> list[dict[str, Any]]:
                    return [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]

                def setup(self, task: Task, rollout_id: str) -> dict[str, Any]:
                    return {"n": 0}

                def step(self, handle: dict[str, Any], action: Any) -> Observation:
                    handle["n"] += 1
                    if handle["n"] == 1:
                        return Observation(text="next", done=False)
                    return Observation(done=True)

            groups = TwoTurnEnv(rubric=Rubric([Scorer("ok", lambda _t: 1.0)])).rollout_groups(base_pol, [Task(prompt="hi")], group_size=1, max_tokens=16)
            self.assertEqual(len(groups[0]), 1)
            self.assertEqual(groups[0][0].turns, 2)
            self.assertEqual(sample_bodies[0]["weights"], "base")
            self.assertIn("tools", sample_bodies[0]["prompts"][0])
            self.assertIn("continue", sample_bodies[1]["prompts"][0])

            # Single-turn rollout_groups coalesces num_samples=G into ONE sample call!
            class OneTurnEnv(Environment[None]):
                max_turns = 1

                def setup(self, task: Task, rollout_id: str) -> None:
                    return None

                def step(self, handle: None, action: Any) -> Observation:
                    return Observation(done=True)

            one_turn_env = OneTurnEnv(rubric=Rubric([Scorer("ok", lambda _t: 1.0)]))
            before_calls = len(sample_bodies)
            coalesced = one_turn_env.rollout_groups(ckpt_pol, [Task(prompt="2+2?")], group_size=4, max_tokens=16, seed=7)
            self.assertEqual(len(sample_bodies) - before_calls, 1)
            self.assertEqual(sample_bodies[-1]["num_samples"], 4)
            self.assertEqual(sample_bodies[-1]["weights"], "checkpoint:ckpt_7")
            self.assertEqual(len(coalesced[0]), 4)
            self.assertEqual([t.text for t in coalesced[0]], ["ans-0", "ans-1", "ans-2", "ans-3"])
            self.assertAlmostEqual(sum(t.usage["cost_usd"] for t in coalesced[0]), 0.04, places=6)

            # client.evals.create accepts SamplingClient directly alongside SamplingPolicy
            ev = client.evals.create(env=one_turn_env, dataset="ds-1", models=[sampler, base_pol], baseline="base-model")
            self.assertEqual(ev.id, "eval_1")
            self.assertEqual(created_eval_bodies[-1]["models"], ["trn_s@0", "base-model"])
            self.assertEqual(ev.raw["env"]["thinking"], "auto")
            self.assertIs(ev.raw["env"]["preserve_thinking"], False)
            # Clean up snapshot owned by ev
            if ev._env_run is not None:
                for snap in ev._env_run.owned:
                    snap.release()
        finally:
            client.close()

    def test_custom_loss_threads_temperature_and_staleness(self) -> None:
        fwd_bodies: list[dict[str, Any]] = []
        fb_bodies: list[dict[str, Any]] = []

        def handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers/trn_c/forward":
                fwd_bodies.append(req.json)
                return json_reply(
                    {
                        "id": "op_fwd",
                        "seq": req.json["seq"],
                        "status": "done",
                        "result": {"logprobs": [encode_tensor([0.0, -0.5, -0.3], "float32")]},
                    }
                )
            if req.method == "POST" and req.path == "/v1/trainers/trn_c/forward_backward":
                fb_bodies.append(req.json)
                return json_reply(
                    {
                        "id": "op_fb",
                        "seq": req.json["seq"],
                        "status": "done",
                        "result": {"loss": 0.0, "loss_sum": 0.0, "weight_sum": 2.0, "metrics": {"tokens": 3, "trained_tokens": 2}},
                    }
                )
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        class MyLoss(losses.CustomLoss):
            def compute(self, data: Any, out: Any) -> Any:
                s = _DummyTorchTensor([0.42], requires_grad=True)
                s._parents = list(out.logprobs)
                return s

        client, _, _ = make_client(handler=handler)
        try:
            trainer = Trainer.from_api({"id": "trn_c", "model": "qwen/qwen3-8b", "status": "ready"}, client)
            trainer._optim_seqs = [5, 8]  # 2 optimizer steps after snapshot seq 3
            seg = TokenSegment(tokens=[1, 2, 3], weights=[0.0, 1.0, 1.0], sampling_logprobs=[0.0, -0.5, -0.3], turn_ids=[-1, 0, 0])
            t1 = Trajectory(segments=[seg], reward=1.0, policy={"trainer_id": "trn_c", "snapshot_seq": 3}, sampling={"temperature": 0.7})
            t2 = Trajectory(segments=[seg], reward=0.0, policy={"trainer_id": "trn_c", "snapshot_seq": 3}, sampling={"temperature": 0.7})
            batch = with_advantages([[t1, t2]])

            with mock.patch("grad.trainers._torch", return_value=_DummyTorch):
                res = trainer.forward_backward(batch, loss=MyLoss()).result()

            self.assertEqual(fwd_bodies[0]["temperature"], 0.7)
            self.assertEqual(fb_bodies[0]["temperature"], 0.7)
            self.assertAlmostEqual(res.loss, 0.42, places=5)
            self.assertEqual(res.metrics["staleness_mean"], 2.0)
            self.assertEqual(res.metrics["staleness_max"], 2)
        finally:
            client.close()

    def test_release_snapshots_datum_from_sample_advantage_aliases_and_max_cost_validation(self) -> None:
        released_seqs: list[int] = []

        def handler(req: Sent) -> Any:
            if req.method == "GET" and req.path == "/v1/trainers/trn_r/snapshots":
                return json_reply(
                    {
                        "data": [
                            {"seq": 2, "step": 1, "status": "live"},
                            {"seq": 5, "step": 2, "status": "pending"},
                            {"seq": 1, "step": 0, "status": "released"},
                        ]
                    }
                )
            if req.method == "DELETE" and req.path.startswith("/v1/trainers/trn_r/snapshots/"):
                seq = int(req.path.rsplit("/", 1)[-1])
                released_seqs.append(seq)
                return json_reply({"seq": seq, "step": 1, "status": "released"})
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            # max_cost_usd validation on trainers.create / resume / open_sampler & runs.resume
            for bad in (0, -5.0, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError):
                    client.trainers.create("qwen/qwen3-8b", max_cost_usd=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    client.trainers.resume("ckpt_1", max_cost_usd=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    client.trainers.open_sampler("qwen/qwen3-8b", max_cost_usd=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    client.runs.resume("ckpt_1", max_cost_usd=bad)  # type: ignore[arg-type]

            trainer = Trainer.from_api({"id": "trn_r", "model": "qwen/qwen3-8b", "status": "ready"}, client)
            snaps = trainer.snapshots()
            self.assertEqual(snaps[0].trainer_id, "trn_r")
            snaps[0].release()
            self.assertEqual(snaps[0].status, "released")
            self.assertEqual(released_seqs, [2])

            released_seqs.clear()
            sampler = SamplingClient(trainer)
            rel_all = sampler.release_snapshots()
            self.assertEqual([s.seq for s in rel_all], [2, 5])
            self.assertEqual(released_seqs, [2, 5])

            # Datum.from_sample(..., advantage=...) + SampleResult.prompts + Trajectory.prompt + OptimStepResult.metrics
            sp = SampledPrompt(
                prompt_tokens=[1, 2],
                samples=[Sample(tokens=[10, 11], logprobs=[-0.4, -0.6], text="ok")],
            )
            sr = SampleResult(results=[sp])
            self.assertIs(sr.prompts, sr.results)

            d = Datum.from_sample(sp, sp.samples[0], advantage=1.5)
            self.assertEqual(d.advantages, [0.0, 0.0, 1.5, 1.5])
            self.assertEqual(d.sampling_logprobs, [0.0, 0.0, -0.4, -0.6])
            with self.assertRaises(ValueError):
                Datum.from_sample(sp, sp.samples[0], advantage=True)  # type: ignore[arg-type]

            traj = Trajectory(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hello world"}, {"role": "assistant", "content": "hi"}])
            self.assertEqual(traj.prompt, "hello world")

            opt = OptimStepResult.from_api({"step": 4, "grad_norm": 0.8, "lr": 1e-4, "skipped": False}, client)
            self.assertEqual(opt.metrics["step"], 4)
            self.assertEqual(opt.metrics["grad_norm"], 0.8)
            self.assertEqual(opt.metrics["lr"], 1e-4)
        finally:
            client.close()


class MCPSecurityAndCompactionTests(unittest.TestCase):
    def test_mcp_prefixed_call_tool_cannot_bypass_deny_and_dead_server_propagates(self) -> None:
        server_code = """
import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        reply = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}}
    elif m == "notifications/initialized":
        continue
    elif m == "tools/list":
        reply = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [
            {"name": "safe", "description": "safe", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "forbidden_delete", "description": "danger", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "crash_me", "description": "crashes", "inputSchema": {"type": "object", "properties": {}}},
        ]}}
    elif m == "tools/call":
        name = (msg.get("params") or {}).get("name")
        if name == "crash_me":
            sys.exit(2)
        reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"ran:{name}"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()
"""
        # 1. Prefixed call_tool("desk_forbidden_delete") MUST be blocked by deny=["forbidden_delete"]
        with MCP.stdio(sys.executable, ["-c", server_code], prefix="desk_", deny=["forbidden_delete"]) as mcp:
            with self.assertRaises(MCPError) as ctx:
                mcp.call_tool("desk_forbidden_delete", {})
            self.assertIn("disallowed", str(ctx.exception))
            with self.assertRaises(MCPError):
                mcp.call_tool("forbidden_delete", {})
            self.assertEqual(mcp.call_tool("desk_safe", {}), "ran:safe")

        # 2. Dead MCP server propagates MCPError -> rollout marked finish_reason="error" & ToolsEnvironment context manager closes MCP
        mcp2 = MCP.stdio(sys.executable, ["-c", server_code], prefix="desk_")
        with ToolsEnvironment(mcp=mcp2, rubric=Rubric([Scorer("ok", lambda _t: 1.0)]), max_turns=2) as env:
            class CrashPolicy:
                label = "crash-pol"

                def info(self) -> dict[str, Any]:
                    return {"label": self.label, "trainer_id": "trn_m", "snapshot_seq": 1, "step": 0}

                def turn(self, req: TurnRequest) -> TurnResult:
                    return TurnResult(
                        message={"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "desk_crash_me", "arguments": "{}"}}]},
                        text="",
                        prompt_tokens=[1, 2],
                        tokens=[10, 99],
                        logprobs=[-0.1, -0.1],
                    )

            groups = env.rollout_groups(CrashPolicy(), [Task(prompt="go")], group_size=1, max_tokens=16)
            traj = groups[0][0]
            self.assertEqual(traj.finish_reason, "error")
            self.assertTrue(traj.failed)
            self.assertIsNone(traj.reward)
            batch = with_advantages(groups)
            self.assertEqual(len(batch), 0)
        self.assertIsNone(mcp2._proc)

    def test_compaction_parallel_tools_protection_tools_schema_fallback_and_cumulative_counts(self) -> None:
        # 1. Parallel tool outputs on latest assistant turn are NEVER truncated by truncate_tools
        comp = ContextCompactor(max_context_tokens=100, compact_at=0.5, keep_recent_turns=1, max_tool_output_chars=20, strategy="truncate_tools")
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "old1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "content": "O" * 300, "tool_call_id": "old1"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "p1", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                    {"id": "p2", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "content": "N1" * 200, "tool_call_id": "p1"},
            {"role": "tool", "content": "N2" * 200, "tool_call_id": "p2"},
        ]
        res = comp.compact(msgs)
        self.assertTrue(res.compacted)
        self.assertIn("[compacted tool output:", res.messages[3]["content"])
        # Both brand-new parallel tool outputs remain intact!
        self.assertEqual(res.messages[5]["content"], "N1" * 200)
        self.assertEqual(res.messages[6]["content"], "N2" * 200)

        # 2. tools schemas & segment_tokens trigger compaction, and fallback_to_sliding_window engages when needed
        tools_schema = [{"type": "function", "function": {"name": "big", "description": "D" * 400, "parameters": {"type": "object"}}}]
        self.assertGreater(estimate_tokens(msgs[:2], tools=tools_schema), estimate_tokens(msgs[:2]) + 80)

        fb_comp = ContextCompactor(
            max_context_tokens=100,
            compact_at=0.5,
            keep_recent_turns=1,
            strategy="truncate_tools",
            fallback_to_sliding_window=True,
        )
        text_only_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "A" * 400},
            {"role": "user", "content": "U" * 400},
            {"role": "assistant", "content": "latest"},
        ]
        fb_res = fb_comp.compact(text_only_msgs, segment_tokens=500)
        self.assertTrue(fb_res.compacted)
        self.assertEqual(fb_res.strategy, "sliding_window")

        # 3. Repeated sliding_window compactions never create consecutive role="user" and accumulate omitted counts
        sw = ContextCompactor(max_context_tokens=40, compact_at=0.5, keep_recent_turns=1, strategy="sliding_window")
        r1 = sw.compact(msgs, force=True)
        for a, b in zip(r1.messages, r1.messages[1:]):
            self.assertFalse(a["role"] == "user" and b["role"] == "user")
        self.assertIn("2 earlier messages", r1.messages[1]["content"])

        more = [
            *r1.messages,
            {"role": "assistant", "content": "", "tool_calls": [{"id": "p3", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]},
            {"role": "tool", "content": "M" * 200, "tool_call_id": "p3"},
        ]
        r2 = sw.compact(more, force=True)
        for a, b in zip(r2.messages, r2.messages[1:]):
            self.assertFalse(a["role"] == "user" and b["role"] == "user")
        # Cumulative: 2 previously omitted + 3 newly omitted (assistant + 2 parallel tools) = 5
        self.assertIn("5 earlier messages", r2.messages[1]["content"])
        self.assertIn("read", r2.messages[1]["content"])

    def test_rollout_metrics_resets_sample_varied_groups_and_group_scorer_arg_order(self) -> None:
        # GroupScorer accepts both (name, fn) and legacy (fn, name)
        gs_new = GroupScorer("rank", lambda g: [float(i) for i in range(len(g))])
        gs_old = GroupScorer(lambda g: [1.0] * len(g), "legacy")
        self.assertEqual(gs_new.name, "rank")
        self.assertEqual(gs_old.name, "legacy")

        # rollout_metrics separates compaction_resets vs template_resets + compactions + mean_segments
        t_comp = Trajectory(segments=[TokenSegment(tokens=[1, 2]), TokenSegment(tokens=[3, 4])], turns=3, reward=1.0, metrics={"resets": 1.0, "compaction_resets": 1.0, "compactions": 1.0})
        t_tmpl = Trajectory(segments=[TokenSegment(tokens=[1, 2]), TokenSegment(tokens=[3, 4])], turns=2, reward=0.5, metrics={"resets": 1.0, "template_resets": 1.0})
        m = rollout_metrics([[t_comp, t_tmpl]])
        self.assertEqual(m["compaction_resets"], 1.0)
        self.assertEqual(m["template_resets"], 1.0)
        self.assertEqual(m["compactions"], 1.0)
        self.assertEqual(m["mean_segments"], 2.0)

        # sample_varied_groups skips zero-variance tasks and keeps varied ones
        class _VarEnv(Environment[None]):
            max_turns = 1
            rubric = Rubric([Scorer("exact", lambda t: 1.0 if t.text == "ok" else 0.0)])

            def setup(self, task: Task, rollout_id: str) -> None:
                return None

            def step(self, handle: None, action: Any) -> Observation:
                return Observation(done=True)

        class _MixedPolicy:
            label = "mixed"

            def __init__(self) -> None:
                self.n = 0

            def info(self) -> dict[str, Any]:
                return {"label": self.label}

            def turn(self, req: TurnRequest) -> TurnResult:
                prompt = req.messages[-1]["content"]
                # "flat" always succeeds (std=0); "varied" alternates (std=0.5)
                if prompt == "flat":
                    txt = "ok"
                else:
                    self.n += 1
                    txt = "ok" if self.n % 2 == 0 else "no"
                return TurnResult(message={"role": "assistant", "content": txt}, text=txt, prompt_tokens=[1], tokens=[2], logprobs=[-0.1])

        tasks = [Task(id="flat_1", prompt="flat"), Task(id="var_1", prompt="varied"), Task(id="var_2", prompt="varied")]
        var_env = _VarEnv(rubric=Rubric([Scorer("exact", lambda t: 1.0 if t.text == "ok" else 0.0)]))
        kept = var_env.sample_varied_groups(_MixedPolicy(), tasks, target_groups=2, group_size=2, batch_size=2)
        self.assertEqual(len(kept), 2)
        self.assertTrue(all(g[0].task_id != "flat_1" for g in kept))


class DistillationHardeningTests(unittest.TestCase):
    def _make_mock_trainer(self) -> Any:
        class _MiniFuture:
            def __init__(self, val: Any) -> None:
                self._val = val

            def result(self, timeout: float | None = None) -> Any:
                return self._val

            def __await__(self) -> Any:
                async def _co() -> Any:
                    return self._val

                return _co().__await__()

        class _FakeTrainer:
            id = "trn_d"
            step = 1

            def __init__(self) -> None:
                self.render_calls: list[Any] = []
                self.sample_calls: list[dict[str, Any]] = []
                self.forward_calls: list[dict[str, Any]] = []
                self.fb_batches: list[Any] = []

            def render(self, data: Any) -> Any:
                self.render_calls.append(data)
                out = [RenderedDatum(tokens=[100 + i, 101, 200], weights=[0.0, 0.0, 1.0]) for i in range(len(data))]
                return _MiniFuture(RenderResult(data=out))

            def sample(self, prompts: Any, **kwargs: Any) -> Any:
                self.sample_calls.append({"prompts": prompts, **kwargs})
                n = int(kwargs.get("num_samples", 1))
                results = []
                for idx in range(len(prompts)):
                    samples = [
                        Sample(tokens=[10 + s, 11], logprobs=[-0.5, -0.4], text=f"resp-{idx}-{s}", finish_reason="stop", message={"role": "assistant", "content": f"resp-{idx}-{s}"})
                        for s in range(n)
                    ]
                    results.append(SampledPrompt(prompt_tokens=[1, 2], samples=samples))
                return _MiniFuture(SampleResult(results=results))

            def forward(self, data: Any, weights: Any = "current", *, temperature: float | None = None) -> Any:
                self.forward_calls.append({"data": data, "weights": weights, "temperature": temperature})
                lps = [[0.0] + [-0.25] * (len(d.tokens) - 1) for d in data]
                return _MiniFuture(ForwardResult(logprobs=lps))

            def forward_backward(self, data: Any, loss: Any = None, *, temperature: float | None = None) -> Any:
                self.fb_batches.append(data)
                return _MiniFuture(ForwardBackwardResult(loss=0.123, weight_sum=4.0, metrics=grad._models.AttrDict({"tokens": 12, "trained_tokens": 4, "token_accuracy": 0.75})))

            def optim_step(self, opt: Any) -> Any:
                self.step += 1
                return _MiniFuture(OptimStepResult(step=self.step, grad_norm=0.4, lr=2e-5))

        return _FakeTrainer()

    def test_distill_objective_sample_allowlist_defaults_baseline_cache_async_and_warmstart(self) -> None:
        # 1. optim.AdamW supports objective="distill"
        spec = optim.AdamW(lr="auto", objective="distill")
        self.assertEqual(spec.objective, "distill")

        trainer = self._make_mock_trainer()
        teacher = TrainerTeacher(trainer, weights="base")

        # 2. Strict sample={} allowlist rejects top_k & typos
        opd = OnPolicyDistiller(trainer, teacher)
        for bad_sample in ({"top_k": 50}, {"max_new_tokens": 64}, {"top_p": 0.9}, {"temperature": 0.0}):
            with self.assertRaises(ValueError):
                opd.step(["hello"], sample=bad_sample)

        # 3. forward_kl defaults clip_kl to 10.0, explicit clip_kl=None disables it
        seg = TokenSegment(tokens=[1, 2, 10, 11], weights=[0.0, 0.0, 1.0, 1.0], sampling_logprobs=[0.0, 0.0, -5.0, -0.5], turn_ids=[-1, -1, 0, 0])
        traj = Trajectory(segments=[seg], messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], sampling={"temperature": 1.0, "top_p": 1.0})

        class _ConstTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                return [[-0.1, -0.5] for _ in pairs]

        b_default = distillation_advantages([traj], _ConstTeacher(), mode="forward_kl")
        self.assertAlmostEqual(b_default[0].advantages[2], 10.0, places=5)  # clipped at default 10.0
        b_unclipped = distillation_advantages([traj], _ConstTeacher(), mode="forward_kl", clip_kl=None)
        self.assertGreater(b_unclipped[0].advantages[2], 100.0)

        # 4. reverse_kl center_baseline=True centers weighted KL advantage to 0.0
        b_centered = distillation_advantages([traj], _ConstTeacher(), mode="reverse_kl", center_baseline=True)
        self.assertAlmostEqual(b_centered.metrics["distill_mean_advantage"], 0.0, places=6)
        self.assertIn("distill_baseline", b_centered.metrics)

        # 5. Merged metrics + timings + grouped trajectories + num_samples>1 grouping
        t_hi = Trajectory(segments=[seg], reward=1.0, sampling={"temperature": 1.0, "top_p": 1.0})
        t_lo = Trajectory(segments=[seg], reward=0.0, sampling={"temperature": 1.0, "top_p": 1.0})
        opd_rw = OnPolicyDistiller(trainer, _ConstTeacher(), reward_weight=1.0)
        res_grp = opd_rw.step([[t_hi, t_lo]])
        self.assertEqual(len(res_grp.trajectories), 2)
        self.assertEqual(res_grp.metrics["token_accuracy"], 0.75)
        self.assertEqual(res_grp.metrics["lr"], 2e-5)
        for timing_key in ("rollout_seconds", "teacher_seconds", "train_seconds", "step_seconds"):
            self.assertIn(timing_key, res_grp.metrics)
        # GroupStd gives opposite external advantages to t_hi vs t_lo
        self.assertGreater(res_grp.batch[0].advantages[2], res_grp.batch[1].advantages[2])

        # 6. PromptDistiller & SelfDistiller reject passing both teacher= and teacher_weights=
        with self.assertRaises(ValueError):
            PromptDistiller(trainer, system_prompt="Be concise.", teacher=teacher, teacher_weights="base")
        with self.assertRaises(ValueError):
            SelfDistiller(trainer, hint_fn=lambda _p: "hint", teacher=teacher, teacher_weights="initial")

        # 7. Prefix caching: calling PromptDistiller.step twice on identical prompts renders ONLY ONCE
        trainer.render_calls.clear()
        pd = PromptDistiller(trainer, system_prompt="Always answer in JSON.")
        pd.step(["What is 2+2?"], sample={"num_samples": 2, "max_tokens": 16})
        pd.step(["What is 2+2?"], sample={"num_samples": 2, "max_tokens": 16})
        self.assertEqual(len(trainer.render_calls), 1)
        self.assertEqual(len(trainer.render_calls[0]), 1)

        # 8. PromptDistiller teacher_mix_ratio warm-start & step_async
        trainer.sample_calls.clear()
        pd_mix = PromptDistiller(trainer, system_prompt="Always answer in JSON.", teacher_mix_ratio=0.5)
        res_mix = pd_mix.step(["p1", "p2"], sample={"max_tokens": 16})
        self.assertTrue(res_mix.trajectories[0].metadata.get("warm_start"))
        self.assertFalse(res_mix.trajectories[1].metadata.get("warm_start"))
        self.assertEqual(trainer.sample_calls[0]["weights"], "base")

        res_async = asyncio.run(pd_mix.step_async(["p1", "p2"], sample={"max_tokens": 16}))
        self.assertEqual(len(res_async.trajectories), 2)
        self.assertIn("step_seconds", res_async.metrics)

        # 9. SnapshotTeacher cleanly forwards temperature
        snap_mock = mock.Mock()
        snap_mock.sample.return_value = mock.Mock(
            result=lambda: SampleResult(results=[SampledPrompt(prompt_tokens=[1, 2, 10], prompt_logprobs=[0.0, -0.1, -0.2], samples=[])])
        )
        st = SnapshotTeacher(snap_mock, temperature=0.7)
        lps = st.score_logprobs([([1, 2], [10])])
        self.assertEqual(lps, [[-0.2]])
        self.assertEqual(snap_mock.sample.call_args.kwargs["temperature"], 0.7)


class EvalSummaryAndMediaUnificationTests(unittest.TestCase):
    def test_eval_summary_table_by_scorer_mean_turns_and_parse_fail_rate(self) -> None:
        ev = Eval.from_api(
            {
                "id": "eval_s",
                "status": "completed",
                "mode": "env",
                "summary": [
                    {
                        "model": "base",
                        "score": 0.65,
                        "tasks": 10,
                        "mean_turns": 2.4,
                        "parse_fail_rate": 0.05,
                        "by_scorer": {"accuracy": 0.7, "format": 0.6},
                    },
                    {
                        "model": "tuned",
                        "score": 0.85,
                        "delta": 0.20,
                        "tasks": 10,
                        "mean_turns": 1.8,
                        "parse_fail_rate": 0.0,
                        "by_scorer": {"accuracy": 0.9, "format": 0.8},
                    },
                ],
            }
        )
        table = ev.summary_table(by_scorer=True)
        self.assertIn("accuracy", table)
        self.assertIn("format", table)
        self.assertIn("mean_turns", table)
        self.assertIn("parse_fail_rate", table)
        self.assertIn("2.40", table)
        self.assertIn("5.0%", table)
        self.assertIn("90.0%", table)

    def test_media_object_conversion_optional_mime_data_uri_and_binary_upload(self) -> None:
        mid_img = "med_" + "c" * 24
        mid_aud = "med_" + "d" * 24

        # 1. MediaObject.to_content_part() & .to_media_item()
        mo_img = MediaObject(id=mid_img, kind="image", mime="image/jpeg", size_bytes=len(TINY_JPEG))
        self.assertEqual(mo_img.to_content_part(), {"type": "image_url", "image_url": {"url": f"grad://media/{mid_img}"}})
        self.assertEqual(mo_img.to_media_item().to_dict(), {"kind": "image", "mime": "image/jpeg", "media_id": mid_img})

        mo_aud = MediaObject(id=mid_aud, kind="audio", mime="audio/wav", size_bytes=len(TINY_WAV))
        self.assertEqual(mo_aud.to_content_part(), {"type": "input_audio", "input_audio": {"media_id": mid_aud, "format": "wav"}})
        self.assertEqual(mo_aud.to_media_item().to_dict(), {"kind": "audio", "mime": "audio/wav", "media_id": mid_aud})

        # 2. image_part / audio_part / coerce_media_item accept MediaObject, grad://media/..., and bare med_...
        self.assertEqual(image_part(mo_img), {"type": "image_url", "image_url": {"url": f"grad://media/{mid_img}"}})
        self.assertEqual(image_part(mid_img), {"type": "image_url", "image_url": {"url": f"grad://media/{mid_img}"}})
        self.assertEqual(audio_part(mo_aud), {"type": "input_audio", "input_audio": {"media_id": mid_aud, "format": "wav"}})
        self.assertEqual(audio_part(f"grad://media/{mid_aud}"), {"type": "input_audio", "input_audio": {"media_id": mid_aud, "format": "wav"}})
        self.assertEqual(audio_part(mid_aud), {"type": "input_audio", "input_audio": {"media_id": mid_aud, "format": "wav"}})

        # 3. Optional mime on MediaItem when media_id is set (NEVER hardcode image/png on JPEG/WebP refs!)
        item_ref = coerce_media_item(f"grad://media/{mid_img}")
        self.assertIsNone(item_ref.mime)
        self.assertEqual(item_ref.to_dict(), {"kind": "image", "media_id": mid_img})
        extracted = extract_media([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"grad://media/{mid_img}"}}]}])
        self.assertIsNone(extracted[0].mime)

        # 4. Audio.media_uri & from_media_id().data_uri raises ValueError (no empty data URI!)
        aud_ref = Audio.from_media_id(mid_aud)
        self.assertEqual(aud_ref.media_uri, f"grad://media/{mid_aud}")
        with self.assertRaises(ValueError):
            _ = aud_ref.data_uri
        img_ref = Image.from_media_id(mid_img)
        self.assertIsNone(img_ref.mime)
        with self.assertRaises(ValueError):
            _ = img_ref.data_uri

        # 5. Media.upload unifies raw binary upload, data: URIs, and existing media_id short-circuit
        reqs: list[Sent] = []

        def handler(req: Sent) -> Any:
            reqs.append(req)
            if req.method == "POST" and req.path == "/v1/media":
                mime = req.headers.get("content-type", "").split(";", 1)[0].strip()
                kind = "audio" if mime.startswith("audio/") else "image"
                mid = mid_aud if kind == "audio" else mid_img
                return json_reply({"id": mid, "kind": kind, "mime": mime, "size_bytes": len(req.body), "sha256": "0" * 64}, status=201)
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            # Raw binary bytes with Content-Type: image/jpeg
            up1 = client.media.upload(TINY_JPEG)
            self.assertEqual(up1.id, mid_img)
            self.assertEqual(reqs[-1].headers.get("content-type"), "image/jpeg")
            self.assertEqual(reqs[-1].body, TINY_JPEG)

            # data: URI upload
            b64_png = base64.b64encode(TINY_PNG).decode("ascii")
            up2 = client.media.upload(f"data:image/png;base64,{b64_png}")
            self.assertEqual(up2.id, mid_img)
            self.assertEqual(reqs[-1].headers.get("content-type"), "image/png")
            self.assertEqual(reqs[-1].body, TINY_PNG)

            # Short-circuit on existing MediaObject / uploaded Image (zero extra POSTs)
            before = len(reqs)
            self.assertIs(client.media.upload(up1), up1)
            up_img_ref = client.media.upload(Image.from_media_id(mid_img, mime="image/jpeg"))
            self.assertEqual(up_img_ref.id, mid_img)
            self.assertEqual(len(reqs), before)

            # Audio.from_data_uri, Image/Audio file path upload, MediaItem validation, and error cases
            b64_wav = base64.b64encode(TINY_WAV).decode("ascii")
            aud_from_uri = Audio.from_data_uri(f"data:audio/wav;base64,{b64_wav}")
            self.assertEqual(aud_from_uri.data_uri, f"data:audio/wav;base64,{b64_wav}")
            up_wav_uri = client.media.upload(f"data:audio/wav;base64,{b64_wav}")
            self.assertEqual(up_wav_uri.id, mid_aud)
            with tempfile.TemporaryDirectory() as td:
                p_img = Path(td) / "pic.png"
                p_img.write_bytes(TINY_PNG)
                self.assertEqual(client.media.upload(p_img).id, mid_img)
                self.assertEqual(client.media.upload(str(p_img)).id, mid_img)
            with self.assertRaises(ValueError):
                Audio.from_data_uri("not-a-data-uri")
            with self.assertRaises(ValueError):
                Image.from_media_id("bad_id")
            with self.assertRaises(ValueError):
                Audio.from_media_id("bad_id")
            with self.assertRaises(ValueError):
                MediaItem(kind="image", mime="image/png")
            with self.assertRaises(ValueError):
                MediaItem(kind="image", data="AA==")
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
