"""Tests for grad.proxy (OpenAI + Anthropic local capturing proxy) and grad.cli proxy."""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import json
import threading
import time
import unittest
from typing import Any
from unittest import mock

import httpx

import _fakes  # noqa: F401
from _fakes import Sent, json_reply, make_client
from test_trainers import FakeTrainerServer, TID, f32, i32, trainer_json

import grad
from grad import Datum, GradError, TrainerOpError, WaitTimeoutError
from grad import cli as grad_cli
from grad.proxy import SnapshotProxy
from grad.trainers import Future, Sample, SampleDelta, SampledPrompt, SampleResult, Snapshot, SnapshotInfo


class FakeProxySnapshot:
    """In-process stand-in for grad.Snapshot recording every sample() call."""

    def __init__(self, *, model: str = "qwen/qwen3-8b", seq: int = 7, reset_on_turn: int | None = None) -> None:
        self.seq = seq
        self.trainer = mock.Mock(id="trn_proxytest", model=model)
        self.label = f"trn_proxytest@0"
        self.calls: list[dict[str, Any]] = []
        self.replies: list[Any] = []
        self.reset_on_turn = reset_on_turn
        self.released = False
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        return {"label": self.label, "trainer_id": self.trainer.id, "snapshot_seq": self.seq, "step": 0}

    def release(self) -> None:
        self.released = True

    def sample(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        stop: Any = None,
        seed: int | None = None,
        request_key: str | None = None,
        deadline_s: int = 900,
    ) -> Any:
        with self._lock:
            call_idx = len(self.calls)
            self.calls.append(
                {
                    "prompts": prompts,
                    "max_tokens": max_tokens,
                    "num_samples": num_samples,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "stop": stop,
                    "seed": seed,
                }
            )
            scripted = self.replies.pop(0) if self.replies else None

        if isinstance(scripted, BaseException):
            raise scripted

        if scripted is not None:
            result = scripted
        else:
            is_cont = isinstance(prompts, dict) and "continue" in prompts
            if is_cont:
                prev_toks = list(prompts["continue"]["tokens"])
                if self.reset_on_turn == call_idx:
                    prompt_tokens = [900, 901, 902]
                    reset = True
                else:
                    prompt_tokens = prev_toks + [200, 201]
                    reset = False
            else:
                prompt_tokens = [100, 101, 102]
                reset = False
            samples = [
                Sample(
                    tokens=[10 + i, 11 + i, 999],
                    logprobs=[-0.2, -0.3, -0.1],
                    text=f"reply-{call_idx}-{i}",
                    finish_reason="stop",
                    message={"role": "assistant", "content": f"reply-{call_idx}-{i}"},
                    parsed=True,
                )
                for i in range(num_samples)
            ]
            result = SampleResult(results=[SampledPrompt(prompt_tokens=prompt_tokens, reset=reset, samples=samples)])

        fut: Any = mock.Mock()
        fut.op = {"usage": {"cost_usd": 0.002}}
        fut.result = mock.Mock(return_value=result)
        return fut


def _parse_openai_sse(body: str) -> list[Any]:
    events: list[Any] = []
    for block in body.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                raw = line[6:]
                events.append("[DONE]" if raw == "[DONE]" else json.loads(raw))
    return events


def _parse_anthropic_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        ev_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:]
            elif line.startswith("data: "):
                data_raw = line[6:]
        if ev_name and data_raw:
            events.append((ev_name, json.loads(data_raw)))
    return events


class ProxyOpenAITests(unittest.TestCase):
    def test_models_endpoint_and_urls(self) -> None:
        snap = FakeProxySnapshot(model="qwen/qwen3-8b", seq=5)
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            self.assertTrue(proxy.base_url.startswith("http://127.0.0.1:"))
            self.assertEqual(proxy.openai_url, f"{proxy.base_url}/v1")
            self.assertEqual(proxy.anthropic_url, proxy.base_url)
            self.assertIn("SnapshotProxy(", repr(proxy))
            resp = httpx.get(f"{proxy.openai_url}/models")
            self.assertEqual(resp.status_code, 200)
            ids = [m["id"] for m in resp.json()["data"]]
            self.assertEqual(ids, ["qwen/qwen3-8b", "snapshot:5"])

    def test_openai_non_streaming_multiturn_continue_and_datum(self) -> None:
        snap = FakeProxySnapshot()
        tool_reply = SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[100, 101, 102],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[10, 11, 12],
                            logprobs=[-0.4, -0.2, -0.1],
                            text="",
                            finish_reason="stop",
                            message={
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Let me calculate",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "calc", "arguments": '{"expr": "6*7"}'},
                                    }
                                ],
                            },
                            parsed=True,
                        )
                    ],
                )
            ]
        )
        final_reply = SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[100, 101, 102, 10, 11, 12, 200, 201],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[20, 21],
                            logprobs=[-0.3, -0.05],
                            text="42",
                            finish_reason="stop",
                            message={"role": "assistant", "content": "42"},
                            parsed=True,
                        )
                    ],
                )
            ]
        )
        snap.replies = [tool_reply, final_reply]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "description": "math",
                    "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}},
                },
            }
        ]
        with SnapshotProxy(snap, thinking="on", preserve_thinking=True) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "s1"},
                json={
                    "model": "qwen/qwen3-8b",
                    "messages": [{"role": "user", "content": "What is 6*7?"}],
                    "tools": tools,
                    "max_completion_tokens": 128,
                    "temperature": 0.9,
                    "top_p": 1.0,
                    "stop": "END",
                    "seed": 42,
                },
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertEqual(d1["object"], "chat.completion")
            self.assertEqual(d1["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(d1["choices"][0]["message"]["reasoning_content"], "Let me calculate")
            self.assertEqual(d1["usage"], {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6})
            # First turn is a normal prompt (not continue).
            self.assertIn("messages", snap.calls[0]["prompts"])
            self.assertEqual(snap.calls[0]["stop"], ["END"])
            self.assertEqual(snap.calls[0]["seed"], 42)
            self.assertEqual(snap.calls[0]["max_tokens"], 128)

            # Second turn extends Turn 0 (note client omits reasoning_content on echo — still matches!).
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "s1"},
                json={
                    "messages": [
                        {"role": "user", "content": "What is 6*7?"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "calc", "arguments": '{"expr":"6*7"}'},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
                    ],
                    "tools": tools,
                    "temperature": 0.9,
                    "top_p": 1.0,
                },
            )
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertEqual(d2["choices"][0]["message"]["content"], "42")
            self.assertEqual(d2["choices"][0]["finish_reason"], "stop")

            # Second turn MUST have sent a continue prompt with Turn 0's exact tokens.
            self.assertIn("continue", snap.calls[1]["prompts"])
            cont = snap.calls[1]["prompts"]["continue"]
            self.assertEqual(cont["tokens"], [100, 101, 102, 10, 11, 12])
            self.assertTrue(cont["preserve_thinking"])
            self.assertEqual(cont["thinking"], "on")

            trajs = proxy.trajectories("s1")
            self.assertEqual(len(trajs), 1)
            traj = trajs[0]
            self.assertEqual(traj.turns, 2)
            self.assertEqual(traj.finish_reason, "done")
            self.assertEqual(len(traj.segments), 1)
            seg = traj.segments[0]
            self.assertEqual(seg.tokens, [100, 101, 102, 10, 11, 12, 200, 201, 20, 21])
            self.assertEqual(seg.weights, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
            self.assertEqual(seg.turn_ids, [-1, -1, -1, 0, 0, 0, -1, -1, 1, 1])
            self.assertEqual(seg.sampling_logprobs, [0.0, 0.0, 0.0, -0.4, -0.2, -0.1, 0.0, 0.0, -0.3, -0.05])

            # Datum.from_trajectory + with_advantages work seamlessly!
            datums = Datum.from_trajectory(traj, advantage=1.5)
            self.assertEqual(len(datums), 1)
            self.assertEqual(datums[0].tokens, seg.tokens)
            self.assertEqual(datums[0].advantages[3], 1.5)
            self.assertEqual(datums[0].advantages[0], 0.0)

            # Build a second trajectory in another session and verify with_advantages -> Batch.
            r3 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Session-Id": "s2"},
                json={"messages": [{"role": "user", "content": "other"}], "temperature": 0.9, "top_p": 1.0},
            )
            self.assertEqual(r3.status_code, 200)
            t1 = proxy.trajectories("s1")[0]
            t2 = proxy.trajectories("s2")[0]
            t1.reward = 1.0
            t2.reward = 0.0
            batch = grad.with_advantages([[t1, t2]])
            self.assertEqual(len(batch), 2)
            self.assertAlmostEqual(batch.temperature, 0.9)

            # Reset one session, then all sessions.
            proxy.reset_trajectories("s1")
            self.assertEqual(proxy.trajectories("s1"), [])
            self.assertEqual(len(proxy.trajectories()), 1)
            proxy.reset_trajectories()
            self.assertEqual(proxy.trajectories(), [])

    def test_openai_streaming_sse_with_reasoning_tools_and_multiple_n(self) -> None:
        snap = FakeProxySnapshot()
        snap.replies = [
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[3, 4],
                                logprobs=[-0.1, -0.2],
                                text="hello",
                                finish_reason="stop",
                                message={
                                    "role": "assistant",
                                    "content": "hello",
                                    "reasoning_content": "thought",
                                    "tool_calls": [
                                        {
                                            "id": "tc_1",
                                            "type": "function",
                                            "function": {"name": "search", "arguments": '{"q": "grad"}'},
                                        }
                                    ],
                                },
                                parsed=True,
                            ),
                            Sample(
                                tokens=[5],
                                logprobs=[-0.3],
                                text="cut",
                                finish_reason="length",
                                message={"role": "assistant", "content": "cut"},
                                parsed=True,
                            ),
                        ],
                    )
                ]
            )
        ]
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            resp = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "n": 2, "stream": True},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers["content-type"])
            chunks = _parse_openai_sse(resp.text)
            self.assertEqual(chunks[-1], "[DONE]")
            json_chunks = [c for c in chunks if c != "[DONE]"]
            self.assertTrue(any(c["choices"][0]["delta"].get("reasoning_content") == "thought" for c in json_chunks))
            self.assertTrue(any(c["choices"][0]["delta"].get("content") == "hello" for c in json_chunks))
            self.assertTrue(any("tool_calls" in c["choices"][0]["delta"] for c in json_chunks))
            self.assertTrue(any(c["choices"][0]["finish_reason"] == "tool_calls" for c in json_chunks))
            self.assertTrue(any(c["choices"][0]["finish_reason"] == "length" for c in json_chunks))
            self.assertEqual(json_chunks[-1]["usage"], {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5})

    def test_reset_splits_token_segments_and_new_convo_archives_previous(self) -> None:
        snap = FakeProxySnapshot(reset_on_turn=1)
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "turn 0"}]},
            )
            self.assertEqual(r1.status_code, 200)
            a0 = r1.json()["choices"][0]["message"]
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "turn 0"}, a0, {"role": "user", "content": "turn 1"}]},
            )
            self.assertEqual(r2.status_code, 200)

            trajs = proxy.trajectories()
            self.assertEqual(len(trajs), 1)
            self.assertEqual(len(trajs[0].segments), 2)
            self.assertEqual(trajs[0].metrics["resets"], 1.0)
            datums = Datum.from_trajectory(trajs[0], advantage=0.5)
            self.assertEqual(len(datums), 2)
            self.assertEqual(datums[1].tokens[:3], [900, 901, 902])

            # Starting an unrelated conversation on the same default session archives the first trajectory.
            r3 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "brand new episode"}]},
            )
            self.assertEqual(r3.status_code, 200)
            self.assertIn("messages", snap.calls[2]["prompts"])
            all_trajs = proxy.trajectories()
            self.assertEqual(len(all_trajs), 2)
            self.assertEqual(all_trajs[0].turns, 2)
            self.assertEqual(all_trajs[1].turns, 1)


class ProxyAnthropicTests(unittest.TestCase):
    def test_anthropic_non_streaming_tool_roundtrip_continue(self) -> None:
        snap = FakeProxySnapshot()
        snap.replies = [
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[10, 11, 12],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[20, 21],
                                logprobs=[-0.5, -0.1],
                                text="checking",
                                finish_reason="stop",
                                message={
                                    "role": "assistant",
                                    "content": "checking",
                                    "reasoning_content": "need weather",
                                    "tool_calls": [
                                        {
                                            "id": "toolu_01",
                                            "type": "function",
                                            "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                                        }
                                    ],
                                },
                                parsed=True,
                            )
                        ],
                    )
                ]
            ),
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[10, 11, 12, 20, 21, 30, 31],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[40, 41],
                                logprobs=[-0.2, -0.05],
                                text="Sunny in NYCSTOP",
                                finish_reason="stop",
                                message={"role": "assistant", "content": "Sunny in NYCSTOP"},
                                parsed=True,
                            )
                        ],
                    )
                ]
            ),
        ]
        anthropic_tools = [
            {
                "name": "get_weather",
                "description": "Get city weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }
        ]
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"X-Grad-Session": "claude-1"},
                json={
                    "model": "qwen/qwen3-8b",
                    "system": [{"type": "text", "text": "Be concise."}],
                    "messages": [{"role": "user", "content": "Weather in NYC?"}],
                    "tools": anthropic_tools,
                    "max_tokens": 256,
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                },
            )
            self.assertEqual(r1.status_code, 200)
            m1 = r1.json()
            self.assertEqual(m1["type"], "message")
            self.assertEqual(m1["stop_reason"], "tool_use")
            self.assertEqual(m1["usage"], {"input_tokens": 3, "output_tokens": 2})
            self.assertEqual([b["type"] for b in m1["content"]], ["thinking", "text", "tool_use"])
            self.assertEqual(m1["content"][0]["thinking"], "need weather")
            self.assertEqual(m1["content"][2]["input"], {"city": "NYC"})
            # Verify prompt translation sent system + tools + thinking="on".
            p0 = snap.calls[0]["prompts"]
            self.assertEqual(p0["messages"][0], {"role": "system", "content": "Be concise."})
            self.assertEqual(p0["tools"][0]["function"]["name"], "get_weather")
            self.assertEqual(p0["thinking"], "on")

            # Turn 2: echo assistant blocks + send tool_result block.
            r2 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"X-Grad-Session": "claude-1"},
                json={
                    "model": "qwen/qwen3-8b",
                    "system": "Be concise.",
                    "messages": [
                        {"role": "user", "content": "Weather in NYC?"},
                        {"role": "assistant", "content": m1["content"]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "72F sunny"}]},
                            ],
                        },
                    ],
                    "tools": anthropic_tools,
                    "max_tokens": 256,
                    "stop_sequences": ["STOP"],
                    "thinking": {"type": "disabled"},
                },
            )
            self.assertEqual(r2.status_code, 200)
            m2 = r2.json()
            self.assertEqual(m2["stop_reason"], "stop_sequence")
            self.assertEqual(m2["stop_sequence"], "STOP")
            self.assertEqual(m2["content"], [{"type": "text", "text": "Sunny in NYCSTOP"}])

            # Turn 2 must have automatically used continue!
            self.assertIn("continue", snap.calls[1]["prompts"])
            self.assertEqual(snap.calls[1]["prompts"]["continue"]["tokens"], [10, 11, 12, 20, 21])
            self.assertEqual(snap.calls[1]["prompts"]["continue"]["thinking"], "off")
            trajs = proxy.trajectories("claude-1")
            self.assertEqual(len(trajs), 1)
            self.assertEqual(trajs[0].turns, 2)
            self.assertEqual(len(trajs[0].segments), 1)
            self.assertEqual(trajs[0].segments[0].tokens, [10, 11, 12, 20, 21, 30, 31, 40, 41])

    def test_anthropic_streaming_sse(self) -> None:
        snap = FakeProxySnapshot()
        snap.replies = [
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2, 3],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[4, 5],
                                logprobs=[-0.2, -0.1],
                                text="answer",
                                finish_reason="stop",
                                message={
                                    "role": "assistant",
                                    "content": "answer",
                                    "reasoning_content": "plan",
                                    "tool_calls": [
                                        {
                                            "id": "toolu_9",
                                            "type": "function",
                                            "function": {"name": "run", "arguments": '{"cmd": "ls"}'},
                                        }
                                    ],
                                },
                                parsed=True,
                            )
                        ],
                    )
                ]
            )
        ]
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            resp = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                json={
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "run ls"}]}],
                    "max_tokens": 64,
                    "stream": True,
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers["content-type"])
            events = _parse_anthropic_sse(resp.text)
            names = [n for n, _ in events]
            self.assertEqual(names[0], "message_start")
            self.assertEqual(names[-2], "message_delta")
            self.assertEqual(names[-1], "message_stop")
            deltas = [p["delta"] for n, p in events if n == "content_block_delta"]
            self.assertEqual([d["type"] for d in deltas], ["thinking_delta", "text_delta", "input_json_delta"])
            self.assertEqual(deltas[0]["thinking"], "plan")
            self.assertEqual(deltas[1]["text"], "answer")
            self.assertEqual(json.loads(deltas[2]["partial_json"]), {"cmd": "ls"})
            msg_delta = [p for n, p in events if n == "message_delta"][0]
            self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")
            self.assertEqual(msg_delta["usage"]["output_tokens"], 2)


class ProxyErrorsAndWiringTests(unittest.TestCase):
    def test_error_envelopes_body_limit_and_validation(self) -> None:
        snap = FakeProxySnapshot()
        with SnapshotProxy(snap, max_body_bytes=128) as proxy:  # type: ignore[arg-type]
            # 413 on oversized body (OpenAI + Anthropic envelopes)
            big = {"messages": [{"role": "user", "content": "x" * 500}]}
            r_oai = httpx.post(f"{proxy.openai_url}/chat/completions", json=big)
            self.assertEqual(r_oai.status_code, 413)
            self.assertEqual(r_oai.json()["error"]["type"], "request_too_large")

            r_ant = httpx.post(f"{proxy.anthropic_url}/v1/messages", json=big)
            self.assertEqual(r_ant.status_code, 413)
            self.assertEqual(r_ant.json()["type"], "error")
            self.assertEqual(r_ant.json()["error"]["type"], "request_too_large")

            # 400 invalid JSON & missing messages
            r_bad = httpx.post(f"{proxy.openai_url}/chat/completions", content=b"{not-json")
            self.assertEqual(r_bad.status_code, 400)
            r_empty = httpx.post(f"{proxy.anthropic_url}/v1/messages", json={"messages": []})
            self.assertEqual(r_empty.status_code, 400)
            self.assertEqual(r_empty.json()["type"], "error")

            # 404 unknown route
            self.assertEqual(httpx.get(f"{proxy.base_url}/nope").status_code, 404)
            self.assertEqual(httpx.post(f"{proxy.base_url}/nope", json={}).status_code, 404)

            # GradError mapping: TrainerOpError & WaitTimeoutError
            snap.replies = [
                TrainerOpError({"id": "op_1", "type": "sample", "error": {"code": "invalid_continuation", "message": "bad cont"}}),
                WaitTimeoutError("timed out", resource=None),
                GradError("boom", code="internal"),
            ]
            e1 = httpx.post(f"{proxy.anthropic_url}/v1/messages", json={"messages": [{"role": "user", "content": "a"}]})
            self.assertEqual(e1.status_code, 422)
            self.assertEqual(e1.json()["type"], "error")

            e2 = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "a"}]})
            self.assertEqual(e2.status_code, 504)

            e3 = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "a"}]})
            self.assertEqual(e3.status_code, 502)

        with self.assertRaises(ValueError):
            SnapshotProxy(snap, port=-1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SnapshotProxy(snap, default_max_tokens=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SnapshotProxy(snap, preserve_thinking="yes")  # type: ignore[arg-type]

    def test_concurrent_sessions_isolated(self) -> None:
        snap = FakeProxySnapshot()
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            errors: list[BaseException] = []

            def worker(idx: int) -> None:
                try:
                    sid = f"sess-{idx}"
                    r = httpx.post(
                        f"{proxy.openai_url}/chat/completions",
                        headers={"X-Grad-Session": sid},
                        json={"messages": [{"role": "user", "content": f"hello {idx}"}]},
                    )
                    assert r.status_code == 200
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errors, [])
            self.assertEqual(len(proxy.trajectories()), 6)

    def test_real_trainer_and_snapshot_proxy_and_cli(self) -> None:
        client, sender, clock = make_client()
        srv = FakeTrainerServer(clock)
        srv.results["sample"] = {
            "type": "sample",
            "results": [
                {
                    "prompt_tokens": i32([10, 11]),
                    "reset": False,
                    "samples": [
                        {
                            "tokens": i32([12, 13]),
                            "logprobs": f32([-0.25, -0.5]),
                            "text": "from-trainer",
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "from-trainer"},
                            "parsed": True,
                        }
                    ],
                }
            ],
        }
        srv.lane_result = lambda _op: srv.results["sample"]  # type: ignore[method-assign]
        sender.handler = srv
        trainer = client.trainers.create("test/tiny-qwen3", max_cost_usd=5)

        # Trainer.proxy() creates its own snapshot and releases it on exit.
        with trainer.proxy() as proxy:
            resp = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["choices"][0]["message"]["content"], "from-trainer")
            self.assertEqual(len(proxy.trajectories()), 1)
            owned_seq = proxy.snapshot.seq
        self.assertIn(owned_seq, srv.released)

        # Snapshot.proxy() does NOT release the caller's snapshot on exit.
        snap = trainer.snapshot()
        with snap.proxy() as proxy2:
            self.assertEqual(httpx.get(f"{proxy2.openai_url}/models").status_code, 200)
        self.assertNotIn(snap.seq, srv.released)
        snap.release()

        # CLI: `python -m grad.cli proxy --trainer TID --json` and `--snapshot SEQ`.
        out_buf = io.StringIO()
        with (
            mock.patch("grad.client.Grad", return_value=client),
            mock.patch.object(grad_cli, "_wait_forever", side_effect=KeyboardInterrupt),
            contextlib.redirect_stdout(out_buf),
        ):
            rc = grad_cli.main(["proxy", "--trainer", TID, "--json"])
        self.assertEqual(rc, 0)
        info = json.loads(out_buf.getvalue())
        self.assertEqual(info["trainer_id"], TID)
        self.assertTrue(info["openai_url"].endswith("/v1"))

        # CLI human output + explicit --snapshot.
        live_snap = trainer.snapshot()
        live_snap.step
        srv.results["list_snapshots"] = [{"seq": live_snap.seq, "step": 0, "status": "live"}]
        out_buf2 = io.StringIO()
        err_buf2 = io.StringIO()
        with (
            mock.patch("grad.client.Grad", return_value=client),
            mock.patch.object(
                trainer.__class__,
                "snapshots",
                return_value=[SnapshotInfo(seq=live_snap.seq, step=0, status="live")],
            ),
            mock.patch.object(grad_cli, "_wait_forever", return_value=None),
            contextlib.redirect_stdout(out_buf2),
            contextlib.redirect_stderr(err_buf2),
        ):
            rc2 = grad_cli.main(["proxy", "--trainer", TID, "--snapshot", str(live_snap.seq)])
        self.assertEqual(rc2, 0)
        self.assertIn("OPENAI_BASE_URL=", out_buf2.getvalue())
        self.assertIn("ANTHROPIC_BASE_URL=", out_buf2.getvalue())

        # CLI usage errors for proxy.
        err_buf3 = io.StringIO()
        with contextlib.redirect_stderr(err_buf3):
            rc3 = grad_cli.main(["proxy", "--trainer", TID, "--port", "70000", "--json"])
        self.assertEqual(rc3, 2)
        self.assertEqual(json.loads(err_buf3.getvalue())["error"]["code"], "usage_error")

        for bad_args in (
            ["proxy", "--trainer", TID, "--default-max-tokens", "0", "--json"],
            ["proxy", "--trainer", TID, "--snapshot", "0", "--json"],
            [],
        ):
            eb = io.StringIO()
            with contextlib.redirect_stderr(eb):
                self.assertEqual(grad_cli.main(bad_args), 2)

        # Missing snapshot seq -> usage error
        eb_miss = io.StringIO()
        with (
            mock.patch("grad.client.Grad", return_value=client),
            mock.patch.object(trainer.__class__, "snapshots", return_value=[]),
            contextlib.redirect_stderr(eb_miss),
        ):
            self.assertEqual(grad_cli.main(["proxy", "--trainer", TID, "--snapshot", "99", "--json"]), 2)

    def test_edge_cases_unparsed_content_parts_and_anthropic_variants(self) -> None:
        snap = FakeProxySnapshot(model="")
        snap.replies = [
            # Unparsed sample
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[3, 4],
                                logprobs=[-0.1, -0.2],
                                text="<bad_tool>{",
                                finish_reason="stop",
                                message={"role": "assistant", "content": ""},
                                parsed=False,
                            )
                        ],
                    )
                ]
            ),
            # Anthropic max_tokens + malformed JSON tool args
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[5],
                                logprobs=[-0.5],
                                text="",
                                finish_reason="length",
                                message={
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_bad",
                                            "type": "function",
                                            "function": {"name": "f", "arguments": "not-json"},
                                        }
                                    ],
                                },
                                parsed=True,
                            )
                        ],
                    )
                ]
            ),
            # GradAPIError mapping
            grad.BadRequestError(
                method="POST",
                url="/v1/trainers/t/snapshots/1/sample",
                status=400,
                code="bad_request",
                title="Bad Request",
                detail="bad",
                request_id=None,
                errors=[],
            ),
            # Divergent prompt_tokens without reset -> 502 GradError
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[999, 998],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[6],
                                logprobs=[-0.1],
                                text="ok",
                                finish_reason="stop",
                                message={"role": "assistant", "content": "ok"},
                                parsed=True,
                            )
                        ],
                    )
                ]
            ),
        ]
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            # Empty trainer.model falls back to snapshot:<seq>
            models = httpx.get(f"{proxy.openai_url}/models").json()["data"]
            self.assertEqual([m["id"] for m in models], ["snapshot:7"])

            # OpenAI content parts list + unparsed reply increments parse_failures
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "edge"},
                json={
                    "messages": [
                        {"role": "user", "name": "alice", "content": [{"type": "text", "text": "hi "}, "there"]},
                    ],
                    "thinking": False,
                    "preserve_thinking": False,
                },
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["choices"][0]["message"]["content"], "<bad_tool>{")
            self.assertEqual(proxy.trajectories("edge")[0].metrics["parse_failures"], 1.0)

            # Anthropic adaptive thinking + OpenAI-style tool + max_tokens + malformed tool args
            r2 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"X-Grad-Session": "edge-ant"},
                json={
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "go"}]},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "more"},
                    ],
                    "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}],
                    "thinking": {"type": "adaptive"},
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["stop_reason"], "max_tokens")
            self.assertEqual(r2.json()["content"][0]["input"], {"_raw": "not-json"})

            # GradAPIError -> 400
            r3 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "x"}]},
            )
            self.assertEqual(r3.status_code, 400)

            # Divergent prompt_tokens without reset on continuation -> 502
            r4 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "edge"},
                json={
                    "messages": [
                        {"role": "user", "name": "alice", "content": "hi there"},
                        {"role": "assistant", "content": "<bad_tool>{"},
                        {"role": "user", "content": "next"},
                    ]
                },
            )
            self.assertEqual(r4.status_code, 502)

            # Input validation errors (OpenAI + Anthropic)
            for path, payload in (
                ("/v1/chat/completions", {"messages": [{"content": "no role"}]}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": "bad"}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "temperature": 5.0}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 0}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "stop": 123}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "thinking": "bogus"}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "preserve_thinking": "no"}),
                ("/v1/messages", {"system": 123, "messages": [{"role": "user", "content": "x"}]}),
                ("/v1/messages", {"messages": [{"role": "system", "content": "x"}]}),
                ("/v1/messages", {"messages": [{"role": "user", "content": [{"type": "tool_result"}]}]}),
                ("/v1/messages", {"messages": [{"role": "assistant", "content": [{"type": "tool_use"}]}]}),
                ("/v1/messages", {"messages": [{"role": "user", "content": "x"}], "thinking": {"type": "bogus"}}),
                ("/v1/messages", {"messages": [{"role": "user", "content": "x"}], "tools": [{}]}),
            ):
                resp = httpx.post(f"{proxy.base_url}{path}", json=payload)
                self.assertEqual(resp.status_code, 400, f"{path} {payload} -> {resp.status_code}")

            # Non-object JSON body -> 400
            self.assertEqual(httpx.post(f"{proxy.openai_url}/chat/completions", content=b"[]").status_code, 400)
            # Idempotent close
            proxy.close()
            proxy.close()

    def test_http11_chunked_encoding_and_length_headers(self) -> None:
        import socket

        snap = FakeProxySnapshot()
        with SnapshotProxy(snap, max_body_bytes=200) as proxy:  # type: ignore[arg-type]
            host, port = proxy._bound_host, proxy._port

            def raw_request(payload_bytes: bytes) -> tuple[int, dict[str, Any]]:
                with socket.create_connection((host, port), timeout=2.0) as sock:
                    sock.sendall(payload_bytes)
                    chunks: list[bytes] = []
                    while True:
                        data = sock.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                raw = b"".join(chunks)
                head, _, body = raw.partition(b"\r\n\r\n")
                status = int(head.splitlines()[0].split()[1])
                return status, json.loads(body.decode("utf-8"))

            # Valid chunked request with chunk extension and trailer
            body_bytes = json.dumps({"messages": [{"role": "user", "content": "chunked"}]}).encode("utf-8")
            p1, p2 = body_bytes[:15], body_bytes[15:]
            chunked_req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Content-Type: application/json\r\n\r\n"
                f"{len(p1):x};ext=1\r\n"
            ).encode() + p1 + f"\r\n{len(p2):x}\r\n".encode() + p2 + b"\r\n0\r\nX-Trailer: ok\r\n\r\n"
            status, parsed = raw_request(chunked_req)
            self.assertEqual(status, 200)
            self.assertEqual(parsed["choices"][0]["message"]["content"], "reply-0-0")

            # Oversized chunked body -> 413
            big = json.dumps({"messages": [{"role": "user", "content": "x" * 300}]}).encode("utf-8")
            big_req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Transfer-Encoding: chunked\r\n\r\n"
                f"{len(big):x}\r\n"
            ).encode() + big + b"\r\n0\r\n\r\n"
            status, _ = raw_request(big_req)
            self.assertEqual(status, 413)

            # Malformed chunk size -> 400
            bad_chunk = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Transfer-Encoding: chunked\r\n\r\n"
                f"ZZZ\r\nhello\r\n0\r\n\r\n"
            ).encode()
            status, _ = raw_request(bad_chunk)
            self.assertEqual(status, 400)

            # Missing both Content-Length and Transfer-Encoding -> 411 without hanging!
            no_len = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Connection: keep-alive\r\n\r\n"
            ).encode()
            status, _ = raw_request(no_len)
            self.assertEqual(status, 411)

            # Conflicting Content-Length headers -> 400
            dup_len = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Length: 2\r\n"
                f"Content-Length: 4\r\n\r\n{{}}"
            ).encode()
            status, _ = raw_request(dup_len)
            self.assertEqual(status, 400)

    def test_n_gt_1_captures_all_trajectories_and_branch_continuation(self) -> None:
        snap = FakeProxySnapshot()
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "multi"},
                json={"messages": [{"role": "user", "content": "solve"}], "n": 3},
            )
            self.assertEqual(r1.status_code, 200)
            choices = r1.json()["choices"]
            self.assertEqual(len(choices), 3)

            trajs = proxy.trajectories("multi")
            self.assertEqual(len(trajs), 3)
            self.assertEqual([t.text for t in trajs], ["reply-0-0", "reply-0-1", "reply-0-2"])
            self.assertEqual([t.segments[0].tokens for t in trajs], [
                [100, 101, 102, 10, 11, 999],
                [100, 101, 102, 11, 12, 999],
                [100, 101, 102, 12, 13, 999],
            ])

            # Continuing from choice index 1 (not index 0!) should still use `continue`!
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "multi"},
                json={
                    "messages": [
                        {"role": "user", "content": "solve"},
                        {"role": "assistant", "content": "reply-0-1"},
                        {"role": "user", "content": "follow up"},
                    ]
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("continue", snap.calls[1]["prompts"])
            self.assertEqual(snap.calls[1]["prompts"]["continue"]["tokens"], [100, 101, 102, 11, 12, 999])

            trajs_after = proxy.trajectories("multi")
            self.assertEqual(len(trajs_after), 3)
            self.assertEqual(trajs_after[1].turns, 2)
            self.assertEqual(trajs_after[1].segments[0].tokens, [100, 101, 102, 11, 12, 999, 200, 201, 10, 11, 999])

    def test_anthropic_malformed_tool_args_preserve_continue_and_top_k_forwarding(self) -> None:
        snap = FakeProxySnapshot()
        snap.replies = [
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[5, 6],
                                logprobs=[-0.2, -0.3],
                                text="",
                                finish_reason="stop",
                                message={
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "toolu_bad",
                                            "type": "function",
                                            "function": {"name": "calc", "arguments": "{broken"},
                                        }
                                    ],
                                },
                                parsed=True,
                            )
                        ],
                    )
                ]
            ),
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2, 5, 6, 7],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[8],
                                logprobs=[-0.1],
                                text="recovered",
                                finish_reason="stop",
                                message={"role": "assistant", "content": "recovered"},
                                parsed=True,
                            )
                        ],
                    )
                ]
            ),
        ]
        tools = [{"name": "calc", "description": "calc", "input_schema": {"type": "object", "properties": {}}}]
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"X-Grad-Session": "ant-malformed"},
                json={
                    "messages": [{"role": "user", "content": "compute"}],
                    "tools": tools,
                    "top_k": 40,
                },
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(snap.calls[0]["top_k"], 40)
            tool_block = r1.json()["content"][0]
            self.assertEqual(tool_block["input"], {"_raw": "{broken"})

            # Echo the tool_use block with {"_raw": "{broken"} back on turn 2 -> must still continue!
            r2 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"X-Grad-Session": "ant-malformed"},
                json={
                    "messages": [
                        {"role": "user", "content": "compute"},
                        {"role": "assistant", "content": [tool_block]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_bad", "content": [{"type": "text", "text": "parse error"}]}]},
                    ],
                    "tools": tools,
                    "top_k": 50,
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("continue", snap.calls[1]["prompts"])
            self.assertEqual(snap.calls[1]["top_k"], 50)
            trajs = proxy.trajectories("ant-malformed")
            self.assertEqual(len(trajs), 1)
            self.assertEqual(trajs[0].turns, 2)
            self.assertEqual(trajs[0].sampling.get("top_k"), 40)

            # OpenAI top_k + non-bool stream validation
            r3 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "top_k": 25},
            )
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(snap.calls[2]["top_k"], 25)
            self.assertEqual(
                httpx.post(
                    f"{proxy.openai_url}/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": "false"},
                ).status_code,
                400,
            )
            self.assertEqual(
                httpx.post(
                    f"{proxy.openai_url}/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "top_k": 0},
                ).status_code,
                400,
            )

    def test_non_loopback_warning_and_nonblocking_trajectories_and_export(self) -> None:
        import warnings

        self.assertIs(grad.SnapshotProxy, SnapshotProxy)
        snap = FakeProxySnapshot()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with SnapshotProxy(snap, host="0.0.0.0") as proxy:  # type: ignore[arg-type]
                self.assertTrue(any("non-loopback" in str(w.message).lower() for w in caught))
                self.assertTrue(proxy.base_url.startswith("http://127.0.0.1:"))

        # trajectories() must not block while a slow sample is in flight on a session
        started = threading.Event()
        release = threading.Event()

        class SlowSnap(FakeProxySnapshot):
            def sample(self, *args: Any, **kwargs: Any) -> Any:
                fut = super().sample(*args, **kwargs)
                orig_result = fut.result

                def slow_result(*a: Any, **kw: Any) -> Any:
                    started.set()
                    release.wait(timeout=2.0)
                    return orig_result(*a, **kw)

                fut.result = slow_result
                return fut

        slow = SlowSnap()
        with SnapshotProxy(slow) as proxy:  # type: ignore[arg-type]
            done_resp: list[httpx.Response] = []
            t = threading.Thread(
                target=lambda: done_resp.append(
                    httpx.post(
                        f"{proxy.openai_url}/chat/completions",
                        headers={"X-Grad-Session": "slow"},
                        json={"messages": [{"role": "user", "content": "hi"}]},
                    )
                )
            )
            t.start()
            self.assertTrue(started.wait(timeout=2.0))
            t0 = __import__("time").monotonic()
            _ = proxy.trajectories("slow")
            elapsed = __import__("time").monotonic() - t0
            self.assertLess(elapsed, 0.5)
            release.set()
            t.join(timeout=2.0)
            self.assertEqual(done_resp[0].status_code, 200)

    def test_cli_proxy_sigterm_releases_owned_snapshot(self) -> None:
        import os
        import signal

        snap = FakeProxySnapshot(seq=11)
        fake_trainer = mock.Mock(id="trn_sig", model="qwen/qwen3-8b")
        fake_trainer.proxy.side_effect = lambda snapshot=None, **kw: SnapshotProxy(snap, own_snapshot=True, **kw)  # type: ignore[arg-type]
        fake_client = mock.Mock()
        fake_client.trainers.get.return_value = fake_trainer

        def send_sigterm() -> None:
            threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
            grad_cli._wait_forever()

        buf = io.StringIO()
        with mock.patch("grad.client.Grad", return_value=fake_client), contextlib.redirect_stdout(buf):
            rc = grad_cli.proxy_cmd(["--trainer", "trn_sig", "--json"], wait=send_sigterm)
        self.assertEqual(rc, 0)
        self.assertTrue(snap.released)

    def test_non_continuable_turn_and_invalid_continuation_fallback_to_fresh_segment(self) -> None:
        # 1) Turn 1 ends with finish_reason="length" -> turn 2 skips continue, starts a fresh segment, and records reset
        snap_len = FakeProxySnapshot()
        snap_len.replies.append(
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[100, 101, 102],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[10, 11],
                                logprobs=[-0.2, -0.3],
                                text="cut-short",
                                finish_reason="length",
                                message={"role": "assistant", "content": "cut-short"},
                                parsed=True,
                            )
                        ],
                    )
                ]
            )
        )
        with SnapshotProxy(snap_len) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "len-s"},
                json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
            )
            self.assertEqual(r1.status_code, 200)
            m1 = r1.json()["choices"][0]["message"]
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "len-s"},
                json={
                    "messages": [{"role": "user", "content": "hi"}, m1, {"role": "user", "content": "continue"}],
                    "max_tokens": 4,
                    "top_k": 25,
                },
            )
            self.assertEqual(r2.status_code, 200)
            trajs = proxy.trajectories("len-s")
            self.assertEqual(len(trajs), 1)
            self.assertEqual(trajs[0].turns, 2)
            self.assertEqual(len(trajs[0].segments), 2)
            self.assertEqual(trajs[0].metrics.get("resets"), 1.0)
            # Continuation turn top_k must propagate onto traj.sampling so with_advantages catches it
            self.assertEqual(trajs[0].sampling.get("top_k"), 25)
            # Turn 2 skipped continue because turn 1 ended with finish_reason="length"
            self.assertNotIn("continue", snap_len.calls[1]["prompts"])

        # 2) Turn 1 ends with finish_reason="stop" (e.g. custom stop string) and trainer rejects continue
        # with TrainerOpError(code="invalid_continuation") -> proxy falls back cleanly to fresh messages
        snap_ic = FakeProxySnapshot()
        orig_ic = snap_ic.sample

        def sample_reject_continue(prompts: Any, **kwargs: Any) -> Any:
            if isinstance(prompts, dict) and "continue" in prompts:
                bad_fut = mock.Mock()
                bad_fut.result.side_effect = TrainerOpError(
                    {"type": "sample", "trainer_id": "trn_proxytest", "error": {"code": "invalid_continuation", "message": "not end-of-turn"}}
                )
                return bad_fut
            return orig_ic(prompts, **kwargs)

        snap_ic.sample = sample_reject_continue  # type: ignore[method-assign]
        with SnapshotProxy(snap_ic) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "ic-s"},
                json={"messages": [{"role": "user", "content": "hi"}], "stop": ["END"]},
            )
            self.assertEqual(r1.status_code, 200)
            m1 = r1.json()["choices"][0]["message"]
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Grad-Session": "ic-s"},
                json={"messages": [{"role": "user", "content": "hi"}, m1, {"role": "user", "content": "next"}]},
            )
            self.assertEqual(r2.status_code, 200)
            trajs = proxy.trajectories("ic-s")
            self.assertEqual(len(trajs), 1)
            self.assertEqual(trajs[0].turns, 2)
            self.assertEqual(len(trajs[0].segments), 2)
            self.assertEqual(trajs[0].metrics.get("resets"), 1.0)


class ProxySecurityHardeningTests(unittest.TestCase):
    def test_dns_rebinding_host_header_rejected_on_loopback(self) -> None:
        snap = FakeProxySnapshot()
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            # Allowed loopback Host headers
            for valid_host in (f"127.0.0.1:{proxy._port}", f"localhost:{proxy._port}", "LOCALHOST", "127.0.0.1", "localhost", "[::1]:8080"):
                r_ok = httpx.get(f"{proxy.base_url}/v1/models", headers={"Host": valid_host})
                self.assertEqual(r_ok.status_code, 200, f"expected 200 for Host={valid_host!r}")

            # Rejected attacker / malformed Host headers (DNS rebinding)
            for bad_host in ("evil.com", f"evil.com:{proxy._port}", "127.0.0.1.evil.com", "user@localhost", "localhost/bad", "localhost?", "127.0.0.1#"):
                r_get = httpx.get(f"{proxy.base_url}/v1/models", headers={"Host": bad_host})
                self.assertEqual(r_get.status_code, 403, f"expected 403 GET for Host={bad_host!r}")
                r_post = httpx.post(
                    f"{proxy.openai_url}/chat/completions",
                    headers={"Host": bad_host},
                    json={"messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_post.status_code, 403, f"expected 403 POST for Host={bad_host!r}")
                r_ant = httpx.post(
                    f"{proxy.anthropic_url}/v1/messages",
                    headers={"Host": bad_host},
                    json={"messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_ant.status_code, 403)
                self.assertEqual(r_ant.json()["type"], "error")

            # Missing or duplicate Host headers -> 403
            import socket as _sock

            for raw_req in (
                b"GET /v1/models HTTP/1.1\r\nConnection: close\r\n\r\n",
                b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nHost: evil.com\r\nConnection: close\r\n\r\n",
            ):
                with _sock.create_connection(("127.0.0.1", proxy._port), timeout=2.0) as s:
                    s.sendall(raw_req)
                    raw_resp = s.recv(4096)
                self.assertTrue(raw_resp.startswith(b"HTTP/1.1 403 "), raw_resp[:80])
            self.assertEqual(len(snap.calls), 0)

    def test_auth_token_enforced_and_never_leaked(self) -> None:
        snap = FakeProxySnapshot()
        token = "proxy_secret_tok_987654"
        with SnapshotProxy(snap, auth_token=token) as proxy:  # type: ignore[arg-type]
            self.assertNotIn(token, repr(proxy))
            # Missing / wrong token -> 401
            self.assertEqual(httpx.get(f"{proxy.base_url}/v1/models").status_code, 401)
            self.assertEqual(httpx.get(f"{proxy.base_url}/v1/models", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            r_ant_unauth = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"x-api-key": "wrong"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r_ant_unauth.status_code, 401)
            self.assertEqual(r_ant_unauth.json()["type"], "error")

            # Bearer token accepted
            r_ok1 = httpx.get(f"{proxy.base_url}/v1/models", headers={"Authorization": f"Bearer {token}"})
            self.assertEqual(r_ok1.status_code, 200)
            # x-api-key accepted
            r_ok2 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                headers={"x-api-key": token},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r_ok2.status_code, 200)

        with self.assertRaises(ValueError):
            SnapshotProxy(snap, auth_token="   ")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SnapshotProxy(snap, max_concurrency=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SnapshotProxy(snap, request_timeout_s=0)  # type: ignore[arg-type]

        # Non-loopback bind with auth_token does NOT emit unauthenticated warning
        import warnings as _warnings

        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            with SnapshotProxy(snap, host="0.0.0.0", auth_token=token) as p_all:  # type: ignore[arg-type]
                self.assertEqual(httpx.get(f"{p_all.base_url}/v1/models", headers={"Authorization": f"Bearer {token}"}).status_code, 200)
        self.assertEqual([w for w in caught if "non-loopback" in str(w.message)], [])

    def test_bounded_concurrency_rejects_overflow_with_503(self) -> None:
        gate = threading.Event()
        entered = threading.Event()
        snap = FakeProxySnapshot()
        orig_sample = snap.sample

        def blocking_sample(prompts: Any, **kwargs: Any) -> Any:
            entered.set()
            gate.wait(timeout=5.0)
            return orig_sample(prompts, **kwargs)

        snap.sample = blocking_sample  # type: ignore[method-assign]
        with SnapshotProxy(snap, max_concurrency=1) as proxy:  # type: ignore[arg-type]
            first_status: list[int] = []

            def run_first() -> None:
                r = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "slow"}]})
                first_status.append(r.status_code)

            t = threading.Thread(target=run_first)
            t.start()
            self.assertTrue(entered.wait(timeout=3.0))
            try:
                r_over = httpx.get(f"{proxy.base_url}/v1/models", timeout=3.0)
                self.assertEqual(r_over.status_code, 503)
                self.assertEqual(r_over.json()["error"]["code"], "overloaded")
            finally:
                gate.set()
                t.join(timeout=5.0)
            self.assertEqual(first_status, [200])
            # Slot released cleanly after first request finishes
            self.assertEqual(httpx.get(f"{proxy.base_url}/v1/models").status_code, 200)

    def test_slowloris_timeout_and_error_sanitization(self) -> None:
        import socket as _socket

        snap = FakeProxySnapshot()
        orig_sample = snap.sample

        def exploding_sample(prompts: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom at /etc/secret/path with grad_live_secret_12345678")

        snap.sample = exploding_sample  # type: ignore[method-assign]
        with SnapshotProxy(snap, request_timeout_s=0.15) as proxy:  # type: ignore[arg-type]
            # 1) Internal exception details & paths/tokens are NOT echoed to clients
            r_err = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(r_err.status_code, 500)
            msg = r_err.json()["error"]["message"]
            self.assertEqual(msg, "Internal proxy error.")
            self.assertNotIn("/etc/secret/path", msg)
            self.assertNotIn("grad_live_secret", msg)

            # 2) GradError containing a bearer token redacts the token
            snap.sample = orig_sample  # type: ignore[method-assign]
            snap.replies = [GradError("upstream failed with Bearer top_secret_xyz and grad_live_abcdef1234")]
            r_g = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(r_g.status_code, 502)
            gmsg = r_g.json()["error"]["message"]
            self.assertNotIn("top_secret_xyz", gmsg)
            self.assertNotIn("grad_live_abcdef1234", gmsg)
            self.assertIn("[REDACTED]", gmsg)

            # 3) Slowloris client that stalls mid-headers is disconnected by socket timeout
            with _socket.create_connection(("127.0.0.1", proxy._port), timeout=2.0) as s:
                s.settimeout(2.0)
                s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n")
                data = s.recv(1024)
                self.assertEqual(data, b"")

    def test_cli_proxy_auth_token_flag_and_env(self) -> None:
        snap = FakeProxySnapshot()
        fake_trainer = mock.Mock(id="trn_auth", model="qwen/qwen3-8b")
        captured: dict[str, Any] = {}

        def fake_proxy(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return SnapshotProxy(snap, **{k: v for k, v in kwargs.items() if k != "snapshot"})  # type: ignore[arg-type]

        fake_trainer.proxy.side_effect = fake_proxy
        fake_client = mock.Mock()
        fake_client.trainers.get.return_value = fake_trainer

        out_buf = io.StringIO()
        with mock.patch("grad.client.Grad", return_value=fake_client), mock.patch.dict("os.environ", {"GRAD_PROXY_TOKEN": "env_tok_123"}):
            with contextlib.redirect_stdout(out_buf):
                rc = grad_cli.proxy_cmd(["--trainer", "trn_auth", "--json"], wait=lambda: None)
        self.assertEqual(rc, 0)
        self.assertEqual(captured["auth_token"], "env_tok_123")
        self.assertNotIn("env_tok_123", out_buf.getvalue())

        with self.assertRaises(grad_cli.UsageError):
            grad_cli.proxy_cmd(["--trainer", "trn_auth", "--auth-token", "   "], wait=lambda: None)


class _ImmediateFuture:
    def __init__(self, value: Any, *, cost_usd: float = 0.0) -> None:
        self._value = value
        self.seq: int | None = 1
        self.op: dict[str, Any] = {"id": "op_stream", "status": "done", "usage": {"cost_usd": cost_usd}}
        self._done = True
        self._error = None

    def result(self, timeout: float | None = None) -> Any:
        return self._value


class _LiveStreamFixture:
    """Fake SampleStream yielding split text chunks before returning a final SampleResult."""

    def __init__(self, chunks: list[str], result: SampleResult, *, delay_s: float = 0.0, cost_usd: float = 0.01) -> None:
        self._chunks = chunks
        self._result = result
        self._delay_s = delay_s
        self.future = _ImmediateFuture(result, cost_usd=cost_usd)

    def __enter__(self) -> _LiveStreamFixture:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def __iter__(self) -> Any:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        for seq, chunk in enumerate(self._chunks, start=1):
            yield SampleDelta(index=0, text=chunk, tokens=[10 + seq], logprobs=[-0.1], done=False, seq=seq)

    def result(self, timeout: float | None = None) -> SampleResult:
        return self._result


class _FakeStreamingSnapshot(FakeProxySnapshot):
    """Mock Snapshot implementing ``sample_stream`` so the live SSE path is exercised end-to-end."""

    def __init__(
        self,
        stream_replies: list[tuple[list[str], SampleResult]],
        *,
        delay_s: float = 0.0,
        template_revision: str | None = None,
    ) -> None:
        super().__init__()
        self._stream_replies = list(stream_replies)
        self._delay_s = delay_s
        self.trainer.template_revision = template_revision

    def sample_stream(self, prompts: Any, **kwargs: Any) -> _LiveStreamFixture:
        self.calls.append({"prompts": copy.deepcopy(prompts), **kwargs})
        chunks, res = self._stream_replies.pop(0)
        return _LiveStreamFixture(chunks, res, delay_s=self._delay_s)


class ProxyLiveStreamingAndLRUTests(unittest.TestCase):
    def test_openai_live_stream_parses_split_think_and_tool_call_and_keeps_turn2_continue(self) -> None:
        # Chunks intentionally split right across <think>, </think>, <tool_call>, </tool_call> boundaries!
        turn1_chunks = [
            "<thi",
            "nk>\nCheck ",
            "weather\n</th",
            "ink>\n\nLet me check.\n<too",
            'l_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_',
            "call>",
        ]
        turn1_res = SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[1, 2, 3, 4],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[10, 11, 12],
                            logprobs=[-0.2, -0.1, -0.3],
                            text="".join(turn1_chunks),
                            finish_reason="stop",
                            message={
                                "role": "assistant",
                                "content": "Let me check.",
                                "reasoning_content": "Check weather",
                                "tool_calls": [
                                    {
                                        "id": "call_backend_custom",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                                    }
                                ],
                            },
                            parsed=True,
                        )
                    ],
                )
            ]
        )
        turn2_chunks = ["<think>\nDone\n</think>\n\nIt is sunny in NYC!"]
        turn2_res = SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[1, 2, 3, 4, 10, 11, 12, 20, 21],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[30, 31],
                            logprobs=[-0.1, -0.2],
                            text="".join(turn2_chunks),
                            finish_reason="stop",
                            message={"role": "assistant", "content": "It is sunny in NYC!", "reasoning_content": "Done"},
                            parsed=True,
                        )
                    ],
                )
            ]
        )
        snap = _FakeStreamingSnapshot([(turn1_chunks, turn1_res), (turn2_chunks, turn2_res)])
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            # Turn 1 (stream=True)
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"messages": [{"role": "user", "content": "Weather in NYC?"}], "tools": tools, "stream": True},
            )
            self.assertEqual(r1.status_code, 200)
            chunks1 = [c for c in _parse_openai_sse(r1.text) if isinstance(c, dict)]
            reasoning_text = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks1 if c.get("choices"))
            content_text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks1 if c.get("choices"))
            emitted_tcs = [
                tc
                for c in chunks1
                if c.get("choices")
                for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
            ]
            self.assertEqual(reasoning_text, "Check weather")
            self.assertEqual(content_text, "Let me check.")
            self.assertNotIn("<think>", content_text)
            self.assertNotIn("<tool_call>", content_text)
            # Exactly ONE tool call (NEVER duplicated at end of stream!)
            self.assertEqual(len(emitted_tcs), 1)
            self.assertEqual(emitted_tcs[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(emitted_tcs[0]["function"]["arguments"]), {"city": "NYC"})
            streamed_tc_id = emitted_tcs[0]["id"]

            # Turn 2 echoes streamed assistant message & tool_call id -> MUST use `continue` (zero reset!)
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={
                    "messages": [
                        {"role": "user", "content": "Weather in NYC?"},
                        {
                            "role": "assistant",
                            "content": content_text,
                            "tool_calls": [
                                {"id": streamed_tc_id, "type": "function", "function": emitted_tcs[0]["function"]}
                            ],
                        },
                        {"role": "tool", "tool_call_id": streamed_tc_id, "content": '{"temp_f": 72}'},
                    ],
                    "tools": tools,
                    "stream": True,
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("continue", snap.calls[1]["prompts"])
            trajs = proxy.trajectories()
            self.assertEqual(len(trajs), 1)
            self.assertEqual(trajs[0].turns, 2)
            self.assertEqual(len(trajs[0].segments), 1)

    def test_anthropic_live_stream_blocks_signature_input_tokens_is_error_image_and_turn2_continue(self) -> None:
        turn1_chunks = [
            "<think>\nPlan ",
            "tool\n</think>\n\nChecking.\n<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>",
        ]
        turn1_res = SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[1, 2, 3, 4, 5],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[10, 11],
                            logprobs=[-0.2, -0.1],
                            text="".join(turn1_chunks),
                            finish_reason="stop",
                            message={
                                "role": "assistant",
                                "content": "Checking.",
                                "reasoning_content": "Plan tool",
                                "tool_calls": [
                                    {"id": "call_0", "type": "function", "function": {"name": "run", "arguments": '{"cmd": "ls"}'}}
                                ],
                            },
                            parsed=True,
                        )
                    ],
                )
            ]
        )
        turn2_chunks = ["All done."]
        turn2_res = SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[1, 2, 3, 4, 5, 10, 11, 20],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[30],
                            logprobs=[-0.1],
                            text="All done.",
                            finish_reason="stop",
                            message={"role": "assistant", "content": "All done."},
                            parsed=True,
                        )
                    ],
                )
            ]
        )
        snap = _FakeStreamingSnapshot([(turn1_chunks, turn1_res), (turn2_chunks, turn2_res)])
        img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        user_turn1 = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this image and run ls."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
            ],
        }
        with SnapshotProxy(snap) as proxy:  # type: ignore[arg-type]
            r1 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                json={"messages": [user_turn1], "max_tokens": 64, "stream": True},
            )
            self.assertEqual(r1.status_code, 200)
            events1 = _parse_anthropic_sse(r1.text)
            msg_start = next(p for n, p in events1 if n == "message_start")
            # input_tokens MUST NOT be hardcoded 0!
            self.assertGreater(msg_start["message"]["usage"]["input_tokens"], 0)
            starts = [p["content_block"] for n, p in events1 if n == "content_block_start"]
            self.assertEqual([b["type"] for b in starts], ["thinking", "text", "tool_use"])
            self.assertTrue(starts[0].get("signature"))
            self.assertEqual(starts[2]["name"], "run")
            # No raw markup in text_delta
            text_out = "".join(p["delta"]["text"] for n, p in events1 if n == "content_block_delta" and p["delta"]["type"] == "text_delta")
            self.assertEqual(text_out, "Checking.")
            self.assertNotIn("<think>", text_out)
            self.assertNotIn("<tool_call>", text_out)
            msg_delta = next(p for n, p in events1 if n == "message_delta")
            self.assertEqual(msg_delta["usage"]["input_tokens"], 5)
            self.assertEqual(msg_delta["usage"]["output_tokens"], 2)

            # Verify Anthropic user image block was translated into OpenAI image_url part
            sent_u = snap.calls[0]["prompts"]["messages"][0]
            self.assertIsInstance(sent_u["content"], list)
            self.assertEqual(sent_u["content"][1]["type"], "image_url")
            self.assertTrue(sent_u["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

            # Turn 2 with tool_result.is_error=True -> preserves is_error + continues cleanly
            r2 = httpx.post(
                f"{proxy.anthropic_url}/v1/messages",
                json={
                    "messages": [
                        user_turn1,
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "Plan tool", "signature": starts[0]["signature"]},
                                {"type": "text", "text": "Checking."},
                                {"type": "tool_use", "id": starts[2]["id"], "name": "run", "input": {"cmd": "ls"}},
                            ],
                        },
                        {
                            "role": "user",
                            "content": [{"type": "tool_result", "tool_use_id": starts[2]["id"], "content": "permission denied", "is_error": True}],
                        },
                    ],
                    "max_tokens": 64,
                    "stream": True,
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("continue", snap.calls[1]["prompts"])
            tool_msg = snap.calls[1]["prompts"]["continue"]["messages"][-1]
            self.assertEqual(tool_msg["role"], "tool")
            self.assertTrue(tool_msg["is_error"])
            self.assertIn("[error] permission denied", tool_msg["content"])

    def test_lru_heads_preserve_main_conversation_across_interleaved_side_calls(self) -> None:
        snap = FakeProxySnapshot()
        snap.replies = [
            SampleResult(results=[SampledPrompt(prompt_tokens=[1, 2], samples=[Sample(tokens=[10, 11], logprobs=[-0.1, -0.1], text="main-1", finish_reason="stop", message={"role": "assistant", "content": "main-1"}, parsed=True)])]),
            SampleResult(results=[SampledPrompt(prompt_tokens=[50, 51], samples=[Sample(tokens=[60], logprobs=[-0.1], text="Title: Chat", finish_reason="stop", message={"role": "assistant", "content": "Title: Chat"}, parsed=True)])]),
            SampleResult(results=[SampledPrompt(prompt_tokens=[1, 2, 10, 11, 20], samples=[Sample(tokens=[30], logprobs=[-0.1], text="main-2", finish_reason="stop", message={"role": "assistant", "content": "main-2"}, parsed=True)])]),
        ]
        with SnapshotProxy(snap, max_session_heads=4) as proxy:  # type: ignore[arg-type]
            # Main conversation turn 1
            httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "hello main"}]})
            # Unrelated side-call (e.g. title generation) in the SAME session!
            httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "summarize title"}]})
            # Main conversation turn 2 MUST still match its preserved head and send `continue`!
            httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={
                    "messages": [
                        {"role": "user", "content": "hello main"},
                        {"role": "assistant", "content": "main-1"},
                        {"role": "user", "content": "follow up"},
                    ]
                },
            )
            self.assertIn("continue", snap.calls[2]["prompts"])
            trajs = proxy.trajectories()
            self.assertEqual(len(trajs), 2)
            main_traj = next(t for t in trajs if t.turns == 2)
            self.assertEqual(len(main_traj.segments), 1)

    def test_sse_keepalive_ping_env_token_and_proxy_arg_forwarding(self) -> None:
        # 1. SSE `: ping` keepalive emitted during slow prefill
        slow_res = SampleResult(
            results=[SampledPrompt(prompt_tokens=[1, 2], samples=[Sample(tokens=[10], logprobs=[-0.1], text="hi", finish_reason="stop", message={"role": "assistant", "content": "hi"}, parsed=True)])]
        )
        snap = _FakeStreamingSnapshot([(["hi"], slow_res)], delay_s=0.14)
        with SnapshotProxy(snap, sse_keepalive_s=0.04) as proxy:  # type: ignore[arg-type]
            r = httpx.post(f"{proxy.openai_url}/chat/completions", json={"messages": [{"role": "user", "content": "slow"}], "stream": True})
            self.assertEqual(r.status_code, 200)
            self.assertIn(": ping\n\n", r.text)
            chunks = [c for c in _parse_openai_sse(r.text) if isinstance(c, dict)]
            self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices")), "hi")

        # 2. GRAD_PROXY_TOKEN read automatically in SnapshotProxy.__init__
        snap2 = FakeProxySnapshot()
        with mock.patch.dict("os.environ", {"GRAD_PROXY_TOKEN": "secret-env-tok"}):
            with SnapshotProxy(snap2) as proxy2:  # type: ignore[arg-type]
                unauth = httpx.get(f"{proxy2.openai_url}/models")
                self.assertEqual(unauth.status_code, 401)
                auth = httpx.get(f"{proxy2.openai_url}/models", headers={"Authorization": "Bearer secret-env-tok"})
                self.assertEqual(auth.status_code, 200)

        # 3. .proxy() forwards max_body_bytes, max_concurrency, request_timeout_s on Snapshot, Trainer, SamplingClient
        from grad.trainers import SamplingClient, Snapshot, Trainer

        tr = Trainer(id="trn_fwd", model="qwen/qwen3-8b")
        info_fut: Any = _ImmediateFuture(mock.Mock(seq=1, step=0))
        info_fut.seq = 1
        real_snap = Snapshot(tr, info_fut)
        with real_snap.proxy(max_body_bytes=2048, max_concurrency=4, request_timeout_s=5.0) as p_snap:
            self.assertEqual(p_snap._max_body_bytes, 2048)
            self.assertEqual(p_snap._max_concurrency, 4)
            self.assertEqual(p_snap._request_timeout_s, 5.0)
        with tr.proxy(snapshot=real_snap, max_body_bytes=4096, max_concurrency=8, request_timeout_s=7.0) as p_tr:
            self.assertEqual(p_tr._max_body_bytes, 4096)
            self.assertEqual(p_tr._max_concurrency, 8)
            self.assertEqual(p_tr._request_timeout_s, 7.0)
        sc = SamplingClient(tr)
        with sc.proxy(snapshot=real_snap, max_body_bytes=8192, max_concurrency=12, request_timeout_s=9.0) as p_sc:
            self.assertEqual(p_sc._max_body_bytes, 8192)
            self.assertEqual(p_sc._max_concurrency, 12)
            self.assertEqual(p_sc._request_timeout_s, 9.0)


if __name__ == "__main__":
    unittest.main()
