"""Tests for grad.proxy (OpenAI + Anthropic local capturing proxy) and grad.cli proxy."""

from __future__ import annotations

import contextlib
import io
import json
import threading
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
from grad.trainers import Future, Sample, SampledPrompt, SampleResult, Snapshot, SnapshotInfo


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


if __name__ == "__main__":
    unittest.main()
