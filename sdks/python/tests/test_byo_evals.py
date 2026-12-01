"""Tests for grad.rollouts (RolloutProxy, RolloutSession, run_byo_eval, adapters, converters) and grad.gepa."""

from __future__ import annotations

import http.server
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

import _fakes  # noqa: F401
from test_trainer_endpoint import FakeEndpointSnapshot

import grad
from grad import (
    ByoEvalReport,
    GepaResult,
    PreferencePair,
    RolloutProxy,
    RolloutSession,
    Trajectory,
    from_braintrust_score,
    from_langsmith_feedback,
    optimize_prompt,
    run_byo_eval,
    start_rollout,
    to_dpo_pairs,
    to_grpo_groups,
    to_sft_records,
    trajectory_to_record,
)
from grad.rollouts import _redact_secrets


class _MockUpstreamServer:
    """In-process mock upstream speaking OpenAI Chat, OpenAI Responses, and Anthropic Messages (JSON + SSE)."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8")) if raw else {}
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.received.append({"path": self.path, "headers": headers_lower, "body": body})

                if body.get("force_error"):
                    err = json.dumps({"error": {"message": f"bad key {headers_lower.get('authorization', '')}"}}).encode()
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err)
                    return

                model = str(body.get("model") or "mock-model")
                stream = bool(body.get("stream", False))

                if self.path.endswith("/messages"):
                    sys_prompt = str(body.get("system") or "")
                    text = f"anth:{sys_prompt}|ok"
                    if stream:
                        events = [
                            (
                                "message_start",
                                {
                                    "type": "message_start",
                                    "message": {
                                        "id": "msg_1",
                                        "type": "message",
                                        "role": "assistant",
                                        "model": model,
                                        "content": [],
                                        "usage": {"input_tokens": 11, "output_tokens": 0},
                                    },
                                },
                            ),
                            (
                                "content_block_start",
                                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                            ),
                            (
                                "content_block_delta",
                                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "plan"}},
                            ),
                            (
                                "content_block_start",
                                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                            ),
                            (
                                "content_block_delta",
                                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}},
                            ),
                            (
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": 2,
                                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                                },
                            ),
                            (
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": 2,
                                    "delta": {"type": "input_json_delta", "partial_json": '{"q": "hi"}'},
                                },
                            ),
                            (
                                "message_delta",
                                {
                                    "type": "message_delta",
                                    "delta": {"stop_reason": "tool_use"},
                                    "usage": {"output_tokens": 7},
                                },
                            ),
                            ("message_stop", {"type": "message_stop"}),
                        ]
                        self._send_sse(events)
                        return
                    payload = {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [
                            {"type": "thinking", "thinking": "reason"},
                            {"type": "text", "text": text},
                            {"type": "tool_use", "id": "toolu_9", "name": "calc", "input": {"x": 2}},
                        ],
                        "stop_reason": "tool_use",
                        "usage": {"input_tokens": 12, "output_tokens": 8},
                    }
                    self._send_json(payload)
                    return

                if self.path.endswith("/responses"):
                    inst = str(body.get("instructions") or "")
                    text = f"resp:{inst}|done"
                    if stream:
                        events = [
                            (None, {"type": "response.output_text.delta", "delta": "resp:"}),
                            (None, {"type": "response.output_text.delta", "delta": f"{inst}|done"}),
                            (
                                None,
                                {
                                    "type": "response.completed",
                                    "response": {
                                        "id": "resp_1",
                                        "model": model,
                                        "status": "completed",
                                        "output_text": text,
                                        "output": [
                                            {"type": "function_call", "call_id": "call_r1", "name": "ping", "arguments": "{}"}
                                        ],
                                        "usage": {"input_tokens": 15, "output_tokens": 9},
                                    },
                                },
                            ),
                        ]
                        self._send_sse(events)
                        return
                    payload = {
                        "id": "resp_1",
                        "model": model,
                        "status": "completed",
                        "output_text": text,
                        "output": [
                            {"type": "message", "content": [{"type": "output_text", "text": text}]},
                            {"type": "function_call", "call_id": "call_r2", "name": "ping", "arguments": '{"a":1}'},
                        ],
                        "usage": {"input_tokens": 14, "output_tokens": 6},
                    }
                    self._send_json(payload)
                    return

                # Default: OpenAI /v1/chat/completions
                msgs = body.get("messages") or []
                sys_content = ""
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                        sys_content = str(m.get("content") or "")
                        break
                last_user = ""
                for m in reversed(msgs):
                    if isinstance(m, dict) and m.get("role") == "user":
                        last_user = str(m.get("content") or "")
                        break

                # Reflector helper for GEPA HTTP reflector test
                if "reflective prompt optimizer" in sys_content.lower():
                    reply = "Always return JSON with key answer=42."
                else:
                    reply = f"sys={sys_content}|user={last_user}|model={model}"

                if stream:
                    chunks = [
                        (
                            None,
                            {
                                "id": "chatcmpl-1",
                                "object": "chat.completion.chunk",
                                "model": model,
                                "choices": [
                                    {"index": 0, "delta": {"role": "assistant", "reasoning_content": "step1", "content": reply[:6]}, "finish_reason": None}
                                ],
                            },
                        ),
                        (
                            None,
                            {
                                "id": "chatcmpl-1",
                                "object": "chat.completion.chunk",
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "content": reply[6:],
                                            "tool_calls": [
                                                {"index": 0, "id": "call_s1", "type": "function", "function": {"name": "search", "arguments": '{"q":'}},
                                            ],
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            },
                        ),
                        (
                            None,
                            {
                                "id": "chatcmpl-1",
                                "object": "chat.completion.chunk",
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {"index": 0, "function": {"arguments": '"grad"}'}},
                                            ],
                                        },
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                            },
                        ),
                    ]
                    self._send_sse(chunks, done=True)
                    return

                payload = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": reply,
                                "reasoning_content": "thought",
                                "tool_calls": [
                                    {"id": "call_1", "type": "function", "function": {"name": "echo", "arguments": '{"k":"v"}'}}
                                ],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                self._send_json(payload)

            def _send_json(self, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _send_sse(self, events: list[tuple[str | None, dict[str, Any]]], *, done: bool = False) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for ev_name, payload in events:
                    if ev_name:
                        self.wfile.write(f"event: {ev_name}\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                if done:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


class RolloutProxyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.openai_up = _MockUpstreamServer()
        self.anth_up = _MockUpstreamServer()
        self.grad_up = _MockUpstreamServer()
        self.custom_up = _MockUpstreamServer()

    def tearDown(self) -> None:
        self.openai_up.close()
        self.anth_up.close()
        self.grad_up.close()
        self.custom_up.close()

    def test_openai_anthropic_responses_streaming_and_prompt_overrides(self) -> None:
        with RolloutProxy(
            openai_upstream=self.openai_up.url,
            anthropic_upstream=self.anth_up.url,
            gradiated_base_url=self.grad_up.url,
            gradiated_api_key="grad_secret_server_key_1234",
            gradiated_models=["qwen/qwen3-8b"],
            routes={"custom/": self.custom_up.url},
        ) as proxy:
            # /health and /v1/models
            h = httpx.get(f"{proxy.base_url}/health")
            self.assertEqual(h.status_code, 200)
            m = httpx.get(f"{proxy.openai_url}/models")
            self.assertEqual(m.status_code, 200)
            model_ids = [item["id"] for item in m.json()["data"]]
            self.assertIn("qwen/qwen3-8b", model_ids)
            self.assertIn("custom/", model_ids)

            # 1. OpenAI chat BYOK non-streaming + prompt override via session
            with proxy.session(task_id="t1", system_prompt="OVERRIDE_SYS") as s1:
                env = s1.env()
                self.assertIn("OPENAI_BASE_URL", env)
                self.assertIn("ANTHROPIC_BASE_URL", env)
                self.assertEqual(env["GRAD_SESSION_ID"], s1.session_id)
                r = httpx.post(
                    f"{s1.openai_url}/chat/completions",
                    headers={"Authorization": "Bearer sk-user-secret-999999"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "OLD_SYS"},
                            {"role": "user", "content": "hello"},
                        ],
                    },
                )
                self.assertEqual(r.status_code, 200)
                self.assertIn("sys=OVERRIDE_SYS", r.json()["choices"][0]["message"]["content"])
                # Verify BYOK header forwarded transparently
                self.assertEqual(self.openai_up.received[-1]["headers"]["authorization"], "Bearer sk-user-secret-999999")
                traj1 = s1.finish(0.9, scores={"accuracy": 0.9}, feedback="nice")

            self.assertEqual(traj1.reward, 0.9)
            self.assertEqual(traj1.turns, 1)
            self.assertIn("prompt_override_hash", traj1.metadata)
            self.assertEqual(traj1.metrics["input_tokens"], 10.0)
            self.assertEqual(traj1.metrics["output_tokens"], 5.0)
            # Ensure BYOK secret NEVER appears in trajectory
            dumped = json.dumps(trajectory_to_record(traj1))
            self.assertNotIn("sk-user-secret-999999", dumped)

            # 2. OpenAI chat streaming SSE + tool calls reconstruction
            proxy.set_prompt_override("s-stream", "STREAM_SYS")
            with httpx.stream(
                "POST",
                f"{proxy.session_openai_url('s-stream')}/chat/completions",
                headers={"Authorization": "Bearer sk-stream-12345678"},
                json={
                    "model": "gpt-4o",
                    "stream": True,
                    "messages": [{"role": "user", "content": "find grad"}],
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                body_text = "".join(resp.iter_text())
            self.assertIn("[DONE]", body_text)
            stream_trajs = proxy.trajectories("s-stream")
            self.assertEqual(len(stream_trajs), 1)
            last_msg = stream_trajs[0].messages[-1]
            self.assertEqual(last_msg["role"], "assistant")
            self.assertIn("sys=STREAM_SYS", last_msg["content"])
            self.assertEqual(last_msg["reasoning_content"], "step1")
            self.assertEqual(last_msg["tool_calls"][0]["function"]["name"], "search")
            self.assertEqual(last_msg["tool_calls"][0]["function"]["arguments"], '{"q":"grad"}')
            self.assertEqual(stream_trajs[0].metrics["input_tokens"], 20.0)
            self.assertEqual(stream_trajs[0].metrics["output_tokens"], 10.0)
            proxy.clear_prompt_override("s-stream")

            # 3. OpenAI /v1/responses non-streaming and streaming
            with proxy.session(task_id="t-resp", system_prompt="RESP_SYS") as s_resp:
                r1 = httpx.post(
                    f"{s_resp.openai_url}/responses",
                    json={"model": "gpt-4.1", "input": "hi responses"},
                )
                self.assertEqual(r1.status_code, 200)
                with httpx.stream(
                    "POST",
                    f"{s_resp.openai_url}/responses",
                    json={
                        "model": "gpt-4.1",
                        "stream": True,
                        "input": [
                            {"role": "user", "content": "hi"},
                            {"type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{}"},
                            {"type": "function_call_output", "call_id": "c1", "output": "pong"},
                        ],
                    },
                ) as r2:
                    self.assertEqual(r2.status_code, 200)
                    _ = r2.read()
                t_resp = s_resp.finish(1.0)
            self.assertEqual(t_resp.turns, 2)
            self.assertIn("resp:RESP_SYS|done", t_resp.text)
            self.assertEqual(t_resp.metrics["input_tokens"], 29.0)

            # 4. Anthropic /v1/messages non-streaming + streaming
            with proxy.session(task_id="t-anth", system_prompt="ANTH_SYS") as s_anth:
                ra = httpx.post(
                    f"{s_anth.anthropic_url}/v1/messages",
                    headers={"x-api-key": "sk-ant-secret-abcdef", "anthropic-version": "2023-06-01"},
                    json={"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": [{"role": "user", "content": "hello"}]},
                )
                self.assertEqual(ra.status_code, 200)
                self.assertEqual(self.anth_up.received[-1]["headers"]["x-api-key"], "sk-ant-secret-abcdef")
                with httpx.stream(
                    "POST",
                    f"{s_anth.anthropic_url}/v1/messages",
                    headers={"x-api-key": "sk-ant-secret-abcdef", "anthropic-version": "2023-06-01"},
                    json={"model": "claude-sonnet-4-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "stream"}]},
                ) as ras:
                    self.assertEqual(ras.status_code, 200)
                    _ = ras.read()
                t_anth = s_anth.finish(0.8)
            self.assertEqual(t_anth.turns, 2)
            self.assertIn("anth:ANTH_SYS|ok", t_anth.text)
            self.assertNotIn("sk-ant-secret-abcdef", json.dumps(trajectory_to_record(t_anth)))

            # 5. Gradiated inference routing + custom routes
            rg = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"Authorization": "Bearer grad-local", "X-Grad-Session": "s-grad"},
                json={"model": "qwen/qwen3-8b", "messages": [{"role": "user", "content": "hi grad"}]},
            )
            self.assertEqual(rg.status_code, 200)
            self.assertEqual(self.grad_up.received[-1]["headers"]["authorization"], "Bearer grad_secret_server_key_1234")

            rc = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"X-Session-Id": "s-custom"},
                json={"model": "custom/v1-model", "messages": [{"role": "user", "content": "hi custom"}]},
            )
            self.assertEqual(rc.status_code, 200)
            self.assertEqual(len(self.custom_up.received), 1)

            # Reset single session and all
            proxy.reset_trajectories("s-custom")
            self.assertEqual(proxy.trajectories("s-custom"), [])
            proxy.reset_trajectories()
            self.assertEqual(proxy.trajectories(), [])

    def test_snapshot_delegation_preserves_rl_token_segments(self) -> None:
        snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=42)
        with RolloutProxy(snapshot=snap, openai_upstream=self.openai_up.url) as proxy:
            m = httpx.get(f"{proxy.openai_url}/models")
            self.assertEqual(m.status_code, 200)
            self.assertIn("qwen/qwen3-8b", [x["id"] for x in m.json()["data"]])

            with proxy.session(task_id="rl-1", system_prompt="Be concise.") as s:
                resp = httpx.post(
                    f"{s.openai_url}/chat/completions",
                    headers={"Authorization": "Bearer sk-should-not-leak-to-snapshot"},
                    json={
                        "model": "qwen/qwen3-8b",
                        "messages": [{"role": "user", "content": "2+2?"}],
                    },
                )
                self.assertEqual(resp.status_code, 200)
                traj = s.finish(1.0)

            self.assertEqual(len(snap.calls), 1)
            self.assertTrue(len(traj.segments) >= 1)
            self.assertTrue(len(traj.segments[0].tokens) > 0)
            self.assertTrue(len(traj.segments[0].sampling_logprobs) == len(traj.segments[0].tokens))
            # Verify prompt override was injected before hitting endpoint
            sent_msgs = snap.calls[0]["messages"]
            self.assertEqual(sent_msgs[0], {"role": "system", "content": "Be concise."})

    def test_error_handling_and_secret_redaction(self) -> None:
        redacted = _redact_secrets("Authorization: Bearer sk-1234567890 x-api-key: sk-ant-abcdef12 grad_abcdef123456")
        self.assertNotIn("sk-1234567890", redacted)
        self.assertNotIn("sk-ant-abcdef12", redacted)
        self.assertNotIn("grad_abcdef123456", redacted)

        with self.assertRaises(ValueError):
            RolloutProxy(port=-1)

        with RolloutProxy(openai_upstream="http://127.0.0.1:1", max_body_bytes=64) as proxy:
            # Non-loopback Host header rejected (DNS rebinding guard)
            r_host = httpx.get(f"{proxy.base_url}/health", headers={"Host": "evil.example.com"})
            self.assertEqual(r_host.status_code, 403)
            # Unknown GET/POST paths
            self.assertEqual(httpx.get(f"{proxy.base_url}/unknown").status_code, 404)
            self.assertEqual(httpx.post(f"{proxy.base_url}/v1/unknown", json={}).status_code, 404)
            # Invalid session path
            self.assertEqual(httpx.get(f"{proxy.base_url}/s/").status_code, 400)
            # Invalid JSON & non-object JSON
            self.assertEqual(httpx.post(f"{proxy.openai_url}/chat/completions", content=b"not-json").status_code, 400)
            self.assertEqual(httpx.post(f"{proxy.openai_url}/chat/completions", json=[1, 2]).status_code, 400)
            # Body too large
            self.assertEqual(httpx.post(f"{proxy.openai_url}/chat/completions", content=b"x" * 100).status_code, 413)
            # Upstream connection failure returns 502 with redacted error
            r_502 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                headers={"Authorization": "Bearer sk-secret-12345678"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r_502.status_code, 502)
            self.assertNotIn("sk-secret-12345678", r_502.text)


class ByoEvalAndConvertersTests(unittest.TestCase):
    def test_proxy_optional_rollout_and_adapters(self) -> None:
        with start_rollout(task_id="cli-1", model="claude-code-sub") as r:
            self.assertIsNone(r.openai_url)
            self.assertIsNone(r.anthropic_url)
            self.assertEqual(r.env(), {"GRAD_SESSION_ID": r.session_id})
            r.add_message("user", "Fix tests")
            bt = from_braintrust_score({"name": "exact", "score": 0.75, "metadata": {"rationale": "close match"}})
            self.assertEqual(bt["reward"], 0.75)
            self.assertEqual(bt["scores"], {"exact": 0.75})
            self.assertEqual(bt["feedback"], "close match")

            ls = from_langsmith_feedback(
                [
                    {"key": "correctness", "score": 1.0, "comment": "all tests green"},
                    {"key": "concise", "score": True, "comment": "short diff"},
                ]
            )
            self.assertEqual(ls["reward"], 1.0)
            self.assertEqual(ls["scores"], {"correctness": 1.0, "concise": 1.0})
            self.assertIn("all tests green", ls["feedback"])

            traj = r.finish(
                ls["reward"],
                scores=ls["scores"],
                feedback=ls["feedback"],
                transcript=[
                    {"role": "user", "content": "Fix tests"},
                    {"role": "assistant", "content": "Patched bug."},
                ],
            )
        rec = trajectory_to_record(traj)
        self.assertEqual(rec["schema"], "grad.trajectory/1")
        self.assertEqual(rec["scores"]["reward"], 1.0)
        self.assertEqual(rec["metadata"]["model"], "claude-code-sub")

        with self.assertRaises(ValueError):
            start_rollout().finish(float("nan"))

    def test_run_byo_eval_parallel_async_errors_save_upload_and_converters(self) -> None:
        tasks = [
            {"id": "q1", "prompt": "2+2"},
            {"id": "q2", "prompt": "3+3"},
            {"id": "q3", "prompt": "fail"},
        ]

        async def eval_fn(task: dict[str, Any], rollout: RolloutSession) -> Any:
            if task["id"] == "q3" and rollout.model == "weak-model":
                raise RuntimeError("boom Bearer sk-leak-99999999")
            good = rollout.model == "strong-model"
            reward = 1.0 if good else 0.2
            return rollout.finish(
                reward,
                scores={"accuracy": reward},
                feedback="great" if good else "wrong answer",
                messages=[
                    {"role": "user", "content": task["prompt"]},
                    {"role": "assistant", "content": "4" if good else "99"},
                ],
            )

        fake_client = mock.Mock()
        report = run_byo_eval(
            tasks,
            eval_fn,
            models=["strong-model", "weak-model"],
            max_concurrency=2,
            retries=1,
            upload_dataset="byo-eval-ds",
            client=fake_client,
        )
        self.assertIsInstance(report, ByoEvalReport)
        self.assertEqual(len(report.trajectories), 6)
        self.assertEqual(report.models["strong-model"].pass_rate, 1.0)
        self.assertEqual(report.models["weak-model"].errors, 1)
        # Error was isolated and redacted
        err_traj = [t for t in report.trajectories if t.failed][0]
        self.assertEqual(err_traj.reward, 0.0)
        self.assertNotIn("sk-leak-99999999", err_traj.error or "")

        table = report.format_table()
        self.assertIn("strong-model", table)
        self.assertIn("weak-model", table)
        self.assertIn("Metrics:", table)

        fake_client.datasets.push.assert_called_once()
        pushed_name, pushed_records = fake_client.datasets.push.call_args[0]
        self.assertEqual(pushed_name, "byo-eval-ds")
        self.assertEqual(len(pushed_records), 6)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = report.save_jsonl(Path(tmp) / "out.jsonl")
            lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 6)
            self.assertTrue(all(row["schema"] == "grad.trajectory/1" for row in lines))

        d = report.to_dict()
        self.assertEqual(len(d["trajectories"]), 6)

        # Converters: SFT, DPO, GRPO
        sft = to_sft_records(report.trajectories, min_reward=0.8)
        self.assertEqual(len(sft), 3)

        dpo = to_dpo_pairs(report.trajectories, min_margin=0.2)
        self.assertEqual(len(dpo), 2)  # q1 and q2 have strong vs weak; q3 weak failed
        self.assertIsInstance(dpo[0], PreferencePair)
        self.assertEqual(dpo[0].chosen, [{"role": "assistant", "content": "4"}])
        self.assertEqual(dpo[0].rejected, [{"role": "assistant", "content": "99"}])

        grpo = to_grpo_groups(report.trajectories)
        self.assertEqual(set(grpo.keys()), {"q1", "q2", "q3"})
        q1_advs = [t.metrics["advantage"] for t in grpo["q1"]]
        self.assertAlmostEqual(sum(q1_advs), 0.0, places=6)
        self.assertGreater(q1_advs[0], 0.0)
        self.assertLess(q1_advs[1], 0.0)

    def test_run_byo_eval_timeout_and_return_coercions(self) -> None:
        def slow_or_dict(task: dict[str, Any], rollout: RolloutSession) -> Any:
            if task["id"] == "slow":
                time.sleep(0.25)
                return 1.0
            if task["id"] == "float":
                return 0.8
            if task["id"] == "dict":
                return {"reward": 0.9, "scores": {"fmt": 1.0}, "feedback": "ok"}
            return None

        report = run_byo_eval(
            [{"id": "slow"}, {"id": "float"}, {"id": "dict"}, {"id": "none"}],
            slow_or_dict,
            timeout_s=0.05,
            max_concurrency=1,
        )
        by_id = {t.task_id: t for t in report.trajectories}
        self.assertEqual(by_id["slow"].finish_reason, "timeout")
        self.assertEqual(by_id["float"].reward, 0.8)
        self.assertEqual(by_id["dict"].scores["fmt"], 1.0)
        self.assertEqual(by_id["none"].finish_reason, "error")

        with self.assertRaises(ValueError):
            run_byo_eval([], slow_or_dict, max_concurrency=0)
        with self.assertRaises(ValueError):
            run_byo_eval([], slow_or_dict, retries=-1)


class GepaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.up = _MockUpstreamServer()

    def tearDown(self) -> None:
        self.up.close()

    def test_optimize_prompt_with_proxy_pareto_and_diff(self) -> None:
        train_tasks = [
            {"id": "json_task", "need": "JSON"},
            {"id": "brief_task", "need": "CONCISE"},
        ]
        val_tasks = [{"id": "val_both", "need": "BOTH"}]

        with RolloutProxy(openai_upstream=self.up.url) as proxy:
            def agent_eval(task: dict[str, Any], rollout: RolloutSession) -> Trajectory:
                r = httpx.post(
                    f"{rollout.openai_url}/chat/completions",
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": task["id"]}]},
                )
                text = r.json()["choices"][0]["message"]["content"]
                has_json = "JSON" in text
                has_brief = "CONCISE" in text
                if task["need"] == "JSON":
                    reward = 1.0 if has_json else 0.0
                    fb = "ok" if has_json else "Missing JSON instruction"
                elif task["need"] == "CONCISE":
                    reward = 1.0 if has_brief else 0.0
                    fb = "ok" if has_brief else "Missing CONCISE instruction"
                else:
                    reward = (0.5 if has_json else 0.0) + (0.5 if has_brief else 0.0)
                    fb = "both"
                return rollout.finish(
                    reward,
                    scores={"json": 1.0 if has_json else 0.0, "concise": 1.0 if has_brief else 0.0},
                    feedback=fb,
                )

            calls = {"n": 0}

            def reflector(parent_prompt: str, failing: list[Trajectory]) -> list[str]:
                calls["n"] += 1
                if calls["n"] == 1:
                    # One candidate improves JSON only, another improves CONCISE only -> Pareto frontier has >=2!
                    return [
                        parent_prompt + "\nAlways reply in JSON.",
                        parent_prompt + "\nAlways be CONCISE.",
                    ]
                if calls["n"] == 2:
                    # Combine both -> wins on train AND val!
                    return [
                        parent_prompt,  # unchanged -> rejected
                        "You are helpful.\nAlways reply in JSON.\nAlways be CONCISE.",
                    ]
                return ["Worse prompt"]

            result = optimize_prompt(
                "You are helpful.",
                train_tasks,
                agent_eval,
                val_tasks=val_tasks,
                model="gpt-4o-mini",
                proxy=proxy,
                reflector_fn=reflector,
                max_iterations=3,
                minibatch_size=2,
            )

        self.assertIsInstance(result, GepaResult)
        self.assertEqual(result.seed_score, 0.0)
        self.assertEqual(result.best_score, 1.0)
        self.assertIn("JSON", result.best_prompt)
        self.assertIn("CONCISE", result.best_prompt)
        self.assertIn("+Always reply in JSON.", result.diff)
        self.assertTrue(len(result.pareto_frontier) >= 1)
        summary = result.format_summary()
        self.assertIn("GEPA Prompt Optimization", summary)
        self.assertIn("Prompt diff:", summary)

    def test_optimize_prompt_default_http_reflector(self) -> None:
        with RolloutProxy(openai_upstream=self.up.url) as proxy:
            def agent_eval(task: dict[str, Any], rollout: RolloutSession) -> Trajectory:
                r = httpx.post(
                    f"{rollout.openai_url}/chat/completions",
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": task["id"]}]},
                )
                text = r.json()["choices"][0]["message"]["content"]
                ok = "answer=42" in text
                return rollout.finish(1.0 if ok else 0.0, feedback="Need answer=42" if not ok else "ok")

            result = optimize_prompt(
                "Seed prompt.",
                [{"id": "t1"}],
                agent_eval,
                model="gpt-4o-mini",
                proxy=proxy,
                reflection_model="gpt-4o-mini",
                reflection_base_url=f"{self.up.url}/v1",
                reflection_api_key="dummy",
                max_iterations=2,
            )
        self.assertEqual(result.best_score, 1.0)
        self.assertIn("answer=42", result.best_prompt)

        with self.assertRaises(ValueError):
            optimize_prompt("seed", [], lambda _t, r: r.finish(1.0))
        with self.assertRaises(ValueError):
            optimize_prompt("seed", [{"id": "1"}], lambda _t, r: r.finish(1.0), max_iterations=-1)
        with self.assertRaises(ValueError):
            optimize_prompt("seed", [{"id": "1"}], lambda _t, r: r.finish(1.0), minibatch_size=0)

    def test_edge_cases_adapters_converters_and_gepa_errors(self) -> None:
        # Braintrust & LangSmith adapter edge cases
        bt_json = from_braintrust_score({"score": 0.6, "metadata": {"extra": 1}})
        self.assertIn('"extra": 1', bt_json["feedback"])
        bt_str = from_braintrust_score({"score": 0.4, "metadata": "plain note"})
        self.assertEqual(bt_str["feedback"], "plain note")
        ls_single = from_langsmith_feedback({"key": "valid", "score": False, "comment": "failed check"})
        self.assertEqual(ls_single["reward"], 0.0)
        self.assertEqual(ls_single["feedback"], "failed check")

        # Converters edge cases: failed/empty trajectories, low margin, zero-variance GRPO group, fallback group key
        t_good = Trajectory(
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            scores={"reward": 0.9},
            metadata={"task_id": "meta-task"},
        )
        t_same = Trajectory(
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}],
            scores={"reward": 0.85},
            metadata={"task_id": "meta-task"},
        )
        t_err = Trajectory(messages=[], reward=0.0, finish_reason="error")
        self.assertEqual(len(to_sft_records([t_good, t_err], min_reward=0.8)), 1)
        # Margin 0.05 < 0.2 -> filtered out
        self.assertEqual(to_dpo_pairs([t_good, t_same, t_err], min_margin=0.2), [])
        # GRPO zero-variance group (single item) -> advantage 0.0
        t_no_id = Trajectory(messages=[{"role": "user", "content": "solo"}, {"role": "assistant", "content": "ok"}], reward=0.5)
        groups = to_grpo_groups([t_no_id, t_err])
        self.assertEqual(groups["solo"][0].metrics["advantage"], 0.0)

        # RolloutProxy explicit snapshot_models + global system_prompt + /v1 upstream URL join
        snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=9)
        with RolloutProxy(
            snapshot=snap,
            snapshot_models=["my-snap"],
            openai_upstream=f"{self.up.url}/v1",
            system_prompt="GLOBAL_SYS",
        ) as proxy:
            r1 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"model": "my-snap", "messages": [{"role": "user", "content": "a"}]},
            )
            self.assertEqual(r1.status_code, 200)
            r2 = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "b"}]},
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("sys=GLOBAL_SYS", r2.json()["choices"][0]["message"]["content"])
            # Upstream 401 error response passes through cleanly
            r_err = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={"model": "gpt-4o-mini", "force_error": True, "messages": [{"role": "user", "content": "c"}]},
            )
            self.assertEqual(r_err.status_code, 401)

        # GEPA default reflector HTTP error redacts key
        with self.assertRaises(RuntimeError) as ctx_err:
            optimize_prompt(
                "seed",
                [{"id": "t1"}],
                lambda _t, r: r.finish(0.0, feedback="bad", messages=[{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]),
                reflection_base_url="http://127.0.0.1:1/v1",
                reflection_api_key="sk-gepa-secret-9999",
                max_iterations=1,
            )
        self.assertNotIn("sk-gepa-secret-9999", str(ctx_err.exception))

        # GEPA early stop when already perfect
        perfect = optimize_prompt(
            "seed",
            [{"id": "t1"}],
            lambda _t, r: r.finish(1.0),
            reflector_fn=lambda _p, _f: "never called",
            max_iterations=3,
        )
        self.assertEqual(perfect.history, [])
        self.assertEqual(perfect.best_score, 1.0)
        self.assertIn("GEPA Prompt Optimization", perfect.format_summary())

    def test_rollout_session_finish_preserves_metrics_group_id_and_model(self) -> None:
        session = RolloutSession(task_id="task-default", model="qwen/qwen3-8b")
        session.add_message("user", "Solve 2+2")
        session.add_message("assistant", "4")
        traj = session.finish(
            1.0,
            scores={"resolved": 1.0},
            metrics={"cost_usd": 0.0042, "latency_ms": 123.5},
            group_id="prompt-group-42",
            metadata={"model": "qwen/qwen3-1.7b", "tier": "fast"},
        )
        self.assertEqual(traj.group_id, "prompt-group-42")
        self.assertEqual(traj.metadata["model"], "qwen/qwen3-1.7b")
        self.assertEqual(traj.metadata["tier"], "fast")
        self.assertAlmostEqual(traj.metrics["cost_usd"], 0.0042)
        self.assertAlmostEqual(traj.metrics["latency_ms"], 123.5)

        wire = traj.to_record()
        self.assertEqual(wire["group_id"], "prompt-group-42")
        self.assertEqual(wire["metadata"]["model"], "qwen/qwen3-1.7b")
        self.assertAlmostEqual(wire["metrics"]["cost_usd"], 0.0042)
        self.assertAlmostEqual(wire["metrics"]["latency_ms"], 123.5)
        self.assertEqual(wire["scores"]["resolved"], 1.0)

        with self.assertRaises(ValueError):
            RolloutSession().finish(1.0, metrics={"cost_usd": float("nan")})
        with self.assertRaises(ValueError):
            RolloutSession().finish(1.0, metrics={"cost_usd": True})  # type: ignore[dict-item]

    def test_run_byo_eval_router_bridge_preserves_session_scores_pricing_and_errors(self) -> None:
        tasks = [
            {"id": "p1", "session_id": "conv-A", "prompt": "hi"},
            {"id": "p2", "session_id": "conv-B", "prompt": "boom"},
        ]

        def fn(task: dict[str, str], rollout: RolloutSession) -> float:
            if task["prompt"] == "boom":
                raise RuntimeError("simulated upstream failure")
            rollout.add_message("user", task["prompt"])
            rollout.add_message("assistant", "ok")
            rollout.trajectory = rollout.finish(
                1.0,
                metrics={"input_tokens": 1000.0, "output_tokens": 500.0},
            )
            return 1.0

        report = run_byo_eval(
            tasks,
            fn,
            models=["tier-cheap", "tier-strong"],
            score_name="task_pass",
            pricing={
                "tier-cheap": {"prompt": 0.10, "completion": 0.50},
                "tier-strong": {"prompt": 2.00, "completion": 10.00},
            },
            max_concurrency=2,
        )
        # Session IDs preserved from task for BySession splitting
        by_id = {(t.task_id, t.metadata["model"]): t for t in report.trajectories}
        self.assertEqual(by_id[("p1", "tier-cheap")].session_id, "conv-A")
        self.assertEqual(by_id[("p1", "tier-strong")].session_id, "conv-A")
        self.assertEqual(by_id[("p2", "tier-cheap")].session_id, "conv-B")
        # score_name mirrored onto scores
        self.assertEqual(by_id[("p1", "tier-cheap")].scores["task_pass"], 1.0)
        # pricing computed metrics.cost_usd
        self.assertAlmostEqual(by_id[("p1", "tier-cheap")].metrics["cost_usd"], 0.00035)
        self.assertAlmostEqual(by_id[("p1", "tier-strong")].metrics["cost_usd"], 0.007)
        self.assertAlmostEqual(report.models["tier-cheap"].total_cost_usd or 0.0, 0.00035)
        # errors surfaced in ModelEvalSummary.error_samples and format_table()
        self.assertEqual(report.models["tier-cheap"].errors, 1)
        self.assertTrue(any("simulated upstream failure" in e for e in report.models["tier-cheap"].error_samples))
        self.assertIn("simulated upstream failure", report.format_table())


if __name__ == "__main__":
    unittest.main()
