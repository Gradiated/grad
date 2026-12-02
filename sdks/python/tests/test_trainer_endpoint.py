"""Tests for server-side TrainerEndpoint SDK helpers (Trainer/Snapshot/SamplingClient) and grad.cli proxy."""

from __future__ import annotations

import http.server
import io
import json
import threading
import types
import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

import _fakes  # noqa: F401
from test_trainers import TID, f32, i32, setup

import grad
from grad import TokenSegment, TrainerEndpoint, Trajectory
from grad.cli import UsageError, proxy_cmd
from grad.media import Image
from grad.trainers import Sample, SampledPrompt, SampleResult, SamplingClient


class FakeEndpointSnapshot:
    """Tiny test-only loopback OpenAI/Anthropic server mimicking server/api's trainer endpoint."""

    def __init__(
        self,
        *,
        model: str = "qwen/qwen3-8b",
        seq: int = 1,
        trainer_id: str = "trn_fake",
        replies: list[SampleResult] | None = None,
        reply_fn: Callable[[list[dict[str, Any]], dict[str, Any]], SampleResult] | None = None,
    ) -> None:
        self.seq = seq
        self.label = f"{trainer_id}@{seq}"
        self.trainer = types.SimpleNamespace(id=trainer_id, model=model)
        self.replies: list[SampleResult] = list(replies or [])
        self.reply_fn = reply_fn
        self.calls: list[dict[str, Any]] = []
        self._sessions: dict[str, Trajectory] = {}
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        return {"label": self.label, "trainer_id": self.trainer.id, "snapshot_seq": self.seq, "step": 0}

    def turn(self, request: Any) -> Any:
        from grad.policies import TurnResult

        return TurnResult(message={"role": "assistant", "content": "ok"}, text="ok")

    def sample(self, prompts: Any, **kwargs: Any) -> Any:
        sr = self._next_reply(prompts.get("messages", []) if isinstance(prompts, dict) else [], kwargs)

        class _Resolved:
            op: dict[str, Any] = {"usage": {"cost_usd": 0.0}}

            def result(self, timeout: float | None = None) -> SampleResult:
                return sr

        return _Resolved()

    def _next_reply(self, messages: list[dict[str, Any]], body: dict[str, Any]) -> SampleResult:
        with self._lock:
            self.calls.append({"messages": list(messages), "body": dict(body)})
            if self.reply_fn is not None:
                return self.reply_fn(messages, body)
            if self.replies:
                return self.replies.pop(0)
        return SampleResult(
            results=[
                SampledPrompt(
                    prompt_tokens=[1, 2, 3],
                    reset=False,
                    samples=[
                        Sample(
                            tokens=[10, 11],
                            logprobs=[-0.1, -0.2],
                            text="ok",
                            finish_reason="stop",
                            message={"role": "assistant", "content": "ok"},
                            parsed=True,
                        )
                    ],
                )
            ]
        )

    def endpoint(self, **kwargs: Any) -> _FakeEndpointHandle:
        return _FakeEndpointHandle(self, **kwargs)


class _FakeEndpointHandle:
    def __init__(self, snap: FakeEndpointSnapshot, **_kwargs: Any) -> None:
        self._snap = snap
        self.trainer = snap.trainer
        self.trainer_id = snap.trainer.id
        self.snapshot_seq = snap.seq
        self.api_key = "grad_ep_test_token"
        self.expires_at = "2026-12-02T00:00:00.000Z"
        self._server = self._start_server()
        port = int(self._server.server_address[1])
        prefix = f"http://127.0.0.1:{port}/v1/trainers/{snap.trainer.id}/snapshots/{snap.seq}"
        self.openai_base_url = f"{prefix}/openai/v1"
        self.anthropic_base_url = f"{prefix}/anthropic"
        self.openai_url = self.openai_base_url
        self.anthropic_url = self.anthropic_base_url
        self.base_url = self.anthropic_base_url

    def _start_server(self) -> http.server.ThreadingHTTPServer:
        snap = self._snap

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.endswith("/openai/v1/models"):
                    payload = json.dumps({"object": "list", "data": [{"id": snap.trainer.model, "object": "model"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                sid = (
                    self.headers.get("X-Grad-Session")
                    or self.headers.get("X-Grad-Session-Id")
                    or self.headers.get("X-Session-Id")
                    or "default"
                )
                messages = list(body.get("messages") or [])
                sr = snap._next_reply(messages, body)
                sp = sr.results[0]
                smp = sp.samples[0]
                msg = dict(smp.message) if isinstance(smp.message, dict) else {"role": "assistant", "content": smp.text}

                traj_finish = "done" if (smp.finish_reason or "stop") == "stop" else str(smp.finish_reason)
                with snap._lock:
                    existing = snap._sessions.get(sid)
                    if existing is None:
                        seg = TokenSegment()
                        seg.add(list(sp.prompt_tokens))
                        seg.add(list(smp.tokens), turn=0, logprobs=list(smp.logprobs or []))
                        seg.media = list(sp.media or [])
                        snap._sessions[sid] = Trajectory(
                            session_id=sid,
                            messages=[*messages, msg],
                            segments=[seg],
                            turns=1,
                            finish_reason=traj_finish,
                            policy=snap.info(),
                            sampling={"temperature": body.get("temperature", 1.0), "top_p": body.get("top_p", 1.0)},
                        )
                    else:
                        seg = existing.segments[-1]
                        prior_len = len(seg.tokens)
                        if len(sp.prompt_tokens) >= prior_len and list(sp.prompt_tokens[:prior_len]) == list(seg.tokens):
                            seg.add(list(sp.prompt_tokens[prior_len:]))
                            seg.add(list(smp.tokens), turn=existing.turns, logprobs=list(smp.logprobs or []))
                        else:
                            new_seg = TokenSegment()
                            new_seg.add(list(sp.prompt_tokens))
                            new_seg.add(list(smp.tokens), turn=existing.turns, logprobs=list(smp.logprobs or []))
                            existing.segments.append(new_seg)
                        existing.messages = [*messages, msg]
                        existing.turns += 1
                        existing.finish_reason = traj_finish

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk = {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": msg.get("content", "")}, "finish_reason": None}],
                    }
                    done = {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": smp.finish_reason or "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                resp = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": body.get("model") or snap.trainer.model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": smp.finish_reason or "stop"}],
                    "usage": {
                        "prompt_tokens": len(sp.prompt_tokens),
                        "completion_tokens": len(smp.tokens),
                        "total_tokens": len(sp.prompt_tokens) + len(smp.tokens),
                    },
                }
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def trajectories(self, session_id: str | None = None) -> list[Trajectory]:
        with self._snap._lock:
            if session_id is not None:
                t = self._snap._sessions.get(session_id)
                return [t] if t is not None else []
            return list(self._snap._sessions.values())

    def clear_sessions(self, session_id: str | None = None) -> int:
        with self._snap._lock:
            if session_id is not None:
                return 1 if self._snap._sessions.pop(session_id, None) is not None else 0
            n = len(self._snap._sessions)
            self._snap._sessions.clear()
            return n

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> _FakeEndpointHandle:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class TrainerEndpointSDKTests(unittest.TestCase):
    def test_trainer_snapshot_and_sampler_endpoint_and_sessions(self) -> None:
        trainer, server, _ = setup()
        self.assertIs(grad.TrainerEndpoint, TrainerEndpoint)
        self.assertFalse(hasattr(grad, "SnapshotProxy"))

        ep_tr = trainer.endpoint(ttl_s=600, thinking="on", preserve_thinking=True)
        self.assertEqual(ep_tr.trainer_id, TID)
        self.assertIsNone(ep_tr.snapshot_seq)
        self.assertTrue(ep_tr.api_key.startswith("grad_ep_"))
        self.assertEqual(ep_tr.openai_base_url, f"https://api.test/v1/trainers/{TID}/openai/v1")
        self.assertEqual(ep_tr.anthropic_base_url, f"https://api.test/v1/trainers/{TID}/anthropic")
        self.assertEqual(server.endpoint_tokens[-1]["body"], {"ttl_s": 600, "thinking": "on", "preserve_thinking": True})

        snap = trainer.snapshot()
        with snap.endpoint(thinking="off") as ep_snap:
            self.assertEqual(ep_snap.snapshot_seq, snap.seq)
            self.assertEqual(ep_snap.openai_base_url, f"https://api.test/v1/trainers/{TID}/snapshots/{snap.seq}/openai/v1")
            self.assertEqual(ep_snap.anthropic_base_url, f"https://api.test/v1/trainers/{TID}/snapshots/{snap.seq}/anthropic")
        # Exiting Snapshot.endpoint() does not release caller's snapshot
        self.assertEqual(server.released, [])

        sampler = SamplingClient(trainer)
        ep_sc = sampler.endpoint(snapshot=snap)
        self.assertEqual(ep_sc.snapshot_seq, snap.seq)

        # Populate server session trajectories with encoded tensors + media and decode via SDK
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
            b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        media_item = Image.from_bytes(png_bytes).to_media_item()
        server.session_trajectories["ep-1"] = [
            {
                "session_id": "ep-1",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ],
                "tools": [{"type": "function", "function": {"name": "calc"}}],
                "segments": [
                    {
                        "tokens": i32([1, 2, 10, 11]),
                        "weights": f32([0.0, 0.0, 1.0, 1.0]),
                        "sampling_logprobs": f32([0.0, 0.0, -0.25, -0.5]),
                        "turn_ids": i32([-1, -1, 0, 0]),
                        "media": [media_item.to_dict()],
                    }
                ],
                "turns": 1,
                "finish_reason": "stop",
                "policy": {"trainer_id": TID, "snapshot_seq": snap.seq, "model": "test/tiny-qwen3"},
                "sampling": {"temperature": 0.7, "top_p": 1.0},
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "cost_usd": 0.001},
                "metrics": {"resets": 0, "compaction_resets": 0, "template_resets": 0},
                "rollout_id": "ep-1",
            }
        ]

        trajs_all = ep_snap.trajectories()
        self.assertEqual(len(trajs_all), 1)
        traj = trajs_all[0]
        self.assertEqual(traj.session_id, "ep-1")
        self.assertEqual(traj.turns, 1)
        self.assertEqual(len(traj.segments), 1)
        self.assertEqual(traj.segments[0].tokens, [1, 2, 10, 11])
        self.assertEqual(traj.segments[0].weights, [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(traj.segments[0].sampling_logprobs, [0.0, 0.0, -0.25, -0.5])
        self.assertEqual(traj.segments[0].turn_ids, [-1, -1, 0, 0])
        self.assertEqual(traj.segments[0].media, [media_item])

        self.assertEqual(len(trainer.trajectories("ep-1")), 1)
        self.assertEqual(trainer.trajectories("missing"), [])
        self.assertEqual(sampler.clear_sessions("ep-1"), 1)
        self.assertEqual(trainer.trajectories(), [])

    def test_cli_proxy_mints_server_endpoint(self) -> None:
        trainer, _, _ = setup()
        fake_client = mock.Mock()
        fake_client.trainers.get.return_value = trainer

        buf = io.StringIO()
        with mock.patch("grad.client.Grad", return_value=fake_client), mock.patch("sys.stdout", buf):
            rc = proxy_cmd(["--trainer", TID, "--snapshot", "2", "--ttl-s", "900", "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["trainer_id"], TID)
        self.assertEqual(out["snapshot_seq"], 2)
        self.assertTrue(out["api_key"].startswith("grad_ep_"))
        self.assertTrue(out["openai_base_url"].endswith(f"/v1/trainers/{TID}/snapshots/2/openai/v1"))
        self.assertTrue(out["anthropic_base_url"].endswith(f"/v1/trainers/{TID}/snapshots/2/anthropic"))

        with self.assertRaises(UsageError):
            proxy_cmd(["--trainer", TID, "--ttl-s", "10"])

    def test_endpoint_preserves_https_when_proxy_downgrades_same_host(self) -> None:
        from grad.trainers import _resolve_endpoint_url

        self.assertEqual(
            _resolve_endpoint_url(
                "https://api.example.com",
                f"http://api.example.com/v1/trainers/{TID}/openai/v1",
            ),
            f"https://api.example.com/v1/trainers/{TID}/openai/v1",
        )
        # Different host is left untouched; relative paths resolve against base_url.
        self.assertEqual(
            _resolve_endpoint_url("https://api.example.com", "http://other.internal:8080/openai/v1"),
            "http://other.internal:8080/openai/v1",
        )
        self.assertEqual(
            _resolve_endpoint_url("https://api.example.com", f"/v1/trainers/{TID}/anthropic"),
            f"https://api.example.com/v1/trainers/{TID}/anthropic",
        )

    def test_unpinned_endpoint_resyncs_trainer_seq_for_subsequent_ops(self) -> None:
        trainer, server, _ = setup()
        # Mint an unpinned endpoint (snapshot=None); simulate the server advancing next_seq
        # via an external OpenAI/Anthropic request to that endpoint.
        with trainer.endpoint(ttl_s=300) as ep:
            self.assertIsNone(ep.snapshot_seq)
            server.next_seq += 2
        # Subsequent op on the trainer must re-read next_seq instead of hitting 409 seq_conflict.
        ss = trainer.save_state().result()
        self.assertIsNotNone(ss.checkpoint)


if __name__ == "__main__":
    unittest.main()
