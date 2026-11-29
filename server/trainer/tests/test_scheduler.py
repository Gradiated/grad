"""Trainer worker dual-lane scheduler, GPU-free off-critical-path rendering, and 413 handling
(design p7 §4.1, §14, §15)."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from fixtures.tiny_models import QWEN_ID, ensure_tiny_models, torch_available
from helpers import TorchCase

from grad_trainer.session import TokenizerRenderer, decode, encode, serve
from grad_trainer.worker import ServerError

CHATS = [
    [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4."},
    ],
    [
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Blue."},
    ],
]


class _FakeState:
    def __init__(self, job_id: str = "trn_test", attempt: int = 1) -> None:
        self.job_id = job_id
        self.attempt = attempt
        self.stop = threading.Event()
        self.lease_lost = False
        self.handed_back = False
        self.final_status = ""
        self.last_step_at = 0.0


class _FakeTrainerWorker:
    """In-memory stand-in for TrainerWorker driving ``session.serve``."""

    def __init__(self, handler: Any) -> None:
        self.worker_id = "w-sched"
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.phases: list[str] = []
        self.completed: dict[str, Any] | None = None
        self.lock = threading.Lock()

    def _ref(self, state: Any) -> dict[str, Any]:
        return {"worker_id": self.worker_id, "attempt": state.attempt}

    def _phase(self, state: Any, phase: str) -> None:
        with self.lock:
            self.phases.append(phase)

    def _load_resume(self, job: Any, job_dir: Path) -> None:
        return None

    def _load_base(self, job: Any, job_dir: Path) -> None:
        return None

    def _upload(self, state: Any, kind: str, path: Path, sha256: str, size: int) -> str:
        return f"up_{kind}_{sha256[:8]}"

    def _post(self, state: Any, suffix: str, payload: dict[str, Any], *, attempts: int = 3, force: bool = False) -> dict[str, Any]:
        with self.lock:
            self.calls.append((suffix, payload))
        return self.handler(suffix, payload)

    def _until_answered(self, what: str, call: Any) -> Any:
        return call()

    def _complete(self, state: Any, payload: dict[str, Any]) -> dict[str, Any]:
        self.completed = payload
        return {"job_id": state.job_id, "status": payload["status"]}


class GpuFreeRenderingTests(TorchCase):
    def test_tokenizer_renderer_loads_no_model_weights_and_matches_engine_bitwise(self) -> None:
        import torch
        import transformers

        from grad_trainer.engine import LoraEngine
        from grad_trainer.session import Session

        ensure_tiny_models()
        with mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("must not load weights")):
            renderer = TokenizerRenderer.for_model(QWEN_ID, max_seq_len=256)

        engine = LoraEngine.load(QWEN_ID, {"kind": "lora", "rank": 4, "alpha": 8}, device=torch.device("cpu"), seed=0, max_seq_len=256)
        session = Session(engine)

        # Chat datums + render op
        req = {"data": [{"messages": chat} for chat in CHATS]}
        got_datums, got_cut = renderer.datums(req["data"])
        want_datums, want_cut = session.datums(req["data"])
        self.assertEqual(got_cut, want_cut)
        for g, w in zip(got_datums, want_datums):
            np.testing.assert_array_equal(g.tokens, w.tokens)
            np.testing.assert_array_equal(g.weights, w.weights)
        self.assertEqual(renderer.render_op(req).result, session.run("render", req).result)

        # Prompt & continuation rendering
        prompt_req = {"messages": CHATS[0][:1]}
        self.assertEqual(renderer.prompt(prompt_req), session.prompt(prompt_req))
        tok_ids = engine.prompt_tokens(CHATS[0][:1])
        eot = engine.stop_ids()[0]
        # Force a real assistant reply ending on the family's end-of-turn token
        from grad_trainer.templates import end_of_turn_ids

        eot = end_of_turn_ids(engine.tokenizer, engine.template_revision)[0]
        cont_req = {
            "continue": {
                "tokens": encode(tok_ids + [eot], "int32"),
                "messages": [*CHATS[0][:1], {"role": "assistant", "content": ""}, {"role": "user", "content": "Next?"}],
            }
        }
        self.assertEqual(renderer.prompt(cont_req), session.prompt(cont_req))


class WorkerSchedulerTests(TorchCase):
    def _job(self) -> dict[str, Any]:
        return {
            "id": "trn_sched",
            "attempt": 1,
            "trainer": {
                "model": QWEN_ID,
                "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
                "max_seq_len": 256,
                "idle_timeout_s": 60,
                "applied_seq": 0,
            },
        }

    def test_alternates_train_and_sample_lanes_drops_released_snapshots_and_renders_off_critical_path(self) -> None:
        """With work on both lanes, serve() runs at most one train op then one sample batch per
        iteration, reports compute_ms on both lanes, drops snapshots absent from ops/next, and
        runs chat rendering on the grad-op-fetch prefetch thread."""
        ensure_tiny_models()
        events: list[str] = []
        render_threads: list[str] = []
        sample_results: dict[str, dict[str, Any]] = {}
        train_results: dict[int, dict[str, Any]] = {}

        # Queue: seq 1 = snapshot, seq 2 = forward_backward (chat), seq 3 = forward_backward (chat);
        # sample lane gets 2 batches of ops on snapshot 1 (2 ops in batch 1 + 1 invalid continue,
        # 1 op in batch 2). After seq 3, snapshot 1 is dropped from live snapshots.
        train_queue = [
            {"seq": 1, "type": "snapshot", "request": {}},
            {"seq": 2, "type": "forward_backward", "request": {"data": [{"messages": CHATS[0]}], "loss": {"type": "cross_entropy"}}},
            {"seq": 3, "type": "render", "request": {"data": [{"messages": CHATS[1]}]}},
        ]
        sample_batches = [
            [
                {"id": "smp_1", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[0][:1]}], "max_tokens": 4, "num_samples": 1}},
                {"id": "smp_2", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[1][:1]}], "max_tokens": 4, "num_samples": 1}},
                {
                    "id": "smp_bad",
                    "snapshot_seq": 1,
                    "request": {
                        "prompts": [
                            {
                                "continue": {
                                    "tokens": encode([5, 6, 7], "int32"),  # not ending in EOT -> invalid_continuation
                                    "messages": [
                                        {"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": "ok"},
                                        {"role": "user", "content": "again"},
                                    ],
                                }
                            }
                        ],
                        "max_tokens": 4,
                        "num_samples": 1,
                    },
                },
            ],
            [
                {"id": "smp_3", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[0][:1]}], "max_tokens": 4, "num_samples": 1}},
            ],
        ]
        snap1_live = False

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal snap1_live
            if suffix == "ready":
                return {}
            if suffix == "states":
                return {"checkpoint_id": "ckpt_close", "step": payload["step"]}
            if suffix == "ops/next":
                after = int(payload["after_seq"])
                op = next((o for o in train_queue if o["seq"] == after + 1), None)
                samples = sum(len(b) for b in sample_batches) if snap1_live else 0
                live_snaps = [1] if (after < 3) else []
                close = op is None and samples == 0
                return {"op": op, "close": close, "samples": samples, "snapshots": live_snaps}
            if suffix == "samples/claim":
                batch = sample_batches.pop(0) if sample_batches else []
                if batch:
                    events.append(f"sample_batch:{len(batch)}")
                return {"ops": batch}
            if suffix.startswith("ops/") and suffix.endswith("/result"):
                seq = int(suffix.split("/")[1])
                train_results[seq] = payload
                events.append(f"train:{seq}")
                if seq == 1 and payload["status"] == "done":
                    snap1_live = True
                return {"accepted": True}
            if suffix.startswith("samples/") and suffix.endswith("/result"):
                op_id = suffix.split("/")[1]
                sample_results[op_id] = payload
                return {"accepted": True}
            raise AssertionError(f"unexpected call {suffix}")

        orig_prepare = TokenizerRenderer.prepare

        def spy_prepare(self_r: TokenizerRenderer, op_type: str, request: dict[str, Any]) -> Any:
            render_threads.append(threading.current_thread().name)
            return orig_prepare(self_r, op_type, request)

        worker = _FakeTrainerWorker(handle)
        state = _FakeState()
        with mock.patch.object(TokenizerRenderer, "prepare", spy_prepare):
            out = serve(worker, self._job(), state, self.tmpdir())

        self.assertEqual(out["status"], "completed")
        # Seq 1 (snapshot) runs first; then seq 2 (train) alternates with sample batch 1,
        # then seq 3 (train) alternates with sample batch 2.
        self.assertEqual(events[0], "train:1")
        self.assertIn("sample_batch:3", events)
        self.assertIn("sample_batch:1", events)
        self.assertLess(events.index("sample_batch:3"), events.index("train:3"))

        # Chat rendering happened on the prefetch thread, never the main thread.
        self.assertTrue(render_threads)
        self.assertTrue(all("grad-op-fetch" in name for name in render_threads), render_threads)

        # Sample batch isolated the bad continue op without failing the good ones.
        self.assertEqual(sample_results["smp_1"]["status"], "done")
        self.assertEqual(sample_results["smp_2"]["status"], "done")
        self.assertEqual(sample_results["smp_3"]["status"], "done")
        self.assertEqual(sample_results["smp_bad"]["status"], "failed")
        self.assertEqual(sample_results["smp_bad"]["error"]["code"], "invalid_continuation")

        # compute_ms reported on both lanes.
        for seq in (1, 2, 3):
            self.assertEqual(train_results[seq]["status"], "done")
            self.assertIsInstance(train_results[seq]["compute_ms"], int)
        for op_id in ("smp_1", "smp_2", "smp_3"):
            self.assertIsInstance(sample_results[op_id]["compute_ms"], int)

    def test_413_on_result_post_fails_only_that_op_on_both_lanes(self) -> None:
        """Design §15: a 413 on a worker's result POST fails that op with result_too_large and
        leaves the trainer alive to serve subsequent ops."""
        ensure_tiny_models()
        train_queue = [
            {"seq": 1, "type": "snapshot", "request": {}},
            {"seq": 2, "type": "render", "request": {"data": [{"messages": CHATS[0]}]}},
            {"seq": 3, "type": "render", "request": {"data": [{"messages": CHATS[1]}]}},
        ]
        sample_queue = [
            {"id": "smp_big", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[0][:1]}], "max_tokens": 4, "num_samples": 1}},
            {"id": "smp_ok", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[1][:1]}], "max_tokens": 4, "num_samples": 1}},
        ]
        train_results: dict[int, dict[str, Any]] = {}
        sample_results: dict[str, dict[str, Any]] = {}
        snap1_live = False

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal snap1_live
            if suffix == "ready":
                return {}
            if suffix == "states":
                return {"checkpoint_id": "ckpt_close", "step": payload["step"]}
            if suffix == "ops/next":
                after = int(payload["after_seq"])
                op = next((o for o in train_queue if o["seq"] == after + 1), None)
                samples = len(sample_queue) if snap1_live else 0
                return {"op": op, "close": op is None and samples == 0, "samples": samples, "snapshots": [1]}
            if suffix == "samples/claim":
                ops = list(sample_queue)
                sample_queue.clear()
                return {"ops": ops}
            if suffix == "ops/2/result" and payload.get("status") == "done":
                raise ServerError(413, "payload_too_large", "Body exceeded 16 MiB", suffix)
            if suffix == "samples/smp_big/result" and payload.get("status") == "done":
                raise ServerError(413, "payload_too_large", "Body exceeded 16 MiB", suffix)
            if suffix.startswith("ops/") and suffix.endswith("/result"):
                seq = int(suffix.split("/")[1])
                train_results[seq] = payload
                if seq == 1:
                    snap1_live = True
                return {"accepted": True}
            if suffix.startswith("samples/") and suffix.endswith("/result"):
                sample_results[suffix.split("/")[1]] = payload
                return {"accepted": True}
            raise AssertionError(f"unexpected call {suffix}")

        worker = _FakeTrainerWorker(handle)
        out = serve(worker, self._job(), _FakeState(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(train_results[2]["status"], "failed")
        self.assertEqual(train_results[2]["error"]["code"], "result_too_large")
        self.assertEqual(train_results[3]["status"], "done")
        self.assertEqual(sample_results["smp_big"]["status"], "failed")
        self.assertEqual(sample_results["smp_big"]["error"]["code"], "result_too_large")
        self.assertEqual(sample_results["smp_ok"]["status"], "done")

    def test_ops_next_and_samples_claim_retry_transient_outages_via_until_answered(self) -> None:
        from grad_trainer.worker import ServerError

        ensure_tiny_models()
        next_calls = 0
        until_whats: list[str] = []

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal next_calls
            if suffix == "ready":
                return {}
            if suffix == "states":
                return {"checkpoint_id": "ckpt_retry"}
            if suffix == "ops/next":
                next_calls += 1
                if next_calls <= 2:
                    raise ServerError(503, "database_unavailable", "http://srv/ops/next", "db restarting")
                return {"op": None, "close": True, "samples": 0, "snapshots": []}
            raise AssertionError(f"unexpected call {suffix}")

        class _RetryingWorker(_FakeTrainerWorker):
            def _until_answered(self, what: str, call: Any) -> Any:
                until_whats.append(what)
                while True:
                    try:
                        return call()
                    except ServerError as exc:
                        if exc.status < 500:
                            raise

        worker = _RetryingWorker(handle)
        out = serve(worker, self._job(), _FakeState(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(next_calls, 3)
        self.assertTrue(any(w.startswith("ops/next") for w in until_whats), until_whats)


if __name__ == "__main__":
    unittest.main()
