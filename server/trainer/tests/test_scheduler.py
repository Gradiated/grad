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
from grad_trainer.worker import ServerError, _JobState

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


def _trainer_state() -> _JobState:
    return _JobState(job_id="trn_sched", attempt=1, kind="trainer")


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
        claim_budgets: list[int] = []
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
                claim_budgets.append(int(payload["max_tokens"]))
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
        state = _trainer_state()
        with mock.patch.object(TokenizerRenderer, "prepare", spy_prepare):
            out = serve(worker, self._job(), state, self.tmpdir())

        self.assertEqual(out["status"], "completed")
        # Seq 1 (snapshot) runs first; then seq 2 (train) alternates with sample batch 1,
        # then seq 3 (train) alternates with sample batch 2.
        self.assertEqual(events[0], "train:1")
        self.assertIn("sample_batch:3", events)
        self.assertIn("sample_batch:1", events)
        self.assertLess(events.index("sample_batch:3"), events.index("train:3"))
        # Claim budget scales for server chatTokenBound byte-vs-token overestimation.
        self.assertTrue(claim_budgets and all(b >= 4 * 4 * 512 for b in claim_budgets), claim_budgets)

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
        out = serve(worker, self._job(), _trainer_state(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(train_results[2]["status"], "failed")
        self.assertEqual(train_results[2]["error"]["code"], "result_too_large")
        self.assertEqual(train_results[3]["status"], "done")
        self.assertEqual(sample_results["smp_big"]["status"], "failed")
        self.assertEqual(sample_results["smp_big"]["error"]["code"], "result_too_large")
        self.assertEqual(sample_results["smp_ok"]["status"], "done")

    def test_ops_next_and_samples_claim_retry_transient_outages_via_until_answered(self) -> None:
        from grad_trainer.worker import ServerError, _JobState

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
        out = serve(worker, self._job(), _trainer_state(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(next_calls, 3)
        self.assertTrue(any(w.startswith("ops/next") for w in until_whats), until_whats)

    def test_sample_batch_isolates_oversized_chat_and_bad_vocab_prompts_from_healthy_siblings(self) -> None:
        """One op with an out-of-vocab token id or an oversized chat prompt inside a claimed sample
        batch must fail ONLY that op (invalid_datum) without poisoning healthy sibling ops."""
        from grad_trainer.sampler import HFSampler
        from grad_trainer.session import Session

        ensure_tiny_models()
        train_queue = [{"seq": 1, "type": "snapshot", "request": {}}]
        # max_seq_len=256 in _job(); a 300-word chat exceeds 256 tokens, and token 999999 is OOV.
        sample_batch = [
            {"id": "smp_trigger", "snapshot_seq": 1, "request": {"prompts": [{"tokens": encode([5] * 220, "int32")}], "max_tokens": 5}},
            {"id": "smp_good_1", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[0][:1]}], "max_tokens": 4, "num_samples": 1}},
            {"id": "smp_before_shrink", "snapshot_seq": 1, "request": {"prompts": [{"tokens": encode([5] * 200, "int32")}], "max_tokens": 4}},
            {"id": "smp_oov", "snapshot_seq": 1, "request": {"prompts": [{"tokens": encode([5, 999999], "int32")}], "max_tokens": 4, "num_samples": 1}},
            {
                "id": "smp_long_chat",
                "snapshot_seq": 1,
                "request": {"prompts": [{"messages": [{"role": "user", "content": "word " * 400}]}], "max_tokens": 4, "num_samples": 1},
            },
            {"id": "smp_good_2", "snapshot_seq": 1, "request": {"prompts": [{"messages": CHATS[1][:1]}], "max_tokens": 4, "num_samples": 1}},
        ]
        sample_results: dict[str, dict[str, Any]] = {}
        snap1_live = False

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal snap1_live
            if suffix == "ready":
                return {}
            if suffix == "states":
                return {"checkpoint_id": "ckpt_iso", "step": payload["step"]}
            if suffix == "ops/next":
                after = int(payload["after_seq"])
                op = next((o for o in train_queue if o["seq"] == after + 1), None)
                samples = len(sample_batch) if snap1_live else 0
                return {"op": op, "close": op is None and samples == 0, "samples": samples, "snapshots": [1]}
            if suffix == "samples/claim":
                ops = list(sample_batch)
                sample_batch.clear()
                return {"ops": ops}
            if suffix.startswith("ops/") and suffix.endswith("/result"):
                if int(suffix.split("/")[1]) == 1:
                    snap1_live = True
                return {"accepted": True}
            if suffix.startswith("samples/") and suffix.endswith("/result"):
                sample_results[suffix.split("/")[1]] = payload
                return {"accepted": True}
            raise AssertionError(f"unexpected call {suffix}")

        # Emulate strict vLLM recovering at 128 after the 200-token op has
        # already passed validation. The two shorter requests must still run.
        sample_batch_fn = Session.sample_batch

        def shrink_on_first_group(session: Session, snapshot_seq: int, requests: Any, **kwargs: Any) -> Any:
            if requests[0]["max_tokens"] == 5:
                session.engine._sampler.max_model_len = 128
            return sample_batch_fn(session, snapshot_seq, requests, **kwargs)

        worker = _FakeTrainerWorker(handle)
        with mock.patch.object(HFSampler, "strict", True, create=True), mock.patch.object(
            HFSampler, "max_model_len", 256, create=True
        ), mock.patch.object(Session, "sample_batch", shrink_on_first_group):
            out = serve(worker, self._job(), _trainer_state(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(sample_results["smp_good_1"]["status"], "done", sample_results["smp_good_1"])
        self.assertEqual(sample_results["smp_good_2"]["status"], "done", sample_results["smp_good_2"])
        for op_id in ("smp_before_shrink", "smp_trigger"):
            self.assertEqual(sample_results[op_id]["status"], "failed")
            self.assertIn("128", sample_results[op_id]["error"]["message"])
        self.assertEqual(sample_results["smp_oov"]["status"], "failed")
        self.assertEqual(sample_results["smp_oov"]["error"]["code"], "invalid_datum")
        self.assertEqual(sample_results["smp_long_chat"]["status"], "failed")
        self.assertEqual(sample_results["smp_long_chat"]["error"]["code"], "invalid_datum")

    def test_sample_batches_account_for_media_and_full_prompt_scoring(self) -> None:
        from grad_trainer.multimodal import MediaItem
        from grad_trainer.session import _QueuedSample, _next_sample_batch

        image = MediaItem("image", "image/png", b"abc")
        prompts = [([5], False, (image, image))]
        first = _QueuedSample({}, {"prompts": [{"tokens": []}]}, prompts, (), 3)
        second = _QueuedSample({}, {"prompts": [{"continue": {}}]}, prompts, (), 2)
        small = _QueuedSample({}, {"prompts": [{"tokens": []}]}, [([5], False, ())], (), 3)
        with mock.patch("grad_trainer.session.MAX_MEDIA_BYTES_PER_OP", 10):
            self.assertEqual(_next_sample_batch([first, second, small], 128, 256), [first, small])

        mixed = _QueuedSample(
            {}, {"prompts": [{"continue": {}}, {"continue": {}}], "prompt_logprobs": True},
            [([5], False, ()), ([5] * 128, False, ())], (), 2,
        )
        small.request["prompt_logprobs"] = True
        self.assertEqual(_next_sample_batch([small, mixed], 128, 256), [small])
        self.assertEqual(_next_sample_batch([mixed, small], 128, 256), [mixed])
        self.assertEqual(_next_sample_batch([mixed, small], 256, 256), [mixed, small])
        # Past the trainer limit there is no PyTorch scoring pass to isolate.
        mixed.prompts[1] = ([5] * 257, False, ())
        self.assertEqual(_next_sample_batch([mixed, small], 128, 256), [mixed, small])

    def test_stalled_continuation_runs_after_claimed_requests_that_fit(self) -> None:
        from grad_trainer.sampler import HFSampler
        from grad_trainer.session import Session

        ensure_tiny_models()
        ops = [
            {"id": "score", "snapshot_seq": 1, "request": {
                "prompts": [{"tokens": encode([5] * 8, "int32")}], "max_tokens": 0, "prompt_logprobs": True,
            }},
            {"id": "short", "snapshot_seq": 1, "request": {"prompts": [{"continue": {"size": 20}}], "max_tokens": 2}},
            {"id": "stalled", "snapshot_seq": 1, "request": {"prompts": [{"continue": {"size": 150}}], "max_tokens": 2}},
            {"id": "second", "snapshot_seq": 1, "request": {"prompts": [{"continue": {"size": 40}}], "max_tokens": 2}},
            {"id": "chat", "snapshot_seq": 1, "request": {
                "prompts": [{"messages": [], "size": 126}, {"messages": [], "size": 20}], "max_tokens": 4,
            }},
            {"id": "other", "snapshot_seq": 1, "request": {"prompts": [{"tokens": encode([5] * 9, "int32")}], "max_tokens": 3}},
            {"id": "last_chat", "snapshot_seq": 1, "request": {
                "prompts": [{"messages": [], "size": 126}], "max_tokens": 6,
            }},
            {"id": "full", "snapshot_seq": 1, "request": {"prompts": [{"continue": {"size": 256}}], "max_tokens": 2}},
            {"id": "full_score", "snapshot_seq": 1, "request": {
                "prompts": [{"continue": {"size": 256}}], "max_tokens": 2, "prompt_logprobs": True,
            }},
            {"id": "last_score", "snapshot_seq": 1, "request": {
                "prompts": [{"tokens": encode([5] * 8, "int32")}], "max_tokens": 0, "prompt_logprobs": True,
                "temperature": 0.5,
            }},
        ]
        results: dict[str, str] = {}
        events: list[str] = []

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            if suffix == "ready":
                return {}
            if suffix == "ops/next":
                return {"op": None, "close": not ops, "samples": len(ops), "snapshots": [1]}
            if suffix == "samples/claim":
                claimed = list(ops)
                ops.clear()
                return {"ops": claimed}
            if suffix.startswith("samples/") and suffix.endswith("/result"):
                results[suffix.split("/")[1]] = payload["status"]
                return {"accepted": True}
            raise AssertionError(suffix)

        render = Session.prompt
        sample = HFSampler.sample_many
        dispatch = Session.sample_batch

        def prompt(session: Session, wire: Any, **kwargs: Any) -> Any:
            if "continue" in wire:
                return [5] * wire["continue"]["size"], False, ()
            if "size" in wire:
                return [5] * wire["size"], False, ()
            return render(session, wire, **kwargs)

        def score_first(session: Session, snapshot_seq: int, requests: Any, **kwargs: Any) -> Any:
            if requests[0].get("prompt_logprobs"):
                events.append("score" if requests[0]["max_tokens"] == 0 else "full_score")
            return dispatch(session, snapshot_seq, requests, **kwargs)

        def ready(sampler: Any) -> bool:
            if not sampler.worker_ready:
                events.append("profile")
                sampler.max_model_len = 128
                sampler.worker_ready = True
            return True

        def capacity(sampler: Any, required: int, preferred: int) -> None:
            if preferred == 132:
                sampler.max_model_len = 132
            elif max(required, preferred) > sampler.max_model_len:
                events.append("growth")
                raise RuntimeError("restart failed")

        def generate(sampler: Any, items: Any, **kwargs: Any) -> Any:
            events.append(f"generate {[item.max_tokens for item in items]}")
            return sample(sampler, items, **kwargs)

        with mock.patch.object(Session, "prompt", prompt), mock.patch.object(
            Session, "sample_batch", score_first
        ), mock.patch.object(HFSampler, "strict", True, create=True), mock.patch.object(
            HFSampler, "worker_ready", False, create=True
        ), mock.patch.object(HFSampler, "ensure_ready", ready, create=True), mock.patch.object(
            HFSampler, "max_model_len", 192, create=True
        ), mock.patch.object(HFSampler, "ensure_capacity", capacity, create=True), mock.patch.object(
            HFSampler, "sample_many", generate
        ):
            job = self._job()
            job["trainer"]["mode"] = "sample"
            serve(_FakeTrainerWorker(handle), job, _trainer_state(), self.tmpdir())
        # Drain all scores while PyTorch is resident. The raw request
        # protects the cache for the first chat. The last chat can grow
        # even though a full continuation is still queued.
        self.assertEqual(events, [
            "score", "full_score", "score", "profile", "generate [2, 2]", "generate [2, 4]",
            "generate [3]", "generate [6]", "growth",
        ])
        self.assertEqual(results, {
            "score": "done", "stalled": "failed", "short": "done", "second": "done", "chat": "done", "other": "done",
            "last_chat": "done", "full": "done", "full_score": "done", "last_score": "done",
        })

    def test_background_result_post_error_surfaces_promptly_without_burning_remaining_ops(self) -> None:
        """A fatal error in the background result poster (e.g. non-413 ServerError) must surface
        on the next loop iteration instead of silently running the rest of a long queue."""
        ensure_tiny_models()
        train_queue = [{"seq": i, "type": "render", "request": {"data": [{"messages": CHATS[0]}]}} for i in range(1, 21)]
        ops_taken: list[int] = []
        result_done = threading.Event()

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            if suffix == "ready":
                return {}
            if suffix == "ops/next":
                after = int(payload["after_seq"])
                if after >= 2:
                    # Wait briefly so seq 1's background POST has completed before seq 3 is handed out.
                    result_done.wait(timeout=2.0)
                op = next((o for o in train_queue if o["seq"] == after + 1), None)
                if op:
                    ops_taken.append(int(op["seq"]))
                return {"op": op, "close": op is None, "samples": 0, "snapshots": []}
            if suffix == "ops/1/result":
                result_done.set()
                raise ServerError(409, "op_out_of_order", "http://srv/ops/1/result", "seq mismatch")
            if suffix.startswith("ops/") and suffix.endswith("/result"):
                return {"accepted": True}
            raise AssertionError(f"unexpected call {suffix}")

        worker = _FakeTrainerWorker(handle)
        with self.assertRaises(ServerError):
            serve(worker, self._job(), _trainer_state(), self.tmpdir())
        # Must abort quickly after seq 1's POST fails, never draining all 20 ops.
        self.assertLess(len(ops_taken), 10, f"worker kept burning ops after fatal result error: {ops_taken}")

    def test_prefetch_thread_uses_dedicated_tokenizer_instance(self) -> None:
        """The grad-op-fetch prefetch thread must not share LoraEngine's tokenizer instance with
        the main thread's sample/decode calls (Rust PreTrainedTokenizerFast is not thread-safe)."""
        ensure_tiny_models()
        prefetch_tok_ids: list[int] = []
        engine_tok_ids: list[int] = []
        train_queue = [{"seq": 1, "type": "render", "request": {"data": [{"messages": CHATS[0]}]}}]

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            if suffix == "ready":
                return {}
            if suffix == "states":
                return {"checkpoint_id": "ckpt_tok", "step": payload["step"]}
            if suffix == "ops/next":
                after = int(payload["after_seq"])
                op = next((o for o in train_queue if o["seq"] == after + 1), None)
                return {"op": op, "close": op is None, "samples": 0, "snapshots": []}
            if suffix.startswith("ops/") and suffix.endswith("/result"):
                return {"accepted": True}
            raise AssertionError(f"unexpected call {suffix}")

        orig_prepare = TokenizerRenderer.prepare
        from grad_trainer.session import Session

        orig_init = Session.__init__

        def spy_init(self_s: Session, eng: Any, **kw: Any) -> None:
            orig_init(self_s, eng, **kw)
            engine_tok_ids.append(id(eng.tokenizer))

        def spy_prepare(self_r: TokenizerRenderer, op_type: str, request: dict[str, Any]) -> Any:
            prefetch_tok_ids.append(id(self_r.tokenizer))
            return orig_prepare(self_r, op_type, request)

        with mock.patch.object(Session, "__init__", spy_init), mock.patch.object(TokenizerRenderer, "prepare", spy_prepare):
            out = serve(_FakeTrainerWorker(handle), self._job(), _trainer_state(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertTrue(prefetch_tok_ids and engine_tok_ids)
        self.assertNotEqual(prefetch_tok_ids[0], engine_tok_ids[0])

    def test_lane_fairness_under_simultaneous_train_and_sample_flood(self) -> None:
        """With many ops queued on both lanes, serve() strictly alternates 1:1 (neither lane starved)."""
        ensure_tiny_models()
        train_queue = [
            {"seq": 1, "type": "snapshot", "request": {}},
            *[{"seq": i, "type": "render", "request": {"data": [{"messages": CHATS[0]}]}} for i in range(2, 7)],
        ]
        sample_batches = [
            [{"id": f"smp_{i}", "snapshot_seq": 1, "request": {"prompts": [{"tokens": encode([5, 6], "int32")}], "max_tokens": 2, "num_samples": 1}}]
            for i in range(5)
        ]
        order: list[str] = []
        snap1_live = False

        def handle(suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal snap1_live
            if suffix == "ready":
                return {}
            if suffix == "states":
                return {"checkpoint_id": "ckpt_fair", "step": payload["step"]}
            if suffix == "ops/next":
                after = int(payload["after_seq"])
                op = next((o for o in train_queue if o["seq"] == after + 1), None)
                samples = len(sample_batches) if snap1_live else 0
                return {"op": op, "close": op is None and samples == 0, "samples": samples, "snapshots": [1]}
            if suffix == "samples/claim":
                batch = sample_batches.pop(0) if sample_batches else []
                if batch:
                    order.append("S")
                return {"ops": batch}
            if suffix.startswith("ops/") and suffix.endswith("/result"):
                seq = int(suffix.split("/")[1])
                if seq == 1:
                    snap1_live = True
                return {"accepted": True}
            if suffix.startswith("samples/") and suffix.endswith("/result"):
                return {"accepted": True}
            raise AssertionError(f"unexpected call {suffix}")

        # Render results are posted asynchronously. Record dispatch on the
        # scheduler thread alongside sample claims, regardless of network lag.
        from grad_trainer.session import Session

        run = Session.run

        def record_run(session: Session, op_type: str, request: dict[str, Any], **kwargs: Any) -> Any:
            if op_type == "render":
                order.append("T")
            return run(session, op_type, request, **kwargs)

        with mock.patch.object(Session, "run", record_run):
            out = serve(_FakeTrainerWorker(handle), self._job(), _trainer_state(), self.tmpdir())
        self.assertEqual(out["status"], "completed")
        self.assertEqual(order.count("T"), 5)
        self.assertEqual(order.count("S"), 5)
        # Never runs more than 2 of one lane in a row (strict alternation once both lanes are active).
        self.assertNotIn("TTT", "".join(order))
        self.assertNotIn("SSS", "".join(order))


if __name__ == "__main__":
    unittest.main()
