"""Trainers end to end on the tiny Qwen3 (CPU): a real grad-server, a real TrainerWorker and the
LoraEngine, driven over HTTP the way the SDKs drive them.

create -> forward_backward -> optim_step -> sample -> save_state -> park (a drain, with
pending gradients) -> resume -> optim_step -> export -> close, then: the exported artifact loads
in PEFT and scores like the trainer did, a new trainer resumes from the saved checkpoint, and an
in-process engine running the same ops gets the same losses (so neither the park nor the wire
lost a gradient or an optimizer step).
"""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
from typing import Any
from unittest import mock

from fixtures.live_server import LiveServer, http as _http
from fixtures.tiny_models import QWEN_ID, ensure_tiny_models, torch_available

from grad_trainer.worker import ProtocolClient, TrainerWorker

CHATS = [
    [
        {"role": "user", "content": f"What is {i} plus {i}?"},
        {"role": "assistant", "content": f"It is {2 * i}."},
    ]
    for i in range(4)
]


def call(base: str, path: str, body: Any = None, method: str | None = None) -> tuple[int, Any]:
    try:
        status, raw, _ = _http(f"{base}{path}", method or ("POST" if body is not None else "GET"), body)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")
    return status, json.loads(raw or b"{}")


@unittest.skipUnless(torch_available(), "torch, transformers and peft are not installed")
class TrainerLiveTest(unittest.TestCase):
    def setUp(self) -> None:
        ensure_tiny_models()
        self.server = LiveServer(self)
        self.base = self.server.base
        self.seq = 0
        self.workers: list[threading.Thread] = []

    def worker(self, name: str) -> TrainerWorker:
        worker = TrainerWorker(
            server_url=self.base,
            api_key=self.server.trainer_key,
            worker_id=name,
            workdir=self.server.dir / name,
            kinds=["trainer"],
            gpu=None,
        )
        def poll() -> None:  # like serve_forever: claim until a job comes, then run it
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if worker.run_once() is not None:
                    return
                time.sleep(0.2)

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        self.workers.append(thread)
        return worker

    def close(self, trainer: str) -> None:
        call(self.base, f"/v1/trainers/{trainer}/close", {"abort": True})
        self.status(trainer, "closed")
        self.workers[-1].join(timeout=10)
        self.assertFalse(self.workers[-1].is_alive(), "worker did not exit after closing the trainer")

    def op(self, trainer: str, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        self.seq += 1
        status, op = call(self.base, f"/v1/trainers/{trainer}/{kind}", {"seq": self.seq, **body})
        self.assertEqual(status, 202, op)
        return op

    def wait(self, trainer: str, op: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _, out = call(self.base, f"/v1/trainers/{trainer}/ops/{op['id']}?wait=10")
            if out["status"] in ("done", "failed"):
                if out.get("result") is None and out.get("result_url"):
                    status, raw, _ = _http(out["result_url"])
                    out["result"] = json.loads(raw)
                return out
        self.fail(f"op {op['seq']} did not finish: {out}")

    def status(self, trainer: str, want: str, timeout: float = 60.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _, t = call(self.base, f"/v1/trainers/{trainer}")
            if t["status"] == want:
                return t
            time.sleep(0.2)
        self.fail(f"trainer never became {want}: {t}")

    def test_create_train_sample_park_resume_export_and_resume_from_a_checkpoint(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.losses import CrossEntropy
        from grad_trainer.session import decode, encode

        status, trainer = call(
            self.base,
            "/v1/trainers",
            {"model": QWEN_ID, "max_cost_usd": 1, "adapter": {"rank": 4, "alpha": 8}, "name": "live"},
        )
        self.assertEqual(status, 202, trainer)
        tid = trainer["id"]
        worker = self.worker("w1")

        data = [{"messages": chat} for chat in CHATS]
        fb1 = self.op(tid, "forward_backward", {"data": data, "loss": {"type": "cross_entropy"}})
        # Bad input fails its op, not the trainer; a datum that trains nothing adds nothing.
        bad = self.op(tid, "sample", {"prompts": [{"tokens": encode([5, 10**8], "int32")}], "max_tokens": 2})
        nothing = {"tokens": encode([5, 6, 7], "int32"), "weights": encode([0, 0, 0], "float32")}
        zero = self.op(tid, "forward_backward", {"data": [nothing], "loss": {"type": "cross_entropy"}})
        self.op(tid, "optim_step", {"lr": 5e-2})
        sample = self.op(tid, "sample", {"prompts": [{"messages": CHATS[0][:1]}], "num_samples": 2, "max_tokens": 4, "seed": 1})
        render = self.op(tid, "render", {"data": data[:1]})
        save = self.op(tid, "save_state", {"name": "after-step-1"})
        fb2 = self.op(tid, "forward_backward", {"data": data[:2], "loss": {"type": "cross_entropy"}})

        first = self.wait(tid, fb1)
        self.assertEqual(first["status"], "done", first)
        self.assertGreater(first["result"]["loss"], 0)
        self.assertEqual(first["usage"]["tokens"], first["result"]["metrics"]["tokens"])
        failed = self.wait(tid, bad)
        self.assertEqual((failed["status"], failed["error"]["code"]), ("failed", "invalid_datum"), failed)
        self.assertEqual(self.wait(tid, zero)["result"]["metrics"]["trained_tokens"], 0)
        sampled = self.wait(tid, sample)["result"]["results"][0]
        self.assertEqual(len(sampled["samples"]), 2)
        prompt_tokens = decode(sampled["prompt_tokens"]).tolist()
        rendered = self.wait(tid, render)["result"]["data"][0]
        tokens, weights = decode(rendered["tokens"]), decode(rendered["weights"])
        self.assertEqual(len(tokens), len(weights))
        self.assertEqual(tokens[: len(prompt_tokens) - 3].tolist(), prompt_tokens[: len(prompt_tokens) - 3])
        checkpoint = self.wait(tid, save)["result"]["checkpoint"]
        self.assertEqual(checkpoint["step"], 1)
        self.wait(tid, fb2)  # pending gradients, not stepped

        # A drain parks the trainer with its pending gradients; the next op resumes it.
        worker.request_shutdown(grace_s=60)
        for thread in self.workers:
            thread.join(timeout=60)
        parked = self.status(tid, "parked")
        self.assertIsNotNone(parked["last_checkpoint"])
        step2 = self.op(tid, "optim_step", {"lr": 5e-2})
        self.status(tid, "queued")
        self.worker("w2")
        self.assertFalse(self.wait(tid, step2)["result"]["skipped"])
        scored = self.op(tid, "forward_backward", {"data": data, "loss": {"type": "cross_entropy"}})
        after = self.wait(tid, scored)["result"]["loss"]
        probe = {"tokens": rendered["tokens"]}
        fwd = self.op(tid, "forward", {"data": [probe]})
        logprobs = decode(self.wait(tid, fwd)["result"]["logprobs"][0])
        exported = self.wait(tid, self.op(tid, "export", {"name": "live-lora"}))
        self.assertEqual(exported["status"], "done", exported)
        artifact = exported["result"]["artifact"]
        self.assertEqual((artifact["format"], artifact["provenance"]["source"]), ("peft_lora", "trainer"))
        status, closed = call(self.base, f"/v1/trainers/{tid}/close", {})
        self.status(tid, "closed")
        _, final = call(self.base, f"/v1/trainers/{tid}")
        self.assertEqual(final["step"], 2)
        self.assertGreater(final["usage"]["cost_usd"], 0)

        # The same ops in process: the same losses, so nothing was lost on the wire or the park.
        ref = LoraEngine.load(QWEN_ID, {"kind": "lora", "rank": 4, "alpha": 8}, device=torch.device("cpu"), seed=0)
        datums = [ref.render(chat)[0] for chat in CHATS]
        self.assertAlmostEqual(ref.forward_backward(datums, CrossEntropy())["loss"], first["result"]["loss"], places=5)
        ref.optim_step(AdamW(lr=5e-2))
        ref.forward_backward(datums[:2], CrossEntropy())
        ref.optim_step(AdamW(lr=5e-2))
        self.assertAlmostEqual(ref.forward_backward(datums, CrossEntropy(), backward=False)["loss"], after, places=5)

        # The exported artifact loads in PEFT and scores like the trainer did.
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        from grad_trainer.bundles import extract_bundle

        _, blob, _ = _http(f"{self.base}/v1/artifacts/{artifact['id']}/download")
        archive = self.server.dir / "export.grad.tar.gz"
        archive.write_bytes(blob)
        extract_bundle(archive, self.server.dir / "export")
        base_model = AutoModelForCausalLM.from_pretrained(str(ensure_tiny_models()[QWEN_ID]), dtype=torch.float32)
        peft = PeftModel.from_pretrained(base_model, str(self.server.dir / "export")).eval()
        ids = torch.tensor([tokens.tolist()])
        with torch.no_grad():
            lp = torch.log_softmax(peft(input_ids=ids).logits.float(), -1)[0, :-1].gather(-1, ids[0, 1:, None]).squeeze(-1)
        np.testing.assert_allclose(lp.numpy(), logprobs[1:], atol=1e-4)

        # A new trainer resumes the step-1 checkpoint: its weights, optimizer and step.
        status, resumed = call(self.base, "/v1/trainers", {"from_checkpoint": checkpoint["id"], "max_cost_usd": 1})
        self.assertEqual(status, 202, resumed)
        self.assertEqual(resumed["step"], 1)
        self.seq = 0
        self.worker("w3")
        again = self.wait(resumed["id"], self.op(resumed["id"], "forward", {"data": [probe]}))
        self.assertEqual(again["status"], "done", again)
        self.close(resumed["id"])

    def test_shutdown_during_claim_or_load_preserves_queued_work(self) -> None:
        status, trainer = call(self.base, "/v1/trainers", {"model": QWEN_ID, "max_cost_usd": 1})
        self.assertEqual(status, 202, trainer)
        tid = trainer["id"]
        op = self.op(tid, "forward", {"data": [{"messages": CHATS[0]}]})
        # The first drain overtakes a claim. The second arrives after
        # model loading but before the worker announces readiness.
        early = TrainerWorker(
            server_url=self.base, api_key=self.server.trainer_key, worker_id="early",
            workdir=self.server.dir / "early", kinds=["trainer"], gpu=None,
        )
        claim = early.claim

        def interrupted():
            job = claim()
            early.request_shutdown(grace_s=0)
            return job

        with mock.patch.object(early, "claim", side_effect=interrupted):
            self.assertEqual(early.run_once()["status"], "queued")
        _, saved = call(self.base, f"/v1/trainers/{tid}")
        self.assertEqual((saved["status"], saved["pending_ops"]), ("queued", 1))

        worker = TrainerWorker(
            server_url=self.base, api_key=self.server.trainer_key, worker_id="draining",
            workdir=self.server.dir / "draining", kinds=["trainer"], gpu=None,
        )

        def drain_before_ready():
            worker.request_shutdown()
            return {"template_revision": "v1", "stop_token_ids": [0]}

        with mock.patch("grad_trainer.session._LanguageSession.ready", side_effect=drain_before_ready):
            self.assertEqual(worker.run_once()["status"], "queued")
        _, saved = call(self.base, f"/v1/trainers/{tid}")
        self.assertEqual((saved["status"], saved["usage"]["tokens"]), ("queued", 0))
        self.worker("replacement")
        done = self.wait(tid, op)
        self.assertEqual(done["status"], "done", done)
        self.close(tid)

    def test_close_during_claim_finishes_without_a_replacement(self) -> None:
        status, trainer = call(self.base, "/v1/trainers", {"model": QWEN_ID, "max_cost_usd": 1})
        self.assertEqual(status, 202, trainer)
        tid = trainer["id"]
        worker = TrainerWorker(
            server_url=self.base, api_key=self.server.trainer_key, worker_id="early",
            workdir=self.server.dir / "early", kinds=["trainer"], gpu=None,
        )
        claim = worker.claim

        def interrupted():
            job = claim()
            _, closing = call(self.base, f"/v1/trainers/{tid}/close", {"abort": False})
            self.assertTrue(closing["closing"])
            worker.request_shutdown()
            return job

        with mock.patch.object(worker, "claim", side_effect=interrupted):
            self.assertEqual(worker.run_once()["status"], "completed")
        _, saved = call(self.base, f"/v1/trainers/{tid}")
        self.assertEqual(saved["status"], "closed")

    def test_uncheckpointed_hand_back_after_ready_still_fails_the_session(self) -> None:
        status, trainer = call(self.base, "/v1/trainers", {"model": QWEN_ID, "max_cost_usd": 1})
        self.assertEqual(status, 202, trainer)
        tid = trainer["id"]
        op = self.op(tid, "forward", {"data": [{"messages": CHATS[0]}]})
        worker = TrainerWorker(
            server_url=self.base, api_key=self.server.trainer_key, worker_id="ready",
            workdir=self.server.dir / "ready", kinds=["trainer"], gpu=None,
        )

        def no_checkpoint(worker, job, state, job_dir):
            worker._post(state, "ready", {"template_revision": "v1", "stop_token_ids": [0]})
            return worker._hand_back(state)

        with mock.patch("grad_trainer.session.serve", side_effect=no_checkpoint):
            self.assertEqual(worker.run_once()["status"], "failed")
        self.assertEqual(self.wait(tid, op)["status"], "failed")

    def test_a_drain_mid_op_requeues_it_and_loses_nothing(self) -> None:
        status, trainer = call(self.base, "/v1/trainers", {"model": QWEN_ID, "max_cost_usd": 1, "adapter": {"rank": 4, "alpha": 8}})
        tid = trainer["id"]
        worker = self.worker("d1")
        # A long sample: every decode step checks for the drain.
        long = self.op(
            tid, "sample", {"prompts": [{"messages": CHATS[0][:1]}] * 8, "num_samples": 32, "max_tokens": 480, "stop": [], "seed": 3}
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            _, op = call(self.base, f"/v1/trainers/{tid}/ops/{long['id']}")
            if op["status"] == "running":
                break
            time.sleep(0.05)
        worker.request_shutdown(grace_s=60)
        self.workers[-1].join(timeout=60)
        _, op = call(self.base, f"/v1/trainers/{tid}/ops/{long['id']}")
        self.assertEqual(op["status"], "queued", op)  # stopped mid-op, put back, nothing billed
        _, t = call(self.base, f"/v1/trainers/{tid}")
        self.assertEqual((t["status"], t["usage"]["tokens"]), ("queued", 0))
        self.worker("d2")
        done = self.wait(tid, long, timeout=300)
        self.assertEqual(done["status"], "done", done)
        samples = done["result"]["results"]
        self.assertEqual([len(r["samples"]) for r in samples], [32] * 8)
        _, t = call(self.base, f"/v1/trainers/{tid}")
        self.assertEqual(t["usage"]["tokens"], done["usage"]["tokens"])  # billed once
        self.close(tid)

    def test_killing_the_worker_mid_op_fails_the_trainer_loudly(self) -> None:
        import os
        import signal
        import subprocess
        import sys

        status, trainer = call(
            self.base,
            "/v1/trainers",
            {"model": QWEN_ID, "max_cost_usd": 1, "adapter": {"rank": 4, "alpha": 8}, "autosave_every": 1},
        )
        tid = trainer["id"]
        proc = subprocess.Popen(
            [sys.executable, "-m", "grad_trainer.worker"],
            env={
                **os.environ,
                **self.server.worker_env,
                "GRAD_WORKER_ID": "k1",
                "GRAD_WORKDIR": str(self.server.dir / "k1"),
                "GRAD_WORKER_KINDS": "trainer",
                "GRAD_WORKER_GPU": "none",
                "GRAD_LEASE_SECONDS": "30",
            },
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        data = [{"messages": chat} for chat in CHATS]
        self.wait(tid, self.op(tid, "forward_backward", {"data": data, "loss": {"type": "cross_entropy"}}))
        self.wait(tid, self.op(tid, "optim_step", {"lr": 1e-2}))  # autosaved at step 1
        pending = self.op(tid, "forward_backward", {"data": data, "loss": {"type": "cross_entropy"}})  # pending gradients
        long = self.op(tid, "sample", {"prompts": [{"messages": CHATS[0][:1]}] * 8, "max_tokens": 400, "stop": []})
        self.op(tid, "optim_step", {"lr": 1e-2})
        # The worker prefetches op N+1 while op N runs, so the sample can read "running" before
        # seq 3's result is in: wait for that first.
        self.wait(tid, pending)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            _, op = call(self.base, f"/v1/trainers/{tid}/ops/{long['id']}")
            if op["status"] == "running":
                break
            time.sleep(0.1)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        # Expiry must fail the trainer even if no replacement worker polls.
        t = self.status(tid, "failed", timeout=120)
        self.assertIn(t["last_checkpoint"], t["error"])
        _, ops = call(self.base, f"/v1/trainers/{tid}/ops")
        by_seq = {o["seq"]: o for o in ops["data"]}
        self.assertEqual([by_seq[s]["status"] for s in (1, 2, 3)], ["done", "done", "done"], [by_seq[s].get("error") for s in (1, 2, 3)])
        for s in (4, 5):
            self.assertEqual(by_seq[s]["error"]["code"], "trainer_lost", by_seq[s])
        self.assertEqual(by_seq[5]["error"]["checkpoint_id"], t["last_checkpoint"])
        self.assertEqual(by_seq[5]["error"]["step"], 1)
        self.assertEqual(by_seq[5]["error"]["last_applied_seq"], 2)
        # Nothing replays: no attempt 2 of a lost trainer.
        poll = ProtocolClient(self.base, self.server.trainer_key)
        claim = poll.post_json("/v1/trainer-jobs/claim", {"worker_id": "poll", "kinds": ["trainer"]})
        self.assertIsNone(claim["job"])

    def test_snapshots_sample_lane_drain_and_utilization(self) -> None:
        """Design p7 §4.1 & §8: snapshot -> train steps -> sample-lane batching & ops/wait ->
        drain mid-sample-batch requeues it and parks with the live snapshot -> resumed worker
        reproduces the snapshot's seeded tokens bitwise, and utilization reports both lanes."""
        from grad_trainer.session import decode

        status, trainer = call(
            self.base,
            "/v1/trainers",
            {"model": QWEN_ID, "max_cost_usd": 1, "adapter": {"rank": 4, "alpha": 8}, "name": "lanes"},
        )
        self.assertEqual(status, 202, trainer)
        tid = trainer["id"]
        w1 = self.worker("l1")

        # Snapshot at step 0, then take a step so live weights diverge from snapshot 1.
        snap_op = self.op(tid, "snapshot", {})
        self.assertEqual(self.wait(tid, snap_op)["status"], "done")
        data = [{"messages": chat} for chat in CHATS[:2]]
        self.wait(tid, self.op(tid, "forward_backward", {"data": data, "loss": {"type": "cross_entropy"}}))
        self.wait(tid, self.op(tid, "optim_step", {"lr": 5e-2}))

        # Seeded reference sample from snapshot 1 before draining.
        st, ref_op = call(
            self.base,
            f"/v1/trainers/{tid}/snapshots/1/sample",
            {"prompts": [{"messages": CHATS[0][:1]}], "num_samples": 1, "max_tokens": 10, "seed": 7, "stop": [], "request_key": "ref-1"},
        )
        self.assertEqual(st, 202, ref_op)
        # Two unseeded ops that batch together on the sample lane, waited on with ops/wait.
        st1, b1 = call(
            self.base,
            f"/v1/trainers/{tid}/snapshots/1/sample",
            {"prompts": [{"messages": CHATS[0][:1]}], "num_samples": 1, "max_tokens": 6, "request_key": "batch-1"},
        )
        st2, b2 = call(
            self.base,
            f"/v1/trainers/{tid}/snapshots/1/sample",
            {"prompts": [{"messages": CHATS[1][:1]}], "num_samples": 1, "max_tokens": 6, "request_key": "batch-2"},
        )
        self.assertEqual((st1, st2), (202, 202))
        ref_done = self.wait(tid, ref_op)
        self.assertEqual(ref_done["status"], "done", ref_done)
        ref_tokens = decode(ref_done["result"]["results"][0]["samples"][0]["tokens"]).tolist()

        # ops/wait returns finished sample-lane ops.
        done_ids: set[str] = set()
        deadline = time.monotonic() + 60
        while len(done_ids) < 2 and time.monotonic() < deadline:
            ws, wbody = call(self.base, f"/v1/trainers/{tid}/ops/wait", {"ids": [b1["id"], b2["id"]], "wait_s": 5})
            self.assertEqual(ws, 200, wbody)
            for item in wbody["data"]:
                self.assertEqual(item["status"], "done", item)
                done_ids.add(item["id"])
        self.assertEqual(done_ids, {b1["id"], b2["id"]})

        # Start a long sample-lane op on snapshot 1, drain mid-batch -> requeued & parked with snapshot 1.
        st_long, long_smp = call(
            self.base,
            f"/v1/trainers/{tid}/snapshots/1/sample",
            {"prompts": [{"messages": CHATS[0][:1]}] * 8, "num_samples": 16, "max_tokens": 300, "stop": [], "request_key": "drain-long"},
        )
        self.assertEqual(st_long, 202, long_smp)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            _, cur = call(self.base, f"/v1/trainers/{tid}/ops/{long_smp['id']}")
            if cur["status"] == "running":
                break
            time.sleep(0.05)
        w1.request_shutdown(grace_s=60)
        self.workers[-1].join(timeout=60)

        _, after_drain = call(self.base, f"/v1/trainers/{tid}/ops/{long_smp['id']}")
        self.assertEqual(after_drain["status"], "queued", after_drain)
        _, snaps = call(self.base, f"/v1/trainers/{tid}/snapshots")
        self.assertEqual([s["seq"] for s in snaps["data"]], [1])

        # Resume on a second worker: snapshot 1 is restored from the park bundle and reproduces ref_tokens bitwise.
        self.worker("l2")
        st_after, after_op = call(
            self.base,
            f"/v1/trainers/{tid}/snapshots/1/sample",
            {"prompts": [{"messages": CHATS[0][:1]}], "num_samples": 1, "max_tokens": 10, "seed": 7, "stop": [], "request_key": "ref-after"},
        )
        self.assertEqual(st_after, 202, after_op)
        after_done = self.wait(tid, after_op, timeout=180)
        self.assertEqual(after_done["status"], "done", after_done)
        self.assertEqual(decode(after_done["result"]["results"][0]["samples"][0]["tokens"]).tolist(), ref_tokens)
        long_done = self.wait(tid, long_smp, timeout=180)
        self.assertEqual(long_done["status"], "done", long_done)

        _, final = call(self.base, f"/v1/trainers/{tid}")
        util = final["utilization"]
        self.assertGreaterEqual(util["train_s"], 0.0)
        self.assertGreater(util["sample_s"], 0.0)
        self.assertGreater(util["ready_s"], 0.0)
        self.close(tid)
