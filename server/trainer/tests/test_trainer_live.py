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

from fixtures.live_server import LiveServer, http as _http
from fixtures.tiny_models import QWEN_ID, ensure_tiny_models, torch_available

from grad_trainer.worker import TrainerWorker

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
        call(self.base, f"/v1/trainers/{resumed['id']}/close", {"abort": True})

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
        call(self.base, f"/v1/trainers/{tid}/close", {"abort": True})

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
        script = (
            "import sys; from grad_trainer.worker import TrainerWorker; "
            f"TrainerWorker(server_url={self.base!r}, worker_id='k1', workdir=sys.argv[1], kinds=['trainer'], gpu=None, lease_seconds=30).run_once()"
        )
        proc = subprocess.Popen([sys.executable, "-c", script, str(self.server.dir / "k1")], env=dict(os.environ))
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
        # The lease runs out (30 s + a third); a claim poll reaps it.
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            call(self.base, "/v1/trainer-jobs/claim", {"worker_id": "poll", "kinds": ["import"]})
            _, t = call(self.base, f"/v1/trainers/{tid}")
            if t["status"] == "failed":
                break
            time.sleep(2)
        self.assertEqual(t["status"], "failed", t)
        self.assertIn(t["last_checkpoint"], t["error"])
        _, ops = call(self.base, f"/v1/trainers/{tid}/ops")
        by_seq = {o["seq"]: o for o in ops["data"]}
        self.assertEqual([by_seq[s]["status"] for s in (1, 2, 3)], ["done", "done", "done"], [by_seq[s].get("error") for s in (1, 2, 3)])
        for s in (4, 5):
            self.assertEqual(by_seq[s]["error"]["code"], "trainer_lost", by_seq[s])
        self.assertEqual(by_seq[5]["error"]["checkpoint_id"], t["last_checkpoint"])
        self.assertEqual(by_seq[5]["error"]["step"], 1)
        # Nothing replays: no attempt 2 of a lost trainer.
        _, claim = call(self.base, "/v1/trainer-jobs/claim", {"worker_id": "poll", "kinds": ["trainer"]})
        self.assertIsNone(claim["job"])
