"""Shared trainer fixture (tests/fixtures/wire/trainer-parity.json), replayed by every SDK.

Each call is built idiomatically and must send exactly the fixture's request; the fixture's
ops must decode to its ``expect`` values.
"""

from __future__ import annotations

import unittest
from collections.abc import Callable
from typing import Any

from _fakes import fixture, json_reply, make_client

import grad
from grad import Datum, Record, losses, optim
from grad import trainers as tr

PARITY = fixture("trainer-parity.json")
TRAINER = PARITY["trainer"]
CHAT = [{"role": "user", "content": "What is 2 plus 2?"}, {"role": "assistant", "content": "It is 4."}]


def values(x: Any) -> Any:
    return tr._values(x) if not isinstance(x, (str, int, float, bool, type(None))) else x


class TrainerParity(unittest.TestCase):
    def client(self) -> tuple[grad.Grad, Any]:
        def answer(sent: Any) -> Any:
            if sent.path.endswith("/close") or sent.path == "/v1/trainers" and sent.method == "POST":
                return json_reply(TRAINER, 202)
            if sent.method == "GET" and sent.path == "/v1/trainers":
                return json_reply({"data": [TRAINER], "next_cursor": None})
            op_type = sent.path.rsplit("/", 1)[1]
            return json_reply({**PARITY["ops"]["forward_backward"], "type": op_type, "seq": sent.json["seq"], "status": "queued", "result": None}, 202)

        client, sender, _ = make_client(handler=answer)
        return client, sender

    def test_requests_match_the_shared_fixture(self) -> None:
        client, sender = self.client()
        artifact = grad.Artifact.from_api({"id": "art_1", "name": "support-sft", "version": "2026-11-27-1"}, client)
        trainer = grad.Trainer.from_api(TRAINER, client)
        table: dict[str, Callable[[], Any]] = {
            "create": lambda: client.trainers.create(
                "test/tiny-qwen3",
                max_cost_usd=5,
                adapter=grad.adapters.LoRA(8, alpha=16),
                idle_timeout_s=120,
                autosave_every=10,
                name="parity-trainer",
                idempotency_key="parity-trainer-key",
            ),
            "create_from_artifact": lambda: client.trainers.create(artifact, max_cost_usd=2),
            "resume": lambda: client.trainers.resume("ckpt_0123456789abcdef01234567", max_cost_usd=3, name="resumed"),
            "list": lambda: client.trainers.list(search="parity", limit=10),
            "close_abort": lambda: trainer.close(abort=True),
        }
        self.assertEqual(sorted(table), sorted(c["case"] for c in PARITY["requests"]))
        for case in PARITY["requests"]:
            with self.subTest(case=case["case"]):
                table[case["case"]]()
                sent = sender.sent[-1]
                self.assertEqual((sent.method, sent.path), (case["method"], case["path"]))
                self.assertEqual(sent.json, case["body"])
                if case["method"] == "GET":
                    self.assertEqual({k: v[0] for k, v in sent.query.items()}, case["query"])
                key = sent.header("idempotency-key")
                if case["idempotency_key"] is not None:
                    self.assertEqual(key, case["idempotency_key"])
                elif case["method"] == "POST":
                    self.assertRegex(key or "", r"^[0-9a-f-]{36}$")

    def test_the_session_sends_the_fixture_bodies_in_seq_order(self) -> None:
        client, sender = self.client()
        trainer = grad.Trainer.from_api(TRAINER, client)
        sample = grad.Sample.from_api({"tokens": {"dtype": "int32", "b64": "BwAAAAgAAAAJAAAA"}})
        session: dict[str, Callable[[], Any]] = {
            "forward_backward_tokens": lambda: trainer.forward_backward([Datum(tokens=[5, 6, 7], weights=[0, 1, 0.5])], loss=losses.CrossEntropy(scale=0.5)),
            "forward_backward_linear": lambda: trainer.forward_backward([Datum(tokens=[5, 6, 7], coefficients=[0, -0.5, 2.25])], loss=losses.Linear()),
            "forward_backward_messages": lambda: trainer.forward_backward([{"messages": CHAT, "train_on": "all_assistant", "thinking": "off"}]),
            "forward_base": lambda: trainer.forward([Datum(tokens=[5, 6, 7])], weights="base"),
            "optim_step": lambda: trainer.optim_step(optim.AdamW(lr=1e-4, betas=(0.9, 0.99), weight_decay=0.01, grad_clip=0.5)),
            "optim_step_defaults": lambda: trainer.optim_step(optim.AdamW(lr=5e-4)),
            "sample": lambda: trainer.sample(
                [[5, 6], Record(messages=CHAT[:1])], num_samples=2, max_tokens=8, temperature=0.7, top_p=0.9, stop=["\n", 151645], seed=3
            ),
            "sample_defaults": lambda: trainer.sample([[5, 6]], max_tokens=4),
            "save_state": lambda: trainer.save_state("step-1"),
            "export": lambda: trainer.export(),
            "render": lambda: trainer.render([{"messages": CHAT, "train_on": "last"}]),
            "forward_backward_from_sample": lambda: trainer.forward_backward([Datum.from_sample([5, 6], sample)]),
            "optim_step_no_clip": lambda: trainer.optim_step(optim.AdamW(lr=5e-4, grad_clip=0)),
            "sample_no_stop": lambda: trainer.sample([[5, 6]], max_tokens=4, stop=[]),
            "close": lambda: trainer.close(abort=False, timeout=0),
        }
        self.assertEqual(list(session), [c["case"] for c in PARITY["session"]])
        for case in PARITY["session"]:
            with self.subTest(case=case["case"]):
                try:
                    session[case["case"]]()
                except grad.WaitTimeoutError:
                    pass  # close waits for the ops this fake never finishes
                sent = next(s for s in sender.sent if s.method == "POST" and s.path == case["path"] and (s.json or {}).get("seq", None) == case["body"].get("seq"))
                self.assertEqual(sent.json, case["body"])

    def test_ops_decode_to_the_expected_values(self) -> None:
        client, _, _ = make_client()
        trainer = grad.Trainer.from_api(TRAINER, client)
        decoders = {
            "forward_backward": grad.ForwardBackwardResult,
            "forward": grad.ForwardResult,
            "optim_step": grad.OptimStepResult,
            "sample": grad.SampleResult,
            "save_state": grad.SaveStateResult,
            "export": grad.ExportResult,
            "render": grad.RenderResult,
        }
        decoded: dict[str, Any] = {}
        for name, op in PARITY["ops"].items():
            fut: grad.Future[Any] = grad.Future(trainer, op["seq"], op["type"], trainer._decoder(decoders[op["type"]]))
            trainer._settle(fut, op)
            decoded[name] = fut.exception() if op["status"] == "failed" or op.get("error") else fut.result()
        fb, fwd, step, sample, saved, exported, rendered = (decoded[k] for k in ("forward_backward", "forward", "optim_step", "sample", "save_state", "export", "render"))
        got = {
            "forward_backward.loss": fb.loss,
            "forward_backward.loss_sum": fb.loss_sum,
            "forward_backward.weight_sum": fb.weight_sum,
            "forward_backward.metrics.trained_tokens": fb.metrics.trained_tokens,
            "forward_backward.metrics.token_accuracy": fb.metrics.token_accuracy,
            "forward.logprobs[0]": values(fwd.logprobs[0]),
            "forward.loss": fwd.loss,
            "optim_step.step": step.step,
            "optim_step.grad_norm": step.grad_norm,
            "optim_step.skipped": step.skipped,
            "sample.results[0].prompt_tokens": values(sample.results[0].prompt_tokens),
            "sample.results[0].samples[0].tokens": values(sample.results[0].samples[0].tokens),
            "sample.results[0].samples[0].logprobs": values(sample.results[0].samples[0].logprobs),
            "sample.results[0].samples[0].text": sample.results[0].samples[0].text,
            "sample.results[0].samples[0].finish_reason": sample.results[0].samples[0].finish_reason,
            "save_state.checkpoint.id": saved.checkpoint.id,
            "save_state.checkpoint.step": saved.checkpoint.step,
            "export.artifact.name": exported.artifact.name,
            "export.artifact.version": exported.artifact.version,
            "render.data[0].tokens": values(rendered.data[0].tokens),
            "render.data[0].weights": values(rendered.data[0].weights),
            "render.data[0].truncated": rendered.data[0].truncated,
            "failed.code": decoded["failed"].code,
            "failed.checkpoint_id": decoded["failed"].checkpoint_id,
            "expired.code": decoded["expired"].code,
        }
        self.assertEqual(got, PARITY["expect"])
        self.assertIsInstance(decoded["failed"], grad.TrainerOpError)
        self.assertIsInstance(decoded["expired"], grad.TrainerOpError)
        self.assertIsInstance(exported.artifact, grad.Artifact)


if __name__ == "__main__":
    unittest.main()
