"""The Trainer on the live stack with the real CPU trainer worker (``--worker torch``) and the tiny Qwen3.

Needs ``GRAD_TRAINER_PYTHON`` (a Python with torch, transformers and peft) like the other torch
live tests; the CustomLoss test also needs torch in the Python running the tests.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import re
import unittest
from pathlib import Path
from typing import Any

from _stack import Stack
from test_live import LLM, SQL_RECORDS, _LiveCase

import grad
from grad import Datum, Grad, Record, losses, optim


class NegativeCrossEntropy(losses.CustomLoss):
    """``-CrossEntropy()``: its gradient cancels a cross-entropy one exactly."""

    def compute(self, data: Any, out: Any) -> Any:
        import torch

        total = sum((lp * out.mask(i)).sum() for i, lp in enumerate(out.logprobs))
        return total / torch.stack([w.sum() for w in out.weights]).sum()


class CheckpointForkLiveTests(_LiveCase):
    worker = "torch"

    def test_checkpoint_children_reproduce_or_diverge_without_replaying_prefix(self) -> None:
        rows = [Record(messages=row["messages"]) for row in SQL_RECORDS[:2]]

        def update(trainer, batch):
            trainer.forward_backward(batch, loss=losses.CrossEntropy()).result()
            return trainer.optim_step(optim.AdamW(lr=0.005)).result().step

        with Grad() as client:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=4) as pool:
                projects = list(pool.map(lambda _: client.projects.create("demo", repository="org/repo", directory="examples/demo"), range(4)))
            project = projects[0]["id"]
            self.assertEqual({row["id"] for row in projects}, {project})
            client.projects.create("Second project")
            launch = {"id": "test-launch", "files": {"train.py": "print('private')"}}
            with client.trainers.create(LLM, max_cost_usd=1, adapter=grad.adapters.LoRA(4, alpha=8), project_id=project, launch=launch) as parent:
                self.assertEqual(parent.project_id, project)
                self.assertEqual(update(parent, rows[:1]), 1)
                parent.log_metrics({"reward": 0.125, "private": 9})
                request = {"run_ids": [parent.id]}
                chart = client.wire.create_publication(request, idempotency_key="test-link")["id"]
                self.assertEqual(client.wire.create_publication(request, idempotency_key="test-link")["id"], chart)
                with self.assertRaises(grad.GradAPIError):
                    client.wire.create_publication({**request, "listed": True}, idempotency_key="test-link")
                import httpx

                url = f"{client.base_url}/v1/publications/{chart}"
                view = httpx.get(url)
                self.assertEqual(view.status_code, 200)
                self.assertNotIn("private", view.text)
                self.assertNotIn("cost", view.text)
                self.assertIn("0.125", view.text)
                self.assertEqual(httpx.get(url + "?source=true").status_code, 404)
                saved = parent.save_state("branch-point", metadata={"driver": "test", "cursor": 1}).result()
                before = parent.forward(rows).result().loss
                self.assertEqual(update(parent, rows[1:2]), 2)
                uninterrupted = parent.forward(rows).result().loss
                parent.log_metrics({"reward": 0.75})
                self.assertIn("0.75", httpx.get(url).text)
                exported = parent.export("test-final").result().artifact.id
            billed = parent.usage().tokens
            [summary] = client.projects.runs("demo")
            self.assertNotIn("files", summary["launch"])
            [detail] = client.projects.runs(project, run_id=parent.id)
            self.assertEqual(detail["launch"], launch)
            self.assertTrue(any(c["can_restore"] and c["step"] == 1 for c in detail["checkpoints"]))
            publication = client.wire.create_publication({
                "run_ids": [parent.id], "checkpoint_id": saved.checkpoint_id,
                "reviewed": True, "final_artifact": exported, "listed": True,
            })["id"]
            self.assertEqual(client.wire.get_publication(publication, source=True)["runs"][0]["source"]["cursor"], 1)
            with Grad(api_key=self.stack.info["recipient"]) as other:
                dest = other.projects.create("demo")["id"]
                with self.assertRaises(grad.NotFoundError):
                    other.projects.runs(project)
                with self.assertRaises(grad.NotFoundError):
                    other.wire.import_publication(dest, {"publication_id": chart})
                with self.assertRaises(grad.NotFoundError):
                    other.wire.revoke_publication(publication)
                grant = other.wire.import_publication(dest, {"publication_id": publication})
                self.assertEqual(other.wire.import_publication(dest, {"publication_id": publication}), grant)
                self.assertNotEqual(grant["final_artifact"], exported)
                with other.trainers.resume(grant["checkpoint_id"], max_cost_usd=1, project_id=dest) as fork:
                    self.assertEqual(fork.usage().tokens, 0)
                    self.assertEqual(update(fork, rows[1:2]), 2)
                    self.assertAlmostEqual(fork.forward(rows).result().loss, uninterrupted, places=6)
                [run] = other.projects.runs(dest)
                self.assertEqual(run["parent_id"], parent.id)
                self.assertEqual(run["parent_checkpoint"], saved.checkpoint_id)
                comparison = other.wire.create_publication({"run_ids": [fork.id], "compare_parent": True})["id"]
                pair = httpx.get(f"{client.base_url}/v1/publications/{comparison}").json()
                self.assertEqual([r["id"] for r in pair["runs"]], [parent.id, fork.id])
                self.assertNotIn("checkpoint", pair["runs"][0])
                client.wire.revoke_publication(publication)
                self.assertEqual(httpx.get(f"{client.base_url}/v1/publications/{comparison}").status_code, 404)
                self.assertIsNone(other.projects.runs(dest)[0]["parent_publication"])
                with self.assertRaises(grad.NotFoundError):
                    other.wire.import_publication(dest, {"publication_id": publication})
            client.wire.revoke_publication(chart)
            self.assertEqual(httpx.get(url).status_code, 404)
            archive = client.wire.export_checkpoint_state(saved.checkpoint_id)
            archive.update(parent_id=parent.id, parent_checkpoint=saved.checkpoint_id)
            with self.assertRaises(grad.GradAPIError):
                client.wire.import_checkpoint_state({**archive, "sha256": "0"*64})
            with contextlib.closing(Stack(worker="torch")) as fresh, Grad(api_key=fresh.api_key, base_url=fresh.base_url) as isolated:
                restored = isolated.wire.import_checkpoint_state(archive)
                with isolated.trainers.resume(restored["checkpoint_id"], max_cost_usd=1) as clone:
                    self.assertEqual(clone.step, 1)
                    self.assertEqual(clone.usage().tokens, 0)
                    self.assertEqual(update(clone, rows[1:2]), 2)
                    self.assertAlmostEqual(clone.forward(rows).result().loss, uninterrupted, places=6)
            ids = {parent.id}
            for batch in (rows[1:2], rows[:1]):
                with client.trainers.resume(saved, max_cost_usd=0.5, project_id=project) as child:
                    self.assertNotIn(child.id, ids)
                    ids.add(child.id)
                    self.assertEqual(child.step, 1)
                    self.assertEqual(child.usage().tokens, 0)
                    self.assertAlmostEqual(child.forward(rows).result().loss, before, places=6)
                    self.assertEqual(update(child, batch), 2)
                    result = child.forward(rows).result().loss
                    if len(ids) == 2:
                        self.assertAlmostEqual(result, uninterrupted, places=6)
                    else:
                        self.assertNotAlmostEqual(result, uninterrupted, places=6)
            self.assertEqual(parent.usage().tokens, billed)
            self.assertEqual(client.trainers.get(parent.id).step, 2)
            children = [r for r in client.projects.runs(project) if r["parent_id"] == parent.id]
            self.assertEqual({r["id"] for r in children}, ids - {parent.id})
            self.assertTrue(all(r["parent_step"] == 1 and r["parent_project_id"] == project for r in children))


class TrainerLiveTests(_LiveCase):
    worker = "torch"

    def test_encoder_loop(self) -> None:
        client = Grad()
        texts = ["repair a scratch", "stop scratches"]
        data = [grad.Triplet(texts[0], "repair kit"), grad.Triplet(texts[1], "felt pads")]
        with self.assertRaises(grad.GradAPIError):
            client.trainers.create("test/tiny-bert", max_cost_usd=1)
        with client.trainers.create_encoder("test/tiny-bert", max_cost_usd=1) as t:
            before = t.wait_ready().embed(texts).result().embeddings
            self.assertEqual(len(before[0]), 32)
            self.assertEqual(t.embed(texts, input_type="document").result().embeddings, before)
            self.assertTrue(math.isfinite(t.forward_backward(data, losses.InfoNCE()).result().loss))
            saved = t.save_state().result()
        with self.assertRaises(grad.GradAPIError):
            client.trainers.resume(saved, max_cost_usd=1)
        with client.trainers.resume_encoder(saved, max_cost_usd=1) as t:
            self.assertEqual(t.optim_step(optim.AdamW()).result().step, 1)
            skipped = t.optim_step(optim.AdamW()).result()
            self.assertTrue(skipped.skipped)
            self.assertEqual(skipped.step, 1)
            after = t.embed(texts).result().embeddings
            self.assertNotEqual(before, after)
            artifact = t.export("live-encoder").result().artifact
            self.assertEqual(artifact.format, "encoder_safetensors")
            self.assertEqual(artifact.manifest["format_version"], 2)
            self.assertIn("model.safetensors", artifact.manifest["files"])
        with client.trainers.create_encoder(artifact, max_cost_usd=1) as t:
            reopened = client.trainers.get(t.id)
            assert isinstance(reopened, grad.EncoderTrainer)
            self.assertEqual(reopened.embed(texts).result().embeddings, after)

    def test_encoder_rejects_lora_before_replaying(self) -> None:
        client = Grad()
        with client.trainers.create(LLM, max_cost_usd=1) as trainer:
            saved = trainer.save_state().result()
        with client.trainers.resume(saved, max_cost_usd=1, idempotency_key="resume-lora") as trainer:
            with self.assertRaises(grad.GradAPIError):
                client.trainers.resume_encoder(saved, max_cost_usd=1, idempotency_key="resume-lora")
            self.assertTrue(trainer.save_state().result().id)

    def test_a_training_loop_samples_saves_exports_and_resumes(self) -> None:
        # docs: TRAINER_API.md "Quick look" (the tiny model, a cap of $1)
        client = Grad()
        chats = [Record(messages=r["messages"]) for r in SQL_RECORDS]
        with client.trainers.create(LLM, max_cost_usd=1, adapter=grad.adapters.LoRA(4, alpha=8), name="live-trainer") as trainer:
            self.assertEqual((trainer.status, trainer.next_seq), ("queued", 1))
            rendered = trainer.render(chats).result()
            fb = trainer.forward_backward(chats, loss=losses.CrossEntropy())
            step = trainer.optim_step(optim.AdamW(lr=5e-3))
            first = fb.result()
            self.assertTrue(math.isfinite(first.loss) and first.loss > 0)
            self.assertEqual(first.weight_sum, sum(sum(grad.trainers._values(d.weights)) for d in rendered.data))
            self.assertEqual(step.result().step, 1)
            self.assertIsNotNone(step.result().grad_norm)
            # The same chats score lower after the step (forward scores them as cross-entropy).
            after = trainer.forward(rendered.data).result()
            assert after.loss is not None
            self.assertLess(after.loss, first.loss)
            prompt = list(grad.trainers._values(rendered.data[0].tokens))[:8]
            sampled = trainer.sample([prompt], max_tokens=4, seed=1, stop=[]).result()
            sample = sampled.results[0].samples[0]
            self.assertEqual(len(grad.trainers._values(sample.tokens)), 4)
            self.assertEqual(sample.finish_reason, "length")
            on_policy = trainer.forward_backward([Datum.from_sample(sampled.results[0], sample)])
            trainer.optim_step(optim.AdamW(lr=5e-3))
            self.assertEqual(on_policy.result().metrics.trained_tokens, 4)
            saved = trainer.save_state("live-step-2").result()
            self.assertEqual(saved.checkpoint.step, 2)
            exported = trainer.export("live-lora").result()
            assert exported.artifact is not None
            self.assertEqual(exported.artifact.format, "peft_lora")
            self.assertEqual(trainer.usage().tokens > 0, True)
        self.assertEqual(trainer.status, "closed")
        self.assertIsNotNone(trainer.last_checkpoint)
        self.assertIn(trainer.id, [t.id for t in client.trainers.list(search="live-trainer")])

        with client.trainers.resume(saved, max_cost_usd=1) as resumed:
            self.assertEqual(resumed.step, 2)
            self.assertTrue(resumed.optim_step(optim.AdamW(lr=5e-3)).result().skipped)  # nothing was pending
            resumed.forward_backward(chats)
            self.assertEqual(resumed.optim_step(optim.AdamW(lr=5e-3)).result().step, 3)
        with client.trainers.create(exported, max_cost_usd=1) as stage2:
            self.assertEqual(stage2.from_artifact, exported.artifact.id)
            base = stage2.forward(rendered.data, weights="initial").result()
            assert base.loss is not None
            self.assertAlmostEqual(base.loss, stage2.forward(rendered.data).result().loss or 0, places=4)

    def test_an_exception_aborts_the_trainer_and_errors_raise_at_result(self) -> None:
        client = Grad()
        with self.assertRaises(RuntimeError):
            with client.trainers.create(LLM, max_cost_usd=1, adapter=grad.adapters.LoRA(4, alpha=8)) as trainer:
                bad = trainer.forward_backward([Datum(tokens=[1, 2, 10**9], weights=[0, 1, 1])])
                with self.assertRaises(grad.TrainerOpError) as ctx:
                    bad.result()
                self.assertEqual(ctx.exception.code, "invalid_datum")
                over = trainer.sample([[1, 2]], max_tokens=8192)
                with self.assertRaises(grad.GradAPIError) as refused:
                    over.result()
                self.assertEqual(refused.exception.code, "datum_too_long")
                raise RuntimeError("stop")
        # close(abort=True) returns at once; the trainer is closing and takes no more ops.
        with self.assertRaises(grad.ConflictError) as closed:
            trainer.save_state().result()
        self.assertEqual(closed.exception.code, "trainer_closed")

    def test_readme_trainer_snippets_run(self) -> None:
        # The SDK README's Trainer blocks, run as written with the tiny model (the custom loss
        # block needs torch in this Python).
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        blocks = [b.replace('"qwen/qwen3-8b"', f'"{LLM}"') for b in re.findall(r"```python\n(.*?)```", readme, flags=re.S) if "client.trainers.create" in b]
        self.assertIn("client.trainers.create", blocks[0])
        scope: dict[str, Any] = {"__name__": "readme"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(blocks[0], "README.md", "exec"), scope)
        self.assertEqual(scope["trainer"].status, "closed")
        self.assertEqual(scope["artifact"].format, "peft_lora")
        self.assertTrue(scope["checkpoint"].id)
        if importlib.util.find_spec("torch"):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(compile(blocks[1], "README.md", "exec"), scope)
            self.assertTrue(math.isfinite(float(out.getvalue().split()[-1])))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed in this Python")
    def test_a_custom_loss_sends_the_exact_gradient(self) -> None:
        # A custom -CrossEntropy() plus losses.CrossEntropy() on the same batch: their
        # gradients cancel, so the step's grad norm is ~0 (and the cross-entropy alone's is not).
        client = Grad()
        chats = [Record(messages=r["messages"]) for r in SQL_RECORDS]
        with client.trainers.create(LLM, max_cost_usd=1, adapter=grad.adapters.LoRA(4, alpha=8)) as trainer:
            # A first step so the LoRA B matrices are nonzero and every gradient flows.
            trainer.forward_backward(chats)
            trainer.optim_step(optim.AdamW(lr=5e-2)).result()
            ce = trainer.forward_backward(chats).result()
            custom = trainer.forward_backward(chats, loss=NegativeCrossEntropy()).result()
            self.assertAlmostEqual(custom.loss, -ce.loss, places=4)
            cancelled = trainer.optim_step(optim.AdamW(lr=1e-9)).result()
            trainer.forward_backward(chats)
            alone = trainer.optim_step(optim.AdamW(lr=1e-9)).result()
            assert cancelled.grad_norm is not None and alone.grad_norm is not None
            self.assertGreater(alone.grad_norm, 1e-3)
            self.assertLess(cancelled.grad_norm, alone.grad_norm * 1e-3)


if __name__ == "__main__":
    unittest.main()
