"""Snapshots and the sample lane on the engine and Session (design p7 §4.1, §9.1; CPU, tiny
Qwen3)."""

from __future__ import annotations

from helpers import TorchCase
from test_engine import RECORDS, engine


def train(eng, steps: int = 3) -> None:
    from grad_trainer.engine import AdamW
    from grad_trainer.losses import CrossEntropy

    datums = [eng.render(r["messages"])[0] for r in RECORDS[:3]]
    for _ in range(steps):
        eng.forward_backward(datums, CrossEntropy())
        eng.optim_step(AdamW(lr=5e-2))


def live(eng):
    return {n: p.detach().clone() for n, p in eng.params.items()}


class EngineSnapshotTests(TorchCase):
    def test_a_snapshot_samples_and_scores_as_the_weights_did_when_it_was_taken(self) -> None:
        """Sampling snapshot:s after three more steps equals sampling at s (seeded, bitwise on
        CPU), forward too; the live weights and the pending gradient are bitwise unchanged."""
        import numpy as np
        import torch

        from grad_trainer.losses import CrossEntropy, Datum

        eng = engine()
        train(eng, 2)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        at_s = eng.sample([prompt], num_samples=2, max_tokens=8, temperature=1.0, top_p=1.0, seed=5, stop=[])
        datum = Datum(tokens=np.array(prompt + at_s[0][0]["tokens"]))
        scored_at_s = eng.forward([datum])[0][0]
        eng.take_snapshot(7)
        train(eng, 3)
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:2]]
        eng.forward_backward(datums, CrossEntropy())  # a pending gradient across the swap
        before, grads = live(eng), {n: p.grad.clone() for n, p in eng.params.items()}
        later = eng.sample([prompt], num_samples=2, max_tokens=8, temperature=1.0, top_p=1.0, seed=5, stop=[], weights="snapshot:7")
        self.assertEqual([s["tokens"] for s in later[0]], [s["tokens"] for s in at_s[0]])
        self.assertEqual([s["logprobs"] for s in later[0]], [s["logprobs"] for s in at_s[0]])
        np.testing.assert_array_equal(eng.forward([datum], weights="snapshot:7")[0][0], scored_at_s)
        self.assertGreater(float(np.abs(eng.forward([datum])[0][0] - scored_at_s).max()), 1e-4)  # it trained
        for n, p in eng.params.items():
            self.assertTrue(torch.equal(p, before[n]), n)
            self.assertTrue(torch.equal(p.grad, grads[n]), n)

    def test_a_missing_snapshot_is_snapshot_released_and_drop_keeps_only_the_named(self) -> None:
        import numpy as np

        from grad_trainer.engine import SnapshotReleased
        from grad_trainer.losses import Datum
        from grad_trainer.session import failed_op

        eng = engine()
        for seq in (1, 2, 3):
            eng.take_snapshot(seq)
        eng.drop_snapshots([2])
        self.assertEqual(list(eng.snapshots), [2])
        with self.assertRaises(SnapshotReleased) as caught:
            eng.forward([Datum(tokens=np.array([1, 2, 3]))], weights="snapshot:1")
        self.assertEqual(failed_op("forward", caught.exception, eng.device)["code"], "snapshot_released")

    def test_snapshots_survive_save_and_load(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum

        eng = engine()
        train(eng, 1)
        eng.take_snapshot(4)
        train(eng, 2)
        directory = self.tmpdir() / "state"
        eng.save_state(directory, last_applied_seq=9)
        datum = Datum(tokens=eng.render(RECORDS[0]["messages"])[0].tokens)
        want = eng.forward([datum], weights="snapshot:4")[0][0]
        resumed = engine(adapter_dir=directory)
        resumed.load_state(directory)
        self.assertEqual(list(resumed.snapshots), [4])
        np.testing.assert_array_equal(resumed.forward([datum], weights="snapshot:4")[0][0], want)
        np.testing.assert_array_equal(resumed.forward([datum])[0][0], eng.forward([datum])[0][0])


class SampleBatchTests(TorchCase):
    def test_a_batch_of_ops_samples_the_snapshot_and_splits_back_without_touching_the_training_rng(self) -> None:
        import torch

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import Session, decode, encode

        eng = engine()
        session = Session(eng)
        eng.take_snapshot(3)
        train(eng, 2)
        base = {"num_samples": 2, "max_tokens": 5, "temperature": 1.0, "top_p": 1.0, "stop": []}
        ops = [
            {**base, "prompts": [{"tokens": encode([5, 6, 7], "int32")}]},
            {**base, "prompts": [{"tokens": encode([8, 9], "int32")}, {"messages": [{"role": "user", "content": "hi"}]}]},
        ]
        rng = torch.get_rng_state()
        outcomes = session.sample_batch(3, ops)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))  # the training lane's RNG is untouched
        self.assertEqual([len(o.result["results"]) for o in outcomes], [1, 2])
        first = outcomes[0].result["results"][0]
        self.assertEqual(decode(first["prompt_tokens"]).tolist(), [5, 6, 7])
        self.assertEqual(outcomes[0].tokens, 2 * 3 + sum(len(decode(s["tokens"])) for s in first["samples"]))
        # The snapshot's weights sampled them: their logprobs are what forward scores with it.
        import numpy as np

        from grad_trainer.losses import Datum

        s = first["samples"][0]
        tokens = [5, 6, 7, *decode(s["tokens"]).tolist()]
        scored = eng.forward([Datum(tokens=np.array(tokens))], weights="snapshot:3")[0][0][3:]
        np.testing.assert_allclose(scored, decode(s["logprobs"]), atol=1e-4)
        # A seeded op alone is reproducible; mixed configs are refused.
        seeded = {**base, "seed": 11, "prompts": [{"tokens": encode([5, 6, 7], "int32")}]}
        a = session.sample_batch(3, [seeded])[0].result["results"][0]["samples"]
        b = session.sample_batch(3, [seeded])[0].result["results"][0]["samples"]
        self.assertEqual([x["tokens"] for x in a], [x["tokens"] for x in b])
        with self.assertRaisesRegex(RecipeDataError, "mixes"):
            session.sample_batch(3, [ops[0], {**ops[1], "temperature": 0.5}])

    def test_the_snapshot_op_freezes_the_adapter_at_its_seq(self) -> None:
        from grad_trainer.session import Session

        eng = engine()
        session = Session(eng)
        train(eng, 1)
        out = session.run("snapshot", {}, seq=12)
        self.assertEqual(out.result, {"snapshot": {"seq": 12, "step": 1}})
        self.assertIn(12, eng.snapshots)
