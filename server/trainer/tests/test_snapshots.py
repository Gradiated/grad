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
    def test_endpoint_stops_are_additive_only_for_flagged_requests(self):
        from unittest.mock import Mock
        from grad_trainer.engine import LoraEngine
        from grad_trainer.session import _generation_key, _sample_stops

        loaded = Mock()
        loaded.stop_ids.return_value = [4, 9]
        loaded.resolve_stops.side_effect = lambda stops: LoraEngine.resolve_stops(loaded, stops)
        strings = [f"stop{i}" for i in range(16)]
        native = {"stop": strings, "max_tokens": 10}
        endpoint = dict(native, include_native_stops=True)
        self.assertNotEqual(_generation_key(native), _generation_key(endpoint))
        self.assertEqual(_sample_stops(loaded, native), ([], strings))
        self.assertEqual(_sample_stops(loaded, endpoint), ([4, 9], strings))
        self.assertEqual(_sample_stops(loaded, dict(endpoint, stop=[4, 7])), ([4, 7, 9], []))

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

    def test_drop_snapshots_releases_all_tensor_references_and_save_state_clears_stale_snapshots(self) -> None:
        import gc
        import weakref

        eng = engine()
        eng.take_snapshot(1)
        eng.take_snapshot(2)
        refs = [weakref.ref(t) for t in eng.snapshots[1].values()]
        directory = self.tmpdir() / "reused-state"
        eng.save_state(directory, last_applied_seq=2)
        eng.drop_snapshots([2])
        gc.collect()
        self.assertTrue(all(r() is None for r in refs), "dropped snapshot tensors must have zero lingering references")

        # Re-saving into the same directory must not leave dropped snapshot 1 on disk.
        eng.save_state(directory, last_applied_seq=3)
        resumed = engine(adapter_dir=directory)
        resumed.load_state(directory)
        self.assertEqual(list(resumed.snapshots), [2])

    def test_weights_swap_restores_live_weights_even_if_copy_fails_mid_swap(self) -> None:
        import torch

        eng = engine()
        train(eng, 1)
        eng.take_snapshot(5)
        train(eng, 1)
        before = live(eng)

        # Corrupt the second parameter in snapshot 5 with a non-broadcastable shape so .copy_() fails halfway through.
        names = list(eng.params)
        eng.snapshots[5][names[1]] = torch.zeros((2, 3, 5), dtype=eng.params[names[1]].dtype)
        with self.assertRaises(RuntimeError):
            with eng._weights("snapshot:5"):
                pass
        for n, p in eng.params.items():
            self.assertTrue(torch.equal(p, before[n]), f"parameter {n} was corrupted by mid-swap failure")

    def test_sample_batch_normalizes_defaults_rejects_multi_seeded_and_varies_clamped_budget_seeds(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import Session, decode, encode

        eng = engine(max_seq_len=64)
        session = Session(eng)
        eng.take_snapshot(1)
        # Omitted defaults vs explicit defaults (and int 1 vs float 1.0) must batch cleanly.
        req_a = {"max_tokens": 4, "prompts": [{"tokens": encode([5, 6, 7], "int32")}]}
        req_b = {
            "max_tokens": 4,
            "num_samples": 1,
            "temperature": 1,
            "top_p": 1,
            "stop": None,
            "prompts": [{"tokens": encode([8, 9, 10, 11, 12], "int32")}],
        }
        outcomes = session.sample_batch(1, [req_a, req_b])
        self.assertEqual(len(outcomes), 2)

        # Multiple seeded ops batch cleanly: on HFSampler fallback they serialize for bitwise
        # reproducibility, while on per-item seeded samplers (colocated vLLM) they run in one batch.
        seeded_a = {**req_a, "seed": 7, "temperature": 1.0, "stop": []}
        seeded_b = {**req_b, "seed": 19, "temperature": 1.0, "stop": []}
        solo_a = session.sample_batch(1, [seeded_a])[0].result["results"][0]["samples"]
        solo_b = session.sample_batch(1, [seeded_b])[0].result["results"][0]["samples"]
        with self.assertRaisesRegex(RecipeDataError, "mixes generation configs"):
            session.sample_batch(1, [dict(req_a, stop=[]), req_a])
        hf_batched = session.sample_batch(1, [seeded_a, seeded_b, dict(req_a, stop=[])])
        self.assertEqual(len(hf_batched), 3)
        self.assertEqual(hf_batched[0].result["results"][0]["samples"][0]["tokens"], solo_a[0]["tokens"])
        self.assertEqual(hf_batched[1].result["results"][0]["samples"][0]["tokens"], solo_b[0]["tokens"])

        # With a per-item seeded sampler (vLLM path: _uses_shared_rng() is False), seeded ops
        # execute in ONE sample_many() call carrying their distinct per-item seeds.
        vllm_calls: list[list[int | None]] = []
        orig_sample_many_v = eng.sample_many
        orig_shared_rng = eng._uses_shared_rng

        def spy_vllm(items, *args, **kwargs):
            vllm_calls.append([item.seed for item in items])
            return orig_sample_many_v(items, *args, **kwargs)

        eng._uses_shared_rng = lambda: False  # type: ignore[method-assign]
        eng.sample_many = spy_vllm  # type: ignore[method-assign]
        try:
            vllm_batched = session.sample_batch(1, [seeded_a, seeded_b])
        finally:
            eng._uses_shared_rng = orig_shared_rng  # type: ignore[method-assign]
            eng.sample_many = orig_sample_many_v  # type: ignore[method-assign]
        self.assertEqual(len(vllm_batched), 2)
        self.assertEqual(vllm_calls, [[7, 19]])

        # Explicit weights override supports mode="sample" hot-swap batches without a snapshot.
        base_batch = session.sample_batch(0, [seeded_a, seeded_b], weights="base")
        self.assertEqual(len(base_batch), 2)

        # Two continue prompts with different clamped budgets must not share the exact same RNG seed.
        im_end = eng.tokenizer.convert_tokens_to_ids("<|im_end|>")
        user = [{"role": "user", "content": "Hi."}]
        base_prompt = eng.prompt_tokens(user)
        fill = eng.tokenizer("x", add_special_tokens=False)["input_ids"]
        seen_calls: list[list[int | None]] = []
        orig_sample_many = eng.sample_many

        def spy_sample_many(items, *args, **kwargs):
            seen_calls.append([item.seed for item in items])
            return orig_sample_many(items, *args, **kwargs)

        eng.sample_many = spy_sample_many  # type: ignore[method-assign]
        p1 = base_prompt + fill * 20 + [im_end]
        p2 = base_prompt + fill * 22 + [im_end]
        m1 = [*user, {"role": "assistant", "content": "x" * 20}, {"role": "user", "content": "a"}]
        m2 = [*user, {"role": "assistant", "content": "x" * 22}, {"role": "user", "content": "a"}]
        session.sample_batch(
            1,
            [
                {"max_tokens": 40, "stop": [], "prompts": [{"continue": {"tokens": encode(p1, "int32"), "messages": m1}}]},
                {"max_tokens": 40, "stop": [], "prompts": [{"continue": {"tokens": encode(p2, "int32"), "messages": m2}}]},
            ],
        )
        self.assertEqual(len(seen_calls), 1)
        self.assertEqual(len(seen_calls[0]), 2)
        self.assertNotEqual(seen_calls[0][0], seen_calls[0][1])

    def test_heterogeneous_prompt_batching_matches_unbatched_and_forward_across_architectures(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum
        from grad_trainer.session import TokenizerRenderer
        from test_architectures import ARCHS, build
        from test_engine import ADAPTER, QWEN_ID

        short_p = [5, 17, 23, 9]
        long_p = [5, 17, 23, 9, 31, 42, 55, 61, 72, 83, 94, 105, 116, 127, 138, 149, 15, 25, 35, 45]
        for name, model_id, rev in (
            ("qwen3", QWEN_ID, "qwen3@3"),
            ("qwen3_5", ARCHS["qwen3_5"][0], ARCHS["qwen3_5"][1]),
            ("gemma4", ARCHS["gemma4"][0], ARCHS["gemma4"][1]),
        ):
            with self.subTest(arch=name):
                if name != "qwen3":
                    build(name)
                eng = LoraEngine.load(model_id, ADAPTER, device=torch.device("cpu"), seed=0, template_revision=rev)
                renderer = TokenizerRenderer.for_model(model_id, template_revision=rev)
                # Multimodal models must agree on text_config.max_position_embeddings
                self.assertEqual(eng.max_len, renderer.max_len)

                u_short = eng.sample([short_p], num_samples=1, max_tokens=6, temperature=0.0, top_p=1.0, stop=[])[0][0]
                u_long = eng.sample([long_p], num_samples=1, max_tokens=6, temperature=0.0, top_p=1.0, stop=[])[0][0]
                batched = eng.sample([short_p, long_p], num_samples=1, max_tokens=6, temperature=0.0, top_p=1.0, stop=[])
                self.assertEqual(batched[0][0]["tokens"], u_short["tokens"])
                self.assertEqual(batched[1][0]["tokens"], u_long["tokens"])
                np.testing.assert_allclose(batched[0][0]["logprobs"], u_short["logprobs"], atol=1e-4)
                np.testing.assert_allclose(batched[1][0]["logprobs"], u_long["logprobs"], atol=1e-4)

                stoch = eng.sample([short_p, long_p], num_samples=2, max_tokens=6, temperature=0.7, top_p=1.0, seed=5, stop=[])
                for p, samples in zip((short_p, long_p), stoch):
                    for s in samples:
                        f = eng.forward([Datum(tokens=np.array(p + s["tokens"]))], temperature=0.7)[0][0][len(p) :]
                        np.testing.assert_allclose(f, s["logprobs"], atol=1e-4)

    def test_sample_validation_stop_string_prompt_boundary_and_decode_errors(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import decode

        eng = engine()
        prompt_ids = eng.tokenizer("Hello\n\n", add_special_tokens=False)["input_ids"]
        baseline = eng.sample([prompt_ids], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, stop=[])[0][0]
        first_piece = eng.tokenizer.decode(baseline["tokens"][:1], skip_special_tokens=False)
        # Stop string straddling prompt end + first generated token must NOT prematurely stop generation.
        straddle = eng.sample([prompt_ids], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, stop=["\n\n" + first_piece])[0][0]
        self.assertEqual(straddle["tokens"], baseline["tokens"])
        self.assertEqual(straddle["finish_reason"], "length")

        # Invalid sampling parameters raise RecipeDataError.
        for kw in ({"temperature": -0.1}, {"temperature": 2.5}, {"top_p": 0.0}, {"top_p": 1.5}, {"num_samples": 0}, {"max_tokens": -1}):
            args = {"num_samples": 1, "max_tokens": 2, "temperature": 1.0, "top_p": 1.0, **kw}
            with self.assertRaises(RecipeDataError, msg=str(kw)):
                eng.sample([[5, 6]], **args)

        # decode() returns writable numpy array and turns malformed base64/length into RecipeDataError.
        arr = decode({"dtype": "float32", "b64": "AACAPw=="})
        self.assertTrue(arr.flags.writeable)
        for bad in ({"dtype": "float32", "b64": "!!!not-b64!!!"}, {"dtype": "int32", "b64": "AAA="}):
            with self.assertRaises(RecipeDataError):
                decode(bad)
