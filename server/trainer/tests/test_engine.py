"""LoraEngine on the tiny Qwen3: SFTRecipe parity, losses, forward, state and sampling (torch)."""

from __future__ import annotations

import math

from helpers import QWEN_ID, Recorder, TorchCase, run_recipe

RECORDS = [
    {
        "id": f"r{i}",
        "session_id": f"s{i}",
        "messages": [
            {"role": "user", "content": f"What is {i} plus {i}?" + " Think carefully." * (i % 3)},
            {"role": "assistant", "content": f"It is {2 * i}." + " Really." * (i % 4)},
        ],
    }
    for i in range(12)
]
ADAPTER = {"kind": "lora", "rank": 4, "alpha": 8}
CONFIG = {
    "model": QWEN_ID,
    "batch_size": 4,
    "epochs": 2,
    "lr": 5e-3,
    "warmup": 0.0,
    "schedule": "constant",
    "adapter": ADAPTER,
    "split": {"eval_fraction": 0.0, "seed": 1},
    "seed": 7,
}


def engine(seed: int = 7, **kwargs):
    import torch

    from grad_trainer.engine import LoraEngine

    return LoraEngine.load(QWEN_ID, ADAPTER, device=torch.device("cpu"), seed=seed, **kwargs)


def batches(config: dict):
    """The batches SFTRecipe trains, step by step (the loop's seeded epoch order)."""
    from grad_trainer.splits import split_indices
    from grad_trainer.trainer import epoch_order

    train, _ = split_indices(RECORDS, strategy="by_session", eval_fraction=0.0, seed=1)
    size = config["batch_size"]
    per_epoch = math.ceil(len(train) / size)
    for step in range(per_epoch * config["epochs"]):
        epoch, b = divmod(step, per_epoch)
        order = epoch_order(len(train), config["seed"], epoch)
        yield [RECORDS[train[i]] for i in order[b * size : (b + 1) * size].tolist()]


def grads(eng):
    return {n: None if p.grad is None else p.grad.clone() for n, p in eng.params.items()}


class ParityTests(TorchCase):
    def _hand_loop(self, config: dict) -> list[float]:
        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy, Datum

        eng = engine(config["seed"])
        losses = []
        for batch in batches(config):
            datums = [eng.render(r["messages"])[0] for r in batch]
            loss = CrossEntropy()
            if config.get("reduction") == "per_example":  # each example's weights sum to 1
                datums = [Datum(tokens=d.tokens, weights=d.weights / d.weights.sum()) for d in datums]
                loss = CrossEntropy(scale=1 / len(datums))
            out = eng.forward_backward(datums, loss)
            eng.optim_step(AdamW(lr=config["lr"]))
            losses.append(out["loss"])
        return losses

    def _recipe(self, config: dict) -> list[float]:
        rec = Recorder(self.tmpdir())
        run_recipe("sft", config, RECORDS, self.tmpdir(), recorder=rec)
        return [m["loss"] for m in rec.metrics]

    def test_sft_recipe_and_a_hand_written_cross_entropy_loop_give_the_same_losses(self) -> None:
        for reduction in ("per_token", "per_example"):
            config = {**CONFIG, "reduction": reduction}
            recipe, hand = self._recipe(config), self._hand_loop(config)
            self.assertEqual(len(recipe), 6)
            self.assertLess(recipe[-1], recipe[0], reduction)  # it trains
            for step, (a, b) in enumerate(zip(recipe, hand)):
                self.assertAlmostEqual(a, b, delta=1e-6, msg=f"{reduction} step {step + 1}")


class LossTests(TorchCase):
    def test_cross_entropy_is_linear_with_minus_scaled_weights_and_reports_its_sums(self) -> None:
        import torch

        from grad_trainer.losses import CrossEntropy, Datum, Linear

        a, b = engine(), engine()
        datums = [a.render(r["messages"])[0] for r in RECORDS[:5]]
        total = sum(float(d.weights.sum()) for d in datums)
        ce = a.forward_backward(datums, CrossEntropy())
        linear = b.forward_backward([Datum(tokens=d.tokens, coefficients=-d.weights) for d in datums], Linear(scale=1 / total))
        self.assertAlmostEqual(ce["loss"], linear["loss"], places=5)
        self.assertAlmostEqual(ce["loss"], ce["loss_sum"] / ce["weight_sum"], places=6)
        self.assertEqual((ce["weight_sum"], ce["trained_tokens"]), (total, linear["trained_tokens"]))
        for name, param in a.params.items():
            torch.testing.assert_close(param.grad, b.params[name].grad, rtol=1e-5, atol=1e-7)

    def test_a_batch_split_across_calls_with_the_totals_scale_is_the_whole_batch(self) -> None:
        import torch

        from grad_trainer.losses import CrossEntropy

        whole, split = engine(), engine()
        datums = [whole.render(r["messages"])[0] for r in RECORDS[:6]]
        whole.forward_backward(datums, CrossEntropy())
        scale = 1 / sum(float(d.weights.sum()) for d in datums)
        split.forward_backward(datums[:2], CrossEntropy(scale))
        split.forward_backward(datums[2:], CrossEntropy(scale))
        self.assertEqual(split.pending_calls, 2)
        for name, param in whole.params.items():
            torch.testing.assert_close(param.grad, split.params[name].grad, rtol=1e-5, atol=1e-7)

    def test_a_call_or_micro_batch_that_reads_no_token_adds_nothing_and_does_not_fail(self) -> None:
        # All-zero weights (a chat cut before its answer), or a custom loss whose gradient is 0
        # on a datum, used to crash the session ("element 0 of tensors does not require grad").
        import numpy as np
        import torch

        from grad_trainer.losses import CrossEntropy, Datum, Linear

        eng, ref = engine(), engine()
        eng.micro_batch_tokens = ref.micro_batch_tokens = 32  # the zero datum gets a micro-batch of its own
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:2]]
        zero = Datum(tokens=datums[0].tokens, weights=np.zeros(len(datums[0].tokens), np.float32))
        nothing = eng.forward_backward([zero], CrossEntropy())
        self.assertEqual((nothing["loss"], nothing["trained_tokens"], nothing["weight_sum"]), (0.0, 0.0, 0.0))
        self.assertTrue(all(p.grad is None for p in eng.params.values()))
        coefficients = Datum(tokens=zero.tokens, coefficients=zero.weights)
        self.assertEqual(eng.forward_backward([coefficients], Linear())["trained_tokens"], 0.0)
        scale = 1 / sum(float(d.weights.sum()) for d in datums)
        eng.forward_backward([zero, *datums], CrossEntropy(scale))
        ref.forward_backward(datums, CrossEntropy(scale))
        for name, param in eng.params.items():
            torch.testing.assert_close(param.grad, ref.params[name].grad, rtol=1e-5, atol=1e-7)

    def test_a_failed_or_aborted_call_leaves_the_pending_gradient_as_it_was(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.engine import OpAborted
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import CrossEntropy, Datum

        eng = engine()
        eng.micro_batch_tokens = 32  # several micro-batches, so the abort lands mid-call
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:6]]
        eng.forward_backward(datums[:2], CrossEntropy())
        before = grads(eng)
        calls = iter(range(100))
        with self.assertRaises(OpAborted):
            eng.forward_backward(datums, CrossEntropy(), abort=lambda: next(calls) >= 1)
        for name, grad in grads(eng).items():
            torch.testing.assert_close(grad, before[name])
        self.assertEqual(eng.pending_calls, 1)
        with self.assertRaisesRegex(RecipeDataError, "no weights"):
            eng.forward_backward([Datum(tokens=datums[0].tokens)], CrossEntropy())
        with self.assertRaisesRegex(RecipeDataError, r"weights\[0\] must be 0"):
            eng.forward_backward([Datum(tokens=np.array([1, 2]), weights=np.ones(2, np.float32))], CrossEntropy())
        with self.assertRaisesRegex(RecipeDataError, "vocabulary"):
            eng.check_tokens([Datum(tokens=np.array([1, 10**9]))])

    def test_optim_step_applies_every_adamw_field_and_is_a_no_op_with_nothing_pending(self) -> None:
        import torch

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy

        eng = engine()
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:2]]
        self.assertIsNone(eng.optim_step(AdamW(lr=1e-3)))
        self.assertEqual(eng.step, 0)
        eng.forward_backward(datums, CrossEntropy())
        self.assertGreater(eng.optim_step(AdamW(lr=1e-3, beta2=0.99, weight_decay=0.1)), 0.0)
        group = eng.optimizer.param_groups[0]
        self.assertEqual((group["betas"], group["weight_decay"], group["lr"]), ((0.9, 0.99), 0.1, 1e-3))
        # beta2 changed between steps takes effect: the second moment follows it.
        eng.forward_backward(datums, CrossEntropy())
        param = next(iter(eng.params.values()))
        v_before = eng.optimizer.state[param]["exp_avg_sq"].clone()
        g = param.grad.clone()
        norm = eng.optim_step(AdamW(lr=1e-3, beta2=0.5))
        clipped = g * min(1.0, 1.0 / (norm + 1e-6))
        torch.testing.assert_close(eng.optimizer.state[param]["exp_avg_sq"], 0.5 * v_before + 0.5 * clipped**2)
        self.assertEqual(eng.step, 2)
        self.assertTrue(all(p.grad is None for p in eng.params.values()))


class ForwardTests(TorchCase):
    def test_forward_logprobs_line_up_with_the_tokens_and_reproduce_the_loss(self) -> None:
        import numpy as np

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy, Datum

        eng = engine()
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:3]]
        logprobs, metrics = eng.forward(datums)
        self.assertEqual([len(x) for x in logprobs], [len(d.tokens) for d in datums])
        self.assertTrue(all(x[0] == 0.0 and (x[1:] < 0).all() for x in logprobs))
        total = sum(float(d.weights.sum()) for d in datums)
        nll = -sum(float((d.weights * lp).sum()) for d, lp in zip(datums, logprobs)) / total
        assert metrics is not None
        self.assertAlmostEqual(metrics["loss"], nll, places=5)
        self.assertAlmostEqual(eng.forward_backward(datums, CrossEntropy(), backward=False)["loss"], nll, places=5)
        # A fresh LoRA is the base; a trained one isn't, and weights="base" still is.
        bare = [Datum(tokens=d.tokens) for d in datums]
        self.assertIsNone(eng.forward(bare)[1])
        base_before = eng.forward(bare, weights="base")[0]
        np.testing.assert_allclose(base_before[0], logprobs[0], atol=1e-5)
        for _ in range(3):
            eng.forward_backward(datums, CrossEntropy())
            eng.optim_step(AdamW(lr=5e-2))
        tuned = eng.forward(bare)[0]
        self.assertGreater(float(np.abs(tuned[0] - logprobs[0]).max()), 1e-3)
        np.testing.assert_allclose(eng.forward(bare, weights="base")[0][0], base_before[0], atol=1e-5)
        np.testing.assert_allclose(eng.forward(bare, weights="initial")[0][0], base_before[0], atol=1e-5)
        np.testing.assert_allclose(eng.forward(bare)[0][0], tuned[0], atol=1e-6)  # swapped back

    def test_initial_weights_are_the_starting_adapter_of_a_trainer_from_an_artifact(self) -> None:
        import numpy as np

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy, Datum

        first = engine()
        datums = [first.render(r["messages"])[0] for r in RECORDS[:3]]
        for _ in range(3):
            first.forward_backward(datums, CrossEntropy())
            first.optim_step(AdamW(lr=5e-2))
        artifact = self.tmpdir() / "artifact"
        first.export_peft(artifact)
        bare = [Datum(tokens=d.tokens) for d in datums]
        sft = first.forward(bare)[0]
        second = engine(adapter_dir=artifact)
        np.testing.assert_allclose(second.forward(bare)[0][0], sft[0], atol=1e-5)
        second.forward_backward(datums, CrossEntropy())
        second.optim_step(AdamW(lr=5e-2))
        np.testing.assert_allclose(second.forward(bare, weights="initial")[0][0], sft[0], atol=1e-5)
        self.assertGreater(float(np.abs(second.forward(bare, weights="base")[0][0] - sft[0]).max()), 1e-3)

    def test_packed_datums_score_like_each_alone_and_nothing_crosses_a_boundary(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum

        eng = engine()
        eng.varlen = True  # pack every datum into one row (CPU attention per segment)
        texts = [[5, 6, 7, 8, 9], [11, 11, 11], [42, 7, 77, 3, 3, 3, 9]]
        datums = [Datum(tokens=np.array(t)) for t in texts]
        packed = eng.forward(datums)[0]
        eng.varlen = False
        for d, lp in zip(datums, packed):
            alone = eng.forward([d])[0][0]
            np.testing.assert_allclose(lp, alone, atol=1e-5)
            self.assertEqual(lp[0], 0.0)


class StateTests(TorchCase):
    def test_save_and_load_state_resume_exactly_with_pending_gradients(self) -> None:
        import torch

        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.losses import CrossEntropy

        eng = engine()
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:4]]
        for _ in range(2):
            eng.forward_backward(datums, CrossEntropy())
            eng.optim_step(AdamW(lr=1e-2))
        eng.forward_backward(datums[:2], CrossEntropy())  # pending, not stepped
        directory = self.tmpdir() / "state"
        eng.save_state(directory, last_applied_seq=7)
        self.assertTrue((directory / "adapter_model.safetensors").is_file())
        lora = LoraEngine.saved_lora(directory)
        resumed = LoraEngine.load(QWEN_ID, {"kind": "lora", **lora}, device=torch.device("cpu"), seed=99, adapter_dir=directory)
        meta = resumed.load_state(directory)
        self.assertEqual((resumed.step, resumed.pending_calls, meta["last_applied_seq"]), (2, 1, 7))
        self.assertIsNone(resumed.initial)  # a fresh LoRA's starting point is the base
        for engine_ in (eng, resumed):
            engine_.optim_step(AdamW(lr=1e-2))
        a = eng.forward_backward(datums, CrossEntropy(), backward=False)["loss"]
        b = resumed.forward_backward(datums, CrossEntropy(), backward=False)["loss"]
        self.assertAlmostEqual(a, b, places=6)


class SampleTests(TorchCase):
    def test_samples_carry_the_models_raw_logprobs_and_a_finish_reason(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum

        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        out = eng.sample([prompt, prompt[:-1]], num_samples=3, max_tokens=6, temperature=0.8, top_p=0.9, seed=3)
        self.assertEqual([len(group) for group in out], [3, 3])
        for sample in out[0]:
            self.assertEqual(len(sample["tokens"]), len(sample["logprobs"]))
            self.assertIn(sample["finish_reason"], ("stop", "length"))
            self.assertLessEqual(len(sample["tokens"]), 6)
            full = Datum(tokens=np.array(prompt + sample["tokens"]))
            scored = eng.forward([full])[0][0][len(prompt) :]
            np.testing.assert_allclose(scored, sample["logprobs"], atol=1e-4)
        again = eng.sample([prompt, prompt[:-1]], num_samples=3, max_tokens=6, temperature=0.8, top_p=0.9, seed=3)
        self.assertEqual([s["tokens"] for s in again[0]], [s["tokens"] for s in out[0]])
        greedy = eng.sample([prompt], num_samples=2, max_tokens=5, temperature=0.0, top_p=1.0)[0]
        self.assertEqual(greedy[0]["tokens"], greedy[1]["tokens"])
        # A token-id stop ends the sample on it (the stop token is kept).
        first = greedy[0]["tokens"][1]
        stopped = eng.sample([prompt], num_samples=1, max_tokens=5, temperature=0.0, top_p=1.0, stop=[first])[0][0]
        self.assertEqual((stopped["tokens"], stopped["finish_reason"]), (greedy[0]["tokens"][:2], "stop"))
        with self.assertRaisesRegex(Exception, "over this trainer"):
            eng.sample([prompt], num_samples=1, max_tokens=eng.max_len, temperature=1.0, top_p=1.0)

    def test_sample_holds_one_step_of_logits_not_every_steps(self) -> None:
        """Regression (H100, qwen3-0.6b): ``output_logits=True`` kept every step's float32
        ``[rows, vocab]`` logits for the whole generate call (608 KB a token at Qwen3's
        vocabulary), so a 256-prompt sample with max_tokens 512 ran out of GPU memory inside
        the KV budget, and 64 prompts peaked at 62 GiB on a 0.6B model."""
        from unittest import mock

        import numpy as np

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.losses import Datum

        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Count."}])
        outputs = []

        def recording(*args, **kwargs):
            out = generate(*args, **kwargs)
            outputs.append(out[0])
            return out

        generate = tc.generate
        with mock.patch.object(tc, "generate", recording):
            out = eng.sample([prompt, prompt[:-2]], num_samples=2, max_tokens=7, temperature=1.3, top_p=0.7, stop=[], seed=5)
        self.assertTrue(outputs)
        self.assertTrue(all(getattr(o, "logits", None) is None for o in outputs))
        for p, group in zip([prompt, prompt[:-2]], out):
            for s in group:
                self.assertEqual((len(s["tokens"]), len(s["logprobs"])), (7, 7))
                scored = eng.forward([Datum(tokens=np.array(p + s["tokens"]))])[0][0][len(p) :]
                np.testing.assert_allclose(scored, s["logprobs"], atol=1e-4)  # raw: not temperature 1.3 or top-p

    def test_batched_generation_with_varlen_attention_matches_one_prompt_at_a_time(self) -> None:
        """Regression: a model loaded for packed varlen training (CUDA) generated left-padded
        batches with no attention mask, so short prompts attended the padding (distillation's
        student samples too). tc.generate switches to padded SDPA."""
        from transformers import GenerationConfig

        from grad_trainer.backends import torch_common as tc

        eng = engine()
        eng.lm.config.get_text_config()._attn_implementation = tc.VARLEN_ATTENTION
        prompts = [eng.prompt_tokens([{"role": "user", "content": "Hi " * n}]) for n in (1, 9)]
        config = GenerationConfig(max_new_tokens=4, do_sample=False, pad_token_id=eng.pad_id, use_cache=True)
        batched, width = tc.generate(eng.model, prompts, pad_id=eng.pad_id, device=eng.device, config=config)
        for row, prompt in enumerate(prompts):
            alone, w = tc.generate(eng.model, [prompt], pad_id=eng.pad_id, device=eng.device, config=config)
            self.assertEqual(batched[row, width:].tolist(), alone[0, w:].tolist())
        self.assertEqual(eng.lm.config.get_text_config()._attn_implementation, tc.VARLEN_ATTENTION)
