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
        losses = {}
        for reduction in ("per_token", "per_example"):
            config = {**CONFIG, "reduction": reduction}
            recipe, hand = self._recipe(config), self._hand_loop(config)
            self.assertEqual(len(recipe), 6)
            self.assertLess(recipe[-1], recipe[0], reduction)  # it trains
            for step, (a, b) in enumerate(zip(recipe, hand)):
                self.assertAlmostEqual(a, b, delta=1e-6, msg=f"{reduction} step {step + 1}")
            losses[reduction] = recipe
        # The records' trained lengths differ, so the two reductions are different numbers
        # (else this would test one of them twice).
        self.assertGreater(abs(losses["per_token"][0] - losses["per_example"][0]), 1e-3)

    def test_the_per_example_mean_is_the_mean_of_each_examples_token_mean(self) -> None:
        """The recipe's reductions against autograd over an unpacked HF forward, so the parity
        above can't pass with both sides wrong in the same way."""
        import torch

        config = {**CONFIG, "epochs": 1, "batch_size": 12}  # step 1 reports the loss before its update
        eng = engine(config["seed"])
        batch = next(batches(config))
        means, total, count = [], 0.0, 0
        with torch.no_grad():
            for record in batch:
                d = eng.render(record["messages"])[0]
                ids = torch.as_tensor(d.tokens)
                logits = eng.model(input_ids=ids[None]).logits[0].float()
                nll = -torch.log_softmax(logits[:-1], -1).gather(-1, ids[1:, None]).squeeze(-1)
                w = torch.as_tensor(d.weights[1:])
                means.append(float((nll * w).sum() / w.sum()))
                total, count = total + float((nll * w).sum()), count + int(w.sum())
        for reduction, want in (("per_token", total / count), ("per_example", sum(means) / len(means))):
            got = self._recipe({**config, "reduction": reduction})[0]
            self.assertAlmostEqual(got, want, delta=1e-5, msg=reduction)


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
            eng.forward([Datum(tokens=np.array([1, 10**9]))])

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


class SampleTests(TorchCase):
    def test_samples_carry_logprobs_and_a_finish_reason(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum

        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        out = eng.sample([prompt, prompt[:-1]], num_samples=3, max_tokens=6, temperature=1.0, top_p=1.0, seed=3)
        self.assertEqual([len(group) for group in out], [3, 3])
        for sample in out[0]:
            self.assertEqual(len(sample["tokens"]), len(sample["logprobs"]))
            self.assertIn(sample["finish_reason"], ("stop", "length"))
            self.assertLessEqual(len(sample["tokens"]), 6)
            full = Datum(tokens=np.array(prompt + sample["tokens"]))
            scored = eng.forward([full])[0][0][len(prompt) :]
            np.testing.assert_allclose(scored, sample["logprobs"], atol=1e-4)
        again = eng.sample([prompt, prompt[:-1]], num_samples=3, max_tokens=6, temperature=1.0, top_p=1.0, seed=3)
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
        import torch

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
        self.assertTrue(all(getattr(o, "logits", None) is None and getattr(o, "scores", None) is None for o in outputs))
        for p, group in zip([prompt, prompt[:-2]], out):
            for s in group:
                self.assertEqual((len(s["tokens"]), len(s["logprobs"])), (7, 7))
                # The sampling distribution's: logits over 1.3, renormalised over the nucleus,
                # so never below the plain log-prob over 1.3 (and <= 0).
                ids = torch.tensor([p + s["tokens"]])
                with torch.no_grad():
                    logits = eng.model(input_ids=ids).logits[0, len(p) - 1 : -1].float()
                tempered = torch.log_softmax(logits / 1.3, -1).gather(-1, torch.tensor(s["tokens"])[:, None]).squeeze(-1).numpy()
                self.assertTrue((np.array(s["logprobs"]) >= tempered - 1e-5).all() and (np.array(s["logprobs"]) <= 1e-6).all())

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


def trained_engine(**kwargs):
    """An engine whose LoRA is not the base (two steps on random tokens) and the datums."""
    import numpy as np

    from grad_trainer.engine import AdamW
    from grad_trainer.losses import CrossEntropy, Datum

    eng = engine(**kwargs)
    rng = np.random.default_rng(0)
    tokens = [rng.integers(3, 500, size=n) for n in (9, 4, 13, 6, 2)]
    datums = [Datum(tokens=t, weights=np.r_[0, rng.random(len(t) - 1)].astype(np.float32)) for t in tokens]
    for _ in range(2):
        eng.forward_backward(datums, CrossEntropy())
        eng.optim_step(AdamW(lr=5e-2))
    return eng, datums


class NumericsTests(TorchCase):
    """The engine against plain autograd and torch's AdamW: the numbers a client relies on."""

    def test_weights_i_trains_predicting_token_i_and_logprobs_equal_an_unpacked_hf_forward(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.losses import CrossEntropy, Datum

        eng, datums = trained_engine()
        logprobs = eng.forward([Datum(tokens=d.tokens) for d in datums])[0]
        with torch.no_grad():
            for d, lp in zip(datums, logprobs):
                ids = torch.as_tensor(d.tokens)
                logits = eng.model(input_ids=ids[None]).logits[0].float()
                ref = torch.log_softmax(logits[:-1], -1).gather(-1, ids[1:, None]).squeeze(-1).numpy()
                self.assertEqual(lp[0], 0.0)
                np.testing.assert_allclose(lp[1:], ref, atol=1e-5)
        for k in (1, 5, 12):
            w = np.zeros(13, np.float32)
            w[k] = 1.0
            out = eng.forward_backward([Datum(tokens=datums[2].tokens, weights=w)], CrossEntropy(), backward=False)
            self.assertAlmostEqual(out["loss"], -float(logprobs[2][k]), places=5)

    def test_padded_micro_batches_and_varlen_packing_score_like_each_datum_alone(self) -> None:
        import numpy as np

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.losses import Datum

        eng, datums = trained_engine()
        bare = [Datum(tokens=d.tokens) for d in datums]
        alone = [eng.forward([d])[0][0] for d in bare]
        for micro in (16, 4096):  # several padded micro-batches, then one
            eng.micro_batch_tokens = micro
            for a, b in zip(alone, eng.forward(bare)[0]):
                np.testing.assert_allclose(b, a, atol=1e-5)
        # Varlen packing with the varlen attention (its per-segment SDPA path on CPU), datums
        # out of length order: outputs come back in request order, nothing crosses a boundary.
        text = eng.lm.config.get_text_config()
        text._attn_implementation, eng.varlen = tc.VARLEN_ATTENTION, True
        try:
            for a, b in zip(alone, eng.forward(bare)[0]):
                np.testing.assert_allclose(b, a, atol=1e-5)
        finally:
            text._attn_implementation, eng.varlen = "sdpa", False

    def test_linear_with_the_gradient_of_a_custom_loss_is_that_loss_under_autograd(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.losses import Datum, Linear

        eng, datums = trained_engine()

        def custom(lp: torch.Tensor) -> torch.Tensor:  # nonlinear in the log-probs
            return (torch.exp(lp) * torch.arange(1, len(lp) + 1)).sum() - 0.3 * (lp**2).sum()

        total = torch.zeros(())
        for d in datums:
            ids = torch.as_tensor(d.tokens)
            logits = eng.model(input_ids=ids[None]).logits[0].float()
            total = total + custom(torch.log_softmax(logits[:-1], -1).gather(-1, ids[1:, None]).squeeze(-1))
        total.backward()
        reference = {n: p.grad.clone() for n, p in eng.params.items()}
        for p in eng.params.values():
            p.grad = None
        coefficients = []
        for lp in eng.forward([Datum(tokens=d.tokens) for d in datums])[0]:
            x = torch.tensor(lp[1:], dtype=torch.float64, requires_grad=True)
            custom(x).backward()
            coefficients.append(np.r_[0.0, x.grad.numpy()].astype(np.float32))
        eng.forward_backward([Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coefficients)], Linear())
        for name, grad in reference.items():
            torch.testing.assert_close(eng.params[name].grad, grad, rtol=1e-6, atol=1e-5)

    def test_split_calls_then_one_step_equal_one_big_batch_then_one_step(self) -> None:
        import torch

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy

        whole, _ = trained_engine()
        split, datums = trained_engine()
        whole.forward_backward(datums, CrossEntropy())
        scale = 1 / sum(float(d.weights.sum()) for d in datums)
        for part in (datums[:1], datums[1:3], datums[3:]):
            split.forward_backward(part, CrossEntropy(scale))
        self.assertEqual(split.pending_calls, 3)
        whole.optim_step(AdamW(lr=1e-2))
        split.optim_step(AdamW(lr=1e-2))
        self.assertEqual((split.pending_calls, split.step), (0, whole.step))
        for name, param in whole.params.items():
            torch.testing.assert_close(param, split.params[name], rtol=1e-5, atol=1e-7)

    def test_optim_step_is_torch_adamw_with_every_field_from_the_call(self) -> None:
        import copy

        import torch

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy

        eng, datums = trained_engine()
        ref = {n: p.detach().clone().requires_grad_(True) for n, p in eng.params.items()}
        ref_opt = torch.optim.AdamW(list(ref.values()), lr=0.0)
        ref_opt.load_state_dict(copy.deepcopy(eng.optimizer.state_dict()))  # it shares tensors otherwise
        steps = [
            AdamW(lr=3e-3, beta1=0.5, beta2=0.7, eps=1e-3, weight_decay=0.1, grad_clip_norm=0.0),
            AdamW(lr=2e-2, beta1=0.8, beta2=0.99, eps=1e-6, grad_clip_norm=0.05),
            AdamW(lr=1e-2),
        ]
        for adam in steps:
            eng.forward_backward(datums, CrossEntropy())
            for name, param in eng.params.items():
                ref[name].grad = param.grad.clone()
            if adam.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(ref.values()), adam.grad_clip_norm)
            for group in ref_opt.param_groups:
                group.update(lr=adam.lr, betas=(adam.beta1, adam.beta2), eps=adam.eps, weight_decay=adam.weight_decay)
            ref_opt.step()
            ref_opt.zero_grad()
            eng.optim_step(adam)
            for name, param in eng.params.items():
                torch.testing.assert_close(param, ref[name], rtol=0, atol=0)
        # Nothing pending: weights and AdamW state untouched, even with a large weight decay.
        before = {n: p.detach().clone() for n, p in eng.params.items()}
        moments = {n: eng.optimizer.state[p]["exp_avg"].clone() for n, p in eng.params.items()}
        self.assertIsNone(eng.optim_step(AdamW(lr=1.0, weight_decay=0.9)))
        self.assertEqual(eng.step, 5)
        for name, param in eng.params.items():
            self.assertTrue(torch.equal(param, before[name]))
            self.assertTrue(torch.equal(eng.optimizer.state[param]["exp_avg"], moments[name]))

    def test_datums_that_train_nothing_skip_compute_and_the_step_after_is_a_zero_gradient_step(self) -> None:
        """They never run through the model (an RL group with all-zero advantages is free), and
        an optim_step after only such calls is torch's AdamW step on a zero gradient (moments
        decay, the step counts), not a skip."""
        import numpy as np
        import torch

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import Datum, Linear

        eng, datums = trained_engine()
        calls: list[int] = []
        hook = eng.lm.model.register_forward_pre_hook(lambda m, a, kw: calls.append(1), with_kwargs=True)
        zero = [Datum(tokens=d.tokens, coefficients=np.zeros(len(d.tokens), np.float32)) for d in datums]
        out = eng.forward_backward(zero, Linear())
        hook.remove()
        self.assertEqual((calls, out["tokens"], out["trained_tokens"], eng.pending_calls), ([], 34.0, 0.0, 1))
        before = {n: p.detach().clone() for n, p in eng.params.items()}
        self.assertEqual(eng.optim_step(AdamW(lr=1e-2)), 0.0)
        self.assertEqual(eng.step, 3)
        self.assertTrue(any(not torch.equal(p, before[n]) for n, p in eng.params.items()))  # momentum moved it

class ResumeTests(TorchCase):
    def test_parking_and_resuming_equals_never_parking(self) -> None:
        """Pending gradients, AdamW state, RNG, step and last_applied_seq round-trip exactly:
        the same later ops (an unseeded sample included) give bit-identical weights."""
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.losses import CrossEntropy

        a, datums = trained_engine()
        a.forward_backward(datums[:2], CrossEntropy(scale=0.01))  # pending at the park
        a.sample([datums[0].tokens.tolist()], num_samples=1, max_tokens=3, temperature=1.0, top_p=1.0)
        directory = self.tmpdir() / "state"
        a.save_state(directory, last_applied_seq=11)
        rng = tc.rng_state()
        b = LoraEngine.load(QWEN_ID, {"kind": "lora", **LoraEngine.saved_lora(directory)}, device=torch.device("cpu"), seed=99, adapter_dir=directory)
        meta = b.load_state(directory)
        self.assertEqual((b.step, b.pending_calls, meta["last_applied_seq"]), (a.step, a.pending_calls, 11))
        for name, param in a.params.items():
            self.assertTrue(torch.equal(param, b.params[name]) and torch.equal(param.grad, b.params[name].grad))
        runs = []
        for eng in (a, b):  # one process, one global RNG: each continues from the saved state
            tc.set_rng_state(rng)
            samples = eng.sample([datums[1].tokens.tolist()], num_samples=2, max_tokens=5, temperature=1.0, top_p=1.0)
            eng.forward_backward(datums[2:], CrossEntropy(scale=0.01))
            eng.optim_step(AdamW(lr=1e-2, beta2=0.9))
            eng.forward_backward(datums, CrossEntropy())
            eng.optim_step(AdamW(lr=1e-2))
            runs.append(([s["tokens"] for s in samples[0]], eng))
        self.assertEqual(runs[0][0], runs[1][0])
        for name, param in a.params.items():
            self.assertTrue(torch.equal(param, b.params[name]), name)
            self.assertTrue(torch.equal(a.optimizer.state[param]["exp_avg_sq"], b.optimizer.state[b.params[name]]["exp_avg_sq"]))
        self.assertEqual(a.step, b.step)

    def test_a_resumed_from_artifact_trainer_keeps_its_initial_weights(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.losses import CrossEntropy, Datum

        first, datums = trained_engine()
        artifact = self.tmpdir() / "artifact"
        first.export_peft(artifact)
        bare = [Datum(tokens=d.tokens) for d in datums]
        sft = first.forward(bare)[0]
        second = engine(adapter_dir=artifact)
        second.forward_backward(datums, CrossEntropy())
        second.optim_step(AdamW(lr=5e-2))
        state = self.tmpdir() / "state"
        second.save_state(state)
        third = LoraEngine.load(QWEN_ID, {"kind": "lora", **LoraEngine.saved_lora(state)}, device=torch.device("cpu"), seed=1, adapter_dir=state)
        third.load_state(state)
        for a, b in zip(third.forward(bare, weights="initial")[0], sft):
            np.testing.assert_allclose(a, b, atol=1e-5)
        for a, b in zip(third.forward(bare)[0], second.forward(bare)[0]):
            np.testing.assert_allclose(a, b, atol=1e-6)


class SampleEdgeTests(TorchCase):
    def test_sample_refuses_empty_and_out_of_vocabulary_prompts_as_data_errors(self) -> None:
        """Regression: an out-of-vocabulary prompt id was an IndexError (a device-side assert on
        CUDA) and an empty prompt a reshape error: both failed the trainer instead of the op."""
        from grad_trainer.errors import RecipeDataError

        eng = engine()
        for prompt, message in (([], "no tokens"), ([5, 10**8], "vocabulary")):
            with self.assertRaisesRegex(RecipeDataError, message):
                eng.sample([[5, 6], prompt], num_samples=1, max_tokens=3, temperature=1.0, top_p=1.0)

    def test_a_stop_list_replaces_the_bases_stops_and_tokens_end_at_the_stop(self) -> None:
        """Regression: ``stop=[]`` still stopped at the base's EOS (transformers merges the
        checkpoint's generation_config) and returned the padding after it as sampled tokens."""
        eng = engine()
        eos = eng.stop_ids()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        stopped = eng.sample([prompt] * 4, num_samples=4, max_tokens=40, temperature=1.0, top_p=1.0, seed=1)
        flat = [s for group in stopped for s in group]
        self.assertTrue(any(s["finish_reason"] == "stop" for s in flat))  # the seed makes some stop early
        for s in flat:
            ends = [k for k, t in enumerate(s["tokens"]) if t in eos]
            if s["finish_reason"] == "stop":
                self.assertEqual(ends, [len(s["tokens"]) - 1])
            else:
                self.assertEqual((ends, len(s["tokens"])), ([], 40))
        for s in [s for group in eng.sample([prompt] * 4, num_samples=4, max_tokens=40, temperature=1.0, top_p=1.0, seed=1, stop=[]) for s in group]:
            self.assertEqual((s["finish_reason"], len(s["tokens"]), len(s["logprobs"])), ("length", 40, 40))
        for s in [s for group in eng.sample([prompt] * 4, num_samples=4, max_tokens=40, temperature=1.0, top_p=1.0, seed=1, stop=["e"]) for s in group]:
            if s["finish_reason"] == "stop":
                self.assertTrue(s["text"].endswith("e") or "e" in eng.tokenizer.decode(s["tokens"][-1:]), s["text"])
                self.assertNotIn("e", eng.tokenizer.decode(s["tokens"][:-1]))
            else:
                self.assertNotIn("e", s["text"])

    def test_the_checkpoints_generation_config_does_not_change_the_sampling_distribution(self) -> None:
        """A generation_config.json's repetition penalty, top_k or min_p would sample from a
        distribution other than the one ``logprobs`` and ``forward`` report."""
        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        plain = eng.sample([prompt], num_samples=3, max_tokens=12, temperature=1.0, top_p=1.0, seed=5, stop=[])
        config = eng.lm.generation_config
        config.repetition_penalty, config.top_k, config.min_p = 50.0, 2, 0.5
        skewed = eng.sample([prompt], num_samples=3, max_tokens=12, temperature=1.0, top_p=1.0, seed=5, stop=[])
        self.assertEqual([s["tokens"] for s in skewed[0]], [s["tokens"] for s in plain[0]])
        self.assertEqual(eng.lm.generation_config.repetition_penalty, 50.0)  # put back

    def test_an_aborted_sample_leaves_the_rng_where_it_was(self) -> None:
        """A drained sample runs again after the park: it must draw what it would have."""
        import torch

        from grad_trainer.engine import OpAborted

        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        before = torch.get_rng_state().clone()
        calls = iter(range(100))
        with self.assertRaises(OpAborted):
            eng.sample([prompt], num_samples=2, max_tokens=8, temperature=1.0, top_p=1.0, abort=lambda: next(calls) >= 3)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_kv_budget_chunks_and_length_order_return_samples_in_request_order(self) -> None:
        eng = engine()
        prompts = [eng.prompt_tokens([{"role": "user", "content": "Hi " * n}]) for n in (1, 30, 4, 60)]
        one = eng.sample(prompts, num_samples=2, max_tokens=6, temperature=0.0, top_p=1.0, stop=[])
        eng.sample_batch_tokens = 1  # one row per generate call
        many = eng.sample(prompts, num_samples=2, max_tokens=6, temperature=0.0, top_p=1.0, stop=[])
        self.assertEqual([[s["tokens"] for s in g] for g in one], [[s["tokens"] for s in g] for g in many])
        for p, group in zip(prompts, many):  # and each matches that prompt alone
            alone = eng.sample([p], num_samples=1, max_tokens=6, temperature=0.0, top_p=1.0, stop=[])[0][0]
            self.assertEqual(group[0]["tokens"], alone["tokens"])

    def test_sampling_under_gradient_checkpointing_uses_the_kv_cache_and_restores_train_mode(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum

        eng = engine(gradient_checkpointing=True)
        short = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        long = eng.prompt_tokens([{"role": "user", "content": "Tell me a long story about " * 6}])
        widths: list[int] = []
        hook = eng.lm.model.register_forward_pre_hook(lambda m, a, kw: widths.append(kw["input_ids"].shape[1]), with_kwargs=True)
        out = eng.sample([long, short], num_samples=2, max_tokens=6, temperature=1.0, top_p=1.0, seed=4, stop=[])
        hook.remove()
        self.assertEqual(widths, [len(long)] + [1] * 5)  # prefill, then one token a step
        self.assertTrue(eng.model.training and eng.lm.is_gradient_checkpointing)
        for prompt, group in zip([long, short], out):  # the short prompt was left-padded
            for s in group:
                scored = eng.forward([Datum(tokens=np.array(prompt + s["tokens"]))])[0][0][len(prompt) :]
                np.testing.assert_allclose(scored, s["logprobs"], atol=1e-5)

    def test_sample_batch_tokens_scales_on_large_cuda_gpu(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        import torch

        from grad_trainer.engine import LoraEngine

        eng = LoraEngine.load(QWEN_ID, ADAPTER, device=torch.device("cpu"), seed=7, micro_batch_tokens=2048)
        self.assertEqual(eng.sample_batch_tokens, 4 * 2048)
        with mock.patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=80 * 2**30)):
            big = LoraEngine(
                resolved=eng.resolved,
                tokenizer=eng.tokenizer,
                model=eng.model,
                lora=eng.lora,
                device=torch.device("cuda", 0),
                max_len=eng.max_len,
                micro_batch_tokens=2048,
                template_revision=eng.template_revision,
            )
            self.assertEqual(big.sample_batch_tokens, 8 * 2048)
        with mock.patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=24 * 2**30)):
            small = LoraEngine(
                resolved=eng.resolved,
                tokenizer=eng.tokenizer,
                model=eng.model,
                lora=eng.lora,
                device=torch.device("cuda", 0),
                max_len=eng.max_len,
                micro_batch_tokens=2048,
                template_revision=eng.template_revision,
            )
            self.assertEqual(small.sample_batch_tokens, 4 * 2048)


class FailedOpTests(TorchCase):
    def test_oversized_interactive_checkpoints(self) -> None:
        from unittest import mock

        from grad_trainer.session import Outcome, Session, _drive
        from grad_trainer.worker import ServerError, TrainerWorker, _JobState

        model = engine()
        self.addCleanup(model.close)
        for reason in ("park", "drain", "close", "autosave", "save_state"):
            with self.subTest(reason=reason):
                state = _JobState(job_id="trn_test", attempt=1, kind="trainer")
                if reason == "drain":
                    state.stop.set()
                spec = {"idle_timeout_s": 0 if reason == "park" else 60, "autosave_every": 1}
                root = self.tmpdir()
                session = Session(model)
                session.ready = lambda: {}
                session.sampling = None
                session.step = 1
                session.prepare = lambda op: lambda: Outcome({"skipped": False}, 0)
                worker = mock.Mock()
                worker._until_answered.side_effect = lambda label, call: call()
                worker._upload.side_effect = lambda *args: TrainerWorker._upload(worker, *args)
                worker._complete.side_effect = lambda state, body: body
                saved = []
                results = []

                def post(state, path, body, **kwargs):
                    if path == "ops/next":
                        seq = body["after_seq"] + 1
                        if reason == "autosave" and seq <= 2:
                            return {"op": {"seq": seq, "type": "optim_step", "request": {}}}
                        if reason == "save_state" and seq == 1:
                            return {"op": {"seq": seq, "type": "save_state", "request": {}}}
                        return {"close": True}
                    if path == "uploads":
                        if worker._upload.call_count <= (2 if reason == "autosave" else 1):
                            raise ServerError(422, "encrypted_model_too_large", "too large", "uploads")
                        return {"url": "synthetic", "upload_id": body["sha256"]}
                    if path == "states":
                        saved.append(body["reason"])
                        return {"checkpoint_id": "saved"}
                    if path.endswith("/result"):
                        results.append(body["status"])
                    else:
                        self.assertEqual(path, "ready")
                    return {}

                worker._post.side_effect = post
                with mock.patch("grad_trainer.session.logs.log") as log:
                    outcome = _drive(worker, state, root, spec, model.device, session)
                worker._complete.assert_called_once()
                self.assertEqual(list(root.glob("state-*")), [])
                if reason in ("autosave", "save_state"):
                    self.assertEqual(outcome["status"], "completed")
                    self.assertEqual(saved, ["close"])
                    if reason == "autosave":
                        self.assertEqual(results, ["done", "done"])
                        log.assert_called_once()
                    else:
                        self.assertEqual(results, ["failed"])
                else:
                    self.assertEqual(outcome["status"], "failed")
                    self.assertIn("encrypted storage limit", outcome["error"])
                    self.assertEqual(saved, [])
                    worker.client.put_file.assert_not_called()

    def test_an_unexpected_error_in_an_atomic_op_fails_the_op_and_keeps_the_trainer(self) -> None:
        """Regression (r1sdk's cross-area note): a RuntimeError in forward_backward, forward,
        sample or render abandoned the session, failing the trainer, though those ops change
        nothing when they fail. optim_step and the worker's own lease and transport errors still
        fail it."""
        import torch

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import failed_op
        from grad_trainer.worker import BundleTooLarge, LeaseLost, ServerUnreachable

        cpu = torch.device("cpu")
        for op in ("forward_backward", "forward", "sample", "render", "export", "save_state"):
            error = failed_op(op, RuntimeError("index out of range in self"), cpu)
            self.assertEqual(error["code"], "op_failed")
            self.assertIn("RuntimeError: index out of range", error["message"])
        self.assertEqual(failed_op("forward", RecipeDataError("bad id"), cpu), {"code": "invalid_datum", "message": "bad id"})
        self.assertEqual(failed_op("forward", RuntimeError("CUDA out of memory. Tried"), cpu)["message"], "Out of GPU memory; send a smaller batch.")
        self.assertEqual(failed_op("export", BundleTooLarge("too big"), cpu)["code"], "op_failed")
        for op, exc in (("optim_step", RuntimeError("x")), ("save_state", ServerUnreachable("down")), ("export", LeaseLost("gone")), ("export", ServerUnreachable("down"))):
            with self.assertRaises(type(exc)):
                failed_op(op, exc, cpu)


def effective_configs(eng) -> list:
    """The generation configs ``generate`` actually ran with (after its merge with the model's)."""
    seen: list = []
    prepare = eng.lm._prepare_generation_config

    def spy(*args, **kwargs):
        out = prepare(*args, **kwargs)
        seen.append(out[0])
        return out

    eng.lm._prepare_generation_config = spy
    return seen


class SamplingDistributionTests(TorchCase):
    """Phase 2 design review, first finding: ``sample`` must draw from exactly the distribution
    the request names and report log-probs of that distribution (importance ratios and
    kl_sample_train read them)."""

    def setUp(self) -> None:
        import json
        import os
        import shutil

        from fixtures.tiny_models import ensure_tiny_models

        # The tiny Qwen3 with Qwen3's real sampling defaults (and penalties) in generation_config.json.
        root = self.tmpdir() / "tiny-qwen3-sampling"
        shutil.copytree(ensure_tiny_models()[QWEN_ID], root)
        config = json.loads((root / "generation_config.json").read_text()) if (root / "generation_config.json").is_file() else {}
        config.update(do_sample=True, temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.3, min_p=0.2, no_repeat_ngram_size=2)
        (root / "generation_config.json").write_text(json.dumps(config))
        paths = json.loads(os.environ.get("GRAD_MODEL_PATHS", "{}"))
        self.addCleanup(os.environ.__setitem__, "GRAD_MODEL_PATHS", json.dumps(paths))
        os.environ["GRAD_MODEL_PATHS"] = json.dumps({**paths, "test/tiny-qwen3-sampling": str(root)})

    def test_the_request_is_the_whole_sampling_setup_whatever_the_checkpoint_says(self) -> None:
        import torch

        from grad_trainer.engine import LoraEngine

        eng = LoraEngine.load("test/tiny-qwen3-sampling", ADAPTER, device=torch.device("cpu"), seed=7)
        self.assertEqual((eng.lm.generation_config.temperature, eng.lm.generation_config.top_k), (0.6, 20))  # it loaded
        seen = effective_configs(eng)
        built: list = []
        get = eng.lm._get_logits_processor
        eng.lm._get_logits_processor = lambda *a, **k: built.append(get(*a, **k)) or built[-1]
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        for temperature, top_p in ((1.0, 1.0), (0.7, 0.9), (0.0, 1.0)):
            eng.sample([prompt], num_samples=2, max_tokens=4, temperature=temperature, top_p=top_p, seed=1)
            c = seen[-1]
            # transformers' own sampling knobs are all neutral...
            self.assertEqual(
                (c.do_sample, c.temperature, c.top_p, c.top_k, c.repetition_penalty, c.min_p, c.no_repeat_ngram_size),
                (temperature > 0, 1.0, 1.0, 0, 1.0, None, 0),
            )
            # ...and the only processor is the engine's, applying exactly the request.
            (only,) = built[-1]
            warpers = [(type(w).__name__, getattr(w, "temperature", None), getattr(w, "top_p", None)) for w in only.warpers]
            want = [("TemperatureLogitsWarper", 0.7, None), ("TopPLogitsWarper", None, 0.9)] if temperature == 0.7 else []
            self.assertEqual(warpers, want, (temperature, top_p))
        self.assertEqual(eng.lm.generation_config.temperature, 0.6)  # put back for other callers

    def test_sample_logprobs_are_the_sampling_distributions(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum

        eng = LoraEngine.load("test/tiny-qwen3-sampling", ADAPTER, device=torch.device("cpu"), seed=7)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Say something."}])
        for temperature in (1.0, 0.7, 1.6):
            for s in eng.sample([prompt], num_samples=3, max_tokens=8, temperature=temperature, top_p=1.0, seed=2, stop=[])[0]:
                ids = torch.tensor([prompt + s["tokens"]])
                with torch.no_grad():
                    logits = eng.model(input_ids=ids).logits[0, len(prompt) - 1 : -1].float()
                want = torch.log_softmax(logits / temperature, -1).gather(-1, torch.tensor(s["tokens"])[:, None]).squeeze(-1)
                np.testing.assert_allclose(s["logprobs"], want.numpy(), atol=1e-5, err_msg=f"temperature {temperature}")
        # top_p < 1: the log-prob in the renormalised nucleus, never below the plain one.
        for s in eng.sample([prompt], num_samples=3, max_tokens=8, temperature=1.0, top_p=0.5, seed=2, stop=[])[0]:
            plain = eng.forward([Datum(tokens=np.array(prompt + s["tokens"]))])[0][0][len(prompt) :]
            self.assertTrue((np.array(s["logprobs"]) >= plain - 1e-5).all())
            self.assertTrue((np.array(s["logprobs"]) <= 1e-6).all())

    def test_sample_only_engine_skips_optimizer_and_supports_sample_forward_snapshot(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.losses import CrossEntropy, Datum
        from grad_trainer.session import Session, encode

        eng = LoraEngine.load(QWEN_ID, ADAPTER, device=torch.device("cpu"), seed=3, sample_only=True)
        self.assertTrue(eng.sample_only)
        self.assertIsNone(eng.optimizer)
        self.assertEqual(eng.params, {})
        self.assertFalse(eng.model.training)
        self.assertTrue(all(not p.requires_grad for p in eng.model.parameters()))

        # Training ops are rejected in sample_only mode
        datum = eng.render(RECORDS[0]["messages"])[0]
        with self.assertRaisesRegex(RecipeConfigError, "sample_only"):
            eng.forward_backward([datum], CrossEntropy())
        with self.assertRaisesRegex(RecipeConfigError, "sample_only"):
            eng.optim_step(AdamW(lr=1e-4))
        with self.assertRaisesRegex(RecipeConfigError, "sample_only"):
            eng.save_state(self.tmpdir() / "nope")

        # Sampling, forward, snapshot, and prompt/sampled token accounting all work cleanly
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hello"}])
        session = Session(eng)
        snap = session.run("snapshot", {}, seq=1)
        self.assertEqual(snap.result["snapshot"]["seq"], 1)
        out = session.sample(
            {
                "prompts": [{"tokens": encode(prompt, "int32")}],
                "num_samples": 2,
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "stop": [],
            },
            weights="snapshot:1",
        )
        self.assertEqual(out.prompt_tokens, 2 * len(prompt))
        self.assertEqual(out.sampled_tokens, 8)
        self.assertEqual(out.tokens, out.prompt_tokens + out.sampled_tokens)
        lps, _ = eng.forward([Datum(tokens=np.array(prompt))], weights="snapshot:1")
        self.assertEqual(len(lps[0]), len(prompt))
        eng.close()

        # Adapter-backed sample_only engine loads weights without optimizer or initial backup
        trained, _ = trained_engine()
        art_dir = self.tmpdir() / "art"
        trained.export_peft(art_dir)
        state_dir = self.tmpdir() / "state"
        trained.save_state(state_dir, last_applied_seq=4)
        adapted = LoraEngine.load(QWEN_ID, ADAPTER, device=torch.device("cpu"), seed=3, adapter_dir=state_dir, sample_only=True)
        meta = adapted.load_state(state_dir)
        self.assertEqual(meta["last_applied_seq"], 4)
        self.assertIsNone(adapted.optimizer)
        self.assertIsNone(adapted.initial)
        self.assertTrue(bool(adapted.params))
        self.assertTrue(all(not p.requires_grad for p in adapted.model.parameters()))
        lps_cur, _ = adapted.forward([Datum(tokens=np.array(prompt))], weights="current")
        lps_init, _ = adapted.forward([Datum(tokens=np.array(prompt))], weights="initial")
        np.testing.assert_allclose(lps_cur[0], lps_init[0], atol=1e-6)
        adapted.close()

    def test_sample_only_serve_resumes_from_park_with_applied_seq_and_live_snapshot(self) -> None:
        """Resuming a parked sample-only trainer (even started from_checkpoint) must honor
        the server's applied_seq and restore live snapshot keys without failing."""
        from types import SimpleNamespace

        from grad_trainer.session import encode, serve
        from grad_trainer.worker import _JobState

        trained, _ = trained_engine()
        state_dir = self.tmpdir() / "other-trainer-state"
        trained.save_state(state_dir, last_applied_seq=99)
        prompt = trained.prompt_tokens([{"role": "user", "content": "Hi"}])
        trained.close()

        seen_after_seqs: list[int] = []
        posted: list[tuple[str, dict[str, Any]]] = []
        next_answers: list[dict[str, Any]] = [
            {
                "op": {
                    "id": "op_3",
                    "seq": 3,
                    "type": "forward",
                    "request": {
                        "data": [{"tokens": encode(prompt, "int32")}],
                        "weights": "snapshot:1",
                        "temperature": 1.0,
                    },
                },
                "close": False,
                "samples": 0,
                "snapshots": [1],
            },
            {"op": None, "close": True, "samples": 0, "snapshots": [1]},
        ]

        class FakeWorker:
            def _phase(self, _s: Any, _p: str) -> None:
                pass

            def _load_resume(self, _j: Any, _d: Path) -> Any:
                return SimpleNamespace(checkpoint_dir=state_dir)

            def _load_base(self, _j: Any, _d: Path) -> Any:
                return None

            def _ref(self, _s: Any) -> dict[str, Any]:
                return {}

            def _until_answered(self, _label: str, fn: Any) -> Any:
                return fn()

            def _post(self, _s: Any, path: str, body: dict[str, Any], attempts: int = 1) -> dict[str, Any]:
                if path == "ops/next":
                    seen_after_seqs.append(int(body["after_seq"]))
                    return next_answers.pop(0) if next_answers else {"op": None, "close": True, "samples": 0, "snapshots": [1]}
                posted.append((path, body))
                return {"accepted": True}

            def _complete(self, _s: Any, body: dict[str, Any]) -> dict[str, Any]:
                return body

        job = {
            "trainer": {
                "model": QWEN_ID,
                "mode": "sample",
                "adapter": ADAPTER,
                "max_seq_len": 128,
                "idle_timeout_s": 60,
                "applied_seq": 2,
            }
        }
        state = _JobState(job_id="trn_sample_resume", attempt=1, kind="trainer")
        out = serve(FakeWorker(), job, state, self.tmpdir() / "resume-job")
        self.assertEqual(out["status"], "completed")
        self.assertEqual(seen_after_seqs[0], 2)
        op3 = [b for p, b in posted if p == "ops/3/result"]
        self.assertEqual(len(op3), 1)
        self.assertEqual(op3[0]["status"], "done", op3[0])
