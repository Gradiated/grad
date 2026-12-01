"""The RL losses (importance_sampling, ppo), their diagnostics and temperature on the tiny
models (torch, CPU fp32): design p7 §9.1."""

from __future__ import annotations

import math

from helpers import TorchCase
from test_engine import ADAPTER, RECORDS, engine, grads


def rl_datums(eng, *, advantages=(1.0, -0.5, 2.0, -1.5), delta: float = 0.0):
    """Rendered chats as RL datums: weights 1 on the answer, sampling log-probs from ``forward``
    plus ``delta`` (0: on-policy), one advantage per datum broadcast on its trained tokens."""
    import numpy as np

    from grad_trainer.losses import Datum

    rendered = [eng.render(r["messages"])[0] for r in RECORDS[: len(advantages)]]
    logprobs = eng.forward([Datum(tokens=d.tokens) for d in rendered])[0]
    out = []
    for d, lp, a in zip(rendered, logprobs, advantages):
        mask = d.weights != 0
        slp = np.where(mask, lp + delta, 0).astype(np.float32)
        out.append(Datum(tokens=d.tokens, weights=d.weights, sampling_logprobs=slp, advantages=(mask * a).astype(np.float32)))
    return out


def assert_same_grads(case, a, b, rtol=1e-5, atol=1e-6) -> None:
    import torch

    for name, param in a.params.items():
        torch.testing.assert_close(param.grad, b.params[name].grad, rtol=rtol, atol=atol, msg=name)


class PolicyGradientTests(TorchCase):
    def test_importance_sampling_on_policy_is_linear_with_minus_advantage_times_weight(self) -> None:
        from grad_trainer.losses import Datum, ImportanceSampling, Linear

        a, b = engine(), engine()
        datums = rl_datums(a)
        total = sum(float(d.weights.sum()) for d in datums)
        out = a.forward_backward(datums, ImportanceSampling())
        b.forward_backward([Datum(tokens=d.tokens, coefficients=-d.advantages * d.weights) for d in datums], Linear(scale=1 / total))
        assert_same_grads(self, a, b)
        self.assertEqual(out["weight_sum"], total)
        # On policy every ratio is 1 (to float error) and the sampler agrees with the trainer.
        self.assertAlmostEqual(out["ratio_mean"], 1.0, places=5)
        self.assertLess(out["sample_train_max_diff"], 1e-5)
        self.assertLess(abs(out["kl_sample_train"]), 1e-6)
        self.assertNotIn("clip_fraction", out)

    def test_ppo_matches_a_per_token_reference_inside_and_outside_the_clip(self) -> None:
        """Ratios forced to 0.5, 0.9, 1.1 and 1.5 per datum, advantages of both signs: PPO's
        gradient is Linear's with d(term)/d(logprob) = -w*A*r where the ratio is not clipped and
        0 where it is, and its loss is the per-token reference sum."""
        import numpy as np

        from grad_trainer.losses import PPO, Datum, Linear

        a, b = engine(), engine()
        base = rl_datums(a, advantages=(1.0, -1.0, 1.0, -1.0))
        ratios = (0.5, 0.9, 1.1, 1.5)
        lows, highs = 0.2, 0.28
        datums, coefficients, reference, clipped, trained = [], [], 0.0, 0, 0
        for d, r in zip(base, ratios):
            mask = d.weights != 0
            slp = np.where(mask, d.sampling_logprobs - math.log(r), 0).astype(np.float32)
            datums.append(Datum(tokens=d.tokens, weights=d.weights, sampling_logprobs=slp, advantages=d.advantages))
            adv = d.advantages
            clip = min(max(r, 1 - lows), 1 + highs)
            is_clipped = mask & (clip * adv < r * adv)
            coefficients.append(np.where(is_clipped, 0.0, -d.weights * adv * r).astype(np.float32))
            reference += float((d.weights * -np.minimum(r * adv, clip * adv)).sum())
            clipped += int(is_clipped.sum())
            trained += int(mask.sum())
        out = a.forward_backward(datums, PPO(clip_low=lows, clip_high=highs))
        total = sum(float(d.weights.sum()) for d in datums)
        b.forward_backward([Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coefficients)], Linear(scale=1 / total))
        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        self.assertAlmostEqual(out["loss_sum"], reference, delta=1e-4 * max(1.0, abs(reference)))
        self.assertAlmostEqual(out["clip_fraction"], clipped / trained, places=6)
        self.assertAlmostEqual(out["ratio_max"], 1.5, places=4)

    def test_ppo_clips_both_sides(self) -> None:
        """A > 0 with r above 1 + clip_high, and A < 0 with r below 1 - clip_low: every token is
        clipped, so the gradient is exactly 0 and clip_fraction is 1."""
        import numpy as np

        from grad_trainer.losses import PPO, Datum

        eng = engine()
        base = rl_datums(eng, advantages=(1.0, -1.0))
        datums = []
        for d, r in zip(base, (1.6, 0.5)):
            mask = d.weights != 0
            slp = np.where(mask, d.sampling_logprobs - math.log(r), 0).astype(np.float32)
            datums.append(Datum(tokens=d.tokens, weights=d.weights, sampling_logprobs=slp, advantages=d.advantages))
        out = eng.forward_backward(datums, PPO())
        self.assertAlmostEqual(out["clip_fraction"], 1.0)
        self.assertTrue(all(float(p.grad.abs().max()) == 0.0 for p in eng.params.values()))

    def test_one_batch_split_across_two_calls_with_the_totals_scale_is_the_same_gradient(self) -> None:
        from grad_trainer.losses import PPO, ImportanceSampling

        for loss in (ImportanceSampling, PPO):
            a, b = engine(), engine()
            datums = rl_datums(a, delta=0.05)
            scale = 1 / sum(float(d.weights.sum()) for d in datums)
            whole = a.forward_backward(datums, loss(scale))
            first = b.forward_backward(datums[:1], loss(scale))
            second = b.forward_backward(datums[1:], loss(scale))
            assert_same_grads(self, a, b)
            self.assertAlmostEqual(whole["loss"], first["loss"] + second["loss"], places=6)

    def test_kl_sample_train_for_a_known_shift(self) -> None:
        """Sampling log-probs shifted by delta on every trained token: k1 = delta, k2 = delta^2/2,
        max diff = |delta|, every ratio exp(-delta)."""
        from grad_trainer.losses import ImportanceSampling

        eng = engine()
        for delta in (0.1, -0.25):
            out = eng.forward_backward(rl_datums(eng, delta=delta), ImportanceSampling(), backward=False)
            self.assertAlmostEqual(out["kl_sample_train"], delta, places=5)
            self.assertAlmostEqual(out["kl_sample_train_v2"], delta * delta / 2, places=5)
            self.assertAlmostEqual(out["sample_train_max_diff"], abs(delta), places=5)
            self.assertAlmostEqual(out["ratio_mean"], math.exp(-delta), places=5)
            self.assertAlmostEqual(out["ratio_max"], math.exp(-delta), places=5)

    def test_the_diagnostics_are_the_same_across_micro_batches(self) -> None:
        from grad_trainer.losses import PPO

        whole, split = engine(), engine()
        split.micro_batch_tokens = 32  # one datum a micro-batch
        datums = rl_datums(whole, delta=0.2)
        a = whole.forward_backward(datums, PPO(), backward=False)
        b = split.forward_backward(datums, PPO(), backward=False)
        for key in ("kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "entropy", "ratio_mean", "ratio_max", "clip_fraction"):
            self.assertAlmostEqual(a[key], b[key], places=5, msg=key)

    def test_a_datum_without_what_the_loss_reads_is_refused(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import PPO, Datum, ImportanceSampling

        eng = engine()
        d = rl_datums(eng)[0]
        for field in ("weights", "sampling_logprobs", "advantages"):
            fields = {k: getattr(d, k) for k in ("weights", "sampling_logprobs", "advantages") if k != field}
            for loss in (ImportanceSampling(), PPO()):
                with self.assertRaisesRegex(RecipeDataError, f"no {field}"):
                    eng.forward_backward([Datum(tokens=d.tokens, **fields)], loss)
        self.assertTrue(all(p.grad is None for p in eng.params.values()))

    def test_extreme_log_ratios_never_produce_nan_grads_or_non_finite_stats(self) -> None:
        """Extreme logprobs - sampling_logprobs (>88.7 overflows fp32 exp) must not yield NaN
        gradients on clipped PPO tokens or zero-advantage tokens, and stats must remain JSON-finite."""
        import json
        import numpy as np
        import torch

        from grad_trainer.losses import PPO, Datum, ImportanceSampling

        # Direct tensor check: clipped token with huge positive log-ratio + zero-advantage token
        lp = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32, requires_grad=True)
        slp = torch.tensor([-101.0, -1.0, -101.0], dtype=torch.float32)  # diff = +100
        adv = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        w = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        ppo = PPO(clip_low=0.2, clip_high=0.2)
        val = ppo.terms(lp, {"w": w, "slp": slp, "adv": adv})
        self.assertTrue(torch.isfinite(val))
        val.backward()
        self.assertTrue(torch.isfinite(lp.grad).all(), lp.grad)
        self.assertEqual(float(lp.grad[0]), 0.0)  # clipped
        self.assertAlmostEqual(float(lp.grad[1]), -1.0, places=5)
        self.assertEqual(float(lp.grad[2]), 0.0)  # adv == 0

        # ImportanceSampling with extreme ratio + adv == 0 must also stay finite
        lp_is = torch.tensor([-1.0, -1.0], dtype=torch.float32, requires_grad=True)
        val_is = ImportanceSampling().terms(
            lp_is,
            {"w": torch.ones(2), "slp": torch.tensor([-101.0, -1.0]), "adv": torch.tensor([0.0, 1.0])},
        )
        self.assertTrue(torch.isfinite(val_is))
        val_is.backward()
        self.assertTrue(torch.isfinite(lp_is.grad).all(), lp_is.grad)
        self.assertEqual(float(lp_is.grad[0]), 0.0)

        # End-to-end engine pass with extreme delta = -120 (train lp - slp = +120)
        eng = engine()
        base = rl_datums(eng, advantages=(1.0, 0.0), delta=-120.0)
        out = eng.forward_backward(base, PPO())
        json.dumps(out, allow_nan=False)  # raises ValueError on inf/NaN
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in eng.params.values()))
        self.assertTrue(all(float(p.grad.abs().max()) == 0.0 for p in eng.params.values()))
        self.assertAlmostEqual(out["kl_sample_train"], -120.0, places=2)

    def test_ppo_boundary_gradients_are_exact_on_unclipped_sides(self) -> None:
        """At r == 1 + clip_high with A < 0, and r == 1 - clip_low with A > 0, the PPO objective
        is smooth and linear in r (unclipped), so d(-min(r*A, clip(r)*A))/d(lp) must be exact -A*r,
        not half from torch.minimum's tie-split."""
        import torch

        from grad_trainer.losses import PPO

        ppo = PPO(clip_low=0.2, clip_high=0.2)
        for target_r, a in ((1.2, -1.0), (0.8, 1.0), (1.2, 1.0), (0.8, -1.0)):
            lp = torch.tensor([math.log(target_r)], dtype=torch.float64, requires_grad=True)
            val = ppo.terms(
                lp,
                {"w": torch.tensor([1.0], dtype=torch.float64), "slp": torch.tensor([0.0], dtype=torch.float64), "adv": torch.tensor([a], dtype=torch.float64)},
            )
            val.backward()
            self.assertAlmostEqual(float(lp.grad.item()), -a * target_r, places=6, msg=(target_r, a))

    def test_all_zero_weight_rl_datum_and_non_finite_scale(self) -> None:
        import numpy as np

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import CISPO, DRO, PPO, CrossEntropy, Datum, ImportanceSampling, Linear, StableReinforce

        eng = engine()
        d = rl_datums(eng)[0]
        zero = Datum(
            tokens=d.tokens,
            weights=np.zeros_like(d.weights),
            sampling_logprobs=np.zeros_like(d.sampling_logprobs),
            advantages=np.zeros_like(d.advantages),
        )
        for loss in (ImportanceSampling(), PPO()):
            out = eng.forward_backward([zero], loss)
            self.assertEqual((out["loss"], out["trained_tokens"], out["weight_sum"]), (0.0, 0.0, 0.0))
            self.assertTrue(all(p.grad is None for p in eng.params.values()))
        for bad in (float("nan"), float("inf"), float("-inf")):
            for cls in (Linear, CrossEntropy, ImportanceSampling, PPO, CISPO, DRO, StableReinforce):
                with self.assertRaisesRegex(RecipeDataError, "scale"):
                    cls(scale=bad)

    def test_cispo_matches_exact_clamped_stop_grad_reference(self) -> None:
        """CISPO computes -(clamp(r, 1-clip_low, 1+clip_high).detach() * A * logprob) weighted by w,
        so its gradient wrt logprob is exact -w * sg_r * A (even outside the clip band!) and
        clip_fraction is the fraction of trained tokens with r outside [1-clip_low, 1+clip_high]."""
        import numpy as np

        from grad_trainer.losses import CISPO, Datum, Linear

        a, b = engine(), engine()
        base = rl_datums(a, advantages=(1.0, -1.0, 1.0, -1.0))
        ratios = (0.5, 0.9, 1.1, 1.5)
        low, high = 0.2, 0.28
        datums, coefficients, reference, clipped, trained = [], [], 0.0, 0, 0
        for d, r in zip(base, ratios):
            mask = d.weights != 0
            # d.sampling_logprobs is the current engine logprob on masked tokens
            lp = d.sampling_logprobs
            slp = np.where(mask, lp - math.log(r), 0).astype(np.float32)
            datums.append(Datum(tokens=d.tokens, weights=d.weights, sampling_logprobs=slp, advantages=d.advantages))
            sg_r = min(max(r, 1.0 - low), 1.0 + high)
            coefficients.append((-d.weights * sg_r * d.advantages).astype(np.float32))
            reference += float((d.weights * -(sg_r * d.advantages * lp)).sum())
            if r < 1.0 - low or r > 1.0 + high:
                clipped += int(mask.sum())
            trained += int(mask.sum())
        out = a.forward_backward(datums, CISPO(clip_low=low, clip_high=high))
        total = sum(float(d.weights.sum()) for d in datums)
        b.forward_backward([Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coefficients)], Linear(scale=1 / total))
        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        self.assertAlmostEqual(out["loss_sum"], reference, delta=1e-4 * max(1.0, abs(reference)))
        self.assertAlmostEqual(out["clip_fraction"], clipped / trained, places=6)
        self.assertAlmostEqual(out["ratio_max"], 1.5, places=4)

    def test_dro_matches_autograd_reference_and_strictly_masks_zero_weights(self) -> None:
        """DRO computes w * (-r * A + 0.5 * beta * (lp - slp)^2) with zero-weight tokens contributing
        exact 0 to both loss and gradient, even when (lp - slp) is huge on masked-out tokens."""
        import numpy as np
        import torch

        from grad_trainer.losses import DRO, Datum, Linear

        # Direct tensor check: observation token (w=0) with huge logprob divergence must contribute 0
        lp = torch.tensor([-1.0, -2.0, -0.5], dtype=torch.float64, requires_grad=True)
        slp = torch.tensor([-100.0, -2.3, -0.1], dtype=torch.float64)
        adv = torch.tensor([5.0, 1.5, -2.0], dtype=torch.float64)
        w = torch.tensor([0.0, 1.0, 0.5], dtype=torch.float64)
        beta = 0.2
        dro = DRO(beta=beta)
        val = dro.terms(lp, {"w": w, "slp": slp, "adv": adv})
        val.backward()
        self.assertEqual(float(lp.grad[0]), 0.0)
        for i in (1, 2):
            diff = float((lp[i] - slp[i]).detach())
            r = math.exp(diff)
            want_g = float(w[i]) * (-r * float(adv[i]) + beta * diff)
            self.assertAlmostEqual(float(lp.grad[i]), want_g, places=6)

        # End-to-end engine check vs Linear reference
        a, b = engine(), engine()
        base = rl_datums(a, advantages=(1.0, -0.5, 2.0, -1.5), delta=0.15)
        # Put extreme slp on unmasked (w == 0) positions too: must be ignored
        datums = []
        coefficients = []
        for d in base:
            slp_noisy = np.where(d.weights != 0, d.sampling_logprobs, 0.0).astype(np.float32)
            slp_noisy[1:] = np.where(d.weights[1:] != 0, d.sampling_logprobs[1:], -50.0)
            datums.append(Datum(tokens=d.tokens, weights=d.weights, sampling_logprobs=slp_noisy, advantages=d.advantages))
            # lp - slp = -delta on trained tokens
            diff = -0.15
            r = math.exp(diff)
            coefficients.append((d.weights * (-r * d.advantages + beta * diff)).astype(np.float32))
        out = a.forward_backward(datums, DRO(beta=beta))
        total = sum(float(d.weights.sum()) for d in datums)
        b.forward_backward([Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coefficients)], Linear(scale=1 / total))
        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        self.assertNotIn("clip_fraction", out)
        self.assertIn("kl_sample_train_v2", out)

    def test_cispo_and_dro_overflow_zero_weights_and_validation(self) -> None:
        import json
        import numpy as np
        import torch

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import CISPO, DRO, Datum

        for loss in (CISPO(clip_low=0.2, clip_high=0.2), DRO(beta=0.05)):
            lp = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32, requires_grad=True)
            slp = torch.tensor([-121.0, -1.0, -121.0], dtype=torch.float32)
            adv = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
            w = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
            val = loss.terms(lp, {"w": w, "slp": slp, "adv": adv})
            self.assertTrue(torch.isfinite(val))
            val.backward()
            self.assertTrue(torch.isfinite(lp.grad).all(), (loss.name, lp.grad))
            self.assertEqual(float(lp.grad[0]), 0.0)  # w == 0

            eng = engine()
            base = rl_datums(eng, advantages=(1.0, 0.0), delta=-120.0)
            out = eng.forward_backward(base, loss)
            json.dumps(out, allow_nan=False)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in eng.params.values()))

            # All-zero weights -> 0 trained tokens, no grad
            d = base[0]
            zero = Datum(
                tokens=d.tokens,
                weights=np.zeros_like(d.weights),
                sampling_logprobs=np.zeros_like(d.sampling_logprobs),
                advantages=np.zeros_like(d.advantages),
            )
            eng2 = engine()
            zout = eng2.forward_backward([zero], loss)
            self.assertEqual((zout["loss"], zout["trained_tokens"]), (0.0, 0.0))
            self.assertTrue(all(p.grad is None for p in eng2.params.values()))

        # Batch splitting additivity
        for factory in (lambda s: CISPO(scale=s), lambda s: DRO(beta=0.1, scale=s)):
            a, b = engine(), engine()
            datums = rl_datums(a, delta=0.05)
            scale = 1 / sum(float(d.weights.sum()) for d in datums)
            whole = a.forward_backward(datums, factory(scale))
            first = b.forward_backward(datums[:1], factory(scale))
            second = b.forward_backward(datums[1:], factory(scale))
            assert_same_grads(self, a, b)
            self.assertAlmostEqual(whole["loss"], first["loss"] + second["loss"], places=6)

        with self.assertRaisesRegex(RecipeDataError, "cispo"):
            CISPO(clip_low=-0.1)
        with self.assertRaisesRegex(RecipeDataError, "cispo"):
            CISPO(clip_high=1.5)
        for bad_beta in (0.0, -0.5, 10.1, float("nan")):
            with self.assertRaisesRegex(RecipeDataError, "dro"):
                DRO(beta=bad_beta)

    def test_cispo_boundary_ties_extreme_both_signs_and_microbatch_parity(self) -> None:
        """Verify CISPO exact boundary gradients for A>0 and A<0, CISPO/DRO stability at ±150
        log-ratios, and diagnostic parity across microbatches."""
        import json
        import torch

        from grad_trainer.losses import CISPO, DRO

        cispo = CISPO(clip_low=0.2, clip_high=0.3)
        for target_r, a in ((0.8, 1.0), (0.8, -1.0), (1.3, 1.0), (1.3, -1.0), (0.5, 1.0), (2.0, -1.0)):
            lp = torch.tensor([math.log(target_r)], dtype=torch.float64, requires_grad=True)
            val = cispo.terms(
                lp,
                {"w": torch.tensor([1.0], dtype=torch.float64), "slp": torch.tensor([0.0], dtype=torch.float64), "adv": torch.tensor([a], dtype=torch.float64)},
            )
            val.backward()
            sg_r = min(max(target_r, 0.8), 1.3)
            self.assertAlmostEqual(float(lp.grad.item()), -sg_r * a, places=6, msg=(target_r, a))

        # Extreme ±150 log-ratios on both CISPO and DRO: 0 NaN/Inf grads and JSON-valid metrics
        for loss in (CISPO(clip_low=0.2, clip_high=0.2), DRO(beta=0.05)):
            for delta in (-150.0, 150.0):
                eng = engine()
                datums = rl_datums(eng, advantages=(1.0, -1.0), delta=delta)
                out = eng.forward_backward(datums, loss)
                json.dumps(out, allow_nan=False)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in eng.params.values()), (loss.name, delta))

        # Microbatch diagnostic parity for CISPO and DRO
        for loss in (CISPO(clip_low=0.2, clip_high=0.2), DRO(beta=0.1)):
            whole, split = engine(), engine()
            split.micro_batch_tokens = 32
            datums = rl_datums(whole, delta=0.25)
            a = whole.forward_backward(datums, loss, backward=False)
            b = split.forward_backward(datums, loss, backward=False)
            for key in ("loss", "kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "ratio_mean", "ratio_max"):
                self.assertAlmostEqual(a[key], b[key], places=5, msg=(loss.name, key))
            if loss.name == "cispo":
                self.assertAlmostEqual(a["clip_fraction"], b["clip_fraction"], places=5)


class TemperatureTests(TorchCase):
    def test_forward_at_a_temperature_is_the_log_softmax_of_the_logits_over_it(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.losses import Datum

        eng = engine()
        tokens = eng.render(RECORDS[0]["messages"])[0].tokens
        with torch.no_grad():
            logits = eng.model(input_ids=torch.tensor([tokens.tolist()])).logits[0, :-1].float()
        for temperature in (1.0, 0.7, 1.6):
            got = eng.forward([Datum(tokens=tokens)], temperature=temperature)[0][0]
            want = torch.log_softmax(logits / temperature, -1).gather(-1, torch.tensor(tokens[1:].tolist())[:, None]).squeeze(-1)
            np.testing.assert_allclose(got[1:], want.numpy(), atol=1e-5, err_msg=str(temperature))

    def test_sample_logprobs_at_a_temperature_are_what_forward_scores_at_it(self) -> None:
        """Design p7 §5.3 test 6 (one turn): a sample's log-probs equal forward's at the same
        temperature (CPU fp32, 1e-4), and PPO on it is on-policy (kl_sample_train under 1e-5)."""
        import numpy as np

        from grad_trainer.losses import PPO, Datum

        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Count to five."}])
        for temperature in (1.0, 0.7):
            for s in eng.sample([prompt], num_samples=2, max_tokens=12, temperature=temperature, top_p=1.0, seed=4, stop=[])[0]:
                tokens = np.array(prompt + s["tokens"])
                scored = eng.forward([Datum(tokens=tokens)], temperature=temperature)[0][0][len(prompt) :]
                np.testing.assert_allclose(scored, s["logprobs"], atol=1e-4)
                weights = np.r_[np.zeros(len(prompt)), np.ones(len(s["tokens"]))].astype(np.float32)
                slp = np.r_[np.zeros(len(prompt)), s["logprobs"]].astype(np.float32)
                datum = Datum(tokens=tokens, weights=weights, sampling_logprobs=slp, advantages=weights)
                out = eng.forward_backward([datum], PPO(), backward=False, temperature=temperature)
                self.assertLess(abs(out["kl_sample_train"]), 1e-5)
                self.assertLess(out["sample_train_max_diff"], 1e-4)

    def test_temperature_out_of_range_is_a_data_error(self) -> None:
        import numpy as np

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import Datum

        eng = engine()
        for bad in (0.0, 2.5):
            with self.assertRaisesRegex(RecipeDataError, "temperature"):
                eng.forward([Datum(tokens=np.array([1, 2, 3]))], temperature=bad)


class SoftcapTemperatureTests(TorchCase):
    def test_gemma_forward_caps_then_divides_by_the_temperature_as_sample_does(self) -> None:
        """Gemma 4 soft-caps at 30: forward at temperature t is log_softmax(softcap(logits)/t),
        the order the sampler applies them, and equals the sample's log-probs at t."""
        import numpy as np
        import torch

        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum
        from test_architectures import ARCHS, build

        build("gemma4")
        eng = LoraEngine.load(ARCHS["gemma4"][0], ADAPTER, device=torch.device("cpu"), seed=0, template_revision=ARCHS["gemma4"][1])
        with torch.no_grad():
            eng.lm.lm_head.weight.mul_(40)  # logits past the cap: dividing before capping would differ
        prompt = [5, 17, 99, 240, 31]
        for temperature in (0.7, 1.3):
            for s in eng.sample([prompt], num_samples=2, max_tokens=6, temperature=temperature, top_p=1.0, seed=3, stop=[])[0]:
                scored = eng.forward([Datum(tokens=np.array(prompt + s["tokens"]))], temperature=temperature)[0][0][len(prompt) :]
                np.testing.assert_allclose(scored, s["logprobs"], atol=1e-4, err_msg=str(temperature))


class WireTests(TorchCase):
    def test_session_runs_the_rl_losses_from_the_wire_and_reports_their_metrics(self) -> None:
        from grad_trainer.session import Session, encode

        eng = engine()
        session = Session(eng)
        datums = rl_datums(eng, delta=0.1)
        wire = [
            {
                "tokens": encode(d.tokens, "int32"),
                "weights": encode(d.weights, "float32"),
                "sampling_logprobs": encode(d.sampling_logprobs, "float32"),
                "advantages": encode(d.advantages, "float32"),
            }
            for d in datums
        ]
        out = session.run("forward_backward", {"data": wire, "loss": {"type": "ppo", "clip_low": 0.2, "clip_high": 0.28}, "temperature": 0.9})
        metrics = out.result["metrics"]
        for key in ("kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "ratio_mean", "ratio_max", "clip_fraction"):
            self.assertIn(key, metrics)
        self.assertEqual(out.tokens, sum(len(d.tokens) for d in datums))
        ce = session.run("forward_backward", {"data": wire, "loss": {"type": "cross_entropy"}})
        self.assertNotIn("kl_sample_train", ce.result["metrics"])
        before = grads(eng)
        out = session.run("forward_backward", {"data": wire, "loss": {"type": "importance_sampling"}})
        self.assertIn("ratio_mean", out.result["metrics"])
        self.assertTrue(any(float((p.grad - before[n]).abs().max()) > 0 for n, p in eng.params.items()))
        cispo_out = session.run("forward_backward", {"data": wire, "loss": {"type": "cispo", "clip_low": 0.1, "clip_high": 0.25}})
        for key in ("kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "ratio_mean", "ratio_max", "clip_fraction"):
            self.assertIn(key, cispo_out.result["metrics"])
        dro_out = session.run("forward_backward", {"data": wire, "loss": {"type": "dro", "beta": 0.1}})
        for key in ("kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "entropy", "ratio_mean", "ratio_max"):
            self.assertIn(key, dro_out.result["metrics"])
        self.assertNotIn("clip_fraction", dro_out.result["metrics"])
        sr_out = session.run(
            "forward_backward",
            {"data": wire, "loss": {"type": "stable_reinforce", "clip_low": 0.2, "clip_high": 0.28, "kl_coef": 0.05}},
        )
        for key in ("kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "entropy", "ratio_mean", "ratio_max", "clip_fraction"):
            self.assertIn(key, sr_out.result["metrics"])
        self.assertGreater(sr_out.result["metrics"]["entropy"], 0.0)

    def test_stable_reinforce_matches_autograd_reference_and_kl_penalty(self) -> None:
        import json
        import numpy as np
        import torch

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import Datum, Linear, StableReinforce

        # Direct tensor check with kl_coef > 0 (k3 = exp(slp - lp) - (slp - lp) - 1) and w = 0 masking
        lp = torch.tensor([-1.0, -1.5, -0.5, -2.0], dtype=torch.float64, requires_grad=True)
        slp = torch.tensor([-100.0, -1.2, -1.0, -1.5], dtype=torch.float64)
        adv = torch.tensor([2.0, 1.0, 1.0, -1.0], dtype=torch.float64)
        w = torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float64)
        sr = StableReinforce(clip_low=0.2, clip_high=0.28, kl_coef=0.1)
        val = sr.terms(lp, {"w": w, "slp": slp, "adv": adv})
        val.backward()
        self.assertEqual(float(lp.grad[0]), 0.0)  # w == 0 masked
        # Token 1: r = exp(-0.3) ~= 0.7408, adv=+1 -> unclipped; d/dlp = -r*adv + kl_coef*(1 - exp(slp - lp))
        # Token 2: r = exp(0.5) ~= 1.6487 > 1.28, adv=+1 -> clipped surrogate (0 grad) + kl_coef*(1 - exp(-0.5))
        # Token 3: r = exp(-0.5) ~= 0.6065 < 0.8, adv=-1 -> clipped surrogate (0 grad) + kl_coef*(1 - exp(0.5))
        for i, clipped in ((1, False), (2, True), (3, True)):
            d = float((slp[i] - lp[i]).detach())
            r = math.exp(-d)
            surr_g = 0.0 if clipped else -r * float(adv[i])
            kl_g = 0.1 * (1.0 - math.exp(d))
            self.assertAlmostEqual(float(lp.grad[i]), surr_g + kl_g, places=6, msg=i)

        # Engine-level parity against Linear reference (kl_coef=0) + true Shannon entropy verification
        a, b = engine(), engine()
        base = rl_datums(a, advantages=(1.0, -1.0, 1.0, -1.0))
        ratios = (0.5, 0.9, 1.1, 1.5)
        datums, coefficients = [], []
        for d, r in zip(base, ratios):
            mask = d.weights != 0
            slp_arr = np.where(mask, d.sampling_logprobs - math.log(r), 0).astype(np.float32)
            datums.append(Datum(tokens=d.tokens, weights=d.weights, sampling_logprobs=slp_arr, advantages=d.advantages))
            adv_arr = d.advantages
            clip = min(max(r, 0.8), 1.28)
            is_clipped = mask & (clip * adv_arr < r * adv_arr)
            coefficients.append(np.where(is_clipped, 0.0, -d.weights * adv_arr * r).astype(np.float32))
        out = a.forward_backward(datums, StableReinforce(clip_low=0.2, clip_high=0.28, kl_coef=0.0))
        total = sum(float(d.weights.sum()) for d in datums)
        b.forward_backward([Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coefficients)], Linear(scale=1 / total))
        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        # Reference Shannon entropy from full forward logits on the trained tokens
        ent_sum, trained = 0.0, 0
        with torch.no_grad():
            for d in datums:
                ids = torch.tensor(d.tokens, dtype=torch.long)[None]
                logits = a.lm(input_ids=ids).logits[0, :-1].float()
                log_p = torch.nn.functional.log_softmax(logits, dim=-1)
                ent = -(log_p.exp() * log_p).sum(dim=-1)
                mask_t = torch.tensor(d.weights[1:] != 0, dtype=torch.bool)
                ent_sum += float(ent[mask_t].sum())
                trained += int(mask_t.sum())
        self.assertAlmostEqual(out["entropy"], ent_sum / trained, places=4)
        self.assertIn("clip_fraction", out)

        # Off-policy ratio spikes with kl_coef > 0 stay bounded (no k3 loss/grad_norm explosion)
        for delta, advs in ((8.0, (1.0, -1.0)), (15.0, (1.0, -1.0)), (150.0, (1.0, -1.0)), (-150.0, (1.0,))):
            eng_ext = engine()
            out_ext = eng_ext.forward_backward(rl_datums(eng_ext, advantages=advs, delta=delta), StableReinforce(kl_coef=0.1))
            json.dumps(out_ext, allow_nan=False)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in eng_ext.params.values()))
            grad_norm = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in eng_ext.params.values() if p.grad is not None))
            self.assertLess(abs(out_ext["loss"]), 5.0, msg=f"delta={delta}")
            self.assertLess(grad_norm, 50.0, msg=f"delta={delta}")
        # Negative-advantage large positive log-ratio stays finite (no NaN/Inf)
        eng_neg = engine()
        out_neg = eng_neg.forward_backward(rl_datums(eng_neg, advantages=(1.0, -1.0), delta=-150.0), StableReinforce(kl_coef=0.1))
        json.dumps(out_neg, allow_nan=False)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in eng_neg.params.values()))

        # Validation errors
        with self.assertRaisesRegex(RecipeDataError, "stable_reinforce"):
            StableReinforce(clip_low=-0.1)
        with self.assertRaisesRegex(RecipeDataError, "stable_reinforce"):
            StableReinforce(clip_high=1.2)
        for bad_kl in (-0.1, 10.5, float("nan")):
            with self.assertRaisesRegex(RecipeDataError, "stable_reinforce"):
                StableReinforce(kl_coef=bad_kl)

    def test_rl_shannon_entropy_updates_when_policy_logits_change_off_policy(self) -> None:
        import tempfile
        from pathlib import Path
        import torch

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy, PPO, SimPO
        from grad_trainer.session import Session

        eng = engine()
        datums = rl_datums(eng, advantages=(1.0, -1.0, 1.0, -1.0), delta=0.2)

        def ref_entropy(temperature: float = 1.0) -> float:
            ent_sum, count = 0.0, 0
            with torch.no_grad():
                for d in datums:
                    ids = torch.tensor(d.tokens, dtype=torch.long)[None]
                    logits = eng.lm(input_ids=ids).logits[0, :-1].float() / temperature
                    log_p = torch.nn.functional.log_softmax(logits, dim=-1)
                    ent = -(log_p.exp() * log_p).sum(dim=-1)
                    mask = torch.tensor(d.weights[1:] != 0, dtype=torch.bool)
                    ent_sum += float(ent[mask].sum())
                    count += int(mask.sum())
            return ent_sum / count

        before = eng.forward_backward(datums, PPO(), temperature=0.8)
        self.assertAlmostEqual(before["entropy"], ref_entropy(0.8), places=4)
        # Apply a large optimizer step so policy logits move off-policy while datums (and sampling_logprobs) stay fixed.
        eng.optim_step(AdamW(lr=5e-2))
        after = eng.forward_backward(datums, PPO(), temperature=0.8)
        self.assertAlmostEqual(after["entropy"], ref_entropy(0.8), places=4)
        self.assertNotAlmostEqual(before["entropy"], after["entropy"], places=3)

        # Inferred recipe_kind tracks RL losses and persists across save_state / load_state.
        sess = Session(eng)
        self.assertEqual(sess.inferred_recipe_kind(), "rl")
        self.assertEqual(sess.bundle_manifest("final")["recipe_kind"], "rl")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            sess.save(ckpt_dir)
            eng2 = engine()
            eng2.load_state(ckpt_dir)
            self.assertEqual(Session(eng2).inferred_recipe_kind(), "rl")

        # Non-RL sessions stamp sft / dpo / trainer accurately.
        fresh = engine()
        self.assertEqual(Session(fresh).inferred_recipe_kind(), "trainer")
        fresh.forward_backward(datums[:1], CrossEntropy())
        self.assertEqual(Session(fresh).inferred_recipe_kind(), "sft")
        pref = engine()
        pref.forward_backward(datums[:2], SimPO())
        self.assertEqual(Session(pref).inferred_recipe_kind(), "dpo")

