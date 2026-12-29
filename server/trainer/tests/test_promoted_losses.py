"""Exact hand-computed loss, gradient, micro-batch invariance, and wire tests for promoted
server-side losses: SimPO, ORPO, KTO, NPO, and KLAnchor."""

from __future__ import annotations

import math

from helpers import TorchCase
from test_engine import RECORDS, engine
from test_rl_losses import assert_same_grads


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _log_sigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))


def _rendered_datums(eng, count: int = 4):
    return [eng.render(r["messages"])[0] for r in RECORDS[:count]]


def _ref_datums(eng, *, shifts=(0.15, -0.25, 0.4, -0.1), advantages=None):
    import numpy as np

    from grad_trainer.losses import Datum

    base = _rendered_datums(eng, len(shifts))
    logprobs = eng.forward([Datum(tokens=d.tokens) for d in base])[0]
    out = []
    for i, (d, lp, delta) in enumerate(zip(base, logprobs, shifts)):
        mask = d.weights != 0
        ref_lp = np.where(mask, lp - delta, 0.0).astype(np.float32)
        adv = None
        if advantages is not None:
            adv = np.where(mask, float(advantages[i]), 0.0).astype(np.float32)
        out.append(Datum(tokens=d.tokens, weights=d.weights, ref_logprobs=ref_lp, advantages=adv))
    return out, logprobs


class PromotedLossesTests(TorchCase):
    def test_simpo_matches_hand_computed_loss_and_gradients_and_micro_batches(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum, Linear, SimPO

        a, b, split = engine(), engine(), engine()
        split.micro_batch_tokens = 32  # 1 pair per micro-batch
        datums = _rendered_datums(a, 4)  # 2 pairs: (0, 1) and (2, 3)
        lps = a.forward([Datum(tokens=d.tokens) for d in datums])[0]
        beta, gamma = 2.0, 0.5

        coeffs = []
        ref_loss_sum = 0.0
        pref_correct = 0
        margins = []
        rc_list, rr_list = [], []
        for k in range(2):
            dc, dr = datums[2 * k], datums[2 * k + 1]
            lpc, lpr = lps[2 * k], lps[2 * k + 1]
            wc, wr = dc.weights, dr.weights
            sum_wc, sum_wr = float(wc.sum()), float(wr.sum())
            avg_c = float((wc * lpc).sum()) / sum_wc
            avg_r = float((wr * lpr).sum()) / sum_wr
            m = beta * (avg_c - avg_r) - gamma
            ref_loss_sum += -_log_sigmoid(m)
            p_neg = _sigmoid(-m)
            # d(-log_sigmoid(m))/d(lp_c) = -sigmoid(-m) * beta * w_c / sum(w_c)
            coeffs.append((-p_neg * beta * wc / sum_wc).astype(np.float32))
            coeffs.append((p_neg * beta * wr / sum_wr).astype(np.float32))
            pref_correct += int(avg_c > avg_r)
            margins.append(beta * (avg_c - avg_r))
            rc_list.append(beta * avg_c)
            rr_list.append(beta * avg_r)

        out = a.forward_backward(datums, SimPO(beta=beta, gamma=gamma))
        b.forward_backward(
            [Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coeffs)],
            Linear(scale=1.0 / 2.0),
        )
        out_split = split.forward_backward(datums, SimPO(beta=beta, gamma=gamma))

        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        assert_same_grads(self, a, split, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(out["loss_sum"], ref_loss_sum, places=4)
        self.assertAlmostEqual(out["loss"], ref_loss_sum / 2.0, places=4)
        self.assertAlmostEqual(out["loss"], out_split["loss"], places=5)
        self.assertEqual(out["weight_sum"], 2.0)
        self.assertAlmostEqual(out["preference_accuracy"], pref_correct / 2.0, places=6)
        self.assertAlmostEqual(out["margin_mean"], sum(margins) / 2.0, places=4)
        self.assertAlmostEqual(out["chosen_reward_mean"], sum(rc_list) / 2.0, places=4)
        self.assertAlmostEqual(out["rejected_reward_mean"], sum(rr_list) / 2.0, places=4)
        for key in ("preference_accuracy", "margin_mean", "chosen_reward_mean", "rejected_reward_mean"):
            self.assertAlmostEqual(out[key], out_split[key], places=5, msg=key)

        # Split across two forward_backward calls with explicit scale = 1 / total_pairs
        c1 = engine()
        first = c1.forward_backward(datums[:2], SimPO(beta=beta, gamma=gamma, scale=0.5))
        second = c1.forward_backward(datums[2:], SimPO(beta=beta, gamma=gamma, scale=0.5))
        assert_same_grads(self, a, c1, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(first["loss"] + second["loss"], out["loss"], places=5)

    def test_orpo_matches_hand_computed_loss_and_gradients_and_stability(self) -> None:
        import numpy as np
        import torch

        from grad_trainer.losses import Datum, Linear, ORPO

        a, b, split = engine(), engine(), engine()
        split.micro_batch_tokens = 32
        datums = _rendered_datums(a, 4)
        lps = a.forward([Datum(tokens=d.tokens) for d in datums])[0]
        beta = 0.2

        coeffs = []
        ref_loss_sum = 0.0
        sft_vals, or_vals, margin_vals = [], [], []
        for k in range(2):
            dc, dr = datums[2 * k], datums[2 * k + 1]
            lpc, lpr = lps[2 * k], lps[2 * k + 1]
            wc, wr = dc.weights, dr.weights
            sum_wc, sum_wr = float(wc.sum()), float(wr.sum())
            avg_c = float((wc * lpc).sum()) / sum_wc
            avg_r = float((wr * lpr).sum()) / sum_wr
            log_odds_c = avg_c - math.log(-math.expm1(avg_c))
            log_odds_r = avg_r - math.log(-math.expm1(avg_r))
            log_or = log_odds_c - log_odds_r
            sft = -avg_c
            or_loss = -_log_sigmoid(log_or)
            ref_loss_sum += sft + beta * or_loss
            sft_vals.append(sft)
            or_vals.append(or_loss)
            margin_vals.append(log_or)
            # d(log_odds(x))/dx = 1 / (1 - exp(x)) = -1 / expm1(x)
            d_log_or_d_c = -1.0 / math.expm1(avg_c)
            d_log_or_d_r = 1.0 / math.expm1(avg_r)  # -d/d(avg_r)
            p_neg = _sigmoid(-log_or)
            d_l_d_avg_c = -1.0 - beta * p_neg * d_log_or_d_c
            d_l_d_avg_r = -beta * p_neg * d_log_or_d_r
            coeffs.append((d_l_d_avg_c * wc / sum_wc).astype(np.float32))
            coeffs.append((d_l_d_avg_r * wr / sum_wr).astype(np.float32))

        out = a.forward_backward(datums, ORPO(beta=beta))
        b.forward_backward(
            [Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coeffs)],
            Linear(scale=0.5),
        )
        out_split = split.forward_backward(datums, ORPO(beta=beta))

        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        assert_same_grads(self, a, split, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(out["loss_sum"], ref_loss_sum, places=4)
        self.assertAlmostEqual(out["sft_loss_mean"], sum(sft_vals) / 2.0, places=4)
        self.assertAlmostEqual(out["or_loss_mean"], sum(or_vals) / 2.0, places=4)
        self.assertAlmostEqual(out["margin_mean"], sum(margin_vals) / 2.0, places=4)
        self.assertAlmostEqual(out["loss"], out_split["loss"], places=5)

        # Near-zero avg_lp numerical stability (no NaN / inf)
        lp = torch.tensor([-1e-9, -1e-9, -2.0, -2.0], dtype=torch.float32, requires_grad=True)
        seg = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        val = ORPO(beta=0.1).terms(lp, {"w": torch.ones(4)}, segment=seg)
        self.assertTrue(torch.isfinite(val))
        val.backward()
        self.assertTrue(torch.isfinite(lp.grad).all())

    def test_kto_reuses_mixed_forwards_within_the_token_budget(self) -> None:
        from dataclasses import replace
        from unittest import mock

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.losses import KTO
        from grad_trainer.multimodal import MAX_AUDIO_PER_DATUM, MAX_IMAGES_PER_DATUM, MediaItem

        eng = engine()
        self.addCleanup(eng.close)
        rows, _ = _ref_datums(eng, shifts=(0.2, -0.1), advantages=(1., -1.))
        rows[1] = replace(rows[1], media=(MediaItem("image", "image/png", b""),))
        eng.varlen = True
        limit = 2 * max(len(d.tokens) for d in rows)
        with (
            mock.patch("grad_trainer.engine.build_mm_inputs", return_value={}),
            mock.patch.object(tc, "packed_token_logprobs", wraps=tc.packed_token_logprobs) as forward,
        ):
            for backward in (False, True):
                eng.micro_batch_tokens = limit
                forward.reset_mock()
                result = eng.forward_backward(rows, KTO(), backward=backward)
                self.assertEqual(forward.call_count, 2)
                eng.micro_batch_tokens = limit - 1
                forward.reset_mock()
                split = eng.forward_backward(rows, KTO(), backward=backward)
                self.assertEqual(forward.call_count, 4)
                self.assertAlmostEqual(result["loss"], split["loss"], places=6)
                self.assertAlmostEqual(result["kl_ref"], split["kl_ref"], places=6)

            # Count media across rows. The same combined budget applies
            # whether the items are spread across one or several examples.
            eng.micro_batch_tokens = 3 * max(len(d.tokens) for d in rows)
            image = rows[1].media[0]
            audio = MediaItem("audio", "audio/wav", b"")
            images = (image,) * MAX_IMAGES_PER_DATUM
            clips = (audio,) * MAX_AUDIO_PER_DATUM
            for first, second, calls in (
                ((image,), (image,), 2),
                (images[:-1], (image,), 2),
                (clips[:-1], (audio,), 2),
                (images, (image,), 4),
                (clips, (audio,), 4),
                (images, (audio,), 4),
            ):
                batch = [rows[0], replace(rows[1], media=first), replace(rows[1], media=second)]
                forward.reset_mock()
                score = eng.forward_backward(batch, KTO(), backward=False)
                self.assertEqual(forward.call_count, 2)
                forward.reset_mock()
                trained = eng.forward_backward(batch, KTO())
                self.assertEqual(forward.call_count, calls)
                self.assertAlmostEqual(score["loss"], trained["loss"], places=6)

    def test_kto_saved_forwards_restore_grad_mode_and_roll_back_on_abort(self) -> None:
        from dataclasses import replace
        from unittest import mock

        import torch
        from grad_trainer.engine import OpAborted
        from grad_trainer.losses import KTO
        from grad_trainer.multimodal import MediaItem
        from test_engine import grads

        eng = engine()
        self.addCleanup(eng.close)
        rows, _ = _ref_datums(eng, shifts=(0.2, -0.1), advantages=(1., -1.))
        eng.micro_batch_tokens = 2 * max(len(d.tokens) for d in rows)
        with torch.no_grad():
            eng.forward_backward(rows, KTO())
            self.assertFalse(torch.is_grad_enabled())
        before = grads(eng)
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in before.values()))

        rows[1] = replace(rows[1], media=(MediaItem("image", "image/png", b""),))
        eng.varlen = True
        # The call starts with cleared gradients. Cancel as soon as the first
        # backward produces a gradient, before the second saved group runs.
        def cancelled():
            return any(p.grad is not None for p in eng.params.values())

        with mock.patch("grad_trainer.engine.build_mm_inputs", return_value={}), self.assertRaises(OpAborted):
            eng.forward_backward(rows, KTO(), abort=cancelled)
        self.assertEqual(eng.pending_calls, 1)
        for name, grad in grads(eng).items():
            torch.testing.assert_close(grad, before[name])

    def test_kto_matches_hand_computed_loss_gradients_and_batch_z_ref_across_micro_batches(self) -> None:
        import numpy as np

        from grad_trainer.losses import KTO, Datum, Linear

        a, b, split = engine(), engine(), engine()
        split.micro_batch_tokens = 32  # forces 4 micro-batches -> triggers batch-wide z_ref pre-pass
        shifts = (0.3, -0.1, 0.5, 0.2)
        advs = (1.0, -1.0, 1.0, -1.0)
        datums, lps = _ref_datums(a, shifts=shifts, advantages=advs)
        beta, dw, uw = 0.2, 1.3, 0.7

        seq_lrs = [float((d.weights * (lp - d.ref_logprobs)).sum()) for d, lp in zip(datums, lps)]
        z_ref = max(0.0, sum(seq_lrs) / len(seq_lrs))
        self.assertGreater(z_ref, 0.0)

        coeffs = []
        ref_loss_sum = 0.0
        for d, seq_lr, sign in zip(datums, seq_lrs, advs):
            lam = dw if sign > 0 else uw
            u = beta * sign * (seq_lr - z_ref)
            # L_i = lam * sigmoid(-u) = lam * (1 - sigmoid(u))
            ref_loss_sum += lam * _sigmoid(-u)
            # dL_i/d(seq_lr) = -lam * beta * sign * sigmoid(u) * sigmoid(-u)  (z_ref is detached!)
            grad_seq = -lam * beta * sign * _sigmoid(u) * _sigmoid(-u)
            coeffs.append((grad_seq * d.weights).astype(np.float32))

        loss_fn = KTO(beta=beta, desirable_weight=dw, undesirable_weight=uw)
        out = a.forward_backward(datums, loss_fn)
        b.forward_backward(
            [Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coeffs)],
            Linear(scale=1.0 / len(datums)),
        )
        out_split = split.forward_backward(datums, loss_fn)

        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        assert_same_grads(self, a, split, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(out["loss_sum"], ref_loss_sum, places=4)
        self.assertAlmostEqual(out["loss"], ref_loss_sum / len(datums), places=4)
        self.assertAlmostEqual(out["loss"], out_split["loss"], places=5)
        self.assertAlmostEqual(out["kl_ref"], z_ref, places=4)
        self.assertAlmostEqual(out_split["kl_ref"], z_ref, places=4)
        self.assertAlmostEqual(out["chosen_reward_mean"], beta * (seq_lrs[0] + seq_lrs[2]) / 2.0, places=4)
        self.assertAlmostEqual(out["rejected_reward_mean"], beta * (seq_lrs[1] + seq_lrs[3]) / 2.0, places=4)
        self.assertAlmostEqual(out["ref_diff_max"], 0.5, places=4)

        # Negative mean log-ratio clamps z_ref to 0.0
        neg_datums, _ = _ref_datums(a, shifts=(-0.4, -0.2), advantages=(1.0, -1.0))
        out_neg = a.forward_backward(neg_datums, KTO(beta=0.1), backward=False)
        self.assertEqual(out_neg["kl_ref"], 0.0)

    def test_npo_matches_hand_computed_loss_and_gradients(self) -> None:
        import numpy as np

        from grad_trainer.losses import NPO, Datum, Linear

        a, b, split = engine(), engine(), engine()
        split.micro_batch_tokens = 32
        shifts = (0.25, -0.35, 0.0)
        datums, lps = _ref_datums(a, shifts=shifts)
        beta = 0.15

        coeffs = []
        ref_loss_sum = 0.0
        for d, lp in zip(datums, lps):
            delta = float((d.weights * (lp - d.ref_logprobs)).sum())
            ref_loss_sum += -(2.0 / beta) * _log_sigmoid(-beta * delta)
            # d/d(lp_t) = 2 * sigmoid(beta * delta) * w_t
            grad_coeff = 2.0 * _sigmoid(beta * delta)
            coeffs.append((grad_coeff * d.weights).astype(np.float32))

        out = a.forward_backward(datums, NPO(beta=beta))
        b.forward_backward(
            [Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coeffs)],
            Linear(scale=1.0 / len(datums)),
        )
        out_split = split.forward_backward(datums, NPO(beta=beta))

        assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
        assert_same_grads(self, a, split, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(out["loss_sum"], ref_loss_sum, places=4)
        self.assertAlmostEqual(out["loss"], out_split["loss"], places=5)
        self.assertAlmostEqual(out["ref_diff_max"], 0.35, places=4)

    def test_kl_anchor_k3_mse_and_zero_beta_matches_cross_entropy(self) -> None:
        import numpy as np

        from grad_trainer.losses import CrossEntropy, Datum, KLAnchor, Linear

        # beta=0 reduces identically to CrossEntropy
        a0, ce0 = engine(), engine()
        datums0, _ = _ref_datums(a0, shifts=(0.2, -0.3))
        out0 = a0.forward_backward(datums0, KLAnchor(beta=0.0, mode="k3"))
        out_ce = ce0.forward_backward(datums0, CrossEntropy())
        assert_same_grads(self, a0, ce0, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(out0["loss"], out_ce["loss"], places=5)

        # mode="k3" exact hand-computed loss & gradient:
        # term_t = -lp_t + beta * (exp(ref - lp) - (ref - lp) - 1)
        # d(term_t)/d(lp_t) = -1 + beta * (1 - exp(ref - lp))
        for mode in ("k3", "mse"):
            a, b, split = engine(), engine(), engine()
            split.micro_batch_tokens = 32
            shifts = (0.3, -0.25)
            datums, lps = _ref_datums(a, shifts=shifts)
            beta = 0.4
            coeffs = []
            ref_loss_sum = 0.0
            total_w = sum(float(d.weights.sum()) for d in datums)
            for d, lp in zip(datums, lps):
                mask = d.weights != 0
                diff_ref_lp = d.ref_logprobs - lp  # = -shift on masked tokens
                if mode == "k3":
                    kl = np.where(mask, np.exp(diff_ref_lp) - diff_ref_lp - 1.0, 0.0)
                    d_kl = np.where(mask, 1.0 - np.exp(diff_ref_lp), 0.0)
                else:
                    kl = np.where(mask, (lp - d.ref_logprobs) ** 2, 0.0)
                    d_kl = np.where(mask, 2.0 * (lp - d.ref_logprobs), 0.0)
                ref_loss_sum += float((d.weights * (-lp + beta * kl)).sum())
                coeffs.append((d.weights * (-1.0 + beta * d_kl)).astype(np.float32))

            out = a.forward_backward(datums, KLAnchor(beta=beta, mode=mode))
            b.forward_backward(
                [Datum(tokens=d.tokens, coefficients=c) for d, c in zip(datums, coeffs)],
                Linear(scale=1.0 / total_w),
            )
            out_split = split.forward_backward(datums, KLAnchor(beta=beta, mode=mode))

            assert_same_grads(self, a, b, rtol=1e-4, atol=1e-6)
            assert_same_grads(self, a, split, rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(out["loss_sum"], ref_loss_sum, places=4)
            self.assertAlmostEqual(out["loss"], out_split["loss"], places=5)
            self.assertGreaterEqual(out["kl_ref"], 0.0)
            self.assertAlmostEqual(out["ref_diff_max"], 0.3, places=4)

    def test_wire_round_trip_and_parameter_validation(self) -> None:
        import numpy as np

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import KLAnchor, KTO, NPO, ORPO, SimPO, Datum, from_wire
        from grad_trainer.session import Session, encode

        eng = engine()
        sess = Session(eng)
        datums, _ = _ref_datums(eng, shifts=(0.1, -0.1), advantages=(1.0, -1.0))
        wire = [
            {
                "tokens": encode(d.tokens, "int32"),
                "weights": encode(d.weights, "float32"),
                "ref_logprobs": encode(d.ref_logprobs, "float32"),
                "advantages": encode(d.advantages, "float32"),
            }
            for d in datums
        ]
        for loss_wire, expected_metric in (
            ({"type": "simpo", "beta": 2.0, "gamma": 0.5}, "preference_accuracy"),
            ({"type": "orpo", "beta": 0.1}, "or_loss_mean"),
            ({"type": "kto", "beta": 0.1, "desirable_weight": 1.0, "undesirable_weight": 1.0}, "kl_ref"),
            ({"type": "npo", "beta": 0.1}, "ref_diff_max"),
            ({"type": "kl_anchor", "beta": 0.1, "mode": "k3"}, "sft_loss_mean"),
        ):
            outcome = sess.run("forward_backward", {"data": wire, "loss": loss_wire})
            self.assertIn(expected_metric, outcome.result["metrics"], loss_wire["type"])

        # SimPO & ORPO work directly on rendered chat messages via Session.run
        chat_wire = [{"messages": r["messages"]} for r in RECORDS[:2]]
        simpo_chat = sess.run("forward_backward", {"data": chat_wire, "loss": {"type": "simpo"}})
        self.assertIn("preference_accuracy", simpo_chat.result["metrics"])

        # Parameter and datum validation
        with self.assertRaisesRegex(RecipeDataError, "simpo"):
            SimPO(beta=0.0)
        with self.assertRaisesRegex(RecipeDataError, "simpo"):
            SimPO(gamma=-0.1)
        with self.assertRaisesRegex(RecipeDataError, "simpo"):
            eng.forward_backward(datums[:1], SimPO())
        with self.assertRaisesRegex(RecipeDataError, "positive total weight"):
            zero_w = Datum(tokens=datums[0].tokens, weights=np.zeros(len(datums[0].tokens), dtype=np.float32))
            eng.forward_backward([zero_w, datums[1]], SimPO())
        with self.assertRaisesRegex(RecipeDataError, "orpo"):
            ORPO(beta=0.0)
        with self.assertRaisesRegex(RecipeDataError, "orpo"):
            eng.forward_backward(datums[:1], ORPO())
        with self.assertRaisesRegex(RecipeDataError, "kto"):
            KTO(beta=0.0)
        with self.assertRaisesRegex(RecipeDataError, "kto"):
            KTO(desirable_weight=0.0)
        with self.assertRaisesRegex(RecipeDataError, "kto"):
            KTO(undesirable_weight=-1.0)
        with self.assertRaisesRegex(RecipeDataError, "all \\+1"):
            bad_adv = np.where(datums[0].weights != 0, 0.5, 0.0).astype(np.float32)
            eng.forward_backward(
                [Datum(tokens=datums[0].tokens, weights=datums[0].weights, ref_logprobs=datums[0].ref_logprobs, advantages=bad_adv)],
                KTO(),
            )
        with self.assertRaisesRegex(RecipeDataError, "npo"):
            NPO(beta=0.0)
        with self.assertRaisesRegex(RecipeDataError, "kl_anchor"):
            KLAnchor(beta=-0.1)
        with self.assertRaisesRegex(RecipeDataError, "kl_anchor"):
            KLAnchor(mode="invalid")
        with self.assertRaisesRegex(RecipeDataError, "Unknown loss type"):
            from_wire({"type": "not_a_loss"})
