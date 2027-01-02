"""CPU references and engine/recipe integration for opt-in future-KL weighting."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest import mock

import numpy as np
from helpers import Recorder, TorchCase, run_recipe
from test_engine import engine
from test_rl_losses import assert_same_grads, rl_datums
from test_torch_grpo import BASE_CONFIG, GSM8K_RECORDS

from grad_trainer.bundles import bundle_directory, read_artifact_bundle
from grad_trainer.engine import LoraEngine
from grad_trainer.errors import RecipeConfigError, RecipeDataError
from grad_trainer.fipo import _scan, compute_fipo_influence, compute_token_kl
from grad_trainer.fipo import compute_discounted_future_kl as dense
from grad_trainer.fipo import compute_discounted_future_kl_segmented as packed
from grad_trainer.losses import (
    CISPO,
    FIPO,
    FIPOKL,
    GRPOKL,
    PPO,
    Datum,
    FIPOConfig,
    Linear,
    StableReinforce,
)
from grad_trainer.recipes.grpo import GRPOTask, resolve_grpo_settings
from grad_trainer.runner_types import ResumeState
from grad_trainer.session import Session, failed_op


class ConfigTests(unittest.TestCase):
    def test_torch_free_imports(self) -> None:
        code = "import sys, grad_trainer.fipo, grad_trainer.losses; sys.exit('torch' in sys.modules)"
        subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)

    def test_defaults_and_round_trip(self) -> None:
        defaults = FIPOConfig()
        self.assertEqual(defaults.to_dict(), {
            "decay_rate": 32.0, "gamma": None, "future_kl_coef": 1.0, "kl_estimator": "k1",
            "clip_low": 1.0, "clip_high": 1.2, "safety_threshold": 2.0, "safety_min_weight": 0.8,
            "dual_clip": 3.0, "dual_clip_participation_mask": True, "max_future_kl": 20.0, "chunk_size": 128,
        })
        with self.assertRaises(FrozenInstanceError):
            defaults.gamma = 0.0
        config = FIPOConfig(gamma=1, clip_low=None, clip_high=None, future_kl_coef=0, dual_clip=None)
        self.assertIs(type(config.gamma), float)
        self.assertIs(type(config.future_kl_coef), float)
        self.assertEqual(FIPOConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)

    def test_invalid_settings(self) -> None:
        for field in FIPOConfig().to_dict().keys() - {"kl_estimator", "dual_clip_participation_mask"}:
            for bad in (True, False, math.nan, math.inf, -math.inf, "2", -1):
                with self.subTest(field=field, bad=bad), self.assertRaises(RecipeConfigError):
                    FIPOConfig.from_dict({field: bad})
        for bad in (
            {"gamma": 1.1}, {"decay_rate": 0}, {"decay_rate": None}, {"max_future_kl": 0},
            {"clip_high": 0, "clip_low": None}, {"clip_low": 1.3}, {"safety_min_weight": 1.1},
            {"safety_threshold": 0}, {"dual_clip": 1}, {"dual_clip": 0.5}, {"chunk_size": 0},
            {"chunk_size": 1.5}, {"kl_estimator": "kl"}, {"dual_clip_participation_mask": 0},
            {"future_kl_coef": 10**400}, {"typo": 0}, None,
        ):
            with self.subTest(bad=bad), self.assertRaises(RecipeConfigError):
                FIPOConfig.from_dict(bad)

    def test_grpo_options(self) -> None:
        for params in ({}, {"fipo": None}, {"fipo": False}, {"fipo": {"enabled": False}}):
            self.assertIsNone(resolve_grpo_settings(params)[0].fipo)
        config = FIPOConfig(gamma=0.25)
        self.assertIs(resolve_grpo_settings({"fipo": config})[0].fipo, config)
        self.assertEqual(resolve_grpo_settings({"fipo": True})[0].fipo, FIPOConfig())
        nested = {"kind": "grpo", "fipo": {"enabled": True, "gamma": 0.25}}
        self.assertEqual(resolve_grpo_settings({"loss": nested})[0].fipo, config)
        self.assertEqual(resolve_grpo_settings({"loss": nested, "fipo": config})[0].fipo, config)
        self.assertTrue(nested["fipo"]["enabled"])
        for bad in (1, 0, [], "true", {"enabled": 1}, {"gamma": 2}, {"enabled": False, "bad": 2}):
            with self.assertRaises(RecipeConfigError):
                resolve_grpo_settings({"fipo": bad})
        with self.assertRaises(RecipeConfigError):
            resolve_grpo_settings({"loss": nested, "fipo": False})

    def test_invalid_loss_and_datum(self) -> None:
        for coef in (-0.01, 11, True, math.nan, math.inf, "1"):
            with self.assertRaises(RecipeDataError):
                FIPOKL(kl_coef=coef)
        for kwargs in ({"scale": math.inf}, {"clip_low": -1}, {"clip_high": True}, {"fipo": {}}):
            with self.assertRaises(RecipeDataError):
                FIPO(**kwargs)
        a = np.array([0, 1, 0, 1])
        d = Datum(a, weights=a, sampling_logprobs=-a, advantages=a, ref_logprobs=-a)
        for loss in (FIPO(), FIPOKL()):
            pos = loss.prepare([d]).arrays["pos"][0]
            np.testing.assert_array_equal(pos, np.arange(4))
            self.assertEqual(pos.dtype, np.float32)
            for name in ("weights", "sampling_logprobs", "advantages"):
                with self.assertRaisesRegex(RecipeDataError, name):
                    loss.prepare([replace(d, **{name: None})])
            with self.assertRaisesRegex(RecipeDataError, "non-negative"):
                loss.prepare([d, replace(d, weights=np.array([0, 2, -1, 1]))])
        with self.assertRaisesRegex(RecipeDataError, "ref_logprobs"):
            FIPOKL().prepare([replace(d, ref_logprobs=None)])


def matrix_reference(x, gamma, active, participating):
    """Independent quadratic dense reference, never compressing masked gaps."""
    import torch

    p = torch.arange(x.shape[-1], dtype=torch.float64)
    kernel = (gamma ** (p[None, :] - p[:, None]).clamp_min(0)).triu()
    return (x.double().masked_fill(~(active & participating), 0) @ kernel.T).masked_fill(~active, 0)


class ScanTests(TorchCase):
    def test_masked_blocks_with_gapped_positions_and_carries(self) -> None:
        import torch

        x = torch.randn(3, 211, generator=torch.Generator().manual_seed(61), dtype=torch.float64)
        active = torch.arange(x.size(1)).expand_as(x) % 3 != 1
        active[0, 192:] = False  # Exactly 128 tokens, then a boundary and a short segment.
        active[1, 5:] = False
        participating = x < 1
        rows, pos = active.nonzero().T
        ids = torch.tensor([2, 7, 19])[rows]
        signal = x.masked_fill(~participating, 0)[rows, pos]
        for gamma in (None, 0.0, 0.5, 1.0):
            discount = 2 ** (-1 / 13) if gamma is None else gamma
            expected = matrix_reference(x, discount, active, participating)[rows, pos]
            for width in (1, 2, 7, 128):
                with self.subTest(gamma=gamma, width=width):
                    cfg = FIPOConfig(gamma=gamma, decay_rate=13, chunk_size=width)
                    actual = _scan(signal[None], cfg, pos=pos.float(), ids=ids)[0]
                    self.assertLess((actual - expected).abs().max().item(), 1e-12)

    def test_invalid_packed_positions_are_recoverable(self) -> None:
        import torch

        x = torch.ones(3)
        ids = torch.tensor([5, 2, 5])
        with mock.patch.object(torch, "_assert_async", side_effect=AssertionError):
            with self.assertRaisesRegex(RecipeDataError, "increasing") as caught:
                packed(x, ids, positions=torch.tensor([2, 0, 2]))
            error = failed_op("forward_backward", caught.exception, x.device)
            self.assertEqual(error["code"], "invalid_datum")
            result = packed(x, ids, positions=torch.tensor([2, 0, 4]), gamma=0.5)
            torch.testing.assert_close(result, x.new_tensor([1.25, 1., 1.]))

    def test_dense_reference(self) -> None:
        import torch

        x = torch.randn(3, 37, generator=torch.Generator().manual_seed(16), dtype=torch.float64)
        active, participating = x > -1, x < 1
        for rate, gamma in ((0.25, None), (32, None), (1e4, None), (5e-324, None),
                            (5, 0), (5, 0.5), (5, 0.95), (5, 1)):
            expected = matrix_reference(x, 2 ** (-1 / rate) if gamma is None else gamma, active, participating)
            for width in (1, 2, 7, 64, 128):
                got = dense(x, active, decay_rate=rate, gamma=gamma, participation_mask=participating, chunk_size=width)
                torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = dense(x.half(), decay_rate=5e-324)
            torch.testing.assert_close(got, x.half().float(), rtol=0, atol=0)

    def test_segment_order_and_gaps(self) -> None:
        import torch

        # Rows are packed longest first, with non-consecutive IDs and masked turns.
        x = torch.arange(33, dtype=torch.float64).reshape(3, 11)
        active = torch.tensor([[0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1],
                               [0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0],
                               [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
        participating = x % 3 != 0
        for rows, pos in (active.nonzero().T, active.T.nonzero().T.flip(0)):
            ids = torch.tensor([99, 2, 17])[rows]
            for gamma in (0, 0.5, 0.95, 1):
                expected = matrix_reference(x, gamma, active, participating)[rows, pos]
                for width in (1, 2, 7, 64, 128):
                    got = packed(x[rows, pos], ids, positions=pos.float(), gamma=gamma,
                                 participation_mask=participating[rows, pos], chunk_size=width)
                    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
            extreme = x[rows, pos].masked_fill(rows == 1, 1e30)
            isolated = packed(extreme, ids, gamma=1)
            torch.testing.assert_close(isolated[rows == 0], x[0, active[0]].flip(0).cumsum(0).flip(0))

    def test_interleaved_implicit_positions_mask_block_and_carry(self) -> None:
        import torch

        ids = torch.tensor([2, 5, 7, 2, 5, 7, 7, 5, 2])
        x = torch.arange(9, dtype=torch.double)
        for width in (1, 2, 3, 4, 128):
            actual = packed(x, ids, gamma=0.5, chunk_size=width)
            for i in (2, 5, 7):
                a, b, c = x[ids == i]
                expected = torch.stack([a + b / 2 + c / 4, b + c / 2, c])
                torch.testing.assert_close(actual[ids == i], expected)

    def test_empty_singleton_and_invalid_inputs(self) -> None:
        import torch

        for shape in ((0, 5), (3, 0), (1, 1)):
            x = torch.ones(shape)
            torch.testing.assert_close(dense(x), x)
        for n in (0, 1):
            x = torch.ones(n)
            torch.testing.assert_close(packed(x), x)
            torch.testing.assert_close(packed(x, x.long(), positions=x), x)
        for bad in ([1, 1], [2, 1], [1, math.nan]):
            with self.assertRaisesRegex(RecipeDataError, "increasing"):
                packed(torch.ones(2), positions=torch.tensor(bad))
        with self.assertRaises(RecipeDataError):
            dense(torch.ones(2))
        with self.assertRaises(RecipeDataError):
            packed(torch.ones(3), torch.ones(2))

    def test_long_suffixes(self) -> None:
        import torch

        for n in (4096, 8192):
            x = torch.ones(n, dtype=torch.float64)
            gamma = 2 ** (-1 / 32)
            expected = (1 - gamma ** torch.arange(n, 0, -1, dtype=x.dtype)) / (1 - gamma)
            start = time.perf_counter()
            a = dense(x[None])[0]
            b = packed(x, torch.zeros(n, dtype=torch.long), positions=torch.arange(n))
            c = packed(x, positions=2 * torch.arange(n), decay_rate=64)
            self.assertLess(time.perf_counter() - start, 2.0)
            for actual in (a, b, c):
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


class InfluenceTests(TorchCase):
    def test_invalid_influence_shapes(self) -> None:
        import torch

        for shape in ((), (1, 2, 3)):
            x = torch.ones(shape)
            with self.assertRaisesRegex(RecipeDataError, "1D packed or 2D dense"):
                compute_fipo_influence(x, x, x, FIPOConfig())
        for shape in ((3,), (2, 3)):
            x = torch.ones(shape)
            for field in ("sampling_logprobs", "advantages", "weights"):
                args = {"sampling_logprobs": x, "advantages": x, "weights": x}
                args[field] = x[:1]
                with self.subTest(shape=shape, field=field), self.assertRaisesRegex(RecipeDataError, field):
                    compute_fipo_influence(x, config=FIPOConfig(), **args)
        x = torch.ones(2, 3)
        for field in ("segment", "positions"):
            with self.assertRaisesRegex(RecipeDataError, field):
                compute_fipo_influence(x, x, x, FIPOConfig(), **{field: torch.arange(3)})

    def test_estimators(self) -> None:
        import torch

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            lp = torch.tensor([-32, -1, -2, 0, -1], dtype=dtype)
            slp = torch.tensor([0, -2, -2, -30, 0], dtype=dtype)
            lr = torch.tensor([-32, 1, 0, 30, -1], dtype=torch.float64 if dtype == torch.float64 else torch.float32)
            torch.testing.assert_close(compute_token_kl(lp, slp), lr)
            torch.testing.assert_close(compute_token_kl(lp, slp, "k2"), 0.5 * lr.clamp(-20, 20).square())
            expected = torch.tensor([10, math.exp(-1), 0, 10, math.e - 2], dtype=lr.dtype)
            torch.testing.assert_close(compute_token_kl(lp, slp, "k3"), expected)
        with self.assertRaises(RecipeConfigError):
            compute_token_kl(lp, slp, "k4")

    def test_k1_cancels_before_influence_clipping(self) -> None:
        import torch

        lp = torch.tensor([-32., 0.], dtype=torch.float64)
        cfg = FIPOConfig(gamma=1, dual_clip=None, clip_low=None, future_kl_coef=0.5)
        weight, diag = compute_fipo_influence(lp, lp.new_tensor([0, -30]), torch.ones_like(lp), cfg)
        torch.testing.assert_close(diag["future_kl"], lp.new_tensor([-2, 30]))
        torch.testing.assert_close(weight, lp.new_tensor([math.exp(-1), 1.2]))

    def test_low_precision_influence_and_reference(self) -> None:
        import torch

        for dtype in (torch.bfloat16, torch.float16):
            lp = torch.tensor([-1., -2., -3.], dtype=dtype, requires_grad=True)
            slp = lp.detach() - 0.125
            adv = torch.ones_like(lp)
            w = lp.new_tensor([0.75, 0, -2])
            cfg = FIPOConfig(gamma=0, future_kl_coef=0.75)
            weight, diag = compute_fipo_influence(lp, slp, adv, cfg, weights=w)
            expected = torch.tensor([0.125, 0., 0.], dtype=torch.float32).mul(0.75).exp()
            self.assertEqual(weight.dtype, dtype)
            self.assertEqual(diag["future_kl"].dtype, torch.float32)
            torch.testing.assert_close(weight, expected.to(dtype), atol=0, rtol=0)
            torch.testing.assert_close(diag["influence_weight"], expected, atol=0, rtol=0)
            self.assertNotEqual(weight[0].item(), expected[0].item())

            values = {"adv": adv, "slp": slp, "w": w, "ref_lp": lp.detach() + 0.25}
            for loss, coef in ((FIPO(fipo=cfg), 0.), (FIPOKL(fipo=cfg, kl_coef=0.3), 0.3)):
                result = loss.terms(lp, values)
                reference = 0.75 * (coef * (math.exp(0.25) - 1.25) - math.exp(0.125) * expected[0])
                torch.testing.assert_close(result, reference, atol=1e-7, rtol=0)
                self.assertEqual(loss.stats(lp, values)["fipo_influence_weight_mean"][1].item(), expected[0].item())
                grad, = torch.autograd.grad(result, lp)
                torch.testing.assert_close(grad[1:], torch.zeros_like(lp[1:]))

    def test_inactive_tokens_excluded_from_stats(self) -> None:
        import torch

        lp = torch.tensor([2.5, 9., 1.6, 4., 8., 0.6], dtype=torch.float64).log()
        values = {"slp": torch.zeros_like(lp), "adv": lp.new_tensor([-1, -1, 1, -1, 1, -1]),
                  "w": lp.new_tensor([1, 0, 1, 1, -1, 1])}
        loss = FIPO(fipo=FIPOConfig(gamma=0, clip_low=0.3, clip_high=0.9))
        # Mean metrics are sums here. The engine divides by the number of trained tokens.
        expected = {
            "clip_fraction": 2, "fipo_dual_clip_fraction": 1,
            "fipo_future_kl_mean": math.log(2.5 * 1.6 * 0.6),
            "fipo_influence_weight_mean": 3 * 0.9 + 0.6, "fipo_influence_weight_max": 0.9,
            "fipo_clip_fraction": 3, "fipo_safety_fraction": 2,
        }
        stats = loss.stats(lp, values)
        inactive = loss.stats(lp, {**values, "w": torch.zeros_like(lp)})
        for key, value in expected.items():
            self.assertAlmostEqual(stats[key][1].item(), value, places=12, msg=key)
            self.assertEqual(inactive[key][1].item(), 0, key)

    def test_dual_clipping_preserves_only_reference_gradient(self) -> None:
        import torch

        lp = torch.tensor([-1., -2.], dtype=torch.float64, requires_grad=True)
        ref = lp.detach() + lp.new_tensor([0.25, -0.4])
        values = {"adv": lp.new_tensor([-1, -2]), "w": torch.ones_like(lp),
                  "slp": lp.detach() - math.log(5), "ref_lp": ref}
        cfg = FIPOConfig(dual_clip=3., dual_clip_participation_mask=False, safety_threshold=None)
        pg = FIPO(fipo=cfg).terms(lp, values)
        self.assertAlmostEqual(pg.item(), 3 * 3 * 1.2)
        grad, = torch.autograd.grad(pg, lp)
        torch.testing.assert_close(grad, torch.zeros_like(lp), rtol=0, atol=0)
        coef = 0.17
        loss = FIPOKL(fipo=cfg, kl_coef=coef).terms(lp, values)
        grad, = torch.autograd.grad(loss, lp)
        torch.testing.assert_close(grad, coef * (1 - (ref - lp).exp()), rtol=0, atol=1e-15)

    def test_clip_safety_dual_and_inactive(self) -> None:
        import torch

        lp = torch.tensor([4., 4., 2.5, 2., 0.1, 0.5, 1.1], dtype=torch.double).log().requires_grad_()
        adv = lp.new_tensor([1, -1, -1, -1, 1, -1, 1])
        slp, w = torch.zeros_like(lp), lp.new_tensor([1, 1, 1, 1, 0, 1, 1])
        cfg = FIPOConfig(gamma=0)
        weight, diag = compute_fipo_influence(lp, slp, adv, cfg, weights=w)
        torch.testing.assert_close(weight, lp.new_tensor([1, 1, 1, 1.2, 1, 1, 1.1]))
        self.assertEqual(diag["participating"].tolist(), [False, False, True, True, False, True, True])
        self.assertEqual(diag["safety_triggered"].tolist(), [False, True, True, False, False, False, False])
        self.assertEqual(diag["clipped"].tolist(), [False, False, True, True, False, True, False])
        self.assertTrue(all(not v.requires_grad for v in diag.values()))
        self.assertFalse(weight.requires_grad)
        values = {"slp": slp, "w": w, "adv": adv}
        loss = FIPO(fipo=cfg)
        stats = loss.stats(lp, values)
        self.assertEqual(float(stats["fipo_dual_clip_fraction"][1]), 1)
        self.assertEqual(float(stats["fipo_clip_fraction"][1]), 3)
        self.assertAlmostEqual(float(stats["fipo_influence_weight_mean"][1]), float(weight.sum()) - 1)
        loss.terms(lp, values).backward()
        torch.testing.assert_close(lp.grad, lp.new_tensor([0, 0, 2.5, 2.4, 0, 0, -1.21]))

        unmasked = replace(cfg, dual_clip_participation_mask=False, clip_low=None, safety_threshold=None)
        for low, high in ((None, 1.2), (0.8, 1.2), (0.8, None), (None, None)):
            config = replace(unmasked, clip_low=low, clip_high=high)
            result, _ = compute_fipo_influence(lp, slp, adv, config)
            torch.testing.assert_close(result, lp.exp().clamp(low or 0, high or math.inf))
        config = replace(unmasked, gamma=1, safety_threshold=2, safety_min_weight=0.7)
        result, _ = compute_fipo_influence(lp, slp, adv, config)
        self.assertAlmostEqual(float(result[2]), 0.7)

    def test_extreme_signal_and_masked_nan(self) -> None:
        import torch

        cfg = FIPOConfig(clip_low=None, clip_high=None, max_future_kl=100, gamma=1, dual_clip=None)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            lp = torch.tensor([[0.] + [100.] * 10 + [math.nan]], dtype=dtype, requires_grad=True)
            w = torch.ones_like(lp)
            w[0, -1] = 0
            adv, slp = w.clone(), torch.zeros_like(lp)
            adv[0, -1] = slp[0, -1] = math.nan
            weight, diag = compute_fipo_influence(lp, slp, adv, cfg, weights=w)
            self.assertEqual(weight.dtype, dtype)
            self.assertTrue(torch.isfinite(weight).all())
            self.assertEqual(weight[0, -1], 1)
            self.assertEqual(diag["future_kl"][0, -1], 0)
            self.assertGreater(weight[0, 0], 100)
            values = {"adv": adv, "slp": slp, "w": w, "ref_lp": slp}
            for loss in (FIPO(fipo=cfg), FIPOKL(fipo=cfg)):
                value = loss.terms(lp, values)
                self.assertTrue(torch.isfinite(value))
                grad, = torch.autograd.grad(value, lp)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertEqual(grad[0, -1], 0)
                metrics = loss.stats(lp, values)
                json.dumps({k: float(v) for k, (_, v) in metrics.items()}, allow_nan=False)

    def test_gradcheck_and_surrogate_ties(self) -> None:
        import torch

        lp = torch.tensor([1.1, 2., 0.5, 4., 1.5], dtype=torch.float64).log().requires_grad_()
        values = {"adv": lp.new_tensor([1, 1, -1, -1, -1]), "w": torch.ones_like(lp),
                      "slp": torch.zeros_like(lp), "ref_lp": torch.full_like(lp, -0.1)}
        # Hold the detached multiplier fixed for finite differences by saturating its upper clip.
        cfg = FIPOConfig(gamma=1, clip_high=1.05, safety_threshold=None)
        for loss in (FIPO(fipo=cfg), FIPOKL(fipo=cfg)):
            self.assertTrue(torch.autograd.gradcheck(lambda x, strategy=loss: strategy.terms(x, values), (lp,)))
        value = FIPO(fipo=FIPOConfig(gamma=0)).terms(lp, values)
        grad, = torch.autograd.grad(value, lp)
        torch.testing.assert_close(grad, lp.new_tensor([-1.21, 0, 0, 0, 1.8]))
        ties = torch.zeros_like(lp, requires_grad=True)
        FIPO(clip_low=0, clip_high=0).terms(ties, values).backward()
        torch.testing.assert_close(ties.grad, -values["adv"])
        self.assertEqual(FIPOKL(kl_coef=0).terms(lp, values), FIPO().terms(lp, values))
        empty = FIPO().stats(lp[:0], {k: v[:0] for k, v in values.items()})
        self.assertTrue(all(float(v) == 0 for _, v in empty.values()))

    def test_extreme_finite_scalars_and_zero_coefficient(self) -> None:
        import torch

        x = torch.tensor([0., 1., -1.])
        cfg = FIPOConfig(gamma=0, future_kl_coef=1e100, max_future_kl=1e100, clip_low=None, clip_high=1e100)
        weight, _ = compute_fipo_influence(x, x * 0, x, cfg)
        self.assertTrue(torch.isfinite(weight).all())
        self.assertEqual(weight[0], 1)
        self.assertEqual(weight[2], 0)
        disabled = replace(cfg, future_kl_coef=0, clip_low=2)
        weight, _ = compute_fipo_influence(x, x * 0, x, disabled)
        torch.testing.assert_close(weight, torch.ones_like(x))

    def test_seeded_packed_properties(self) -> None:
        import torch

        rng = np.random.default_rng(2301)
        for i in range(36):
            shape = (int(rng.integers(1, 7)), int(rng.integers(3, 37)))
            x = torch.from_numpy(rng.uniform(-2, 2, shape))
            adv = torch.from_numpy(rng.normal(size=shape))
            active = torch.from_numpy(rng.random(shape) > 0.35)
            active[:, 0] = False
            active[:, -1] = True
            pos, row = active.T.nonzero().T
            ids = torch.from_numpy(rng.permutation(shape[0]))[row]
            cfg = FIPOConfig(
                gamma=(None, 0., 0.95, 1.)[i % 4], decay_rate=float(rng.uniform(0.5, 64)),
                kl_estimator=("k1", "k2", "k3")[i % 3], chunk_size=int(rng.integers(1, 12)),
                clip_low=None if i % 2 else 0.9, clip_high=None if i % 5 else 1.2,
                safety_threshold=1.8 if i % 3 else None, dual_clip=None if i % 5 == 1 else 3.,
                dual_clip_participation_mask=bool(i % 2),
            )
            gamma = cfg.gamma if cfg.gamma is not None else 2 ** (-1 / cfg.decay_rate)
            signal = compute_token_kl(x, torch.zeros_like(x), cfg.kl_estimator)
            part = active
            if cfg.dual_clip is not None and cfg.dual_clip_participation_mask:
                part = active & (x.exp() <= cfg.dual_clip)
            expected = matrix_reference(signal, gamma, active, part)
            lp = x[row, pos].requires_grad_()
            values = {"w": torch.ones_like(lp), "adv": adv[row, pos], "slp": torch.zeros_like(lp), "pos": pos, "ref_lp": -lp.detach()}
            flat, diag = compute_fipo_influence(lp, values["slp"], values["adv"], cfg, segment=ids, positions=pos)
            padded, _ = compute_fipo_influence(x, torch.zeros_like(x), adv, cfg, weights=active)
            torch.testing.assert_close(diag["future_kl"], expected[row, pos], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(flat, padded[row, pos], rtol=1e-12, atol=1e-12)
            self.assertTrue(torch.isfinite(flat).all())
            loss = (FIPO if i % 2 else FIPOKL)(fipo=cfg)
            whole = loss.terms(lp, values, segment=ids)
            parts = sum(loss.terms(lp[ids == j], {k: v[ids == j] for k, v in values.items()}) for j in range(shape[0]))
            torch.testing.assert_close(whole, parts, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(torch.autograd.grad(whole, lp), torch.autograd.grad(parts, lp))


class EngineTests(TorchCase):
    @staticmethod
    def datums(eng):
        data = rl_datums(eng)
        out = []
        for d, ratio in zip(data, (1.1, 0.9, 1.4, 4.0)):
            lp = d.sampling_logprobs
            mask = d.weights > 0
            out.append(replace(d, sampling_logprobs=np.where(mask, lp - math.log(ratio), 0),
                               ref_logprobs=np.where(mask, lp + 0.3, 0)))
        return out

    def test_all_zero_and_mixed_batches(self) -> None:
        for loss in (PPO(), GRPOKL(), FIPO(), FIPOKL()):
            with self.subTest(loss=loss.name):
                a, b = engine(), engine()
                data = self.datums(a)
                zero = replace(data[0], weights=np.zeros_like(data[0].weights))
                out = a.forward_backward([zero], loss)
                for key in ("loss", "loss_sum", "trained_tokens", "weight_sum"):
                    self.assertEqual(out[key], 0.)
                self.assertTrue(all(p.grad is None for p in a.params.values()))
                mixed = a.forward_backward([data[1], zero, *data[2:]], loss)
                active = b.forward_backward(data[1:], loss)
                self.assertEqual(mixed.pop("tokens"), active.pop("tokens") + len(zero.tokens))
                self.assertEqual(mixed, active)
                assert_same_grads(self, a, b, rtol=0, atol=0)

    def test_exact_baselines_and_legacy_losses(self) -> None:
        config = FIPOConfig(future_kl_coef=0, dual_clip=None)
        for baseline, new in ((PPO(), FIPO(fipo=config)), (GRPOKL(), FIPOKL(fipo=config))):
            a, b = engine(), engine()
            data = self.datums(a)
            before = a.forward_backward(data, baseline)
            after = b.forward_backward(data, new)
            self.assertEqual(before, {k: v for k, v in after.items() if not k.startswith("fipo_")})
            assert_same_grads(self, a, b, rtol=0, atol=0)
        for loss in (CISPO(), StableReinforce()):
            metrics = a.forward_backward(data, loss, backward=False)
            self.assertFalse(any(k.startswith("fipo") for k in metrics))
            self.assertAlmostEqual(metrics["ratio_mean"], before["ratio_mean"])
            self.assertEqual(metrics["entropy"], before["entropy"])

    def test_micro_batches_calls_and_session_state(self) -> None:
        for cls in (FIPO, FIPOKL):
            whole, micro, calls = engine(), engine(micro_batch_tokens=32), engine()
            data = self.datums(whole)
            loss = cls(scale=1 / sum(float(d.weights.sum()) for d in data))
            with mock.patch.object(loss, "terms", wraps=loss.terms) as terms:
                expected = whole.forward_backward(data, loss)
                self.assertEqual(terms.call_count, 1)
                terms.reset_mock()
                actual = micro.forward_backward(data, loss)
                self.assertGreater(terms.call_count, 1)
            self.assertEqual(expected.keys(), actual.keys())
            self.assertIn("entropy", expected)
            self.assertEqual(len([k for k in expected if k.startswith("fipo_")]), 6)
            for k in expected:
                self.assertAlmostEqual(expected[k], actual[k], delta=1e-6 * max(1, abs(expected[k])), msg=k)
            assert_same_grads(self, whole, micro, rtol=1e-6, atol=1e-7)
            first = calls.forward_backward(data[:2], loss)
            last = calls.forward_backward(data[2:], loss)
            self.assertAlmostEqual(expected["loss"], first["loss"] + last["loss"], places=6)
            assert_same_grads(self, whole, calls, rtol=1e-6, atol=1e-7)
            self.assertEqual(Session(whole).inferred_recipe_kind(), "rl")
            directory = self.tmpdir()
            whole.save_state(directory)
            restored = engine(adapter_dir=directory)
            restored.load_state(directory)
            self.assertEqual(Session(restored).inferred_recipe_kind(), "rl")
            assert_same_grads(self, whole, restored, rtol=0, atol=0)

    def test_gaps_match_linear_reference(self) -> None:
        a, b = engine(), engine()
        d = rl_datums(a, advantages=(1.0,))[0]
        lp = d.sampling_logprobs
        p = np.flatnonzero(d.weights)[[0, 1, -2, -1]]
        w, slp, coef = (np.zeros_like(lp) for _ in range(3))
        w[p] = [1, 0.25, 1, 2]
        slp[p] = lp[p] - np.array([0.04, -0.08, 0.14, 0.1])
        lr = lp[p] - slp[p]
        future = np.array([sum(lr[j] * 0.5 ** (p[j] - t) for j in range(i, len(p))) for i, t in enumerate(p)])
        coef[p] = -w[p] * np.exp(lr + future)
        cfg = FIPOConfig(gamma=0.5, clip_low=None, clip_high=None, chunk_size=2)
        metrics = a.forward_backward([replace(d, weights=w, sampling_logprobs=slp)], FIPO(fipo=cfg))
        b.forward_backward([Datum(d.tokens, coefficients=coef)], Linear(scale=1 / float(w.sum())))
        assert_same_grads(self, a, b)
        self.assertAlmostEqual(metrics["fipo_future_kl_mean"], float(future.mean()), places=5)


class RecipeTests(TorchCase):
    def test_skipped_step_has_no_influence_on_the_report(self) -> None:
        params = {**BASE_CONFIG["recipe_params"], "fipo": True}
        config = {**BASE_CONFIG, "recipe_params": params, "split": {"eval_fraction": 0.0, "seed": 7}}
        original = GRPOTask._sample

        def skip_second(task, items, **kwargs):
            if task._attempted_steps:
                return [None] * len(items)
            return original(task, items, **kwargs)

        rec = Recorder(self.tmpdir())
        with mock.patch.object(GRPOTask, "_sample", skip_second):
            out = run_recipe("grpo", config, GSM8K_RECORDS, self.tmpdir(), recorder=rec)
        trained, skipped = rec.metrics
        self.assertEqual(skipped["optimizer_step"], 0)
        self.assertEqual(skipped["fipo_influence_weight_mean"], 0)
        self.assertEqual(out.eval_report["mean_fipo_influence_weight"], trained["fipo_influence_weight_mean"])

    def test_grpo_selection_bundle_and_resume(self) -> None:
        original = LoraEngine.forward_backward
        seen = []

        def capture(eng, datums, loss, **kwargs):
            seen.append(type(loss))
            return original(eng, datums, loss, **kwargs)

        with mock.patch.object(LoraEngine, "forward_backward", capture):
            for coef, loss in ((0., FIPO), (0.04, FIPOKL)):
                cfg = FIPOConfig(gamma=0.75, kl_estimator="k2")
                params = {**BASE_CONFIG["recipe_params"], "kl_coef": coef, "fipo": cfg.to_dict()}
                config = {**BASE_CONFIG, "recipe_params": params}
                rec = Recorder(self.tmpdir(), stop_after=1)
                stopped = run_recipe("grpo", config, GSM8K_RECORDS, self.tmpdir(), recorder=rec)
                self.assertEqual(stopped.status, "cancelled")
                step, _, checkpoint, meta = rec.checkpoints[-1]
                self.assertEqual(meta["manifest"]["fipo"], cfg.to_dict())
                resumed = Recorder(self.tmpdir())
                out = run_recipe("grpo", config, GSM8K_RECORDS, self.tmpdir(), recorder=resumed,
                                 resume=ResumeState(step, checkpoint))
                self.assertEqual(seen[-2:], [loss, loss])
                self.assertEqual(out.status, "completed")
                self.assertEqual(out.manifest["steps_completed"], 2)
                self.assertEqual(out.eval_report["fipo"], cfg.to_dict())
                steps = rec.metrics + resumed.metrics
                for metrics in steps:
                    for key in ("future_kl_mean", "influence_weight_mean", "clip_fraction", "safety_fraction"):
                        self.assertTrue(math.isfinite(metrics["fipo_" + key]))
                for key in ("future_kl", "influence_weight"):
                    mean = sum(m[f"fipo_{key}_mean"] for m in steps) / len(steps)
                    self.assertEqual(out.eval_report["mean_fipo_" + key], mean)
                bundle = self.tmpdir() / "fipo.grad.tar.gz"
                bundle_directory(out.artifact_dir, bundle,
                                 manifest={**out.manifest, "provenance": {"source": "run", "run_id": "run_test"}},
                                 eval_report=out.eval_report)
                manifest, _ = read_artifact_bundle(bundle)
                self.assertEqual(manifest["fipo"], cfg.to_dict())

            for option, coef, cls in (({}, 0.04, GRPOKL), ({"fipo": None}, 0., PPO), ({"fipo": False}, 0., PPO)):
                params = {**BASE_CONFIG["recipe_params"], "kl_coef": coef, "max_steps": 1, **option}
                recorder = Recorder(self.tmpdir())
                out = run_recipe("grpo", {**BASE_CONFIG, "recipe_params": params}, GSM8K_RECORDS,
                                 self.tmpdir(), recorder=recorder)
                self.assertIs(seen[-1], cls)
                for mapping in (recorder.metrics[0], out.manifest, out.eval_report):
                    self.assertFalse(any("fipo" in key for key in mapping))
