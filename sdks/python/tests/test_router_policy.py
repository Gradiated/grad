"""Unit tests for zero-dependency grad.RouterPolicy."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import grad
from grad import RouterPolicy


def _utility_config(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "format": "router_bundle",
        "format_version": 2,
        "candidates": ["ultra_cheap", "near_strong", "strong"],
        "route_order": ["ultra_cheap", "near_strong"],
        "fallback_model": "strong",
        "policy": "utility",
        "lambda": 15.0,
        "threshold": None,
        "temperature": 1.0,
        "temperatures": {"ultra_cheap": 2.0, "near_strong": 0.5, "strong": 1.0},
        "pricing": {"ultra_cheap": 0.001, "near_strong": 0.019, "strong": 0.020},
        "max_quality_drop": 0.02,
        "calibrated": True,
    }
    cfg.update(overrides)
    return cfg


class RouterPolicyTests(unittest.TestCase):
    def test_exported_and_zero_ml_dependencies(self) -> None:
        self.assertIs(grad.RouterPolicy, RouterPolicy)
        for mod in ("torch", "transformers", "peft", "safetensors"):
            self.assertNotIn(mod, sys.modules)

    def test_from_config_dict_file_and_directory(self) -> None:
        cfg = _utility_config()
        from_dict = RouterPolicy.from_config(cfg)
        self.assertEqual(from_dict.policy, "utility")
        self.assertEqual(from_dict.lambda_, 15.0)
        self.assertEqual(from_dict.candidates, ("ultra_cheap", "near_strong", "strong"))
        self.assertEqual(from_dict.route_order, ("ultra_cheap", "near_strong"))
        self.assertEqual(from_dict.fallback_model, "strong")
        self.assertTrue(from_dict.calibrated)

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp)
            cfg_path = bundle_dir / "router_config.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            from_file = RouterPolicy.from_config(cfg_path)
            from_dir = RouterPolicy.from_config(str(bundle_dir))
            self.assertEqual(from_file.lambda_, 15.0)
            self.assertEqual(from_dir.temperatures, from_dict.temperatures)

    def test_legacy_config_without_new_keys_defaults_to_threshold(self) -> None:
        legacy = {
            "format": "router_bundle",
            "format_version": 1,
            "candidates": ["cheap", "strong"],
            "fallback_model": "strong",
            "pricing": {"cheap": 0.001, "strong": 0.010},
            "threshold": 0.75,
            "temperature": 2.0,
            "calibrated": True,
        }
        policy = RouterPolicy.from_config(legacy)
        self.assertEqual(policy.policy, "threshold")
        self.assertIsNone(policy.lambda_)
        self.assertEqual(policy.threshold, 0.75)
        self.assertEqual(policy.route_order, ("cheap",))
        self.assertEqual(policy.temperatures, {"cheap": 2.0, "strong": 2.0})

        probs = policy.probabilities([2.0, -2.0])
        self.assertAlmostEqual(probs["cheap"], 1.0 / (1.0 + math.exp(-1.0)))
        self.assertAlmostEqual(probs["strong"], 1.0 / (1.0 + math.exp(1.0)))
        self.assertEqual(policy.route({"cheap": 0.75, "strong": 0.99}), "cheap")
        self.assertEqual(policy.route({"cheap": 0.74, "strong": 0.99}), "strong")

        # Uncalibrated / threshold=None never offloads.
        uncal = RouterPolicy.from_config({**legacy, "threshold": None, "calibrated": False})
        self.assertEqual(uncal.route({"cheap": 1.0, "strong": 0.0}), "strong")

    def test_probabilities_sequence_and_mapping_per_candidate_temperatures(self) -> None:
        policy = RouterPolicy.from_config(_utility_config())
        p_seq = policy.probabilities([2.0, 1.0, -1.0])
        p_map = policy.probabilities({"ultra_cheap": 2.0, "near_strong": 1.0, "strong": -1.0})
        self.assertEqual(p_seq, p_map)
        self.assertAlmostEqual(p_seq["ultra_cheap"], 1.0 / (1.0 + math.exp(-1.0)))
        self.assertAlmostEqual(p_seq["near_strong"], 1.0 / (1.0 + math.exp(-2.0)))
        self.assertAlmostEqual(p_seq["strong"], math.exp(-1.0) / (1.0 + math.exp(-1.0)))

        with self.assertRaises(ValueError):
            policy.probabilities([1.0, 2.0])
        with self.assertRaises(KeyError):
            policy.probabilities({"ultra_cheap": 1.0})

    def test_utility_routing_tie_breaking_and_overrides(self) -> None:
        policy = RouterPolicy.from_config(_utility_config(**{"lambda": None}))
        # lambda=None means never offload.
        self.assertEqual(policy.route({"ultra_cheap": 0.99, "near_strong": 0.99, "strong": 0.1}), "strong")

        # Live lambda override.
        self.assertEqual(
            policy.route({"ultra_cheap": 0.85, "near_strong": 0.88, "strong": 0.95}, lambda_=15.0),
            "ultra_cheap",
        )
        # Live costs override changes decision (make ultra_cheap very expensive).
        self.assertEqual(
            policy.route(
                {"ultra_cheap": 0.85, "near_strong": 0.88, "strong": 0.95},
                lambda_=15.0,
                costs={"ultra_cheap": 0.100, "near_strong": 0.019, "strong": 0.020},
            ),
            "strong",
        )
        # Live threshold override on utility policy.
        self.assertEqual(
            policy.route({"ultra_cheap": 0.85, "near_strong": 0.88, "strong": 0.95}, threshold=0.86),
            "near_strong",
        )

        # Deterministic tie-breaking: cheaper cost -> fallback -> route_order.
        tie_policy = RouterPolicy.from_config(
            {
                "candidates": ["a", "b", "fb"],
                "route_order": ["a", "b"],
                "fallback_model": "fb",
                "policy": "utility",
                "lambda": 0.0,
                "pricing": {"a": 1.0, "b": 1.0, "fb": 1.0},
            }
        )
        self.assertEqual(tie_policy.route({"a": 0.8, "b": 0.8, "fb": 0.8}), "fb")
        self.assertEqual(tie_policy.route({"a": 0.8, "b": 0.8, "fb": 0.2}), "a")
        self.assertEqual(
            tie_policy.route({"a": 0.8, "b": 0.8, "fb": 0.8}, costs={"a": 2.0, "b": 1.0, "fb": 2.0}),
            "b",
        )

        # Utility config without pricing returns fallback safely.
        no_price = RouterPolicy.from_config(_utility_config(pricing=None))
        self.assertEqual(no_price.route({"ultra_cheap": 0.99, "near_strong": 0.99, "strong": 0.1}), "strong")

    def test_multi_tier_evaluate_sweep_and_choose_lambda(self) -> None:
        policy = RouterPolicy.from_config(_utility_config())
        rows = (
            [
                (
                    {"ultra_cheap": 0.85, "near_strong": 0.88, "strong": 0.95},
                    {"ultra_cheap": 1.0, "near_strong": 1.0, "strong": 1.0},
                )
            ]
            * 60
            + [
                {
                    "probs": {"ultra_cheap": 0.20, "near_strong": 0.86, "strong": 0.99},
                    "scores": {"ultra_cheap": 0.0, "near_strong": 0.0, "strong": 1.0},
                }
            ]
            * 40
        )

        lam = policy.choose_lambda(rows, max_quality_drop=0.02)
        self.assertIsNotNone(lam)
        res = policy.evaluate(rows, lambda_=lam)
        self.assertAlmostEqual(res["quality"], 1.0)
        self.assertAlmostEqual(res["routed_quality"], 1.0)
        self.assertAlmostEqual(res["fallback_quality"], 1.0)
        self.assertAlmostEqual(res["quality_drop"], 0.0)
        self.assertAlmostEqual(res["offload_rate"], 0.60)
        self.assertAlmostEqual(res["cost_savings_pct"], 0.60 * (1.0 - 0.001 / 0.020))
        self.assertAlmostEqual(res["routed_shares"]["ultra_cheap"], 0.60)
        self.assertAlmostEqual(res["routed_shares"]["strong"], 0.40)

        frontier = policy.sweep(rows)
        self.assertGreaterEqual(len(frontier), 2)
        for a, b in zip(frontier, frontier[1:]):
            self.assertLess(a["quality_drop"], b["quality_drop"])
            self.assertLess(a["cost_savings_pct"], b["cost_savings_pct"])

        filtered = policy.sweep(rows, max_quality_drop=0.02)
        self.assertTrue(all(pt["quality_drop"] <= 0.02 + 1e-12 for pt in filtered))
        self.assertEqual(len(policy.sweep(rows, max_points=1)), 1)
        self.assertEqual(policy.sweep([]), [])

        # Empty evaluate returns None metrics and 0.0 shares.
        empty = policy.evaluate([])
        self.assertIsNone(empty["quality"])
        self.assertEqual(empty["routed_shares"], {"ultra_cheap": 0.0, "near_strong": 0.0, "strong": 0.0})

        # Never offload when even lambda=0 violates max_quality_drop.
        bad = [
            (
                {"ultra_cheap": 0.99, "near_strong": 0.1, "strong": 0.2},
                {"ultra_cheap": 0.0, "near_strong": 0.0, "strong": 1.0},
            )
        ] * 10
        self.assertIsNone(policy.choose_lambda(bad, max_quality_drop=0.02))
        self.assertIsNone(policy.choose_lambda([], max_quality_drop=0.02))
        self.assertIsNone(
            policy.choose_lambda(
                rows,
                max_quality_drop=0.02,
                costs={"ultra_cheap": 0.0, "near_strong": 0.0, "strong": 0.0},
            )
        )

    def test_threshold_policy_sweep_and_evaluate(self) -> None:
        th_policy = RouterPolicy.from_config(
            {
                "candidates": ["cheap", "strong"],
                "route_order": ["cheap"],
                "fallback_model": "strong",
                "policy": "threshold",
                "threshold": 0.7,
                "pricing": None,
            }
        )
        rows = [
            ({"cheap": 0.9, "strong": 0.9}, {"cheap": 1.0, "strong": 1.0}),
            ({"cheap": 0.5, "strong": 0.9}, {"cheap": 0.0, "strong": 1.0}),
        ]
        ev = th_policy.evaluate(rows)
        self.assertAlmostEqual(ev["offload_rate"], 0.5)
        self.assertAlmostEqual(ev["quality_drop"], 0.0)
        self.assertIsNone(ev["cost_savings_pct"])

        sw = th_policy.sweep(rows)
        self.assertGreaterEqual(len(sw), 2)
        self.assertEqual(sw[0]["policy"], "threshold")
        self.assertIsNone(sw[0]["lambda"])

        # Sweep with costs override computes cost_savings_pct.
        sw_priced = th_policy.sweep(rows, costs={"cheap": 1.0, "strong": 10.0})
        self.assertIsNotNone(sw_priced[-1]["cost_savings_pct"])

    def test_validation_errors(self) -> None:
        policy = RouterPolicy.from_config(_utility_config())
        with self.assertRaises(ValueError):
            policy.route({"ultra_cheap": 0.5, "near_strong": 0.5, "strong": 0.5}, lambda_=1.0, threshold=0.5)
        with self.assertRaises(ValueError):
            policy.route({"ultra_cheap": 0.5, "near_strong": 0.5, "strong": 0.5}, lambda_=-1.0)
        for bad_prob in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                policy.route({"ultra_cheap": bad_prob, "near_strong": 0.5, "strong": 0.9}, lambda_=5.0)
        with self.assertRaises(ValueError):
            policy.route({"ultra_cheap": 0.5, "near_strong": 0.5, "strong": 0.9}, threshold=float("nan"))

        # Non-iterable APIObject subclasses raise TypeError instead of KeyError(0).
        from grad._models import Run

        run_obj = Run.from_api({"id": "run_1", "name": "x", "status": "queued"})
        with self.assertRaises(TypeError):
            list(run_obj)  # type: ignore[call-overload]
        with self.assertRaises(ValueError):
            policy.route({"ultra_cheap": 0.5, "near_strong": 0.5, "strong": 0.5}, costs={"ultra_cheap": 1.0})
        with self.assertRaises(ValueError):
            policy.evaluate([{"probs": "bad", "scores": {}}])
        with self.assertRaises(TypeError):
            RouterPolicy.from_config(123)  # type: ignore[arg-type]
        for bad_cfg in (
            {"candidates": [], "fallback_model": "a"},
            {"candidates": ["a", "b"], "fallback_model": "c"},
            {"candidates": ["a", "b"], "fallback_model": "b", "policy": "bogus"},
            {"candidates": ["a", "b"], "fallback_model": "b", "temperature": 0.0},
            {"candidates": ["a", "b"], "fallback_model": "b", "temperature": True},
            {"candidates": ["a", "b"], "fallback_model": "b", "threshold": float("nan")},
            {"candidates": ["a", "b"], "fallback_model": "b", "pricing": {"a": -1.0, "b": 1.0}},
            {"candidates": ["a", "b"], "fallback_model": "b", "pricing": "bad"},
            {"candidates": ["a", "b"], "fallback_model": "b", "temperatures": "bad"},
            {"candidates": ["a", "b"], "fallback_model": "b", "route_order": "bad"},
            {"candidates": ["a", "b"], "fallback_model": ""},
        ):
            with self.subTest(bad_cfg), self.assertRaises(ValueError):
                RouterPolicy.from_config(bad_cfg)

        no_cost_policy = RouterPolicy.from_config(
            {"candidates": ["a", "b"], "fallback_model": "b", "policy": "utility", "pricing": None}
        )
        with self.assertRaises(ValueError):
            no_cost_policy.choose_lambda([({"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 1.0})], max_quality_drop=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "router_config.json"
            bad_json.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                RouterPolicy.from_config(bad_json)

    def test_explicit_none_lambda_or_threshold_means_never_offload(self) -> None:
        policy = RouterPolicy.from_config(
            {
                "candidates": ["cheap", "strong"],
                "fallback_model": "strong",
                "route_order": ["cheap"],
                "pricing": {"cheap": 0.001, "strong": 0.02},
                "policy": "utility",
                "lambda": 50.0,
            }
        )
        rows = [
            ({"cheap": 0.99, "strong": 0.95}, {"cheap": 1.0, "strong": 1.0}),
            ({"cheap": 0.90, "strong": 0.95}, {"cheap": 0.0, "strong": 1.0}),
        ]
        # Default (omitted) uses configured lambda=50.0 and offloads to cheap
        self.assertEqual(policy.route(rows[0][0]), "cheap")
        self.assertGreater(policy.evaluate(rows)["offload_rate"], 0.0)

        # Explicit lambda_=None (e.g. returned by choose_lambda when unsafe) must NEVER offload
        self.assertEqual(policy.route(rows[0][0], lambda_=None), "strong")
        ev_lam_none = policy.evaluate(rows, lambda_=None)
        self.assertEqual(ev_lam_none["offload_rate"], 0.0)
        self.assertEqual(ev_lam_none["routed_shares"], {"cheap": 0.0, "strong": 1.0})

        # Explicit threshold=None must also NEVER offload
        self.assertEqual(policy.route(rows[0][0], threshold=None), "strong")
        ev_th_none = policy.evaluate(rows, threshold=None)
        self.assertEqual(ev_th_none["offload_rate"], 0.0)

    def test_eval_report_and_trainer_usage_fields(self) -> None:
        from grad._models import EvalReport
        from grad.trainers import Trainer

        report = EvalReport.from_api(
            {
                "metric_name": "eval_loss",
                "selected_step": 12,
                "eval_loss": 0.31,
                "selection_eval_loss": 0.35,
                "heldout_eval_loss": 0.31,
                "eval_examples": 40,
                "selection_examples": 35,
                "routes_any_traffic": True,
                "candidates": ["a", "b"],
                "fallback_model": "b",
                "fallback_quality": 0.9,
                "pareto_summary": {
                    "policy": "utility",
                    "lambda": 12.5,
                    "target_max_drop": 0.02,
                    "routed_quality": 0.91,
                    "quality_drop": -0.01,
                    "offload_rate": 0.7,
                    "cost_savings_pct": 0.62,
                    "ece": 0.05,
                    "temperature": 1.1,
                },
                "candidate_breakdown": {"a": {"routed_share": 0.7}, "b": {"routed_share": 0.3}},
                "baselines": {"fallback": {"quality": 0.9}, "oracle": {"quality": 0.95}},
                "pareto_curve": [{"lambda": 12.5, "cost_savings_pct": 0.62, "quality_drop": -0.01}],
                "truncation_stats": {"truncated_prompts": 0, "total_prompts": 100},
            }
        )
        self.assertIsNotNone(report.pareto_summary)
        self.assertEqual(report.pareto_summary.policy, "utility")
        self.assertAlmostEqual(report.pareto_summary.lambda_, 12.5)
        self.assertEqual(report.eval_examples, 40)
        self.assertEqual(report.selection_examples, 35)
        self.assertTrue(report.routes_any_traffic)
        self.assertAlmostEqual(report.selection_eval_loss, 0.35)
        self.assertAlmostEqual(report.heldout_eval_loss, 0.31)
        self.assertAlmostEqual(report.candidate_breakdown["a"]["routed_share"], 0.7)
        self.assertAlmostEqual(report.baselines.oracle.quality, 0.95)
        self.assertEqual(len(report.pareto_curve), 1)
        self.assertAlmostEqual(report.pareto_curve[0].lambda_, 12.5) if hasattr(report.pareto_curve[0], "lambda_") else self.assertAlmostEqual(report.pareto_curve[0]["lambda"], 12.5)
        self.assertEqual(report.truncation_stats.truncated_prompts, 0)

        trainer = Trainer.from_api(
            {
                "id": "trn_1",
                "model": "qwen/qwen3-4b",
                "usage": {"tokens": 123456, "cost_usd": 0.42},
            }
        )
        self.assertAlmostEqual(trainer.cost_usd, 0.42)
        self.assertEqual(trainer.tokens_processed, 123456)
        empty_trainer = Trainer.from_api({"id": "trn_2", "model": "qwen/qwen3-4b"})
        self.assertEqual(empty_trainer.cost_usd, 0.0)
        self.assertEqual(empty_trainer.tokens_processed, 0)


_FIXTURES = Path(__file__).resolve().parents[3] / "spec" / "fixtures" / "router_policy.json"


class SharedPolicyFixtureTests(unittest.TestCase):
    """spec/fixtures/router_policy.json: the cases every router policy copy must agree on."""

    def test_decide_matches_the_shared_fixtures(self) -> None:
        for case in json.loads(_FIXTURES.read_text(encoding="utf-8"))["cases"]:
            with self.subTest(case["name"]):
                got = RouterPolicy.from_config(case["config"]).decide(case["logits"], allowed=case.get("allowed"))
                want = case["expected"]
                self.assertEqual(got["choice"], want["choice"])
                self.assertEqual(list(got["probabilities"]), list(want["probabilities"]))
                for model, prob in want["probabilities"].items():
                    self.assertAlmostEqual(got["probabilities"][model], prob, delta=1e-12)
                self.assertAlmostEqual(got["confidence"], want["confidence"], delta=1e-12)

    def test_decide_rejects_unknown_empty_and_repeated_candidates(self) -> None:
        policy = RouterPolicy.from_config(_utility_config())
        with self.assertRaisesRegex(ValueError, "Unknown candidates \\['gpt-x'\\]"):
            policy.decide([0.0, 0.0, 0.0], allowed=["gpt-x"])
        with self.assertRaisesRegex(ValueError, "at least one"):
            policy.decide([0.0, 0.0, 0.0], allowed=[])
        with self.assertRaisesRegex(ValueError, "repeat"):
            policy.decide([0.0, 0.0, 0.0], allowed=["strong", "strong"])


if __name__ == "__main__":
    unittest.main()
