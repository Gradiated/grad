"""Router recipe on a tiny real Qwen3 backbone, plus its routing math (torch)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from helpers import QWEN_ID, Recorder, TorchCase, run_recipe

from grad_trainer.errors import RecipeConfigError, RecipeDataError


def observations(n: int = 60) -> list[dict]:
    """One record per (prompt, model) response; the cheap model fails 'hard' prompts."""
    out = []
    for i in range(n):
        hard = i % 2 == 0
        prompt = [{"role": "user", "content": ("hard SQL join query " if hard else "say hello ") + str(i)}]
        out.append({"messages": prompt + [{"role": "assistant", "content": "x"}], "metadata": {"model": "cheap/m"}, "scores": {"ok": 0.0 if hard else 1.0}, "metrics": {"cost_usd": 0.001}})
        out.append({"messages": prompt + [{"role": "assistant", "content": "y"}], "metadata": {"model": "strong/m"}, "scores": {"ok": 1.0}, "metrics": {"cost_usd": 0.01}})
    return out


CONFIG = {
    "model": QWEN_ID,
    "batch_size": 8,
    "epochs": 4,
    "lr": 1e-2,
    "warmup": 0.0,
    "split": {"eval_fraction": 0.4, "seed": 5},
    "recipe_params": {"max_quality_drop": 0.05, "rubric": "ok"},
}


class RoutingMathTests(TorchCase):
    def test_quality_resolution_warning_uses_complete_binary_prompts(self) -> None:
        from grad_trainer.recipes.router import quality_resolution_warning

        candidates = ["cheap", "strong"]
        row = ({"cheap": 0.7, "strong": 0.9}, {"cheap": 0.0, "strong": 1.0})
        for fold, n, points in (("Selection", 16, "6.25"), ("Report", 6, "16.7")):
            with self.subTest(fold=fold):
                # Incomplete prompts do not affect the denominator or the binary-score check.
                rows = [row] * n + [({}, {"cheap": 0.5})] * 50
                warning = quality_resolution_warning(fold, rows, candidates, 0.02)
                self.assertIn(f"{fold} fold has {n} fully scored prompts with binary scores", warning)
                self.assertIn(f"one net extra failure changes quality by 1/{n} (about {points} percentage points)", warning)
                self.assertIn("max_quality_drop=0.02 (2 percentage points)", warning)
                self.assertIn("Add more fully scored prompts", warning)

    def test_quality_resolution_warning_preserves_exact_increment(self) -> None:
        from grad_trainer.recipes.router import quality_resolution_warning

        candidates = ["cheap", "strong"]
        rows = [({}, {"cheap": 0.0, "strong": 1.0})] * 12
        warning = quality_resolution_warning("Selection", rows, candidates, 0.08332)
        self.assertIn("one net extra failure changes quality by 1/12 (about 8.33 percentage points)", warning)
        self.assertIn("max_quality_drop=0.08332 (8.332 percentage points)", warning)
        self.assertIsNone(quality_resolution_warning("Selection", rows, candidates, 0.08334))

    def test_quality_resolution_warning_boundaries(self) -> None:
        from grad_trainer.recipes.router import quality_resolution_warning

        candidates = ["cheap", "strong"]
        row = ({"cheap": 0.7}, {"cheap": 0.0, "strong": 1.0})
        for n, tolerance, warns in ((49, 0.02, True), (50, 0.02, False), (51, 0.02, False), (6, 0.0, False), (0, 0.02, False)):
            with self.subTest(n=n, tolerance=tolerance):
                self.assertEqual(quality_resolution_warning("Report", [row] * n, candidates, tolerance) is not None, warns)
        self.assertIsNone(quality_resolution_warning("Selection", [row] * 50, candidates, 0.02 - 1e-13))
        self.assertIsNone(quality_resolution_warning("Selection", [({}, {"cheap": 1.0})], candidates, 0.02))

    def test_quality_resolution_warning_skips_fractional_observed_scores(self) -> None:
        from grad_trainer.recipes.router import collect_groups, quality_resolution_warning

        candidates = ["cheap", "strong"]
        for scores in ({"cheap": 0.5, "strong": 1.0}, {"cheap": 0.0, "strong": 0.5}):
            with self.subTest(scores=scores):
                self.assertIsNone(quality_resolution_warning("Report", [({}, scores)], candidates, 0.02))
        # Binary responses can become fractional when repeated generations are averaged per prompt.
        groups, candidates, _ = collect_groups(
            [{"prompt": "p", "scores": {"cheap": 0.0, "strong": 1.0}}, {"prompt": "p", "scores": {"cheap": 1.0, "strong": 1.0}}],
            candidates,
            None,
        )
        self.assertEqual(groups[0]["scores"]["cheap"], 0.5)
        self.assertIsNone(quality_resolution_warning("Report", [({}, g["scores"]) for g in groups], candidates, 0.02))

    def test_policy_and_threshold_selection(self) -> None:
        from grad_trainer.recipes.router import NEVER, choose_threshold, evaluate_policy, route

        rows = [
            ({"cheap": 0.9}, {"cheap": 1.0, "strong": 1.0}),
            ({"cheap": 0.6}, {"cheap": 0.0, "strong": 1.0}),
            ({"cheap": 0.2}, {"cheap": 0.0, "strong": 1.0}),
        ]
        costs = {"cheap": 1.0, "strong": 10.0}
        self.assertEqual(route({"cheap": 0.9}, ["cheap"], "strong", 0.5), "cheap")
        self.assertEqual(route({"cheap": 0.4}, ["cheap"], "strong", 0.5), "strong")
        result = evaluate_policy(rows, ["cheap"], "strong", 0.5, costs)
        self.assertAlmostEqual(result["quality_drop"], 1 / 3)
        self.assertAlmostEqual(result["offload_rate"], 2 / 3)
        self.assertAlmostEqual(result["cost_savings_pct"], 1 - (1 + 1 + 10) / 3 / 10)
        self.assertEqual(choose_threshold(rows, ["cheap"], "strong", 0.0, costs), 0.9)
        self.assertEqual(choose_threshold(rows, ["cheap"], "strong", 0.5, costs), 0.6)
        self.assertEqual(choose_threshold(rows, ["cheap"], "strong", 0.0, None), 0.9)
        # Infeasible: offloading anything breaks the target, so never offload.
        bad = [({"cheap": 0.99}, {"cheap": 0.0, "strong": 1.0})] * 10
        self.assertEqual(choose_threshold(bad, ["cheap"], "strong", 0.01, costs), NEVER)
        self.assertEqual(choose_threshold([], ["cheap"], "strong", 0.01, costs), NEVER)
        self.assertEqual(evaluate_policy(bad, ["cheap"], "strong", NEVER, costs)["quality_drop"], 0.0)

    def test_groups_join_observations(self) -> None:
        from grad_trainer.recipes.router import collect_groups

        groups, candidates, unscored = collect_groups(observations(4) + [{"messages": [{"role": "user", "content": "z"}]}], None, "ok")
        self.assertEqual(candidates, ["cheap/m", "strong/m"])
        self.assertEqual((len(groups), unscored), (4, 1))
        self.assertEqual(groups[0]["scores"], {"cheap/m": 0.0, "strong/m": 1.0})
        self.assertEqual(groups[0]["costs"], {"cheap/m": 0.001, "strong/m": 0.01})
        direct, cands, _ = collect_groups([{"prompt": "p", "scores": {"A/x": 0.5, "B/y": 1.0}}], ["a/x", "b/y"], None)
        self.assertEqual(direct[0]["scores"], {"a/x": 0.5, "b/y": 1.0})
        # Names keep their case (provider IDs can be case-sensitive); case variants are one model,
        # spelled as in models= or, without it, as first seen.
        given, cands, _ = collect_groups([{"prompt": "p", "scores": {"openai/gpt-5.5": 0.5, "Cheap/X": 1.0}}], ["OpenAI/GPT-5.5", "Cheap/X"], None)
        self.assertEqual((given[0]["scores"], cands), ({"OpenAI/GPT-5.5": 0.5, "Cheap/X": 1.0}, ["OpenAI/GPT-5.5", "Cheap/X"]))
        seen, cands, _ = collect_groups(
            [{"prompt": "p", "scores": {"OpenAI/GPT-5.5": 1.0, "cheap/x": 0.0}}, {"prompt": "q", "scores": {"openai/gpt-5.5": 0.0, "cheap/x": 1.0}}],
            None,
            None,
        )
        self.assertEqual(cands, ["OpenAI/GPT-5.5", "cheap/x"])
        self.assertEqual(seen[1]["scores"], {"OpenAI/GPT-5.5": 0.0, "cheap/x": 1.0})
        with self.assertRaisesRegex(RecipeConfigError, "rubric"):
            collect_groups([{"prompt": "p", "metadata": {"model": "m"}, "scores": {"a": 1, "b": 0}}], None, None)
        with self.assertRaisesRegex(RecipeDataError, r"\[0, 1\]; pass score_range"):
            collect_groups([{"prompt": "p", "scores": {"a/x": 3.0}}], None, None)
        # Booleans are 1 / 0; score_range rescales 1-5 ratings to [0, 1].
        flags, _, _ = collect_groups([{"prompt": "p", "scores": {"a/x": True, "b/y": False}}], None, None)
        self.assertEqual(flags[0]["scores"], {"a/x": 1.0, "b/y": 0.0})
        stars, _, _ = collect_groups([{"prompt": "p", "scores": {"a/x": 1, "b/y": 4}}], None, None, scale=(1.0, 5.0))
        self.assertEqual(stars[0]["scores"], {"a/x": 0.0, "b/y": 0.75})
        with self.assertRaisesRegex(RecipeDataError, r"\[1, 5\] \(score_range"):
            collect_groups([{"prompt": "p", "scores": {"a/x": 0}}], None, None, scale=(1.0, 5.0))
        # A boolean is not a rating on a score_range (the API would store True as 1, the scale's minimum).
        with self.assertRaisesRegex(RecipeDataError, "booleans are not ratings"):
            collect_groups([{"prompt": "p", "scores": {"a/x": True, "b/y": 3}}], None, None, scale=(1.0, 5.0))

        # Shared session_id within a prompt group is preserved; conflicting per-row session_ids yield None.
        shared_rows = [
            {"prompt": "p1", "group_id": "g1", "session_id": "conv-1", "metadata": {"model": "a"}, "scores": {"ok": 1.0}},
            {"prompt": "p1", "group_id": "g1", "session_id": "conv-1", "metadata": {"model": "b"}, "scores": {"ok": 0.0}},
            {"prompt": "p2", "group_id": "g2", "session_id": "r1", "metadata": {"model": "a"}, "scores": {"ok": 1.0}},
            {"prompt": "p2", "group_id": "g2", "session_id": "r2", "metadata": {"model": "b"}, "scores": {"ok": 0.0}},
        ]
        sess_groups, _, _ = collect_groups(shared_rows, None, "ok")
        by_key = {g["key"]: g["session_id"] for g in sess_groups}
        self.assertEqual(by_key, {"g1": "conv-1", "g2": None})

    def test_utility_multi_tier_pool_beats_single_threshold(self) -> None:
        """20x cheaper model + 1.05x cheaper model + fallback: utility routing offloads substantially."""
        from grad_trainer.recipes.router import (
            choose_lambda,
            choose_threshold,
            evaluate_policy,
            evaluate_utility_policy,
        )

        costs = {"ultra_cheap": 0.001, "near_strong": 0.019, "strong": 0.020}
        order = ["ultra_cheap", "near_strong"]
        fallback = "strong"
        max_drop = 0.02

        # 60 easy prompts where ultra_cheap succeeds (prob=0.85, score=1.0), strong=0.95 (score=1.0).
        # 40 medium prompts where ultra_cheap fails (prob=0.20, score=0.0), near_strong has a higher prob (0.86)
        # than ultra_cheap's easy prob (0.85) yet fails (score=0.0), while strong succeeds (prob=0.99, score=1.0).
        rows = (
            [
                (
                    {"ultra_cheap": 0.85, "near_strong": 0.88, "strong": 0.95},
                    {"ultra_cheap": 1.0, "near_strong": 1.0, "strong": 1.0},
                )
            ]
            * 60
            + [
                (
                    {"ultra_cheap": 0.20, "near_strong": 0.86, "strong": 0.99},
                    {"ultra_cheap": 0.0, "near_strong": 0.0, "strong": 1.0},
                )
            ]
            * 40
        )

        # Single global threshold must sit above 0.86 to keep near_strong from failing on medium prompts,
        # which also blocks ultra_cheap (0.85) on easy prompts -> 0% savings.
        legacy_th = choose_threshold(rows, order, fallback, max_drop, costs)
        legacy_res = evaluate_policy(rows, order, fallback, legacy_th, costs)

        lam = choose_lambda(rows, order, fallback, max_drop, costs)
        self.assertIsNotNone(lam)
        util_res = evaluate_utility_policy(rows, order, fallback, costs, lam)

        self.assertLessEqual(util_res["quality_drop"], max_drop + 1e-12)
        self.assertAlmostEqual(util_res["routed_shares"]["ultra_cheap"], 0.60)
        self.assertAlmostEqual(util_res["routed_shares"]["strong"], 0.40)
        self.assertAlmostEqual(util_res["cost_savings_pct"], 0.60 * (1.0 - 0.001 / 0.020))
        self.assertGreater(util_res["cost_savings_pct"], legacy_res["cost_savings_pct"] + 0.50)

    def test_utility_never_offload_and_tie_breakers(self) -> None:
        from grad_trainer.recipes.router import (
            choose_lambda,
            evaluate_utility_policy,
            route_utility,
            utility_sweep,
        )

        costs = {"cheap": 0.001, "mid": 0.001, "strong": 0.010}
        # Even at lambda = 0 (pure max predicted quality), cheap has higher predicted prob than strong
        # but fails in reality -> must pick explicit never_offload (lambda = None).
        bad_rows = [
            ({"cheap": 0.95, "mid": 0.1, "strong": 0.5}, {"cheap": 0.0, "mid": 0.0, "strong": 1.0})
        ] * 10
        self.assertIsNone(choose_lambda(bad_rows, ["cheap", "mid"], "strong", 0.02, costs))
        self.assertEqual(evaluate_utility_policy(bad_rows, ["cheap", "mid"], "strong", costs, None)["quality_drop"], 0.0)
        self.assertEqual(route_utility({"cheap": 0.95, "mid": 0.9, "strong": 0.1}, ["cheap", "mid"], "strong", costs, None), "strong")

        # Empty rows or zero fallback cost -> never offload.
        self.assertIsNone(choose_lambda([], ["cheap"], "strong", 0.02, {"cheap": 0.001, "strong": 0.01}))
        self.assertIsNone(choose_lambda(bad_rows, ["cheap", "mid"], "strong", 0.02, {"cheap": 0.0, "mid": 0.0, "strong": 0.0}))

        # Deterministic tie-breaking:
        # 1) Equal utility, different cost -> cheaper wins.
        self.assertEqual(
            route_utility({"a": 0.8, "b": 0.8}, ["a"], "b", {"a": 1.0, "b": 5.0}, 0.0),
            "a",
        )
        # 2) Equal utility and equal cost -> fallback wins over route_order.
        self.assertEqual(
            route_utility({"a": 0.8, "fb": 0.8}, ["a"], "fb", {"a": 1.0, "fb": 1.0}, 2.0),
            "fb",
        )
        # 3) Equal utility, equal cost, neither is fallback -> earlier in route_order wins.
        self.assertEqual(
            route_utility({"a": 0.8, "b": 0.8, "fb": 0.1}, ["a", "b"], "fb", {"a": 1.0, "b": 1.0, "fb": 5.0}, 0.0),
            "a",
        )
        # 4) Tie in savings during choose_lambda -> smaller quality_drop, then smaller lambda.
        tie_rows = [
            ({"cheap": 0.8, "strong": 0.9}, {"cheap": 1.0, "strong": 1.0}),
            ({"cheap": 0.4, "strong": 0.9}, {"cheap": 0.0, "strong": 1.0}),
        ]
        lam_tie = choose_lambda(tie_rows, ["cheap"], "strong", 0.0, {"cheap": 1.0, "strong": 10.0})
        self.assertIsNotNone(lam_tie)
        # Breakpoints are (0.9-0.8)/9 = 0.0111 and (0.9-0.4)/9 = 0.0556; midpoint is ~0.0333.
        self.assertGreater(lam_tie, 0.011)
        self.assertLess(lam_tie, 0.056)
        # Utility sweep on empty rows returns [].
        self.assertEqual(utility_sweep([], ["cheap"], "strong", {"cheap": 1.0, "strong": 10.0}), [])

        # Envelope popping case: mid model strictly dominated at the intersection point.
        dom_rows = [
            (
                {"a": 0.9, "b": 0.5, "c": 0.6},
                {"a": 1.0, "b": 0.5, "c": 1.0},
            )
        ]
        pts = utility_sweep(dom_rows, ["c", "b"], "a", {"a": 10.0, "b": 5.0, "c": 1.0})
        # Verify incremental sweep matches direct route_utility at every evaluated lambda.
        for pt in pts:
            direct = evaluate_utility_policy(dom_rows, ["c", "b"], "a", {"a": 10.0, "b": 5.0, "c": 1.0}, pt["lambda"])
            self.assertAlmostEqual(pt["quality_drop"], direct["quality_drop"])
            self.assertAlmostEqual(pt["offload_rate"], direct["offload_rate"])

    def test_per_candidate_temperature_calibration_and_helpers(self) -> None:
        from grad_trainer.recipes.router import (
            compute_truncation_stats,
            evaluate_oracle,
            fit_candidate_temperatures,
            pareto_frontier,
        )

        # Large-N with distinct logit scales: model A is overconfident (large logits, needs high T),
        # model B is underconfident (tiny logits, needs low T), model C has constant targets (falls back to global T).
        logits = []
        scores = []
        for i in range(40):
            pos = i % 2 == 0
            # A has huge logits +/- 6 with ~0.75/0.25 true rates -> high T
            # B has small logits +/- 0.2 with 1.0/0.0 true rates -> low T
            # C has constant score 1.0 -> falls back to global_t
            logits.append([6.0 if pos else -6.0, 0.2 if pos else -0.2, 1.0])
            scores.append({"a": 0.75 if pos else 0.25, "b": 1.0 if pos else 0.0, "c": 1.0})
        global_t, temps = fit_candidate_temperatures(["a", "b", "c"], logits, scores, min_samples=20)
        self.assertGreater(temps["a"], 1.5)
        self.assertLess(temps["b"], 0.5)
        self.assertEqual(temps["c"], global_t)

        # Small-N fallback: every candidate gets global_t.
        g_small, t_small = fit_candidate_temperatures(["a", "b"], logits[:5], scores[:5], min_samples=20)
        self.assertEqual(t_small, {"a": g_small, "b": g_small})
        self.assertEqual(fit_candidate_temperatures(["a", "b"], [], []), (1.0, {"a": 1.0, "b": 1.0}))

        # Oracle baseline (priced and unpriced).
        rows = [
            ({"cheap": 0.5, "mid": 0.5, "strong": 0.9}, {"cheap": 1.0, "mid": 1.0, "strong": 1.0}),
            ({"cheap": 0.5, "mid": 0.5, "strong": 0.9}, {"cheap": 0.0, "mid": 1.0, "strong": 1.0}),
            ({"cheap": 0.5, "mid": 0.5, "strong": 0.9}, {"cheap": 0.0, "mid": 0.5, "strong": 1.0}),
        ]
        oracle_p = evaluate_oracle(rows, ["cheap", "mid"], "strong", {"cheap": 1.0, "mid": 4.0, "strong": 10.0})
        self.assertAlmostEqual(oracle_p["quality"], 1.0)
        self.assertAlmostEqual(oracle_p["quality_drop"], 0.0)
        self.assertAlmostEqual(oracle_p["offload_rate"], 2 / 3)
        self.assertAlmostEqual(oracle_p["mean_cost_usd"], (1.0 + 4.0 + 10.0) / 3)
        self.assertAlmostEqual(oracle_p["cost_savings_pct"], 0.5)

        oracle_u = evaluate_oracle(rows, ["cheap", "mid"], "strong", None)
        self.assertIsNone(oracle_u["mean_cost_usd"])
        self.assertIsNone(oracle_u["cost_savings_pct"])
        self.assertAlmostEqual(oracle_u["offload_rate"], 2 / 3)

        # Pareto frontier capping and deduplication.
        self.assertEqual(pareto_frontier([], use_cost=True), [])
        synthetic = [
            {
                "policy": "utility",
                "lambda": float(i),
                "threshold": None,
                "routed_quality": 1.0 - i * 0.01,
                "quality_drop": i * 0.01,
                "offload_rate": i / 40.0,
                "cost_savings_pct": i / 40.0,
                "routed_shares": {"cheap": i / 40.0, "strong": 1.0 - i / 40.0},
            }
            for i in range(40)
        ]
        capped = pareto_frontier(synthetic, use_cost=True, max_points=10)
        self.assertEqual(len(capped), 10)
        self.assertEqual(capped[0]["quality_drop"], 0.0)
        self.assertAlmostEqual(capped[-1]["quality_drop"], 0.39)

        # Truncation stats.
        stats = compute_truncation_stats([10, 20, 30, 40, 100], max_seq_len=35)
        self.assertEqual(stats["max_seq_len"], 35)
        self.assertEqual(stats["truncation_side"], "left")
        self.assertEqual(stats["total_prompts"], 5)
        self.assertEqual(stats["truncated_prompts"], 2)
        self.assertAlmostEqual(stats["truncated_pct"], 0.4)
        self.assertAlmostEqual(stats["token_length_p50"], 30.0)
        self.assertEqual(stats["token_length_max"], 100)
        empty_stats = compute_truncation_stats([], max_seq_len=35)
        self.assertIsNone(empty_stats["token_length_p50"])
        self.assertIsNone(empty_stats["token_length_max"])


    def test_route_functions_match_the_shared_policy_fixtures(self) -> None:
        """spec/fixtures/router_policy.json: the recipe's routing agrees with grad.RouterPolicy and Cloud."""
        from grad_trainer.recipes.router import route, route_utility

        fixtures = Path(__file__).resolve().parents[3] / "spec" / "fixtures" / "router_policy.json"
        for case in json.loads(fixtures.read_text(encoding="utf-8"))["cases"]:
            cfg = case["config"]
            if case.get("allowed", cfg["candidates"]) != cfg["candidates"]:
                continue  # Subsets are a serving-time restriction; the recipe always routes the full set.
            with self.subTest(case["name"]):
                temps = cfg.get("temperatures") or {}
                probs = {
                    m: 1.0 / (1.0 + math.exp(-z / temps.get(m, cfg["temperature"])))
                    for m, z in zip(cfg["candidates"], case["logits"])
                }
                order, fallback = cfg["route_order"], cfg["fallback_model"]
                if cfg["policy"] == "utility":
                    got = route_utility(probs, order, fallback, cfg["pricing"], cfg["lambda"])
                else:
                    got = fallback if cfg["threshold"] is None else route(probs, order, fallback, cfg["threshold"])
                self.assertEqual(got, case["expected"]["choice"])
                for model, prob in case["expected"]["probabilities"].items():
                    self.assertAlmostEqual(probs[model], prob, delta=1e-12)


class RouterTrainingTests(TorchCase):
    def test_trains_router_with_documented_report(self) -> None:
        import torch
        from safetensors.torch import load_file

        out = run_recipe("router", CONFIG, observations(), self.tmpdir())
        self.assertEqual((out.status, out.artifact_format), ("completed", "router_bundle"))
        report = out.eval_report
        summary = report["pareto_summary"]
        for key in ("policy", "lambda", "target_max_drop", "routed_quality", "quality_drop", "quality_drop_ci95", "offload_rate", "cost_savings_pct", "ece"):
            self.assertIn(key, summary)
        self.assertEqual(summary["policy"], "utility")
        self.assertEqual(report["fallback_model"], "strong/m")
        self.assertEqual(summary["target_max_drop"], 0.05)
        self.assertGreater(report["eval_examples"], 0)
        self.assertEqual(report["heldout_eval_loss"], report["eval_loss"])
        self.assertIsNotNone(report["selection_eval_loss"])
        lo, hi = summary["quality_drop_ci95"]
        self.assertLessEqual(lo, summary["quality_drop"])
        self.assertGreaterEqual(hi, summary["quality_drop"])
        self.assertTrue(0.0 <= summary["ece"] <= 1.0)
        self.assertAlmostEqual(report["fallback_quality"], 1.0)
        # Small folds (< 30) emit small-sample warnings.
        self.assertTrue(any("Small selection fold" in w for w in report["warnings"]), report["warnings"])
        self.assertTrue(any("Small report fold" in w for w in report["warnings"]), report["warnings"])
        for fold, count in (("Selection", report["selection_examples"]), ("Report", report["eval_examples"])):
            self.assertEqual(
                0 < CONFIG["recipe_params"]["max_quality_drop"] < 1 / count,
                any(w.startswith(f"{fold} fold has {count} fully scored prompts with binary scores") for w in report["warnings"]),
                report["warnings"],
            )
        # A report fold that misses the target says so.
        missed = summary["quality_drop"] > CONFIG["recipe_params"]["max_quality_drop"]
        self.assertEqual(missed, any("more than max_quality_drop" in w for w in report["warnings"]), report["warnings"])

        # Rich diagnostics: candidate_breakdown, baselines, pareto_curve, truncation_stats.
        breakdown = report["candidate_breakdown"]
        self.assertEqual(set(breakdown), {"cheap/m", "strong/m"})
        self.assertAlmostEqual(sum(b["routed_share"] for b in breakdown.values()), 1.0)
        self.assertEqual(sum(b["routed_count"] for b in breakdown.values()), report["eval_examples"])
        for m, stats in breakdown.items():
            for field in ("routed_share", "routed_count", "mean_quality", "routed_quality", "mean_cost_usd", "mean_predicted_prob", "temperature", "ece"):
                self.assertIn(field, stats)
            self.assertGreater(stats["temperature"], 0)
            if stats["routed_count"] == 0:
                self.assertIsNone(stats["routed_quality"])

        baselines = report["baselines"]
        self.assertEqual(set(baselines), {"fallback", "router", "oracle"})
        self.assertAlmostEqual(baselines["fallback"]["quality"], report["fallback_quality"])
        self.assertAlmostEqual(baselines["router"]["quality"], summary["routed_quality"])
        self.assertLessEqual(baselines["oracle"]["quality_drop"], 1e-12)
        self.assertGreaterEqual(baselines["oracle"]["cost_savings_pct"], 0.0)

        curve = report["pareto_curve"]
        self.assertGreater(len(curve), 0)
        self.assertLessEqual(len(curve), 25)
        for pt in curve:
            self.assertEqual(
                set(pt),
                {"policy", "lambda", "threshold", "routed_quality", "quality_drop", "offload_rate", "cost_savings_pct", "routed_shares"},
            )
            self.assertEqual(pt["policy"], "utility")

        trunc = report["truncation_stats"]
        self.assertEqual(trunc["truncation_side"], "left")
        self.assertEqual(trunc["total_prompts"], 60)
        self.assertEqual(trunc["truncated_prompts"], 0)
        self.assertEqual(trunc["truncated_pct"], 0.0)
        self.assertGreater(trunc["token_length_max"], 0)

        files = {p.name for p in out.artifact_dir.iterdir()}
        # Head-only bundle on the frozen base: no adapter files.
        self.assertEqual(files, {"router_config.json", "router_head.safetensors"})
        head = load_file(str(out.artifact_dir / "router_head.safetensors"))
        self.assertEqual(
            {k: tuple(v.shape) for k, v in head.items()},
            {"norm.weight": (32,), "norm.bias": (32,), "fc1.weight": (256, 32), "fc1.bias": (256,), "fc2.weight": (2, 256), "fc2.bias": (2,)},
        )
        self.assertTrue(all(torch.isfinite(v).all() for v in head.values()))
        config = json.loads((out.artifact_dir / "router_config.json").read_text())
        self.assertEqual(config["candidates"], ["cheap/m", "strong/m"])
        self.assertEqual(config["route_order"], ["cheap/m"])
        self.assertEqual(config["policy"], "utility")
        self.assertEqual(config["lambda"], summary["lambda"])
        self.assertTrue(config["calibrated"])
        self.assertEqual(config["threshold"], summary["threshold"])
        self.assertGreater(config["temperature"], 0)
        self.assertEqual(set(config["temperatures"]), {"cheap/m", "strong/m"})
        self.assertIn("argmax_m", config["rule"])
        self.assertEqual(config["adapter"], {"kind": "frozen_head"})
        self.assertEqual(config["head"], {"kind": "mlp", "hidden": 256, "activation": "gelu_erf", "layer_norm_eps": 1e-5})
        self.assertEqual(config["format_version"], 3)
        self.assertIsNone(config["serving_revision"])  # a test/* dev model
        self.assertRegex(config["render_sha256"], "^[0-9a-f]{64}$")
        # The contract fingerprint the SDKs check: sorted candidates and the fallback, canonical JSON.
        import hashlib

        canonical = '{"candidates":["cheap/m","strong/m"],"fallback":"strong/m"}'
        self.assertEqual(config["fingerprint"], hashlib.sha256(canonical.encode()).hexdigest())
        self.assertEqual(out.manifest["fingerprint"], config["fingerprint"])
        fit = report["head_fit"]
        self.assertIn(fit["head_lr"], (3e-4, 1e-3))
        self.assertLessEqual(fit["head_best_epoch"], fit["head_epochs_run"])

    def test_run_report_router_section_and_examples(self) -> None:
        """eval_report.router and report_examples() as the run report contract v1 defines them."""
        records = observations(60) + [
            {"messages": [{"role": "user", "content": "no score"}], "metadata": {"model": "cheap/m"}},
            {"messages": [], "scores": {"cheap/m": 1.0}},
        ]
        records[0] = {**records[0], "id": "rec_first"}
        from grad_trainer.recipes import get_recipe_runner
        from grad_trainer.runner_types import Budget

        runner = get_recipe_runner("router")
        built: list = []
        build = runner.build_task
        runner.build_task = lambda *a: built.append(build(*a)) or built[-1]  # type: ignore[method-assign]
        out = runner.run(CONFIG, records, budget=Budget(None, 1.0), workdir=self.tmpdir())
        task = built[0]
        section = out.eval_report["router"]
        self.assertEqual(section["version"], 1)
        self.assertEqual((section["backbone"]["layer"], section["backbone"]["frozen"]), (1, True))
        self.assertEqual(section["head"], {"kind": "mlp", "hidden": 256, "activation": "gelu_erf", "layer_norm_eps": 1e-5})
        data = section["data"]
        self.assertEqual(data["records"], 122)
        self.assertEqual(data["skipped"], {"no_prompt": 1, "unscored": 1, "not_a_candidate": 0})
        self.assertEqual(sum(data["prompts"].values()), 60)
        self.assertEqual(data["masked_pairs"], 0)
        self.assertEqual(data["complete_report_prompts"], out.eval_report["eval_examples"])
        self.assertEqual(section["training"]["lr"], out.eval_report["head_fit"]["head_lr"])
        bins = section["calibration"]["all"]
        self.assertEqual((len(bins), bins[0]["lo"], bins[-1]["hi"]), (10, 0.0, 1.0))
        self.assertEqual(sum(b["count"] for b in bins), 2 * out.eval_report["eval_examples"])
        self.assertEqual(set(section["calibration"]["candidates"]), {"cheap/m", "strong/m"})
        self.assertLess(len(json.dumps(section)), 64 * 1024)

        # Only held-out items keep their prompt messages (for the examples); training items don't.
        self.assertTrue(all("prompt" not in it for it in task.train))
        self.assertTrue(all("prompt" in it for it in task.select_fold + task.report_fold))
        examples = task.report_examples()
        self.assertEqual(len(examples), data["prompts"]["report"] + data["prompts"]["selection"])
        self.assertEqual([e["fold"] for e in examples], sorted((e["fold"] for e in examples), key=lambda f: f != "report"))
        self.assertEqual(examples, task.report_examples())  # deterministic
        for e in examples:
            r = e["router"]
            self.assertIn(r["pick"], ("cheap/m", "strong/m"))
            self.assertIn(r["oracle"], ("cheap/m", "strong/m"))
            self.assertEqual(r["quality_kept"], r["scores"][r["pick"]] >= r["scores"]["strong/m"])
            self.assertEqual(r["cheaper"], r["pick"] == "cheap/m")
            self.assertTrue(all(0.0 <= p <= 1.0 for p in r["probabilities"].values()))
            self.assertIsNone(e["decision"])
            self.assertEqual(e["messages"][-1]["role"], "user")

    def test_example_messages_are_bounded(self) -> None:
        from grad_trainer.recipes.router import EXAMPLE_MAX_CHARS, EXAMPLE_MAX_MESSAGES, _bounded_messages

        long = [{"role": "system", "content": "s" * 5000}] + [
            {"role": "user" if i % 2 else "assistant", "content": f"turn {i} " + "x" * 5000} for i in range(40)
        ]
        kept, truncated = _bounded_messages(long)
        self.assertTrue(truncated)
        self.assertEqual(len(kept), EXAMPLE_MAX_MESSAGES)
        self.assertEqual(kept[0]["role"], "system")
        self.assertTrue(all(len(m["content"]) <= EXAMPLE_MAX_CHARS for m in kept))
        self.assertTrue(kept[-1]["content"].endswith("x"))  # the last user turn keeps its end
        self.assertTrue(kept[1]["content"].startswith("turn"))  # others keep their start
        self.assertEqual(_bounded_messages([{"role": "user", "content": "hi"}]), ([{"role": "user", "content": "hi"}], False))

    def test_resume_keeps_head_training_curves_and_recomputes_calibration(self) -> None:
        import torch

        from grad_trainer.runner_types import ResumeState
        from grad_trainer.trainer import STATE_DIR

        records = observations()
        cancelled = Recorder(self.tmpdir(), stop_after=1, stop_with="checkpoint")
        first = run_recipe("router", CONFIG, records, self.tmpdir(), recorder=cancelled)
        self.assertEqual(first.status, "cancelled")
        step, _, checkpoint, _ = cancelled.checkpoints[0]
        self.assertEqual(step, 1)

        resumed = Recorder(self.tmpdir())
        finished = run_recipe(
            "router", CONFIG, records, self.tmpdir(), recorder=resumed, resume=ResumeState(step, checkpoint)
        )
        self.assertEqual(finished.status, "completed")
        self.assertEqual(resumed.metrics, [])  # the fitted head is restored, not trained again
        self.assertEqual(finished.eval_report["head_fit"], first.eval_report["head_fit"])
        expected = first.eval_report["router"]
        report = finished.eval_report["router"]
        self.assertTrue(report["training"]["curves"])
        self.assertEqual(report["training"], expected["training"])
        self.assertEqual(report["calibration"], expected["calibration"])

        state_file = checkpoint / STATE_DIR / "task" / "state.pt"
        legacy = torch.load(state_file, map_location="cpu", weights_only=True)
        legacy["extra"].pop("router_training")
        torch.save(legacy, state_file)
        legacy_finished = run_recipe("router", CONFIG, records, self.tmpdir(), resume=ResumeState(step, checkpoint))
        self.assertEqual(legacy_finished.status, "completed")
        self.assertIsNone(legacy_finished.eval_report["router"]["training"])
        self.assertEqual(legacy_finished.eval_report["router"]["calibration"], expected["calibration"])

    def test_frozen_states_are_encoded_once_and_the_fit_learns(self) -> None:
        """Training prompts are metered once (prepare), and training is the head fit alone: one step whatever the epochs."""
        rec = Recorder(self.tmpdir())
        one = run_recipe("router", {**CONFIG, "epochs": 1}, observations(), self.tmpdir())
        four = run_recipe("router", CONFIG, observations(), self.tmpdir(), recorder=rec)
        self.assertGreater(one.tokens_processed, 0)
        self.assertEqual(four.tokens_processed, one.tokens_processed)
        self.assertEqual([m["step"] for m in rec.metrics], [1])
        self.assertIn(rec.metrics[0]["head_lr"], (3e-4, 1e-3))

    def test_encode_batches_group_similar_lengths_within_budget(self) -> None:
        from grad_trainer.recipes import router

        lengths = [5, 9000, 7, 6, 8000, 3] + [10] * 100
        batches = router.encode_batches(lengths)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(len(lengths))))
        for batch in batches:
            self.assertLessEqual(len(batch), router.ENCODE_BATCH_ROWS)
            self.assertLessEqual(len(batch) * max(lengths[i] for i in batch), max(router.ENCODE_BATCH_TOKENS, max(lengths)))
        flat = [lengths[i] for b in batches for i in b]
        self.assertEqual(flat, sorted(flat))

    def test_render_sha256_is_pinned_for_the_router_backbone(self) -> None:
        """The render fingerprint of a default router run (qwen3.5@1, thinking auto); Gradiated
        Cloud's router runtime pins the same value. A change here is a prompt-format change."""
        import hashlib

        from grad_trainer.recipes.router import RENDER_PROBE
        from grad_trainer.templates import render_chat

        digest = hashlib.sha256()
        for index, messages in enumerate(RENDER_PROBE):
            rendered = render_chat(
                list(messages), record_id=f"probe-{index}", train_on="last", thinking="auto",
                preserve_thinking=False, template_revision="qwen3.5@1", add_generation_prompt=True,
            )
            digest.update(rendered.text.encode() + b"\x1e")
        self.assertEqual(digest.hexdigest(), "20ba118536acd1c13d8c8af07527f6a19e605583943cf48ec7ccf87b4318e184")

    def test_masked_bce_ignores_unscored_pairs(self) -> None:
        """Independent per-candidate BCE averaged over scored pairs: an unscored pair adds no loss and no gradient."""
        import torch
        import torch.nn.functional as F

        from grad_trainer.recipes.router import masked_bce

        logits = torch.tensor([[2.0, -1.0, 0.5], [0.3, 1.5, -2.0]], requires_grad=True)
        target = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        loss = masked_bce(logits, target, mask)
        loss.backward()
        assert logits.grad is not None
        self.assertTrue(torch.equal(logits.grad[mask == 0], torch.zeros(2)))
        self.assertTrue(bool((logits.grad[mask == 1] != 0).all()))
        scored = F.binary_cross_entropy_with_logits(logits[mask == 1], target[mask == 1])
        self.assertAlmostEqual(float(loss), float(scored), places=6)
        # Whatever an unscored pair's target says, the loss is the same: it is never a failure.
        flipped = target.clone()
        flipped[mask == 0] = 1 - flipped[mask == 0]
        self.assertAlmostEqual(float(masked_bce(logits.detach(), flipped, mask)), float(loss), places=6)

    def test_mlp_head_keeps_its_best_epoch(self) -> None:
        """Early stopping on the selection fold: the kept weights are the best epoch's, never a later one."""
        import torch

        from grad_trainer.recipes.router import MLP_PATIENCE, MLPHead, masked_bce

        torch.manual_seed(0)
        x = torch.randn(400, 16) * 30 + 5  # an unnormalized residual stream: the LayerNorm handles scale
        signal = (x[:, 0] > 5).float()
        y = torch.stack([signal, torch.ones(400)], 1)
        y[:300, 0] = torch.where(torch.rand(300) < 0.1, 1 - y[:300, 0], y[:300, 0])  # noisy train labels invite overfitting
        observed = torch.ones_like(y)
        observed[:40, 1] = 0.0
        head = MLPHead()
        module = head.build(16, 2)
        train, select = (x[:300], y[:300], observed[:300]), (x[300:], y[300:], observed[300:])
        stats, training = head.fit(module, train, select, seed=3)
        self.assertFalse(module.training)
        # The run report's training section: one curve per learning rate, the kept epoch's loss on it.
        self.assertEqual([c["lr"] for c in training["curves"]], [3e-4, 1e-3])
        chosen = next(c for c in training["curves"] if c["lr"] == training["lr"])
        self.assertEqual(len(chosen["epochs"]), training["epochs_run"])
        best = chosen["epochs"][training["best_epoch"] - 1]
        self.assertAlmostEqual(best["selection_loss"], stats["head_selection_bce"], places=6)
        self.assertEqual(training["early_stopped"], training["epochs_run"] < training["max_epochs"])
        with torch.no_grad():
            kept = float(masked_bce(module(select[0]), select[1], select[2]))
        self.assertAlmostEqual(kept, stats["head_selection_bce"], places=5)
        self.assertLessEqual(stats["head_epochs_run"] - stats["head_best_epoch"], MLP_PATIENCE)
        self.assertGreater(float(((module(select[0])[:, 0] > 0).float() == select[1][:, 0]).float().mean()), 0.8)
        # Deterministic for a seed; the fixed schedule without a selection fold.
        torch.manual_seed(0)
        a, b = head.build(16, 2), head.build(16, 2)
        b.load_state_dict(a.state_dict())
        self.assertEqual(head.fit(a, train, select, seed=3), head.fit(b, train, select, seed=3))
        fixed_stats, fixed = head.fit(head.build(16, 2), train, None, seed=3)
        self.assertNotIn("head_selection_bce", fixed_stats)
        self.assertFalse(fixed["early_stopped"])
        self.assertTrue(all(e["selection_loss"] is None for e in fixed["curves"][0]["epochs"]))

    def test_rejects_other_backbones_before_loading(self) -> None:
        """Only frozen qwen/qwen3.5-2b (and test/* dev models) are trained; the error comes before any model load."""
        for config, pattern in (
            ({**CONFIG, "model": "qwen/qwen3-0.6b"}, r"frozen qwen/qwen3\.5-2b cut after layer 12.*model 'qwen/qwen3-0\.6b'"),
            ({**CONFIG, "model": "qwen/qwen3.5-4b"}, r"no other base model"),
            ({**CONFIG, "adapter": {"kind": "lora", "rank": 4, "alpha": 8}}, r"adapter kind 'lora' is not supported"),
        ):
            with self.assertRaisesRegex(RecipeConfigError, pattern):
                run_recipe("router", config, observations(4), self.tmpdir())

    def test_score_range_rescales_ratings(self) -> None:
        stars = [
            {**r, "scores": {"ok": 1 + 4 * r["scores"]["ok"]}} for r in observations()
        ]
        out = run_recipe("router", {**CONFIG, "recipe_params": {**CONFIG["recipe_params"], "score_range": [1, 5]}}, stars, self.tmpdir())
        self.assertAlmostEqual(out.eval_report["fallback_quality"], 1.0)
        for bad in ([5, 1], [0, "x"], [1]):
            with self.subTest(bad=bad), self.assertRaisesRegex(RecipeConfigError, "score_range"):
                run_recipe("router", {**CONFIG, "recipe_params": {**CONFIG["recipe_params"], "score_range": bad}}, stars, self.tmpdir())

    def test_missing_scores_fail_instead_of_guessing(self) -> None:
        unscored = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}]} for i in range(10)]
        with self.assertRaisesRegex(RecipeDataError, "per-model scores"):
            run_recipe("router", CONFIG, unscored, self.tmpdir())
        one_model = [r for r in observations(10) if r["metadata"]["model"] == "cheap/m"]
        with self.assertRaisesRegex(RecipeDataError, "at least two"):
            run_recipe("router", CONFIG, one_model, self.tmpdir())
        judge = {**CONFIG, "recipe_params": {"rubric": {"kind": "judge", "model": "x"}}}
        with self.assertRaisesRegex(RecipeConfigError, "inference service"):
            run_recipe("router", judge, observations(4), self.tmpdir())
        with self.assertRaisesRegex(RecipeConfigError, "fallback"):
            run_recipe("router", {**CONFIG, "recipe_params": {"rubric": "ok", "fallback": "nope/m"}}, observations(4), self.tmpdir())

    def test_no_report_fold_gives_null_summary_and_no_prices(self) -> None:
        records = [{k: v for k, v in r.items() if k != "metrics"} for r in observations(20)]
        params = {"rubric": "ok", "pricing": None}
        out = run_recipe(
            "router",
            {**CONFIG, "epochs": 1, "split": {"eval_fraction": 0.0}, "recipe_params": params},
            records,
            self.tmpdir(),
        )
        summary = out.eval_report["pareto_summary"]
        self.assertIsNone(summary["quality_drop"])
        self.assertIsNone(summary["quality_drop_ci95"])
        self.assertFalse(out.eval_report["routes_any_traffic"])
        self.assertTrue(any("pareto_summary is null" in w for w in out.eval_report["warnings"]))
        self.assertTrue(any("cost_savings_pct is null" in w for w in out.eval_report["warnings"]))
        self.assertNotIn("adapter_config.json", {p.name for p in out.artifact_dir.iterdir()})
        priced = run_recipe(
            "router",
            {**CONFIG, "epochs": 1, "thinking": "off", "preserve_thinking": True, "reasoning_effort": "low", "recipe_params": {"rubric": "ok", "pricing": {"cheap/m": 1, "strong/m": 5}}},
            records,
            self.tmpdir(),
        )
        config = json.loads((priced.artifact_dir / "router_config.json").read_text())
        self.assertEqual(config["pricing"], {"cheap/m": 1.0, "strong/m": 5.0})
        self.assertEqual(config["chat_template_kwargs"], {
            "add_generation_prompt": True, "enable_thinking": False, "preserve_thinking": True, "reasoning_effort": "low",
        })
        self.assertFalse(math.isnan(priced.eval_report["pareto_summary"]["offload_rate"]))
        self.assertEqual(config["render_sha256"], self._exported_render_hash(config))
        enabled = run_recipe("router", {**CONFIG, "epochs": 1, "thinking": "on"}, records, self.tmpdir())
        enabled_config = json.loads((enabled.artifact_dir / "router_config.json").read_text())
        self.assertEqual(enabled_config["render_sha256"], self._exported_render_hash(enabled_config))
        self.assertNotEqual(config["render_sha256"], enabled_config["render_sha256"])

    @staticmethod
    def _exported_render_hash(config: dict) -> str:
        import hashlib

        from grad_trainer.recipes.router import RENDER_PROBE
        from grad_trainer.templates import render_chat

        digest = hashlib.sha256()
        for messages in RENDER_PROBE:
            rendered = render_chat(
                list(messages), template_revision=config["template_revision"], **config["chat_template_kwargs"]
            )
            digest.update(rendered.text.encode() + b"\x1e")
        return digest.hexdigest()

    def test_truncation_warning_and_unpriced_threshold_policy(self) -> None:
        # Tiny max_seq_len forces >5% left-truncation; unpriced records trigger policy="threshold".
        records = []
        for i in range(40):
            prompt = [{"role": "user", "content": ("alpha beta gamma delta epsilon " * 12) + str(i)}]
            records.append({"messages": prompt + [{"role": "assistant", "content": "x"}], "metadata": {"model": "cheap/m"}, "scores": {"ok": 1.0 if i % 2 else 0.0}})
            records.append({"messages": prompt + [{"role": "assistant", "content": "y"}], "metadata": {"model": "strong/m"}, "scores": {"ok": 1.0}})
        out = run_recipe(
            "router",
            {**CONFIG, "epochs": 1, "max_seq_len": 16, "recipe_params": {"rubric": "ok"}},
            records,
            self.tmpdir(),
        )
        report = out.eval_report
        self.assertEqual(report["pareto_summary"]["policy"], "threshold")
        self.assertIsNone(report["pareto_summary"]["lambda"])
        self.assertGreater(report["truncation_stats"]["truncated_pct"], 0.05)
        self.assertTrue(any("left-truncated" in w for w in report["warnings"]), report["warnings"])
        self.assertIsNotNone(report["baselines"]["oracle"])
        self.assertIsNone(report["baselines"]["oracle"]["mean_cost_usd"])
        self.assertGreater(len(report["pareto_curve"]), 0)
        self.assertEqual(report["pareto_curve"][0]["policy"], "threshold")
        cfg = json.loads((out.artifact_dir / "router_config.json").read_text())
        self.assertEqual(cfg["policy"], "threshold")
        self.assertIn(">= threshold", cfg["rule"])

    def test_large_folds_omit_small_sample_warnings(self) -> None:
        # 160 prompts with eval_fraction=0.5 -> ~40 select + ~40 report (>= 30 each).
        out = run_recipe(
            "router",
            {**CONFIG, "epochs": 1, "split": {"eval_fraction": 0.5, "seed": 5}},
            observations(160),
            self.tmpdir(),
        )
        warnings = out.eval_report["warnings"]
        self.assertFalse(any("Small selection fold" in w for w in warnings), warnings)
        self.assertFalse(any("Small report fold" in w for w in warnings), warnings)


class TruncatedBackboneTests(TorchCase):
    """The router's backbone on a tiny Qwen3.5 (hybrid Gated DeltaNet + attention, multimodal checkpoint)."""

    def test_prefix_reads_the_raw_residual_stream_after_layer_l(self) -> None:
        import torch
        import transformers

        from test_architectures import build, resolved

        from grad_trainer.backends import torch_common as tc

        build("qwen3_5")
        res = resolved("qwen3_5")
        full = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(res.path)).eval().requires_grad_(False)
        ids = torch.tensor([[3, 7, 11, 19, 23, 5], [3, 7, 11, 2, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
        for layers in (1, 2, 4):
            with self.subTest(layers=layers):
                prefix = tc.load_text_prefix(res, torch.device("cpu"), layers)
                self.assertEqual(len(prefix.layers), layers)
                self.assertIsInstance(prefix.norm, torch.nn.Identity)
                with torch.no_grad():
                    got = prefix(input_ids=ids, attention_mask=mask).last_hidden_state
                    want = full.model.language_model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                # hidden_states[0] is the embeddings and [L] the residual after layer L; the
                # full depth's last entry is normed, so cutting at 4 matches before the norm.
                if layers < 4:
                    self.assertLess(float((got - want.hidden_states[layers]).abs().max()), 1e-5)
                else:
                    normed = full.model.language_model.norm(got)
                    self.assertLess(float((normed - want.last_hidden_state).abs().max()), 1e-5)
                # A padded row's last real token matches the same prompt alone.
                with torch.no_grad():
                    alone = prefix(input_ids=ids[1:, :4], attention_mask=mask[1:, :4]).last_hidden_state
                pooled = tc.last_token_pool(got, mask)
                self.assertLess(float((pooled[1] - alone[0, -1]).abs().max()), 1e-5)
        with self.assertRaisesRegex(RecipeConfigError, "has 4 layers"):
            tc.load_text_prefix(res, torch.device("cpu"), 5)

    def test_router_trains_on_the_truncated_qwen35_and_records_the_layer(self) -> None:
        from safetensors.torch import load_file

        from test_architectures import ARCHS, build

        build("qwen3_5")
        model_id, template = ARCHS["qwen3_5"]
        out = run_recipe("router", {**CONFIG, "model": model_id, "template_revision": template}, observations(), self.tmpdir())
        self.assertEqual((out.status, out.artifact_format), ("completed", "router_bundle"))
        config = json.loads((out.artifact_dir / "router_config.json").read_text())
        self.assertEqual((config["layer"], config["pooling"], config["hidden_size"]), (2, "last_token", 64))
        self.assertEqual(config["adapter"], {"kind": "frozen_head"})
        self.assertEqual(config["head"]["kind"], "mlp")
        # The render fingerprint depends on the template: Qwen3.5's differs from the Qwen3 dev model's.
        qwen3 = run_recipe("router", {**CONFIG, "epochs": 1}, observations(20), self.tmpdir())
        qwen3_config = json.loads((qwen3.artifact_dir / "router_config.json").read_text())
        self.assertNotEqual(config["render_sha256"], qwen3_config["render_sha256"])
        self.assertEqual(out.manifest["render_sha256"], config["render_sha256"])
        self.assertEqual((out.manifest["layer"], out.manifest["head"]), (2, config["head"]))
        self.assertEqual(config["max_seq_len"], 2048)  # ROUTER_MAX_SEQ_LEN capped at the tiny model's context
        self.assertEqual(config["template_revision"], "qwen3.5@1")
        self.assertEqual(tuple(load_file(str(out.artifact_dir / "router_head.safetensors"))["fc1.weight"].shape), (256, 64))
        self.assertFalse(any("flash-linear-attention" in w for w in out.eval_report["warnings"]))

    def test_missing_linear_attention_kernels_are_detected_on_gpu_only(self) -> None:
        import importlib.util
        from unittest import mock

        import torch
        import transformers

        from grad_trainer.backends import torch_common as tc

        hybrid = transformers.Qwen3_5TextConfig(layer_types=["linear_attention", "full_attention"], num_hidden_layers=2)
        dense = transformers.Qwen3Config()
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            self.assertTrue(tc.linear_attention_kernels_missing(hybrid, torch.device("cuda")))
            self.assertFalse(tc.linear_attention_kernels_missing(hybrid, torch.device("cpu")))
            self.assertFalse(tc.linear_attention_kernels_missing(dense, torch.device("cuda")))
        with mock.patch.object(importlib.util, "find_spec", return_value=object()):
            self.assertFalse(tc.linear_attention_kernels_missing(hybrid, torch.device("cuda")))
