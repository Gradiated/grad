"""Research adapter: the chartqa_relaxed GRPO validator agrees with the study's scorer fixtures."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from grad_trainer.errors import RecipeConfigError
from grad_trainer.validators import build_validator

GOLDEN = Path(__file__).parent / "fixtures" / "chartqa_golden_scores.jsonl"


class ChartQARelaxedValidatorTests(unittest.TestCase):
    def test_matches_the_golden_relaxed_scores(self) -> None:
        name, score = build_validator("chartqa_relaxed")
        self.assertEqual(name, "chartqa_relaxed")
        cases = [json.loads(line) for line in GOLDEN.read_text().splitlines()]
        self.assertGreater(len(cases), 20)
        for case in cases:
            self.assertEqual(score(case["completion"], case["target"]), float(case["relaxed"]), case)

    def test_strict_golden_scores_are_the_exact_match_reward(self) -> None:
        _, exact = build_validator("exact_match")
        for case in map(json.loads, GOLDEN.read_text().splitlines()):
            if case["completion"].strip():
                self.assertEqual(exact(case["completion"], case["target"]), float(case["strict"]), case)

    def test_missing_reference_and_patterns(self) -> None:
        _, score = build_validator("chartqa_relaxed")
        self.assertEqual(score("14", None), 0.0)
        self.assertEqual(score("14", "  "), 0.0)
        with self.assertRaises(RecipeConfigError):
            build_validator("chartqa_relaxed", "x")


if __name__ == "__main__":
    unittest.main()
