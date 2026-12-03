"""Score levels by value (DecisionModelRecipe(schema=...)), layered on #62's score rule."""

from __future__ import annotations

import unittest

from grad_trainer.errors import RecipeDataError
from grad_trainer.recipes.decision import _question, check_levels, encode_answer, parse_questions


def score(criteria: list, levels: list | None = None, **extra: object) -> dict:
    raw = {"type": "score", "criteria": criteria, **extra}
    if levels is not None:
        raw["levels"] = levels
    return _question("q", raw, "test")


class DecisionLevelTests(unittest.TestCase):
    def test_levels_map_labels_by_value_whatever_the_descriptions(self) -> None:
        # A described int scale (1..3 described "calm", "mild", "urgent").
        q = score(["calm", "mild", "urgent"], [1, 2, 3])
        self.assertEqual([encode_answer(q, v, "u") for v in (1, 2, 3, "3", 3.0)], [0, 1, 2, 2, 2])
        for bad in (0, 4, "urgent", True, float("nan"), float("inf")):
            with self.assertRaises(RecipeDataError):
                encode_answer(q, bad, "u")
        ordinal = score(["Not at all", "mid", "high"], ["low", "mid", "high"])
        self.assertEqual([encode_answer(ordinal, v, "m") for v in ("low", "mid", "high")], [0, 1, 2])
        with self.assertRaises(RecipeDataError):
            encode_answer(ordinal, 0, "m")  # No index fallback with levels.

    def test_without_levels_62s_rule_applies(self) -> None:
        rating = score(["1", "2", "3", "4", "5"])
        self.assertEqual([encode_answer(rating, v, "r") for v in (1, 3, 5, 3.0)], [0, 2, 4, 2])
        with self.assertRaises(RecipeDataError):
            encode_answer(rating, 0, "r")  # Numeric names: a number is a name, never an index.

    def test_levels_are_checked(self) -> None:
        self.assertEqual(check_levels([1, 2, 3], 3, "q"), [1, 2, 3])
        for bad in ([1, 2], [1, 1, 2], [1, "1", 2], [1, None, 2], "123", [True, 2, 3], [1, float("nan"), 3]):
            with self.assertRaises(RecipeDataError):
                check_levels(bad, 3, "q")
        with self.assertRaisesRegex(RecipeDataError, "levels or score_range, not both"):
            score(["a", "b", "c"], [1, 2, 3], score_range=[1, 3])
        with self.assertRaisesRegex(RecipeDataError, "score questions only"):
            _question("q", {"type": "noul", "levels": [0, 1]}, "test")

    def test_levels_must_agree_across_records(self) -> None:
        q = {"type": "score", "criteria": ["a", "b", "c"], "levels": [1, 2, 3]}
        records = [{"questions": {"q": q}}, {"questions": {"q": {**q, "levels": [3, 2, 1]}}}]
        with self.assertRaisesRegex(RecipeDataError, "defined differently"):
            parse_questions(records)


    def test_the_shared_label_table(self) -> None:
        # spec/fixtures/score_labels.json: planner.test.ts checks the same table against records.ts.
        import json
        from pathlib import Path

        table = json.loads((Path(__file__).resolve().parents[3] / "spec" / "fixtures" / "score_labels.json").read_text())
        for case in table["cases"]:
            with self.subTest(question=case["question"], answer=case["answer"]):
                q = parse_questions([{"questions": {"q": case["question"]}}])[0]["q"]
                if case["index"] is None:
                    with self.assertRaises(RecipeDataError):
                        encode_answer(q, case["answer"], "q")
                else:
                    self.assertEqual(encode_answer(q, case["answer"], "q"), case["index"])


if __name__ == "__main__":
    unittest.main()
