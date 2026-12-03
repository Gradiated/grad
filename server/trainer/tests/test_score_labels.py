"""Score labels: levels by value (DecisionModelRecipe(schema=...)), else #62's name-first rule."""

from __future__ import annotations

import unittest

from grad_trainer.errors import RecipeDataError
from grad_trainer.score_labels import check_levels, is_number_name, score_index


class ScoreLabelTests(unittest.TestCase):
    def test_levels_map_labels_by_value_whatever_the_descriptions(self) -> None:
        # Review blocker: a described int scale (1..3 described "calm", "mild", "urgent").
        q = {"criteria": ["calm", "mild", "urgent"], "levels": [1, 2, 3]}
        self.assertEqual([score_index(q, v, "u") for v in (1, 2, 3, "3", 3.0)], [0, 1, 2, 2, 2])
        for bad in (0, 4, "urgent", True):
            with self.assertRaises(RecipeDataError):
                score_index(q, bad, "u")
        ordinal = {"criteria": ["Not at all", "mid", "high"], "levels": ["low", "mid", "high"]}
        self.assertEqual([score_index(ordinal, v, "m") for v in ("low", "mid", "high")], [0, 1, 2])
        with self.assertRaises(RecipeDataError):
            score_index(ordinal, 0, "m")

    def test_without_levels_numbers_name_levels_first(self) -> None:
        rating = {"criteria": ["1", "2", "3", "4", "5"]}
        self.assertEqual([score_index(rating, v, "r") for v in (1, 3, 5, "5", 3.0)], [0, 2, 4, 4, 2])
        for bad in (0, 6, "0x10", "1_000", " 3", "\u0663"):
            with self.assertRaises(RecipeDataError):
                score_index(rating, bad, "r")
        words = {"criteria": ["low", {"x": 1}]}
        self.assertEqual([score_index(words, v, "w") for v in (0, 1, "1", "low", '{"x":1}')], [0, 1, 1, 0, 1])

    def test_numbers_are_whole_strings_and_finite(self) -> None:
        # Re-check: "$" matched before a trailing newline, so "3\n" read as a number.
        self.assertFalse(is_number_name("3\n"))
        self.assertTrue(is_number_name("-2.5"))
        words = {"criteria": ["0", "1", "2\n"]}
        with self.assertRaises(RecipeDataError):
            score_index(words, 2, "w")  # "2\n" isn't level "2"; numeric names forbid indexes.
        for answer in (float("nan"), float("inf")):
            with self.assertRaises(RecipeDataError):
                score_index({"criteria": ["nan", "inf", "NaN"]}, answer, "n")
            with self.assertRaises(RecipeDataError):
                score_index({"criteria": ["a", "b"], "levels": ["NaN", "Infinity"]}, answer, "n")

    def test_levels_are_checked(self) -> None:
        self.assertEqual(check_levels([1, 2, 3], 3, "q"), [1, 2, 3])
        for bad in ([1, 2], [1, 1, 2], [1, "1", 2], [1, None, 2], "123", [True, 2, 3]):
            with self.assertRaises(RecipeDataError):
                check_levels(bad, 3, "q")


if __name__ == "__main__":
    unittest.main()
