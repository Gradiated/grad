import unittest

from prepare import SOURCES, convert


class SourceTests(unittest.TestCase):
    def test_pinned_training_splits(self):
        for repo, revision, _, split in SOURCES.values():
            with self.subTest(repo=repo):
                self.assertRegex(revision, r"^[0-9a-f]{40}$")
                self.assertTrue(split.startswith("train"))

    def test_answer_is_separate_from_rationale(self):
        self.assertEqual(
            convert(
                "gsm8k", {"question": "How many?", "answer": "100 * 10\n#### 1,000"}
            ),
            {"prompt": "How many?", "rationale": "100 * 10", "answer": "1000"},
        )

    def test_mismatched_prompts_are_never_preference_pairs(self):
        row = {"chosen": "Q\n\nAssistant: A", "rejected": "R\n\nAssistant: B"}
        self.assertIsNone(convert("hh-helpful", row))
        row["rejected"] = "Q\n\nAssistant: B"
        self.assertEqual(
            convert("hh-helpful", row), {"prompt": "Q", "answer": "A", "rejected": "B"}
        )
