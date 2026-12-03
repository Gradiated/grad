"""The decision run report's pure helpers (decision_report.py)."""

from __future__ import annotations

import json
import unittest

import numpy as np

from grad_trainer import decision_report as dr


class DecisionReportTests(unittest.TestCase):
    def test_display_options_name_scores_by_short_levels_and_keep_descriptions(self) -> None:
        self.assertEqual(dr.display_options({"type": "score", "criteria": ["low", "mid", "high"], "options": ["0", "1", "2"]}), (["low", "mid", "high"], {}))
        long = ["This needs a human within the hour, the customer is blocked", "Today", "Whenever"]
        options, text = dr.display_options({"type": "score", "criteria": long, "options": ["0", "1", "2"]})
        self.assertEqual(options, ["1", "2", "3"])
        self.assertEqual(text["1"], long[0])
        self.assertEqual(dr.display_options({"type": "choice", "criteria": {"a": "Alpha", "b": None}, "options": ["a", "b"]}), (["a", "b"], {"a": "Alpha"}))
        self.assertEqual(dr.display_options({"type": "noul", "criteria": None, "options": ["true", "false"]}), (["true", "false"], {}))

    def test_answers_labels_and_calibration(self) -> None:
        yes = dr.answer("noul", ["true", "false"], np.float64(0.8), 0.7)
        self.assertEqual((yes["gold"], yes["predicted"], yes["correct"], yes["gold_soft"], yes["confidence"]), (True, True, True, 0.7, 0.8))
        pick = dr.answer("score", ["low", "mid", "high"], np.array([0.1, 0.2, 0.7]), 1)
        self.assertEqual((pick["gold"], pick["predicted"], pick["correct"], pick["expected"]), ("mid", "high", False, 1.6))
        self.assertEqual(dr.label_counts("noul", ["true", "false"], [1.0, 0.2, 0.5]), {"true": 2, "false": 1})
        bins = dr.calibration_bins("choice", np.array([[0.95, 0.05], [0.55, 0.45], [0.2, 0.8]]), [0, 1, 1])
        self.assertEqual([(b["lo"], b["count"], b["mean_observed"]) for b in bins], [(0.5, 1, 0.0), (0.8, 1, 1.0), (0.9, 1, 1.0)])

    def test_state_messages(self) -> None:
        chat = [{"role": "user", "content": "hi"}]
        self.assertIs(dr.state_messages(chat), chat)
        self.assertEqual(dr.state_messages("plain"), [{"role": "user", "content": "plain"}])
        self.assertEqual(dr.state_messages({"a": 1}), [{"role": "user", "content": '{"a": 1}'}])

    def test_a_large_section_sheds_curves_then_calibration_to_fit(self) -> None:
        def question() -> dict:
            curve = lambda init, lr: {"init": init, "lr": lr, "epochs": [{"epoch": e, "train_loss": 0.123456, "selection_loss": 0.234567} for e in range(81)]}  # noqa: E731
            return {
                "type": "choice",
                "text": "x" * 2000,
                "options": ["a", "b"],
                "examples": {"train": 1, "selection": 1, "report": 1},
                "labels": {"train": {"a": 1, "b": 0}, "report": {"a": 1, "b": 0}},
                "training": {"init": "cold", "lr": 1e-3, "best_epoch": 40, "curves": [curve("residual", 3e-4), curve("residual", 1e-3), curve("cold", 3e-4), curve("cold", 1e-3)]},
                "calibration": [{"lo": 0.0, "hi": 0.1, "count": 1, "mean_predicted": 0.05, "mean_observed": 0.0}] * 10,
            }

        small = {"version": 1, "questions": {"q": question()}}
        small["questions"]["q"]["training"]["curves"] = small["questions"]["q"]["training"]["curves"][:1]
        self.assertEqual(dr.fit_section(json.loads(json.dumps(small)))[1], None)

        big = {"version": 1, "questions": {f"q{i}": question() for i in range(64)}}
        fitted, note = dr.fit_section(big)
        self.assertIsNotNone(note)
        self.assertLessEqual(dr.size_of(fitted), dr.TARGET_BYTES)
        training = fitted["questions"]["q0"]["training"]
        self.assertTrue(all((c["init"], c["lr"]) == ("cold", 1e-3) for c in training["curves"]))
        if training["curves"]:
            self.assertIn(40, [p["epoch"] for p in training["curves"][0]["epochs"]])  # the best epoch survives thinning

    def test_thin_keeps_first_best_and_last(self) -> None:
        points = [{"epoch": e} for e in range(50)]
        kept = [p["epoch"] for p in dr.thin(points, 5, 33)]
        self.assertEqual((kept[0], kept[-1]), (0, 49))
        self.assertIn(33, kept)


if __name__ == "__main__":
    unittest.main()
