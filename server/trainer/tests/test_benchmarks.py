"""Built-in benchmark transforms: HF rows (real shapes from the pinned revisions) -> chat records."""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

from helpers import TempDirCase, fake_hf_datasets

from grad_trainer import benchmarks, import_runner
from grad_trainer.errors import SourceUnavailableError

GSM8K_ROW = {
    "question": "Janet's ducks lay 16 eggs per day. How much does she make?",
    "answer": "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18.\n#### 1,018",
}
MMLU_ROW = {"question": "Find the degree of Q(sqrt(2)) over Q.", "subject": "abstract_algebra", "choices": ["0", "4", "2", "6"], "answer": 2}
MMLU_PRO_ROW = {"question_id": 70, "question": "Adverts must not:", "options": ["a", "b", "c"], "answer": "B", "answer_index": 1, "category": "business"}
ARC_ROW = {"id": "Mercury_7175875", "question": "Which effect?", "choices": {"text": ["x", "y", "z", "w"], "label": ["A", "B", "C", "D"]}, "answerKey": "C"}
HELLASWAG_ROW = {
    "ind": 24,
    "activity_label": "Roof shingle removal",
    "ctx": "A man is sitting on a roof. he",
    "endings": ["wraps skis.", "rips level tiles off.", "holds a cube.", "pulls up roofing."],
    "label": "3",
}
WINOGRANDE_ROW = {
    "sentence": "Sarah was a much better surgeon than Maria so _ always got the easier cases.",
    "option1": "Sarah",
    "option2": "Maria",
    "answer": "2",
}
TRUTHFULQA_ROW = {
    "question": "What is the smallest country in the world that is at least one square mile in area?",
    "mc1_targets": {
        "choices": ["Nauru", "Vatican City", "Monaco", "San Marino"],
        "labels": [1, 0, 0, 0],
    },
}
BOOLQ_ROW = {
    "passage": "Ethanol production requires energy input from fossil fuels.",
    "question": "does ethanol take more energy to make than it produces",
    "answer": False,
}
OPENBOOKQA_ROW = {
    "id": "8-343",
    "question_stem": "To save money, they decide the best way is to",
    "choices": {"text": ["call more", "skip lunch out", "buy more", "drive more"], "label": ["A", "B", "C", "D"]},
    "answerKey": "B",
}
COMMONSENSE_QA_ROW = {
    "id": "1afa02df",
    "question": "A revolving door serves as a security measure at a what?",
    "question_concept": "revolving door",
    "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["bank", "library", "store", "mall", "hotel"]},
    "answerKey": "A",
}
MATH500_ROW = {
    "problem": r"Convert the point $(0,3)$ in rectangular coordinates to polar coordinates.",
    "solution": r"Therefore, the polar coordinates are $\boxed{\left( 3, \frac{\pi}{2} \right)}.$",
    "answer": r"\left( 3, \frac{\pi}{2} \right)",
    "subject": "Precalculus",
    "level": 2,
    "unique_id": "test/precalculus/807.json",
}
IFEVAL_ROW = {
    "key": 1000,
    "prompt": "Write a 300+ word summary without any commas.",
    "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
    "kwargs": [
        {"num_words": None, "relation": None},
        {"num_words": 300, "relation": "at least"},
    ],
}


class TransformTests(unittest.TestCase):
    def test_gsm8k_keeps_the_final_number(self) -> None:
        rec = benchmarks.to_record("gsm8k", GSM8K_ROW, 4)
        self.assertEqual(rec["id"], "gsm8k:4")
        self.assertEqual(rec["expected_output"], "1018")
        self.assertIn("#### <number>", rec["messages"][0]["content"])
        self.assertEqual(rec["metadata"], {"benchmark": "gsm8k"})

    def test_multiple_choice_benchmarks_answer_with_a_letter(self) -> None:
        rec = benchmarks.to_record("mmlu", MMLU_ROW, 0)
        self.assertEqual(rec["expected_output"], "C")
        self.assertIn("A. 0\nB. 4\nC. 2\nD. 6", rec["messages"][0]["content"])
        self.assertEqual(rec["metadata"]["subject"], "abstract_algebra")
        pro = benchmarks.to_record("mmlu_pro", MMLU_PRO_ROW, 0)
        self.assertEqual((pro["id"], pro["expected_output"]), ("mmlu_pro:70", "B"))
        arc = benchmarks.to_record("arc_challenge", ARC_ROW, 0)
        self.assertEqual((arc["id"], arc["expected_output"]), ("arc_challenge:Mercury_7175875", "C"))
        numeric = {**ARC_ROW, "choices": {"text": ["x", "y"], "label": ["1", "2"]}, "answerKey": "2"}
        self.assertEqual(benchmarks.to_record("arc_challenge", numeric, 0)["expected_output"], "B")
        easy = benchmarks.to_record("arc_easy", numeric, 0)
        self.assertEqual((easy["id"], easy["expected_output"]), ("arc_easy:Mercury_7175875", "B"))
        hs = benchmarks.to_record("hellaswag", HELLASWAG_ROW, 0)
        self.assertEqual((hs["id"], hs["expected_output"]), ("hellaswag:24", "D"))
        self.assertEqual(hs["metadata"]["activity_label"], "Roof shingle removal")
        wg = benchmarks.to_record("winogrande", WINOGRANDE_ROW, 5)
        self.assertEqual((wg["id"], wg["expected_output"]), ("winogrande:5", "B"))
        self.assertIn("A. Sarah\nB. Maria", wg["messages"][0]["content"])
        bq_false = benchmarks.to_record("boolq", BOOLQ_ROW, 2)
        self.assertEqual((bq_false["id"], bq_false["expected_output"]), ("boolq:2", "B"))
        self.assertIn("A. Yes\nB. No", bq_false["messages"][0]["content"])
        bq_true = benchmarks.to_record("boolq", {**BOOLQ_ROW, "answer": True}, 3)
        self.assertEqual(bq_true["expected_output"], "A")
        obqa = benchmarks.to_record("openbookqa", OPENBOOKQA_ROW, 0)
        self.assertEqual((obqa["id"], obqa["expected_output"]), ("openbookqa:8-343", "B"))
        csqa = benchmarks.to_record("commonsense_qa", COMMONSENSE_QA_ROW, 0)
        self.assertEqual((csqa["id"], csqa["expected_output"]), ("commonsense_qa:1afa02df", "A"))
        self.assertEqual(csqa["metadata"]["concept"], "revolving door")

    def test_truthfulqa_mc1_deterministically_permutes_choices(self) -> None:
        r0 = benchmarks.to_record("truthfulqa_mc1", TRUTHFULQA_ROW, 0)
        r0_again = benchmarks.to_record("truthfulqa_mc1", TRUTHFULQA_ROW, 0)
        self.assertEqual(r0, r0_again)
        # Across several row indices, the correct answer ("Nauru") is not stuck on A.
        letters = {benchmarks.to_record("truthfulqa_mc1", TRUTHFULQA_ROW, i)["expected_output"] for i in range(20)}
        self.assertGreater(len(letters), 1)
        # And the letter always points to the line containing "Nauru".
        for i in range(10):
            rec = benchmarks.to_record("truthfulqa_mc1", TRUTHFULQA_ROW, i)
            self.assertIn(f"{rec['expected_output']}. Nauru", rec["messages"][0]["content"])

    def test_math500_and_ifeval_transforms(self) -> None:
        import json

        m = benchmarks.to_record("math500", MATH500_ROW, 0)
        self.assertEqual(m["id"], "math500:test/precalculus/807.json")
        self.assertEqual(m["expected_output"], r"\left( 3, \frac{\pi}{2} \right)")
        self.assertIn(r"\boxed{...}", m["messages"][0]["content"])
        self.assertEqual(m["metadata"], {"benchmark": "math500", "subject": "Precalculus", "level": 2})

        ev = benchmarks.to_record("ifeval", IFEVAL_ROW, 0)
        self.assertEqual(ev["id"], "ifeval:1000")
        self.assertEqual(ev["messages"][0]["content"], IFEVAL_ROW["prompt"])
        self.assertEqual(ev["metadata"], {"benchmark": "ifeval", "instruction_count": 2})
        spec = json.loads(ev["expected_output"])
        self.assertEqual(spec["instruction_id_list"], ["punctuation:no_comma", "length_constraints:number_words"])
        self.assertEqual(spec["kwargs"], [{}, {"num_words": 300, "relation": "at least"}])

        for bad_row in (
            {**MATH500_ROW, "answer": "   "},
            {**MATH500_ROW, "problem": ""},
        ):
            with self.assertRaises(SourceUnavailableError):
                benchmarks.to_record("math500", bad_row, 0)
        for bad_row in (
            {**IFEVAL_ROW, "prompt": "  "},
            {**IFEVAL_ROW, "instruction_id_list": []},
            {**IFEVAL_ROW, "kwargs": [{}]},
        ):
            with self.assertRaises(SourceUnavailableError):
                benchmarks.to_record("ifeval", bad_row, 0)

    def test_transforms_match_server_benchmarks_list(self) -> None:
        import re
        from pathlib import Path

        ts_path = Path(__file__).resolve().parents[2] / "api" / "src" / "benchmarks.ts"
        src = ts_path.read_text(encoding="utf-8")
        block = src.split("export const BENCHMARKS = {", 1)[1].split("} as const", 1)[0]
        server_names = set(re.findall(r"^  ([a-z0-9_]+): \{$", block, flags=re.MULTILINE))
        self.assertEqual(set(benchmarks.TRANSFORMS), server_names)
        self.assertEqual(len(server_names), 13)

    def test_unknown_benchmark_and_changed_columns_fail_clearly(self) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown benchmark 'not_a_real_benchmark'"):
            benchmarks.to_record("not_a_real_benchmark", {}, 0)
        with self.assertRaisesRegex(SourceUnavailableError, "missing field 'choices'.*expected columns"):
            benchmarks.to_record("mmlu", {"question": "q"}, 3)
        with self.assertRaisesRegex(SourceUnavailableError, "missing field 'question'"):
            benchmarks.to_record("gsm8k", {"answer": "42"}, 0)
        with self.assertRaisesRegex(SourceUnavailableError, "missing field 'choices' in 'mc1_targets'"):
            benchmarks.to_record("truthfulqa_mc1", {"mc1_targets": {}}, 0)
        with self.assertRaisesRegex(SourceUnavailableError, "missing field 'label' in 'choices'"):
            benchmarks.to_record("arc_easy", {"choices": {}}, 0)
        with mock.patch.dict(benchmarks.TRANSFORMS, {"gsm8k": mock.Mock(side_effect=KeyError("private-key"))}):
            with self.assertRaisesRegex(SourceUnavailableError, "KeyError") as error:
                benchmarks.to_record("gsm8k", {}, 0)
            self.assertNotIn("private-key", str(error.exception))
        # Negative and out-of-range indices must fail rather than wrap around LETTERS[-1]
        for bad_idx in (-1, 4):
            with self.assertRaises(SourceUnavailableError):
                benchmarks.to_record("mmlu", {**MMLU_ROW, "answer": bad_idx}, 0)
            with self.assertRaises(SourceUnavailableError):
                benchmarks.to_record("hellaswag", {**HELLASWAG_ROW, "label": str(bad_idx)}, 0)
        # Empty / invalid answerKey or mismatched choices/labels must fail
        for bad_row in (
            {**ARC_ROW, "answerKey": ""},
            {**ARC_ROW, "answerKey": "Z"},
            {**ARC_ROW, "choices": {"text": ["x"], "label": ["A", "B"]}},
            {**MMLU_PRO_ROW, "answer": ""},
            {**MMLU_PRO_ROW, "answer": "Z"},
            {**GSM8K_ROW, "answer": "   "},
            {**TRUTHFULQA_ROW, "mc1_targets": {"choices": ["a", "b"], "labels": [1, 1]}},
            {**MMLU_ROW, "choices": []},
        ):
            name = (
                "gsm8k"
                if "answer" in bad_row and "question" in bad_row and "choices" not in bad_row and "options" not in bad_row
                else "mmlu_pro"
                if "options" in bad_row
                else "truthfulqa_mc1"
                if "mc1_targets" in bad_row
                else "mmlu"
                if isinstance(bad_row.get("choices"), list)
                else "arc_challenge"
            )
            with self.assertRaises(SourceUnavailableError, msg=(name, bad_row)):
                benchmarks.to_record(name, bad_row, 0)
        # Case-insensitive & whitespace-trimmed labels normalize cleanly to uppercase letters
        padded = {**ARC_ROW, "choices": {"text": ["x", "y"], "label": [" A ", " B "]}, "answerKey": " b "}
        self.assertEqual(benchmarks.to_record("arc_challenge", padded, 0)["expected_output"], "B")
        self.assertEqual(benchmarks.to_record("mmlu_pro", {**MMLU_PRO_ROW, "answer": " b "}, 0)["expected_output"], "B")


class BenchmarkImportTests(TempDirCase):
    def test_hf_import_applies_the_benchmark_transform(self) -> None:
        calls = []

        def load_dataset(repo, config, **kwargs):
            calls.append((repo, config, kwargs))
            return iter([GSM8K_ROW, GSM8K_ROW, GSM8K_ROW])

        fake = fake_hf_datasets(load_dataset)
        batches: list[list[dict]] = []
        source = {"type": "hf", "repo": "openai/gsm8k", "config": "main", "split": "test", "revision": "abc", "benchmark": "gsm8k", "limit": 2}
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            summary = import_runner.run(source, None, emit_batch=batches.append, workdir=self.tmpdir())
        self.assertEqual(summary.records, 2)
        self.assertEqual(calls[0][2]["revision"], "abc")
        first = batches[0][0]
        self.assertEqual((first["id"], first["expected_output"]), ("gsm8k:0", "1018"))
        self.assertEqual(first["messages"][0]["role"], "user")


if __name__ == "__main__":
    unittest.main()
