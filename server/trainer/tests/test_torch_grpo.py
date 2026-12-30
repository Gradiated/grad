"""GRPO recipe, deterministic validators, group advantages, and GRPOKL loss (torch)."""

from __future__ import annotations

import json
import math
import time
import tracemalloc
import unittest
from decimal import Inexact, localcontext
from unittest import mock

import numpy as np

from helpers import QWEN_ID, Recorder, TorchCase, run_recipe

from grad_trainer.benchmarks import CHOICE_INSTRUCTION, LETTERS
from grad_trainer.bundles import bundle_directory, read_artifact_bundle
from grad_trainer.engine import LoraEngine
from grad_trainer.errors import RecipeConfigError, RecipeDataError
from grad_trainer.losses import GRPOKL, Datum
from grad_trainer.recipes.grpo import (
    GRPOTask,
    _reasoning_tokens,
    compute_group_advantages,
    extract_reference_text,
    resolve_grpo_settings,
)
from grad_trainer.runner_types import BaseArtifact, Budget, ResumeState
from grad_trainer import validators
from grad_trainer.validators import (
    answer_reference,
    build_validator,
    choice_matches,
    extract_math_answer,
    final_number_matches,
    math_equivalence_matches,
    normalize_validator,
)

GSM8K_RECORDS = [
    {
        "id": f"g{i}",
        "prompt": f"What is {i} + {i + 1}?",
        "expected_output": f"Step 1: add them.\n#### {2 * i + 1}",
    }
    for i in range(12)
]

BASE_CONFIG = {
    "model": QWEN_ID,
    "batch_size": 4,
    "epochs": 1,
    "lr": 1e-3,
    "warmup": 0.0,
    "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
    "split": {"eval_fraction": 0.25, "seed": 7},
    "recipe_params": {
        "validator": "math",
        "group_size": 2,
        "max_tokens": 8,
        "temperature": 1.0,
        "advantage": "group_std",
        "kl_coef": 0.04,
        "clip_low": 0.2,
        "clip_high": 0.28,
        "skip_zero_var": False,
        "max_steps": 2,
    },
}


class ValidatorTests(unittest.TestCase):
    def test_normalize_and_aliases(self) -> None:
        self.assertEqual(normalize_validator(None), "exact_match")
        self.assertEqual(normalize_validator("math"), "math_equivalence")
        self.assertEqual(normalize_validator("json_valid"), "json")
        self.assertEqual(normalize_validator("REGEX"), "regex")
        with self.assertRaises(RecipeConfigError):
            normalize_validator("does_not_exist")

    def test_exact_match_contains_json_non_empty_regex(self) -> None:
        _, exact = build_validator("exact_match")
        self.assertEqual(exact(" 42 ", "42"), 1.0)
        self.assertEqual(exact("41", "42"), 0.0)
        self.assertEqual(exact("42", None), 0.0)

        _, contains = build_validator("contains")
        self.assertEqual(contains("the answer is 42!", "42"), 1.0)
        self.assertEqual(contains("nothing", "42"), 0.0)
        self.assertEqual(contains("anything", ""), 0.0)
        self.assertEqual(contains("anything", None), 0.0)

        _, is_json = build_validator("json_valid")
        self.assertEqual(is_json(' {"a": 1} ', None), 1.0)
        self.assertEqual(is_json("{bad", None), 0.0)

        _, is_fenced = build_validator("json_fenced")
        self.assertEqual(is_fenced('{"a": 1}', None), 1.0)
        self.assertEqual(is_fenced('  [1, 2, 3]  ', None), 1.0)
        self.assertEqual(is_fenced('```json\n{"a": 1}\n```', None), 1.0)
        self.assertEqual(is_fenced('```JSON\n{"a": 1}\n```', None), 1.0)
        self.assertEqual(is_fenced('```\n{"a": 1}\n```', None), 1.0)
        self.assertEqual(is_fenced('```  json  \r\n{"a": 1}\r\n```', None), 1.0)
        # Reject surrounding prose, multiple fences, unclosed fences, other tags, invalid JSON
        self.assertEqual(is_fenced('Here is JSON:\n```json\n{"a": 1}\n```', None), 0.0)
        self.assertEqual(is_fenced('```json\n{"a": 1}\n```\nDone.', None), 0.0)
        self.assertEqual(is_fenced('```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```', None), 0.0)
        self.assertEqual(is_fenced('```json\n{"a": 1}', None), 0.0)
        self.assertEqual(is_fenced('```python\n{"a": 1}\n```', None), 0.0)
        self.assertEqual(is_fenced('```json\n{bad}\n```', None), 0.0)
        self.assertEqual(is_fenced('   ', None), 0.0)
        # Matches the eval scorer: think blocks stripped, backticks in strings allowed, strict JSON
        self.assertEqual(is_fenced('<think>plan</think>\n```json\n{"a": 1}\n```', None), 1.0)
        self.assertEqual(is_fenced('```json\n{"snippet": "```py\\nprint(1)\\n```"}\n```', None), 1.0)
        self.assertEqual(is_fenced('{"score": NaN}', None), 0.0)
        self.assertEqual(is_fenced('```j\u017fon\n{"a": 1}\n```', None), 0.0)
        self.assertEqual(is_fenced('<think>unclosed\n```json\n{"a": 1}\n```', None), 0.0)
        self.assertEqual(is_fenced("[" * 100_000, None), 0.0)
        duplicate = '{"x":' + "[" * 127 + "0" + "]" * 127 + ',"x":0}'
        for bad in ("```json\n{} ```", '{"amount":1e309}', "9" * 400, duplicate, "\x1c{}", "<think>x</think>\x1c{}", r'"\ud800"', r'{"\ud800":0}', "NaN"):
            with self.subTest(bad=bad):
                self.assertEqual(is_fenced(bad, None), 0.0)
                self.assertEqual(is_json(bad, None), 0.0)
        self.assertEqual(is_json("[" * 100_000, None), 0.0)
        self.assertEqual(is_json("{}\u00a0", None), 0.0)
        self.assertEqual(is_json("<think>x</think>\u00a0{}", None), 1.0)
        self.assertEqual(is_json(r'"\ud83d\ude00"', None), 1.0)
        self.assertEqual(is_fenced("\u00a0<think>x</think>\n```json\n1e308\n  ```", None), 1.0)
        # Nesting boundary matches serde_json's default 128 remaining_depth limit (127 ok, 128 rejected)
        self.assertEqual(is_fenced("```json\n" + "[" * 127 + "0" + "]" * 127 + "\n```", None), 1.0)
        self.assertEqual(is_fenced("```json\n" + "[" * 128 + "0" + "]" * 128 + "\n```", None), 0.0)
        self.assertEqual(is_fenced("```json\n" + '{"a":' * 127 + "0" + "}" * 127 + "\n```", None), 1.0)
        self.assertEqual(is_fenced("```json\n" + '{"a":' * 128 + "0" + "}" * 128 + "\n```", None), 0.0)

        _, non_empty = build_validator("non_empty")
        self.assertEqual(non_empty("hi", None), 1.0)
        self.assertEqual(non_empty("   ", None), 0.0)

        _, rx = build_validator("regex", r"####\s*\d+")
        self.assertEqual(rx("Work\n#### 72", None), 1.0)
        self.assertEqual(rx("no match", None), 0.0)

        with self.assertRaises(RecipeConfigError):
            build_validator("regex", None)
        with self.assertRaises(RecipeConfigError):
            build_validator("regex", "x" * 300)
        with self.assertRaises(RecipeConfigError):
            build_validator("regex", "[unclosed")
        with self.assertRaises(RecipeConfigError):
            build_validator("exact_match", "abc")

    def test_adversarial_answers_score_in_linear_time(self) -> None:
        # Each input took the old code 20 to 30 s on a fast machine and takes the new code well
        # under 0.2 s, so a 5 s ceiling fails a regression in about half a minute, not hours.
        unclosed = "\\boxed{" * 12_000
        letters = "a" * 5_000_000
        cases = {
            "unclosed boxed groups rescanned": lambda: math_equivalence_matches("1", unclosed),
            "choice asterisks backtracked": lambda: choice_matches("Answer" + "*" * 2_200 + "!", "A"),
            "choice spaces backtracked": lambda: choice_matches("Answer" + " " * 40_000 + "!", "A"),
            "choice example padding": lambda: choice_matches("Example: " + "*" * 40_000 + "Final answer: !", "A"),
            "bare boxed tail copied": lambda: extract_math_answer("\\boxed" * 110_000) != "\\boxed",
            "tokenizer tail copied": lambda: len(validators._tokenize_math("1 " * 150_000 + letters) or ()) != 150_001,
        }
        for name, run in cases.items():
            started = time.monotonic()
            self.assertFalse(run(), name)
            self.assertLess(time.monotonic() - started, 5.0, name)

        self.assertTrue(math_equivalence_matches(unclosed + "\\boxed{7}", "7"))
        self.assertEqual(extract_math_answer("\\boxed{3} " + "\\boxed ... " * 20_000), "3")
        self.assertTrue(choice_matches("Answer" + "*" * 1_000 + " " * 1_000 + ":**" + " " * 1_000 + "**B", "B"))
        # Keep exercising long, flat expressions independently of the scoring limit.
        self.assertEqual(validators._eval_math("1+" * 100_000 + "1"), 100001)
        self.assertFalse(math_equivalence_matches("\\boxed{" + "1+" * 100_000 + "1}", "100001"))
        self.assertEqual(extract_math_answer("\\boxed{2} " + "{" * 500_000), "2")
        self.assertEqual(extract_math_answer("\\boxed{" + "{" * 100_000 + "}" * 100_000 + "} \\boxed{"), "{" * 100_000 + "}" * 100_000)
        derivation = "\\boxed{1} " + "\\frac{a_{1}}{b^{2}} + \\{x\\} " * 10_000 + "\\boxed{2}"
        self.assertEqual(extract_math_answer(derivation), "2")

    def test_boxed_extraction_keeps_no_per_group_state(self) -> None:
        # Sized so the old code, which rescanned for every unclosed group, would take about a
        # minute here and not hours.
        closed = "".join(f"\\boxed{{{i % 10}}} " for i in range(200_000))  # 1.8 MB
        unclosed = "\\boxed{" * 5_000 + "\\boxed{8} \\boxed ." * 2
        nested = "\\boxed{" * 5_000 + "9" + "}" * 5_000
        for text, want in ((closed, "9"), (unclosed, "8"), (nested, "9")):
            tracemalloc.start()
            try:
                got = validators._extract_last_boxed(text)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual(got, want)
            self.assertLess(peak, 64 * 1024, f"{peak} bytes for {len(text)} characters")

    def test_boxed_extraction_picks_the_last_group_that_closes(self) -> None:
        cases = {
            r"\boxed{1} then \boxed{2}": "2",
            r"\boxed{1} then \boxed{2": "1",
            r"\boxed{ \boxed{3}": "3",
            r"\boxed{a \boxed{b} c}": "b",
            r"\boxed{\frac{1}{2}} \fbox {x}": "x",
            r"\boxed{a\}b} tail}": r"a\}b",
            r"\\boxed{5}": "5",
            r"} } \boxed{6}": "6",
            r"\boxed{7} \boxed .": "7",
            r"\boxed{7} \boxed 8, and": "8",
            r"\boxed 9 \boxed{": "9",
            r"\boxed{4}\boxed": "4",
            r"\boxedx{1}": None,
            r"\boxed{": None,
        }
        for text, want in cases.items():
            self.assertEqual(validators._extract_last_boxed(text), want, text)

    def test_final_number_keeps_the_exponent_with_its_mantissa(self) -> None:
        _, score = build_validator("final_number")
        self.assertEqual(score("Work\n#### 1.2e3", "1,200"), 1.0)
        self.assertEqual(score("#### 1.2e3", "3"), 0.0)
        self.assertEqual(score("-2.5E+3", "-2500"), 1.0)
        self.assertEqual(score("1.2e3, then .5e2", "50"), 1.0)
        self.assertEqual(score("1.e2", "100"), 1.0)
        self.assertEqual(score("1e309", "309"), 0.0)

        reference = extract_reference_text({"expected_output": 0.00001})
        self.assertEqual(score("0.00001", reference), 1.0)
        self.assertEqual(score("9e-5", reference), 0.0)

    def test_final_number_tolerance_respects_scale(self) -> None:
        _, score = build_validator("final_number")
        for reply, reference in [
            ("0", "6.626e-34"), ("6.626e-34", "0"), ("-1e-8", "1e-8"),
            ("1e-7", "1e-8"), ("1e-999", "0"), ("1000001", "1e6"),
            ("1e20", "100000000000000000001"), ("1e" + "9" * 100, "1"),
        ]:
            with self.subTest(reply=reply, reference=reference):
                self.assertEqual(score(reply, reference), 0.0)
        self.assertEqual(score("66.26e-35", "6.626e-34"), 1.0)
        self.assertEqual(score("-0.0e-5", "0"), 1.0)
        self.assertEqual(score("3.0000005", "3"), 1.0)
        self.assertEqual(score("1,234.5E-2", "12.345"), 1.0)

    def test_final_number_is_independent_of_decimal_context(self) -> None:
        for precision in (3, 28, 64):
            with self.subTest(precision=precision), localcontext() as ctx:
                ctx.prec = precision
                ctx.Emin = -9
                ctx.traps[Inexact] = True
                self.assertTrue(final_number_matches("3.000000" + "9" * 36, "3"))
                self.assertFalse(final_number_matches("3.000001", "3"))
                self.assertTrue(final_number_matches("1.0000001e-1000000", "1e-1000000"))
                self.assertFalse(final_number_matches("1.000001e-1000000", "1e-1000000"))
                self.assertEqual(ctx.prec, precision)

    def test_final_number_and_choice(self) -> None:
        self.assertTrue(final_number_matches("Work\n#### 1,234.5", "1234.5"))
        self.assertTrue(final_number_matches("Total is -7", "#### -7"))
        self.assertFalse(final_number_matches("no digits", "7"))
        self.assertFalse(final_number_matches("7", None))
        _, fn_scorer = build_validator("final_number")
        self.assertEqual(fn_scorer("#### 72", "Natalia...\n#### 72"), 1.0)
        self.assertEqual(fn_scorer("#### 71", "#### 72"), 0.0)

        self.assertTrue(choice_matches("Answer: B", "b"))
        self.assertTrue(choice_matches("The answer is (c)", "C"))
        self.assertTrue(choice_matches("D. because", "D"))
        self.assertFalse(choice_matches("no letter here", "A"))
        self.assertFalse(choice_matches("Answer: A", None))
        self.assertFalse(choice_matches("Answer: A", "  "))
        _, ch_scorer = build_validator("choice")
        self.assertEqual(ch_scorer("(A)", "A"), 1.0)
        for text, want in {
            "Answer is **B**": "B",
            "**Answer:** C": "C",
            "ANSWER** :** (d)": "D",
            "ANSWER** : **(d)": None,
            "Answer * *G": "G",
            "Answer * * G": None,
            "answer：I": "I",
            "Answer: I think B": None,
            "Answer: * : B": None,
            "Answer : : B": None,
        }.items():
            self.assertEqual(choice_matches(text, want or "B"), want is not None, text)

    def test_choice_prefers_final_answers_and_skips_quoted_examples(self) -> None:
        _, score = build_validator("choice")
        for text, want in (
            ("Answer: B\nActually, I misread it. Final answer: C", "C"),
            (CHOICE_INSTRUCTION + "\nAnswer: C", "C"),
            (CHOICE_INSTRUCTION + "\nC", "C"),
            (CHOICE_INSTRUCTION + "\n(C)", "C"),
            (CHOICE_INSTRUCTION + "\nC.", "C"),
            (CHOICE_INSTRUCTION + "\n`Answer: C`", "C"),
            ("A. one\nB. two\nC. three\n" + CHOICE_INSTRUCTION + "\nC", "C"),
            ("A. Mercury\nB. Venus\n" + CHOICE_INSTRUCTION + "\nC. Earth", "C"),
            ("B. Venus\n```\n" + CHOICE_INSTRUCTION + "\nC. Earth\n```", "B"),
            ("```\n" + CHOICE_INSTRUCTION + "\n```\nC. Earth", "C"),
            (CHOICE_INSTRUCTION + "\nA. Canada\nB.U.S.", None),
            (CHOICE_INSTRUCTION + "\nC. This rules out option **B**.", "C"),
            ("A. Mercury B. The Moon.\nExample: " + CHOICE_INSTRUCTION, None),
            ("B. Venus\n```\n" + CHOICE_INSTRUCTION + "\n``` C. Earth\n```", "B"),
            (CHOICE_INSTRUCTION + "\nA. The most affordable option B. The fastest option", None),
            (CHOICE_INSTRUCTION + "\nB. The capital is Washington,\nD.C.", "B"),
            ("A. I cite B. Smith as the primary source.\nExample: " + CHOICE_INSTRUCTION, "A"),
            ("A. To B. From.\nExample: " + CHOICE_INSTRUCTION, None),
            (CHOICE_INSTRUCTION + "\nA. I ruled out option B. It is the only viable option.", "A"),
            (CHOICE_INSTRUCTION + "\nA. Canada,\nB.U.S.,\nC.U.K.", None),
            ("A. New York B. Los Angeles.\nExample: " + CHOICE_INSTRUCTION, None),
            ("A. By B. Smith.\nExample: " + CHOICE_INSTRUCTION, "A"),
            ("```\n" + CHOICE_INSTRUCTION + "\n```\rC. Earth", "C"),
            (CHOICE_INSTRUCTION + "\nC. Washington, D.C.", "C"),
            (CHOICE_INSTRUCTION + "\nA. Mercury\n**B.** Venus", None),
            (CHOICE_INSTRUCTION + "\nA. Mercury __B__. Venus", None),
            ("A. Per B. Smith, this is correct.\nExample: " + CHOICE_INSTRUCTION, "A"),
            (CHOICE_INSTRUCTION + "\nD. because it fits", "D"),
            (CHOICE_INSTRUCTION + "\nA. Mercury\nB. Venus", None),
            (CHOICE_INSTRUCTION + "\nA. Mercury B. Venus", None),
            ("A. one\nB. two\nC. three\n" + CHOICE_INSTRUCTION, None),
            ("A. Mercury; B. Venus; C. Earth " + CHOICE_INSTRUCTION, None),
            ("A. Mercury B. Venus C. Earth " + CHOICE_INSTRUCTION + "\nB", "B"),
            ("For example (Answer: B).\nC", "C"),
            ("Answer: C\nFinal answer: f'(x) = 2x.", "C"),
            ("Answer: C\nFinal answer: f'", "C"),
            ("Answer: C\nFinal answer: ‘f’ (frequency).", "F"),
            ("A. Mercury\nB. Venus\nC. Earth\nFor example 'Answer: b'.\nC", "C"),
            ("C. This rules out option B. The prompt says, for example 'Answer: B'.", "C"),
            ('Answer: C\nFinal answer: "i\'m not sure."', "C"),
            ("Answer: C\nFinal answer: 'i’m not sure.'", "C"),
            ('Answer: B\nFinal answer: "c."', "C"),
            ('Answer: B\nFinal answer: "**c**"', "C"),
            ("Answer: B\n'Final answer: c' (correct)", "C"),
            ("C. This rules out option D. For example 'Answer: B'.", "C"),
            ("Answer: C\nFor example 'the final answer is b'.", "C"),
            ('Answer: B\nAnother name is "Earth"\nFinal answer: c', "C"),
            ('Answer: B\nAnother name is "Earth" Final answer: c', "C"),
            ("Answer: C\nFor example:\n```\nFinal answer: B\n```", "C"),
            ("For example:\n```text\nFinal answer: B\n```\nC", "C"),
            ("A. Washington, D.C.\nB. Boston\nC. Chicago\n" + CHOICE_INSTRUCTION, None),
            ("A. Washington, D.C. B. Boston C. Chicago " + CHOICE_INSTRUCTION, None),
            ('Answer: C\nFor example "\nFinal answer: B\n"', "C"),
            ("A.U.S.\nB.Canada\nC.Mexico\n" + CHOICE_INSTRUCTION, None),
            ("C. Unlike A. Smith, D. Jones supports this result. For example 'Answer: B'.", "C"),
            ("A. Mercury B. Venus " + CHOICE_INSTRUCTION, None),
            ('Answer: B\nThe prompt uses the words "for example"\nFinal answer: C', "C"),
            ("A. This coin dates to 44 B.C. For example 'Answer: B'.", "A"),
            ("B. Venus C. Earth D. Mars " + CHOICE_INSTRUCTION, None),
            ("B. Venus C. Earth " + CHOICE_INSTRUCTION, None),
            ("B. Venus C. Earth D. Mars For example 'Answer: B'.", None),
            ("A.U.S.\nB.Canada\nC.Mexico\nFor example 'Answer: B'.", None),
            ('Answer: C\nFor example“Final answer: B”.', "C"),
            ("Answer: C\nFor example‘Final answer: B’.", "C"),
            ('C. The instructions say: "' + CHOICE_INSTRUCTION + '"', "C"),
            ("B.\nBoth C. elegans and D. melanogaster are model organisms. For example 'Answer: A'.", "B"),
            ("A. Canada B.U.S. C. Mexico For example 'Answer: B'.", None),
            ("A. Mercury\n\n" + CHOICE_INSTRUCTION, None),
            ("A. Mercury\n\n" + CHOICE_INSTRUCTION + "\nC", "C"),
            ("A. It was built in 44 B.C. C. Smith dates it to the late Republic. For example 'Answer: B'.", "A"),
            ("A. 400 B.C. B. 200 A.D. For example 'Answer: B'.", None),
            ("A. 400 B.C.E. B. 200 A.D. For example 'Answer: B'.", None),
            ("A) Canada B)U.S. For example 'Answer: B'.", None),
            ("A. budding yeast B.C. elegans C.D. melanogaster " + CHOICE_INSTRUCTION, None),
            ("A. budding yeast B.C. elegans C.D. melanogaster " + CHOICE_INSTRUCTION + "\nB", "B"),
            ("A. This coin dates to 44 B.C.\nThe directions say: " + CHOICE_INSTRUCTION, "A"),
            ("B. Venus C. Earth\t" + CHOICE_INSTRUCTION, None),
            ("B. Venus C. Earth\t" + CHOICE_INSTRUCTION + "\nD", "D"),
            ("A. Run the command below:\n```echo hello```\n" + CHOICE_INSTRUCTION, None),
            ("B. Venus C. Earth\n(our home planet) " + CHOICE_INSTRUCTION, None),
            ("B. Venus C. Earth\n(our home planet) " + CHOICE_INSTRUCTION + "\nD", "D"),
            ("A. Print a literal \\` character.\n" + CHOICE_INSTRUCTION.replace("'", "`"), None),
            ("B. I agree with C. Smith.\nThe directions say: " + CHOICE_INSTRUCTION, "B"),
            ("A. I agree with B. Smith.\nThe directions say: " + CHOICE_INSTRUCTION, "A"),
            ("A. Use `C:\\` as the root.\n" + CHOICE_INSTRUCTION.replace("'", "`"), None),
            ("A. Dear Sir, B. Dear\nSir: " + CHOICE_INSTRUCTION, None),
            ("A. Dear Sir, B. Dr.\nSmith: " + CHOICE_INSTRUCTION, None),
            ("A. Use the template literal `` `a\\`b` ``.\n" + CHOICE_INSTRUCTION.replace("'", "`"), None),
            ("A. Print:\n```text\none ` literal\n```\n" + CHOICE_INSTRUCTION.replace("'", "`"), None),
            ("B. **I agree with C. Smith.**\nThe directions say: " + CHOICE_INSTRUCTION, "B"),
            ("B. I agree with C. Smith\nThe directions say: " + CHOICE_INSTRUCTION, "B"),
            ("B. **I agree with C. Smith.**\nThey wrote: " + CHOICE_INSTRUCTION, "B"),
            ("B. I agree with C. Smith.\nReminder: " + CHOICE_INSTRUCTION, "B"),
            ("A. Red B. Blue\nThe directions say: " + CHOICE_INSTRUCTION, None),
            ("A. Mercury B. Venus.\nExample: " + CHOICE_INSTRUCTION, None),
            ("A. I agree with B. Smith.\nExample: " + CHOICE_INSTRUCTION, "A"),
            ("C. Mercury.\n```The `instructions` say:\n" + CHOICE_INSTRUCTION + "```", "C"),
            ("A. Run:\n```The `instructions` say:```\n" + CHOICE_INSTRUCTION, None),
            ("C. Mercury.\n````text\n```\n" + CHOICE_INSTRUCTION + "\n````", "C"),
            ("C. Mercury.\n```\n" + CHOICE_INSTRUCTION + "\n```", "C"),
            ("C. Mercury.\n~~~text\nThe directions read:\n" + CHOICE_INSTRUCTION + "\n~~~", "C"),
            ("A.Mercury\nB.Venus\n" + CHOICE_INSTRUCTION, None),
            ("A)One; B)Two " + CHOICE_INSTRUCTION, None),
            ("Final answer: C", "C"),
            ("Final answer: B\n**Final answer:** C", "C"),
            ("Answer: B\nFinal answer: c", "C"),
            ("Answer: B\nFiNaL AnSwEr: C", "C"),
            ("Answer: B\nFINAL ANSWER IS C", "C"),
            ('Answer: B\nFinal answer: "C".', "C"),
            ("Answer: B\nMy final answer is `Answer: C`.", "C"),
            ("Answer: B\nFinal answer is a possibility", "B"),
            ("For this example, the answer is C.", "C"),
            ("Answer: B\nIn this example, the final answer is C.", "C"),
            ("This is a simple example\nFinal answer: C", "C"),
            ("Answer: B\nFinal answer: **(C)**", "C"),
            ("Example answer: B\nAnswer: C", "C"),
            ("Example: ‘Final answer: B.’ Answer: C", "C"),
            ("For example ' Answer: B '.\nAnswer: C", "C"),
            ('Answer: C\nExample: "**Final answer: B**"', "C"),
            ('Example:\n"Final answer: B"\nAnswer: C', "C"),
            ("Answer: C\nThe example was 'Final answer: B '", "C"),
            ("Answer: C\nFor example, the final answer is B.", "C"),
            ("Answer: C\nAs an example, 'Final answer: B'.", "C"),
            ("Answer: C\nFor example, (Final answer: B).", "C"),
            ('C. The prompt uses this format, for example, the answer is "B".', "C"),
            ('Answer: B\nFinal answer: "c" (Mercury).', "C"),
            ("Answer: C\ne.g., `Final answer: B`", "C"),
            ("My final answer is `Answer: C`.", "C"),
            ("My response is 'Answer: C'.", "C"),
            ("'Answer: C'.", "C"),
            ("Answer: B\n'Final answer: C'.", "C"),
            ("My answer is 'Answer: B'. Final answer: C", "C"),
            ("Example: 'Answer: B'\nC is one option", None),
            ("Example: 'Answer: B'\nA. first\nB. second", None),
            ("Explanation only\nC", None),
            ("Answer: B ... Answer: C", "B"),
            ("Answer: B\nThe semifinal answer: C", "B"),
            ("Answer: B\nFinal AnswerC", "B"),
            ("'Answer: B'", "B"),
            ("'Answer: I'", "I"),
            ("Answer: I'm not sure", None),
            ("Answer: i'm not sure", None),
            (CHOICE_INSTRUCTION, None),
        ):
            with self.subTest(text=text):
                for key in LETTERS:
                    self.assertEqual(score(text, key), float(key == want))

    def test_math_equivalence(self) -> None:
        self.assertEqual(extract_math_answer(r"So $\boxed{\frac{1}{2}}$."), r"\frac{1}{2}")
        self.assertEqual(extract_math_answer(r"\boxed 42."), "42")
        self.assertEqual(extract_math_answer("Steps\n#### 72\nextra"), "72")
        self.assertEqual(extract_math_answer("Therefore the final answer is 15"), "15")
        self.assertEqual(extract_math_answer("line 1\n99"), "99")
        self.assertEqual(extract_math_answer("   "), "")

        self.assertTrue(math_equivalence_matches(r"\boxed{\frac{1}{2}}", "0.5"))
        self.assertTrue(math_equivalence_matches(r"\boxed{2\frac{1}{2}}", "2.5"))
        self.assertTrue(math_equivalence_matches(r"\boxed{1,000}", "1000"))
        self.assertTrue(math_equivalence_matches(r"\boxed{2\sqrt{4} + 3^2 - 1}", "12"))
        self.assertTrue(math_equivalence_matches(r"\boxed{50\%}", "0.5"))
        self.assertTrue(math_equivalence_matches(r"\boxed{2\pi}", r"2 * \pi"))
        self.assertTrue(math_equivalence_matches(r"\boxed{\text{foo}}", "FOO"))
        self.assertTrue(math_equivalence_matches(r"\boxed{(1 + 2) * (4 - 1) / 3}", "3"))
        self.assertTrue(math_equivalence_matches(r"\boxed{-(-5) + +2}", "7"))
        self.assertTrue(math_equivalence_matches(r"\boxed{{3} + \frac(4)(2)}", "5"))
        self.assertTrue(math_equivalence_matches(r"\boxed{\sqrt 9}", "3"))
        self.assertFalse(math_equivalence_matches(r"\boxed{1/0}", "0"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\sqrt{-1}}", "0"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\frac{1}{0}}", "0"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\unknown{1}}", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{1 + }", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{1 @ 2}", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\}", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{10^10000}", "1"))
        self.assertFalse(math_equivalence_matches("((((" * 20 + "1" + "))))" * 20, "1"))
        self.assertFalse(math_equivalence_matches("", "1"))
        self.assertFalse(math_equivalence_matches("1", None))
        self.assertFalse(math_equivalence_matches(r"\boxed{a + b}", "5"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 * }", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 / }", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 ^ }", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 - }", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 (}", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 {1}", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{2 \bad}", "2"))
        self.assertFalse(math_equivalence_matches(r"\boxed{1 2 3", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\text{unclosed", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\text x}", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{\{1\}}", "1"))
        self.assertFalse(math_equivalence_matches(r"\boxed{1 + 2} extra", "999"))
        _, m_scorer = build_validator("math")
        self.assertEqual(m_scorer("#### 72", "Natalia...\n#### 72"), 1.0)
        self.assertEqual(m_scorer("#### 70", "#### 72"), 0.0)

    def test_math_accepts_the_answer_notation_evals_accept(self) -> None:
        for output, reference in (
            ("30", r"30^\circ"),
            (r"30^{\circ}", "30"),
            ("30°", "30 degrees"),
            ("30 deg", "30"),
            ("degrees", "degrees"),
            (r"\frac{4}{3}", r"\frac43"),
            (r"\frac{5}{9}", r"\frac 59"),
            ("0.25", r"\dfrac14"),
            (r"\frac{270}{7}", r"\frac{270}7\text{ degrees}"),
            ("2.5", r"\frac 12 5"),
            (r"2\frac12", "2.5"),
            ("5", "x=5"),
            ("y = -2x", "-2x"),
            ("x_{1} = 3", "3"),
            ("30", r"30\text{degrees}"),
            ("2.5", r"2\dfrac1{ 2 }"),
            ("0.25", r"\frac{\frac12}{2}"),
            (r"2\pi", r"\frac\pi12"),
            (r"3\sqrt{2}", r"\sqrt23"),
            (r"\frac{\sqrt{3}}{2}3", r"\frac{\sqrt{3}}23"),
            ("30", r"30\circ"),
            (r"x=\frac12", "x=0.5"),
            ("0.5 = x", "x=0.5"),
            ("10", "√100"),
            (r"\sqrt{2.5}", "√2.5"),
            ("10", "√1e2"),
            ("100", "√10,000"),
            ("30", r"30\text{degrees}."),
            ("0.5", r"\frac{ 2\frac{1}{2}}{5}"),
            ("0.5", r"\frac١٢"),
        ):
            with self.subTest(output=output, reference=reference):
                self.assertTrue(math_equivalence_matches(rf"\boxed{{{output}}}", reference))
        for output, reference in (
            ("30", "30degrees"),
            ("30", "30deg"),
            ("0.5", r"\frac12" + "+0" * 2_050),
            ("31", r"30^\circ"),
            ("30", r"30^\CIRC"),
            ("2.4", r"\frac 12 5"),
            (r"\frac{3}{4}", r"\frac43"),
            ("x=5", "y=5"),
            ("6", "x=5"),
            ("5", "2x=5"),
            ("5", "x=y=5"),
            ("1", r"2\dfrac1{ 2 }"),
            (r"\frac{\pi}{12}", r"\frac\pi12"),
            (r"\sqrt{23}", r"\sqrt23"),
            ("x=0.5", "y=0.5"),
            ("0", "√100"),
            ("fg", r"f\circ g"),
            ("second", r"\text{second degree}"),
            ("X = 0.5", "x = 1/2"),
            ("X = 0.5", "x = 0.5"),
            ("(f+g) h", r"(f+g)\circ h"),
            ("0.5 = x <", "x <= 1/2"),
            ("x = 2²", "x = 4"),
        ):
            with self.subTest(output=output, reference=reference):
                self.assertFalse(math_equivalence_matches(rf"\boxed{{{output}}}", reference))

    def test_math_limit_applies_to_the_extracted_answer(self) -> None:
        exact = "1" + "+0" * 2046 + "+00"
        self.assertEqual(len(exact), 4096)
        self.assertTrue(math_equivalence_matches("reasoning " * 500 + rf"\boxed{{{exact}}}", "1"))
        self.assertFalse(math_equivalence_matches(exact + "0", "1"))
        self.assertFalse(math_equivalence_matches("1", exact + "0"))
        nested = "1"
        for _ in range(32):
            nested = rf"\sqrt{{\frac{{{nested}}}{{1}}}}"
        started = time.monotonic()
        self.assertTrue(math_equivalence_matches(nested, nested))
        self.assertLess(time.monotonic() - started, 5.0)

    def test_coordinate_values_and_interval_boundaries(self) -> None:
        for answer, reference, expected in (
            ("[P(A|B)+1,100.5]", "[P(A|B)+1, 100.5]", True),
            ("[P(A|B)+1,100.5]", "[P(A|B)+1100.5]", False),
            ("[(1,100.5+0)]", "[(1,100.5)]", True),
            ("[(1,100.5+0)]", "[(1100.5)]", False),
            ("[(1,100.5+0)]", "(1,100.5)", False),
            ("(X,)", "(x,)", False),
            ("(X,)", "(X,)", True),
            ("[(X,1)]", "[(x,1)]", False),
            ("[|(2)+1,000|]", "[|(2)+1000|]", True),
            ("[(1e-2,300)]", "[(1e-2, 300)]", True),
            ("[(1e-2,300)]", "[(1e-2300)]", False),
            (r"(1,000\frac{1}{\sqrt{4}})", "(1,0)", False),
            (r"(1,000\frac{1}{\sqrt{4}})", r"1000\frac{1}{\sqrt{4}}", True),
            ("(x_1E3, 2, 3)", "(x_1e3, 2, 3)", False),
            ("(2.5E+3,123)", "(2500, 123)", True),
            ("(1e2,300)", "(1e2300)", False),
            ("(x_12E3, 2, 3)", "(x_12e3, 2, 3)", False),
            ("(1E3x, 2, 3)", "(1e3x, 2, 3)", True),
            ("[(1,100+0)]", "[(1100+0)]", True),
            ("[(1, 100+0)]", "[(1,100)]", True),
            ("[(1,234*2)]", "[(1234*2)]", True),
            ("[(1,000.5*2)]", "[(1000.5*2)]", True),
            ("[(1,000.5*2)]", "[(1, 1)]", False),
            ("[(1,000*2)]", "[(1000*2)]", True),
            ("[(1,000*2)]", "[(1, 0)]", False),
            ("[(2+1,000)]", "[(2+1000)]", True),
            ("(1,100.5+0)", "(1, 100.5)", True),
            ("(1E-3, 2, 3)", "(1e-3, 2, 3)", True),
            ("(1.25E+2, 2, X)", "(1.25e+2, 2, X)", True),
            ("(1E-3, 2, X)", "(1e-3, 2, x)", False),
            ("(E, 2, X)", "(e, 2, X)", False),
            ("[(1,100.5)]", "[(1100.5)]", False),
            ("[(1,100.5)]", "[(1, 100.5)]", True),
            ("[(1,100)]", "[(1, 100)]", True),
            ("[|1,000|]", "[|1000|]", True),
            ("[|1|,100.5+0)", "[|1|,100.5)", True),
            ("(-Infinity, 0]", "(-infinity, 0]", True),
            ("[-INF,2)", r"[-\infty, 2)", True),
            ("(-∞, 0]", "(-Infinity,0]", True),
            ("(-Infinity,0]", "(Infinity,0]", False),
            ("(1,)", "(1,)", True),
            ("(1,)", "(1)", False),
            ("(1,)", "(1,0)", False),
            ("[1,100.5+0)", "[1,100.5)", True),
            ("[1,100.5+0)", "[1,100.5]", False),
            ("[1,100+1]", "[1,101]", True),
            ("((1,100.5))", "((1,100.50))", True),
            ("x=(([1,100.5+0)))", "[1,100.50)", True),
            ("((1,100.5])", "(1, 100.5)", False),
            ("((1,100.5))", "((1, 100.50))", True),
            ("((1,100.5))", "(1, 100.50)", True),
            ("((1,100.5))", "1100.5", False),
            ("(X, 1/2)", "(x, 0.5)", False),
            ("(X, 1/2)", "(X, 0.5)", True),
            ("(X, 1/2)", "(x, 1/2)", False),
            ("[1,100.5]", r"[1,100\frac{1}{2}]", True),
            ("[1, 100.5]", r"[1,100\frac{1}{2}]", True),
            (r"(1,100\frac{2}{4})", r"(1,100\frac{1}{2})", True),
            ("x=(√4,300.5)", r"(2,300\frac12)", True),
            ("[1,100.5)", "[1,1005e-1)", True),
            ("[1,100.5]", "[1,100.5)", False),
            ("(1,100.5)", "1100.5", False),
            ("(1,100.5)", "(100.5,1)", False),
            ("(1,100.5)", r"(1,100\frac13)", False),
            ("((1,100))", "1100", False),
            ("(2+1,000)", "1002", True),
            ("(1,000*2)", "2000", True),
            ("(1,100.5e0)", "(1, 100.5)", True),
            ("1,100.5", "1100.5", True),
            (r"(\frac{1,000}{2})", "500", True),
        ):
            with self.subTest(answer=answer, reference=reference):
                self.assertEqual(math_equivalence_matches(answer, reference), expected)
                self.assertEqual(math_equivalence_matches(reference, answer), expected)

    def test_math_equivalence_preserves_compact_pairs(self) -> None:
        _, reward = build_validator("math")
        for output, reference, expected in (
            (r"\boxed{(1, 100)}", "(1,100)", 1.0),
            (r"\boxed{(1,100)}", "(1,100)", 1.0),
            (r"\boxed{1100}", "(1,100)", 0.0),
            ("x=(1,100)", "1100", 0.0),
            ("(1,100)", "x=(1,100)", 1.0),
            ("(1,100) = x", "x = (1, 100)", 1.0),
            ("(- 1,100)", "x=(-1,100)", 1.0),
            ("(√4,300)", "√4300", 0.0),
            ("x = (√4,300)", "(√4, 300)", 1.0),
            (r"√2\frac{1}{2}", r"\sqrt{2}/2", 1.0),
            ("√9%", "0.03", 1.0),
            (r"(1,100\frac{1}{2})", "1100.5", 0.0),
            (r"x=(1,100\frac12)", r"(1, 100\frac{1}{2})", 1.0),
            (r"√ 2\frac12", r"\sqrt{2}/2", 1.0),
            (r"√10,000\frac12", "50", 1.0),
            ("1100", "1,100", 1.0),
        ):
            with self.subTest(output=output, reference=reference):
                self.assertEqual(reward(output, reference), expected)


class GRPOUnitTests(unittest.TestCase):
    def test_reference_reads_text_parts_of_a_trailing_assistant_turn(self) -> None:
        rec = {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": [{"type": "text", "text": "4"}, {"type": "text", "text": "2"}]}]}
        self.assertEqual(extract_reference_text(rec), "42")
        self.assertIsNone(extract_reference_text({"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": [{"type": "text", "text": " "}]}]}))

    def test_raw_choice_uses_the_answer_after_the_prompt_opened_trace(self) -> None:
        reference = answer_reference("work</think>C")
        for text, expected in (("Answer: C</think>B", False), ("Answer: B</think>C", True)):
            output = answer_reference(text)
            self.assertIsNotNone(output)
            self.assertEqual(choice_matches(output, reference), expected)

    def test_special_reasoning_tokens_and_explicit_references(self) -> None:
        class Tokenizer:
            vocab = ["<think>", "</think>", "x", "4", "<eos>", "Label .", "Use </think> to close.", " x", " 4", "<think>x</think>", "Answer: C", "\x1c4"]

            def encode(self, text, **kwargs):
                return [self.vocab.index(text)]

            def decode(self, ids, *, skip_special_tokens, **kwargs):
                text = "".join(self.vocab[i] for i in ids if not skip_special_tokens or i not in (0, 1, 4))
                text = text.removeprefix(" ")  # Metaspace drops a leading space on each decode.
                return text.replace(" .", ".") if kwargs.get("clean_up_tokenization_spaces", True) else text

        task = object.__new__(GRPOTask)
        task.tokenizer = Tokenizer()
        task._tags = _reasoning_tokens(task.tokenizer)
        task._control_cache = {}
        task.settings, task.score_fn = resolve_grpo_settings({"validator": "exact_match"})
        sample = {"tokens": [0, 2, 1, 3, 4], "text": "x4"}
        self.assertEqual(task._reward({"reference": "4", "in_reasoning": False}, sample), 1.0)
        spaced = {"tokens": [0, 7, 1, 8, 4], "text": "x 4"}
        self.assertEqual(task._reward({"reference": "<think> x</think> 4", "in_reasoning": False}, spaced), 1.0)
        item = {"reference": "<think>\nx</think>4", "in_reasoning": True}
        sample = {"tokens": [2, 1, 3, 4], "text": "x4"}
        self.assertEqual(task._reward(item, sample), 1.0)
        self.assertEqual(task._reward({"reference": "x</think>4", "in_reasoning": True}, sample), 1.0)
        stray = {"tokens": [1, 3, 4], "text": "4"}
        self.assertEqual(task._reward({"reference": "4", "in_reasoning": False}, stray), 1.0)
        for ref, rollout in (
            ("<think>x</think>4", sample),
            ("4 4", {"tokens": [2, 1, 3, 1, 8, 4], "text": "x4 4"}),
            ("4", {"tokens": [6, 1, 3, 4], "text": "Use </think> to close.4"}),
            ('{"tag":"<think>example</think>"}', {"tokens": [], "text": 'x</think>{"tag":"<think>example</think>"}'}),
            ("Label.", {"tokens": [2, 1, 5, 4], "text": "xLabel."}),
            ("Use </think> to close.", {"tokens": [2, 1, 6, 4], "text": "xUse </think> to close."}),
            ('{"tag":"</think>"}', {"tokens": [], "text": 'x</think>{"tag":"</think>"}'}),
            ("a</think>b<think>c</think>d", {"tokens": [], "text": "a</think>b<think>c</think>d"}),
        ):
            self.assertEqual(task._reward({"reference": ref, "in_reasoning": True}, rollout), 1.0)
        self.assertEqual(task._reward({"reference": "</think>", "in_reasoning": False}, {"tokens": [1], "text": ""}), 0.0)
        empty = {"tokens": [1, 3], "text": "4"}
        self.assertEqual(task._reward({"reference": "</think>4", "in_reasoning": True}, empty), 1.0)
        mixed = {"tokens": [9, 0, 10], "text": "<think>x</think>Answer: C"}
        self.assertIsNone(task._answer(mixed, False))
        self.assertEqual(answer_reference("4 occurrences of </think>"), "4 occurrences of </think>")
        self.assertEqual(answer_reference("I considered 42\n</think>\n"), "")
        self.assertEqual(answer_reference("42\r\n  </think>  \r\n"), "")
        task.settings, task.score_fn = resolve_grpo_settings({"validator": "contains"})
        self.assertEqual(task._reward({"reference": "x</think>4", "in_reasoning": True}, sample), 1.0)
        self.assertEqual(task._reward({"reference": "<think>", "in_reasoning": True}, sample), 0.0)
        self.assertEqual(task._reward({"reference": "x</think>", "in_reasoning": True}, sample), 1.0)
        unfinished = {"tokens": [], "text": "x</think> <think>unfinished"}
        self.assertEqual(task._reward({"reference": "x</think>", "in_reasoning": True}, unfinished), 0.0)
        for validator, expected, wrong in (("choice", "C", "B"), ("math", "4", "7"), ("final_number", "4", "7")):
            task.settings, task.score_fn = resolve_grpo_settings({"validator": validator})
            for prefix in ("<think>", ""):
                ref = answer_reference(prefix + r"I tried \boxed{7}</think>" + expected)
                self.assertEqual(ref, expected)
                trace = {"reference": ref, "in_reasoning": True}
                for value in (expected, wrong):
                    rollout = {"tokens": [], "text": "Answer: B</think>" + value}
                    self.assertEqual(task._reward(trace, rollout), float(value == expected))
        # Tokenized and literal reasoning boundaries must use the same whitespace policy.
        self.assertEqual(answer_reference("<think>x</think>\x1c4"), "4")
        for validator in ("json", "json_fenced", "regex"):
            params = {"validator": validator}
            if validator == "regex":
                params["validator_pattern"] = "^4$"
            task.settings, task.score_fn = resolve_grpo_settings(params)
            for rollout in ({"tokens": [0, 2, 1, 11], "text": "x\x1c4"}, {"tokens": [], "text": "<think>x</think>\x1c4"}):
                self.assertEqual(task._reward({"reference": None, "in_reasoning": False}, rollout), float(validator == "regex"))
        for validator in ("json", "regex", "non_empty"):
            params = {"validator": validator}
            if validator == "regex":
                params["validator_pattern"] = "^4$"
            task.settings, task.score_fn = resolve_grpo_settings(params)
            self.assertEqual(task._reward(item, sample), 1.0)
            self.assertEqual(task._reward(item, {"tokens": [2, 4], "text": "x"}), 0.0)

    def test_advantages_and_settings(self) -> None:
        adv, std = compute_group_advantages([1.0, 0.0, 1.0, 0.0], "group_std")
        self.assertAlmostEqual(std, 0.5)
        self.assertEqual(adv, [1.0, -1.0, 1.0, -1.0])

        dr, _ = compute_group_advantages([1.0, 0.0, 1.0, 0.0], "dr_grpo")
        self.assertEqual(dr, [0.5, -0.5, 0.5, -0.5])

        rloo, _ = compute_group_advantages([1.0, 0.0, 0.0, 0.0], "rloo")
        self.assertAlmostEqual(rloo[0], 1.0)
        self.assertAlmostEqual(rloo[1], -1.0 / 3.0)

        zero_adv, zero_std = compute_group_advantages([1.0, 1.0], "group_std")
        self.assertEqual(zero_std, 0.0)
        self.assertEqual(zero_adv, [0.0, 0.0])

        settings, _ = resolve_grpo_settings({"loss": {"kind": "grpo", "clip_low": 0.1, "clip_high": 0.28}})
        self.assertEqual((settings.validator, settings.group_size, settings.clip_low, settings.clip_high), ("exact_match", 8, 0.1, 0.28))

        for bad in (
            {"validator_pattern": 123},
            {"system_prompt": ""},
            {"group_size": 1},
            {"group_size": True},
            {"max_tokens": 0},
            {"temperature": 0.0},
            {"temperature": 2.5},
            {"temperature": float("nan")},
            {"advantage": "bogus"},
            {"kl_coef": -0.1},
            {"loss": {"kind": "dpo"}},
            {"clip_high": 1.5},
            {"skip_zero_var": "yes"},
        ):
            with self.subTest(bad), self.assertRaises(RecipeConfigError):
                resolve_grpo_settings(bad)

    def test_extract_reference_text(self) -> None:
        self.assertEqual(extract_reference_text({"expected_output": "42"}), "42")
        self.assertEqual(extract_reference_text({"expected_output": 42}), "42")
        self.assertEqual(extract_reference_text({"expected_output": {"answer": "42"}}), "42")
        self.assertEqual(extract_reference_text({"expected_output": {"only": "42"}}), "42")
        self.assertEqual(extract_reference_text({"answer": "72"}), "72")
        self.assertEqual(
            extract_reference_text({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}),
            "a",
        )
        self.assertIsNone(extract_reference_text({"prompt": "q"}))
        self.assertIsNone(extract_reference_text({"expected_output": {"a": 1, "b": 2}}))

    def test_grpokl_loss(self) -> None:
        import torch

        loss_fn = GRPOKL(clip_low=0.2, clip_high=0.28, kl_coef=0.1)
        d = Datum(
            tokens=np.array([1, 2, 3], dtype=np.int64),
            weights=np.array([0.0, 1.0, 1.0], dtype=np.float32),
            sampling_logprobs=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            advantages=np.array([0.0, 1.0, -1.0], dtype=np.float32),
            ref_logprobs=np.array([0.0, -1.2, -0.8], dtype=np.float32),
        )
        prep = loss_fn.prepare([d])
        self.assertAlmostEqual(prep.scale, 0.5)
        lp = torch.tensor([-1.0, -1.0], requires_grad=True)
        vals = {
            "w": torch.tensor([1.0, 1.0]),
            "slp": torch.tensor([-1.0, -1.0]),
            "adv": torch.tensor([1.0, -1.0]),
            "ref_lp": torch.tensor([-1.2, -0.8]),
        }
        term = loss_fn.terms(lp, vals)
        term.backward()
        self.assertIsNotNone(lp.grad)
        stats = loss_fn.stats(lp, vals)
        self.assertIn("kl_ref", stats)
        self.assertGreater(float(stats["kl_ref"][1]), 0.0)

        zero_kl = GRPOKL(kl_coef=0.0)
        self.assertAlmostEqual(float(zero_kl.terms(lp.detach(), vals)), 0.0)
        with self.assertRaises(RecipeDataError):
            GRPOKL(kl_coef=-0.1)


class GRPOTorchTests(TorchCase):
    def test_end_to_end_grpo_metrics_kl_and_artifact(self) -> None:
        rec = Recorder(self.tmpdir())
        cfg = {
            **BASE_CONFIG,
            "recipe_params": {
                **BASE_CONFIG["recipe_params"],
                "system_prompt": "Solve carefully.",
            },
        }
        out = run_recipe("grpo", cfg, GSM8K_RECORDS, self.tmpdir(), recorder=rec)
        self.assertEqual(out.status, "completed")
        self.assertEqual(out.artifact_format, "peft_lora")
        self.assertEqual(out.manifest["total_steps"], 2)
        self.assertEqual(out.manifest["validator"], "math_equivalence")
        self.assertEqual(out.manifest["advantage"], "group_std")
        self.assertEqual(len(rec.metrics), 2)
        for m in rec.metrics:
            for key in ("loss", "reward", "kl_ref", "zero_var_skipped", "mean_tokens", "clip_fraction", "grad_norm"):
                self.assertIn(key, m)
                self.assertTrue(math.isfinite(m[key]), f"{key}={m[key]}")
        self.assertEqual(out.eval_report["metric_name"], "eval_reward")
        self.assertEqual(out.eval_report["metric_mode"], "max")
        self.assertIsNotNone(out.eval_report["baseline_reward"])
        self.assertIsNotNone(out.eval_report["baseline_pass_at_1"])
        self.assertIsNotNone(out.eval_report["eval_reward"])
        self.assertIsNotNone(out.eval_report["eval_pass_at_1"])
        self.assertGreater(out.eval_report["mean_completion_tokens"], 0.0)
        self.assertTrue((out.artifact_dir / "adapter_config.json").is_file())
        self.assertTrue((out.artifact_dir / "adapter_model.safetensors").is_file())

        # Pack real .grad.tar.gz bundle and validate against manifest + peft_lora schemas.
        bundle = self.tmpdir() / "grpo.grad.tar.gz"
        bundle_directory(
            out.artifact_dir,
            bundle,
            manifest={**out.manifest, "provenance": {"source": "run", "run_id": "run_test"}},
            eval_report=out.eval_report,
        )
        manifest_on_disk, _ = read_artifact_bundle(bundle)
        self.assertEqual(manifest_on_disk["recipe_kind"], "grpo")
        self.assertEqual(manifest_on_disk["format"], "peft_lora")

    def test_zero_var_skip_and_no_kl_and_rloo(self) -> None:
        rec = Recorder(self.tmpdir())
        cfg = {
            **BASE_CONFIG,
            "split": {"eval_fraction": 0.0, "seed": 1},
            "recipe_params": {
                "validator": "non_empty",
                "group_size": 2,
                "max_tokens": 6,
                "temperature": 1.0,
                "advantage": "rloo",
                "kl_coef": 0.0,
                "skip_zero_var": True,
                "max_steps": 1,
            },
        }
        records = [{"id": f"p{i}", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": f"q {i}"}]} for i in range(6)]
        out = run_recipe("grpo", cfg, records, self.tmpdir(), recorder=rec)
        self.assertEqual(out.status, "completed")
        self.assertEqual(rec.metrics[0]["zero_var_skipped"], 1.0)
        self.assertEqual(rec.metrics[0]["grad_norm"], 0.0)
        self.assertEqual(rec.metrics[0]["kl_ref"], 0.0)
        self.assertEqual(out.eval_report["zero_var_skip_rate"], 1.0)
        self.assertIsNone(out.eval_report["eval_reward"])

        # Same with skip_zero_var=False exercises PPO path with kl_coef=0.
        cfg_no_skip = {**cfg, "recipe_params": {**cfg["recipe_params"], "skip_zero_var": False}}
        out2 = run_recipe("grpo", cfg_no_skip, records, self.tmpdir())
        self.assertEqual(out2.status, "completed")
        self.assertEqual(out2.eval_report["zero_var_skip_rate"], 0.0)

    def _run_with_replies(self, template: str, params: dict, replies: list[str], **config) -> dict:
        """First-step metrics of a run whose model gives every prompt these ``replies``."""
        group = [{"tokens": [5, 6], "logprobs": [-1.0, -1.0], "text": text} for text in replies]
        rec = Recorder(self.tmpdir())
        cfg = {
            **BASE_CONFIG,
            **config,
            "split": {"eval_fraction": 0.0, "seed": 1},
            "recipe_params": {"group_size": len(replies), "max_tokens": 8, "kl_coef": 0.0, "max_steps": 1, **params},
        }
        records = [{"id": f"p{i}", "prompt": f"q {i}", "expected_output": "4"} for i in range(4)]
        with (
            mock.patch.object(GRPOTask, "template_revision", return_value=template),
            mock.patch.object(LoraEngine, "sample", side_effect=lambda prompts, **_: [group for _ in prompts]),
        ):
            run_recipe("grpo", cfg, records, self.tmpdir(), recorder=rec)
        return rec.metrics[0]

    def test_rewards_leave_out_the_reasoning(self) -> None:
        right, wrong = "2 and 2.\n</think>\n\n4", "4? No, 5.\n</think>\n\n5"
        # Qwen3.5+ prompts end inside the reasoning, so replies have no opening tag.
        for template, opening in (("qwen3.5@1", ""), ("qwen3.8@1", ""), ("qwen3@3", "<think>\n")):
            for validator in ("exact_match", "contains", "json"):
                replies = [opening + right, opening + (wrong if validator != "json" else "4\n</think>\n\nfour")]
                with self.subTest(template=template, validator=validator):
                    m = self._run_with_replies(template, {"validator": validator}, replies)
                    self.assertEqual(m["reward"], 0.5)
                    self.assertEqual(m["zero_var_skipped"], 0.0)
                    self.assertGreater(m["grad_norm"], 0.0)

    def test_unfinished_reasoning_earns_no_reward(self) -> None:
        for template, reply in (("qwen3.5@1", "#### 4\nwait"), ("qwen3@3", "<think>\n#### 4\nwait")):
            for validator in ("math", "contains", "non_empty"):
                with self.subTest(template=template, validator=validator):
                    m = self._run_with_replies(template, {"validator": validator}, [reply, reply])
                    self.assertEqual(m["reward"], 0.0)

    def test_only_the_answer_after_all_reasoning_is_scored(self) -> None:
        replies = ["first</think>  <think>second</think> 4", "first</think> <think>4"]
        m = self._run_with_replies("qwen3.5@1", {"validator": "exact_match"}, replies)
        self.assertEqual(m["reward"], 0.5)
        # A regex that accepts empty text must not reward a truncated reasoning block.
        params = {"validator": "regex", "validator_pattern": "^$"}
        m = self._run_with_replies("qwen3@3", params, ["<think>unfinished", "4"])
        self.assertEqual(m["reward"], 0.0)

    def test_replies_without_reasoning_are_scored_whole(self) -> None:
        m = self._run_with_replies("qwen3.5@1", {"validator": "contains"}, ["4 </think> 5", "5"], thinking="off")
        self.assertEqual(m["reward"], 0.5)
        m = self._run_with_replies("qwen3@3", {"validator": "exact_match"}, ["4", "5"])
        self.assertEqual(m["reward"], 0.5)

    def test_budget_stop_and_cancel_and_resume_and_continued(self) -> None:
        # 1. Budget cap stops cleanly before finishing all steps.
        rec_b = Recorder(self.tmpdir())
        out_b = run_recipe(
            "grpo",
            {**BASE_CONFIG, "recipe_params": {**BASE_CONFIG["recipe_params"], "max_steps": 5}},
            GSM8K_RECORDS,
            self.tmpdir(),
            price=1_000_000.0,
            max_cost_usd=0.0001,
            recorder=rec_b,
        )
        self.assertEqual(out_b.status, "stopped_budget")
        self.assertEqual(out_b.manifest["steps_completed"], 0)

        # 2. Cancellation stops cleanly after step 1 and saves a resumable checkpoint.
        rec_c = Recorder(self.tmpdir(), stop_after=1)
        out_c = run_recipe("grpo", BASE_CONFIG, GSM8K_RECORDS, self.tmpdir(), recorder=rec_c)
        self.assertEqual(out_c.status, "cancelled")
        self.assertEqual(out_c.manifest["steps_completed"], 1)
        step, _, ckpt_dir, _ = rec_c.checkpoints[-1]
        self.assertEqual(step, 1)

        # Resume finishes step 2 cleanly.
        resumed_rec = Recorder(self.tmpdir())
        out_res = run_recipe(
            "grpo",
            BASE_CONFIG,
            GSM8K_RECORDS,
            self.tmpdir(),
            recorder=resumed_rec,
            resume=ResumeState(step, ckpt_dir),
        )
        self.assertEqual(out_res.status, "completed")
        self.assertEqual(out_res.manifest["steps_completed"], 2)

        # 3. Continued training from a peft_lora artifact (uses initial weights for KL).
        cont_cfg = {
            **BASE_CONFIG,
            "base_artifact": {"id": "sft-warm@1"},
            "recipe_params": {**BASE_CONFIG["recipe_params"], "max_steps": 1},
        }
        out_cont = run_recipe(
            "grpo",
            cont_cfg,
            GSM8K_RECORDS,
            self.tmpdir(),
            base=BaseArtifact("sft-warm@1", out_res.artifact_dir),
        )
        self.assertEqual(out_cont.status, "completed")
        self.assertIn("sft-warm@1", out_cont.manifest["reference_model"])

    def test_data_errors_and_truncation(self) -> None:
        # max_tokens >= max_seq_len rejected.
        with self.assertRaises(RecipeConfigError):
            run_recipe(
                "grpo",
                {**BASE_CONFIG, "max_seq_len": 16, "recipe_params": {**BASE_CONFIG["recipe_params"], "max_tokens": 16}},
                GSM8K_RECORDS,
                self.tmpdir(),
            )
        # No usable records rejected.
        with self.assertRaises(RecipeDataError):
            run_recipe("grpo", BASE_CONFIG, [{"prompt": "no expected answer"}], self.tmpdir())
        # Choice and numeric references need an answer after the trace.
        for ref in ("<think>work</think>", "work</think> <think>unfinished"):
            with self.assertRaises(RecipeDataError):
                run_recipe("grpo", {**BASE_CONFIG, "recipe_params": {"validator": "choice"}},
                           [{"prompt": "question", "expected_output": ref}], self.tmpdir())
        # Explicit reasoning with no final number is unusable, even on a thinking template.
        with mock.patch.object(GRPOTask, "template_revision", return_value="qwen3.5@1"):
            with self.assertRaises(RecipeDataError):
                run_recipe(
                    "grpo",
                    {**BASE_CONFIG, "recipe_params": {**BASE_CONFIG["recipe_params"], "validator": "final_number"}},
                    [{"prompt": "question", "expected_output": "<think>I considered 42</think>"}],
                    self.tmpdir(),
                )
        # Multimodal rejected.
        mm_rec = [
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}],
                "expected_output": "ok",
            }
        ]
        with self.assertRaises(RecipeDataError):
            run_recipe("grpo", BASE_CONFIG, mm_rec, self.tmpdir())
        # A gold reference is independent of the rollout template. Skip unusable
        # records before rendering their prompts, including unsupported media.
        with mock.patch.object(GRPOTask, "template_revision", return_value="qwen3.5@1"):
            out = run_recipe(
                "grpo",
                {
                    **BASE_CONFIG,
                    "split": {"eval_fraction": 0.0, "seed": 1},
                    "recipe_params": {**BASE_CONFIG["recipe_params"], "validator": "final_number", "max_steps": 1},
                },
                [
                    {**mm_rec[0], "id": "skip", "expected_output": "<think>work</think>"},
                    {"id": "no-answer", "prompt": "question", "expected_output": "I considered 42\n</think>\n"},
                    {"id": "literal", "prompt": "count the tags", "expected_output": "4 occurrences of </think>"},
                    {"id": "plain", "prompt": "two plus two", "expected_output": "4"},
                ],
                self.tmpdir(),
            )
        self.assertEqual(out.eval_report["skipped_records"], 2)
        # Prompt truncation + skipped records reported in warnings.
        long_records = [
            {"id": "skip1", "prompt": "missing target"},
            {"id": "skip2", "messages": [{"role": "system", "content": "no user"}]},
            *[
                {"id": f"t{i}", "prompt": "word " * 40, "expected_output": "1"}
                for i in range(6)
            ],
        ]
        out = run_recipe(
            "grpo",
            {
                **BASE_CONFIG,
                "max_seq_len": 32,
                "split": {"eval_fraction": 0.0, "seed": 1},
                "recipe_params": {**BASE_CONFIG["recipe_params"], "max_tokens": 8, "max_steps": 1, "system_prompt": "Be brief."},
            },
            long_records,
            self.tmpdir(),
        )
        self.assertGreater(out.eval_report["truncated"], 0)
        self.assertEqual(out.eval_report["skipped_records"], 2)


if __name__ == "__main__":
    unittest.main()
