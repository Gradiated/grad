"""GRPO recipe, deterministic validators, group advantages, and GRPOKL loss (torch)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import time
import tracemalloc
import unittest
from unittest import mock

import numpy as np

from helpers import QWEN_ID, Recorder, TorchCase, run_recipe

from grad_trainer.bundles import bundle_directory, read_artifact_bundle
from grad_trainer.errors import RecipeConfigError, RecipeDataError
from grad_trainer.losses import GRPOKL, Datum
from grad_trainer.recipes.grpo import (
    GRPOTask,
    compute_group_advantages,
    extract_reference_text,
    resolve_grpo_settings,
)
from grad_trainer.runner_types import BaseArtifact, Budget, ResumeState
from grad_trainer import validators
from grad_trainer.validators import (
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

    def test_regex_keeps_python_re_semantics(self) -> None:
        cases = [
            (r"^(\w+) \1$", "same same", "same other"),  # backreference
            (r"(?<=#### )\d+(?!\d|\.)", "#### 72", "#### 7.5"),  # lookaround
            (r"(?i)^answer:\s*[a-d]$", "ANSWER: c", "answer: e"),
            (r"(?m)^total: \d+$", "work\ntotal: 9\nend", "work total: 9 end"),
            (r"caf\u00e9|\bna\u00efve\b", "un caf\u00e9", "cafe"),
            (r"\{\s*\"ok\"\s*:\s*true\s*\}", '{ "ok": true }', '{"ok": false}'),
        ]
        for pattern, hit, miss in cases:
            _, rx = build_validator("regex", pattern)
            self.assertEqual((rx(hit, None), rx(miss, None)), (1.0, 0.0), pattern)
        # Only the first 16,384 characters are searched, as before.
        _, rx = build_validator("regex", "needle")
        self.assertEqual(rx("x" * 16_378 + "needle", None), 1.0)
        self.assertEqual(rx("x" * 16_379 + "needle", None), 0.0)
        self.assertEqual(rx("", None), 0.0)

    def _regex_helper_that(self, on_trigger: str) -> str:
        """The helper script, changed to run ``on_trigger`` instead of searching the text "trigger"."""
        changed = validators._REGEX_HELPER.replace(
            "    text = frame()\n", f"    text = frame()\n    if text == 'trigger':\n        {on_trigger}\n"
        )
        self.assertNotEqual(changed, validators._REGEX_HELPER)
        return changed

    def _once(self, action: str) -> str:
        """Helper code that runs ``action`` the first time any helper reaches it, and never again."""
        marker = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "done-once")
        return f"os.path.exists({marker!r}) or (open({marker!r}, 'w').close(), {action})"

    def _watched(self, rx: validators._BoundedRegex, helper: str | None = None) -> tuple[mock.Mock, io.StringIO]:
        """Counts helper starts and captures log lines until the test ends; optionally swaps the helper."""
        if helper is not None:
            self.enterContext(mock.patch.object(validators, "_REGEX_HELPER", helper))
        self.addCleanup(rx.close)
        logged = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(logged))
        return self.enterContext(mock.patch.object(rx, "_start", wraps=rx._start)), logged

    def _logged(self, stream: io.StringIO) -> list[dict[str, object]]:
        return [json.loads(line) for line in stream.getvalue().splitlines()]

    def test_regex_rule_1_only_cpu_blames_the_pattern(self) -> None:
        # Python re needs far longer than the age of the universe for this input. The helper is
        # ended when the search has used 1 to 2 s of CPU, however long the machine takes to give
        # it that: the wall-clock limit is out of the way here.
        rx = validators._BoundedRegex(r"(a+)+$", cpu_seconds=1, wall_seconds=3600.0)
        start, logged = self._watched(rx)
        self.assertEqual(rx("a" * 64 + "!", None), 0.0)
        self.assertEqual(rx.failed_searches, 1)
        (line,) = self._logged(logged)
        self.assertEqual((line["level"], line["validator_pattern"], line["failed_searches"]), ("warn", r"(a+)+$", 1))
        self.assertIn("used more than 1s of CPU", str(line["msg"]))

        self.assertTrue(rx.search("aaa"))  # a new helper serves the next search
        assert rx._proc is not None
        rx._proc.kill()  # a helper that ended between searches is replaced, and nothing is logged
        rx._proc.wait()
        self.assertTrue(rx.search("aaa"))
        self.assertEqual((rx.failed_searches, start.call_count, len(self._logged(logged))), (1, 3, 1))

        for _ in range(validators.REGEX_MAX_FAILED_SEARCHES - 2):
            self.assertFalse(rx.search("a" * 64 + "!"))
        with self.assertRaisesRegex(RecipeConfigError, r"\(a\+\)\+\$.*used more than 1s of CPU"):
            rx.search("a" * 64 + "!")
        self.assertIsNone(rx._inline)

    def test_regex_rule_1_running_out_of_memory_also_counts(self) -> None:
        rx = validators._BoundedRegex("g", wall_seconds=3600.0)
        start, logged = self._watched(rx, self._regex_helper_that(f"os._exit({validators._REGEX_HELPER_MEMORY_EXIT})"))
        self.assertTrue(rx.search("gg"))
        self.assertFalse(rx.search("trigger"))  # counted, and not sent to another helper
        self.assertEqual((rx.failed_searches, start.call_count), (1, 1))
        self.assertIn("ran out of memory", str(self._logged(logged)[0]["msg"]))

    def test_regex_rule_2_helper_without_room_for_its_cpu_allowance_is_started_again(self) -> None:
        # As when a long-lived helper has used CPU up to a hard limit it inherited.
        rx = validators._BoundedRegex("g", wall_seconds=3600.0)
        restart = self._once(f"os._exit({validators._REGEX_HELPER_RESTART_EXIT})")
        start, logged = self._watched(rx, self._regex_helper_that(restart))
        self.assertTrue(rx.search("trigger"))  # the new helper searched it: "g" is in it
        self.assertEqual((rx.failed_searches, start.call_count, rx._inline), (0, 2, None))
        self.assertEqual(self._logged(logged), [])

    def test_regex_rule_2_hard_cpu_limit_too_low_for_any_helper_means_in_process_search(self) -> None:
        import resource

        real_popen = validators.subprocess.Popen

        def popen_under_hard_cpu_limit(*args: object, **kwargs: object) -> object:
            return real_popen(*args, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CPU, (2, 2)), **kwargs)  # type: ignore[call-overload]

        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if hard != resource.RLIM_INFINITY and hard < 2:
            self.skipTest("this process's own CPU limit is too low")
        rx = validators._BoundedRegex("g", wall_seconds=3600.0)
        start, logged = self._watched(rx)
        with mock.patch.object(validators.subprocess, "Popen", popen_under_hard_cpu_limit):
            self.assertTrue(rx.search("gg"))  # neither helper searched it; this process did
        self.assertEqual((rx.failed_searches, start.call_count, rx._proc), (0, 2, None))
        self.assertIsNotNone(rx._inline)
        (line,) = self._logged(logged)
        self.assertIn("cannot allow itself 2s of CPU", str(line["msg"]))

    def test_regex_rule_3_out_of_wall_clock_time_scores_zero_uncounted_and_is_not_retried(self) -> None:
        # A helper that sleeps looks like one the host gave no CPU: time passes, none of it used.
        rx = validators._BoundedRegex("g", wall_seconds=0.5)
        start, logged = self._watched(rx, self._regex_helper_that("time.sleep(3600)"))
        for count in range(1, validators.REGEX_MAX_FAILED_SEARCHES + 2):
            self.assertFalse(rx.search("trigger"))  # never raises, however often
            self.assertEqual((rx.failed_searches, start.call_count, rx._proc), (0, count, None))
        lines = self._logged(logged)
        self.assertEqual(len(lines), validators.REGEX_MAX_FAILED_SEARCHES + 1)
        self.assertIn("host is short of CPU; scored as no match, not counted", str(lines[0]["msg"]))
        self.assertIsNone(rx._inline)

    def test_regex_rule_4_output_is_searched_once_more_when_the_helper_ended_for_another_reason(self) -> None:
        rx = validators._BoundedRegex("g", wall_seconds=3600.0)
        start, logged = self._watched(rx, self._regex_helper_that(self._once("os.kill(os.getpid(), 9)")))
        self.assertTrue(rx.search("trigger"))  # killed from outside once; the output does match
        self.assertEqual((rx.failed_searches, start.call_count, rx._inline), (0, 2, None))
        (line,) = self._logged(logged)
        self.assertEqual(line["exit_code"], -9)
        self.assertIn("searching the output once more", str(line["msg"]))

    def test_regex_rule_4_output_that_ends_two_helpers_scores_zero_and_never_goes_in_process(self) -> None:
        rx = validators._BoundedRegex("g", wall_seconds=3600.0)
        start, logged = self._watched(rx, self._regex_helper_that("os._exit(3)"))
        self.assertFalse(rx.search("trigger"))  # 0, though "g" is in it
        self.assertEqual((rx.failed_searches, rx.killed_outputs, start.call_count, rx._inline), (0, 1, 2, None))
        self.assertTrue(rx.search("gg"))  # later outputs still get a helper, and its limit
        self.assertEqual((start.call_count, rx._inline), (3, None))
        self.assertIsNotNone(rx._proc)
        lines = self._logged(logged)
        self.assertEqual([line.get("exit_code") for line in lines], [3, 3])
        self.assertIn("scored as no match", str(lines[1]["msg"]))

        for count in range(2, validators.REGEX_MAX_KILLED_OUTPUTS):
            self.assertFalse(rx.search("trigger"))
            self.assertEqual(rx.killed_outputs, count)
        with self.assertRaisesRegex(RuntimeError, r"keeps being killed.*5 model outputs.*'g'.*exit status 3") as raised:
            rx.search("trigger")
        self.assertNotIsInstance(raised.exception, RecipeConfigError)
        self.assertEqual((rx.failed_searches, rx._inline), (0, None))

    def test_regex_helper_gets_no_secrets_and_leaves_no_core_file(self) -> None:
        probe = "reply(b'1' if 'GRAD_WORKER_TOKEN' in os.environ or 'PATH' not in os.environ else b'0'); continue"
        rx = validators._BoundedRegex("g", wall_seconds=3600.0)
        self.enterContext(mock.patch.dict(os.environ, {"GRAD_WORKER_TOKEN": "gradwt_not_for_the_helper", "PATH": os.environ.get("PATH", "/usr/bin")}))
        self._watched(rx, self._regex_helper_that(probe))
        self.assertFalse(rx.search("trigger"))  # the token is not in its environment; PATH is
        rx.close()
        if sys.platform == "linux":
            limits = "ctypes.CDLL(None).prctl(3) == 0 and resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)"
            self.enterContext(mock.patch.object(validators, "_REGEX_HELPER", self._regex_helper_that(f"reply(b'1' if {limits} else b'0'); continue")))
            self.assertTrue(rx.search("trigger"))  # not dumpable, and no core file allowed

    def test_regex_rule_5_helper_that_cannot_be_started_means_in_process_search_for_good(self) -> None:
        for broken, reason in (
            (mock.patch.object(validators.subprocess, "Popen", side_effect=OSError(11, "Resource temporarily unavailable")), "could not be started"),
            (mock.patch.object(validators, "_REGEX_HELPER", "raise SystemExit(4)"), "ended before it was ready"),
            (mock.patch.object(validators, "_REGEX_HELPER", "import time; time.sleep(3600)"), "was not ready in 0.5s"),
        ):
            rx = validators._BoundedRegex(r"####\s*(\d+)(?!\d)", wall_seconds=3600.0)
            logged = io.StringIO()
            with (
                mock.patch.object(validators, "_REGEX_HELPER_READY_SECONDS", 0.5),
                mock.patch.object(rx, "_start", wraps=rx._start) as start,
                contextlib.redirect_stdout(logged),
            ):
                with broken:
                    self.assertEqual(rx("Work\n#### 72", None), 1.0)
                    self.assertEqual(rx("no match", None), 0.0)
                    self.assertEqual(rx("x" * 16_379 + "#### 1", None), 0.0)
                self.assertEqual(rx("#### 5", None), 1.0)  # and it stays that way once the cause is gone
                self.assertEqual((rx.failed_searches, start.call_count, rx._proc), (0, 1, None))
            (line,) = self._logged(logged)
            self.assertEqual(line["level"], "warn")
            self.assertIn(reason, str(line["msg"]))
            self.assertIn("WITHOUT A TIME LIMIT", str(line["msg"]))

    def test_regex_helper_works_on_descriptors_above_1023(self) -> None:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and hard < 1100:
            self.skipTest("the open-file hard limit is below 1100")
        if soft != resource.RLIM_INFINITY and soft < 1100:
            resource.setrlimit(resource.RLIMIT_NOFILE, (1100, hard))
            self.addCleanup(resource.setrlimit, resource.RLIMIT_NOFILE, (soft, hard))
        held = [os.open(os.devnull, os.O_RDONLY)]
        self.addCleanup(lambda: [os.close(fd) for fd in held])
        while held[-1] < 1030:
            held.append(os.dup(held[0]))
        rx = validators._BoundedRegex(r"####\s*\d+", wall_seconds=3600.0)
        self.addCleanup(rx.close)
        self.assertTrue(rx.search("#### 72"))
        assert rx._proc is not None and rx._proc.stdin is not None and rx._proc.stdout is not None
        self.assertGreaterEqual(min(rx._proc.stdin.fileno(), rx._proc.stdout.fileno()), 1024)
        self.assertFalse(rx.search("x" * 16_384))

    def test_closing_the_task_ends_the_regex_helper(self) -> None:
        _, rx = build_validator("regex", "a")
        assert isinstance(rx, validators._BoundedRegex)
        self.assertEqual(rx("a", None), 1.0)
        helper = rx._proc
        assert helper is not None
        task = GRPOTask.__new__(GRPOTask)
        task.score_fn = rx
        task.engine = mock.Mock()
        task.close()
        self.assertIsNone(rx._proc)
        self.assertIsNotNone(helper.returncode)
        task.engine.close.assert_called_once_with()
        self.assertEqual(rx("a", None), 1.0)  # a later search starts a new helper
        rx.close()
        rx.close()
        self.assertIsNone(rx._proc)

        _, exact = build_validator("exact_match")
        task.score_fn = exact  # scorers without a helper have nothing to close
        task.close()

    def test_adversarial_answers_score_in_linear_time(self) -> None:
        started = time.monotonic()
        # 112,000 characters of unclosed \\boxed{ groups took 52 s: each one rescanned the rest.
        unclosed = "\\boxed{" * 16_000
        self.assertFalse(math_equivalence_matches("1", unclosed))
        self.assertFalse(math_equivalence_matches(unclosed, "1"))
        self.assertTrue(math_equivalence_matches(unclosed + "\\boxed{7}", "7"))
        self.assertEqual(extract_math_answer("\\boxed" * 100_000), "\\boxed")
        self.assertEqual(extract_math_answer("\\boxed{3} " + "\\boxed ... " * 50_000), "3")
        # 2,000 asterisks after "Answer" took 20 s, and the time grew with the cube of the count.
        self.assertFalse(choice_matches("Answer" + "*" * 50_000 + "!", "A"))
        self.assertFalse(choice_matches("Answer" + " " * 50_000 + "!", "A"))
        self.assertTrue(choice_matches("Answer" + "*" * 50_000 + " " * 50_000 + ":**" + " " * 50_000 + "**B", "B"))
        self.assertTrue(math_equivalence_matches("\\boxed{" + "1+" * 100_000 + "1}", "100001"))
        self.assertEqual(extract_math_answer("\\boxed{2} " + "{" * 500_000), "2")
        self.assertEqual(extract_math_answer("\\boxed{" + "{" * 100_000 + "}" * 100_000 + "} \\boxed{"), "{" * 100_000 + "}" * 100_000)
        # A very loose ceiling: before the fix this took hours.
        self.assertLess(time.monotonic() - started, 300.0)

    def test_boxed_extraction_keeps_no_per_group_state(self) -> None:
        closed = "".join(f"\\boxed{{{i % 10}}} " for i in range(200_000))  # 1.8 MB
        unclosed = "\\boxed{" * 200_000 + "\\boxed{8} \\boxed ." * 2  # 1.4 MB
        nested = "\\boxed{" * 200_000 + "9" + "}" * 200_000
        for text, want in ((closed, "9"), (unclosed, "8"), (nested, "9")):
            tracemalloc.start()
            try:
                got = validators._extract_last_boxed(text)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual(got, want)
            self.assertLess(peak, 256 * 1024, f"{peak} bytes for {len(text)} characters")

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


class GRPOUnitTests(unittest.TestCase):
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
        # Multimodal rejected.
        mm_rec = [
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}],
                "expected_output": "ok",
            }
        ]
        with self.assertRaises(RecipeDataError):
            run_recipe("grpo", BASE_CONFIG, mm_rec, self.tmpdir())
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
