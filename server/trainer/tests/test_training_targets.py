"""Which tokens a record trains on, for every prompt-plus-answer shape.

The cases live in ``tests/fixtures/records/training-targets.json``, which the server's planner
test reads too, so the plan counts exactly the records the trainer can train on.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helpers import QWEN_ID, TorchCase

from grad_trainer.config import parse_train_spec
from grad_trainer.errors import RecipeDataError
from grad_trainer.recipes.data import extract_pairs, record_messages

FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "records" / "training-targets.json"
CASES = json.loads(FIXTURE.read_text())["cases"]
CONFIG = {"model": QWEN_ID, "batch_size": 2, "epochs": 1, "adapter": {"kind": "lora", "rank": 4, "alpha": 8}}


def answer_text(conversation: list[dict]) -> str:
    return conversation[-1]["content"]


class TrainingTargetTests(unittest.TestCase):
    def test_each_record_trains_on_its_documented_conversation(self) -> None:
        for case in CASES:
            with self.subTest(case["name"]):
                self.assertEqual(record_messages(case["record"]), case["conversation"])

    def test_expected_output_never_synthesizes_preference_pairs(self) -> None:
        pairs, dropped = extract_pairs([c["record"] for c in CASES])
        self.assertEqual(pairs, [])
        self.assertEqual(dropped, len(CASES))


class TrainingTokenMaskTests(TorchCase):
    """The SFT and DPO tasks' rendered token masks: the prompt is context, only the answer trains."""

    def sft_task(self, records: list[dict], **config: object):
        from grad_trainer.recipes.sft import SFTTask

        return SFTTask(parse_train_spec("sft", {**CONFIG, **config}), records, [], self.tmpdir())

    def test_sft_trains_only_the_answer_with_the_prompt_as_context(self) -> None:
        usable = [c for c in CASES if c["sft_usable"]]
        task = self.sft_task([c["record"] for c in CASES])
        self.assertEqual(len(task.train_examples), len(usable))
        self.assertEqual(task.stats["skipped_no_messages"], len(CASES) - len(usable) - 1)  # "a prompt without an answer"
        self.assertEqual(task.stats["skipped_no_trained_tokens"], 1)
        for case, (ids, trained) in zip(usable, task.train_examples):
            with self.subTest(case["name"]):
                text = task.tokenizer.decode(list(ids))
                target = task.tokenizer.decode([i for i, t in zip(ids, trained) if t])
                context = task.tokenizer.decode([i for i, t in zip(ids, trained) if not t])
                expected_ans = answer_text(case["conversation"])
                if "<think>" in expected_ans:
                    self.assertIn("20 + 13 = 33", target)
                    self.assertIn("</think>", target)
                    self.assertIn("33<|im_end|>", target)
                else:
                    self.assertEqual(target.removesuffix("<|im_end|>").strip(), expected_ans)
                for message in case["conversation"][:-1]:
                    self.assertIn(message["content"], context)
                    self.assertIn(f"<|im_start|>{message['role']}", text)
        warnings = task.final_report()["warnings"]
        self.assertIn("2 records had no prompt and answer to train on and were skipped.", warnings)
        self.assertTrue(any("1 records had no trained tokens left" in w for w in warnings), warnings)

    def test_all_assistant_trains_earlier_answers_too(self) -> None:
        case = next(c for c in CASES if c["record"]["id"] == "mt")
        last = self.sft_task([case["record"]])
        every = self.sft_task([case["record"]], train_on="all_assistant")
        decode = lambda task: task.tokenizer.decode([i for i, t in zip(*task.train_examples[0]) if t])  # noqa: E731
        self.assertNotIn("First A", decode(last))
        self.assertIn("First A", decode(every))
        self.assertIn("Second A", decode(every))
        self.assertNotIn("Second Q", decode(every))

    def test_dpo_and_reward_reject_sft_records_with_expected_output(self) -> None:
        from grad_trainer.recipes.dpo import DPOTask
        from grad_trainer.recipes.reward import RewardTask

        records = [c["record"] for c in CASES]
        with self.assertRaisesRegex(RecipeDataError, "preference pairs"):
            DPOTask(parse_train_spec("dpo", CONFIG), records, [], self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "preference pairs"):
            RewardTask(parse_train_spec("reward", CONFIG), records, [], self.tmpdir())

    def test_all_skipped_error_reports_training_counts_and_recovery(self) -> None:
        records = [
            {"id": "secret-id-1", "messages": [{"role": "user", "content": "SECRET PROMPT ONE"}]},
            {"id": "secret-id-2"},
        ]
        with self.assertRaises(RecipeDataError) as raised:
            self.sft_task(records, max_seq_len=32)
        message = str(raised.exception)
        self.assertIn("at least one training record", message)
        self.assertIn("Training split tokenization (2 records, max_seq_len 32)", message)
        self.assertIn("0 usable", message)
        self.assertIn("1 with no prompt/answer", message)
        self.assertIn("1 with no trained assistant turn (missing turns)", message)
        self.assertIn("0 with all trained tokens past the sequence limit (possible truncation)", message)
        self.assertIn("0 of 2 records were longer than 32 tokens", message)
        self.assertIn("train_on='last'", message)
        self.assertIn("raise max_seq_len (recipe.max_seq_len) above 32", message)
        self.assertIn("shorten the conversations", message)
        self.assertNotIn("SECRET PROMPT ONE", message)
        self.assertNotIn("secret-id-1", message)
        self.assertNotIn("secret-id-2", message)

    def test_all_skipped_error_distinguishes_possible_truncation(self) -> None:
        records = [
            {
                "id": "secret-long",
                "messages": [
                    {"role": "user", "content": "SECRET-LONG-PROMPT " * 40},
                    {"role": "assistant", "content": "SECRET-ANSWER"},
                ],
            }
        ]
        with self.assertRaises(RecipeDataError) as raised:
            self.sft_task(records, max_seq_len=16)
        message = str(raised.exception)
        self.assertIn("Training split tokenization (1 record, max_seq_len 16)", message)
        self.assertIn("0 with no prompt/answer", message)
        self.assertIn("0 with no trained assistant turn (missing turns)", message)
        self.assertIn("1 with all trained tokens past the sequence limit (possible truncation)", message)
        self.assertIn("1 of 1 records were longer than 16 tokens and truncated", message)
        self.assertIn("raise max_seq_len (recipe.max_seq_len) above 16", message)
        self.assertNotIn("SECRET-LONG-PROMPT", message)
        self.assertNotIn("SECRET-ANSWER", message)
        self.assertNotIn("secret-long", message)

    def test_all_skipped_error_reports_only_the_training_split(self) -> None:
        train = [{"id": "train-missing", "messages": [{"role": "user", "content": "question"}]}]
        held_out = [
            {
                "id": "held-out-long",
                "messages": [
                    {"role": "user", "content": "HELD-OUT-SECRET " * 40},
                    {"role": "assistant", "content": "HELD-OUT-ANSWER"},
                ],
            }
        ]
        with self.assertRaises(RecipeDataError) as raised:
            from grad_trainer.recipes.sft import SFTTask

            SFTTask(parse_train_spec("sft", {**CONFIG, "max_seq_len": 16}), train, held_out, self.tmpdir())
        message = str(raised.exception)
        self.assertIn("Training split tokenization (1 record, max_seq_len 16)", message)
        self.assertIn("1 with no trained assistant turn (missing turns)", message)
        self.assertIn("0 with all trained tokens past the sequence limit (possible truncation)", message)
        self.assertIn("0 of 1 records were longer than 16 tokens", message)
        self.assertNotIn("HELD-OUT-SECRET", message)
        self.assertNotIn("HELD-OUT-ANSWER", message)

    def test_final_report_distinguishes_missing_turns_from_truncation(self) -> None:
        usable = next(c["record"] for c in CASES if c["record"]["id"] == "pc")
        truncated = {
            "id": "long",
            "messages": [
                {"role": "user", "content": "word " * 100},
                {"role": "assistant", "content": "answer"},
            ],
        }
        task = self.sft_task(
            [usable, truncated, {"id": "missing", "messages": [{"role": "user", "content": "q"}]}],
            max_seq_len=40,
        )
        self.assertEqual(len(task.train_examples), 1)
        self.assertEqual(task.train_stats["skipped_truncated"], 1)
        self.assertEqual(task.train_stats["skipped_no_trained_tokens"], 2)
        self.assertEqual(task.stats["skipped_truncated"], 1)
        report = task.final_report()
        self.assertEqual(report["skipped_truncated"], 1)
        self.assertTrue(any("past max_seq_len 40 (possible truncation)" in w for w in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
