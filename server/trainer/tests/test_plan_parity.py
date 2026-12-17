"""runs.plan against what the trainer bills: tokens within 25%, optimizer steps exactly (torch).

Each case is planned by grad-core using the development catalog, then trained on its resolved config with the tiny dev
models. The run's ``tokens_processed`` is what it bills; ``total_steps`` is what it reports.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

from helpers import BERT_ID, QWEN_ID, Recorder, TorchCase, run_recipe

REPO = Path(__file__).resolve().parents[3]
TARGET = REPO / os.environ.get("CARGO_TARGET_DIR", "target")
PLANNER = TARGET / "debug" / "examples" / "plan"

TRACES = [json.loads(line) for line in (REPO / "examples" / "support_traces.jsonl").read_text().splitlines()]
CHAT = [{**r, "id": f"r{i}"} for i, r in enumerate(TRACES)]
COT_WITH_EXPECTED = [
    {
        "id": f"cot{i}",
        "messages": [
            {"role": "user", "content": f"What is {i} + 13?"},
            {"role": "assistant", "content": f"<think>{i} + 13 = {i + 13}</think>{i + 13}"},
        ],
        "expected_output": str(i + 13),
    }
    for i in range(40)
]
PAIRS = [
    {
        "id": f"p{i}",
        "prompt": r["messages"][1]["content"],
        "chosen": r["messages"][2]["content"],
        "rejected": "Please contact support about this; we can't help with it here.",
    }
    for i, r in enumerate(TRACES)
]
ULTRAFEEDBACK_PAIRS = [
    {
        "id": f"uf{i}",
        "prompt": r["messages"][1]["content"],
        "chosen": [
            {"role": "user", "content": r["messages"][1]["content"]},
            {"role": "assistant", "content": r["messages"][2]["content"]},
        ],
        "rejected": [
            {"role": "user", "content": r["messages"][1]["content"]},
            {"role": "assistant", "content": "Please contact support about this; we can't help with it here."},
        ],
    }
    for i, r in enumerate(TRACES)
]


TRIPLETS = [
    {
        "id": f"e{i}",
        "query": r["messages"][1]["content"],
        "positive": r["messages"][2]["content"],
        "negatives": ["Please contact support about this; we can't help with it here."],
    }
    for i, r in enumerate(TRACES)
]

GRPO_RECORDS = [
    {
        "id": f"g{i}",
        "prompt": r["messages"][1]["content"],
        "expected_output": f"#### {i + 1}",
    }
    for i, r in enumerate(TRACES[:16])
]


def case(name: str, recipe: dict, records: list[dict]) -> dict:
    return {"request": {"name": name, "dataset": "fixture", "recipe": {"model": QWEN_ID, **recipe}}, "records": records}


# About 40 records at the default batch size (the trial's s-sft, s-dpo and s-router), and
# larger, multi-epoch runs.
CASES = [
    case("s-sft", {"kind": "sft"}, CHAT[:40]),
    case("sft-skipped", {"kind": "sft"}, CHAT[:16] + [{"id": f"skip{i}", "prompt": "Unanswered"} for i in range(24)]),
    case("sft-truncated", {"kind": "sft"}, CHAT[:16] + [
        {"id": f"long{i}", "prompt": "x " * 3000, "completion": "Out of context"} for i in range(24)
    ]),
    case("sft-special-tokens", {"kind": "sft", "batch_size": 1}, [
        {"id": "thought", "prompt": "<think>\n</think>\n" * 200, "completion": "A"},
        {"id": "padding", "prompt": "<|fim_pad|>" * 300, "completion": "B"},
        {"id": "system", "messages": [
            {"role": "system", "content": "<think>\n</think>\n" * 200},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "<|fim_pad|>" * 300},
        ]},
    ]),
    case("sft-reasoning-only", {"kind": "sft"}, [
        {"id": f"reason{i}", "messages": [
            {"role": "user", "content": "What is two plus two?"},
            {"role": "assistant", "content": None, "reasoning_content": "Add the numbers to get four."},
        ]} for i in range(16)
    ]),
    case("sft-cot-expected", {"kind": "sft", "thinking": "on"}, COT_WITH_EXPECTED),
    case("sft-epochs", {"kind": "sft", "epochs": 3, "batch_size": 16}, CHAT),
    case("s-dpo", {"kind": "dpo"}, PAIRS[:40]),
    case("dpo-ultrafeedback", {"kind": "dpo"}, ULTRAFEEDBACK_PAIRS[:40]),
    case("dpo-epochs", {"kind": "dpo", "epochs": 2, "batch_size": 16}, PAIRS),
    case("s-router", {"kind": "router", "rubric": "resolved"}, CHAT),
    case("reward", {"kind": "reward"}, PAIRS[:40]),
    case(
        "s-grpo",
        {
            "kind": "grpo",
            "validator": "math",
            "group_size": 2,
            "max_tokens": 12,
            "kl_coef": 0.04,
            "skip_zero_var": False,
            "batch_size": 4,
            "max_steps": 2,
        },
        GRPO_RECORDS,
    ),
]

EMBEDDING_CASE = case("embedding", {"kind": "embedding", "model": BERT_ID, "batch_size": 16, "epochs": 2}, TRIPLETS[:40])


@unittest.skipUnless(shutil.which("cargo") or PLANNER.exists(), "Rust planner unavailable")
class PlanParityTests(TorchCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if shutil.which("cargo"):
            subprocess.run(
                ["cargo", "build", "--locked", "-p", "grad-core", "--example", "plan"],
                cwd=REPO, check=True, timeout=600,
            )
        result = subprocess.run(
            [str(PLANNER)],
            input=json.dumps({"cases": CASES}),
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        cls.plans = json.loads(result.stdout)

    def test_plan_matches_billed_tokens_and_steps(self) -> None:
        for c, plan in zip(CASES, self.plans):
            name, kind = c["request"]["name"], c["request"]["recipe"]["kind"]
            with self.subTest(name):
                out = run_recipe(kind, plan["resolved_config"], c["records"], self.tmpdir())
                self.assertEqual(out.status, "completed")
                self.assertEqual(out.manifest["total_steps"], plan["estimated_steps"])
                ratio = out.tokens_processed / plan["estimated_tokens"]
                self.assertTrue(0.75 <= ratio <= 1.25, f"{name}: billed {out.tokens_processed}, planned {plan['estimated_tokens']}")
                self.assertAlmostEqual(
                    plan["estimated_cost_usd"], plan["cost_breakdown"]["train_usd"] + plan["cost_breakdown"]["eval_usd"], places=3
                )

    def test_no_surviving_target_fails_before_steps_or_checkpoints(self) -> None:
        from grad_trainer.errors import RecipeDataError

        rows = [{"prompt": "x " * 3000, "completion": "A"}]
        result = subprocess.run(
            [str(PLANNER)],
            input=json.dumps({"cases": [case("sft-over-limit", {"kind": "sft"}, rows)]}),
            cwd=REPO, capture_output=True, text=True, timeout=120, check=True,
        )
        plan = json.loads(result.stdout)[0]
        self.assertIn("Training may have no usable examples", " ".join(plan["warnings"]))
        recorder = Recorder(self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "at least one training record"):
            run_recipe("sft", plan["resolved_config"], rows, self.tmpdir(), recorder=recorder)
        self.assertEqual(recorder.metrics, [])
        self.assertEqual(recorder.checkpoints, [])

    def test_small_datasets_get_several_steps_per_epoch(self) -> None:
        small = {p["resolved_config"]["name"]: p for p in self.plans}
        for name in ("s-sft", "s-dpo"):
            plan = small[name]
            self.assertLess(plan["resolved_config"]["batch_size"], 128)
            self.assertGreaterEqual(plan["estimated_steps"], 4)
            self.assertIn("steps per epoch", plan["warnings"][-1])

    def test_embedding_plan_matches_steps_and_trained_fraction(self) -> None:
        result = subprocess.run(
            [str(PLANNER)],
            input=json.dumps({"cases": [EMBEDDING_CASE]}),
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        plan = json.loads(result.stdout)[0]
        out = run_recipe("embedding", plan["resolved_config"], EMBEDDING_CASE["records"], self.tmpdir())
        self.assertEqual(out.status, "completed")
        self.assertEqual(out.manifest["total_steps"], plan["estimated_steps"])
        self.assertEqual(plan["trained_token_fraction"], 1)


if __name__ == "__main__":
    unittest.main()
