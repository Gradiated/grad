"""DPO on a tiny real Qwen3 (torch)."""

from __future__ import annotations

import json
import math

from helpers import QWEN_ID, Recorder, TorchCase, run_recipe

from grad_trainer.errors import RecipeConfigError, RecipeDataError

PAIRS = [
    {"id": f"d{i}", "prompt": f"Merge diff {i}", "chosen": "clean merged code", "rejected": "truncated code error"}
    for i in range(12)
]
TRAJECTORIES = [
    {
        "schema": "grad.trajectory/1",
        "group_id": f"g{i}",
        "role": role,
        "input": {"messages": [{"role": "user", "content": f"Question {i}"}]},
        "output": {"turns": [{"role": "assistant", "content": "good answer" if role == "chosen" else "bad answer"}]},
    }
    for i in range(6)
    for role in ("chosen", "rejected")
]
IMPLICIT = [
    {
        "id": f"u{i}",
        "chosen": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": "hello there"}],
        "rejected": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": "go away"}],
    }
    for i in range(6)
]
CONFIG = {
    "model": QWEN_ID,
    "batch_size": 6,
    "epochs": 3,
    "lr": 1e-2,
    "warmup": 0.0,
    "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
    "split": {"eval_fraction": 0.25, "seed": 3},
    "recipe_params": {"beta": 0.1},
}


class DPOMathTests(TorchCase):
    def test_sigmoid_dpo_loss_matches_hand_computed_value(self) -> None:
        import torch

        from grad_trainer.recipes.dpo import dpo_loss, resolve_beta

        loss, margin = dpo_loss(torch.tensor([-1.0]), torch.tensor([-2.0]), torch.tensor([-1.5]), torch.tensor([-1.5]), 0.1)
        self.assertAlmostEqual(float(margin), 0.1)
        self.assertAlmostEqual(float(loss), math.log1p(math.exp(-0.1)), places=6)  # 0.644396...
        loss, _ = dpo_loss(torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.5)
        self.assertAlmostEqual(float(loss), math.log(2), places=6)
        self.assertEqual(resolve_beta({}), 0.1)
        self.assertEqual(resolve_beta({"loss": {"kind": "dpo", "beta": 0.3}}), 0.3)
        self.assertEqual(resolve_beta({"loss": "sigmoid", "beta": 0.2}), 0.2)
        for bad in ({"loss": "ipo"}, {"loss": {"type": "simpo"}}, {"beta": -1}, {"beta": float("inf")}):
            with self.subTest(bad), self.assertRaises(RecipeConfigError):
                resolve_beta(bad)

    def test_pair_extraction(self) -> None:
        from grad_trainer.recipes.data import extract_pairs

        pairs, dropped = extract_pairs(
            PAIRS[:2]
            + TRAJECTORIES[:2]
            + IMPLICIT[:1]
            + [
                {"prompt": "p", "chosen": "only chosen"},
                {"prompt": "p", "chosen": "same", "rejected": "same"},
                {"messages": [{"role": "user", "content": "m"}], "chosen": "a", "rejected": "b"},
                {"schema": "grad.trajectory/1", "group_id": "lonely", "role": "chosen", "input": {"messages": []}, "output": {}},
                {"schema": "grad.trajectory/1", "role": "rejected"},
            ]
        )
        self.assertEqual(len(pairs), 5)
        self.assertEqual(dropped, 4)
        implicit = [p for p in pairs if p[3] == "u0"][0]
        self.assertEqual(implicit[0], [{"role": "user", "content": "hi 0"}])
        self.assertEqual(implicit[1], [{"role": "assistant", "content": "hello there"}])
        with self.assertRaisesRegex(RecipeDataError, "different prompts"):
            extract_pairs([TRAJECTORIES[0], {**TRAJECTORIES[1], "input": {"messages": [{"role": "user", "content": "x"}]}}])
        with self.assertRaisesRegex(RecipeDataError, "assistant turns"):
            extract_pairs([{"prompt": "p", "chosen": [{"role": "user", "content": "x"}], "rejected": "r"}])

    def test_ultrafeedback_shared_prefix_pair_extraction(self) -> None:
        from grad_trainer.recipes.data import extract_pairs

        # 1. Single-turn UltraFeedback shape (prompt: str + full-conversation chosen/rejected).
        pairs, dropped = extract_pairs(
            [
                {
                    "id": "uf-single",
                    "prompt": "Write a haiku about rain.",
                    "chosen": [
                        {"role": "user", "content": "Write a haiku about rain."},
                        {"role": "assistant", "content": "Soft drops hit the glass"},
                    ],
                    "rejected": [
                        {"role": "user", "content": "Write a haiku about rain."},
                        {"role": "assistant", "content": "Rain is wet."},
                    ],
                }
            ]
        )
        self.assertEqual(dropped, 0)
        self.assertEqual(
            pairs,
            [
                (
                    [{"role": "user", "content": "Write a haiku about rain."}],
                    [{"role": "assistant", "content": "Soft drops hit the glass"}],
                    [{"role": "assistant", "content": "Rain is wet."}],
                    "uf-single",
                )
            ],
        )

        # 2. Multi-turn UltraFeedback shape (prompt is first user turn, chosen/rejected share full prefix).
        pairs, dropped = extract_pairs(
            [
                {
                    "id": "uf-multi",
                    "prompt": "Hi",
                    "chosen": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello! How can I help?"},
                        {"role": "user", "content": "Summarize DPO."},
                        {"role": "assistant", "content": "DPO optimizes preferences directly."},
                    ],
                    "rejected": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello! How can I help?"},
                        {"role": "user", "content": "Summarize DPO."},
                        {"role": "assistant", "content": "I do not know."},
                    ],
                }
            ]
        )
        self.assertEqual(dropped, 0)
        self.assertEqual(
            pairs,
            [
                (
                    [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello! How can I help?"},
                        {"role": "user", "content": "Summarize DPO."},
                    ],
                    [{"role": "assistant", "content": "DPO optimizes preferences directly."}],
                    [{"role": "assistant", "content": "I do not know."}],
                    "uf-multi",
                )
            ],
        )

        # 3. Standard shapes: str and [assistant] completions, including shared leading assistant turn.
        pairs, dropped = extract_pairs(
            [
                {"id": "std-str", "prompt": "Q", "chosen": "Good", "rejected": "Bad"},
                {
                    "id": "std-list",
                    "prompt": [{"role": "user", "content": "Q"}],
                    "chosen": [{"role": "assistant", "content": "Step 1"}, {"role": "assistant", "content": "Good"}],
                    "rejected": [{"role": "assistant", "content": "Step 1"}, {"role": "assistant", "content": "Bad"}],
                },
            ]
        )
        self.assertEqual(dropped, 0)
        self.assertEqual(pairs[0][1], [{"role": "assistant", "content": "Good"}])
        self.assertEqual(
            pairs[1][1],
            [{"role": "assistant", "content": "Step 1"}, {"role": "assistant", "content": "Good"}],
        )

        # 4. System prompt + full conversation chosen/rejected (preserved if absent, not duplicated if present).
        pairs, dropped = extract_pairs(
            [
                {
                    "id": "sys-missing-in-conv",
                    "prompt": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Q1"},
                    ],
                    "chosen": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "Short."}],
                    "rejected": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "Very long answer."}],
                },
                {
                    "id": "sys-messages-only",
                    "messages": [{"role": "system", "content": "Be brief."}],
                    "chosen": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "Yes."}],
                    "rejected": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "No."}],
                },
                {
                    "id": "sys-already-in-conv",
                    "prompt": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Q3"},
                    ],
                    "chosen": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Q3"},
                        {"role": "assistant", "content": "A"},
                    ],
                    "rejected": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Q3"},
                        {"role": "assistant", "content": "B"},
                    ],
                },
            ]
        )
        self.assertEqual(dropped, 0)
        self.assertEqual(
            pairs[0][0],
            [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Q1"}],
        )
        self.assertEqual(
            pairs[1][0],
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Q2"}],
        )
        self.assertEqual(
            pairs[2][0],
            [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Q3"}],
        )

        # 5. Identical or empty-completion UltraFeedback rows are dropped cleanly (not crashing).
        pairs, dropped = extract_pairs(
            [
                {
                    "id": "dup-single",
                    "prompt": "Q",
                    "chosen": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Same"}],
                    "rejected": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Same"}],
                },
                {
                    "id": "dup-multi",
                    "prompt": "Q1",
                    "chosen": [
                        {"role": "user", "content": "Q1"},
                        {"role": "assistant", "content": "A1"},
                        {"role": "user", "content": "Q2"},
                        {"role": "assistant", "content": "Same"},
                    ],
                    "rejected": [
                        {"role": "user", "content": "Q1"},
                        {"role": "assistant", "content": "A1"},
                        {"role": "user", "content": "Q2"},
                        {"role": "assistant", "content": "Same"},
                    ],
                },
                {
                    "id": "empty-rej",
                    "prompt": "Q",
                    "chosen": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Good"}],
                    "rejected": [{"role": "user", "content": "Q"}],
                },
            ]
        )
        self.assertEqual(pairs, [])
        self.assertEqual(dropped, 3)

        # 6. Genuinely malformed non-shared user turns still raise RecipeDataError.
        malformed = [
            {
                "prompt": "Q1",
                "chosen": [
                    {"role": "user", "content": "Q1"},
                    {"role": "user", "content": "stray"},
                    {"role": "assistant", "content": "A"},
                ],
                "rejected": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "B"},
                ],
            },
            {
                "prompt": "Q1",
                "chosen": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "A1"},
                    {"role": "user", "content": "unshared follow-up"},
                    {"role": "assistant", "content": "A2"},
                ],
                "rejected": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "B1"},
                ],
            },
            {
                "prompt": "Q1",
                "chosen": [{"role": "user", "content": "different1"}, {"role": "assistant", "content": "A"}],
                "rejected": [{"role": "user", "content": "different2"}, {"role": "assistant", "content": "B"}],
            },
        ]
        for rec in malformed:
            with self.subTest(rec=rec), self.assertRaisesRegex(RecipeDataError, "DPO completions must be assistant turns"):
                extract_pairs([rec])


class DPOTrainingTests(TorchCase):
    def test_trains_toward_chosen_and_exports_adapter(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        from fixtures.tiny_models import ensure_tiny_models

        rec = Recorder(self.tmpdir())
        out = run_recipe("dpo", CONFIG, PAIRS + TRAJECTORIES + IMPLICIT, self.tmpdir(), recorder=rec)
        self.assertEqual((out.status, out.artifact_format), ("completed", "peft_lora"))
        first = rec.metrics[0]
        self.assertAlmostEqual(first["loss"], math.log(2), places=4)  # policy == reference at init
        self.assertAlmostEqual(first["reward_margin"], 0.0, places=5)
        self.assertGreater(rec.metrics[-1]["reward_margin"], 0.05)
        self.assertLess(rec.metrics[-1]["loss"], math.log(2))
        report = out.eval_report
        self.assertEqual(report["preference_accuracy"], 1.0)
        self.assertGreater(report["reward_margin"], 0.0)
        self.assertEqual(report["beta"], 0.1)
        self.assertEqual(report["train_pairs"] + report["eval_pairs"], 24)
        self.assertEqual(out.manifest["loss"], {"kind": "dpo", "beta": 0.1})
        config = json.loads((out.artifact_dir / "adapter_config.json").read_text())
        self.assertEqual(config["r"], 4)
        base = AutoModelForCausalLM.from_pretrained(str(ensure_tiny_models()[QWEN_ID])).eval()
        ids = torch.tensor([[2, 4, 6, 8]])
        with torch.no_grad():
            before = base(input_ids=ids).logits
            after = PeftModel.from_pretrained(base, str(out.artifact_dir)).eval()(input_ids=ids).logits
        self.assertGreater(float((after - before).abs().max()), 1e-4)

    def test_varlen_packed_micro_batches_train_like_padded_ones(self) -> None:
        from unittest import mock

        from grad_trainer.backends import torch_common as tc

        config = {**CONFIG, "epochs": 2, "micro_batch_tokens": 64}  # several micro-batches per step
        records = PAIRS + TRAJECTORIES + IMPLICIT
        padded = Recorder(self.tmpdir())
        run_recipe("dpo", config, records, self.tmpdir(), recorder=padded)
        # CPU runs the varlen attention one example at a time: the same math as CUDA's kernel.
        packed = Recorder(self.tmpdir())
        with (
            mock.patch.object(tc, "use_varlen", return_value=True),
            mock.patch.object(tc, "collate_packed", wraps=tc.collate_packed) as collate,
        ):
            out = run_recipe("dpo", config, records, self.tmpdir(), recorder=packed)
        self.assertEqual(out.status, "completed")
        self.assertTrue(collate.called and all(c.kwargs["varlen"] for c in collate.call_args_list))
        self.assertEqual(len(packed.metrics), len(padded.metrics))
        for a, b in zip(padded.metrics, packed.metrics):
            for key in ("loss", "reward_margin", "tokens"):
                self.assertAlmostEqual(a[key], b[key], places=4, msg=key)

    def test_pairs_stay_together_in_the_split(self) -> None:
        out = run_recipe("dpo", {**CONFIG, "epochs": 1, "split": {"eval_fraction": 0.5, "seed": 9}}, TRAJECTORIES, self.tmpdir())
        self.assertEqual(out.eval_report["dropped_records"], 0)
        self.assertEqual(out.eval_report["train_pairs"] + out.eval_report["eval_pairs"], 6)

    def test_errors_and_null_eval(self) -> None:
        with self.assertRaisesRegex(RecipeDataError, "preference pairs"):
            run_recipe("dpo", CONFIG, [{"prompt": "p", "chosen": "c"}], self.tmpdir())
        out = run_recipe("dpo", {**CONFIG, "epochs": 1, "split": {"eval_fraction": 0.0}}, PAIRS + [{"prompt": "x"}], self.tmpdir())
        self.assertIsNone(out.eval_report["preference_accuracy"])
        self.assertTrue(any("dropped" in w for w in out.eval_report["warnings"]))

    def test_ultrafeedback_single_and_multi_turn_dpo_trains_end_to_end(self) -> None:
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.dpo import DPOTask

        single_turn = [
            {
                "id": f"uf-s{i}",
                "prompt": f"Explain topic {i}",
                "chosen": [
                    {"role": "user", "content": f"Explain topic {i}"},
                    {"role": "assistant", "content": "clear helpful explanation"},
                ],
                "rejected": [
                    {"role": "user", "content": f"Explain topic {i}"},
                    {"role": "assistant", "content": "unhelpful nonsense"},
                ],
            }
            for i in range(6)
        ]
        multi_turn = [
            {
                "id": f"uf-m{i}",
                "prompt": f"Start chat {i}",
                "chosen": [
                    {"role": "user", "content": f"Start chat {i}"},
                    {"role": "assistant", "content": "earlier shared reply"},
                    {"role": "user", "content": "Follow up question"},
                    {"role": "assistant", "content": "clear helpful explanation"},
                ],
                "rejected": [
                    {"role": "user", "content": f"Start chat {i}"},
                    {"role": "assistant", "content": "earlier shared reply"},
                    {"role": "user", "content": "Follow up question"},
                    {"role": "assistant", "content": "unhelpful nonsense"},
                ],
            }
            for i in range(6)
        ]
        records = single_turn + multi_turn

        # Verify only the final assistant completion is trained (prompt + earlier assistant turn are masked, not duplicated).
        task = DPOTask(parse_train_spec("dpo", CONFIG), [single_turn[0], multi_turn[0]], [], self.tmpdir())
        self.assertEqual(len(task.train_pairs), 2)
        for idx, (chosen_side, _rejected_side) in enumerate(task.train_pairs):
            ids, trained = chosen_side
            full_text = task.tokenizer.decode(list(ids))
            trained_text = task.tokenizer.decode([t for t, m in zip(ids, trained) if m])
            if idx == 0:
                self.assertEqual(full_text.count("Explain topic 0"), 1)
            else:
                self.assertEqual(full_text.count("Start chat 0"), 1)
                self.assertIn("earlier shared reply", full_text)
                self.assertNotIn("earlier shared reply", trained_text)
            self.assertIn("clear helpful explanation", trained_text)

        rec = Recorder(self.tmpdir())
        out = run_recipe("dpo", CONFIG, records, self.tmpdir(), recorder=rec)
        self.assertEqual((out.status, out.artifact_format), ("completed", "peft_lora"))
        self.assertEqual(out.eval_report["dropped_records"], 0)
        self.assertEqual(out.eval_report["train_pairs"] + out.eval_report["eval_pairs"], 12)
        self.assertGreater(rec.metrics[-1]["reward_margin"], 0.05)
        self.assertLess(rec.metrics[-1]["loss"], math.log(2))
