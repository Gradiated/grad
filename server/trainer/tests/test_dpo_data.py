"""DPO preference eligibility replays the rule selected by the planner."""

from __future__ import annotations

import unittest

from grad_trainer.config import parse_train_spec
from grad_trainer.recipes.data import iter_pairs


class PreferenceRuleTests(unittest.TestCase):
    def test_saved_rules_keep_blank_strings_eligible(self) -> None:
        rows = [{"prompt": "2+2?", "chosen": "4", "rejected": "3"}]
        rows.extend({"prompt": "2+2?", "chosen": "", "rejected": "3"} for _ in range(99))
        for rule in ("auto@2", "auto@4"):
            with self.subTest(rule=rule):
                spec = parse_train_spec("dpo", {"rule_version": rule})
                dropped = [0]
                pairs = list(iter_pairs(rows, dropped, rule_version=spec.rule_version))
                self.assertEqual(len(pairs), 100)
                self.assertEqual(pairs[-1][1][0]["content"], "")
                self.assertEqual(dropped, [0])

    def test_current_rule_drops_blank_strings_but_keeps_structured_turns(self) -> None:
        spec = parse_train_spec("dpo", {"rule_version": "auto@5"})
        tool_turn = {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "calculate", "arguments": "{}"}}],
        }
        rows = [
            {"id": "empty", "prompt": "Q", "chosen": "", "rejected": "A"},
            {"id": "spaces", "prompt": "Q", "chosen": "A", "rejected": " \t\u2003"},
            {"id": "tool", "prompt": "Q", "chosen": [tool_turn], "rejected": "A"},
            {"id": "separator", "prompt": "Q", "chosen": "\x1c", "rejected": "A"},
        ]
        dropped = [0]
        pairs = list(iter_pairs(rows, dropped, rule_version=spec.rule_version))
        self.assertEqual([pair[3] for pair in pairs], ["tool", "separator"])
        self.assertEqual(pairs[0][1], [tool_turn])
        self.assertEqual(dropped, [2])
