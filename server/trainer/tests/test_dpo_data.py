"""DPO preference eligibility replays the rule selected by the planner."""

from __future__ import annotations

import json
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

    def test_blank_completions_after_removing_the_prompt_and_grouping(self) -> None:
        prompt = [{"role": "user", "content": "Q"}]
        blank = {"role": "assistant", "content": [{"type": "text", "text": " "}]}
        answer = {"role": "assistant", "content": "A"}
        base = {"schema": "grad.trajectory/1", "group_id": "pair", "input": {"messages": prompt}}
        rows = [
            {"chosen": prompt + [blank], "rejected": prompt + [answer]},
            {**base, "role": "chosen", "output": {"turns": [answer]}},
            {**base, "role": "rejected", "output": {"turns": [blank]}},
            {"group_id": "pair", "role": "rejected", "prompt": "unrelated"},
            {"id": "reason", "prompt": "Q", "rejected": "B",
             "chosen": [{"role": "assistant", "content": "", "reasoning_content": "think"}]},
        ]
        dropped = [0]
        self.assertEqual([p[3] for p in iter_pairs(rows, dropped, rule_version="auto@5")], ["reason"])
        self.assertEqual(dropped, [3])
        self.assertEqual(len(list(iter_pairs(rows, [0], rule_version="auto@2"))), 3)

    def test_mixed_shapes_skip_blank_pairs_and_keep_renderable_text_parts(self) -> None:
        full = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
        rows = [
            {"prompt": "Q", "chosen": "", "rejected": full},
            {"prompt": "Q", "chosen": full, "rejected": "  "},
            {"id": "numeric", "prompt": "Q", "rejected": "B",
             "chosen": [{"role": "assistant", "content": [{"type": "text", "text": 42}]}]},
        ]
        dropped = [0]
        pairs = list(iter_pairs(rows, dropped, rule_version="auto@5"))
        self.assertEqual([p[3] for p in pairs], ["numeric"])
        self.assertEqual(dropped, [2])

    def test_text_part_comparison_uses_the_rendered_value(self) -> None:
        def answer(value):
            return [{"role": "assistant", "content": [{"type": "text", "text": value}]}]

        user = {"role": "user", "content": "Q"}
        rows = [
            {"prompt": "Q", "chosen": answer(42), "rejected": answer("42")},
            {"prompt": "Q", "chosen": answer(1), "rejected": answer(1.0)},
            {"messages": [], "chosen": [user], "rejected": [user, *answer("x")]},
            {"prompt": "Q", "chosen": answer({"answer": 42}), "rejected": answer("no")},
        ]
        dropped = [0]
        pairs = list(iter_pairs(rows, dropped, rule_version="auto@5"))
        self.assertEqual(dropped, [2])
        self.assertEqual(pairs[0][1:3], (answer("1"), answer("1.0")))
        self.assertEqual(pairs[1][1], answer("{'answer': 42}"))
        self.assertEqual(rows[0]["chosen"], answer(42))
        legacy = list(iter_pairs(rows, [0], rule_version="auto@2"))
        self.assertEqual(legacy[0][1], answer(42))

    def test_text_part_scalars_keep_the_template_spelling(self) -> None:
        def answer(value):
            return [{"role": "assistant", "content": [{"type": "text", "text": value}]}]

        # Nested strings use the same escapes across Python Unicode versions.
        # Ordinary text, including a literal emoji, remains untouched.
        for value, escaped, literal in [
            (["\U0001fae9"], r"['\U0001fae9']", "['\U0001fae9']"),
            ({"é": ["水"]}, r"{'\xe9': ['\u6c34']}", "{'é': ['水']}"),
        ]:
            row = {"prompt": "Q", "chosen": answer(value), "rejected": answer(escaped)}
            self.assertEqual(list(iter_pairs([row], [0], rule_version="auto@5")), [])
            row["rejected"] = answer(literal)
            (pair,) = iter_pairs([row], [0], rule_version="auto@5")
            self.assertEqual(pair[1:3], (answer(escaped), answer(literal)))

        for value in (True, False, None, {"z": [True, None], "a": "it's a test"}):
            row = {"prompt": "Q", "chosen": answer(value), "rejected": answer(json.dumps(value))}
            (pair,) = iter_pairs([row], [0], rule_version="auto@5")
            self.assertEqual(pair[1:3], (answer(str(value)), answer(json.dumps(value))))
            row["rejected"] = answer(str(value))
            self.assertEqual(list(iter_pairs([row], [0], rule_version="auto@5")), [])

        for value, rendered in [(1e20, "1e+20"), (["\u200b", "\xad", "\U000e0001"], r"['\u200b', '\xad', '\U000e0001']")]:
            row = {"prompt": "Q", "chosen": answer(value), "rejected": answer(rendered)}
            self.assertEqual(list(iter_pairs([row], [0], rule_version="auto@5")), [])
            row["rejected"] = answer("different")
            self.assertEqual(len(list(iter_pairs([row], [0], rule_version="auto@5"))), 1)

        row = json.loads(
            '{"prompt":"Q","chosen":[{"role":"assistant","content":[{"type":"text","text":18446744073709551616}]}],'
            '"rejected":[{"role":"assistant","content":[{"type":"text","text":"18446744073709551616"}]}]}'
        )
        self.assertEqual(list(iter_pairs([row], [0], rule_version="auto@5")), [])
        row["chosen"] = answer("18446744073709551617")
        self.assertEqual(len(list(iter_pairs([row], [0], rule_version="auto@5"))), 1)

        for payload in ("[18446744073709551616]", '{"a":[-18446744073709551616,18446744073709551617]}'):
            nested = json.loads(payload)
            for x, y in ((nested, str(nested)), (str(nested), nested)):
                row = {"prompt": "Q", "chosen": answer(x), "rejected": answer(y)}
                self.assertEqual(list(iter_pairs([row], [0], rule_version="auto@5")), [])
            row["chosen"] = answer(str(nested) + " more")
            self.assertEqual(len(list(iter_pairs([row], [0], rule_version="auto@5"))), 1)

    def test_large_numbers_compare_as_part_of_the_whole_response(self) -> None:
        def answer(value, suffix):
            return [{"role": "assistant", "content": [
                {"type": "text", "text": value}, {"type": "text", "text": suffix}
            ]}]

        for token, suffix, usable in [
            ("1e20", "yes", True),
            ("100000000000000000000", "yes", False),
            ("100000000000000000000", "no", True),
        ]:
            row = {
                "prompt": "Q",
                "chosen": answer([json.loads(token)], "yes"),
                "rejected": answer("[100000000000000000000]", suffix),
            }
            self.assertEqual(bool(list(iter_pairs([row], [0], rule_version="auto@5"))), usable)

    def test_large_numbers_in_shared_turns(self) -> None:
        def answer(value):
            return {"role": "assistant", "content": [{"type": "text", "text": value}]}

        user = {"role": "user", "content": "Q"}
        digits = "[18446744073709551616]"
        row = {
            "chosen": [user, answer(json.loads(digits))],
            "rejected": [user, answer(digits), answer("extra")],
        }

        def usable():
            return bool(list(iter_pairs([row], [0], rule_version="auto@5")))

        self.assertFalse(usable())
        row["prompt"] = "Q"
        self.assertTrue(usable())
        row["chosen"].append(answer(" "))
        self.assertFalse(usable())
        row["chosen"][-1] = answer("different")
        self.assertTrue(usable())

    def test_ambiguous_promptless_row_does_not_discard_valid_pairs(self) -> None:
        def answer(value):
            return {"role": "assistant", "content": [{"type": "text", "text": value}]}

        digits = "[18446744073709551616]"
        valid = {"prompt": "Q", "chosen": "yes", "rejected": "no"}
        for number in (json.loads(digits), [float(2**64)]):
            row = {
                "chosen": [answer(number)],
                "rejected": [answer(digits), answer("extra")],
            }
            dropped = [0]
            self.assertEqual(len(list(iter_pairs([valid, row], dropped, rule_version="auto@5"))), 1)
            self.assertEqual(dropped, [1])

    def test_partial_numeric_prefix_supplies_the_prompt(self) -> None:
        def answer(value):
            return {"role": "assistant", "content": [{"type": "text", "text": value}]}

        digits = "[18446744073709551616]"
        row = {
            "chosen": [answer(json.loads(digits)), answer([1e20])],
            "rejected": [answer(digits), answer("[100000000000000000000]")],
        }
        (pair,) = iter_pairs([row], [0], rule_version="auto@5")
        self.assertEqual(pair[0], [answer(digits)])
        self.assertEqual(pair[1], [answer("[1e+20]")])
        self.assertEqual(pair[2], row["rejected"][1:])
