"""Bounds on the held-out examples a run reports (run_examples.py)."""

from __future__ import annotations

import json
import unittest

from grad_trainer import run_examples as rx


def example(i: int, messages: list[dict] | None = None) -> dict:
    return {
        "id": f"e{i}",
        "record_id": f"r{i}",
        "fold": "report",
        "messages": messages if messages is not None else [{"role": "user", "content": "hi"}],
        "router": {"scores": {"a": 1.0}, "probabilities": {"a": 0.9}, "pick": "a", "oracle": "a", "quality_kept": True, "cheaper": None},
        "decision": None,
    }


class RunExamplesTests(unittest.TestCase):
    def test_small_examples_pass_through_with_defaults(self) -> None:
        out = rx.bound_examples([example(0)])
        self.assertEqual(out[0]["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual((out[0]["session_id"], out[0]["truncated"]), (None, False))

    def test_long_messages_keep_the_last_ones_end_and_the_system_prompt(self) -> None:
        messages = [{"role": "system", "content": "sys"}] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 9000} for i in range(40)
        ]
        messages[-1]["content"] = "start " + "y" * 9000 + " END"
        out = rx.bound_examples([example(0, messages)])[0]
        self.assertTrue(out["truncated"])
        self.assertEqual(len(out["messages"]), rx.MAX_MESSAGES)
        self.assertEqual(out["messages"][0], {"role": "system", "content": "sys"})
        self.assertTrue(out["messages"][-1]["content"].endswith(" END"))
        self.assertTrue(out["messages"][1]["content"].startswith("m17 "))
        self.assertLessEqual(len(json.dumps(out).encode()), rx.MAX_EXAMPLE_BYTES)

    def test_report_fits_the_servers_utf16_limits(self) -> None:
        def units(value: str) -> int:
            return len(value.encode("utf-16-le")) // 2

        row = example(0, [
            {"role": "🧮" * 39, "content": "BEGIN " + "😀" * 3000},
            {"role": "assistant", "content": "🚀" * 3000 + " END"},
        ])
        row.update(id="🧪" * 64, record_id="🎫" * 512, session_id="📝" * 512)
        bounded = rx.bound_examples([row])[0]

        self.assertLessEqual(units(bounded["id"]), 64)
        self.assertLessEqual(units(bounded["record_id"]), 512)
        self.assertLessEqual(units(bounded["session_id"]), 512)
        self.assertLessEqual(units(bounded["messages"][0]["role"]), 40)
        self.assertTrue(bounded["messages"][0]["content"].startswith("BEGIN "))
        self.assertTrue(bounded["messages"][-1]["content"].endswith(" END"))
        self.assertTrue(bounded["truncated"])
        for message in bounded["messages"]:
            self.assertLessEqual(units(message["content"]), rx.MAX_CONTENT_CHARS)

    def test_content_parts_become_text_with_media_markers(self) -> None:
        parts = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:..."}}]
        self.assertEqual(rx.message_text(parts), "look\n[image_url]")

    def test_count_and_total_size_are_capped(self) -> None:
        many = rx.bound_examples(example(i) for i in range(600))
        self.assertEqual(len(many), rx.MAX_EXAMPLES)
        big = [example(i, [{"role": "user", "content": "z" * 4000}] * 6) for i in range(400)]
        out = rx.bound_examples(big)
        self.assertLess(len(out), 400)
        self.assertLessEqual(sum(len(json.dumps(e, separators=(",", ":")).encode()) for e in out), rx.MAX_TOTAL_BYTES)

    def test_a_failing_or_missing_report_examples_sends_none(self) -> None:
        class Broken:
            def report_examples(self) -> list[dict]:
                raise RuntimeError("boom")

        class Bad:
            def report_examples(self) -> list[dict]:
                return [{"no_id": True}]

        with self.assertLogs("grad_trainer.run_examples", "WARNING"):
            self.assertEqual(rx.collect_examples(Broken()), [])
        with self.assertLogs("grad_trainer.run_examples", "WARNING"):
            self.assertEqual(rx.collect_examples(Bad()), [])
        self.assertEqual(rx.collect_examples(object()), [])
        self.assertEqual(len(rx.collect_examples(type("T", (), {"report_examples": lambda self: [example(0)]})())), 1)


if __name__ == "__main__":
    unittest.main()
