"""Unit tests for ContextCompactor and ToolsEnvironment(compaction=...) segment resets."""

from __future__ import annotations

import json
import unittest
from typing import Any

import _fakes  # noqa: F401

import grad
from grad import ContextCompactor, Environment, Rubric, Scorer, Task, ToolsEnvironment, Trajectory
from grad.compaction import estimate_tokens
from grad.policies import TurnRequest, TurnResult


class CompactionTests(unittest.TestCase):
    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            ContextCompactor(0)
        with self.assertRaises(ValueError):
            ContextCompactor(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ContextCompactor(100, compact_at=0.0)
        with self.assertRaises(ValueError):
            ContextCompactor(100, compact_at=1.5)
        with self.assertRaises(ValueError):
            ContextCompactor(100, keep_recent_turns=-1)
        with self.assertRaises(ValueError):
            ContextCompactor(100, max_tool_output_chars=0)
        with self.assertRaises(ValueError):
            ContextCompactor(100, strategy="invalid")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ContextCompactor(100, summarizer="not_callable")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ContextCompactor(100, token_counter="not_callable")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Environment(compaction="bad")  # type: ignore[arg-type]

    def test_estimate_tokens_handles_text_multimodal_and_tool_calls(self) -> None:
        self.assertEqual(estimate_tokens([]), 0)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this image"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "other", "value": 123},
                    "raw-string",
                    42,
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "thinking step",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "stat", "arguments": {"path": "b.py"}}},
                ],
            },
            {"role": "tool", "content": {"ok": True}, "tool_call_id": "c1"},
        ]
        count = estimate_tokens(msgs)
        self.assertGreater(count, 260)  # image adds 256 media tokens

    def test_truncate_tools_strategy_and_threshold(self) -> None:
        compactor = ContextCompactor(
            max_context_tokens=100,
            compact_at=0.8,
            keep_recent_turns=1,
            max_tool_output_chars=20,
            strategy="truncate_tools",
        )
        self.assertEqual(compactor.threshold_tokens, 80)

        short_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]
        self.assertFalse(compactor.should_compact(short_msgs))
        no_op = compactor.compact(short_msgs)
        self.assertFalse(no_op.compacted)
        self.assertEqual(no_op.messages, short_msgs)

        # Force when middle is empty -> still no compaction
        self.assertFalse(compactor.compact(short_msgs, force=True).compacted)

        big_tool = "A" * 500
        long_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "initial task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "content": big_tool, "tool_call_id": "1"},
            {"role": "tool", "content": {"short": 1}, "tool_call_id": "1b"},
            {"role": "assistant", "content": "recent assistant"},
            {"role": "tool", "content": "B" * 400, "tool_call_id": "2"},
        ]
        self.assertTrue(compactor.should_compact(long_msgs))
        res = compactor.compact(long_msgs)
        self.assertTrue(res.compacted)
        self.assertEqual(res.strategy, "truncate_tools")
        self.assertLess(res.tokens_after, res.tokens_before)
        self.assertEqual(res.messages[0]["content"], "sys")
        self.assertEqual(res.messages[1]["content"], "initial task")
        # Older tool output compacted
        self.assertIn("[compacted tool output:", res.messages[3]["content"])
        self.assertIn("480 chars omitted", res.messages[3]["content"])
        # Recent 2 turns preserved verbatim
        self.assertEqual(res.messages[-2]["content"], "recent assistant")
        self.assertEqual(res.messages[-1]["content"], "B" * 400)

        # No oversized tools in middle -> compacted=False even when forced
        no_big_tools = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u2"},
        ]
        self.assertFalse(compactor.compact(no_big_tools, force=True).compacted)

    def test_sliding_window_preserves_tool_pair_and_supports_keep_zero(self) -> None:
        compactor = ContextCompactor(
            max_context_tokens=50,
            compact_at=0.5,
            keep_recent_turns=1,
            strategy="sliding_window",
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q":"x"}'}}]},
            {"role": "tool", "content": "first result " * 30, "tool_call_id": "c1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": '{"p":"y"}'}}]},
            {"role": "tool", "content": "second result", "tool_call_id": "c2"},
        ]
        res = compactor.compact(msgs)
        self.assertTrue(res.compacted)
        self.assertEqual(res.strategy, "sliding_window")
        # Suffix must NOT open with orphaned role="tool": assistant(c2) is kept with tool(c2),
        # and compaction marker merges into prefix user message so there are no consecutive role="user" messages.
        self.assertEqual(res.messages[0]["role"], "system")
        self.assertEqual(res.messages[1]["role"], "user")
        self.assertIn("task", res.messages[1]["content"])
        self.assertIn("Conversation history compacted", res.messages[1]["content"])
        self.assertIn("search", res.messages[1]["content"])
        self.assertEqual(res.messages[2]["role"], "assistant")
        self.assertEqual(res.messages[3]["role"], "tool")

        # keep_recent_turns=0 compacts everything after prefix (merged into prefix user turn)
        c0 = ContextCompactor(max_context_tokens=20, compact_at=0.5, keep_recent_turns=0, strategy="sliding_window")
        r0 = c0.compact(msgs, force=True)
        self.assertTrue(r0.compacted)
        self.assertEqual(len(r0.messages), 2)
        self.assertIn("Conversation history compacted", r0.messages[1]["content"])

    def test_summarize_strategy_and_fallbacks(self) -> None:
        seen: list[list[dict[str, Any]]] = []

        def my_summarizer(older: list[dict[str, Any]]) -> str:
            seen.append(older)
            return "Found 3 matching rows in orders table."

        msgs: list[dict[str, Any]] = [
            {"role": "user", "content": "initial"},
            {"role": "assistant", "content": "step 1 " * 40},
            {"role": "user", "content": "obs 1 " * 40},
            {"role": "assistant", "content": "latest"},
        ]
        compactor = ContextCompactor(
            max_context_tokens=50,
            compact_at=0.5,
            keep_recent_turns=1,
            strategy="summarize",
            summarizer=my_summarizer,
            token_counter=lambda ms: sum(len(str(m.get("content", ""))) for m in ms),
        )
        res = compactor.compact(msgs)
        self.assertTrue(res.compacted)
        self.assertEqual(res.strategy, "summarize")
        self.assertEqual(len(seen), 1)
        self.assertIn("[Conversation summary]", res.messages[0]["content"])
        self.assertIn("Found 3 matching rows", res.messages[0]["content"])
        self.assertEqual(res.messages[1]["content"], "latest")

        # Raising summarizer falls back cleanly to sliding_window
        def bad_summarizer(_older: list[dict[str, Any]]) -> str:
            raise RuntimeError("LLM unavailable")

        fallback1 = ContextCompactor(max_context_tokens=50, compact_at=0.5, keep_recent_turns=1, strategy="summarize", summarizer=bad_summarizer)
        r1 = fallback1.compact(msgs, force=True)
        self.assertTrue(r1.compacted)
        self.assertEqual(r1.strategy, "sliding_window")

        # Empty / None summarizer falls back cleanly to sliding_window
        fallback2 = ContextCompactor(max_context_tokens=50, compact_at=0.5, keep_recent_turns=1, strategy="summarize", summarizer=lambda _m: "   ")
        self.assertEqual(fallback2.compact(msgs, force=True).strategy, "sliding_window")
        fallback3 = ContextCompactor(max_context_tokens=50, compact_at=0.5, keep_recent_turns=1, strategy="summarize")
        self.assertEqual(fallback3.compact(msgs, force=True).strategy, "sliding_window")

    def test_second_summarize_compaction_keeps_prior_summary(self) -> None:
        seen: list[list[dict[str, Any]]] = []

        def summarizer(older: list[dict[str, Any]]) -> str:
            seen.append(older)
            return " | ".join(str(m.get("content", "")) for m in older)

        compactor = ContextCompactor(
            max_context_tokens=50,
            compact_at=0.5,
            keep_recent_turns=1,
            strategy="summarize",
            summarizer=summarizer,
            token_counter=lambda ms: sum(len(str(m.get("content", ""))) for m in ms),
        )
        first = compactor.compact(
            [
                {"role": "user", "content": "initial task"},
                {"role": "assistant", "content": "first finding: orders table has 3 rows"},
                {"role": "assistant", "content": "latest one"},
            ],
            force=True,
        )
        self.assertTrue(first.compacted)
        self.assertIn("first finding", first.messages[0]["content"])

        second = compactor.compact(
            [
                *first.messages,
                {"role": "assistant", "content": "second finding: refunds table is empty"},
                {"role": "assistant", "content": "latest two"},
            ],
            force=True,
        )
        self.assertTrue(second.compacted)
        # The summarizer received the prior summary first, so it could fold it in,
        # and the compacted history still records the first finding.
        self.assertTrue(str(seen[-1][0]["content"]).startswith("[Conversation summary]"))
        self.assertIn("first finding", str(seen[-1][0]["content"]))
        self.assertIn("first finding", second.messages[0]["content"])
        self.assertIn("second finding", second.messages[0]["content"])
        self.assertEqual(second.messages[-1]["content"], "latest two")

        # The sliding_window fallback keeps a prior summary beside its marker.
        fallback = ContextCompactor(
            max_context_tokens=50,
            compact_at=0.5,
            keep_recent_turns=1,
            strategy="summarize",
            summarizer=lambda _m: "   ",
            token_counter=lambda ms: sum(len(str(m.get("content", ""))) for m in ms),
        )
        third = fallback.compact(
            [
                *first.messages,
                {"role": "assistant", "content": "second finding: refunds table is empty"},
                {"role": "assistant", "content": "latest two"},
            ],
            force=True,
        )
        self.assertEqual(third.strategy, "sliding_window")
        self.assertIn("first finding", third.messages[0]["content"])
        self.assertIn("Conversation history compacted", third.messages[0]["content"])

    def test_tools_environment_compaction_resets_segment_and_aligns_tokens(self) -> None:
        def fetch_blob(step: int) -> str:
            """Return a verbose payload."""
            return f"STEP-{step}:" + ("X" * 400)

        compactor = ContextCompactor(
            max_context_tokens=100,
            compact_at=0.8,
            keep_recent_turns=1,
            max_tool_output_chars=30,
            strategy="truncate_tools",
        )
        env_no_comp = ToolsEnvironment([fetch_blob], rubric=Rubric([Scorer("ok", fn=lambda t: "done" in t.text)]), max_turns=4)
        env = ToolsEnvironment(
            [fetch_blob],
            compaction=compactor,
            rubric=Rubric([Scorer("ok", fn=lambda t: "done" in t.text)]),
            max_turns=4,
            system_prompt="Use fetch_blob twice, then finish.",
        )
        self.assertNotEqual(env.fingerprint(), env_no_comp.fingerprint())

        seen_requests: list[TurnRequest] = []

        class _MultiTurnPolicy:
            label = "compact-fake@0"

            def info(self) -> dict[str, Any]:
                return {"label": self.label, "trainer_id": "trn_c", "snapshot_seq": 1, "step": 0}

            def turn(self, req: TurnRequest) -> TurnResult:
                seen_requests.append(req)
                turn_idx = sum(1 for m in req.messages if m["role"] == "assistant")
                if req.tokens is None:
                    prompt = [100 + turn_idx * 10 + i for i in range(4)]
                else:
                    prompt = list(req.tokens) + [200, 201]

                if turn_idx < 2:
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"c{turn_idx}",
                                "type": "function",
                                "function": {"name": "fetch_blob", "arguments": json.dumps({"step": turn_idx})},
                            }
                        ],
                    }
                    tokens = [10 + turn_idx, 11 + turn_idx, 999]
                else:
                    msg = {"role": "assistant", "content": "All done."}
                    tokens = [30, 31, 999]
                return TurnResult(
                    message=msg,
                    text=str(msg["content"]),
                    prompt_tokens=prompt,
                    tokens=tokens,
                    logprobs=[-0.25] * len(tokens),
                )

        groups = env.rollout_groups(_MultiTurnPolicy(), [Task(prompt="Run steps.")], group_size=2, max_tokens=64)
        traj = groups[0][0]
        self.assertEqual(traj.finish_reason, "done")
        self.assertEqual(traj.turns, 3)
        self.assertEqual(traj.reward, 1.0)
        # Compaction triggered on turn 2 -> fresh prompt render (tokens=None), new TokenSegment, resets >= 1
        self.assertGreaterEqual(traj.metrics.get("compactions", 0.0), 1.0)
        self.assertGreaterEqual(traj.metrics.get("resets", 0.0), 1.0)
        self.assertGreaterEqual(len(traj.segments), 2)

        # Every segment produces a valid token-aligned Datum with exact logprobs
        datums = grad.Datum.from_trajectory(traj, advantage=1.0)
        self.assertEqual(len(datums), len(traj.segments))
        for d in datums:
            self.assertEqual(len(d.tokens), len(d.weights))
            self.assertEqual(len(d.tokens), len(d.sampling_logprobs))
            self.assertEqual(len(d.tokens), len(d.advantages))
            self.assertEqual(d.weights[0], 0.0)
            self.assertGreater(sum(d.weights), 0.0)

        # Verify the policy actually saw a compacted tool message on turn 2 with tokens=None
        turn2_reqs = [r for r in seen_requests if sum(1 for m in r.messages if m["role"] == "assistant") == 2]
        self.assertTrue(turn2_reqs)
        self.assertTrue(all(r.tokens is None for r in turn2_reqs))
        self.assertTrue(any("[compacted tool output:" in str(m.get("content", "")) for m in turn2_reqs[0].messages))

    def test_compaction_idempotency_no_rewrap_or_length_inflation(self) -> None:
        # truncate_tools must not re-wrap already compacted messages or inflate near-limit tool outputs
        compactor = ContextCompactor(
            max_context_tokens=50,
            compact_at=0.5,
            keep_recent_turns=1,
            max_tool_output_chars=100,
            strategy="truncate_tools",
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
            {"role": "tool", "content": "X" * 300, "tool_call_id": "c1"},
            {"role": "tool", "content": "Y" * 105, "tool_call_id": "c2"},  # barely above 100: wrapping would inflate length
            {"role": "assistant", "content": "recent"},
        ]
        first = compactor.compact(msgs, force=True)
        self.assertTrue(first.compacted)
        self.assertTrue(first.messages[3]["content"].startswith("[compacted tool output: "))
        # Near-limit message was NOT inflated
        self.assertEqual(first.messages[4]["content"], "Y" * 105)
        # Second pass on already-compacted history is a no-op (no double-wrapping, no spurious reset!)
        second = compactor.compact(first.messages, force=True)
        self.assertFalse(second.compacted)
        self.assertEqual(second.messages[3]["content"], first.messages[3]["content"])

        # sliding_window and summarize are idempotent when middle is already a single compaction marker
        for strat in ("sliding_window", "summarize"):
            sw = ContextCompactor(
                max_context_tokens=30,
                compact_at=0.5,
                keep_recent_turns=1,
                strategy=strat,
                summarizer=lambda _m: "Summary text.",
            )
            r1 = sw.compact(msgs, force=True)
            self.assertTrue(r1.compacted)
            r2 = sw.compact(r1.messages, force=True)
            self.assertFalse(r2.compacted)
            self.assertEqual(r2.messages, r1.messages)


if __name__ == "__main__":
    unittest.main()
