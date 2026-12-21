"""Chat template rendering, loss masks and parity with the upstream Qwen3 chat template."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helpers import TorchCase

from grad_trainer.errors import RecipeConfigError, RecipeDataError
from grad_trainer.recipes.data import prompt_key, prompt_messages
from grad_trainer.templates import message_text, render_chat, tokenize_rendered, tokenize_rendered_batch

MULTI_TURN = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "First Q"},
    {"role": "assistant", "content": "<think>plan 1</think>First A"},
    {"role": "user", "content": "Second Q"},
    {"role": "assistant", "content": "<think>\nplan 2\n</think>\n\nSecond A"},
]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
TOOL_TRACE = [
    {"role": "user", "content": "Weather in Paris?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
    },
    {"role": "tool", "content": "sunny"},
    {"role": "tool", "content": "22C"},
    {"role": "assistant", "content": "Sunny and 22C.", "tool_calls": [{"name": "log", "arguments": "{\"ok\": true}"}]},
]


def trained(messages, **kwargs):
    return [s.text for s in render_chat(messages, **kwargs).segments if s.trained]


class RenderTests(unittest.TestCase):
    def test_last_turn_trains_reasoning_and_answer_only(self) -> None:
        self.assertEqual(trained(MULTI_TURN), ["<think>\nplan 2\n</think>\n\n", "Second A<|im_end|>"])
        text = render_chat(MULTI_TURN).text
        self.assertNotIn("plan 1", text)  # earlier reasoning stripped, as upstream
        self.assertTrue(text.startswith("<|im_start|>system\nBe brief.<|im_end|>\n"))

    def test_target_without_reasoning_masks_the_empty_think_block(self) -> None:
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        rendered = render_chat(msgs)
        self.assertIn("<think>\n\n</think>\n\nhello", rendered.text)
        self.assertEqual(trained(msgs), ["hello<|im_end|>"])
        self.assertEqual(trained(msgs, thinking="off"), ["hello<|im_end|>"])

    def test_all_assistant_and_preserve_thinking(self) -> None:
        spans = trained(MULTI_TURN, train_on="all_assistant")
        self.assertEqual(spans[0], "First A<|im_end|>")
        kept = trained(MULTI_TURN, train_on="all_assistant", preserve_thinking=True)
        self.assertEqual(kept[0], "<think>\nplan 1\n</think>\n\n")

    def test_thinking_conflicts_fail_with_record_id(self) -> None:
        with self.assertRaisesRegex(RecipeDataError, "rec-9.*thinking='off'"):
            render_chat(MULTI_TURN, thinking="off", record_id="rec-9")
        with self.assertRaisesRegex(RecipeDataError, "thinking='on'"):
            render_chat([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], thinking="on")
        with self.assertRaisesRegex(RecipeConfigError, "not supported"):
            render_chat(MULTI_TURN, thinking="high")

    def test_untrained_turns_are_not_validated(self) -> None:
        msgs = [*MULTI_TURN[:3], {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        self.assertEqual(trained(msgs, thinking="off"), ["a<|im_end|>"])

    def test_tool_calls_and_tool_responses(self) -> None:
        rendered = render_chat(TOOL_TRACE, tools=TOOLS, train_on="all_assistant")
        spans = [s.text for s in rendered.segments if s.trained]
        self.assertEqual(
            spans[0], '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>'
        )
        self.assertIn('Sunny and 22C.\n<tool_call>\n{"name": "log", "arguments": {"ok": true}}\n</tool_call>', spans[-1])
        self.assertIn("<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\n22C\n</tool_response><|im_end|>", rendered.text)
        self.assertIn("# Tools", rendered.text)
        self.assertFalse(any("tool_response" in s for s in spans))

    def test_message_train_flag(self) -> None:
        msgs = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1", "train": True},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2", "train": False},
        ]
        self.assertEqual(trained(msgs), ["a1<|im_end|>"])
        with self.assertRaisesRegex(RecipeDataError, "only assistant"):
            render_chat([{"role": "user", "content": "u", "train": True}])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(RecipeDataError):
            render_chat([])
        with self.assertRaises(RecipeDataError):
            render_chat([{"role": "robot", "content": "x"}])
        with self.assertRaises(RecipeConfigError):
            render_chat(MULTI_TURN, template_revision="bge@1")
        with self.assertRaises(RecipeDataError):
            render_chat([{"role": "assistant", "content": "", "tool_calls": ["bad"]}])

    def test_generation_prompt_and_helpers(self) -> None:
        rendered = render_chat([{"role": "user", "content": "q"}], add_generation_prompt=True, enable_thinking=False)
        self.assertTrue(rendered.text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(rendered.trained_text, "")
        self.assertEqual(message_text([{"type": "text", "text": "a"}, "b", 3]), "ab")
        self.assertEqual(message_text(None), "")
        self.assertEqual(message_text(5), "5")

    def test_qwen3_preserve_thinking_keeps_empty_think_block_under_thinking_off(self) -> None:
        from grad_trainer.templates import render_continuation

        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]
        rendered = render_chat(
            [{**m, "train": False} for m in msgs],
            thinking="off",
            preserve_thinking=True,
            add_generation_prompt=True,
            enable_thinking=False,
            template_revision="qwen3@3",
        )
        self.assertIn("<|im_start|>assistant\n<think>\n\n</think>\n\na1<|im_end|>\n", rendered.text)

        # Turn-2 continuation under thinking='off' + preserve_thinking=True stays single-segment (reset=False)
        from transformers import AutoTokenizer

        from fixtures.tiny_models import QWEN_ID, ensure_tiny_models

        tok = AutoTokenizer.from_pretrained(str(ensure_tiny_models()[QWEN_ID]))
        turn1_prompt = render_chat(
            [{"role": "user", "content": "q1"}],
            thinking="off",
            add_generation_prompt=True,
            enable_thinking=False,
            template_revision="qwen3@3",
        ).text
        prefix = tok(turn1_prompt + "a1<|im_end|>", add_special_tokens=False)["input_ids"]
        cont_tokens, reset = render_continuation(
            tok, prefix, msgs, template_revision="qwen3@3", thinking="off", preserve_thinking=True
        )
        self.assertFalse(reset)
        self.assertEqual(cont_tokens[: len(prefix)], prefix)

    def test_qwen3_multiturn_tool_calls_reuse_prefix_turns_1_to_5(self) -> None:
        """Real Qwen3 multi-turn tool calls across turns 1->5 must keep reset=False for both
        preserve_thinking=True and False, thinking='auto' and 'off', and realistic formatting
        variations (empty <think>, compact/reordered JSON args, single newline after </think>,
        trailing newline before <|im_end|>, and client-omitted reasoning_content)."""
        from transformers import AutoTokenizer

        from fixtures.tiny_models import QWEN_ID, ensure_tiny_models
        from grad_trainer.templates import parse_assistant, render_continuation

        tok = AutoTokenizer.from_pretrained(str(ensure_tiny_models()[QWEN_ID]))
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                        "required": ["a", "b"],
                    },
                },
            }
        ]
        raw_outputs_auto = [
            '<think>\n\n</think>\n\n<tool_call>\n{"name": "calc", "arguments": {"a": 1, "b": 2}}\n</tool_call><|im_end|>',
            '<think>\nNext step\n</think>\n<tool_call>\n{"name":"calc","arguments":{"b":4,"a":3}}\n</tool_call>\n<|im_end|>',
            '<think>\nStep 3\n</think>\n\n<tool_call>\n{"name": "calc", "arguments": {"a": 5, "b": 6}}\n</tool_call><|im_end|>',
            '<think>\nStep 4\n</think>\n\n<tool_call>{"name": "calc", "arguments": {"a": 7, "b": 8}}</tool_call><|im_end|>',
        ]
        raw_outputs_off = [
            '<tool_call>\n{"name": "calc", "arguments": {"a": 1, "b": 2}}\n</tool_call><|im_end|>',
            '<tool_call>\n{"name":"calc","arguments":{"b":4,"a":3}}\n</tool_call>\n<|im_end|>',
            '<tool_call>\n{"name": "calc", "arguments": {"a": 5, "b": 6}}\n</tool_call><|im_end|>',
            '<tool_call>{"name": "calc", "arguments": {"a": 7, "b": 8}}</tool_call><|im_end|>',
        ]
        for thinking, outputs in (("auto", raw_outputs_auto), ("off", raw_outputs_off)):
            for preserve_thinking in (False, True):
                for drop_reasoning in (False, True):
                    with self.subTest(
                        thinking=thinking,
                        preserve_thinking=preserve_thinking,
                        drop_reasoning=drop_reasoning,
                    ):
                        messages: list[dict] = [
                            {"role": "system", "content": "Use calc."},
                            {"role": "user", "content": "Compute 4 sums."},
                        ]
                        prompt_text = render_chat(
                            messages,
                            tools=tools,
                            thinking=thinking,
                            preserve_thinking=preserve_thinking,
                            add_generation_prompt=True,
                            enable_thinking=thinking != "off",
                            template_revision="qwen3@3",
                        ).text
                        prefix = list(tok(prompt_text, add_special_tokens=False)["input_ids"])
                        for turn, raw in enumerate(outputs, start=1):
                            sampled = list(tok(raw, add_special_tokens=False)["input_ids"])
                            prefix = prefix + sampled
                            msg, ok = parse_assistant(raw, "qwen3@3", tools)
                            self.assertTrue(ok, raw)
                            # Simulate OpenAI/Anthropic/TS clients re-serializing JSON args & optionally dropping reasoning.
                            echoed = dict(msg)
                            if drop_reasoning:
                                echoed.pop("reasoning_content", None)
                            echoed["tool_calls"] = [
                                {
                                    **tc,
                                    "function": {
                                        "name": tc["function"]["name"],
                                        "arguments": json.dumps(
                                            json.loads(tc["function"]["arguments"]),
                                            sort_keys=True,
                                        ),
                                    },
                                }
                                for tc in msg.get("tool_calls", [])
                            ]
                            messages.append(echoed)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": echoed["tool_calls"][0]["id"],
                                    "content": str(turn * 10),
                                }
                            )
                            next_tokens, reset = render_continuation(
                                tok,
                                prefix,
                                messages,
                                template_revision="qwen3@3",
                                tools=tools,
                                thinking=thinking,
                                preserve_thinking=preserve_thinking,
                            )
                            self.assertFalse(reset, f"unexpected reset on turn {turn + 1}")
                            self.assertEqual(next_tokens[: len(prefix)], prefix)
                            prefix = next_tokens

        # History mutation / compaction MUST still trigger reset=True.
        mutated = [
            {"role": "system", "content": "Use calc."},
            {"role": "user", "content": "DIFFERENT USER MESSAGE"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "calc", "arguments": '{"a": 1, "b": 2}'}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": "10"},
        ]
        prompt0 = render_chat(
            [{"role": "system", "content": "Use calc."}, {"role": "user", "content": "Original"}],
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=True,
            template_revision="qwen3@3",
        ).text
        prefix0 = list(tok(prompt0 + raw_outputs_auto[0], add_special_tokens=False)["input_ids"])
        _, did_reset = render_continuation(
            tok,
            prefix0,
            mutated,
            template_revision="qwen3@3",
            tools=tools,
            thinking="auto",
            preserve_thinking=True,
        )
        self.assertTrue(did_reset)

    def test_sampling_prompt_under_thinking_on_allows_unclosed_or_stripped_history(self) -> None:
        from grad_trainer.session import TokenizerRenderer
        from test_engine import engine

        eng = engine()
        renderer = TokenizerRenderer(eng.tokenizer, eng.template_revision, eng.max_len, processor=eng.processor)
        # Turn 1 hit max_tokens mid-<think> (no </think>) or client stripped historical reasoning_content.
        for turn1_assistant in (
            {"role": "assistant", "content": "<think>\npartial reasoning cut off by max_tokens"},
            {"role": "assistant", "content": "plain answer with stripped thinking"},
        ):
            msgs = [
                {"role": "user", "content": "Turn 1"},
                turn1_assistant,
                {"role": "user", "content": "Turn 2"},
            ]
            toks_engine = eng.prompt_tokens(msgs, thinking="on")
            toks_session, reset, _ = renderer.prompt({"messages": msgs, "thinking": "on"})
            self.assertFalse(reset)
            self.assertEqual(toks_engine, toks_session)
            self.assertGreater(len(toks_engine), 0)


PARITY_CASES = [
    (MULTI_TURN, None, False),
    (TOOL_TRACE, TOOLS, False),
    ([{"role": "system", "content": "s"}, *TOOL_TRACE], TOOLS, False),
    (MULTI_TURN[:4], None, True),
    ([{"role": "user", "content": "<tool_response>\nx\n</tool_response>"}, {"role": "assistant", "content": "ok"}], None, False),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "r"}], None, False),
    ([{"role": "user", "content": "日本語 ✓"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {"q": "ü"}}}]}], None, False),
]


class TemplateParityTests(TorchCase):
    """The pinned renderer must produce exactly what Qwen3's own chat_template renders."""

    def setUp(self) -> None:
        from transformers import AutoTokenizer

        from fixtures.tiny_models import ensure_tiny_models, QWEN_ID

        self.tok = AutoTokenizer.from_pretrained(str(ensure_tiny_models()[QWEN_ID]))

    def test_text_matches_upstream_template(self) -> None:
        for messages, tools, gen in PARITY_CASES:
            for enable_thinking in (True, False):
                with self.subTest(messages=messages, thinking=enable_thinking):
                    expected = self.tok.apply_chat_template(
                        messages, tools=tools, tokenize=False, add_generation_prompt=gen, enable_thinking=enable_thinking
                    )
                    ours = render_chat(
                        messages, tools=tools, add_generation_prompt=gen, enable_thinking=enable_thinking, train_on="last"
                    ).text
                    self.assertEqual(ours, expected)

    def test_trained_tokens_decode_to_trained_text(self) -> None:
        rendered = render_chat(MULTI_TURN, train_on="all_assistant")
        tok = tokenize_rendered(rendered, self.tok)
        ids = [i for i, t in zip(tok.input_ids, tok.trained) if t]
        self.assertEqual(self.tok.decode(ids), rendered.trained_text)
        self.assertEqual(list(tok.input_ids), self.tok(rendered.text, add_special_tokens=False)["input_ids"])
        short = tokenize_rendered(rendered, self.tok, max_len=5)
        self.assertTrue(short.truncated)
        self.assertEqual(len(short.input_ids), 5)
        self.assertEqual(short.num_trained, 0)
        self.assertGreater(short.trained_before_truncation, 0)
        self.assertEqual(short.trained_before_truncation, tok.trained_before_truncation)
        self.assertEqual(tok.trained_before_truncation, tok.num_trained)
        # Compact storage: int32 ids and a bool mask (5 bytes a token).
        self.assertEqual((tok.input_ids.dtype.name, tok.trained.dtype.name), ("int32", "bool"))

    def test_a_batch_tokenizes_like_one_chat_at_a_time(self) -> None:
        chats = [render_chat(MULTI_TURN, train_on=t) for t in ("all_assistant", "last")]
        chats.append(render_chat([{"role": "user", "content": "q"}], add_generation_prompt=True))
        for one, batched in zip([tokenize_rendered(c, self.tok, max_len=40) for c in chats], tokenize_rendered_batch(chats, self.tok, max_len=40)):
            self.assertEqual((one.input_ids.tolist(), one.trained.tolist(), one.truncated), (batched.input_ids.tolist(), batched.trained.tolist(), batched.truncated))
        self.assertEqual(tokenize_rendered_batch([], self.tok), [])


class RenderParityFixtureTests(unittest.TestCase):
    """render_parity.json (fixtures/render_parity.py): the Rust renderer and the planner's
    prompt groups replay the same file (core/src/render/tests.rs)."""

    def test_matches_the_fixture(self) -> None:
        fixture = json.loads((Path(__file__).parent / "fixtures" / "render_parity.json").read_text())
        for case in fixture["render"]:
            with self.subTest(case["name"]):
                try:
                    r = render_chat(case["messages"], tools=case["tools"], **case["options"])
                    self.assertEqual((r.text, r.trained_text), (case["text"], case["trained_text"]))
                except RecipeDataError:
                    self.assertTrue(case.get("error"))
        for case in fixture["prompts"]:
            with self.subTest(case["name"]):
                self.assertEqual(prompt_messages(case["record"]), case["prompt"])
                self.assertEqual(prompt_key(case["record"]), case["key"])

    def test_new_templates_match_the_official_jinja(self) -> None:
        """Qwen3.5/3.6/3.8 and Gemma 4 cases: the templates published on Hugging Face
        (fixtures/chat_templates) render the fixture's text byte for byte."""
        from fixtures.render_parity import upstream_text

        fixture = json.loads((Path(__file__).parent / "fixtures" / "render_parity.json").read_text())
        cases = [c for c in fixture["render"] if c.get("upstream")]
        self.assertGreater(len(cases), 60)
        for case in cases:
            with self.subTest(case["name"]):
                self.assertEqual(upstream_text(case, case["enable_thinking"]), case["text"])

    def test_new_templates_tokenize_trained_spans_on_token_boundaries(self) -> None:
        """A trained span ends with the turn's end token for every new template, and nothing
        outside an assistant (model) turn is trained."""
        fixture = json.loads((Path(__file__).parent / "fixtures" / "render_parity.json").read_text())
        for case in fixture["render"]:
            revision = case["options"].get("template_revision", "qwen3@3")
            if "text" not in case or revision == "qwen3@3" or case["options"].get("add_generation_prompt"):
                continue
            with self.subTest(case["name"]):
                r = render_chat(case["messages"], tools=case["tools"], **case["options"])
                ends = ("<turn|>", "<|tool_response>") if revision.startswith("gemma4") else ("<|im_end|>",)
                trained = [seg.text for seg in r.segments if seg.trained]
                self.assertTrue(trained and trained[-1].endswith(ends), trained)
                self.assertNotIn("<|im_start|>user", r.trained_text)
                self.assertNotIn("<|turn>user", r.trained_text)

    def test_distillation_prefix_matches_generation_prompt_all_templates(self) -> None:
        """Across every chat template revision, slicing a ``render(..., train_on='last')``
        chat before its first trained segment must match ``add_generation_prompt=True``
        exactly for both thinking-enabled (``on``/``auto``) and thinking-disabled (``off``)."""
        prompt = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        revisions = ("qwen3@3", "qwen3.5@1", "qwen3.6@1", "qwen3.8@1", "gemma4@1", "gemma4-e@1")
        for revision in revisions:
            for thinking in ("auto", "on", "off"):
                enable_thinking = thinking != "off"
                with self.subTest(revision=revision, thinking=thinking):
                    gen = render_chat(
                        prompt,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                        thinking=thinking,
                        template_revision=revision,
                    ).text
                    placeholder = {"role": "assistant", "content": "."}
                    if enable_thinking:
                        placeholder["reasoning_content"] = "."
                    rendered = render_chat(
                        [*prompt, placeholder],
                        train_on="last",
                        thinking=thinking,
                        template_revision=revision,
                    )
                    prefix_parts: list[str] = []
                    for seg in rendered.segments:
                        if seg.trained:
                            break
                        prefix_parts.append(seg.text)
                    self.assertEqual("".join(prefix_parts), gen)

    def test_chatml_continuation_helper_edge_branches(self) -> None:
        from grad_trainer.templates import (
            _chatml_continuation_suffix,
            _qwen3_assistant_equivalent,
            _qwen3_tool_calls_equal,
            _split_chatml_turns,
        )

        # _split_chatml_turns malformed inputs
        self.assertIsNone(_split_chatml_turns("not-chatml"))
        self.assertIsNone(_split_chatml_turns("<|im_start|>user"))
        self.assertIsNone(_split_chatml_turns("<|im_start|>user\nhi<|im_end|>X"))
        self.assertEqual(_split_chatml_turns(""), [])

        # _qwen3_tool_calls_equal edge branches
        c_a = {"function": {"name": "a", "arguments": '{"x": 1}'}}
        c_b = {"function": {"name": "b", "arguments": '{"x": 1}'}}
        c_a2 = {"function": {"name": "a", "arguments": '{"x": 2}'}}
        c_bad1 = {"function": {"name": "a", "arguments": "{bad"}}
        c_bad2 = {"function": {"name": "a", "arguments": "{other"}}
        self.assertFalse(_qwen3_tool_calls_equal([c_a], []))
        self.assertFalse(_qwen3_tool_calls_equal([c_a], [c_b]))
        self.assertFalse(_qwen3_tool_calls_equal([c_a], [c_a2]))
        self.assertTrue(_qwen3_tool_calls_equal([c_bad1], [c_bad1]))
        self.assertFalse(_qwen3_tool_calls_equal([c_bad1], [c_bad2]))

        # _qwen3_assistant_equivalent edge branches (reasoning mismatch, content mismatch, malformed tool call)
        self.assertFalse(
            _qwen3_assistant_equivalent(
                "<think>\nr1\n</think>\n\nhi",
                "<think>\nr2\n</think>\n\nhi",
                msg_index=1,
                last_query=0,
                preserve_thinking=True,
            )
        )
        self.assertFalse(
            _qwen3_assistant_equivalent(
                "<think>\n\n</think>\n\nhello",
                "goodbye",
                msg_index=1,
                last_query=0,
                preserve_thinking=False,
            )
        )
        self.assertTrue(
            _qwen3_assistant_equivalent(
                "<think>\n\n</think>\n\n<tool_call>not-json</tool_call>",
                "<tool_call>not-json</tool_call>",
                msg_index=1,
                last_query=0,
                preserve_thinking=False,
            )
        )
        self.assertFalse(
            _qwen3_assistant_equivalent(
                "<tool_call>not-json</tool_call>",
                "plain ok",
                msg_index=1,
                last_query=0,
                preserve_thinking=False,
            )
        )

        # _chatml_continuation_suffix structural mismatch guards
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
        ]
        self.assertIsNone(
            _chatml_continuation_suffix(
                "<|im_start|>user\nhi<|im_end|>",
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>\n<|im_start|>assistant\n",
                msgs,
                preserve_thinking=False,
            )
        )
        self.assertIsNone(
            _chatml_continuation_suffix(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>",
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>\n<|im_start|>assistant\n",
                [*msgs, {"role": "assistant", "content": "extra"}],
                preserve_thinking=False,
            )
        )
        self.assertIsNone(
            _chatml_continuation_suffix(
                "<|im_start|>system\nhi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>",
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n",
                msgs,
                preserve_thinking=False,
            )
        )

    def test_qwen38_reasoning_effort(self) -> None:
        from grad_trainer.templates import render_continuation

        prompt = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}]
        default_text = render_chat(prompt, add_generation_prompt=True, template_revision="qwen3.8@1").text
        xhigh_text = render_chat(
            prompt, add_generation_prompt=True, reasoning_effort="xhigh", template_revision="qwen3.8@1"
        ).text
        self.assertEqual(default_text, xhigh_text)
        self.assertIn("Reasoning effort is set to xhigh.", xhigh_text)

        low_text = render_chat(
            prompt, add_generation_prompt=True, reasoning_effort="low", template_revision="qwen3.8@1"
        ).text
        self.assertIn("Reasoning effort is set to low.", low_text)
        self.assertNotIn("xhigh", low_text)

        med_text = render_chat(
            prompt, add_generation_prompt=True, reasoning_effort="medium", template_revision="qwen3.8@1"
        ).text
        self.assertNotIn("Reasoning effort is set to", med_text)
        self.assertTrue(med_text.startswith("<|im_start|>system\nBe brief.<|im_end|>\n"))

        off_text = render_chat(
            prompt,
            add_generation_prompt=True,
            thinking="off",
            enable_thinking=False,
            reasoning_effort="low",
            template_revision="qwen3.8@1",
        ).text
        self.assertNotIn("Reasoning effort is set to", off_text)

        # Older templates ignore valid reasoning_effort values without error.
        q35_default = render_chat(prompt, add_generation_prompt=True, template_revision="qwen3.5@1").text
        q35_low = render_chat(
            prompt, add_generation_prompt=True, reasoning_effort="low", template_revision="qwen3.5@1"
        ).text
        self.assertEqual(q35_default, q35_low)

        with self.assertRaisesRegex(RecipeConfigError, "reasoning_effort='high'"):
            render_chat(prompt, add_generation_prompt=True, reasoning_effort="high", template_revision="qwen3.8@1")

        # Multi-turn continuation preserves reasoning_effort='low' without resetting history.
        class _CharTok:
            _SPECIALS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")

            def __init__(self) -> None:
                self._s2i: dict[str, int] = {s: i for i, s in enumerate(self._SPECIALS)}
                self._i2s: dict[int, str] = {i: s for s, i in self._s2i.items()}

            def _tok(self, text: str) -> list[int]:
                out: list[int] = []
                i = 0
                while i < len(text):
                    matched = next((s for s in self._SPECIALS if text.startswith(s, i)), None)
                    piece = matched if matched is not None else text[i]
                    if piece not in self._s2i:
                        idx = len(self._s2i)
                        self._s2i[piece] = idx
                        self._i2s[idx] = piece
                    out.append(self._s2i[piece])
                    i += len(piece)
                return out

            def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                return {"input_ids": self._tok(text)}

            def decode(self, ids: list[int], **_: object) -> str:
                return "".join(self._i2s[i] for i in ids)

        tok = _CharTok()
        turn1 = low_text + "quick\n</think>\n\n4<|im_end|>"
        prefix = tok(turn1)["input_ids"]
        msgs = [
            *prompt,
            {"role": "assistant", "content": "4", "reasoning_content": "quick"},
            {"role": "user", "content": "3+3?"},
        ]
        cont_ids, did_reset = render_continuation(
            tok,
            prefix,
            msgs,
            template_revision="qwen3.8@1",
            thinking="on",
            reasoning_effort="low",
        )
        self.assertFalse(did_reset)
        self.assertEqual(cont_ids[: len(prefix)], prefix)
        self.assertIn("Reasoning effort is set to low.", tok.decode(cont_ids))


class InklingTemplateTests(unittest.TestCase):
    def test_inkling_filtered_names_keep_exact_multiturn_prefix(self):
        from grad_trainer.templates import parse_sample, render_continuation

        revision = "inkling2@1"
        stop = "<|content_model_end_sampling|>"

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": list(map(ord, text.replace(stop, "\x01")))}

            def decode(self, tokens, **kwargs):
                return "".join(map(chr, tokens)).replace("\x01", stop)

        tok = Tokenizer()
        messages = [{"role": "user", "content": "Hi"}]
        prompt = render_chat(messages, template_revision=revision, add_generation_prompt=True).text
        tokens = tok(prompt)["input_ids"]
        for name in ("José", "Ada Lovelace"):
            msg = {"role": "assistant", "name": name, "content": "Hello", "reasoning_content": "plan"}
            raw = render_chat([messages[-1], msg], template_revision=revision).trained_text
            visible, parsed = parse_sample(raw, revision, None, messages)
            self.assertTrue(parsed)
            self.assertNotIn("name", visible)
            prefix = tokens + tok(raw)["input_ids"]
            messages.extend([visible, {"role": "user", "content": "Next"}])
            tokens, reset = render_continuation(tok, prefix, messages, template_revision=revision)
            self.assertFalse(reset)
            self.assertEqual(tokens[:len(prefix)], prefix)
            self.assertEqual(tok.decode(tokens[len(prefix):]), "<|message_user|><|content_text|>Next<|end_message|>")
            for change in ({"content": "changed"}, {"name": "other"}, {"reasoning_content": "different"}):
                edited = [*messages[:-2], dict(visible, **change), messages[-1]]
                self.assertTrue(render_continuation(tok, prefix, edited, template_revision=revision)[1])

        from grad_trainer.templates import inkling_prompt_assistants

        # The same system message with and without a name renders identically.
        # Token and message sampling must therefore deliver the same reply.
        user = {"role": "user", "content": "Next"}
        for role in ("system", "assistant"):
            context = [{"role": role, "name": name, "content": "Hi"}, user]
            prompt = render_chat(context, template_revision=revision, add_generation_prompt=True).text
            delivered, parsed = parse_sample(raw, revision, None, inkling_prompt_assistants(prompt))
            self.assertTrue(parsed)
            self.assertEqual(parse_sample(raw, revision, None, context), (delivered, True))
            self.assertEqual("name" in delivered, role == "assistant")
            prefix = tok(prompt + raw)["input_ids"]
            continuation = [*context, delivered, user]
            continued, reset = render_continuation(tok, prefix, continuation, template_revision=revision)
            self.assertFalse(reset)
            self.assertEqual(continued[:len(prefix)], prefix)
            extra = [*continuation, {"role": "assistant", "content": "extra"}, user]
            extended, reset = render_continuation(tok, prefix, extra, template_revision=revision)
            self.assertFalse(reset)
            self.assertEqual(extended[:len(prefix)], prefix)
            rendered = render_chat(extra, template_revision=revision, add_generation_prompt=True).text
            prior = render_chat([*context, delivered], template_revision=revision).text
            self.assertEqual(tok.decode(extended[len(prefix):]), rendered[len(prior):])
            edited = dict(delivered, content=delivered["content"] + "<|end_message|>" + stop + "more")
            self.assertTrue(render_continuation(tok, prefix, [*context, edited, user], template_revision=revision)[1])
            if role == "assistant":
                del delivered["name"]
                self.assertTrue(render_continuation(tok, prefix, continuation, template_revision=revision)[1])

    def test_only_a_native_token_can_resume_an_inkling_sample(self):
        from unittest.mock import Mock
        from grad_trainer.templates import decode_inkling_sample, parse_assistant

        tokenizer = Mock()
        text = "<|message_model|><|content_text|>Hi"
        tokenizer.decode.return_value = text
        for literal in ("<eos>", "<|endoftext|>"):
            self.assertEqual(parse_assistant(text + literal, "inkling2@1"),
                             ({"role": "assistant", "content": "Hi" + literal}, True))
        generic, native = decode_inkling_sample(tokenizer, [2, 9], [4], [4, 9])
        self.assertFalse(native)
        self.assertEqual(tokenizer.decode.call_args.args[0], [2])
        self.assertFalse(parse_assistant(generic, "inkling2@1")[1])
        self.assertEqual(decode_inkling_sample(tokenizer, [2, 9], [4], []), (text, False))
        self.assertEqual(decode_inkling_sample(tokenizer, [2, 7], [4], [4, 9]), (text, False))
        tokenizer.decode.return_value = text + "<|end_message|><|content_model_end_sampling|>"
        self.assertTrue(decode_inkling_sample(tokenizer, [2, 4], [4], [4, 9])[1])

    def test_native_sampling_and_text_parts(self):
        from grad_trainer.templates import parse_assistant, end_of_turn_texts

        revision = "inkling2@1"
        user = {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
        prompt = render_chat([user], template_revision=revision, add_generation_prompt=True, enable_thinking=False)
        self.assertEqual(prompt.text, "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                         "<|message_user|><|content_text|>Hi<|end_message|>")
        stop, = end_of_turn_texts(revision)
        self.assertEqual(stop, "<|content_model_end_sampling|>")
        raw = ("<|message_model|><|content_thinking|>plan<|end_message|>"
               "<|message_model|><|content_text|>Hello<|end_message|>" + stop)
        message, parsed = parse_assistant(raw, revision)
        self.assertTrue(parsed)
        self.assertEqual(message, {"role": "assistant", "content": "Hello", "reasoning_content": "plan"})
        self.assertEqual(render_chat([user, message], template_revision=revision).trained_text, raw)
        self.assertEqual(parse_assistant(raw.split("Hello")[0] + "Hel", revision),
                         (dict(message, content="Hel"), True))
        self.assertEqual(parse_assistant(raw.split("plan")[0] + "pl", revision),
                         (dict(message, content="", reasoning_content="pl"), True))
        self.assertEqual(parse_assistant("<|message_model|>", revision),
                         ({"role": "assistant", "content": ""}, True))
        self.assertEqual(parse_assistant(raw.split("<|content_text|>")[0], revision),
                         (dict(message, content=""), True))
        only = dict(message, content=None)
        self.assertEqual(render_chat([user, only], template_revision=revision).trained_text,
                         raw.split("<|message_model|><|content_text|>")[0] + stop)
        literal = "Explain <|end_header_id|> and <|content_example|>"
        self.assertEqual(parse_assistant(raw.replace("Hello", literal), revision),
                         (dict(message, content=literal), True))
        self.assertFalse(parse_assistant(raw.replace("plan", ""), revision)[1])
        self.assertFalse(parse_assistant(raw.replace("Hello", ""), revision)[1])
        for invalid in ("private generated text", "x" * 65, "Ada\n"):
            self.assertFalse(parse_assistant("<|message_model|>" + invalid, revision)[1])
        from grad_trainer.templates import inkling_prompt_assistants, parse_sample

        for name in ("José", "Ada Lovelace", "x" * 65, "Zoë O’Neil", "می\u200cرزا", "👩\u200d💻 Helper"):
            rendered = render_chat([user, dict(message, name=name)], template_revision=revision)
            self.assertEqual(rendered.trained_text, raw.replace("<|message_model|>", "<|message_model|>" + name))
            self.assertEqual(parse_assistant(rendered.trained_text, revision), (dict(message, name=name), True))
            history = [user, dict(message, name=name), user]
            for supplied in (history, inkling_prompt_assistants(rendered.text)):
                self.assertEqual(parse_sample(rendered.trained_text, revision, None, supplied),
                                 (dict(message, name=name), True))
            self.assertEqual(inkling_prompt_assistants(rendered.text.removesuffix(stop)), [])
        for name in ("private generated text", "x" * 65):
            unsolicited = raw.replace("<|message_model|>", "<|message_model|>" + name)
            self.assertEqual(parse_sample(unsolicited, revision, None, [user]), (message, True))
        for invalid in ("Ada\n", "Ada<|content_text|>", "x</s>", "</think>", "<tool_call|>",
                        " Ada", "Ada ", " ", "Ada\u202e", "A\u200bda", "A\u2028da", "A\u2029da"):
            self.assertFalse(parse_assistant(raw.replace("<|message_model|>", "<|message_model|>" + invalid), revision)[1])
            with self.assertRaisesRegex(RecipeDataError, "assistant name"):
                render_chat([user, dict(message, name=invalid)], template_revision=revision)
        self.assertEqual(parse_assistant("<|message_model|>Ada", revision),
                         (dict(role="assistant", name="Ada", content=""), True))
        named = raw.replace("<|message_model|>", "<|message_model|>Ada")
        self.assertEqual(parse_assistant(named.split("<|content_text|>")[0][:-1], revision),
                         (dict(message, name="Ada", content=""), True))
        quoted = "<|message_model|><|content_text|>Quote </think> here<|end_message|>" + stop
        for sample, expected in (
            (named, dict(message, name="Ada")),
            (quoted, dict(role="assistant", content="Quote </think> here", reasoning_content="")),
        ):
            self.assertEqual(parse_assistant(sample, revision), (expected, True))
            self.assertEqual(render_chat([user, expected], template_revision=revision).trained_text, sample)
        for malformed in (raw[:30], raw.replace("<|end_message|>", "", 1),
                          raw.replace("Hello<|end_message|>", "Hello"),
                          raw.split("plan")[0] + "plan<|message_model|><|content_text|>Hi"):
            self.assertFalse(parse_assistant(malformed, revision)[1])
        with self.assertRaises(RecipeDataError):
            render_chat([dict(user, content=[{"type": "image_url"}])], template_revision=revision)

    def test_mask_and_stop(self):
        chat = render_chat(MULTI_TURN, template_revision="inkling2@1")
        self.assertTrue(chat.text.startswith(
            "<|message_system|><|content_text|>Be brief.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        ))
        self.assertEqual(chat.trained_text,
            "<|message_model|><|content_thinking|>plan 2<|end_message|>"
            "<|message_model|><|content_text|>Second A<|end_message|><|content_model_end_sampling|>")

    def test_no_silent_tool_loss(self):
        with self.assertRaises(RecipeDataError):
            render_chat(MULTI_TURN, tools=TOOLS, template_revision="inkling2@1")


if __name__ == "__main__":
    unittest.main()
