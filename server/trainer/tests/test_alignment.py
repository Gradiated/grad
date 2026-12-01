"""Multi-turn token alignment (design p7 §5 with its review, §14): ``render_continuation``,
``parse_assistant`` and the end-of-turn rule for every pinned family, then the ``continue``
prompt end to end on the tiny Qwen3 (``Session``)."""

from __future__ import annotations

import json
import random
import unittest
from functools import lru_cache

from helpers import QWEN_ID, TorchCase

from grad_trainer.templates import (
    InvalidContinuation,
    decode_raw,
    end_of_turn_texts,
    parse_assistant,
    render_chat,
    render_continuation,
)

GEMMA_SPECIALS = [
    "<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
    "<|tool_response>", "<tool_response|>", '<|"|>', "<|think|>", "<|tool>", "<tool|>",
]
FAMILIES = ("qwen3@3", "qwen3.5@1", "qwen3.6@1", "qwen3.8@1", "gemma4@1", "gemma4-e@1")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}, "precision": {"type": "integer"}},
                "required": ["expression"],
            },
        },
    }
]


@lru_cache(maxsize=None)
def tokenizer(revision: str):
    """The dev Qwen3 tokenizer (byte-level BPE, ChatML specials), plus Gemma 4's special tokens
    for the Gemma templates: they are single special tokens in the real tokenizer."""
    from transformers import AutoTokenizer

    from fixtures.tiny_models import ensure_tiny_models

    tok = AutoTokenizer.from_pretrained(str(ensure_tiny_models()[QWEN_ID]))
    if revision.startswith("gemma4"):
        tok.add_special_tokens({"additional_special_tokens": GEMMA_SPECIALS})
    return tok


def call(name: str, arguments: dict, index: int = 0) -> dict:
    return {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def conversation(thinking: bool, revision: str = "qwen3@3") -> list[dict]:
    """A canonical 3-turn tool conversation (two tool calls, then the answer). Gemma 4 renders a
    tool-calling turn's content after the tool's response, which rewrites history (a reset), so
    its tool-calling turns have none here."""
    narrate = "" if revision.startswith("gemma4") else "Adding five."

    def turn(content, reasoning, calls=()):
        m = {"role": "assistant", "content": content}
        if thinking:
            m["reasoning_content"] = reasoning
        if calls:
            m["tool_calls"] = list(calls)
        return m

    return [
        {"role": "user", "content": "What is 17 * 23, plus 5?"},
        turn("", "Multiply first.", [call("calc", {"expression": "17*23"})]),
        {"role": "tool", "tool_call_id": "call_0", "name": "calc", "content": "391"},
        turn(narrate, "Now add.", [call("calc", {"expression": "391+5", "precision": 0})]),
        {"role": "tool", "tool_call_id": "call_0", "name": "calc", "content": "396"},
        turn("The answer is 396.", "Done."),
    ]


def render(revision, messages, *, thinking, generation=True, trained=None):
    flags = [{**m, "train": i == trained} for i, m in enumerate(messages)]
    return render_chat(
        flags,
        tools=TOOLS,
        thinking="on" if thinking else "off",
        add_generation_prompt=generation,
        enable_thinking=thinking,
        template_revision=revision,
    ).text


def canonical_turn(revision, messages, index, *, thinking) -> str:
    """What the model writes for assistant message ``index``: its trained render after the
    generation prompt, up to and including its end-of-turn token."""
    prompt = render(revision, messages[:index], thinking=thinking)
    full = render(revision, messages[: index + 1], thinking=thinking, generation=False, trained=index)
    assert full.startswith(prompt), (revision, thinking, prompt[-80:], full[len(prompt) - 80 :])
    ends = [full.find(e, len(prompt)) for e in end_of_turn_texts(revision)]
    end, marker = min((e, m) for e, m in zip(ends, end_of_turn_texts(revision)) if e >= 0)
    return full[len(prompt) : end + len(marker)]


def split_tokens(tok, text: str) -> list[int]:
    """A non-canonical tokenization of ``text``: every character on its own (special tokens kept
    whole), which decodes to the same text."""
    ids: list[int] = []
    specials = sorted(tok.all_special_tokens + ["<think>", "</think>", "<tool_call>", "</tool_call>"], key=len, reverse=True)
    i = 0
    while i < len(text):
        special = next((s for s in specials if text.startswith(s, i)), None)
        piece = special or text[i]
        ids += tok(piece, add_special_tokens=False)["input_ids"]
        i += len(piece)
    return ids


def rollout(revision, *, thinking, split=False, messages=None, preserve_thinking=False):
    """Plays a reference conversation as a rollout: each assistant turn is "sampled" as its
    canonical text (or a character-level split of it), parsed with ``parse_assistant``, and the
    environment's messages are continued with ``render_continuation``. Returns the final tokens,
    the per-turn resets, the parsed messages and the deltas' token ids."""
    tok = tokenizer(revision)
    ref = messages or conversation(thinking, revision)
    mode = "on" if thinking else "off"
    tokens = tok(render(revision, ref[:1], thinking=thinking), add_special_tokens=False)["input_ids"]
    history = [ref[0]]
    resets, parsed, deltas = [], [], []
    for index, msg in enumerate(ref):
        if msg["role"] != "assistant":
            continue
        text = canonical_turn(revision, ref, index, thinking=thinking)
        sampled = split_tokens(tok, text) if split else tok(text, add_special_tokens=False)["input_ids"]
        assert decode_raw(tok, sampled) == text
        tokens = tokens + sampled
        message, ok = parse_assistant(decode_raw(tok, sampled), revision, TOOLS)
        assert ok, (revision, text)
        parsed.append(message)
        history.append(message)
        env = []
        for follow in ref[index + 1 :]:
            if follow["role"] not in ("tool", "user"):
                break
            env.append(follow)
        if not env:
            break
        history += env
        before = len(tokens)
        tokens, reset = render_continuation(
            tok, tokens, history, template_revision=revision, tools=TOOLS, thinking=mode, preserve_thinking=preserve_thinking
        )
        resets.append(reset)
        deltas.append(tokens[before:] if not reset else None)
    return tokens, resets, parsed, deltas


def same_call(case, got: dict, want: dict) -> None:
    case.assertEqual(got["function"]["name"], want["function"]["name"])
    case.assertEqual(json.loads(got["function"]["arguments"]), json.loads(want["function"]["arguments"]))


class AlignmentTests(unittest.TestCase):
    # Where the template keeps a tool loop's history as the generation prompt rendered it.
    # Per turn: does the next prompt extend the trajectory? (Otherwise it resets.)
    MERGES = {
        ("qwen3@3", True): [True, True],  # reasoning after the last user query is kept
        ("qwen3@3", False): [True, True],  # empty <think> prefix from generation prompt is reused (reset=False)
        # The first generation prompt's empty thought channel is dropped from history; later turns
        # continue the model's turn after the tool response, with no channel to drop.
        ("gemma4@1", False): [False, True],
    }

    def test_a_canonical_tool_conversation_extends_token_for_token(self) -> None:
        """§5.3 test 1: the trajectory decodes to the full conversation's render, each delta is
        the rest of the render tokenized, the parsed messages are the conversation's, and only
        the templates that rewrite a tool loop's history reset (thinking off: Gemma 4 turn 1)."""
        for revision in FAMILIES:
            for thinking in (True, False):
                with self.subTest(revision=revision, thinking=thinking):
                    tok = tokenizer(revision)
                    ref = conversation(thinking, revision)
                    tokens, resets, parsed, _ = rollout(revision, thinking=thinking)
                    merges = self.MERGES.get((revision, thinking), [True, True])
                    self.assertEqual(resets, [not m for m in merges])
                    if revision == "qwen3@3" and not thinking:
                        # Prefix reuse preserves the generation prompt's empty <think> block on prior tool turns.
                        final = (
                            render_chat(
                                [{**m, "train": False} for m in ref[:5]],
                                tools=TOOLS,
                                thinking="off",
                                preserve_thinking=True,
                                add_generation_prompt=True,
                                enable_thinking=False,
                                template_revision=revision,
                            ).text
                            + canonical_turn(revision, ref, 5, thinking=thinking)
                        )
                    else:
                        final = render(revision, ref[:5], thinking=thinking) + canonical_turn(revision, ref, 5, thinking=thinking)
                    self.assertEqual(decode_raw(tok, tokens), final)
                    if all(merges):
                        # Turn boundaries all sit at special tokens, so the whole trajectory is the
                        # full render tokenized.
                        self.assertEqual(tokens, tok(final, add_special_tokens=False)["input_ids"])
                    for got, want in zip(parsed, [m for m in ref if m["role"] == "assistant"]):
                        self.assertEqual(got["content"], want["content"])
                        self.assertEqual(got.get("reasoning_content", ""), want.get("reasoning_content", "") if thinking else "")
                        for g, w in zip(got.get("tool_calls", []), want.get("tool_calls", [])):
                            same_call(self, g, w)

    def test_gemma_resets_after_a_tool_calling_turn_with_content(self) -> None:
        """Gemma 4's template moves a tool-calling turn's content after the tool's response, so
        the history no longer starts with what was sampled: the next prompt is a fresh render."""
        ref = conversation(True, "qwen3@3")[:5]  # "Adding five." on the second tool call
        _, resets, _, _ = rollout("gemma4@1", thinking=True, messages=ref)
        self.assertEqual(resets, [False, True])

    def test_a_non_canonical_sampled_split_keeps_its_ids_and_the_same_deltas(self) -> None:
        """§5.3 test 2: the same text sampled character by character: no reset, the deltas equal
        the canonical run's, and the trajectory keeps the sampled ids."""
        for revision in FAMILIES:
            thinking = True
            with self.subTest(revision=revision):
                tok = tokenizer(revision)
                canonical, resets, _, deltas = rollout(revision, thinking=thinking)
                split, split_resets, _, split_deltas = rollout(revision, thinking=thinking, split=True)
                self.assertEqual((resets, split_resets), ([False, False], [False, False]))
                self.assertEqual(deltas, split_deltas)
                self.assertEqual(decode_raw(tok, split), decode_raw(tok, canonical))
                self.assertGreater(len(split), len(canonical))  # the sampled ids, not a re-tokenization

    def test_a_new_user_turn_after_thinking_resets_to_a_fresh_render(self) -> None:
        """§5.3 test 3: Qwen3 drops reasoning from turns before a new user query, so the history
        no longer matches: reset, and the prompt is the fresh render tokenized. With
        preserve_thinking it is kept and the trajectory extends."""
        ref = [
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
            {"role": "user", "content": "And 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Easy."},
        ]
        tok = tokenizer("qwen3@3")
        tokens, resets, _, _ = rollout("qwen3@3", thinking=True, messages=ref[:3])
        self.assertEqual(resets, [True])
        fresh = render("qwen3@3", ref[:3], thinking=True)
        self.assertNotIn("Greet back.", fresh)
        self.assertEqual(tokens, tok(fresh, add_special_tokens=False)["input_ids"])
        kept, kept_resets, _, _ = rollout("qwen3@3", thinking=True, messages=ref[:3], preserve_thinking=True)
        self.assertEqual(kept_resets, [False])
        self.assertIn("Greet back.", decode_raw(tok, kept))

    def test_only_a_turn_that_ended_on_its_end_of_turn_token_is_continued(self) -> None:
        """§5.3 test 4 (and design review finding 2): a turn cut by max_tokens, a stop string or
        an end-of-text that is not the turn end (<|endoftext|>) is refused, never extended."""
        tok = tokenizer("qwen3@3")
        prompt = tok(render("qwen3@3", [{"role": "user", "content": "Hi."}], thinking=False), add_special_tokens=False)["input_ids"]
        env = [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "More."}]
        for ending in ("Hello", "Hello<|endoftext|>"):
            with self.subTest(ending=ending), self.assertRaisesRegex(InvalidContinuation, "end-of-turn"):
                render_continuation(tok, prompt + tok(ending, add_special_tokens=False)["input_ids"], env, template_revision="qwen3@3")
        ended = prompt + tok("Hello<|im_end|>", add_special_tokens=False)["input_ids"]
        with self.assertRaisesRegex(InvalidContinuation, "environment"):
            render_continuation(tok, ended, env[:2], template_revision="qwen3@3")
        gemma = tokenizer("gemma4@1")
        g_prompt = gemma(render("gemma4@1", env[:1], thinking=True), add_special_tokens=False)["input_ids"]
        for ending in ("<turn|>", "<|tool_response>"):
            ids = gemma("Hello" + ending, add_special_tokens=False)["input_ids"]
            render_continuation(gemma, g_prompt + ids, env, template_revision="gemma4@1")  # accepted
        with self.assertRaises(InvalidContinuation):
            render_continuation(gemma, g_prompt + gemma("Hello<|im_end|>", add_special_tokens=False)["input_ids"], env, template_revision="gemma4@1")

    def test_continuations_render_with_no_trained_turn(self) -> None:
        """A turn that reasoned with thinking off would fail render_chat's training check
        (and Qwen3.5 one with no user message); a continuation renders it as history."""
        tok = tokenizer("qwen3@3")
        msgs = [
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": "<think>oops</think>Hello"},
            {"role": "user", "content": "More."},
        ]
        prompt = tok(render("qwen3@3", msgs[:1], thinking=False), add_special_tokens=False)["input_ids"]
        sampled = tok("<think>oops</think>Hello<|im_end|>", add_special_tokens=False)["input_ids"]
        tokens, reset = render_continuation(tok, prompt + sampled, msgs, template_revision="qwen3@3", thinking="off")
        self.assertTrue(reset)  # earlier reasoning is dropped before the new user turn
        self.assertTrue(decode_raw(tok, tokens).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_generated_tool_conversations_round_trip(self) -> None:
        """§5.3 test 5, a property test: random tool names, JSON arguments with unicode, newlines
        and quotes, empty content. Each family parses its canonical text back to the message,
        the message re-renders to that text, and the rollout never resets."""
        rng = random.Random(5)
        alphabet = ["a", "Z", "é", "日本", "\n", " ", '"', "\\", "{", "}", "<", ">", "😀", ",", ":"]

        def word() -> str:
            return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 6))).strip() or "x"

        for trial in range(25):
            name = "tool_" + "".join(rng.choice("abcxyz_") for _ in range(rng.randint(1, 8)))
            tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}}}]
            args = {"q": word(), "n": rng.randint(-5, 500)}
            narration = "" if trial % 3 == 0 else word()
            for revision in FAMILIES:
                content = "" if revision.startswith("gemma4") else narration  # Gemma: see the content reset test
                thinking = revision != "qwen3@3" or trial % 2 == 0
                msgs = [
                    {"role": "user", "content": word()},
                    {"role": "assistant", "content": content, **({"reasoning_content": word()} if thinking else {}), "tool_calls": [call(name, args)]},
                    {"role": "tool", "tool_call_id": "call_0", "name": name, "content": word()},
                    {"role": "assistant", "content": "done", **({"reasoning_content": "ok"} if thinking else {})},
                ]
                with self.subTest(trial=trial, revision=revision):
                    global TOOLS
                    saved, TOOLS = TOOLS, tools
                    try:
                        if revision.startswith("gemma4") and not thinking:
                            continue
                        tokens, resets, parsed, _ = rollout(revision, thinking=thinking, messages=msgs)
                    finally:
                        TOOLS = saved
                    if revision != "qwen3@3" or thinking:
                        self.assertEqual(resets, [False])
                    got = parsed[0]["tool_calls"][0]
                    self.assertEqual(got["function"]["name"], name)
                    self.assertEqual(json.loads(got["function"]["arguments"]), args)


class ParseTests(unittest.TestCase):
    def test_a_malformed_tool_call_is_not_parsed_and_stays_text(self) -> None:
        bad = {
            "qwen3@3": '<tool_call>\n{"name": "calc", "arguments": {"expression": }\n</tool_call><|im_end|>',
            "qwen3.5@1": "<tool_call>\n<function=calc>\n<parameter=expression>\n1+1\n</function>\n</tool_call><|im_end|>",
            "gemma4@1": "<|tool_call>call:calc{expression:<|\"|>1+1}<tool_call|><|tool_response>",
        }
        for revision, text in bad.items():
            with self.subTest(revision=revision):
                message, ok = parse_assistant(text, revision, TOOLS)
                self.assertFalse(ok)
                self.assertNotIn("tool_calls", message)
                self.assertIn("calc", message["content"])
                self.assertFalse(message["content"].endswith(end_of_turn_texts(revision)))

    def test_qwen35_parameters_are_coerced_with_the_tools_schema(self) -> None:
        text = (
            "<think>\nr\n</think>\n\nOk.\n\n<tool_call>\n<function=calc>\n<parameter=expression>\n17\n</parameter>\n"
            "<parameter=precision>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>"
        )
        message, ok = parse_assistant(text, "qwen3.6@1", TOOLS)
        self.assertTrue(ok)
        self.assertEqual(message["reasoning_content"], "r")
        self.assertEqual(message["content"], "Ok.")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"expression": "17", "precision": 2})
        untyped, _ = parse_assistant(text, "qwen3.6@1", None)  # no schema: text
        self.assertEqual(json.loads(untyped["tool_calls"][0]["function"]["arguments"])["precision"], "2")

    def test_a_plain_reply(self) -> None:
        self.assertEqual(parse_assistant("Hello.<|im_end|>", "qwen3@3"), ({"role": "assistant", "content": "Hello."}, True))
        self.assertEqual(
            parse_assistant("<|channel>thought\nhm\n<channel|>Hi<turn|>", "gemma4@1"),
            ({"role": "assistant", "content": "Hi", "reasoning_content": "hm"}, True),
        )

    def test_qwen35_malformed_xml_stray_close_and_schema_coercion_edge_cases(self) -> None:
        # Stray </tool_call>, missing '>' on function/parameter, empty function name -> parsed=False
        for bad in (
            "oops </tool_call><|im_end|>",
            "<tool_call>\n<function=foo\n</function>\n</tool_call><|im_end|>",
            "<tool_call>\n<function=calc>\n<parameter=bad\n1\n</parameter>\n<parameter=good>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>",
            "<tool_call>\n<function=>\n</function>\n</tool_call><|im_end|>",
        ):
            with self.subTest(bad=bad):
                msg, ok = parse_assistant(bad, "qwen3.5@1", TOOLS)
                self.assertFalse(ok)
                self.assertNotIn("tool_calls", msg)

        # Qwen3.5@1 renders Python True/False/None via Jinja |string; anyOf schemas (int | None) must coerce too
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "flag": {"type": "boolean"},
                            "off": {"type": "boolean"},
                            "opt": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                            "maybe": {"type": ["boolean", "null"]},
                            "ratio": {"type": "number"},
                            "items": {"type": "array"},
                            "meta": {"type": "object"},
                            "bad_num": {"type": "number"},
                        },
                    },
                },
            }
        ]
        rendered = render_chat(
            [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        call(
                            "f",
                            {
                                "flag": True,
                                "off": False,
                                "opt": 7,
                                "maybe": None,
                                "ratio": 2.5,
                                "items": [1, "a"],
                                "meta": {"k": True},
                                "bad_num": "NaN",
                            },
                        )
                    ],
                },
            ],
            tools=tools,
            template_revision="qwen3.5@1",
            thinking="off",
        ).text
        asst = rendered.split("<|im_start|>assistant\n")[-1].rstrip("\n")
        msg, ok = parse_assistant(asst, "qwen3.5@1", tools)
        self.assertTrue(ok)
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(
            args,
            {
                "flag": True,
                "off": False,
                "opt": 7,
                "maybe": None,
                "ratio": 2.5,
                "items": [1, "a"],
                "meta": {"k": True},
                "bad_num": "NaN",
            },
        )
        # Multiple tool calls get sequential call_0, call_1 IDs
        multi = (
            "<tool_call>\n<function=calc>\n<parameter=expression>\n1+1\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=calc>\n<parameter=expression>\n2+2\n</parameter>\n</function>\n</tool_call><|im_end|>"
        )
        m_msg, m_ok = parse_assistant(multi, "qwen3.6@1", TOOLS)
        self.assertTrue(m_ok)
        self.assertEqual([c["id"] for c in m_msg["tool_calls"]], ["call_0", "call_1"])

    def test_gemma4_and_qwen3_parser_hardening_and_edge_cases(self) -> None:
        # Deeply nested Gemma4 brackets must return parsed=False, never crash with RecursionError
        deep = "<|tool_call>call:calc{a:" + "[" * 1500 + "]" * 1500 + "}<tool_call|><|tool_response>"
        msg, ok = parse_assistant(deep, "gemma4@1")
        self.assertFalse(ok)
        self.assertNotIn("tool_calls", msg)

        # Gemma4 rejects NaN/Infinity/"quoted"/empty name
        for bad in (
            "<|tool_call>call:calc{a:NaN}<tool_call|><|tool_response>",
            "<|tool_call>call:calc{a:Infinity}<tool_call|><|tool_response>",
            '<|tool_call>call:calc{a:"str"}<tool_call|><|tool_response>',
            "<|tool_call>call:{a:1}<tool_call|><|tool_response>",
        ):
            with self.subTest(bad=bad):
                _, ok = parse_assistant(bad, "gemma4@1")
                self.assertFalse(ok)

        # Gemma4 quoted key containing a colon parses cleanly
        colon_key = '<|tool_call>call:calc{obj:{<|"|>a:b<|"|>:1}}<tool_call|><|tool_response>'
        c_msg, c_ok = parse_assistant(colon_key, "gemma4@1")
        self.assertTrue(c_ok)
        self.assertEqual(json.loads(c_msg["tool_calls"][0]["function"]["arguments"]), {"obj": {"a:b": 1}})

        # Qwen3 rejects NaN, non-dict arguments, empty name, stray </tool_call>, and preserves raw arg spacing
        for bad in (
            '<tool_call>\n{"name": "calc", "arguments": {"x": NaN}}\n</tool_call><|im_end|>',
            '<tool_call>\n{"name": "calc", "arguments": 123}\n</tool_call><|im_end|>',
            '<tool_call>\n{"name": "", "arguments": {}}\n</tool_call><|im_end|>',
            "stray </tool_call><|im_end|>",
        ):
            with self.subTest(bad=bad):
                _, ok = parse_assistant(bad, "qwen3@3")
                self.assertFalse(ok)
        raw_spacing = '<tool_call>\n{"name": "calc", "arguments": {"expression":   "1+1"}}\n</tool_call><|im_end|>'
        r_msg, r_ok = parse_assistant(raw_spacing, "qwen3@3")
        self.assertTrue(r_ok)
        self.assertEqual(r_msg["tool_calls"][0]["function"]["arguments"], '{"expression":   "1+1"}')

        # Empty and EOS-only completions parse cleanly as empty assistant content
        for rev, eos in (("qwen3@3", "<|im_end|>"), ("qwen3.5@1", "<|im_end|>"), ("gemma4@1", "<turn|>")):
            self.assertEqual(parse_assistant("", rev), ({"role": "assistant", "content": ""}, True))
            self.assertEqual(parse_assistant(eos, rev), ({"role": "assistant", "content": ""}, True))

    def test_render_continuation_rejects_out_of_range_token_ids(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import failed_op

        tok = tokenizer("qwen3@3")
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
        for bad_prefix in ([-1], [-1, im_end], [10**9, im_end]):
            with self.subTest(bad_prefix=bad_prefix):
                with self.assertRaises(RecipeDataError) as caught:
                    render_continuation(tok, bad_prefix, msgs, template_revision="qwen3@3")
                self.assertEqual(failed_op("sample", caught.exception, None)["code"], "invalid_datum")


class SessionContinueTests(TorchCase):
    """The continue prompt through ``Session.sample`` on the tiny Qwen3 (with forced turn ends:
    the random model rarely stops by itself)."""

    def session(self, **kwargs):
        import torch

        from grad_trainer.engine import LoraEngine
        from grad_trainer.session import Session

        eng = LoraEngine.load(QWEN_ID, {"kind": "lora", "rank": 4, "alpha": 8}, device=torch.device("cpu"), seed=3, **kwargs)
        return Session(eng)

    def test_multi_turn_logprobs_line_up_with_forward_at_the_sampling_temperature(self) -> None:
        """§5.3 test 6: a two-turn trajectory (turn 0 sampled, its end-of-turn forced, a tool
        result continued, turn 1 sampled) scored by forward at the sampling temperature equals the
        sampled log-probs on the sampled tokens (CPU fp32, 1e-4), and PPO on it reads
        kl_sample_train under 1e-5."""
        import numpy as np

        from grad_trainer.losses import PPO, Datum
        from grad_trainer.session import decode, encode

        s = self.session()
        e = s.engine
        im_end = e.tokenizer.convert_tokens_to_ids("<|im_end|>")
        messages = [{"role": "user", "content": "What is 2 plus 2?"}]
        for temperature in (1.0, 0.7):
            first = s.run("sample", {"prompts": [{"messages": messages}], "max_tokens": 6, "temperature": temperature, "stop": [], "seed": 1})
            r0 = first.result["results"][0]
            s0 = r0["samples"][0]
            prompt0 = decode(r0["prompt_tokens"]).tolist()
            t0 = decode(s0["tokens"]).tolist()
            trajectory = prompt0 + t0 + [im_end]
            history = [*messages, {**s0["message"]}, {"role": "user", "content": "Again."}]
            second = s.run(
                "sample",
                {"prompts": [{"continue": {"tokens": encode(trajectory, "int32"), "messages": history}}], "max_tokens": 6, "temperature": temperature, "stop": [], "seed": 2},
            )
            r1 = second.result["results"][0]
            prompt1 = decode(r1["prompt_tokens"]).tolist()
            s1 = r1["samples"][0]
            t1 = decode(s1["tokens"]).tolist()
            if r1["reset"]:
                tokens = prompt1 + t1
                weights = np.r_[np.zeros(len(prompt1)), np.ones(len(t1))]
                slp = np.r_[np.zeros(len(prompt1)), decode(s1["logprobs"])]
            else:
                self.assertEqual(prompt1[: len(trajectory)], trajectory)
                tokens = prompt1 + t1
                weights = np.zeros(len(tokens))
                slp = np.zeros(len(tokens))
                weights[len(prompt0) : len(prompt0) + len(t0)] = 1
                slp[len(prompt0) : len(prompt0) + len(t0)] = decode(s0["logprobs"])
                weights[len(prompt1) :] = 1
                slp[len(prompt1) :] = decode(s1["logprobs"])
            datum = Datum(tokens=np.array(tokens), weights=weights.astype(np.float32), sampling_logprobs=slp.astype(np.float32), advantages=weights.astype(np.float32))
            scored = e.forward([Datum(tokens=np.array(tokens))], temperature=temperature)[0][0]
            np.testing.assert_allclose(scored[weights == 1], slp[weights == 1], atol=1e-4)
            out = e.forward_backward([datum], PPO(), backward=False, temperature=temperature)
            self.assertLess(abs(out["kl_sample_train"]), 1e-5)

    def test_a_continue_clamps_max_tokens_to_the_room_left_and_reports_context_full(self) -> None:
        """§5.3 test 7 and §14: a continue's max_tokens is clamped to max_seq_len (finish_reason
        length at the clamp), and with no room it is context_full with no tokens; a tokens
        prompt over the limit is still refused."""
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import decode, encode

        s = self.session(max_seq_len=64)
        e = s.engine
        im_end = e.tokenizer.convert_tokens_to_ids("<|im_end|>")
        user = [{"role": "user", "content": "Hi."}]
        prompt = e.prompt_tokens(user)
        fill = e.tokenizer("x", add_special_tokens=False)["input_ids"]
        for used, want in ((40, "length"), (64, "context_full")):
            count = used - len(prompt) - 1
            trajectory = prompt + fill * count + [im_end]
            msgs = [*user, {"role": "assistant", "content": "x" * count}, {"role": "user", "content": "y"}]
            out = s.run("sample", {"prompts": [{"continue": {"tokens": encode(trajectory, "int32"), "messages": msgs}}], "max_tokens": 50, "stop": [], "num_samples": 2})
            r = out.result["results"][0]
            self.assertFalse(r["reset"])
            room = e.max_len - len(decode(r["prompt_tokens"]))
            for sample in r["samples"]:
                self.assertEqual(sample["finish_reason"], want)
                self.assertEqual(len(decode(sample["tokens"])), max(room, 0))
            self.assertEqual(out.tokens, 2 * len(decode(r["prompt_tokens"])) + 2 * max(room, 0))
        with self.assertRaisesRegex(RecipeDataError, "over this trainer"):
            s.run("sample", {"prompts": [{"tokens": encode(prompt * 3, "int32")}], "max_tokens": 50})

    def test_messages_prompt_clamps_max_tokens_to_remaining_context(self) -> None:
        """Chat prompts cannot know rendered token count upfront: clamp max_tokens to
        max_seq_len - len(prompt_tokens) instead of failing when len(tokens) < max_seq_len,
        and fail clearly only when the prompt itself fills or exceeds max_seq_len."""
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.session import decode

        s = self.session(max_seq_len=64)
        e = s.engine
        out = s.run(
            "sample",
            {
                "prompts": [{"messages": [{"role": "user", "content": "hi there"}]}],
                "max_tokens": 64,
                "stop": [],
                "seed": 1,
            },
        )
        r = out.result["results"][0]
        prompt_len = len(decode(r["prompt_tokens"]))
        self.assertLess(prompt_len, e.max_len)
        sample = r["samples"][0]
        self.assertEqual(sample["finish_reason"], "length")
        self.assertEqual(len(decode(sample["tokens"])), e.max_len - prompt_len)

        with self.assertRaisesRegex(RecipeDataError, "leaving no room to generate"):
            s.run(
                "sample",
                {
                    "prompts": [{"messages": [{"role": "user", "content": "word " * 80}]}],
                    "max_tokens": 16,
                },
            )

    def test_every_sample_carries_its_parsed_message(self) -> None:
        from grad_trainer.session import encode

        s = self.session()
        out = s.run("sample", {"prompts": [{"tokens": encode([5, 6, 7], "int32")}], "max_tokens": 4, "stop": [], "seed": 1})
        sample = out.result["results"][0]["samples"][0]
        self.assertEqual(sample["message"]["role"], "assistant")
        self.assertIsInstance(sample["parsed"], bool)
        self.assertFalse(out.result["results"][0]["reset"])

    def test_an_invalid_continuation_fails_the_op_with_its_code(self) -> None:
        from grad_trainer.session import encode, failed_op

        s = self.session()
        msgs = [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]
        try:
            s.run("sample", {"prompts": [{"continue": {"tokens": encode([5, 6, 7], "int32"), "messages": msgs}}], "max_tokens": 4})
        except Exception as exc:  # noqa: BLE001 - the session's own classification is under test
            self.assertEqual(failed_op("sample", exc, s.engine.device)["code"], "invalid_continuation")
        else:
            self.fail("expected invalid_continuation")


class StopIdsTests(TorchCase):
    def test_the_templates_turn_ends_are_stop_ids(self) -> None:
        import torch

        from grad_trainer.engine import LoraEngine

        eng = LoraEngine.load(QWEN_ID, {"kind": "lora", "rank": 4, "alpha": 8}, device=torch.device("cpu"), seed=3)
        self.assertIn(eng.tokenizer.convert_tokens_to_ids("<|im_end|>"), eng.stop_ids())
        eng.tokenizer = tokenizer("gemma4@1")
        eng.template_revision = "gemma4@1"
        ids = eng.stop_ids()
        for marker in ("<turn|>", "<|tool_response>"):
            self.assertIn(eng.tokenizer.convert_tokens_to_ids(marker), ids)


if __name__ == "__main__":
    unittest.main()
