"""Writes render_parity.json: chats -> render_chat() text and trained text for every chat
template, and records -> prompt_messages() / prompt_key(). server/api/test/trainer-parity.test.ts
replays it against renderMessages and the planner's prompt groups; run this after changing
either rule.

Cases of the Qwen3.5+ and Gemma 4 templates also carry ``upstream``: the official template
(``chat_templates/*.jinja``, as published on Hugging Face) renders the same text; ``upstream_text``
computes it and tests/test_templates.py checks both agree."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from grad_trainer.errors import RecipeDataError  # noqa: E402
from grad_trainer.recipes.data import prompt_key, prompt_messages  # noqa: E402
from grad_trainer.templates import GEMMA4_REVISIONS, QWEN35_REVISIONS, _split_reasoning, render_chat  # noqa: E402

TEMPLATES = Path(__file__).with_name("chat_templates")
UPSTREAM = {
    "qwen3.5@1": "qwen3.5.jinja", "qwen3.6@1": "qwen3.6.jinja", "qwen3.8@1": "qwen3.8.jinja",
    "gemma4@1": "gemma4.jinja", "gemma4-e@1": "gemma4-e.jinja",
}


def _canonical(messages):
    """The messages as the served request sends them: reasoning in reasoning_content, tool call
    arguments as objects, no grad-only keys."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if k != "train"}
        if m["role"] == "assistant":
            reasoning, content = _split_reasoning(m)
            m = {**m, "content": content}
            m.pop("reasoning", None)
            m.pop("reasoning_content", None)
            if reasoning.strip():
                m["reasoning_content"] = reasoning
            calls = []
            for call in m.get("tool_calls") or []:
                fn = dict(call.get("function") or call)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                calls.append({**call, "function": fn} if "function" in call else {"function": fn})
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return out


def upstream_text(case, enable_thinking):
    """The official template's text for a fixture case (see the module docstring)."""
    from transformers.utils.chat_template_utils import render_jinja_template

    revision = case["options"]["template_revision"]
    template = (TEMPLATES / UPSTREAM[revision]).read_text()
    messages = _canonical(case["messages"])
    opts: dict = {}
    if case["options"].get("preserve_thinking"):
        opts["preserve_thinking"] = True
    if case["options"].get("reasoning_effort") is not None:
        opts["reasoning_effort"] = case["options"]["reasoning_effort"]

    def render(msgs, **kw):
        return render_jinja_template(
            conversations=[msgs], tools=case["tools"], chat_template=template, bos_token="<bos>",
            enable_thinking=enable_thinking, **opts, **kw,
        )[0][0]

    if case["options"].get("add_generation_prompt"):
        return render(messages, add_generation_prompt=True)
    full = render(messages)
    final = max((i for i, m in enumerate(case["messages"]) if m["role"] == "assistant" and m.get("train", True)), default=-1)
    # Large Gemma 4: a trained final answer without reasoning starts as the thinking-off
    # generation prompt does, with an empty thought channel.
    before = [m["role"] for m in case["messages"][:final] if m["role"] != "tool"]
    if revision == "gemma4@1" and before and not enable_thinking and before[-1] != "assistant":
        head = render(messages[:final])
        assert full.startswith(head + "<|turn>model\n"), (case["name"], head, full)
        return render(messages[:final], add_generation_prompt=True) + full[len(head) + len("<|turn>model\n") :]
    return full

U = {"role": "user", "content": "What is 2+2?"}
U2 = {"role": "user", "content": "And 3+3?"}
SYS = {"role": "system", "content": "Be brief."}
CALL = {"id": "c1", "type": "function", "function": {"name": "add", "arguments": {"a": 2, "b": 2}}}
TOOL = {"role": "tool", "tool_call_id": "c1", "content": "4"}
TOOLS = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]


def a(content, **kw):
    return {"role": "assistant", "content": content, **kw}


AUTO = {"train_on": "last", "thinking": "auto", "preserve_thinking": False}
chats = [
    ("a plain answer gets an empty think block", [U, a("4")], AUTO),
    ("a system prompt and two turns: earlier reasoning is dropped", [SYS, U, a("<think>add</think>4"), U2, a("<think>\nadd again\n</think>\n\n6")], AUTO),
    ("all_assistant with preserve_thinking keeps and trains both", [U, a("<think>add</think>4"), U2, a("<think>more</think>6")], {**AUTO, "train_on": "all_assistant", "preserve_thinking": True}),
    ("reasoning_content is reasoning", [U, a("4", reasoning_content="2 and 2")], {**AUTO, "thinking": "on"}),
    ("a bare </think> is reasoning", [U, a("adding\n</think>\n\n4")], {**AUTO, "thinking": "on"}),
    ("an empty think block is no reasoning", [U, a("<think>\n\n</think>\n\n4")], {**AUTO, "thinking": "off"}),
    ("an empty think block fails thinking=on", [U, a("<think></think>4")], {**AUTO, "thinking": "on"}),
    ("reasoning fails thinking=off", [U, a("4", reasoning_content="sum")], {**AUTO, "thinking": "off"}),
    ("an untrained turn's reasoning is no conflict", [U, a("<think>x</think>4", train=False), U2, a("6")], {**AUTO, "thinking": "off"}),
    ("train on a user turn is an error", [{**U, "train": True}, a("4")], AUTO),
    ("train=false on the last answer, train=true on an earlier one", [U, a("4", train=True), U2, a("6", train=False)], AUTO),
    ("a tool call, its result and the answer after it keep their reasoning", [U, a("<think>call add</think>", tool_calls=[CALL]), TOOL, {**TOOL, "content": "also 4"}, a("<think>got it</think>It is 4.")], AUTO),
    ("tools go in the system prompt", [SYS, U, a("", tool_calls=[CALL, {"name": "noop", "arguments": "{}"}]), TOOL, a("4")], {**AUTO, "tools": TOOLS}),
    ("tools without a system prompt", [U, a("4")], {**AUTO, "tools": TOOLS}),
    ("content parts and a trailing user turn", [{"role": "user", "content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]}, a("hello"), U2], AUTO),
    ("unicode", [{"role": "user", "content": "Grüße, 東京?"}, a("<think>ü</think>Tōkyō")], AUTO),
]
CALL2 = {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"query": "Paris", "limit": 3, "exact": true, "tags": ["a", "b"], "filter": null}'}}
RICH_TOOLS = [
    {"type": "function", "function": {"name": "lookup", "description": "Search the index.", "parameters": {
        "type": "object", "required": ["query"], "properties": {
            "query": {"type": "string", "description": "Text to find."},
            "limit": {"type": "integer", "description": "At most this many.", "nullable": True},
            "mode": {"type": "string", "enum": ["fast", "exact"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "filter": {"type": "object", "properties": {"Year": {"type": "integer"}, "author": {"type": "string"}}, "required": ["author"]},
        }}}},
    {"type": "function", "function": {"name": "noop", "description": "Nothing.", "parameters": {"type": "object", "properties": {}}}},
]
QWEN35_CHATS = [
    # Shared semantics on the Qwen3.5+ / Gemma 4 templates (system prompts, thinking, tools).
    ("a plain answer", [U, a("4")], AUTO),
    ("a system prompt, two turns, earlier reasoning dropped", [SYS, U, a("<think>add</think>4"), U2, a("6", reasoning_content="add again")], AUTO),
    ("thinking on", [SYS, U, a("4", reasoning_content="2 and 2")], {**AUTO, "thinking": "on"}),
    ("thinking off", [U, a("4")], {**AUTO, "thinking": "off"}),
    ("all_assistant with preserve_thinking", [U, a("4", reasoning_content="add"), U2, a("6", reasoning_content="more")], {**AUTO, "train_on": "all_assistant", "preserve_thinking": True}),
    ("a tool call, its results and the answer", [U, a("Let me add.", reasoning_content="call add", tool_calls=[CALL]), TOOL, {**TOOL, "content": "also 4"}, a("It is 4.", reasoning_content="got it")], {**AUTO, "tools": TOOLS}),
    ("typed tool arguments", [SYS, U, a("", tool_calls=[CALL2]), {"role": "tool", "tool_call_id": "c2", "content": '{"hits": 2}'}, a("Two hits.")], {**AUTO, "tools": RICH_TOOLS}),
    ("an unanswered tool call ends the record", [U, a("", tool_calls=[CALL])], {**AUTO, "tools": TOOLS}),
    ("tool calls with preserve_thinking", [U, a("", reasoning_content="use add", tool_calls=[CALL]), TOOL, a("4"), U2, a("6")], {**AUTO, "tools": TOOLS, "preserve_thinking": True}),
    ("whitespace is trimmed", [{"role": "system", "content": "  Be brief.\n"}, {"role": "user", "content": "\n What? "}, a("  4  ")], AUTO),
    ("unicode", [{"role": "user", "content": "Grüße, 東京?"}, a("Tōkyō", reasoning_content="ü")], AUTO),
    ("a generation prompt, thinking on", [SYS, U], {**AUTO, "add_generation_prompt": True, "enable_thinking": True}),
    ("a generation prompt, thinking off", [U, a("4"), U2], {**AUTO, "add_generation_prompt": True, "enable_thinking": False}),
    ("a generation prompt after a tool result", [U, a("", tool_calls=[CALL]), TOOL], {**AUTO, "tools": TOOLS, "add_generation_prompt": True, "enable_thinking": True}),
    ("no user message is an error", [SYS, a("hi")], AUTO),
    ("reasoning fails thinking=off", [U, a("4", reasoning_content="sum")], {**AUTO, "thinking": "off"}),
]

render = []


def add_case(name, messages, opts, revision=None):
    opts = dict(opts)
    tools = opts.pop("tools", None)
    if revision is not None:
        opts["template_revision"] = revision
    try:
        r = render_chat(messages, tools=tools, **opts)
        expected = {"text": r.text, "trained_text": r.trained_text}
    except RecipeDataError:
        expected = {"error": True}
    case = {"name": name if revision is None else f"{revision}: {name}", "messages": messages, "tools": tools, "options": opts, **expected}
    # Qwen3.5's template has no preserve_thinking: grad keeps the reasoning, as Qwen3.6's does.
    if revision is not None and "text" in expected and not (revision == "qwen3.5@1" and opts.get("preserve_thinking")):
        case["upstream"] = True
        case["enable_thinking"] = opts.get("enable_thinking", True) if opts.get("add_generation_prompt") else (
            opts.get("thinking") == "on" or (opts.get("thinking") == "auto" and any(
                m["role"] == "assistant" and _split_reasoning(m)[0].strip() and (m.get("train") or m is messages[-1] or opts.get("train_on") == "all_assistant")
                for m in messages
            ))
        )
        want = upstream_text(case, case["enable_thinking"])
        assert want == r.text, f"{case['name']}:\n--- upstream\n{want!r}\n--- grad\n{r.text!r}"
    render.append(case)


for name, messages, opts in chats:
    add_case(name, messages, opts)
for revision in (*QWEN35_REVISIONS, *GEMMA4_REVISIONS):
    for name, messages, opts in QWEN35_CHATS:
        add_case(name, messages, opts, revision)
for effort in ("low", "medium", "xhigh"):
    add_case(
        f"reasoning_effort={effort} with system prompt",
        [SYS, U, a("4", reasoning_content="2 and 2")],
        {**AUTO, "thinking": "on", "reasoning_effort": effort},
        "qwen3.8@1",
    )
    add_case(
        f"reasoning_effort={effort} without system prompt",
        [U, a("4", reasoning_content="2 and 2")],
        {**AUTO, "thinking": "on", "reasoning_effort": effort},
        "qwen3.8@1",
    )
    add_case(
        f"reasoning_effort={effort} with tools",
        [SYS, U, a("Let me add.", reasoning_content="call add", tool_calls=[CALL]), TOOL, a("4", reasoning_content="done")],
        {**AUTO, "thinking": "on", "reasoning_effort": effort, "tools": TOOLS},
        "qwen3.8@1",
    )
    add_case(
        f"reasoning_effort={effort} generation prompt",
        [SYS, U],
        {**AUTO, "add_generation_prompt": True, "enable_thinking": True, "reasoning_effort": effort},
        "qwen3.8@1",
    )
add_case(
    "reasoning_effort=low with thinking off",
    [U, a("4")],
    {**AUTO, "thinking": "off", "reasoning_effort": "low"},
    "qwen3.8@1",
)

records = [
    ("chat messages", {"messages": [U, a("4")]}),
    ("a trailing user turn is part of the prompt", {"messages": [U, a("4"), U2]}),
    ("several trailing assistant turns", {"messages": [U, a("4"), a("Anything else?")]}),
    ("a tool-call trajectory", {"schema": "grad.trajectory/1", "input": {"messages": [SYS, U]}, "output": {"turns": [a("", tool_calls=[CALL]), TOOL, a("4")]}}),
    ("messages win over input.messages", {"messages": [U2, a("6")], "input": {"messages": [U]}, "output": {"turns": [a("4")]}}),
    ("prompt and completion", {"prompt": "What is 2+2?", "completion": "4"}),
    ("prompt as messages", {"prompt": [SYS, U], "completion": [a("4")]}),
    ("a group_id wins", {"group_id": "g1", "messages": [U, a("4")]}),
    ("only a system prompt", {"messages": [SYS, a("hi")]}),
    ("no prompt", {"messages": [a("4")]}),
    ("unicode", {"messages": [{"role": "user", "content": "Grüße, 東京?"}, a("x")]}),
]
prompts = [{"name": n, "record": r, "prompt": prompt_messages(r), "key": prompt_key(r)} for n, r in records]

Path(__file__).with_name("render_parity.json").write_text(
    json.dumps({"render": render, "prompts": prompts}, indent=1, ensure_ascii=False) + "\n"
)
