"""Pinned chat templates and loss masks.

``qwen3@3`` reproduces the Hugging Face Qwen3 ``chat_template`` text exactly (the test suite
checks it against ``tokenizer.apply_chat_template`` with the upstream template), and splits
the text into segments marked trained / not trained:

- Only assistant turns can be trained. ``train_on="last"`` trains the final assistant turn,
  ``"all_assistant"`` every assistant turn; ``"train": true|false`` on a message overrides it.
  ``"train": true`` on a user, system or tool message is an error.
- A trained span starts after ``<|im_start|>assistant\\n`` and ends with ``<|im_end|>``.
- Thinking: the final assistant turn is rendered with a ``<think>`` block. When the target has
  reasoning, the block is trained. When it has none (``thinking="auto"`` or ``"off"``), the
  empty ``<think>\\n\\n</think>\\n\\n`` is rendered but masked: it is what Qwen3's generation
  prompt contains with thinking off, so the model learns to answer directly.
- Earlier assistant turns lose their reasoning, as upstream, unless ``preserve_thinking``.

``qwen3.5@1``, ``qwen3.6@1`` and ``qwen3.8@1`` (Qwen3.5 / 3.6 / 3.8) and ``gemma4@1`` / ``gemma4-e@1``
(Gemma 4; E2B/E4B) reproduce those models' Hugging Face templates the same way (the shared fixture
``tests/fixtures/render_parity.json`` checks them against ``apply_chat_template``), with grad's
loss-mask rules on top. Two choices apply to every template: reasoning is read from
``reasoning_content`` (or ``reasoning``) or a leading ``<think>...</think>`` in the content, and a
trained final turn starts exactly as the served generation prompt does with thinking on (it has
reasoning) or off (it has none). Qwen3.8 defaults to xhigh effort with thinking on. Low adds a brief
reasoning instruction and medium omits the instruction. Qwen3.8 keeps prior reasoning. Gemma 4 trains a tool-calling turn up to and including the
``<|tool_response>`` token the model stops on; the tool's answer is not trained.

Tokenization runs once over the whole rendered string (with offsets), so token boundaries are
exactly those of the full prompt; a token is trained when it starts inside a trained segment.
A tokenized example is two numpy arrays (int32 ids, bool mask): 5 bytes a token, where tuples
of Python ints took about 48 (a 1M-example SFT dataset is held in memory for the whole run).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .errors import RecipeConfigError, RecipeDataError
from .multimodal import MediaItem, MediaResolver, check_media_counts, expand_rendered

# systemone@1 (linden-1) uses ChatML framing identical to qwen3@3 for the prompts it reads.
CHATML_REVISIONS = ("qwen3@3", "systemone@1")
# Qwen3.5+ (version 35, 36, 38) and Gemma 4 (large, E-series) templates.
QWEN35_REVISIONS = {"qwen3.5@1": 35, "qwen3.6@1": 36, "qwen3.8@1": 38}
GEMMA4_REVISIONS = {"gemma4@1": False, "gemma4-e@1": True}
_INKLING_SHORT_NAME = re.compile(r"[A-Za-z0-9_-]{0,64}")
TEMPLATE_REVISIONS = ("inkling2@1", *CHATML_REVISIONS, *QWEN35_REVISIONS, *GEMMA4_REVISIONS)
THINKING_MODES = ("auto", "on", "off")
REASONING_EFFORTS = ("low", "medium", "xhigh")


@dataclass(frozen=True)
class Segment:
    text: str
    trained: bool


@dataclass(frozen=True)
class RenderedChat:
    segments: tuple[Segment, ...]
    template_revision: str
    media: tuple[MediaItem, ...] = ()

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)

    @property
    def trained_text(self) -> str:
        return "".join(s.text for s in self.segments if s.trained)


@dataclass(frozen=True)
class TokenizedExample:
    input_ids: np.ndarray  # int32 [T]
    trained: np.ndarray  # bool [T]
    truncated: bool
    media: tuple[MediaItem, ...] = ()
    trained_before_truncation: int = 0  # trainable tokens before max_len truncation

    @property
    def num_trained(self) -> int:
        return int(np.count_nonzero(self.trained))


_ALLOWED_MEDIA_ROLES = frozenset({"user", "tool"})


def _render_content_parts(
    content: Any,
    *,
    role: str,
    record_id: str,
    template_revision: str,
    media_out: list[MediaItem],
    trim_text_parts: bool = False,
    media_resolver: MediaResolver | None = None,
) -> str:
    """Render message content, validating and extracting multimodal parts in appearance order."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    out: list[str] = []
    for part_idx, part in enumerate(content):
        if isinstance(part, str):
            out.append(part.strip() if trim_text_parts else part)
            continue
        if not isinstance(part, dict):
            continue
        where = f"Record '{record_id}' ({role}) content[{part_idx}]"
        ptype = part.get("type")
        if ptype is None or ptype == "text":
            txt = str(part.get("text", ""))
            out.append(txt.strip() if trim_text_parts else txt)
            continue
        if ptype in ("video", "video_url"):
            raise RecipeDataError(f"{where}: video inputs are not supported.")
        if ptype in ("image", "audio"):
            raise RecipeDataError(
                f"{where}: unsupported content part type {ptype!r}; use OpenAI 'image_url' or 'input_audio'."
            )
        if ptype == "image_url":
            if role not in _ALLOWED_MEDIA_ROLES:
                raise RecipeDataError(f"{where}: image parts are only allowed in 'user' and 'tool' messages.")
            img_obj = part.get("image_url")
            url = img_obj.get("url") if isinstance(img_obj, dict) else None
            item = MediaItem.from_data_uri(url, where=where, media_resolver=media_resolver)
            if template_revision in QWEN35_REVISIONS:
                out.append("<|vision_start|><|image_pad|><|vision_end|>")
            elif template_revision in GEMMA4_REVISIONS:
                out.append("<|image|>")
            else:
                raise RecipeDataError(f"{where}: template '{template_revision}' does not support image inputs.")
            media_out.append(item)
            continue
        if ptype == "input_audio":
            if role not in _ALLOWED_MEDIA_ROLES:
                raise RecipeDataError(f"{where}: audio parts are only allowed in 'user' and 'tool' messages.")
            item = MediaItem.from_audio_part(part.get("input_audio"), where=where, media_resolver=media_resolver)
            if template_revision == "gemma4-e@1":
                out.append("<|audio|>")
            else:
                raise RecipeDataError(f"{where}: template '{template_revision}' does not support audio inputs.")
            media_out.append(item)
            continue
        if "text" in part:
            txt = str(part.get("text", ""))
            out.append(txt.strip() if trim_text_parts else txt)
    return "".join(out)


def _render_gemma4_tool_content(
    content: Any,
    *,
    record_id: str,
    template_revision: str,
    media_out: list[MediaItem],
    media_resolver: MediaResolver | None = None,
) -> tuple[str, str]:
    """Gemma 4 tool response: text goes inside ``format_tool_response_block``, media placeholders follow."""
    if not isinstance(content, list):
        return message_text(content), ""
    texts: list[str] = []
    media_tokens: list[str] = []
    for part_idx, part in enumerate(content):
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        where = f"Record '{record_id}' (tool) content[{part_idx}]"
        ptype = part.get("type")
        if ptype is None or ptype == "text":
            texts.append(str(part.get("text", "")))
        elif ptype in ("video", "video_url"):
            raise RecipeDataError(f"{where}: video inputs are not supported.")
        elif ptype in ("image", "audio"):
            raise RecipeDataError(
                f"{where}: unsupported content part type {ptype!r}; use OpenAI 'image_url' or 'input_audio'."
            )
        elif ptype == "image_url":
            img_obj = part.get("image_url")
            url = img_obj.get("url") if isinstance(img_obj, dict) else None
            media_out.append(MediaItem.from_data_uri(url, where=where, media_resolver=media_resolver))
            media_tokens.append("<|image|>")
        elif ptype == "input_audio":
            item = MediaItem.from_audio_part(part.get("input_audio"), where=where, media_resolver=media_resolver)
            if template_revision != "gemma4-e@1":
                raise RecipeDataError(f"{where}: template '{template_revision}' does not support audio inputs.")
            media_out.append(item)
            media_tokens.append("<|audio|>")
        elif "text" in part:
            texts.append(str(part.get("text", "")))
    return "".join(texts), "".join(media_tokens)


def message_text(content: Any) -> str:
    """OpenAI-style content: a string, or a list of parts with ``text``."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, (str, dict))
        )
    return str(content)


def _tojson(value: Any) -> str:
    # transformers' chat-template `tojson` filter: json.dumps(ensure_ascii=False).
    return json.dumps(value, ensure_ascii=False)


def _split_reasoning(msg: dict[str, Any]) -> tuple[str, str]:
    content = message_text(msg.get("content"))
    reasoning = msg.get("reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = msg.get("reasoning")
    if isinstance(reasoning, str):
        return reasoning, content
    if "</think>" in content:
        reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        content = content.split("</think>")[-1].lstrip("\n")
        return reasoning, content
    return "", content


def _tool_calls_text(tool_calls: Any, content: str) -> str:
    out: list[str] = []
    for i, call in enumerate(tool_calls or []):
        if not isinstance(call, dict):
            raise RecipeDataError(f"tool_calls entries must be objects, got {call!r}.")
        if (i == 0 and content) or i > 0:
            out.append("\n")
        fn = call.get("function") or call
        args = fn.get("arguments", {})
        out.append('<tool_call>\n{"name": "')
        out.append(str(fn.get("name", "")))
        out.append('", "arguments": ')
        out.append(args if isinstance(args, str) else _tojson(args))
        out.append("}\n</tool_call>")
    return "".join(out)


def _last_query_index(messages: Sequence[dict[str, Any]]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        content = msg.get("content")
        if (
            msg.get("role") == "user"
            and isinstance(content, str)
            and not (content.startswith("<tool_response>") and content.endswith("</tool_response>"))
        ):
            return index
    return len(messages) - 1


def render_chat(
    messages: Sequence[dict[str, Any]],
    *,
    record_id: str = "record",
    tools: Sequence[dict[str, Any]] | None = None,
    train_on: str = "last",
    thinking: str = "auto",
    preserve_thinking: bool = False,
    reasoning_effort: str | None = None,
    add_generation_prompt: bool = False,
    enable_thinking: bool = True,
    template_revision: str = "qwen3@3",
    media_resolver: MediaResolver | None = None,
) -> RenderedChat:
    if template_revision not in TEMPLATE_REVISIONS:
        raise RecipeConfigError(f"Template '{template_revision}' has no chat renderer.")
    if thinking not in THINKING_MODES:
        raise RecipeConfigError(
            f"thinking='{thinking}' is not supported by {template_revision}; use one of {list(THINKING_MODES)}."
        )
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise RecipeConfigError(
            f"reasoning_effort='{reasoning_effort}' is not supported; use one of {list(REASONING_EFFORTS)}."
        )
    if not messages:
        raise RecipeDataError(f"Record '{record_id}' has no messages.")
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant", "tool"):
            raise RecipeDataError(f"Record '{record_id}' has a message with an invalid role: {msg!r}.")
    turns = _assistant_turns(messages, record_id, train_on, thinking)
    media_out: list[MediaItem] = []
    if template_revision == "inkling2@1":
        def plain(content: Any) -> bool:
            return isinstance(content, str) or isinstance(content, list) and all(
                isinstance(part, dict) and part.get("type") in ("text", "input_text")
                and isinstance(part.get("text"), str) for part in content
            )

        def reasoning_only(msg: dict[str, Any]) -> bool:
            return msg["role"] == "assistant" and msg.get("content") is None and bool(_split_reasoning(msg)[0].strip())

        if tools or any(m["role"] == "tool" or m.get("tool_calls") or not (
            plain(m.get("content")) or reasoning_only(m)
        ) for m in messages):
            raise RecipeDataError("Inkling supports plain text messages only.")
        # Inkling generates its own message_model header. The pinned template
        # adds no generation suffix, and controls thinking via the effort level.
        disabled = thinking == "off" or (add_generation_prompt and not enable_thinking)
        effort = "0" if disabled else {"low": "0.2", "medium": "0.7", "xhigh": "0.99"}.get(reasoning_effort, "0.9")
        prefix = Segment(f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>", False)
        segs = []
        emitted = False
        for i, msg in enumerate(messages):
            role = msg["role"]
            if not emitted and role != "system":
                segs.append(prefix)
                emitted = True
            if role != "assistant":
                segs.append(Segment(f"<|message_{role}|><|content_text|>{message_text(msg['content'])}<|end_message|>", False))
                continue
            reasoning, answer = _split_reasoning(msg)
            name = "" if msg.get("name") is None else msg["name"]
            if not _valid_inkling_name(name):
                raise RecipeDataError("Invalid Inkling assistant name.")
            header = "<|message_model|>" + name
            body = f"{header}<|content_thinking|>{reasoning}<|end_message|>" if reasoning else ""
            if answer or not reasoning:
                body += f"{header}<|content_text|>{answer}<|end_message|>"
            segs.append(Segment(body + "<|content_model_end_sampling|>", turns[i].trained))
        if not emitted:
            segs.append(prefix)
    elif template_revision in QWEN35_REVISIONS:
        segs = _render_qwen35(
            messages, turns, record_id=record_id, tools=tools, version=QWEN35_REVISIONS[template_revision],
            preserve_thinking=preserve_thinking, reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=_enable_thinking(turns, thinking, add_generation_prompt, enable_thinking),
            template_revision=template_revision, media_out=media_out, media_resolver=media_resolver,
        )
    elif template_revision in GEMMA4_REVISIONS:
        segs = _render_gemma4(
            messages, turns, record_id=record_id, tools=tools, small=GEMMA4_REVISIONS[template_revision],
            preserve_thinking=preserve_thinking, add_generation_prompt=add_generation_prompt,
            enable_thinking=_enable_thinking(turns, thinking, add_generation_prompt, enable_thinking),
            template_revision=template_revision, media_out=media_out, media_resolver=media_resolver,
        )
    else:
        segs = _render_qwen3(
            messages, record_id=record_id, tools=tools, train_on=train_on, thinking=thinking,
            preserve_thinking=preserve_thinking, add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking, template_revision=template_revision, media_out=media_out,
            media_resolver=media_resolver,
        )
    check_media_counts(media_out, where=record_id)
    return RenderedChat(segments=tuple(segs), template_revision=template_revision, media=tuple(media_out))


@dataclass(frozen=True)
class _Turn:
    trained: bool
    reasoning: str
    content: str


def _assistant_turns(
    messages: Sequence[dict[str, Any]], record_id: str, train_on: str, thinking: str
) -> dict[int, _Turn]:
    """Every assistant message's reasoning, content and whether it is trained (grad's rules, for
    the Qwen3.5+ and Gemma 4 renderers)."""
    last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    turns: dict[int, _Turn] = {}
    for index, msg in enumerate(messages):
        explicit = msg.get("train")
        if msg["role"] != "assistant":
            if explicit is not None and bool(explicit):
                raise RecipeDataError(
                    f"Record '{record_id}': only assistant turns can be trained (message {index} is '{msg['role']}')."
                )
            continue
        trained = bool(explicit) if explicit is not None else (train_on == "all_assistant" or index == last)
        reasoning, content = _split_reasoning(msg)
        reasoning = reasoning.strip()
        if trained and thinking == "off" and reasoning:
            raise RecipeDataError(f"Record '{record_id}' message {index} contains reasoning but thinking='off'.")
        if trained and thinking == "on" and not reasoning:
            raise RecipeDataError(f"Record '{record_id}' message {index} has no <think> reasoning but thinking='on'.")
        turns[index] = _Turn(trained, reasoning, content.strip())
    return turns


def _enable_thinking(turns: dict[int, _Turn], thinking: str, add_generation_prompt: bool, enable: bool) -> bool:
    """What the served request had as ``enable_thinking``: the caller's choice for a prompt, else
    on when the trained answer reasons (``thinking='auto'``) or thinking is on."""
    if add_generation_prompt:
        return enable
    if thinking != "auto":
        return thinking == "on"
    return any(t.trained and t.reasoning for t in turns.values())


def _tool_call_parts(call: Any, record_id: str) -> tuple[str, Any]:
    """(name, arguments) of an OpenAI-style tool call; JSON-string arguments are parsed."""
    if not isinstance(call, dict):
        raise RecipeDataError(f"tool_calls entries must be objects, got {call!r}.")
    fn = call.get("function") or call
    args = fn.get("arguments")
    if isinstance(args, str) and args.strip():
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            raise RecipeDataError(f"Record '{record_id}': tool call arguments are not JSON: {args[:80]!r}.") from exc
    return str(fn.get("name", "")), args


def _render_qwen3(
    messages: Sequence[dict[str, Any]],
    *,
    record_id: str,
    tools: Sequence[dict[str, Any]] | None,
    train_on: str,
    thinking: str,
    preserve_thinking: bool,
    add_generation_prompt: bool,
    enable_thinking: bool,
    template_revision: str = "qwen3@3",
    media_out: list[MediaItem] | None = None,
    media_resolver: MediaResolver | None = None,
) -> list[Segment]:
    segs: list[Segment] = []
    media_sink = media_out if media_out is not None else []
    for msg in messages:
        if isinstance(msg.get("content"), list):
            _render_content_parts(
                msg.get("content"),
                role=msg["role"],
                record_id=record_id,
                template_revision=template_revision,
                media_out=media_sink,
                media_resolver=media_resolver,
            )

    def emit(text: str, trained: bool = False) -> None:
        if text:
            segs.append(Segment(text, trained))

    first_is_system = messages[0].get("role") == "system"
    if tools:
        emit("<|im_start|>system\n")
        if first_is_system:
            emit(message_text(messages[0].get("content")) + "\n\n")
        emit(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for tool in tools:
            emit("\n" + _tojson(tool))
        emit(
            "\n</tools>\n\nFor each function call, return a json object with function name and "
            "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
        )
    elif first_is_system:
        emit("<|im_start|>system\n" + message_text(messages[0].get("content")) + "<|im_end|>\n")

    last_query = _last_query_index(messages)
    last_assistant = max(
        (i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1
    )
    n = len(messages)
    for index, msg in enumerate(messages):
        role = msg["role"]
        explicit = msg.get("train")
        if explicit is not None and role != "assistant" and bool(explicit):
            raise RecipeDataError(
                f"Record '{record_id}': only assistant turns can be trained (message {index} is '{role}')."
            )
        if role == "user" or (role == "system" and index != 0):
            emit(f"<|im_start|>{role}\n{message_text(msg.get('content'))}<|im_end|>\n")
        elif role == "tool":
            if index == 0 or messages[index - 1].get("role") != "tool":
                emit("<|im_start|>user")
            emit("\n<tool_response>\n" + message_text(msg.get("content")) + "\n</tool_response>")
            if index == n - 1 or messages[index + 1].get("role") != "tool":
                emit("<|im_end|>\n")
        elif role == "assistant":
            trained = (
                bool(explicit)
                if explicit is not None
                else (train_on == "all_assistant" or index == last_assistant)
            )
            reasoning, content = _split_reasoning(msg)
            has_reasoning = bool(reasoning.strip("\n").strip())
            if trained and thinking == "off" and has_reasoning:
                raise RecipeDataError(
                    f"Record '{record_id}' message {index} contains reasoning but thinking='off'."
                )
            if trained and thinking == "on" and not has_reasoning:
                raise RecipeDataError(
                    f"Record '{record_id}' message {index} has no <think> reasoning but thinking='on'."
                )
            emit("<|im_start|>assistant\n")
            show_think = index > last_query and (index == n - 1 or bool(reasoning))
            if preserve_thinking and (has_reasoning or thinking == "off" or not enable_thinking):
                show_think = True
            if show_think:
                think = "<think>\n" + reasoning.strip("\n") + "\n</think>\n\n"
                emit(think, trained and has_reasoning)
                body = content.lstrip("\n")
            else:
                body = content
            emit(body + _tool_calls_text(msg.get("tool_calls"), content) + "<|im_end|>", trained)
            emit("\n")

    if add_generation_prompt:
        emit("<|im_start|>assistant\n")
        if not enable_thinking:
            emit("<think>\n\n</think>\n\n")
    return segs


QWEN35_TOOLS = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>{tools}\n</tools>\n\nIf you choose to call a "
    "function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for "
    "the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide "
    "optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If "
    "there is no function call available, answer the question like normal with your current knowledge and do not "
    "tell the user about function calls\n</IMPORTANT>"
)
QWEN38_REASONING = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
)
QWEN38_REASONING_EFFORTS: dict[str, str] = {
    "xhigh": QWEN38_REASONING,
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration."
    ),
}


def _jinja_string(value: Any) -> str:
    """Jinja's ``|string`` of a JSON value (Python ``str``: True, None, 1.5)."""
    return value if isinstance(value, str) else str(value)


def _qwen35_arg(value: Any, version: int) -> str:
    if isinstance(value, str):
        return value
    if version >= 36 or isinstance(value, (dict, list)):
        return _tojson(value)
    return _jinja_string(value)


def _is_tool_response(text: str) -> bool:
    return text.startswith("<tool_response>") and text.endswith("</tool_response>")


def _render_qwen35(
    messages: Sequence[dict[str, Any]],
    turns: dict[int, _Turn],
    *,
    record_id: str,
    tools: Sequence[dict[str, Any]] | None,
    version: int,
    preserve_thinking: bool,
    reasoning_effort: str | None = None,
    add_generation_prompt: bool,
    enable_thinking: bool,
    template_revision: str = "qwen3.5@1",
    media_out: list[MediaItem] | None = None,
    media_resolver: MediaResolver | None = None,
) -> list[Segment]:
    """Qwen3.5 / 3.6 / 3.8 ``chat_template.jinja``: every content is trimmed, an assistant turn after
    the last user query always carries a ``<think>`` block, tool calls are XML parameters."""
    segs: list[Segment] = []
    media_sink = media_out if media_out is not None else []

    def emit(text: str, trained: bool = False) -> None:
        if text:
            segs.append(Segment(text, trained))

    text = [
        _render_content_parts(
            m.get("content"),
            role=m["role"],
            record_id=record_id,
            template_revision=template_revision,
            media_out=media_sink,
            media_resolver=media_resolver,
        ).strip()
        for m in messages
    ]
    effort = "xhigh" if reasoning_effort is None else reasoning_effort
    instructions = QWEN38_REASONING_EFFORTS[effort] if version >= 38 and enable_thinking else ""
    first_is_system = messages[0]["role"] == "system"
    system = text[0] if first_is_system else ""
    if tools:
        listed = "".join("\n" + _tojson(tool) for tool in tools)
        emit(
            "<|im_start|>system\n" + (instructions + "\n\n" if instructions else "") + QWEN35_TOOLS.format(tools=listed)
            + ("\n\n" + system if system else "") + "<|im_end|>\n"
        )
    elif version < 38 and first_is_system:
        emit("<|im_start|>system\n" + system + "<|im_end|>\n")
    elif system or instructions:
        emit("<|im_start|>system\n" + "\n\n".join(p for p in (instructions, system) if p) + "<|im_end|>\n")

    last_query = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user" and not _is_tool_response(text[i])),
        None,
    )
    if last_query is None:
        raise RecipeDataError(f"Record '{record_id}' has no user message.")
    n = len(messages)
    for index, msg in enumerate(messages):
        role = msg["role"]
        if role == "system":
            if index != 0:
                raise RecipeDataError(f"Record '{record_id}': a system message must come first (message {index}).")
        elif role == "user":
            emit(f"<|im_start|>user\n{text[index]}<|im_end|>\n")
        elif role == "tool":
            if index > 0 and messages[index - 1]["role"] != "tool":
                emit("<|im_start|>user")
            emit("\n<tool_response>\n" + text[index] + "\n</tool_response>")
            if index == n - 1 or messages[index + 1]["role"] != "tool":
                emit("<|im_end|>\n")
        else:
            turn = turns[index]
            emit("<|im_start|>assistant\n")
            if index > last_query or preserve_thinking or version >= 38:
                if turn.trained and bool(turn.reasoning):
                    emit("<think>\n")
                    emit(turn.reasoning + "\n</think>\n\n", True)
                else:
                    emit("<think>\n" + turn.reasoning + "\n</think>\n\n", False)
            calls = []
            for i, call in enumerate(msg.get("tool_calls") or []):
                name, args = _tool_call_parts(call, record_id)
                head = ("\n\n" if turn.content else "") if i == 0 else "\n"
                calls.append(f"{head}<tool_call>\n<function={name}>\n")
                if isinstance(args, dict) and not (version >= 38 and args == ""):
                    for key, value in args.items():
                        calls.append(f"<parameter={key}>\n{_qwen35_arg(value, version)}\n</parameter>\n")
                calls.append("</function>\n</tool_call>")
            emit(turn.content + "".join(calls) + "<|im_end|>", turn.trained)
            emit("\n")

    if add_generation_prompt:
        emit("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return segs


def _dictsort(mapping: dict[str, Any]) -> list[tuple[str, Any]]:
    """Jinja's ``dictsort``: by key, case-insensitively."""
    return sorted(mapping.items(), key=lambda kv: str(kv[0]).lower())


def _gemma_arg(value: Any, escape_keys: bool = True) -> str:
    """Gemma 4's ``format_argument`` macro."""
    if value is None:
        return "null"
    if isinstance(value, str):
        return '<|"|>' + value + '<|"|>'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        items = (
            ('<|"|>' + str(k) + '<|"|>' if escape_keys else str(k)) + ":" + _gemma_arg(v, escape_keys)
            for k, v in _dictsort(value)
        )
        return "{" + ",".join(items) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_gemma_arg(v, escape_keys) for v in value) + "]"
    return str(value)


_GEMMA_STANDARD_KEYS = ("description", "type", "properties", "required", "nullable")


def _gemma_parameters(properties: dict[str, Any], filter_keys: bool = False) -> str:
    """Gemma 4's ``format_parameters`` macro (the JSON-schema properties of a tool)."""
    out: list[str] = []
    for key, value in _dictsort(properties):
        if filter_keys and key in _GEMMA_STANDARD_KEYS:
            continue
        value = value if isinstance(value, dict) else {}
        kind = str(value.get("type", "")).upper()
        fields: list[str] = []
        if value.get("description"):
            fields.append('description:<|"|>' + str(value["description"]) + '<|"|>')
        if kind == "STRING" and value.get("enum"):
            fields.append("enum:" + _gemma_arg(value["enum"]))
        elif kind == "ARRAY" and isinstance(value.get("items"), dict) and value["items"]:
            items = value["items"]
            parts: list[str] = []
            for item_key, item_value in _dictsort(items):
                if item_value is None:
                    continue
                if item_key == "properties":
                    inner = _gemma_parameters(item_value) if isinstance(item_value, dict) else ""
                    parts.append("properties:{" + inner + "}")
                elif item_key == "required":
                    parts.append("required:[" + ",".join('<|"|>' + str(r) + '<|"|>' for r in item_value) + "]")
                elif item_key == "type":
                    upper = item_value.upper() if isinstance(item_value, str) else [str(t).upper() for t in item_value]
                    parts.append("type:" + _gemma_arg(upper))
                else:
                    parts.append(f"{item_key}:" + _gemma_arg(item_value))
            fields.append("items:{" + ",".join(parts) + "}")
        if value.get("nullable"):
            fields.append("nullable:true")
        if kind == "OBJECT":
            if isinstance(value.get("properties"), dict):
                fields.append("properties:{" + _gemma_parameters(value["properties"]) + "}")
            else:
                fields.append("properties:{" + _gemma_parameters(value, filter_keys=True) + "}")
            if value.get("required"):
                fields.append("required:[" + ",".join('<|"|>' + str(r) + '<|"|>' for r in value["required"]) + "]")
        fields.append('type:<|"|>' + kind + '<|"|>')
        out.append(f"{key}:{{" + ",".join(fields) + "}")
    return ",".join(out)


def _gemma_tool(tool: dict[str, Any]) -> str:
    """Gemma 4's ``format_function_declaration`` macro."""
    fn = tool.get("function") or {}
    out = "declaration:" + str(fn.get("name", "")) + '{description:<|"|>' + str(fn.get("description", "")) + '<|"|>'
    params = fn.get("parameters")
    if params:
        out += ",parameters:{"
        if params.get("properties"):
            out += "properties:{" + _gemma_parameters(params["properties"]) + "},"
        if params.get("required"):
            out += "required:[" + ",".join('<|"|>' + str(r) + '<|"|>' for r in params["required"]) + "],"
        if params.get("type"):
            out += 'type:<|"|>' + str(params["type"]).upper() + '<|"|>}'
    if "response" in fn:
        response = fn["response"] or {}
        out += ",response:{"
        if response.get("description"):
            out += 'description:<|"|>' + str(response["description"]) + '<|"|>,'
        if str(response.get("type", "")).upper() == "OBJECT":
            out += 'type:<|"|>' + str(response["type"]).upper() + '<|"|>}'
    return (out + "}").strip()


def _gemma_strip_thinking(text: str) -> str:
    parts = text.split("<channel|>")
    return "".join(p.split("<|channel>")[0] if "<|channel>" in p else p for p in parts).strip()


def _gemma_tool_response(name: str, body: str) -> str:
    return "<|tool_response>response:" + name + "{value:" + _gemma_arg(body, escape_keys=False) + "}<tool_response|>"


def _render_gemma4(
    messages: Sequence[dict[str, Any]],
    turns: dict[int, _Turn],
    *,
    record_id: str,
    tools: Sequence[dict[str, Any]] | None,
    small: bool,
    preserve_thinking: bool,
    add_generation_prompt: bool,
    enable_thinking: bool,
    template_revision: str = "gemma4@1",
    media_out: list[MediaItem] | None = None,
    media_resolver: MediaResolver | None = None,
) -> list[Segment]:
    """Gemma 4's ``chat_template.jinja``: ``<|turn>role ... <turn|>`` turns, the assistant is
    ``model``, reasoning in a ``thought`` channel, tool results folded into the model's turn.
    A tool message is rendered by the assistant message whose tool call it answers (as upstream)."""
    segs: list[Segment] = []
    media_sink = media_out if media_out is not None else []

    def emit(text: str, trained: bool = False) -> None:
        if text:
            segs.append(Segment(text, trained))

    emit("<bos>")
    loop = list(enumerate(messages))
    first_is_system = messages[0]["role"] == "system"
    if first_is_system and isinstance(messages[0].get("content"), list):
        _render_content_parts(
            messages[0].get("content"),
            role="system",
            record_id=record_id,
            template_revision=template_revision,
            media_out=media_sink,
            media_resolver=media_resolver,
        )
    if enable_thinking or tools or first_is_system:
        emit(
            "<|turn>system\n" + ("<|think|>\n" if enable_thinking else "")
            + (message_text(messages[0].get("content")).strip() if first_is_system else "")
            + "".join("<|tool>" + _gemma_tool(tool) + "<tool|>" for tool in tools or [])
            + "<turn|>\n"
        )
    if first_is_system:
        loop = loop[1:]
    last_user = max((k for k, (_, m) in enumerate(loop) if m["role"] == "user"), default=-1)
    final_trained = max((i for i, t in turns.items() if t.trained), default=-1)
    prev_type: str | None = "think" if enable_thinking else None
    if tools:
        prev_type = "tool"
    prev_role: str | None = None
    for k, (index, msg) in enumerate(loop):
        role = msg["role"]
        if role == "tool":
            continue
        if role == "system":
            raise RecipeDataError(f"Record '{record_id}': a system message must come first (message {index}).")
        prev_type = None
        turn = turns.get(index)
        trained = bool(turn and turn.trained)
        if not (role == "assistant" and prev_role == "assistant"):
            emit("<|turn>" + ("model" if role == "assistant" else role) + "\n")
        calls = msg.get("tool_calls") or [] if role == "assistant" else []
        if turn is not None:
            if turn.reasoning and (k > last_user or (preserve_thinking and calls)):
                emit("<|channel>thought\n" + turn.reasoning + "\n<channel|>", trained)
            elif (
                index == final_trained and not add_generation_prompt and not turn.reasoning and not small
                and prev_role != "assistant"
            ):
                # The served generation prompt with thinking off opens an empty thought channel.
                emit("<|channel>thought\n<channel|>")
        if calls:
            names: list[tuple[Any, str]] = []
            out = []
            for call in calls:
                name, args = _tool_call_parts(call, record_id)
                names.append((call.get("id"), name))
                if args is not None and not isinstance(args, dict):
                    raise RecipeDataError(f"Record '{record_id}': tool call arguments must be a JSON object.")
                body = ",".join(f"{key}:{_gemma_arg(v, escape_keys=False)}" for key, v in _dictsort(args or {}))
                out.append("<|tool_call>call:" + name + "{" + body + "}<tool_call|>")
            emit("".join(out), trained)
            prev_type = "tool_call"
        answered = False
        if calls:
            for j in range(index + 1, len(messages)):
                follow = messages[j]
                if follow["role"] != "tool":
                    break
                name = follow.get("name") or "unknown"
                for call_id, call_name in names:
                    if call_id == follow.get("tool_call_id"):
                        name = call_name
                tool_text, tool_media = _render_gemma4_tool_content(
                    follow.get("content"),
                    record_id=record_id,
                    template_revision=template_revision,
                    media_out=media_sink,
                    media_resolver=media_resolver,
                )
                block = _gemma_tool_response(name, tool_text)
                # The model stops on <|tool_response>: it is trained, the tool's answer is not.
                emit(block[: len("<|tool_response>")], trained)
                emit(block[len("<|tool_response>") :] + tool_media)
                answered = True
                prev_type = "tool_response"
        if turn is not None:
            if isinstance(msg.get("content"), list):
                _render_content_parts(
                    msg.get("content"),
                    role="assistant",
                    record_id=record_id,
                    template_revision=template_revision,
                    media_out=media_sink,
                    media_resolver=media_resolver,
                )
            content = _gemma_strip_thinking(turn.content)
        elif isinstance(msg.get("content"), list):
            content = _render_content_parts(
                msg.get("content"),
                role=role,
                record_id=record_id,
                template_revision=template_revision,
                media_out=media_sink,
                trim_text_parts=True,
                media_resolver=media_resolver,
            )
        else:
            content = message_text(msg.get("content")).strip()
        next_role = next((m["role"] for _, m in loop[k + 1 :] if m["role"] != "tool"), None)
        continues = role == "assistant" and next_role == "assistant" and (not calls or answered)
        if prev_type == "tool_call" and not answered:
            emit(content, trained)
            emit("<|tool_response>", trained)
        elif continues:
            emit(content, trained)
        elif not (answered and not content and next_role is None):
            emit(content, trained)
            emit("<turn|>", trained)
            emit("\n")
        else:
            emit(content, trained)
        prev_role = role
    if add_generation_prompt:
        if prev_type not in ("tool_response", "tool_call"):
            emit("<|turn>model\n" + ("" if enable_thinking or small else "<|channel>thought\n<channel|>"))
        elif prev_type == "tool_response" and enable_thinking:
            emit("<|channel>thought\n")
    return segs


def tokenize_rendered(
    rendered: RenderedChat,
    tokenizer: Any,
    *,
    max_len: int | None = None,
) -> TokenizedExample:
    """Tokenize the full rendered text once and map trained segments onto tokens."""
    return tokenize_rendered_batch([rendered], tokenizer, max_len=max_len)[0]


def tokenize_rendered_batch(
    rendered: Sequence[RenderedChat],
    tokenizer: Any,
    *,
    max_len: int | None = None,
) -> list[TokenizedExample]:
    """``tokenize_rendered`` for many chats in one tokenizer call (the Rust tokenizer encodes a
    batch on every core; one text at a time it uses one)."""
    if not rendered:
        return []
    enc = tokenizer([r.text for r in rendered], add_special_tokens=False, return_offsets_mapping=True)
    return [
        _tokenized(chat, ids, offsets, max_len)
        for chat, ids, offsets in zip(rendered, enc["input_ids"], enc["offset_mapping"])
    ]


def _tokenized(rendered: RenderedChat, token_ids: Sequence[int], offsets: Sequence[Any], max_len: int | None) -> TokenizedExample:
    ids = np.asarray(token_ids, dtype=np.int32)
    starts = np.fromiter((o[0] for o in offsets), dtype=np.int64, count=len(ids))

    span_starts: list[int] = []
    span_ends: list[int] = []
    pos = 0
    for seg in rendered.segments:
        if seg.trained:
            span_starts.append(pos)
            span_ends.append(pos + len(seg.text))
        pos += len(seg.text)

    # Segments are disjoint and in order: a token is trained when the last span starting at or
    # before it has not ended yet.
    trained = np.zeros(len(ids), dtype=bool)
    if span_starts:
        last = np.searchsorted(np.asarray(span_starts), starts, side="right") - 1
        trained = (last >= 0) & (starts < np.asarray(span_ends)[np.maximum(last, 0)])

    trained_before_truncation = int(trained[1:].sum())
    truncated = max_len is not None and len(ids) > max_len
    if truncated:
        ids, trained = ids[:max_len].copy(), trained[:max_len].copy()
    return TokenizedExample(
        input_ids=ids,
        trained=trained,
        truncated=truncated,
        trained_before_truncation=trained_before_truncation,
    )


# -- sampling: end of turn, parsing a sampled reply, continuing a rollout ---------------------

# The text of the tokens that end an assistant turn, per template family: Qwen's ChatML turn end,
# and Gemma 4's turn end plus the tool-response opener a tool-calling turn stops on.
_CHATML_END = ("<|im_end|>",)
_GEMMA_END = ("<turn|>", "<|tool_response>")


def end_of_turn_texts(template_revision: str) -> tuple[str, ...]:
    """What an assistant turn of ``template_revision`` ends with (a single special token in the
    real tokenizers): where ``sample`` stops by default and what a ``continue`` must end with."""
    if template_revision == "inkling2@1":
        return ("<|content_model_end_sampling|>",)
    return _GEMMA_END if template_revision in GEMMA4_REVISIONS else _CHATML_END


def end_of_turn_ids(tokenizer: Any, template_revision: str) -> list[int]:
    """The ids of ``end_of_turn_texts`` that are one token in ``tokenizer``."""
    ids = []
    for text in end_of_turn_texts(template_revision):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            ids.append(int(encoded[0]))
    return ids


def decode_raw(tokenizer: Any, ids: Sequence[int]) -> str:
    """Token ids as text with the special tokens kept and no clean-up: byte-level BPE decodes a
    non-canonical split of a text to the same text, so this is what the model saw."""
    return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def decode_inkling_sample(
    tokenizer: Any, tokens: Sequence[int], turn_ids: Sequence[int], eos_ids: Sequence[int],
) -> tuple[str, bool]:
    """Normalize generic EOS for parsing only. Continuations require the actual turn token."""
    native_end = len(tokens) > 0 and tokens[-1] in turn_ids
    if len(tokens) > 0 and not native_end and tokens[-1] in eos_ids:
        return decode_raw(tokenizer, tokens[:-1]) + end_of_turn_texts("inkling2@1")[0], False
    return decode_raw(tokenizer, tokens), native_end


def _call(index: int, name: str, arguments: str) -> dict[str, Any]:
    return {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": arguments}}


def _message(content: str, reasoning: str = "", calls: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        out["reasoning_content"] = reasoning
    if calls:
        out["tool_calls"] = list(calls)
    return out


def _strip_end(text: str, ends: Sequence[str]) -> str:
    for end in (*ends, "<|endoftext|>", "<eos>"):
        if text.endswith(end):
            return text[: -len(end)]
    return text


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r}.")


def _loads_strict(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant)


def _dumps_strict(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _prop_types(schema: dict[str, Any]) -> Any:
    kind = schema.get("type")
    if kind is not None:
        return kind
    for comb in ("anyOf", "oneOf"):
        variants = schema.get(comb)
        if isinstance(variants, list):
            collected: list[str] = []
            for v in variants:
                if isinstance(v, dict) and v.get("type") is not None:
                    vt = v["type"]
                    collected.extend(vt if isinstance(vt, list) else [vt])
            if collected:
                return collected
    return None


def _schema_types(tools: Sequence[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """``{function: {parameter: json-schema type}}`` from OpenAI-style tool definitions."""
    out: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        fn = tool.get("function") or tool
        props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, dict) else {}
        out[str(fn.get("name", ""))] = {k: _prop_types(v) for k, v in props.items() if isinstance(v, dict)}
    return out


def _coerce(value: str, kind: Any) -> Any:
    """An XML parameter's text as its schema type (vLLM's qwen3_coder parser does the same); a
    string, or no schema, stays text."""
    kinds = kind if isinstance(kind, list) else ([kind] if kind else [])
    if not kinds or "string" in kinds:
        return value
    if "boolean" in kinds:
        if value in ("true", "True"):
            return True
        if value in ("false", "False"):
            return False
    if value in ("null", "None"):
        return None
    try:
        return _loads_strict(value)
    except (ValueError, json.JSONDecodeError):
        return value


def _parse_qwen3(text: str) -> tuple[dict[str, Any], bool]:
    """Qwen3 (ChatML): ``<think>...</think>`` then content then JSON ``<tool_call>`` blocks."""
    reasoning, rest = "", text
    if "</think>" in rest:
        head, rest = rest.split("</think>", 1)
        reasoning = head.split("<think>", 1)[-1].strip("\n")
        rest = rest.lstrip("\n")
    if "<tool_call>" not in rest and "</tool_call>" not in rest:
        return _message(rest, reasoning), True
    first = rest.find("<tool_call>")
    if first < 0:
        return _message(text), False
    content = rest[:first]
    content = content[:-1] if content.endswith("\n") else content
    calls = []
    pos = first
    while pos < len(rest):
        if not rest.startswith("<tool_call>", pos):
            return _message(text), False
        body_start = pos + len("<tool_call>")
        end = rest.find("</tool_call>", body_start)
        if end < 0:
            return _message(text), False
        body = rest[body_start:end].strip()
        try:
            call = _loads_strict(body)
        except (ValueError, json.JSONDecodeError):
            return _message(text), False
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not call["name"]
            or not isinstance(call.get("arguments"), dict)
        ):
            return _message(text), False
        # The arguments' own text when the call is laid out as the template renders it, so the
        # history re-renders to exactly the sampled text.
        head = '{"name": ' + _dumps_strict(call["name"]) + ', "arguments": '
        raw = body[len(head) : -1] if body.startswith(head) and body.endswith("}") else None
        args = raw if raw is not None and _is_json(raw) else _dumps_strict(call["arguments"])
        calls.append(_call(len(calls), call["name"], args))
        pos = end + len("</tool_call>")
        next_open = rest.find("<tool_call>", pos)
        if next_open >= 0:
            if rest[pos:next_open].strip():
                return _message(text), False
            pos = next_open
        else:
            if rest[pos:].strip():
                return _message(text), False
            break
    return _message(content, reasoning, calls), True


def _is_json(text: str) -> bool:
    try:
        _loads_strict(text)
        return True
    except (ValueError, json.JSONDecodeError):
        return False


def _parse_qwen35(text: str, tools: Sequence[dict[str, Any]] | None) -> tuple[dict[str, Any], bool]:
    """Qwen3.5+: ``<think>...</think>``, trimmed content, then XML ``<function=...>`` calls whose
    parameters are coerced with the tools' JSON schema."""
    reasoning, rest = "", text
    if "</think>" in rest:
        head, rest = rest.split("</think>", 1)
        reasoning = head.split("<think>", 1)[-1].strip()
    if "<tool_call>" not in rest and "</tool_call>" not in rest:
        return _message(rest.strip(), reasoning), True
    types = _schema_types(tools)
    first = rest.find("<tool_call>")
    if first < 0:
        return _message(text), False
    content = rest[:first].strip()
    calls = []
    for block in rest[first:].split("<tool_call>")[1:]:
        inner, sep, after = block.partition("</tool_call>")
        if not sep or after.strip() or not inner.startswith("\n<function=") or not inner.endswith("\n</function>\n"):
            return _message(text), False
        header, hdr_sep, params = inner[len("\n<function=") :].partition("\n")
        if not hdr_sep or not header.endswith(">") or len(header) < 2:
            return _message(text), False
        name = header[:-1]
        args: dict[str, Any] = {}
        body = params[: -len("</function>\n")]
        while body:
            if not body.startswith("<parameter="):
                return _message(text), False
            key_hdr, key_sep, body = body[len("<parameter=") :].partition("\n")
            if not key_sep or not key_hdr.endswith(">") or len(key_hdr) < 2:
                return _message(text), False
            key = key_hdr[:-1]
            value, sep, body = body.partition("\n</parameter>\n")
            if not sep:
                return _message(text), False
            args[key] = _coerce(value, types.get(name, {}).get(key))
        calls.append(_call(len(calls), name, _dumps_strict(args)))
    return _message(content, reasoning, calls), True


class _GemmaValue:
    """A parser for Gemma 4's tool-call argument syntax (``format_argument``): ``<|"|>`` quoted
    strings, numbers, true/false/null, ``{key:value,...}`` with bare or quoted keys, ``[...]``."""

    Q = '<|"|>'
    MAX_DEPTH = 64

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0

    def _string(self) -> str:
        t, p = self.text, self.pos
        end = t.find(self.Q, p + len(self.Q))
        if end < 0:
            raise ValueError("unterminated string")
        self.pos = end + len(self.Q)
        return t[p + len(self.Q) : end]

    def value(self) -> Any:
        t, p = self.text, self.pos
        if t.startswith(self.Q, p):
            return self._string()
        if t.startswith("{", p):
            return self.mapping()
        if t.startswith("[", p):
            if self.depth >= self.MAX_DEPTH:
                raise ValueError("nesting too deep")
            self.depth += 1
            try:
                self.pos += 1
                out = []
                while not t.startswith("]", self.pos):
                    out.append(self.value())
                    if t.startswith(",", self.pos):
                        self.pos += 1
                    elif not t.startswith("]", self.pos):
                        raise ValueError("bad list")
                self.pos += 1
                return out
            finally:
                self.depth -= 1
        end = p
        while end < len(t) and t[end] not in ",}]":
            end += 1
        word = t[p:end]
        self.pos = end
        if word in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[word]
        num = _loads_strict(word)
        if not isinstance(num, (int, float)) or isinstance(num, bool):
            raise ValueError("expected a number")
        return num

    def mapping(self) -> dict[str, Any]:
        t = self.text
        if not t.startswith("{", self.pos):
            raise ValueError("expected {")
        if self.depth >= self.MAX_DEPTH:
            raise ValueError("nesting too deep")
        self.depth += 1
        try:
            self.pos += 1
            out: dict[str, Any] = {}
            while not t.startswith("}", self.pos):
                if t.startswith(self.Q, self.pos):
                    key = self._string()
                    if not t.startswith(":", self.pos):
                        raise ValueError("expected :")
                    self.pos += 1
                else:
                    colon = t.find(":", self.pos)
                    if colon < 0:
                        raise ValueError("expected a key")
                    key = t[self.pos : colon]
                    self.pos = colon + 1
                out[key] = self.value()
                if t.startswith(",", self.pos):
                    self.pos += 1
                elif not t.startswith("}", self.pos):
                    raise ValueError("bad mapping")
            self.pos += 1
            return out
        finally:
            self.depth -= 1


def _parse_gemma4(text: str) -> tuple[dict[str, Any], bool]:
    """Gemma 4: an optional ``<|channel>thought ... <channel|>``, ``<|tool_call>call:NAME{...}<tool_call|>``
    blocks, and the content (which the template renders after the calls)."""
    reasoning, rest = "", text
    if rest.startswith("<|channel>") or "<channel|>" in rest.split("<|tool_call>", 1)[0]:
        # After a tool response with thinking on, the generation prompt already opened the
        # thought channel: the reply starts inside it.
        head, sep, rest = rest.partition("<channel|>")
        if not sep:
            return _message(text), False
        reasoning = head.removeprefix("<|channel>").removeprefix("thought").strip()
    calls = []
    while "<|tool_call>" in rest:
        before, _, after = rest.partition("<|tool_call>")
        body, sep, rest = after.partition("<tool_call|>")
        if not sep or before.strip() or not body.startswith("call:") or "{" not in body:
            return _message(text), False
        name = body[len("call:") : body.index("{")]
        if not name:
            return _message(text), False
        try:
            parser = _GemmaValue(body)
            parser.pos = body.index("{")
            args = parser.mapping()
            if parser.pos != len(body):
                raise ValueError("trailing text")
        except (ValueError, RecursionError, json.JSONDecodeError):
            return _message(text), False
        calls.append(_call(len(calls), name, _dumps_strict(args)))
    if "<tool_call|>" in rest:
        return _message(text), False
    return _message(rest.strip(), reasoning, calls), True


def _valid_inkling_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and name == name.strip()
        # Match the planner. Keep joiners used in natural scripts and emoji.
        and not re.search(r"[<>\x00-\x1f\x7f-\x9f\u061c\u200b\u200e-\u200f\u2028-\u202e\u2060-\u206f\ufeff]", name)
    )


def _parse_inkling(body: str, *, terminated: bool) -> tuple[dict[str, Any], bool]:
    reasoning = ""
    answer = ""
    remaining = body
    prefix = "<|message_model|>"
    name, marker, _ = body.removeprefix(prefix).partition("<|content_")
    if not body.startswith(prefix) or not _valid_inkling_name(name):
        return _message(body), False
    # Without a channel boundary, avoid echoing arbitrary generated prose as a name.
    if not terminated and not marker and _INKLING_SHORT_NAME.fullmatch(name):
        return {**_message(""), **({"name": name} if name else {})}, True
    if not marker:
        return _message(body), False
    for channel in ("thinking", "text"):
        header = f"{prefix}{name}<|content_{channel}|>"
        if not remaining.startswith(header):
            continue
        # A token limit or user stop can end the final channel before its delimiter.
        value, end, remaining = remaining[len(header):].partition("<|end_message|>")
        controls = ("<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>",
                    "<|content_text|>", "<|content_thinking|>", "<|content_model_end_sampling|>")
        if (terminated and not end) or any(tag in value for tag in controls):
            return _message(body), False
        if end and not value and (channel == "thinking" or reasoning):
            return _message(body), False
        if channel == "thinking":
            reasoning = value
        else:
            answer = value
    if remaining and not (not terminated and reasoning and (prefix + name).startswith(remaining)):
        return _message(body), False
    message = _message(answer, reasoning)
    if name:
        message["name"] = name
    if not reasoning and "</think>" in answer:
        message["reasoning_content"] = ""
    return message, True


def parse_assistant(
    text: str, template_revision: str, tools: Sequence[dict[str, Any]] | None = None
) -> tuple[dict[str, Any], bool]:
    """A sampled reply (its tokens decoded with ``decode_raw``: special tokens kept) as an
    OpenAI-style assistant message (``content``, ``reasoning_content``, ``tool_calls`` with JSON
    string ``arguments``), and whether it parsed cleanly. A malformed tool call is not an error:
    the whole reply is the ``content`` and ``parsed`` is False (an environment gets it as text).
    The canonical text of a message re-renders to itself (``render(parse(text)) == text``)."""
    ends = end_of_turn_texts(template_revision)
    if template_revision == "inkling2@1":
        # decode_inkling_sample already maps actual EOS IDs to the native
        # terminator. Generic EOS spellings can be ordinary answer text.
        body = text.removesuffix(ends[0])
        return _parse_inkling(body, terminated=body != text)
    body = _strip_end(text, ends)
    if template_revision in QWEN35_REVISIONS:
        return _parse_qwen35(body, tools)
    if template_revision in GEMMA4_REVISIONS:
        return _parse_gemma4(body)
    return _parse_qwen3(body)


def inkling_prompt_assistants(text: str) -> list[dict[str, Any]]:
    """Recognize only complete assistant turns from a caller's raw token prompt."""
    stop, = end_of_turn_texts("inkling2@1")
    turns = []
    for segment in text.split(stop)[:-1]:
        header = "<|message_model|>"
        if not segment.startswith(header):
            _, boundary, tail = segment.partition("<|end_message|>" + header)
            if not boundary:
                continue
            segment = header + tail
        message, ok = parse_assistant(segment + stop, "inkling2@1")
        if ok and message.get("name"):
            turns.append(message)
    return turns


def _inkling_name_visible(name: str, messages: Sequence[dict[str, Any]]) -> bool:
    # Only assistant names survive rendering. System/user metadata cannot
    # affect delivery or replay because raw token prompts omit it entirely.
    return bool(_INKLING_SHORT_NAME.fullmatch(name)) or any(
        m.get("role") == "assistant" and m.get("name") == name for m in messages
    )


def parse_sample(
    raw: str, template_revision: str, tools: Sequence[dict[str, Any]] | None,
    messages: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    """Filter generated metadata at delivery, keeping the template codec lossless."""
    message, parsed = parse_assistant(raw, template_revision, tools)
    if template_revision == "inkling2@1" and parsed and (name := message.get("name")):
        if not _inkling_name_visible(name, messages):
            # Metadata filtering cannot change the actual last token. The
            # continuation renderer independently checks for an exact prefix.
            del message["name"]
    return message, parsed


class InvalidContinuation(RecipeDataError):
    """A ``continue`` prompt that can't extend its trajectory (op error ``invalid_continuation``)."""


def _split_chatml_turns(text: str, *, allow_trailing: bool = False) -> list[tuple[str, str, int]] | None:
    """Split ChatML ``<|im_start|>role\\nbody<|im_end|>`` turns, returning ``(role, body, end_offset)``."""
    turns: list[tuple[str, str, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        if not text.startswith("<|im_start|>", pos):
            return None
        nl = text.find("\n", pos + len("<|im_start|>"))
        if nl < 0:
            return None
        role = text[pos + len("<|im_start|>") : nl]
        end = text.find("<|im_end|>", nl + 1)
        if end < 0:
            return turns if allow_trailing else None
        end_after = end + len("<|im_end|>")
        turns.append((role, text[nl + 1 : end], end_after))
        if end_after == n:
            return turns
        if text[end_after] != "\n":
            return None
        pos = end_after + 1
    return turns


def _qwen3_tool_calls_equal(
    h_calls: Sequence[dict[str, Any]],
    r_calls: Sequence[dict[str, Any]],
) -> bool:
    if len(h_calls) != len(r_calls):
        return False
    for hc, rc in zip(h_calls, r_calls):
        hfn = hc.get("function") or {}
        rfn = rc.get("function") or {}
        if hfn.get("name") != rfn.get("name"):
            return False
        try:
            h_args = _loads_strict(hfn.get("arguments", "{}"))
            r_args = _loads_strict(rfn.get("arguments", "{}"))
        except (ValueError, json.JSONDecodeError, TypeError):
            if hfn.get("arguments") != rfn.get("arguments"):
                return False
        else:
            if h_args != r_args:
                return False
    return True


def _qwen3_assistant_equivalent(
    h_body: str,
    r_body: str,
    *,
    msg_index: int,
    last_query: int,
    preserve_thinking: bool,
) -> bool:
    """True when an assistant turn in decoded token history matches the canonical render up to
    harmless formatting differences (empty ``<think>`` block, newline count around tags, JSON
    argument spacing/key order, or client-omitted reasoning within the same tool loop)."""
    if h_body == r_body:
        return True
    h_msg, h_ok = _parse_qwen3(h_body)
    r_msg, r_ok = _parse_qwen3(r_body)
    h_reasoning = str(h_msg.get("reasoning_content") or "").strip()
    r_reasoning = str(r_msg.get("reasoning_content") or "").strip()
    if h_reasoning and not r_reasoning and msg_index <= last_query and not preserve_thinking:
        return False
    if r_reasoning and h_reasoning != r_reasoning:
        return False
    if h_ok and r_ok:
        if str(h_msg.get("content") or "").strip("\n") != str(r_msg.get("content") or "").strip("\n"):
            return False
        return _qwen3_tool_calls_equal(h_msg.get("tool_calls") or [], r_msg.get("tool_calls") or [])
    if not h_ok and not r_ok:
        # Malformed tool call echoed verbatim as content, possibly preceded by an empty <think> block.
        h_stripped = h_body
        if "</think>" in h_stripped:
            head, rest = h_stripped.split("</think>", 1)
            if not head.split("<think>", 1)[-1].strip():
                h_stripped = rest.lstrip("\n")
        return h_stripped == r_body
    return False


def _chatml_continuation_suffix(
    history: str,
    rendered: str,
    messages: Sequence[dict[str, Any]],
    *,
    preserve_thinking: bool,
) -> str | None:
    """Return the rendered suffix after ``history`` when every turn in ``history`` canonically
    matches the corresponding rendered prefix of ``messages``, or ``None`` if a reset is needed."""
    hist_turns = _split_chatml_turns(history, allow_trailing=False)
    rend_turns = _split_chatml_turns(rendered, allow_trailing=True)
    if not hist_turns or not rend_turns or len(rend_turns) <= len(hist_turns):
        return None
    k = len(hist_turns)
    if hist_turns[-1][0] != "assistant" or rend_turns[k - 1][0] != "assistant":
        return None
    asst_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if sum(1 for role, _, _ in hist_turns if role == "assistant") != len(asst_indices):
        return None
    last_query = _last_query_index(messages)
    asst_cursor = 0
    for (h_role, h_body, _), (r_role, r_body, _) in zip(hist_turns, rend_turns[:k]):
        if h_role != r_role:
            return None
        if h_role != "assistant":
            if h_body != r_body:
                return None
            continue
        msg_index = asst_indices[asst_cursor]
        asst_cursor += 1
        if not _qwen3_assistant_equivalent(
            h_body,
            r_body,
            msg_index=msg_index,
            last_query=last_query,
            preserve_thinking=preserve_thinking,
        ):
            return None
    return rendered[rend_turns[k - 1][2] :]


def _inkling_continuation_suffix(
    history: str, chat: RenderedChat, messages: Sequence[dict[str, Any]],
) -> str | None:
    """Compare complete turns, accounting only for names filtered at delivery."""
    header = "<|message_model|>"
    stop, = end_of_turn_texts(chat.template_revision)
    pos = 0
    assistant_indices = iter(i for i, m in enumerate(messages) if m.get("role") == "assistant")
    for i, segment in enumerate(chat.segments):
        expected = segment.text
        if expected.startswith(header):
            turn = next(assistant_indices)
        if not history.startswith(expected, pos):
            if not expected.startswith(header + "<|content_") or not history.startswith(header, pos):
                return None
            end = history.find(stop, pos)
            if end < 0:
                return None
            actual = history[pos:end + len(stop)]
            message, ok = parse_assistant(actual, chat.template_revision)
            name = message.get("name")
            if not ok or not name or _inkling_name_visible(name, messages[:turn]):
                return None
            # Keep the original token IDs, including the private header.
            # Both channels must match byte for byte after removing that name.
            if actual.replace(header + name, header) != expected:
                return None
            expected = actual
        pos += len(expected)
        if pos == len(history):
            if not expected.startswith(header):
                return None
            return "".join(s.text for s in chat.segments[i + 1:])
    return None


def render_continuation_with_media(
    tokenizer: Any,
    prefix: Sequence[int],
    messages: Sequence[dict[str, Any]],
    *,
    template_revision: str,
    tools: Sequence[dict[str, Any]] | None = None,
    thinking: str = "auto",
    preserve_thinking: bool = False,
    reasoning_effort: str | None = None,
    processor: Any = None,
    media_resolver: MediaResolver | None = None,
) -> tuple[list[int], bool, tuple[MediaItem, ...]]:
    """Like ``render_continuation``, also expanding multimodal placeholders via ``processor`` and
    returning the ordered ``MediaItem`` tuple extracted from ``messages``."""
    if not prefix:
        raise InvalidContinuation("continue.tokens is empty.")
    vocab = len(tokenizer) if hasattr(tokenizer, "__len__") else None
    if any(int(t) < 0 or (vocab is not None and int(t) >= vocab) for t in prefix):
        raise RecipeDataError(
            f"continue.tokens has a token id outside the vocabulary (0..{vocab - 1})."
            if vocab is not None
            else "continue.tokens has a negative token id."
        )
    ends = end_of_turn_texts(template_revision)
    if decode_raw(tokenizer, prefix[-1:]) not in ends:
        raise InvalidContinuation(
            f"continue.tokens must end with the end-of-turn token ({' or '.join(ends)}): only a turn that ended there "
            "is continued (a turn cut by max_tokens, a stop string or another end-of-text ends the rollout)."
        )
    if not messages or messages[-1].get("role") not in ("tool", "user"):
        raise InvalidContinuation("continue.messages must end with the environment's new messages (tool or user).")
    chat = render_chat(
        [{**m, "train": False} for m in messages],
        record_id="continue",
        tools=tools,
        thinking=thinking,
        preserve_thinking=preserve_thinking,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=True,
        enable_thinking=thinking != "off",
        template_revision=template_revision,
        media_resolver=media_resolver,
    )
    if chat.media:
        chat = expand_rendered(chat, processor)
    rendered = chat.text
    history = decode_raw(tokenizer, prefix)
    # Inkling must end on a complete assistant segment, even for an exact
    # text prefix. Later turns from a shorter branch replay form the delta.
    if template_revision == "inkling2@1":
        suffix = _inkling_continuation_suffix(history, chat, messages)
        if suffix is not None:
            delta = tokenizer(suffix, add_special_tokens=False)["input_ids"]
            return [*map(int, prefix), *map(int, delta)], False, chat.media
    elif rendered.startswith(history):
        delta = tokenizer(rendered[len(history) :], add_special_tokens=False)["input_ids"]
        return [*map(int, prefix), *map(int, delta)], False, chat.media
    if template_revision in CHATML_REVISIONS:
        suffix = _chatml_continuation_suffix(
            history,
            rendered,
            messages,
            preserve_thinking=preserve_thinking,
        )
        if suffix is not None:
            delta = tokenizer(suffix, add_special_tokens=False)["input_ids"]
            return [*map(int, prefix), *map(int, delta)], False, chat.media
    return list(map(int, tokenizer(rendered, add_special_tokens=False)["input_ids"])), True, chat.media


def render_continuation(
    tokenizer: Any,
    prefix: Sequence[int],
    messages: Sequence[dict[str, Any]],
    *,
    template_revision: str,
    tools: Sequence[dict[str, Any]] | None = None,
    thinking: str = "auto",
    preserve_thinking: bool = False,
    reasoning_effort: str | None = None,
    processor: Any = None,
    media_resolver: MediaResolver | None = None,
) -> tuple[list[int], bool]:
    """The next turn's prompt for a rollout whose tokens so far are ``prefix`` (ending with the
    last sampled turn's end-of-turn token) and whose conversation is ``messages`` (ending with the
    environment's new messages): ``(prompt_tokens, reset)``."""
    tokens, reset, _ = render_continuation_with_media(
        tokenizer,
        prefix,
        messages,
        template_revision=template_revision,
        tools=tools,
        thinking=thinking,
        preserve_thinking=preserve_thinking,
        reasoning_effort=reasoning_effort,
        processor=processor,
        media_resolver=media_resolver,
    )
    return tokens, reset
