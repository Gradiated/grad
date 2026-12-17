"""File formats that don't belong to an observability provider.

- ``grad_trajectories``: native grad records (chat ``messages``, prompt/completion, preference
  pairs, embedding triplets, decision ``state``/``questions``, ``grad.trajectory/1``)
- ``openai_chat``: OpenAI chat fine-tuning JSONL (``messages`` + ``tools``)
- ``otel``: OpenTelemetry GenAI spans (``gen_ai.prompt.N.*`` and ``gen_ai.input.messages``) and
  OpenInference spans (``llm.input_messages.N.message.*``); attributes may be a dict or an
  OTLP JSON list of ``{key, value: {stringValue|intValue|...}}``

Provider formats (Langfuse, LangSmith, ...) live in ``grad_trainer.providers``, one class each.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Literal

from .records import NATIVE_FIELDS, coerce_messages, coerce_scores, message, record_metadata

_SHAREGPT_ROLES: dict[str, str] = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "chatgpt": "assistant",
    "bing": "assistant",
    "bard": "assistant",
    "system": "system",
    "tool": "tool",
    "observation": "tool",
    "function_response": "tool",
    "function_call": "assistant",
    "tool_call": "assistant",
}

_PRIMARY_NATIVE_FIELDS = (
    "messages",
    "prompt",
    "completion",
    "chosen",
    "rejected",
    "query",
    "positive",
    "state",
    "questions",
)

_AUX_NATIVE_FIELDS = (
    "id",
    "session_id",
    "group_id",
    "tools",
    "negatives",
    "scores",
    "metrics",
    "metadata",
    "expected_output",
    "role",
    "source",
    "timestamp",
)


def is_sharegpt_conversations(value: Any) -> bool:
    """True when ``value`` is a non-empty ShareGPT / OpenHermes conversation list."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, dict)
            and ("from" in item or "role" in item)
            and ("value" in item or "content" in item)
            for item in value
        )
    )


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


_ChatLayout = Literal["conversations", "messages", "openai_chat"]
_Prompt = Literal["native", "alias", "value"]


def _use_value(
    item: dict[str, Any], layout: _ChatLayout, role: str, alias: bool, *, uniform: bool, prompt: _Prompt
) -> bool:
    """Resolve missing or blank content on a turn with an explicit role."""
    if item.get("tool_calls") or item.get("value") is None or not _blank(item.get("content")):
        return False
    # Sender labels and arbitrary extension objects are not speaker aliases.
    sender = item.get("from")
    speaker = isinstance(sender, str) and _SHAREGPT_ROLES.get(sender.strip().lower()) == role
    if not _blank(sender) and not speaker and not alias:
        return False
    if "content" not in item or speaker:
        return True
    if layout == "openai_chat":
        return alias and item["content"] is None
    if alias:
        return True
    if item.get("function_call") or item.get("refusal"):
        return False
    if any(isinstance(item.get(k), str) and item[k] for k in ("reasoning", "reasoning_content")):
        return role == "assistant" and prompt == "alias" and item["content"] is None
    if "from" in item:  # Tabular export with a padded speaker column.
        return True
    if item.get("tool_call_id"):
        return False
    if uniform:
        return True
    inferred = prompt == "value" or (prompt == "alias" and role in {"user", "assistant", "tool"})
    return item["content"] is None and (inferred or (layout == "conversations" and role != "tool"))


def normalize_sharegpt_messages(
    conversations: Any, *, layout: _ChatLayout = "conversations"
) -> list[dict[str, Any]]:
    """Read ShareGPT aliases without treating native message extensions as answers."""
    if not isinstance(conversations, list):
        return coerce_messages(conversations)
    # Only a consistent value column can establish the layout of leading
    # turns. A later prompt must never reinterpret earlier native metadata.
    uniform = all(
        isinstance(t, dict) and _blank(t.get("content")) and not _blank(t.get("value"))
        for t in conversations
    ) and any(str(t.get("role") or "").strip().lower() in {"user", "human"} for t in conversations)
    prompt: _Prompt = "native"
    alias_used_value = False
    out: list[dict[str, Any]] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        explicit = str(item.get("role") or "").strip()
        raw = explicit or str(item.get("from") or "").strip().lower() or "user"
        role = _SHAREGPT_ROLES.get(raw.lower(), raw)
        alias = raw.lower() in _SHAREGPT_ROLES and raw.lower() != role
        content, value = item.get("content"), item.get("value")
        # Carry evidence across a padded prompt only if the previous
        # exchange actually supplied text through an alias and value.
        if role == "user":
            if explicit and alias:
                prompt = "alias"
            elif explicit and content is None and not _blank(value):
                prompt = "value"
            elif explicit and alias_used_value and "value" in item:
                prompt = "alias"
            else:
                prompt = "native"
            alias_used_value = False
        turn = {**item, "role": role}
        if not explicit:
            if not _blank(value) or content is None:
                turn["content"] = value
        elif _use_value(item, layout, role, alias, uniform=uniform, prompt=prompt):
            turn["content"] = value
            if alias and not _blank(value):
                alias_used_value = True
        out.append(message(turn, role))
    return out


def normalize_conversations(turns: list[dict[str, Any]], *, openai_chat: bool) -> list[dict[str, Any]]:
    # A plain role/value table can be labeled OpenAI chat. If it also has
    # populated speaker fields, validate each speaker separately instead.
    value_only = any(t.get("role") == "user" for t in turns) and all(
        _blank(t.get("from")) and t.get("content") is None and not _blank(t.get("value"))
        for t in turns
    )
    layout: _ChatLayout = "openai_chat" if openai_chat and not value_only else "conversations"
    return normalize_sharegpt_messages(turns, layout=layout)


def normalize_messages_column(messages: Any, *, openai_chat: bool = False) -> list[dict[str, Any]]:
    """Normalize message lists while retaining support for other native shapes."""
    if is_sharegpt_conversations(messages):
        return normalize_sharegpt_messages(messages, layout="openai_chat" if openai_chat else "messages")
    return coerce_messages(messages)


def detect_standard_layout(
    row: dict[str, Any], *, openai_chat: bool = False
) -> tuple[dict[str, Any], set[str]] | None:
    """Recognize standard public dataset layouts (ShareGPT/OpenHermes, Alpaca, QA/Math).

    Returns ``(normalized_fields, consumed_columns)`` or ``None`` when the row already carries
    native grad content fields or does not match a standard layout.
    """
    if row.get("schema") == "grad.trajectory/1" or any(row.get(k) is not None for k in _PRIMARY_NATIVE_FIELDS):
        return None
    if is_sharegpt_conversations(row.get("conversations")):
        msgs = normalize_conversations(row["conversations"], openai_chat=openai_chat)
        consumed = {"conversations"}
        sys_val = row.get("system")
        if isinstance(sys_val, str) and sys_val.strip():
            if not msgs or msgs[0].get("role") != "system":
                msgs = [{"role": "system", "content": sys_val}, *msgs]
            consumed.add("system")
        return {"messages": msgs}, consumed
    if isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):
        instr = row["instruction"]
        inp = row.get("input")
        prompt = f"{instr}\n\n{inp}" if isinstance(inp, str) and inp.strip() else instr
        consumed = {"instruction", "output"}
        if "input" in row:
            consumed.add("input")
        sys_val = row.get("system")
        if isinstance(sys_val, str) and sys_val.strip():
            consumed.add("system")
            return (
                {
                    "messages": [
                        {"role": "system", "content": sys_val},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": row["output"]},
                    ]
                },
                consumed,
            )
        return {"prompt": prompt, "completion": row["output"]}, consumed
    if row.get("question") is not None and row.get("answer") is not None:
        return {"prompt": row["question"], "expected_output": row["answer"]}, {"question", "answer"}
    if row.get("problem") is not None and row.get("solution") is not None:
        return {"prompt": row["problem"], "expected_output": row["solution"]}, {"problem", "solution"}
    return None


def is_standard_layout(row: dict[str, Any]) -> bool:
    return detect_standard_layout(row) is not None


def parse_grad_trajectories(row: dict[str, Any], *, openai_chat: bool = False) -> dict[str, Any]:
    detected = detect_standard_layout(row, openai_chat=openai_chat)
    if detected is not None:
        record, consumed = detected
        for k in _AUX_NATIVE_FIELDS:
            if k not in record and k not in consumed and row.get(k) is not None:
                record[k] = row[k]
    else:
        record = {k: row[k] for k in NATIVE_FIELDS if row.get(k) is not None}
    if isinstance(row.get("raw"), dict):
        # Provider payloads of an export made with include_raw; other "raw" columns are data.
        record["raw"] = row["raw"]
    if "messages" in record:
        record["messages"] = normalize_messages_column(
            record["messages"], openai_chat=openai_chat or row.get("schema") == "grad.trajectory/1"
        )
    for key in ("id", "session_id", "group_id"):
        if key in record:
            record[key] = str(record[key])
    if "scores" in record:
        record["scores"] = coerce_scores(record["scores"])
        if not record["scores"]:
            del record["scores"]
    return record


def _otlp_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in value:
            return value[key]
    if "intValue" in value:
        return int(value["intValue"])
    if "arrayValue" in value:
        return [_otlp_value(v) for v in value["arrayValue"].get("values", [])]
    return value


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in value.items():
        name = f"{prefix}{key}"
        if isinstance(val, dict):
            out.update(_flatten(val, f"{name}."))
        elif isinstance(val, list) and val and all(isinstance(v, dict) for v in val) and key.endswith(("input_messages", "output_messages")):
            for i, item in enumerate(val):
                out.update(_flatten(item, f"{name}.{i}."))
        else:
            out[name] = val
    return out


def otel_attributes(row: dict[str, Any]) -> dict[str, Any]:
    """Span attributes as one flat dict with dotted keys (dict, nested dict or OTLP list)."""
    attrs = row.get("attributes")
    if isinstance(attrs, dict):
        return _flatten(attrs)
    if isinstance(attrs, list):
        return {str(a["key"]): _otlp_value(a.get("value")) for a in attrs if isinstance(a, dict) and "key" in a}
    return {}


def _indexed_messages(attrs: dict[str, Any], prefix: str, role_key: str, content_key: str, default_role: str) -> list[dict[str, Any]]:
    messages = []
    idx = 0
    while f"{prefix}.{idx}.{content_key}" in attrs or f"{prefix}.{idx}.{role_key}" in attrs:
        messages.append(
            {
                "role": str(attrs.get(f"{prefix}.{idx}.{role_key}", default_role)),
                "content": str(attrs.get(f"{prefix}.{idx}.{content_key}", "")),
            }
        )
        idx += 1
    return messages


def _json_messages(value: Any, default_role: str) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [{"role": default_role, "content": value}]
    if isinstance(value, list):
        out = []
        for msg in value:
            if isinstance(msg, dict) and isinstance(msg.get("parts"), list):
                text = "".join(str(p.get("content", "")) for p in msg["parts"] if isinstance(p, dict) and p.get("type") == "text")
                out.append({"role": str(msg.get("role", default_role)), "content": text})
            elif isinstance(msg, dict):
                out.append(message(msg, default_role))
        return out
    return coerce_messages(value, default_role)


def otel_messages(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    messages = _indexed_messages(attrs, "gen_ai.prompt", "role", "content", "user")
    messages += _indexed_messages(attrs, "gen_ai.completion", "role", "content", "assistant")
    if not messages:  # OpenInference
        messages = _indexed_messages(attrs, "llm.input_messages", "message.role", "message.content", "user")
        messages += _indexed_messages(attrs, "llm.output_messages", "message.role", "message.content", "assistant")
    if not messages and "gen_ai.input.messages" in attrs:  # current GenAI semantic conventions
        messages = _json_messages(attrs["gen_ai.input.messages"], "user")
        messages += _json_messages(attrs.get("gen_ai.output.messages"), "assistant")
    return messages


def parse_otel(row: dict[str, Any]) -> dict[str, Any]:
    attrs = otel_attributes(row)
    record: dict[str, Any] = {"messages": otel_messages(attrs)}
    session = attrs.get("session.id") or attrs.get("gen_ai.conversation.id") or row.get("trace_id") or row.get("traceId")
    if session:
        record["session_id"] = str(session)
    span = row.get("span_id") or row.get("spanId")
    if span:
        record["id"] = str(span)
    model = attrs.get("gen_ai.request.model") or attrs.get("gen_ai.response.model") or attrs.get("llm.model_name")
    record["metadata"] = record_metadata("otel", model=str(model) if model else None)
    return record


def is_otel(row: dict[str, Any]) -> bool:
    return any(str(k).startswith(("gen_ai.", "llm.")) for k in otel_attributes(row))


FORMATS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "grad_trajectories": parse_grad_trajectories,
    "openai_chat": lambda row: parse_grad_trajectories(row, openai_chat=True),
    "otel": parse_otel,
}
