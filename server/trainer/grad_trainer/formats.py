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
from typing import Any, Callable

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


def normalize_sharegpt_messages(conversations: Any, *, native_column: bool = False) -> list[dict[str, Any]]:
    """Normalize ShareGPT ``[{from, value}]`` (or standard ``[{role, content}]``) turns to chat messages."""
    if not isinstance(conversations, list):
        return coerce_messages(conversations)
    out: list[dict[str, Any]] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        # Tabular exports may pad unused columns with null or blank strings.
        explicit_role = str(item.get("role") or "").strip()
        raw_role = explicit_role or str(item.get("from") or "").strip().lower() or "user"
        # Canonicalize known aliases in both columns to the ChatMessage
        # roles. Role spelling alone does not identify a value column.
        role = _SHAREGPT_ROLES.get(raw_role.lower(), raw_role)
        if explicit_role:
            content = item.get("content")
            # A null content field in conversations is often Parquet padding.
            # Native messages can instead carry unrelated value metadata.
            structured = item.get("tool_calls") or item.get("function_call") or item.get("refusal")
            native_role = raw_role.lower() == role
            if native_column:
                preserve = native_role or content is not None
            else:
                preserve = raw_role.lower() == "tool" or (native_role and content is not None)
            if structured or ("content" in item and "from" not in item and preserve):
                out.append(message({**item, "role": role}, role))
                continue
            alternative = item.get("value")
        else:
            content, alternative = item.get("value"), item.get("content")
        blank = content is None or (isinstance(content, str) and not content.strip())
        if blank and alternative is not None:
            content = alternative
        out.append(message({**item, "role": role, "content": content}, role))
    return out


def normalize_messages_column(messages: Any) -> list[dict[str, Any]]:
    """Normalize message lists while retaining support for other native shapes."""
    if is_sharegpt_conversations(messages):
        return normalize_sharegpt_messages(messages, native_column=True)
    return coerce_messages(messages)


def detect_standard_layout(row: dict[str, Any]) -> tuple[dict[str, Any], set[str]] | None:
    """Recognize standard public dataset layouts (ShareGPT/OpenHermes, Alpaca, QA/Math).

    Returns ``(normalized_fields, consumed_columns)`` or ``None`` when the row already carries
    native grad content fields or does not match a standard layout.
    """
    if row.get("schema") == "grad.trajectory/1" or any(row.get(k) is not None for k in _PRIMARY_NATIVE_FIELDS):
        return None
    if is_sharegpt_conversations(row.get("conversations")):
        msgs = normalize_sharegpt_messages(row["conversations"])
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


def parse_grad_trajectories(row: dict[str, Any]) -> dict[str, Any]:
    detected = detect_standard_layout(row)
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
        record["messages"] = normalize_messages_column(record["messages"])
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
    "openai_chat": parse_grad_trajectories,  # same fields: messages (+ tools)
    "otel": parse_otel,
}
