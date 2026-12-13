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
import re
from decimal import Decimal
from typing import Any, Callable

from .records import (
    NATIVE_FIELDS, BinaryContentError, check_content, coerce_messages, coerce_scores, contains_binary, message, record_metadata,
    score_value,
)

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


def normalize_sharegpt_messages(conversations: Any) -> list[dict[str, Any]]:
    """Normalize ShareGPT ``[{from, value}]`` (or standard ``[{role, content}]``) turns to chat messages."""
    if not isinstance(conversations, list):
        return coerce_messages(conversations)
    out: list[dict[str, Any]] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        if "role" in item:
            out.append(message(item, "user"))
        elif "from" in item or "value" in item:
            check_content(item.get("from"))
            raw_role = str(item.get("from", "user")).strip().lower()
            role = _SHAREGPT_ROLES.get(raw_role, raw_role or "user")
            out.append(message({**item, "role": role, "content": item.get("value", "")}, role))
    return out


def with_system_fallback(messages: list[dict[str, Any]], value: Any) -> list[dict[str, Any]]:
    if isinstance(value, (dict, list, tuple)) or (messages and messages[0].get("role") == "system"):
        return messages
    check_content(value)
    if isinstance(value, str) and value.strip():
        return [{"role": "system", "content": value}, *messages]
    return messages


def has_native_content(row: dict[str, Any]) -> bool:
    return row.get("schema") == "grad.trajectory/1" or any(row.get(k) is not None for k in _PRIMARY_NATIVE_FIELDS)


def detect_standard_layout(row: dict[str, Any]) -> tuple[dict[str, Any], set[str]] | None:
    """Recognize standard public dataset layouts (ShareGPT/OpenHermes, Alpaca, QA/Math).

    Returns ``(normalized_fields, consumed_columns)`` or ``None`` when the row already carries
    native grad content fields or does not match a standard layout.
    """
    if has_native_content(row):
        return None
    if is_sharegpt_conversations(row.get("conversations")):
        msgs = normalize_sharegpt_messages(row["conversations"])
        consumed = {"conversations"}
        sys_val = row.get("system")
        if isinstance(sys_val, str) and sys_val.strip():
            consumed.add("system")
        return {"messages": with_system_fallback(msgs, sys_val)}, consumed
    if isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):
        instr = row["instruction"]
        inp = row.get("input")
        if not isinstance(inp, (dict, list, tuple)):
            check_content(inp)
        prompt = f"{instr}\n\n{inp}" if isinstance(inp, str) and inp.strip() else instr
        consumed = {"instruction", "output"}
        if "input" in row:
            consumed.add("input")
        sys_val = row.get("system")
        if not isinstance(sys_val, (dict, list, tuple)):
            check_content(sys_val)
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
        raw_msgs = record["messages"]
        record["messages"] = (
            normalize_sharegpt_messages(raw_msgs) if is_sharegpt_conversations(raw_msgs) else coerce_messages(raw_msgs)
        )
    for key in ("id", "session_id", "group_id"):
        if key in record:
            record[key] = str(record[key])
    if "scores" in record:
        record["scores"] = coerce_scores(record["scores"])
        if not record["scores"]:
            del record["scores"]
    metrics = record.get("metrics")
    if isinstance(metrics, dict) and any(isinstance(v, Decimal) for v in metrics.values()):
        converted = {}
        for key, value in metrics.items():
            if isinstance(value, Decimal):
                value = score_value(value)
                if value is None:
                    continue
            converted[key] = value
        record["metrics"] = converted
    return record


_ANY_VALUE_FIELDS = {"stringValue", "boolValue", "doubleValue", "intValue", "arrayValue", "bytesValue", "kvlistValue"}


def _otlp_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    for key in ("stringValue", "boolValue", "doubleValue"):
        if value.get(key) is not None:
            return value[key]
    if value.get("bytesValue") is not None:
        # OTLP JSON carries base64 text here. Keep it binary for the selected
        # field checks, without interpreting the encoded payload as a prompt.
        data = value["bytesValue"]
        return data.encode() if isinstance(data, str) else data
    if value.get("intValue") is not None:
        # Preserve binary leaves for the selected field's content check.
        # int() accepts numeric bytes and echoes malformed bytes in its error.
        raw = value["intValue"]
        if contains_binary(raw):
            return raw
        try:
            return int(raw)
        except (ValueError, TypeError, OverflowError):
            return None
    if value.get("arrayValue") is not None:
        return [_otlp_value(v) for v in (value["arrayValue"].get("values") or [])]
    if isinstance(pairs := value.get("kvlistValue"), dict):
        # Check before collapsing duplicate keys or decoding nested values.
        if _has_otlp_bytes(value) or contains_binary(pairs):
            return b""
        return {
            pair["key"]: _otlp_value(pair.get("value"))
            for pair in (pairs.get("values") or [])
            if isinstance(pair, dict) and isinstance(pair.get("key"), str)
        }
    if value and value.keys() <= _ANY_VALUE_FIELDS and all(v is None for v in value.values()):
        return None
    return value


_MODEL_KEYS = ("gen_ai.request.model", "gen_ai.response.model", "llm.model_name")
_INDEXED_MESSAGE_VALUE = re.compile(
    r"gen_ai\.(?:prompt|completion)\.\d+\.(?:role|content)"
    r"|llm\.(?:input|output)_messages\.\d+\.message\.(?:role|content)"
)


def _empty_group(value: Any) -> bool:
    return isinstance(value, dict) and not value.keys() & _ANY_VALUE_FIELDS and all(
        _empty_group(child) for child in value.values()
    )


def _flatten(value: dict[str, Any], prefix: str = "", *, explicit_keys: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in value.items():
        name = f"{prefix}{key}"
        # Empty groups have no attributes. Preserve explicit AnyValues and
        # indexed fields so a gap cannot hide the rest of a message sequence.
        indexed = _INDEXED_MESSAGE_VALUE.fullmatch(name)
        if not explicit_keys and not indexed and isinstance(val, dict) and (
            not val or (name in (*_MODEL_KEYS, "gen_ai.input.messages", "gen_ai.output.messages") and _empty_group(val))
        ):
            continue
        if name in ("llm.input_messages", "llm.output_messages") and isinstance(val, dict):
            # Expand the OpenInference message array without decoding its leaves.
            array = val.get("arrayValue")
            if isinstance(array, dict) and isinstance(array.get("values"), list):
                val = array["values"]
        # Keep AnyValue leaves intact until a message, session or model is
        # selected. Detection needs only keys, even for malformed vendor data.
        if name in _MODEL_KEYS or (isinstance(val, dict) and (
            val.keys() <= _ANY_VALUE_FIELDS or indexed or name in ("gen_ai.input.messages", "gen_ai.output.messages")
        )):
            out[name] = val
            continue
        if isinstance(val, dict):
            out.update(_flatten(val, f"{name}."))
        elif isinstance(val, list) and val and all(isinstance(v, dict) for v in val) and key.endswith(("input_messages", "output_messages")):
            for i, item in enumerate(val):
                pairs = item.get("kvlistValue")
                explicit = isinstance(pairs, dict) and isinstance(pairs.get("values"), list)
                if explicit:
                    item = {p["key"]: p.get("value") for p in pairs["values"]
                            if isinstance(p, dict) and isinstance(p.get("key"), str)}
                out.update(_flatten(item, f"{name}.{i}.", explicit_keys=explicit))
        else:
            out[name] = val
    return out


def otel_attributes(row: dict[str, Any]) -> dict[str, Any]:
    """Span attributes as one flat dict with dotted keys (dict, nested dict or OTLP list)."""
    attrs = row.get("attributes")
    if isinstance(attrs, dict):
        return _flatten(attrs)
    if isinstance(attrs, list):
        if attrs and all(isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str) for a in attrs):
            return _flatten(dict(attrs), explicit_keys=True)
        pairs = {str(a["key"]): a.get("value") for a in attrs if isinstance(a, dict) and "key" in a}
        return _flatten(pairs, explicit_keys=True)
    return {}


def _indexed_messages(attrs: dict[str, Any], prefix: str, role_key: str, content_key: str, default_role: str) -> list[dict[str, Any]]:
    messages = []
    idx = 0
    while f"{prefix}.{idx}.{content_key}" in attrs or f"{prefix}.{idx}.{role_key}" in attrs:
        role = _otlp_value(attrs.get(f"{prefix}.{idx}.{role_key}"))
        content = _otlp_value(attrs.get(f"{prefix}.{idx}.{content_key}"))
        check_content(role)
        check_content(content)
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False, separators=(",", ":"), default=str)
        messages.append(
            {
                "role": default_role if role is None else str(role),
                "content": "" if content is None else str(content),
            }
        )
        idx += 1
    return messages


def _json_messages(value: Any, default_role: str) -> list[dict[str, Any]]:
    value = _otlp_value(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [{"role": default_role, "content": value}]
    if isinstance(value, list):
        out = []
        for msg in value:
            if isinstance(msg, dict) and isinstance(msg.get("parts"), list):
                check_content(msg.get("role"))
                parts = []
                for part in msg["parts"]:
                    if not isinstance(part, dict):
                        check_content(part)
                        continue
                    check_content(part.get("type"))
                    if part.get("type") == "text":
                        check_content(part.get("content"))
                        parts.append(str(part.get("content", "")))
                text = "".join(parts)
                out.append({"role": str(msg.get("role", default_role)), "content": text})
            elif isinstance(msg, dict):
                out.append(message(msg, default_role))
            else:
                check_content(msg)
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


class BinaryModelLabelError(BinaryContentError):
    """The selected model attribute contains bytes before OTLP decoding."""


def _has_otlp_bytes(value: Any) -> bool:
    # OTLP JSON encodes binary leaves as text, including inside key-value lists.
    pending = [value]
    while pending:
        item = pending.pop()
        if not isinstance(item, dict):
            continue
        if item.get("bytesValue") is not None:
            return True
        array = item.get("arrayValue")
        if isinstance(array, dict) and isinstance(array.get("values"), list):
            pending.extend(array["values"])
        pairs = item.get("kvlistValue")
        if isinstance(pairs, dict) and isinstance(pairs.get("values"), list):
            pending.extend(pair.get("value") for pair in pairs["values"] if isinstance(pair, dict))
    return False


def _otel_model(attrs: dict[str, Any]) -> Any:
    for key in _MODEL_KEYS:
        value = attrs.get(key)
        if contains_binary(value) or _has_otlp_bytes(value):
            raise BinaryModelLabelError
        model = _otlp_value(value)
        if contains_binary(model):
            raise BinaryModelLabelError
        if model and isinstance(model, (str, int, float, Decimal)) and not isinstance(model, bool):
            return model
    return None


def _otel_id(value: Any, width: int) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        # Arrow binary may hold the wire ID or its ASCII hex representation.
        # Only the latter is twice the wire width. Keep opaque IDs losslessly.
        raw = bytes(value)
        if len(raw) == 2 * width and re.fullmatch(rb"[0-9a-fA-F]+", raw):
            return raw.decode("ascii").lower()
        return raw.hex()
    check_content(value)
    # Existing text IDs are case-sensitive dataset keys, including hex strings.
    return str(value)


def parse_otel(row: dict[str, Any]) -> dict[str, Any]:
    attrs = otel_attributes(row)
    record: dict[str, Any] = {"messages": otel_messages(attrs)}
    for key in ("session.id", "gen_ai.conversation.id"):
        session = _otlp_value(attrs.get(key))
        check_content(session)
        if session:
            record["session_id"] = str(session)
            break
    if "session_id" not in record and (trace := row.get("trace_id") or row.get("traceId")):
        record["session_id"] = _otel_id(trace, 16)
    span = row.get("span_id") or row.get("spanId")
    if span:
        record["id"] = _otel_id(span, 8)
    model = _otel_model(attrs)
    record["metadata"] = record_metadata("otel", model=str(model) if model else None)
    return record


def is_otel(row: dict[str, Any]) -> bool:
    return any(str(k).startswith(("gen_ai.", "llm.")) for k in otel_attributes(row))


FORMATS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "grad_trajectories": parse_grad_trajectories,
    "openai_chat": parse_grad_trajectories,  # same fields: messages (+ tools)
    "otel": parse_otel,
}
