"""File formats that don't belong to an observability provider.

- ``grad_trajectories``: native grad records (chat ``messages``, prompt/completion, preference
  pairs, embedding triplets, decision ``state``/``questions``, ``grad.trajectory/1``)
- ``openai_chat``: OpenAI chat fine-tuning JSONL (``messages`` + ``tools``)
- ``otel``: OpenTelemetry GenAI spans (``gen_ai.prompt.N.*`` and ``gen_ai.input.messages``) and
  OpenInference spans (``llm.input_messages.N.message.*``); attributes may be a dict or an
  OTLP JSON list of ``{key, value: {stringValue|intValue|...}}``. Tool calls, tool results, tool
  definitions and system instructions are mapped to ``messages`` and ``tools``

Provider formats (Langfuse, LangSmith, ...) live in ``grad_trainer.providers``, one class each.
"""

from __future__ import annotations

import json
import re
import struct
from typing import Any, Callable

from .errors import RecipeDataError
from .records import NATIVE_FIELDS, coerce_messages, coerce_scores, maybe_json, message, record_metadata, turn_messages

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


def normalize_sharegpt_messages(conversations: Any) -> list[dict[str, Any]]:
    """Normalize ShareGPT ``[{from, value}]``, ``[{role, content}]`` and mixed turns to chat messages.

    Exporters mix the two field pairs, and tabular formats pad the unused ones with nulls or
    empty strings, so each turn reads whichever field has text. Blank ``content`` beside a tool
    call, refusal or numeric ``value`` is intentional and stays blank.
    """
    if not isinstance(conversations, list):
        return coerce_messages(conversations)
    out: list[dict[str, Any]] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        content, value = item.get("content"), item.get("value")
        number = isinstance(value, (int, float))  # beside a content field, a score or label
        if not _blank(item.get("role")):
            raw_role = str(item["role"]).strip()
            explained = number or any(item.get(k) for k in ("tool_calls", "function_call", "refusal"))
            use_value = _blank(content) and not ("content" in item and explained)
        else:
            raw_role = "user" if _blank(item.get("from")) else str(item["from"]).strip().lower()
            use_value = _blank(content) or not number
        role = _SHAREGPT_ROLES.get(raw_role.lower(), raw_role)
        turn = {**item, "role": role}
        if use_value and not _blank(value):
            turn["content"] = value
        out.extend(turn_messages(turn, role))
    return out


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
    return record


def _otlp_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in value:
            return value[key]
    if "intValue" in value:
        try:
            return int(value["intValue"])
        except (TypeError, ValueError, OverflowError):
            return None
    for kind in ("arrayValue", "kvlistValue"):
        if kind not in value:
            continue
        container = value[kind]
        entries = container.get("values", []) if isinstance(container, dict) else None
        if not isinstance(entries, list):
            return None
        if kind == "arrayValue":
            return [_otlp_value(v) for v in entries]
        return {str(kv["key"]): _otlp_value(kv.get("value")) for kv in entries if isinstance(kv, dict) and "key" in kv}
    return None  # empty or unsupported OTLP AnyValue


# Lists of objects that flatten to ``name.0.field`` keys, and objects that stay whole.
_INDEXED_LISTS = ("prompt", "completion", "input_messages", "output_messages", "tool_calls", "contents", "tools", "functions")
_WHOLE_FIELDS = ("arguments", "parameters", "input_schema", "json_schema", "system_instructions", "input.messages", "output.messages")
_MESSAGE_CONTENT = re.compile(r"\.\d+\.(message\.)?content$")  # a tool result can be an object


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in value.items():
        name = f"{prefix}{key}"
        if isinstance(val, dict) and not name.endswith(_WHOLE_FIELDS) and not _MESSAGE_CONTENT.search(name):
            out.update(_flatten(val, f"{name}."))
        elif isinstance(val, list) and val and all(isinstance(v, dict) for v in val) and key.endswith(_INDEXED_LISTS):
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
        return _flatten({str(a["key"]): _otlp_value(a.get("value")) for a in attrs if isinstance(a, dict) and "key" in a})
    return {}


def _indexed_fields(attrs: dict[str, Any], prefix: str) -> dict[int, dict[str, Any]]:
    """The objects of a flattened list, keyed by index (``prefix.0.field``, ``prefix.1.field``, ...)."""
    items: dict[int, dict[str, Any]] = {}
    for key, val in attrs.items():
        if key.startswith(f"{prefix}."):
            index, _, field = key[len(prefix) + 1 :].partition(".")
            if index.isdecimal() and field:
                try:
                    position = int(index)
                except ValueError as exc:
                    raise IncompleteSpan("invalid span index") from exc
                items.setdefault(position, {})[field] = val
    return items


def _indexed(attrs: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    items = _indexed_fields(attrs, prefix)
    return [items[i] for i in sorted(items)]


def _json_object(value: Any) -> dict[str, Any] | None:
    value = maybe_json(value.strip()) if isinstance(value, str) else value
    return value if isinstance(value, dict) else None


class IncompleteSpan(ValueError):
    """Part of the span's conversation is missing or can't be trained on, so training on the rest
    would teach the wrong reply. The import skips the span and counts it as ``otel:incomplete``."""


def _blank_arguments(arguments: Any) -> bool:
    return arguments is None or (isinstance(arguments, str) and not arguments.strip())


def _usable_call(call: dict[str, Any]) -> bool:
    """False when the exporter cut the call off. Chat templates refuse arguments that aren't an object."""
    arguments = call.get("arguments")
    return bool(call.get("name")) and (_blank_arguments(arguments) or _json_object(arguments) is not None)


def _tool_call(call: dict[str, Any]) -> dict[str, Any]:
    if not _usable_call(call):
        raise IncompleteSpan("a tool call has no name or its arguments are cut off")
    arguments = call.get("arguments")
    arguments = arguments.strip() if isinstance(arguments, str) else arguments
    out = {"type": "function", "function": {"name": str(call["name"]), "arguments": arguments}}
    cid = _call_id(call)
    return out if cid is None else {"id": cid, **out}


def _call_id(call: dict[str, Any]) -> str | None:
    raw = call.get("id")
    if raw in (None, ""):
        return None
    if not isinstance(raw, (str, int)):
        raise IncompleteSpan("invalid tool call ID")
    return str(raw)


def _check_argument_prefix(fragment: Any, complete: Any) -> None:
    if _blank_arguments(fragment):
        return
    if isinstance(fragment, str):
        if isinstance(complete, str) and complete.strip().startswith(fragment.strip()):
            return
        obj = _json_object(complete)
        if obj is not None:
            for separators in (None, (",", ":")):
                for ascii_only in (False, True):
                    if json.dumps(obj, ensure_ascii=ascii_only, separators=separators).startswith(fragment.strip()):
                        return
    raise IncompleteSpan("conflicting truncated tool arguments")


def _merge_call(
    parts: list[dict[str, Any]], copies: list[dict[str, Any]], by_id: dict[str, dict[str, Any]], call: dict[str, Any]
) -> None:
    """Merge a second encoding of a call only when the correspondence is unambiguous."""
    # Exact IDs remain matchable after a partial copy consumes a heuristic match.
    cid = _call_id(call)
    matches = [by_id[cid]] if cid is not None and cid in by_id else []
    if not matches and call.get("name"):
        candidates = [p for p in copies if p.get("name") == call["name"] and (p.get("id") in (None, "") or call.get("id") in (None, ""))]
        args = _json_object(call.get("arguments"))
        if args is not None:
            matches = [p for p in candidates if _json_object(p.get("arguments")) == args]
        if not matches:
            matches = [p for p in candidates if args is None or _json_object(p.get("arguments")) is None]
    if len(matches) > 1:
        # Parallel, identical calls are interchangeable when the indexed copy has no ID.
        args = _json_object(matches[0].get("arguments"))
        if cid is not None or not all(_usable_call(p) and _json_object(p.get("arguments")) == args for p in matches):
            raise IncompleteSpan("ambiguous copies of a tool call")
    if not matches and not call.get("name") and cid is None and any(_usable_call(p) for p in copies):
        args = _json_object(call.get("arguments"))
        if args is not None and not any(_json_object(p.get("arguments")) == args for p in copies if _usable_call(p)):
            raise IncompleteSpan("unidentified tool call with distinct arguments")
        return  # no distinct payload beyond the usable block calls
    if not matches:
        part = {**call, "type": "tool_call"}
        parts.append(part)
        if cid is not None:
            by_id[cid] = part
        return
    copy = matches[0]
    if copy in copies:
        copies.remove(copy)
    if cid is not None:
        copy["id"] = cid
        by_id[cid] = copy
    if call.get("name"):
        if copy.get("name") and copy["name"] != call["name"]:
            raise IncompleteSpan("conflicting tool calls")
        copy["name"] = call["name"]
    original, other = _json_object(copy.get("arguments")), _json_object(call.get("arguments"))
    if original is not None and other is not None and original != other:
        raise IncompleteSpan("conflicting tool call arguments")
    if original is None and other is not None:
        _check_argument_prefix(copy.get("arguments"), call["arguments"])
    if original is not None and other is None:
        _check_argument_prefix(call.get("arguments"), copy["arguments"])
    if original is None and (other is not None or _blank_arguments(copy.get("arguments"))):
        copy["arguments"] = call.get("arguments")


# Content blocks of the OpenAI and Anthropic APIs, by the field that holds each one's payload.
_BLOCK_FIELDS = {
    "text": "text",
    "input_text": "text",
    "output_text": "text",
    "tool_use": "input",
    "tool_result": "tool_use_id",
    "thinking": "thinking",
    "redacted_thinking": "data",
    "refusal": "refusal",
    "server_tool_use": "name",
    "web_search_tool_result": "tool_use_id",
    "mcp_tool_use": "name",
    "image": "source",
    "document": "source",
    "image_url": "image_url",
    "input_audio": "input_audio",
}
# Parts a record can't hold: media of Anthropic, OpenAI's Responses API, the semantic conventions and Pydantic AI.
_UNSUPPORTED_MEDIA = {
    *("image", "document", "input_image", "input_file", "video", "video_url", "blob", "uri", "file", "binary", "audio"),
    *("image-url", "audio-url", "video-url", "document-url"),
}


def _is_blocks(content: Any) -> bool:
    return (
        isinstance(content, list)
        and all(isinstance(b, dict) and isinstance(b.get("type"), str) for b in content)
        and any(_BLOCK_FIELDS.get(b["type"]) in b for b in content)
    )


def _is_result_block(block: Any) -> bool:
    """A type label alone is common in structured tool data such as file listings."""
    if not isinstance(block, dict) or not isinstance(kind := block.get("type"), str):
        return False
    if kind == "text":
        return "text" in block or "content" in block
    if kind == "input_file" and ("file_data" in block or "file_url" in block):
        return True
    if kind in _UNSUPPORTED_MEDIA:
        return any(key in block for key in ("source", "data", "url", "uri", "content", "file_id", "image_url", kind))
    return kind in _BLOCK_FIELDS and _BLOCK_FIELDS[kind] in block


def _result_content(result: Any) -> Any:
    """Normalize provider and semantic-convention results before records.message flattens text."""
    if result is None or isinstance(result, str):
        return result
    if not isinstance(result, list) or not any(_is_result_block(b) for b in result):
        return json.dumps(result, ensure_ascii=False)  # arbitrary structured tool data
    blocks = []
    for block in result:
        if isinstance(block, str):
            blocks.append({"type": "text", "text": block})
            continue
        if not isinstance(block, dict):
            raise IncompleteSpan("invalid tool result block")
        kind = block.get("type")
        if kind in ("text", "input_text", "output_text") and isinstance(block.get("content", block.get("text")), str):
            blocks.append({"type": "text", "text": _part_text(block)})
        elif kind in ("image_url", "input_audio"):
            blocks.append(block)
        else:
            raise IncompleteSpan("unsupported tool result block")
    return blocks


def _content_parts(content: Any) -> list[dict[str, Any]]:
    """Indexed message content as typed parts. Content blocks are mapped one by one; anything else
    is the message's own text."""
    if isinstance(content, list) and all(isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("content"), str) for b in content):
        return list(content)  # semantic conventions text parts, or an empty list
    if not _is_blocks(content):
        text = json.dumps(content, ensure_ascii=False) if isinstance(content, (dict, list)) else content
        return [] if text in (None, "") else [{"type": "text", "content": text}]
    return _block_parts(content)


def _block_parts(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parts = []
    for block in blocks:
        if block["type"] in ("input_text", "output_text"):
            parts.append({"type": "text", "text": block.get("text")})
        elif block["type"] == "thinking":
            parts.append({"type": "reasoning", "content": block.get("thinking")})
        elif block["type"] == "tool_use":
            parts.append({"type": "tool_call", "id": block.get("id"), "name": block.get("name"), "arguments": block.get("input")})
        elif block["type"] == "tool_result":
            result = block.get("content")
            parts.append({"type": "tool_call_response", "id": block.get("tool_use_id"), "response": "" if result == [] else result})
        else:
            parts.append(block)
    return parts


def _message_parts(parts: list[dict[str, Any]], calls: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The parts of a message's ``content`` with its tool calls and OpenInference ``contents``. Exporters can
    write the same text or call in two of them, so each is kept once."""
    contents = []
    for block in blocks:
        kind = block.get("message_content.type", "text")
        if kind == "image":
            url = block.get("message_content.image.image.url")
            contents.append({"type": "image_url", "image_url": {"url": url}})
        else:
            contents.append({"type": kind, "content": block.get("message_content.text")})
    shown = [_part_text(p) for p in contents if p["type"] == "text"]
    own = "\n".join(_part_text(p) for p in parts if p["type"] == "text")
    # When both representations agree, retain the original separators between text blocks.
    separator = next((sep for sep in ("\n", "", " ") if own == sep.join(shown)), None)
    same_text = separator is not None
    if separator is None and own and shown:
        # A summary can omit repeated blocks. Match whole lines in order, once each.
        remaining = iter(shown)
        if all(line in remaining for line in own.split("\n")):
            separator = "\n"
    if contents and separator is not None and all(p["type"] == "text" for p in parts):
        parts = []
        fragments = []
        for part in contents:
            if part["type"] == "text":
                fragments.append(_part_text(part))
                continue
            if fragments:
                parts.append({"type": "text", "content": separator.join(fragments)})
                fragments.clear()
            parts.append(part)
        if fragments:
            parts.append({"type": "text", "content": separator.join(fragments)})
    elif contents:
        # Only whole fragments can be duplicates. Each occurrence accounts for one block.
        bounded = "\n" + own + "\n"
        offset = 0
        for part in contents:
            if part["type"] == "text":
                if same_text:
                    continue
                text = _part_text(part)
                pos = bounded.find("\n" + text + "\n", offset)
                if pos >= 0:
                    offset = pos + len(text) + 1
                    continue
            parts.append(part)
    in_blocks = [p for p in parts if p["type"] == "tool_call"]
    by_id = {}
    for part in in_blocks:
        cid = _call_id(part)
        if cid is not None:
            if cid in by_id:
                raise IncompleteSpan("duplicate tool call ID in content")
            by_id[cid] = part
    # Blank arguments can describe a no-argument call. Only merge named
    # duplicates within one list when a truncated JSON prefix links them.
    named_ids = set()
    for call in calls:
        cid = _call_id(call)
        if cid is not None and _usable_call(call):
            if cid in named_ids:
                raise IncompleteSpan("repeated tool call ID")
            named_ids.add(cid)
        _merge_call(parts, in_blocks, by_id, call)
    return parts


def _has_json_example(text: str) -> bool:
    """A complete JSON example followed by prose is literal text, not a cut-off envelope."""
    text = text.lstrip()
    try:
        _, end = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return False
    return bool(text[end:].strip())


def _decode_blocks(value: Any) -> Any:
    """Decode serialized blocks without treating plain text like '[draft]' as JSON."""
    if not isinstance(value, str):
        return value
    text = value.lstrip()
    decoded = maybe_json(text)
    if isinstance(decoded, str):
        if re.match(r'^\[\s*\{\s*"|^\{\s*"(?:type|content|text)"\s*:', text):
            if not _has_json_example(text):
                raise IncompleteSpan("truncated content blocks")
        return value
    return decoded


def _indexed_messages(attrs: dict[str, Any], prefix: str, default_role: str) -> list[dict[str, Any]]:
    """Messages with one attribute per field: OpenLLMetry (``0.content``, ``0.tool_calls.0.name``)
    and OpenInference (``0.message.content``, ``0.message.tool_calls.0.tool_call.function.name``)."""
    messages = []
    items = []
    indexed = _indexed_fields(attrs, prefix)
    # Independent choices can be sampled sparsely. A missing history turn or
    # a missing fragment of a single tool-use reply is not recoverable.
    alternatives = default_role == "assistant" and all(
        item.get("message.role", item.get("role", "assistant")) == "assistant"
        and item.get("message.finish_reason", item.get("finish_reason")) in ("stop", "length", "tool_calls")
        for item in indexed.values()
    )
    if not alternatives and indexed and max(indexed) != len(indexed) - 1:
        raise IncompleteSpan("missing entry in indexed history")
    stream_reasons = ("tool_use", "end_turn", "max_tokens", "stop_sequence", "pause_turn")
    for index in sorted(indexed):
        item = indexed[index]
        msg = {key.removeprefix("message."): val for key, val in item.items()}
        if msg.get("content") is not None or _indexed(msg, "tool_calls") or _indexed(msg, "contents"):
            items.append(msg)
            if alternatives:
                break  # Only the selected choice needs to be complete.
        elif "content" in msg or "tool_call_id" in msg or msg.get("role") == "tool":
            # A present but undecodable payload cannot be discarded as metadata.
            raise IncompleteSpan("missing indexed message content")
        elif default_role == "user":
            if msg.get("role") != "assistant":
                raise IncompleteSpan("missing indexed message content")
            items.append(msg)  # keep uncaptured assistant turns in the input history
        elif msg.get("finish_reason") == "tool_calls" or (prefix == "gen_ai.completion" and msg.get("finish_reason") in stream_reasons):
            raise IncompleteSpan("missing completion payload")
    # OpenLLMetry indexes Anthropic streaming blocks separately, with one
    # shared stop reason. These are fragments of a single response.
    if not items:
        return []
    reason = items[0].get("finish_reason")
    if prefix == "gen_ai.completion" and len(items) < len(indexed) and any(m.get("finish_reason") in stream_reasons for m in items):
        raise IncompleteSpan("missing streamed completion fragment")
    split_reply = (
        prefix == "gen_ai.completion" and len(items) > 1
        and reason in stream_reasons
        and all(m.get("role", "assistant") == "assistant" and m.get("finish_reason") == reason for m in items)
    )
    if prefix == "gen_ai.completion" and any(m.get("role") == "thinking" for m in items):
        split_reply = True
        if any(m.get("role", "assistant") not in ("assistant", "thinking") for m in items):
            raise IncompleteSpan("unexpected role in split completion")
    if default_role == "assistant" and not split_reply:
        items = _first_choice(items)
    reply_parts = []
    for msg in items:
        calls = [
            {key.removeprefix("tool_call.").removeprefix("function."): val for key, val in call.items()}
            for call in _indexed(msg, "tool_calls")
        ]
        blocks = _indexed(msg, "contents")
        content = msg.get("content")
        if prefix.startswith("gen_ai."):  # OpenLLMetry writes content blocks as a JSON string
            decoded = _decode_blocks(content)
            content = decoded if _is_blocks(decoded) else content
        parts = _message_parts(_content_parts(content), calls, blocks)
        if split_reply and not parts:
            raise IncompleteSpan("empty streamed completion fragment")
        if split_reply and msg.get("role") == "thinking":
            if any(p.get("type") not in ("text", "reasoning", "thinking") for p in parts):
                raise IncompleteSpan("unexpected thinking content")
            reply_parts.extend({"type": "reasoning", "content": _part_text(p)} for p in parts)
        elif split_reply:
            reply_parts.extend(parts)
        else:
            messages.extend(_parts_messages({**msg, "parts": parts}, default_role, separator="\n"))
    if split_reply:
        messages = _parts_messages({**items[0], "role": "assistant", "parts": reply_parts}, default_role)
    if default_role == "assistant" and reason in ("tool_use", "tool_calls") and not any(m.get("tool_calls") for m in messages):
        raise IncompleteSpan("tool completion has no captured call")
    return messages


def _part_text(part: dict[str, Any]) -> str:
    text = part.get("content", part.get("text", part.get("thinking")))
    if isinstance(text, (dict, list)):
        return json.dumps(text, ensure_ascii=False)
    return "" if text is None else str(text)


def _parts_messages(msg: dict[str, Any], default_role: str, separator: str = "") -> list[dict[str, Any]]:
    """A message with typed ``parts`` as chat messages. Each tool response is a ``tool`` message of
    its own, and the parts before and after it are separate turns, so results stay after their calls."""
    role = msg.get("role") or default_role
    fields = {"role": role, "tool_call_id": msg.get("tool_call_id"), "name": msg.get("name"), "train": msg.get("train")}
    turns: list[list[dict[str, Any]]] = [[]]
    out = []

    def flush(parts: list[dict[str, Any]]) -> None:
        texts = [t for p in parts if p.get("type") == "text" and (t := _part_text(p))]
        calls = [_tool_call(p) for p in parts if p.get("type") == "tool_call"]
        media = [p for p in parts if p.get("type") in ("image_url", "input_audio")]
        reasoning = [t for p in parts if p.get("type") in ("reasoning", "thinking") and (t := _part_text(p))]
        turn: dict[str, Any] = {**fields, "content": separator.join(texts) or (None if calls else ""), "tool_calls": calls}
        if media:
            shown: list[dict[str, Any]] = []
            for part in parts:
                if part in media:
                    shown.append(part)
                elif part.get("type") == "text" and (text := _part_text(part)):
                    if shown and shown[-1]["type"] == "text":  # joined as text without media is
                        text = shown.pop()["text"] + separator + text
                    shown.append({"type": "text", "text": text})
            turn["content"] = shown
        if reasoning and role == "assistant":
            turn["reasoning_content"] = "\n".join(reasoning)
        if texts or calls or media or "reasoning_content" in turn or not out:
            out.append(message(turn, role))

    for part in msg["parts"]:
        if not isinstance(part, dict) or not isinstance(part.get("type"), str):
            raise IncompleteSpan("invalid message part")
        kind = part["type"]
        if kind == "redacted_thinking":
            continue  # opaque encrypted reasoning has no usable text
        if kind == "refusal" and isinstance(part.get("refusal"), str):
            part = {"type": "text", "content": part["refusal"]}
        elif kind not in ("text", "reasoning", "thinking", "tool_call", "tool_call_response", "image_url", "input_audio"):
            raise IncompleteSpan("unsupported message part")
        if part.get("type") != "tool_call_response":
            turns[-1].append(part)
            continue
        if turns[-1]:
            flush(turns[-1])
        if "response" not in part and "result" not in part:
            raise IncompleteSpan("missing tool response")
        result = part.get("response", part.get("result"))  # Pydantic AI writes ``result``
        content = _result_content(result)
        out.append(message({"content": content, "tool_call_id": part.get("id"), "name": part.get("name")}, "tool"))
        turns.append([])
    if turns[-1] or not out:
        flush(turns[-1])
    return out


def _json_messages(value: Any, default_role: str) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            if re.match(r'^\s*(?:\[\s*)?\{\s*(?:"|$)', value):
                if not _has_json_example(value):
                    raise IncompleteSpan("truncated message envelope") from None
            return [{"role": default_role, "content": value}]
    if isinstance(value, dict) and "role" not in value:
        nested = value.get("messages", value.get("message"))
        if isinstance(nested, (dict, list)):
            return _json_messages(nested, default_role)
    if isinstance(value, dict) and ("role" in value or "content" in value or "parts" in value or "type" in value):
        value = [value]
    if isinstance(value, list):
        return [out for msg in value if isinstance(msg, dict) for out in _json_message(msg, default_role)]
    return coerce_messages(value, default_role)


def _typed_block(block: Any) -> dict[str, Any]:
    """Normalize provider text without discarding unknown conversation blocks."""
    if isinstance(block, str):
        return {"type": "text", "text": block}
    if not isinstance(block, dict):
        raise IncompleteSpan("invalid content block")
    if block.get("type") in (None, "input_text", "output_text") and isinstance(block.get("text"), str):
        return {"type": "text", "text": block["text"]}
    if not isinstance(block.get("type"), str):
        raise IncompleteSpan("invalid content block type")
    return block


def _json_message(msg: dict[str, Any], default_role: str) -> list[dict[str, Any]]:
    """One message with the semantic conventions' ``parts``, or as the provider's API has it."""
    if "role" not in msg and msg.get("type") not in (None, "message"):
        raise IncompleteSpan("unsupported provider item")
    if isinstance(msg.get("parts"), list):
        return _parts_messages(msg, default_role)
    if msg.get("role") == "tool" and isinstance(msg.get("content"), (list, dict)):
        if msg.get("tool_calls"):
            raise IncompleteSpan("tool result contains additional calls")
        content = msg["content"]
        return [message({**msg, "content": "" if content == [] else _result_content(content)}, "tool")]
    calls = msg.get("tool_calls")
    calls = [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []
    calls = [{**c, **c["function"]} if isinstance(c.get("function"), dict) else c for c in calls]
    content = msg.get("content")
    if isinstance(content, list) and any(isinstance(b, str) or (isinstance(b, dict) and ("type" in b or "text" in b)) for b in content):
        content = _block_parts([_typed_block(b) for b in content])
    else:
        content = _content_parts(content)
    parts = _message_parts(content, calls, [])
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str):
        parts.insert(0, {"type": "reasoning", "content": reasoning})
    return _parts_messages({**msg, "parts": parts}, default_role, separator="\n")


def _first_choice(messages: Any) -> Any:
    """The first of several alternative replies (``n`` > 1): in a row they would be one long conversation.
    The semantic conventions give each choice a message of its own, with its finish reason."""
    decoded = maybe_json(messages.lstrip()) if isinstance(messages, str) else messages
    if isinstance(decoded, list) and all(isinstance(m, dict) and m.get("role", "assistant") == "assistant" and m.get("finish_reason") for m in decoded):
        return decoded[:1]
    return messages


def _check_calls(messages: list[dict[str, Any]], attrs: dict[str, Any]) -> None:
    """Never infer an empty argument object from a truncated call without a supporting schema."""
    schemas = None
    for msg in messages:
        seen = set()
        for call in msg.get("tool_calls", []):
            cid = _call_id(call)
            if cid is not None:
                if cid in seen:
                    raise IncompleteSpan("ambiguous tool result ID")
                seen.add(cid)
            fn = call["function"]
            if not _blank_arguments(fn.get("arguments")):
                continue
            if schemas is None:
                schemas = {t["function"]["name"]: t["function"].get("parameters") for t in otel_tools(attrs, messages)}
            schema = schemas.get(fn["name"])
            if not schema or schema.get("type") != "object" or schema.get("required") or schema.get("minProperties"):
                raise IncompleteSpan("missing tool arguments")
            if any(k in schema for k in ("$ref", "allOf", "anyOf", "oneOf", "not", "if", "const", "enum")):
                raise IncompleteSpan("cannot infer arguments for a complex schema")
            fn["arguments"] = {}


def _join_tool_results(history: list[dict[str, Any]], reply: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match results to their preceding assistant calls before joining exporters."""
    start = len(history)
    while start and history[start - 1]["role"] == "tool":
        start -= 1
    end = next(i for i, msg in enumerate(reply) if msg["role"] != "tool")
    if not start or history[start - 1]["role"] != "assistant":
        raise IncompleteSpan("tool results without a preceding assistant turn")
    calls = history[start - 1].get("tool_calls", [])
    names = {call.get("id"): call["function"]["name"] for call in calls}
    if not calls or (len(calls) > 1 and None in names):
        raise IncompleteSpan("cannot identify the tool calls for overlapping results")

    merged = {}
    for result in history[start:] + reply[:end]:
        cid = result.get("tool_call_id")
        if cid not in names:
            raise IncompleteSpan("unmatched tool result")
        old = merged.setdefault(cid, result.copy())
        if old["content"] != result["content"]:
            raise IncompleteSpan("conflicting tool results")
        if result.get("name"):
            if result["name"] != names[cid]:
                raise IncompleteSpan("conflicting tool result names")
            old["name"] = result["name"]
    if names.keys() != merged.keys():
        raise IncompleteSpan("tool results do not match the captured calls")
    # Templates that omit result IDs rely on the order of the calls.
    return history[:start] + [merged[cid] for cid in names] + reply[end:]


def _span_history(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    """Prefer a complete exchange to fragments from another exporter on the same span."""
    history = []
    reply = []
    incomplete = False
    for prompt, completion in (
        ("gen_ai.prompt", "gen_ai.completion"),
        ("llm.input_messages", "llm.output_messages"),
        ("gen_ai.input.messages", "gen_ai.output.messages"),
    ):
        try:
            if prompt == "gen_ai.input.messages":
                inputs = _json_messages(attrs.get(prompt), "user")
                outputs = _json_messages(_first_choice(attrs.get(completion)), "assistant")
            else:
                inputs = _indexed_messages(attrs, prompt, "user")
                outputs = _indexed_messages(attrs, completion, "assistant")
            messages = inputs + outputs
            _check_calls(messages, attrs)
            _check_media(messages)
        except IncompleteSpan:
            incomplete = True
            continue
        captured = any(m["role"] == "assistant" and not _is_empty_reply(m) for m in outputs)
        if inputs and captured:
            return messages
        if inputs and not history:
            # Results can be recorded on the completion side of the exporter
            # that captured the call. Keep them ahead of a separately captured answer.
            history = inputs + [m for m in outputs if not _is_empty_reply(m)]
        if captured and not reply:
            reply = outputs

    # A complete source always wins. Otherwise combine complementary halves
    # from this span, checking the media budget for the assembled history.
    if history and reply:
        # The second source may repeat the tool results before its answer.
        if history[-1]["role"] == "tool" or reply[0]["role"] == "tool":
            messages = _join_tool_results(history, reply)
        else:
            messages = history + reply
        _check_media(messages)
        return messages
    if incomplete:
        # A broken duplicate reply cannot invalidate an output-only span,
        # but never train on a standalone reply if a recorded prompt failed.
        if reply and not any(k.startswith(("gen_ai.prompt.", "llm.input_messages.", "gen_ai.input.messages")) for k in attrs):
            return reply
        if history and all(m["role"] in ("system", "user") for m in history):
            return history
        raise IncompleteSpan("no usable history in any exporter")
    if reply:
        return reply
    # Even absent completion attributes must not promote a history turn to
    # the last assistant training target.
    if any(m["role"] == "assistant" for m in history) and not _is_empty_reply(history[-1]):
        history.append({"role": "assistant", "content": "", "train": False})
    return history


def otel_messages(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    messages = _span_history(attrs)
    # A reply with no text or calls wasn't captured, or is only reasoning: never train on it as an empty one.
    # After an earlier answer it stays, masked, or training on the last reply would pick that answer instead.
    while messages and _is_empty_reply(messages[-1]) and not any(m["role"] == "assistant" and not _is_empty_reply(m) for m in messages):
        messages.pop()
    messages = [{**m, "train": False} if _is_empty_reply(m) else m for m in messages]
    if messages and messages[0]["role"] != "system":
        system = _system_instructions(attrs.get("gen_ai.system_instructions"))
        if system:
            messages.insert(0, {"role": "system", "content": system})
    return messages


def _check_media(messages: list[dict[str, Any]]) -> None:
    """Skip the span if dataset training would refuse its media: it takes inline PNG, JPEG, WebP and
    WAV in user and tool messages, and resolves neither URLs nor uploaded media."""
    found = [
        (m["role"], part)
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") in ("image_url", "input_audio")
    ]
    if not found:
        return
    from .multimodal import MediaItem, check_media_counts, decode_image, decode_wav_bytes  # needs numpy, which text imports don't

    items = []
    try:
        for role, part in found:
            if role not in ("user", "tool"):
                raise IncompleteSpan(f"a {role} message has media")
            if part["type"] == "image_url":
                image = part.get("image_url")
                items.append(MediaItem.from_data_uri(image.get("url") if isinstance(image, dict) else None))
            else:
                items.append(MediaItem.from_audio_part(part.get("input_audio")))
        check_media_counts(items)
    except RecipeDataError as exc:
        raise IncompleteSpan(str(exc)) from exc

    for item in items:
        try:
            if item.kind == "image":
                decode_image(item)
            else:
                decode_wav_bytes(item.raw_bytes, target_sr=None)
        except (ValueError, SyntaxError, EOFError, OSError, struct.error, ArithmeticError, LookupError, TypeError) as exc:
            # RecipeDataError is a ValueError. Image plugins and binary
            # parsers can also report malformed payloads directly.
            raise IncompleteSpan(f"invalid {item.kind} payload") from exc


def _is_empty_reply(msg: dict[str, Any]) -> bool:
    return msg["role"] == "assistant" and not msg.get("content") and not msg.get("tool_calls")


def _system_instructions(value: Any) -> str:
    """The instructions' text: a string, a part or a list of either, possibly as JSON."""
    decoded = _decode_blocks(value)
    parts = [p for p in (decoded if isinstance(decoded, list) else [decoded]) if p is not None]
    if any(isinstance(p, dict) and p.get("type") in (*_UNSUPPORTED_MEDIA, "image_url", "input_audio") for p in parts):
        raise IncompleteSpan("the system instructions have media")
    if not all(isinstance(p, str) or (isinstance(p, dict) and _is_text_part(p)) for p in parts):  # a prompt that is itself JSON
        return value if isinstance(value, str) else json.dumps(decoded, ensure_ascii=False)
    return "\n".join(t for p in parts if (t := p if isinstance(p, str) else _part_text(p)))


def _is_text_part(part: dict[str, Any]) -> bool:
    """A ``text`` part, or one of another type that holds text, such as OpenAI's ``input_text``."""
    kind = part.get("type")
    return kind == "text" or (isinstance(kind, str) and isinstance(part.get("content", part.get("text")), str))


def otel_tools(attrs: dict[str, Any], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prefer the first usable tool list and repair damaged definitions by function name."""
    called = {call["function"]["name"] for msg in messages for call in msg.get("tool_calls", [])}
    raw = attrs.get("gen_ai.tool.definitions")
    definitions = maybe_json(raw.strip()) if isinstance(raw, str) else raw
    incomplete = definitions is not None and not isinstance(definitions, list)
    sources = (
        definitions if isinstance(definitions, list) else [],
        [t["tool.json_schema"] for t in _indexed(attrs, "llm.tools") if "tool.json_schema" in t],  # OpenInference
        _indexed(attrs, "llm.request.functions"),  # OpenLLMetry
    )
    # Keep valid tools from the preferred exporter. Repair a damaged schema
    # only with a definition of that same function from another exporter.
    tools: dict[str, dict[str, Any]] = {}
    missing: dict[str, set[str]] = {}
    for source in sources:
        malformed = False
        recovered = False
        for definition in source:
            tool = _json_object(definition)
            if tool is None:
                malformed = True
                continue
            nested = isinstance(tool.get("function"), dict)
            fn = tool["function"] if nested else tool
            if not (nested or tool.get("type", "function") == "function" or tool.get("input_schema") is not None):
                continue  # hosted or free-form tool
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                malformed = True
                continue
            schema = fn.get("parameters") if fn.get("parameters") is not None else fn.get("input_schema")
            fields = tools.setdefault(name, {"type": "function", "function": {"name": name}})["function"]
            for field in ("description", "strict"):
                if fn.get(field) is not None:
                    fields.setdefault(field, fn[field])
            valid_copy = True
            for key, raw_schema in (("parameters", schema), ("response", fn.get("response"))):
                if raw_schema is None:
                    continue
                parsed = _json_object(raw_schema)
                if parsed is None:
                    valid_copy = False
                    if key not in fields:
                        missing.setdefault(name, set()).add(key)
                else:
                    fields.setdefault(key, parsed)
            if name in missing and not missing[name].issubset(fields):
                continue
            missing.pop(name, None)
            recovered |= valid_copy
        # A truncated entry may not even have a readable name. In recovery
        # mode, keep looking until every captured function is accounted for.
        if recovered and not missing and not malformed and (not incomplete or called.issubset(tools)):
            return list(tools.values())
        incomplete |= malformed or bool(missing)
    if incomplete or missing:
        raise IncompleteSpan("no complete tool definitions")
    return list(tools.values())


def parse_otel(row: dict[str, Any]) -> dict[str, Any]:
    attrs = otel_attributes(row)
    record: dict[str, Any] = {"messages": otel_messages(attrs)}  # raises IncompleteSpan to skip the span
    try:
        tools = otel_tools(attrs, record["messages"])
    except IncompleteSpan:
        # A damaged definition cannot describe a captured call. Plain exchanges
        # can still be imported without attaching the broken tool set.
        if any(m.get("tool_calls") or m["role"] == "tool" for m in record["messages"]):
            raise
        tools = []
    if tools:
        record["tools"] = tools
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
