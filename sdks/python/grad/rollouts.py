"""Local BYO-Eval rollout proxy, proxy-optional rollout sessions, eval runner, and training converters.

Point any existing agent or eval harness at :class:`RolloutProxy` (or run proxy-optional with
:func:`start_rollout` for personal-subscription CLIs like Claude Code / Codex CLI) to capture
``grad.trajectory/1`` records, compare frontier BYOK and Gradiated models locally, run GEPA
prompt optimization via ``prompt_overrides``, and convert trajectories into SFT / DPO / GRPO
training datasets.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import http.server
import inspect
import json
import math
import os
import re
import socket
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ipaddress

import httpx

from .records import PreferencePair, Trajectory

if TYPE_CHECKING:
    from .client import Grad
    from .trainers import Snapshot, TrainerEndpoint

MAX_BODY_BYTES = 16 * 1024 * 1024


class _ProxyHTTPError(Exception):
    def __init__(self, status: int, message: str, *, error_type: str = "invalid_request_error", code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code or error_type


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().strip("[]").lower()
    if cleaned == "localhost" or cleaned.endswith(".localhost"):
        return True
    if not cleaned:
        return False
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _is_ipv6_host(host: str) -> bool:
    cleaned = host.strip().strip("[]")
    try:
        return ipaddress.ip_address(cleaned).version == 6
    except ValueError:
        return False


def _is_valid_loopback_host_header(raw_host: str | None) -> bool:
    if not raw_host:
        return False
    value = raw_host.strip()
    if not value or any(ch.isspace() or ch in "/\\@?#" for ch in value):
        return False
    try:
        parsed = urllib.parse.urlsplit(f"http://{value}")
        parsed.port
    except ValueError:
        return False
    if not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
        return False
    return _is_loopback_host(parsed.hostname)


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") in (None, "text", "output_text", "input_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str) and "text" not in item:
                    parts.append(item["content"])
        return "".join(parts)
    return str(content)


def _has_media_parts(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(item, Mapping) and item.get("type") in ("image_url", "input_audio")
        for item in content
    )


def _normalize_tool_call(raw: Mapping[str, Any]) -> dict[str, Any]:
    fn_raw = raw.get("function")
    fn = dict(fn_raw) if isinstance(fn_raw, Mapping) else {}
    args = fn.get("arguments", "{}")
    if not isinstance(args, str):
        args = json.dumps(args, sort_keys=True)
    call_id = raw.get("id")
    return {
        "id": str(call_id) if call_id else f"call_{uuid.uuid4().hex[:12]}",
        "type": str(raw.get("type") or "function"),
        "function": {"name": str(fn.get("name") or ""), "arguments": args},
    }


def _normalize_openai_message(raw: Mapping[str, Any]) -> dict[str, Any]:
    role = raw.get("role")
    if not isinstance(role, str) or not role:
        raise _ProxyHTTPError(400, "Each message must include a non-empty string 'role'.")
    if role == "developer":
        role = "system"
    raw_content = raw.get("content")
    content: Any = copy.deepcopy(raw_content) if _has_media_parts(raw_content) else _extract_text(raw_content)
    msg: dict[str, Any] = {"role": role, "content": content}
    if raw.get("name") is not None:
        msg["name"] = str(raw["name"])
    if raw.get("tool_call_id") is not None:
        msg["tool_call_id"] = str(raw["tool_call_id"])
    if raw.get("is_error") is True:
        msg["is_error"] = True
    if raw.get("reasoning_content") is not None:
        msg["reasoning_content"] = str(raw["reasoning_content"])
    raw_calls = raw.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        msg["tool_calls"] = [_normalize_tool_call(tc) for tc in raw_calls if isinstance(tc, Mapping)]
    return msg


def _normalize_openai_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if raw_tools is None:
        return None
    if not isinstance(raw_tools, list):
        raise _ProxyHTTPError(400, "'tools' must be a list of tool definitions.")
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            raise _ProxyHTTPError(400, "Each entry in 'tools' must be an object.")
        out.append(copy.deepcopy(dict(item)))
    return out


def _anthropic_to_openai_messages(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    system = body.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        sys_parts = [
            b if isinstance(b, str) else str(b.get("text") or "")
            for b in system
            if isinstance(b, str) or (isinstance(b, Mapping) and b.get("type") in (None, "text") and isinstance(b.get("text"), str))
        ]
        if sys_parts:
            messages.append({"role": "system", "content": "\n".join(sys_parts)})
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise _ProxyHTTPError(400, "'messages' must be a non-empty list.")
    for item in raw_messages:
        if not isinstance(item, Mapping):
            raise _ProxyHTTPError(400, "Each entry in 'messages' must be an object.")
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant"):
            raise _ProxyHTTPError(400, f"Unsupported Anthropic message role {role!r}; expected 'user' or 'assistant'.")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise _ProxyHTTPError(400, "Message 'content' must be a string or a list of content blocks.")
        if role == "user":
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, Mapping):
                    btype = block.get("type")
                    if btype == "tool_result":
                        if text_parts:
                            messages.append({"role": "user", "content": "".join(text_parts)})
                            text_parts.clear()
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(block.get("tool_use_id") or ""),
                                "content": _extract_text(block.get("content")),
                            }
                        )
                    elif btype == "text" or isinstance(block.get("text"), str):
                        text_parts.append(str(block.get("text") or ""))
            if text_parts or not messages or messages[-1]["role"] != "tool":
                messages.append({"role": "user", "content": "".join(text_parts)})
        else:
            thinking_parts: list[str] = []
            text_parts = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, Mapping):
                    btype = block.get("type")
                    if btype == "thinking":
                        thinking_parts.append(str(block.get("thinking") or ""))
                    elif btype == "text":
                        text_parts.append(str(block.get("text") or ""))
                    elif btype == "tool_use":
                        name = str(block.get("name") or "")
                        raw_input = block.get("input")
                        args_obj = dict(raw_input) if isinstance(raw_input, Mapping) else {}
                        tool_calls.append(
                            {
                                "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"),
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args_obj, sort_keys=True)},
                            }
                        )
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if thinking_parts:
                msg["reasoning_content"] = "\n".join(thinking_parts)
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
    return messages


def _anthropic_to_openai_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if raw_tools is None:
        return None
    if not isinstance(raw_tools, list):
        raise _ProxyHTTPError(400, "'tools' must be a list of tool definitions.")
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            raise _ProxyHTTPError(400, "Each entry in 'tools' must be an object.")
        if item.get("type") == "function" and isinstance(item.get("function"), Mapping):
            out.append(copy.deepcopy(dict(item)))
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise _ProxyHTTPError(400, "Each Anthropic tool definition requires a non-empty 'name'.")
        schema = item.get("input_schema")
        params = copy.deepcopy(dict(schema)) if isinstance(schema, Mapping) else {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {"name": name, "description": str(item.get("description") or ""), "parameters": params},
            }
        )
    return out

__all__ = [
    "ByoEvalReport",
    "ModelEvalSummary",
    "RolloutProxy",
    "RolloutSession",
    "from_braintrust_score",
    "from_langsmith_feedback",
    "run_byo_eval",
    "start_rollout",
    "to_dpo_pairs",
    "to_grpo_groups",
    "to_sft_records",
    "trajectory_to_record",
]

DEFAULT_OPENAI_UPSTREAM = "https://api.openai.com"
DEFAULT_ANTHROPIC_UPSTREAM = "https://api.anthropic.com"
TRAJECTORY_SCHEMA = "grad.trajectory/1"

_SECRET_PATTERN = re.compile(
    r"(?i)"
    r"(Bearer\s+)[^\s\"',;]+"
    r"|(x-api-key\s*[:=]\s*)[^\s\"',;]+"
    r"|(api[_-]?key\s*[:=]\s*)[^\s\"',;]+"
    r"|(sk-ant-[A-Za-z0-9_-]{6,})"
    r"|(sk-[A-Za-z0-9_-]{8,})"
    r"|(grad_[A-Za-z0-9_-]{8,})"
)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

_AUTH_HEADER_NAMES = frozenset({"authorization", "x-api-key", "proxy-authorization"})


def _redact_secrets(text: str) -> str:
    """Strip Bearer tokens, OpenAI/Anthropic/Grad API keys, and x-api-key values from text."""

    def _replace(match: re.Match[str]) -> str:
        for group_idx in (1, 2, 3):
            prefix = match.group(group_idx)
            if prefix:
                return f"{prefix}[REDACTED]"
        return "[REDACTED]"

    return _SECRET_PATTERN.sub(_replace, text)


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_route_path(raw_path: str) -> tuple[str | None, str]:
    """Split an optional ``/s/<session_id>`` prefix from the API route path."""
    path = urllib.parse.urlsplit(raw_path).path
    if path.startswith("/s/"):
        rest = path[3:]
        session_part, sep, remainder = rest.partition("/")
        if not sep or not session_part:
            raise _ProxyHTTPError(400, "Invalid session-scoped proxy path; expected /s/<session_id>/v1/...")
        session_id = urllib.parse.unquote(session_part).strip()
        if not session_id or "/" in session_id:
            raise _ProxyHTTPError(400, "Invalid session_id in proxy path.")
        return session_id, f"/{remainder}"
    return None, path


def _apply_prompt_override(api_kind: str, body: Mapping[str, Any], override: str) -> tuple[dict[str, Any], str]:
    """Return a copy of ``body`` with ``override`` injected as the system prompt, plus its hash."""
    out = copy.deepcopy(dict(body))
    digest = _prompt_hash(override)
    if api_kind == "openai_chat":
        raw_messages = out.get("messages")
        messages: list[dict[str, Any]] = [dict(m) for m in raw_messages if isinstance(m, Mapping)] if isinstance(raw_messages, list) else []
        replaced = False
        new_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") in ("system", "developer"):
                if not replaced:
                    new_messages.append({"role": "system", "content": override})
                    replaced = True
                continue
            new_messages.append(msg)
        if not replaced:
            new_messages.insert(0, {"role": "system", "content": override})
        out["messages"] = new_messages
    elif api_kind == "openai_responses":
        out["instructions"] = override
    elif api_kind == "anthropic_messages":
        out["system"] = override
    return out, digest


def _responses_input_to_messages(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
            elif isinstance(item, Mapping):
                item_type = item.get("type")
                if item_type == "function_call_output":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(item.get("call_id") or ""),
                            "content": _extract_text(item.get("output")),
                        }
                    )
                elif item_type == "function_call":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                                    "type": "function",
                                    "function": {
                                        "name": str(item.get("name") or ""),
                                        "arguments": str(item.get("arguments") or "{}"),
                                    },
                                }
                            ],
                        }
                    )
                elif isinstance(item.get("role"), str):
                    messages.append(_normalize_openai_message(item))
    return messages


def _normalize_request_messages(api_kind: str, body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    if api_kind == "openai_chat":
        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return [], None
        msgs = [_normalize_openai_message(m) for m in raw_msgs if isinstance(m, Mapping)]
        tools = _normalize_openai_tools(body.get("tools")) if isinstance(body.get("tools"), list) else None
        return msgs, tools
    if api_kind == "anthropic_messages":
        try:
            msgs = _anthropic_to_openai_messages(body)
            tools = _anthropic_to_openai_tools(body.get("tools")) if isinstance(body.get("tools"), list) else None
            return msgs, tools
        except _ProxyHTTPError:
            return [], None
    if api_kind == "openai_responses":
        tools = _normalize_openai_tools(body.get("tools")) if isinstance(body.get("tools"), list) else None
        return _responses_input_to_messages(body), tools
    return [], None


def _int_or_zero(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


def _extract_openai_chat_response(data: Mapping[str, Any]) -> tuple[dict[str, Any], str | None, int, int, str | None]:
    model = str(data["model"]) if isinstance(data.get("model"), str) else None
    raw_usage = data.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    in_toks = _int_or_zero(usage.get("prompt_tokens", usage.get("input_tokens")))
    out_toks = _int_or_zero(usage.get("completion_tokens", usage.get("output_tokens")))
    choices = data.get("choices")
    msg: dict[str, Any] = {"role": "assistant", "content": ""}
    finish_reason: str | None = None
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        c0 = choices[0]
        if isinstance(c0.get("finish_reason"), str):
            finish_reason = c0["finish_reason"]
        raw_msg = c0.get("message")
        if isinstance(raw_msg, Mapping):
            msg = {
                "role": str(raw_msg.get("role") or "assistant"),
                "content": _extract_text(raw_msg.get("content")),
            }
            if isinstance(raw_msg.get("reasoning_content"), str) and raw_msg["reasoning_content"]:
                msg["reasoning_content"] = raw_msg["reasoning_content"]
            raw_tcs = raw_msg.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                msg["tool_calls"] = [_normalize_tool_call(tc) for tc in raw_tcs if isinstance(tc, Mapping)]
    return msg, model, in_toks, out_toks, finish_reason


def _extract_openai_responses_response(data: Mapping[str, Any]) -> tuple[dict[str, Any], str | None, int, int, str | None]:
    model = str(data["model"]) if isinstance(data.get("model"), str) else None
    raw_usage = data.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    in_toks = _int_or_zero(usage.get("input_tokens", usage.get("prompt_tokens")))
    out_toks = _int_or_zero(usage.get("output_tokens", usage.get("completion_tokens")))
    status = str(data["status"]) if isinstance(data.get("status"), str) else None
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    if isinstance(data.get("output_text"), str):
        text_parts.append(data["output_text"])
    output = data.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            itype = item.get("type")
            if itype == "message" and not text_parts:
                text_parts.append(_extract_text(item.get("content")))
            elif itype == "function_call":
                tool_calls.append(
                    {
                        "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(item.get("name") or ""),
                            "arguments": str(item.get("arguments") or "{}"),
                        },
                    }
                )
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    finish_reason = "stop" if status == "completed" else status
    return msg, model, in_toks, out_toks, finish_reason


def _extract_anthropic_response(data: Mapping[str, Any]) -> tuple[dict[str, Any], str | None, int, int, str | None]:
    model = str(data["model"]) if isinstance(data.get("model"), str) else None
    raw_usage = data.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    in_toks = _int_or_zero(usage.get("input_tokens"))
    out_toks = _int_or_zero(usage.get("output_tokens"))
    stop_reason = str(data["stop_reason"]) if isinstance(data.get("stop_reason"), str) else None
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    content = data.get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, Mapping):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "thinking":
                thinking_parts.append(str(block.get("thinking") or ""))
            elif btype == "tool_use":
                raw_in = block.get("input")
                args_str = json.dumps(raw_in, sort_keys=True) if not isinstance(raw_in, str) else raw_in
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {"name": str(block.get("name") or ""), "arguments": args_str},
                    }
                )
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if thinking_parts:
        msg["reasoning_content"] = "\n".join(thinking_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg, model, in_toks, out_toks, stop_reason


class _SSEAccumulator:
    """Incremental SSE response parser for OpenAI Chat, OpenAI Responses, and Anthropic Messages."""

    def __init__(self, api_kind: str) -> None:
        self._kind = api_kind
        self._buf = ""
        self.model: str | None = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.finish_reason: str | None = None
        self._content_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._anthropic_blocks: dict[int, dict[str, Any]] = {}

    def feed_bytes(self, chunk: bytes) -> None:
        self._buf += chunk.decode("utf-8", errors="replace")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._process_line(line.rstrip("\r"))

    def _process_line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except ValueError:
            return
        if not isinstance(obj, Mapping):
            return
        if self._kind == "openai_chat":
            self._handle_openai_chat(obj)
        elif self._kind == "openai_responses":
            self._handle_openai_responses(obj)
        elif self._kind == "anthropic_messages":
            self._handle_anthropic(obj)

    def _handle_openai_chat(self, obj: Mapping[str, Any]) -> None:
        if isinstance(obj.get("model"), str):
            self.model = obj["model"]
        usage = obj.get("usage")
        if isinstance(usage, Mapping):
            self.input_tokens = max(self.input_tokens, _int_or_zero(usage.get("prompt_tokens", usage.get("input_tokens"))))
            self.output_tokens = max(self.output_tokens, _int_or_zero(usage.get("completion_tokens", usage.get("output_tokens"))))
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            return
        c0 = choices[0]
        if isinstance(c0.get("finish_reason"), str):
            self.finish_reason = c0["finish_reason"]
        delta = c0.get("delta")
        if not isinstance(delta, Mapping):
            return
        if isinstance(delta.get("content"), str):
            self._content_parts.append(delta["content"])
        if isinstance(delta.get("reasoning_content"), str):
            self._reasoning_parts.append(delta["reasoning_content"])
        raw_tcs = delta.get("tool_calls")
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if not isinstance(tc, Mapping):
                    continue
                idx = int(tc.get("index", len(self._tool_calls)))
                slot = self._tool_calls.setdefault(
                    idx,
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if isinstance(tc.get("id"), str) and tc["id"]:
                    slot["id"] = tc["id"]
                if isinstance(tc.get("type"), str) and tc["type"]:
                    slot["type"] = tc["type"]
                fn = tc.get("function")
                if isinstance(fn, Mapping):
                    if isinstance(fn.get("name"), str):
                        slot["function"]["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str):
                        slot["function"]["arguments"] += fn["arguments"]

    def _handle_openai_responses(self, obj: Mapping[str, Any]) -> None:
        etype = obj.get("type")
        if etype == "response.output_text.delta" and isinstance(obj.get("delta"), str):
            self._content_parts.append(obj["delta"])
        elif etype == "response.completed" and isinstance(obj.get("response"), Mapping):
            msg, model, in_t, out_t, reason = _extract_openai_responses_response(obj["response"])
            if model:
                self.model = model
            self.input_tokens = max(self.input_tokens, in_t)
            self.output_tokens = max(self.output_tokens, out_t)
            if reason:
                self.finish_reason = reason
            if not self._content_parts and msg.get("content"):
                self._content_parts.append(str(msg["content"]))
            if msg.get("tool_calls") and not self._tool_calls:
                for i, tc in enumerate(msg["tool_calls"]):
                    self._tool_calls[i] = tc

    def _handle_anthropic(self, obj: Mapping[str, Any]) -> None:
        etype = obj.get("type")
        if etype == "message_start" and isinstance(obj.get("message"), Mapping):
            m = obj["message"]
            if isinstance(m.get("model"), str):
                self.model = m["model"]
            usage = m.get("usage")
            if isinstance(usage, Mapping):
                self.input_tokens = max(self.input_tokens, _int_or_zero(usage.get("input_tokens")))
        elif etype == "content_block_start" and isinstance(obj.get("content_block"), Mapping):
            idx = int(obj.get("index", len(self._anthropic_blocks)))
            cb = obj["content_block"]
            btype = str(cb.get("type") or "")
            if btype == "tool_use":
                self._anthropic_blocks[idx] = {
                    "type": "tool_use",
                    "id": str(cb.get("id") or f"toolu_{idx}"),
                    "name": str(cb.get("name") or ""),
                    "partial_json": [],
                }
            elif btype == "text":
                self._anthropic_blocks[idx] = {"type": "text"}
                if isinstance(cb.get("text"), str) and cb["text"]:
                    self._content_parts.append(cb["text"])
            elif btype == "thinking":
                self._anthropic_blocks[idx] = {"type": "thinking"}
                if isinstance(cb.get("thinking"), str) and cb["thinking"]:
                    self._reasoning_parts.append(cb["thinking"])
        elif etype == "content_block_delta" and isinstance(obj.get("delta"), Mapping):
            idx = int(obj.get("index", 0))
            delta = obj["delta"]
            dtype = delta.get("type")
            if dtype == "text_delta" and isinstance(delta.get("text"), str):
                self._content_parts.append(delta["text"])
            elif dtype == "thinking_delta" and isinstance(delta.get("thinking"), str):
                self._reasoning_parts.append(delta["thinking"])
            elif dtype == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                blk = self._anthropic_blocks.get(idx)
                if blk and blk.get("type") == "tool_use":
                    blk["partial_json"].append(delta["partial_json"])
        elif etype == "message_delta":
            delta = obj.get("delta")
            if isinstance(delta, Mapping) and isinstance(delta.get("stop_reason"), str):
                self.finish_reason = delta["stop_reason"]
            usage = obj.get("usage")
            if isinstance(usage, Mapping):
                self.input_tokens = max(self.input_tokens, _int_or_zero(usage.get("input_tokens")))
                self.output_tokens = max(self.output_tokens, _int_or_zero(usage.get("output_tokens")))

    def finalize(self) -> tuple[dict[str, Any], str | None, int, int, str | None]:
        if self._buf.strip():
            self._process_line(self._buf.strip())
            self._buf = ""
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self._content_parts)}
        if self._reasoning_parts:
            msg["reasoning_content"] = "".join(self._reasoning_parts)
        tool_calls: list[dict[str, Any]] = []
        if self._tool_calls:
            tool_calls = [self._tool_calls[k] for k in sorted(self._tool_calls)]
        elif self._anthropic_blocks:
            for idx in sorted(self._anthropic_blocks):
                blk = self._anthropic_blocks[idx]
                if blk.get("type") == "tool_use":
                    args_str = "".join(blk["partial_json"]) or "{}"
                    tool_calls.append(
                        {
                            "id": blk["id"],
                            "type": "function",
                            "function": {"name": blk["name"], "arguments": args_str},
                        }
                    )
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return msg, self.model, self.input_tokens, self.output_tokens, self.finish_reason


@dataclass
class _RecordedSession:
    session_id: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] | None = None
    model: str | None = None
    turns: int = 0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    prompt_override_hash: str | None = None
    used_snapshot: bool = False


class _RolloutHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], proxy: RolloutProxy) -> None:
        self.address_family = socket.AF_INET6 if _is_ipv6_host(server_address[0]) else socket.AF_INET
        self.proxy = proxy
        super().__init__(server_address, _RolloutRequestHandler)


class _RolloutRequestHandler(http.server.BaseHTTPRequestHandler):
    server: _RolloutHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _check_loopback_host(self) -> None:
        if self.server.proxy._loopback and not _is_valid_loopback_host_header(self.headers.get("Host")):
            raise _ProxyHTTPError(403, "Rejected non-loopback Host header.", error_type="forbidden")

    def _read_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            raise _ProxyHTTPError(400, "Invalid Content-Length header.") from None
        if length < 0 or length > self.server.proxy._max_body_bytes:
            raise _ProxyHTTPError(413, f"Request body exceeds {self.server.proxy._max_body_bytes} bytes.")
        return self.rfile.read(length) if length > 0 else b""

    def _send_json_error(self, status: int, message: str, *, anthropic: bool = False) -> None:
        safe_msg = _redact_secrets(message)
        if anthropic:
            payload: dict[str, Any] = {"type": "error", "error": {"type": "api_error", "message": safe_msg}}
        else:
            payload = {"error": {"message": safe_msg, "type": "proxy_error", "code": status}}
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _resolve_session_id(self, path_session: str | None) -> str:
        if path_session:
            return path_session
        for header in ("X-Grad-Session", "X-Session-Id"):
            val = self.headers.get(header)
            if val and val.strip():
                return val.strip()
        return "default"

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._check_loopback_host()
            path_session, api_path = _parse_route_path(self.path)
            if api_path == "/health":
                raw = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            if api_path == "/v1/models":
                self._handle_models(path_session)
                return
            raise _ProxyHTTPError(404, f"Unsupported GET path: {api_path}")
        except _ProxyHTTPError as exc:
            self._send_json_error(exc.status, exc.message)
        except Exception as exc:  # noqa: BLE001
            self._send_json_error(502, f"Proxy error: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        is_anthropic = False
        try:
            self._check_loopback_host()
            path_session, api_path = _parse_route_path(self.path)
            session_id = self._resolve_session_id(path_session)
            if api_path == "/v1/chat/completions":
                api_kind = "openai_chat"
            elif api_path == "/v1/responses":
                api_kind = "openai_responses"
            elif api_path == "/v1/messages":
                api_kind = "anthropic_messages"
                is_anthropic = True
            else:
                raise _ProxyHTTPError(404, f"Unsupported POST path: {api_path}")

            raw_body = self._read_body()
            try:
                body_obj = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise _ProxyHTTPError(400, "Request body must be valid JSON.") from None
            if not isinstance(body_obj, dict):
                raise _ProxyHTTPError(400, "Request body must be a JSON object.")

            self._proxy_inference_request(session_id, api_kind, api_path, body_obj)
        except _ProxyHTTPError as exc:
            self._send_json_error(exc.status, exc.message, anthropic=is_anthropic)
        except Exception as exc:  # noqa: BLE001
            self._send_json_error(502, f"Upstream proxy error: {exc}", anthropic=is_anthropic)

    def _handle_models(self, _path_session: str | None) -> None:
        proxy = self.server.proxy
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        now = int(time.time())
        if proxy._snapshot_endpoint is not None:
            for mid in proxy._snapshot_model_ids():
                if mid and mid not in seen:
                    seen.add(mid)
                    items.append({"id": mid, "object": "model", "created": now, "owned_by": "grad"})
        for mid in proxy._gradiated_models:
            if mid not in seen:
                seen.add(mid)
                items.append({"id": mid, "object": "model", "created": now, "owned_by": "gradiated"})
        for prefix in proxy._routes:
            if prefix not in seen:
                seen.add(prefix)
                items.append({"id": prefix, "object": "model", "created": now, "owned_by": "custom"})
        raw = json.dumps({"object": "list", "data": items}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _forward_headers(self, route_kind: str, session_id: str) -> dict[str, str]:
        proxy = self.server.proxy
        out: dict[str, str] = {"Content-Type": "application/json"}
        for key, value in self.headers.items():
            lower = key.lower()
            if lower in _HOP_BY_HOP_HEADERS or lower in ("content-type", "accept-encoding"):
                continue
            out[key] = value
        if route_kind == "snapshot":
            out["X-Grad-Session"] = session_id
            # Never forward user frontier keys to the trainer endpoint; inject its scoped token.
            for k in list(out):
                if k.lower() in _AUTH_HEADER_NAMES:
                    out.pop(k, None)
            if proxy._snapshot_endpoint is not None and proxy._snapshot_endpoint.api_key:
                out["Authorization"] = f"Bearer {proxy._snapshot_endpoint.api_key}"
                out["x-api-key"] = proxy._snapshot_endpoint.api_key
        elif route_kind == "gradiated" and proxy._gradiated_api_key:
            has_auth = any(k.lower() == "authorization" and out[k].strip() for k in out)
            if not has_auth or any(
                k.lower() == "authorization" and out[k].strip() in ("Bearer grad-local", "Bearer dummy", "Bearer test")
                for k in out
            ):
                for k in list(out):
                    if k.lower() == "authorization":
                        out.pop(k, None)
                out["Authorization"] = f"Bearer {proxy._gradiated_api_key}"
        return out

    def _proxy_inference_request(
        self,
        session_id: str,
        api_kind: str,
        api_path: str,
        body: dict[str, Any],
    ) -> None:
        proxy = self.server.proxy
        override = proxy.get_prompt_override(session_id)
        override_hash: str | None = None
        if override is not None:
            body, override_hash = _apply_prompt_override(api_kind, body, override)

        model_name = str(body.get("model") or "")
        route_kind, upstream_base = proxy._resolve_upstream(api_kind, model_name)
        target_url = _join_upstream_url(upstream_base, api_path)
        headers = self._forward_headers(route_kind, session_id)
        req_messages, req_tools = _normalize_request_messages(api_kind, body)
        payload_bytes = json.dumps(body).encode("utf-8")

        t0 = time.perf_counter()
        try:
            with proxy._http.stream("POST", target_url, content=payload_bytes, headers=headers) as upstream:
                content_type = upstream.headers.get("content-type", "application/json")
                is_sse = "text/event-stream" in content_type.lower()
                if is_sse and upstream.status_code < 400:
                    self.send_response(upstream.status_code)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    acc = _SSEAccumulator(api_kind)
                    for chunk in upstream.iter_bytes():
                        if not chunk:
                            continue
                        acc.feed_bytes(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    assistant_msg, resp_model, in_t, out_t, finish_reason = acc.finalize()
                    proxy._record_turn(
                        session_id=session_id,
                        req_messages=req_messages,
                        req_tools=req_tools,
                        assistant_msg=assistant_msg,
                        model=resp_model or model_name or None,
                        latency_ms=latency_ms,
                        input_tokens=in_t,
                        output_tokens=out_t,
                        finish_reason=finish_reason,
                        prompt_override_hash=override_hash,
                        used_snapshot=(route_kind == "snapshot"),
                    )
                    return

                resp_bytes = upstream.read()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if upstream.status_code < 400:
                    try:
                        parsed = json.loads(resp_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        parsed = None
                    if isinstance(parsed, Mapping):
                        if api_kind == "openai_chat":
                            assistant_msg, resp_model, in_t, out_t, finish_reason = _extract_openai_chat_response(parsed)
                        elif api_kind == "openai_responses":
                            assistant_msg, resp_model, in_t, out_t, finish_reason = _extract_openai_responses_response(parsed)
                        else:
                            assistant_msg, resp_model, in_t, out_t, finish_reason = _extract_anthropic_response(parsed)
                        proxy._record_turn(
                            session_id=session_id,
                            req_messages=req_messages,
                            req_tools=req_tools,
                            assistant_msg=assistant_msg,
                            model=resp_model or model_name or None,
                            latency_ms=latency_ms,
                            input_tokens=in_t,
                            output_tokens=out_t,
                            finish_reason=finish_reason,
                            prompt_override_hash=override_hash,
                            used_snapshot=(route_kind == "snapshot"),
                        )

                # A client can call finish() as soon as the response arrives. Record the turn first.
                self.send_response(upstream.status_code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp_bytes)
        except httpx.HTTPError as exc:
            raise _ProxyHTTPError(502, f"Upstream request failed: {_redact_secrets(str(exc))}") from None


def _join_upstream_url(base: str, api_path: str) -> str:
    clean_base = base.rstrip("/")
    if clean_base.endswith("/v1") and api_path.startswith("/v1/"):
        return f"{clean_base}{api_path[3:]}"
    return f"{clean_base}{api_path}"


class RolloutProxy:
    """Multi-backend local OpenAI + Anthropic proxy for BYO evals, RL, and prompt optimization.

    Supports concurrent routing across:
    - A live :class:`grad.Snapshot` (delegating to the server-side trainer endpoint for exact RL tokens & logprobs)
    - Gradiated inference endpoints (``gradiated_base_url`` + ``gradiated_api_key``)
    - BYOK frontier pass-through (OpenAI / Anthropic / custom ``routes`` with 0% markup and key redaction)
    - Per-session or global ``system_prompt`` overrides for GEPA / prompt optimization
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        snapshot: Snapshot | None = None,
        snapshot_models: Sequence[str] | None = None,
        gradiated_base_url: str | None = None,
        gradiated_api_key: str | None = None,
        gradiated_models: Sequence[str] | None = None,
        openai_upstream: str = DEFAULT_OPENAI_UPSTREAM,
        anthropic_upstream: str = DEFAULT_ANTHROPIC_UPSTREAM,
        routes: Mapping[str, str] | None = None,
        system_prompt: str | None = None,
        request_timeout_s: float = 120.0,
        max_body_bytes: int = MAX_BODY_BYTES,
    ) -> None:
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise ValueError(f"port must be an integer in 0..65535, got {port!r}.")
        self._host = host
        self._loopback = _is_loopback_host(host)
        self._max_body_bytes = max_body_bytes
        self._openai_upstream = openai_upstream.rstrip("/")
        self._anthropic_upstream = anthropic_upstream.rstrip("/")
        self._gradiated_base_url = (gradiated_base_url or os.environ.get("GRADIATED_INFERENCE_BASE_URL") or "").rstrip("/") or None
        self._gradiated_api_key = gradiated_api_key if gradiated_api_key is not None else os.environ.get("GRADIATED_API_KEY")
        self._gradiated_models: tuple[str, ...] = tuple(gradiated_models or ())
        self._snapshot_models: tuple[str, ...] = tuple(snapshot_models or ())
        self._routes: dict[str, str] = {str(k): str(v).rstrip("/") for k, v in (routes or {}).items()}
        self._global_system_prompt: str | None = system_prompt
        self._overrides_lock = threading.Lock()
        self._prompt_overrides: dict[str, str] = {}
        self._sessions_lock = threading.Lock()
        self._sessions: dict[str, _RecordedSession] = {}
        self._closed = False
        self._close_lock = threading.Lock()
        self._snapshot = snapshot
        self._snapshot_endpoint: TrainerEndpoint | None = (
            snapshot.endpoint() if snapshot is not None else None
        )
        self._http = httpx.Client(timeout=httpx.Timeout(request_timeout_s, connect=15.0))
        self._server = _RolloutHTTPServer((host, port), self)
        bound_host, bound_port = self._server.server_address[:2]
        self._bound_host = str(bound_host)
        self._port = int(bound_port)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"grad-rollout-proxy-{self._port}",
            daemon=True,
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        """Loopback base URL (e.g. ``http://127.0.0.1:54321``)."""
        host = "127.0.0.1" if self._bound_host in ("0.0.0.0", "") else ("::1" if self._bound_host == "::" else self._bound_host)
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self._port}"

    @property
    def openai_url(self) -> str:
        """Root OpenAI-compatible base URL (pass as ``OPENAI_BASE_URL``)."""
        return f"{self.base_url}/v1"

    @property
    def anthropic_url(self) -> str:
        """Root Anthropic-compatible base URL (pass as ``ANTHROPIC_BASE_URL``)."""
        return self.base_url

    def session_openai_url(self, session_id: str) -> str:
        """Path-scoped OpenAI base URL isolating traffic for ``session_id``."""
        return f"{self.base_url}/s/{urllib.parse.quote(session_id, safe='')}/v1"

    def session_anthropic_url(self, session_id: str) -> str:
        """Path-scoped Anthropic base URL isolating traffic for ``session_id``."""
        return f"{self.base_url}/s/{urllib.parse.quote(session_id, safe='')}"

    def set_prompt_override(self, session_id: str, system_prompt: str) -> None:
        """Inject ``system_prompt`` into every outgoing request for ``session_id``."""
        with self._overrides_lock:
            self._prompt_overrides[session_id] = system_prompt

    def clear_prompt_override(self, session_id: str) -> None:
        """Remove any session-level system prompt override for ``session_id``."""
        with self._overrides_lock:
            self._prompt_overrides.pop(session_id, None)

    def get_prompt_override(self, session_id: str) -> str | None:
        """Return the effective system prompt override for ``session_id`` (or global default)."""
        with self._overrides_lock:
            if session_id in self._prompt_overrides:
                return self._prompt_overrides[session_id]
        return self._global_system_prompt

    def session(
        self,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> RolloutSession:
        """Create a proxy-backed :class:`RolloutSession` (usable as a context manager)."""
        return start_rollout(
            task_id=task_id,
            session_id=session_id,
            model=model,
            proxy=self,
            system_prompt=system_prompt,
            metadata=metadata,
        )

    def _snapshot_model_ids(self) -> list[str]:
        if self._snapshot is None:
            return []
        ids: list[str] = []
        trainer_model = getattr(getattr(self._snapshot, "trainer", None), "model", "") or ""
        if trainer_model:
            ids.append(str(trainer_model))
        seq = getattr(self._snapshot, "seq", None)
        if seq is not None:
            snap_id = f"snapshot:{seq}"
            if snap_id not in ids:
                ids.append(snap_id)
        return ids

    def _resolve_upstream(self, api_kind: str, model: str) -> tuple[str, str]:
        if self._snapshot_endpoint is not None:
            ids = self._snapshot_model_ids()
            target_base = (
                self._snapshot_endpoint.anthropic_base_url
                if api_kind == "anthropic_messages"
                else self._snapshot_endpoint.openai_base_url
            )
            if self._snapshot_models:
                if model in self._snapshot_models:
                    return "snapshot", target_base
            elif not model or model in ids or model.startswith("snapshot:"):
                return "snapshot", target_base

        if self._routes and model:
            best_prefix = ""
            best_url: str | None = None
            for prefix, url in self._routes.items():
                if (model == prefix or model.startswith(prefix)) and len(prefix) > len(best_prefix):
                    best_prefix = prefix
                    best_url = url
            if best_url is not None:
                return "custom", best_url

        if self._gradiated_base_url is not None and model:
            if (
                model in self._gradiated_models
                or any(model.startswith(m) for m in self._gradiated_models)
                or model.startswith("gradiated/")
                or "@" in model
            ):
                return "gradiated", self._gradiated_base_url

        if api_kind == "anthropic_messages":
            return "anthropic", self._anthropic_upstream
        return "openai", self._openai_upstream

    def _get_or_create_session(self, session_id: str) -> _RecordedSession:
        with self._sessions_lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = _RecordedSession(session_id=session_id)
                self._sessions[session_id] = state
            return state

    def _record_turn(
        self,
        *,
        session_id: str,
        req_messages: list[dict[str, Any]],
        req_tools: list[dict[str, Any]] | None,
        assistant_msg: dict[str, Any],
        model: str | None,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        finish_reason: str | None,
        prompt_override_hash: str | None,
        used_snapshot: bool,
    ) -> None:
        state = self._get_or_create_session(session_id)
        with state.lock:
            if not state.messages or len(req_messages) >= len(state.messages):
                state.messages = copy.deepcopy(req_messages) + [copy.deepcopy(assistant_msg)]
            else:
                state.messages.extend(copy.deepcopy(req_messages) + [copy.deepcopy(assistant_msg)])
            if req_tools is not None:
                state.tools = copy.deepcopy(req_tools)
            if model:
                state.model = model
            state.turns += 1
            state.latency_ms += latency_ms
            state.input_tokens += input_tokens
            state.output_tokens += output_tokens
            if finish_reason:
                state.finish_reason = "done" if finish_reason in ("stop", "end_turn") else finish_reason
            if prompt_override_hash:
                state.prompt_override_hash = prompt_override_hash
            if used_snapshot:
                state.used_snapshot = True

    def _build_trajectory_for_session(self, session_id: str) -> Trajectory | None:
        with self._sessions_lock:
            state = self._sessions.get(session_id)
        if state is None:
            return None
        with state.lock:
            meta: dict[str, Any] = {}
            if state.model:
                meta["model"] = state.model
            if state.prompt_override_hash:
                meta["prompt_override_hash"] = state.prompt_override_hash
            traj = Trajectory(
                messages=copy.deepcopy(state.messages),
                session_id=session_id,
                tools=copy.deepcopy(state.tools),
                metrics={
                    "latency_ms": round(state.latency_ms, 3),
                    "input_tokens": float(state.input_tokens),
                    "output_tokens": float(state.output_tokens),
                    "turns": float(state.turns),
                },
                metadata=meta,
                usage={
                    "prompt_tokens": state.input_tokens,
                    "completion_tokens": state.output_tokens,
                },
                turns=state.turns,
                finish_reason=state.finish_reason or "done",
                timestamp=_utc_now_iso(),
            )
            used_snapshot = state.used_snapshot

        if used_snapshot and self._snapshot_endpoint is not None:
            snap_trajs = self._snapshot_endpoint.trajectories(session_id=session_id)
            if snap_trajs:
                latest = snap_trajs[-1]
                traj.segments = copy.deepcopy(latest.segments)
                traj.policy = dict(latest.policy)
                traj.sampling = dict(latest.sampling)
                if latest.usage:
                    traj.usage = dict(latest.usage)
                traj.rollout_id = latest.rollout_id
        return traj

    def trajectories(self, session_id: str | None = None) -> list[Trajectory]:
        """Return captured :class:`grad.Trajectory` objects (all sessions or one ``session_id``)."""
        with self._sessions_lock:
            ids = [session_id] if session_id is not None else list(self._sessions.keys())
        out: list[Trajectory] = []
        for sid in ids:
            traj = self._build_trajectory_for_session(sid)
            if traj is not None:
                out.append(traj)
        return out

    def reset_trajectories(self, session_id: str | None = None) -> None:
        """Clear recorded session trajectories."""
        with self._sessions_lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)
        if self._snapshot_endpoint is not None:
            self._snapshot_endpoint.clear_sessions(session_id=session_id)

    def close(self) -> None:
        """Stop the local proxy server and close upstream HTTP connections (idempotent)."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)
        self._http.close()
        if self._snapshot_endpoint is not None:
            self._snapshot_endpoint.close()

    def __enter__(self) -> RolloutProxy:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class RolloutSession:
    """A single rollout handle — works with :class:`RolloutProxy` or completely proxy-optional."""

    def __init__(
        self,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        proxy: RolloutProxy | None = None,
        system_prompt: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.session_id = session_id or f"s_{uuid.uuid4().hex[:16]}"
        self.task_id = task_id
        self.model = model
        self._proxy = proxy
        self._system_prompt = system_prompt
        self._metadata = dict(metadata or {})
        self._started_at = time.perf_counter()
        self._recorded_messages: list[dict[str, Any]] = []
        self.trajectory: Trajectory | None = None
        if self._proxy is not None and system_prompt is not None:
            self._proxy.set_prompt_override(self.session_id, system_prompt)

    @property
    def openai_url(self) -> str | None:
        """Session-scoped OpenAI base URL when proxy-backed, else ``None``."""
        return self._proxy.session_openai_url(self.session_id) if self._proxy is not None else None

    @property
    def anthropic_url(self) -> str | None:
        """Session-scoped Anthropic base URL when proxy-backed, else ``None``."""
        return self._proxy.session_anthropic_url(self.session_id) if self._proxy is not None else None

    def env(self) -> dict[str, str]:
        """Environment variables to inject into a subprocess or SDK client."""
        out: dict[str, str] = {"GRAD_SESSION_ID": self.session_id}
        if self._proxy is not None:
            out["OPENAI_BASE_URL"] = self._proxy.session_openai_url(self.session_id)
            out["ANTHROPIC_BASE_URL"] = self._proxy.session_anthropic_url(self.session_id)
        return out

    def add_message(self, role: str, content: Any, **extra: Any) -> None:
        """Append a message manually in proxy-optional mode."""
        msg: dict[str, Any] = {"role": role, "content": content, **extra}
        self._recorded_messages.append(msg)

    def finish(
        self,
        reward: float,
        *,
        scores: Mapping[str, float] | None = None,
        metrics: Mapping[str, float] | None = None,
        group_id: str | None = None,
        feedback: str | None = None,
        model: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        transcript: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        finish_reason: str | None = None,
        error: str | None = None,
    ) -> Trajectory:
        """Finalize this rollout into a :class:`grad.Trajectory`."""
        elapsed_ms = (time.perf_counter() - self._started_at) * 1000.0
        reward_val = float(reward)
        if not math.isfinite(reward_val):
            raise ValueError(f"reward must be a finite number, got {reward!r}.")

        proxied = self._proxy._build_trajectory_for_session(self.session_id) if self._proxy is not None else None
        explicit_msgs = messages if messages is not None else transcript
        if explicit_msgs is not None:
            final_messages = [dict(m) for m in explicit_msgs]
        elif proxied is not None and proxied.messages:
            final_messages = proxied.messages
        else:
            final_messages = [dict(m) for m in self._recorded_messages]

        merged_meta: dict[str, Any] = dict(self._metadata)
        if proxied is not None:
            merged_meta.update(proxied.metadata)
        if metadata:
            merged_meta.update(metadata)
        effective_model = model or merged_meta.get("model") or self.model
        if effective_model:
            merged_meta["model"] = str(effective_model)
        if self.task_id is not None:
            merged_meta.setdefault("task_id", self.task_id)
        if feedback is not None:
            merged_meta["feedback"] = _redact_secrets(str(feedback))
        if self._system_prompt is not None:
            merged_meta.setdefault("prompt_override_hash", _prompt_hash(self._system_prompt))

        resolved_metrics: dict[str, float] = dict(proxied.metrics) if proxied is not None else {}
        resolved_metrics.setdefault("latency_ms", round(elapsed_ms, 3))
        resolved_metrics.setdefault("input_tokens", 0.0)
        resolved_metrics.setdefault("output_tokens", 0.0)
        turns = proxied.turns if proxied is not None and proxied.turns else sum(1 for m in final_messages if m.get("role") == "assistant")
        resolved_metrics["turns"] = float(turns)
        if metrics is not None:
            for k, v in metrics.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValueError(f"metrics[{k!r}] must be a finite number, got {v!r}.")
                resolved_metrics[str(k)] = float(v)

        effective_group_id = group_id if group_id is not None else self.task_id
        score_map = {str(k): float(v) for k, v in (scores or {}).items()}
        traj = Trajectory(
            messages=final_messages,
            session_id=self.session_id,
            group_id=effective_group_id,
            tools=copy.deepcopy(proxied.tools) if proxied is not None else None,
            scores=score_map,
            metrics=resolved_metrics,
            metadata=merged_meta,
            segments=list(proxied.segments) if proxied is not None else [],
            reward=reward_val,
            finish_reason=finish_reason or (proxied.finish_reason if proxied is not None else None) or "done",
            error=_redact_secrets(error) if error is not None else None,
            policy=dict(proxied.policy) if proxied is not None else {},
            sampling=dict(proxied.sampling) if proxied is not None else {},
            usage=dict(proxied.usage) if proxied is not None else {"prompt_tokens": int(resolved_metrics["input_tokens"]), "completion_tokens": int(resolved_metrics["output_tokens"])},
            turns=turns,
            task_id=self.task_id,
            rollout_id=proxied.rollout_id if proxied is not None and proxied.rollout_id else f"ro_{uuid.uuid4().hex[:16]}",
            timestamp=_utc_now_iso(),
        )
        self.trajectory = traj
        return traj

    def close(self) -> None:
        if self._proxy is not None and self._system_prompt is not None:
            self._proxy.clear_prompt_override(self.session_id)

    def __enter__(self) -> RolloutSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def start_rollout(
    *,
    task_id: str | None = None,
    session_id: str | None = None,
    model: str | None = None,
    proxy: RolloutProxy | None = None,
    system_prompt: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RolloutSession:
    """Start a :class:`RolloutSession` (works with or without a :class:`RolloutProxy`)."""
    return RolloutSession(
        task_id=task_id,
        session_id=session_id,
        model=model,
        proxy=proxy,
        system_prompt=system_prompt,
        metadata=metadata,
    )


def trajectory_to_record(traj: Trajectory) -> dict[str, Any]:
    """Serialize a :class:`grad.Trajectory` into a server-valid ``grad.trajectory/1`` dict."""
    record = traj.to_record()
    record["schema"] = TRAJECTORY_SCHEMA
    if traj.reward is not None:
        scores = dict(record.get("scores") or {})
        scores.setdefault("reward", float(traj.reward))
        record["scores"] = scores
    meta = dict(record.get("metadata") or {})
    if traj.task_id is not None:
        meta.setdefault("task_id", traj.task_id)
    if traj.finish_reason is not None:
        meta.setdefault("finish_reason", traj.finish_reason)
    if traj.error is not None:
        meta.setdefault("error", _redact_secrets(traj.error))
    if meta:
        record["metadata"] = meta
    return record


def from_braintrust_score(result: Mapping[str, Any], *, name: str | None = None) -> dict[str, Any]:
    """Normalize a Braintrust scorer result ``{score, name?, metadata?}`` into ``{reward, scores, feedback}``."""
    raw_score = result.get("score")
    reward = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else 0.0
    metric_name = str(name or result.get("name") or "score")
    metadata = result.get("metadata")
    feedback: str | None = None
    if isinstance(metadata, Mapping):
        for key in ("rationale", "reason", "comment", "feedback", "explanation"):
            if isinstance(metadata.get(key), str) and metadata[key]:
                feedback = str(metadata[key])
                break
        if feedback is None and metadata:
            feedback = json.dumps(dict(metadata), sort_keys=True)
    elif isinstance(metadata, str) and metadata:
        feedback = metadata
    return {"reward": reward, "scores": {metric_name: reward}, "feedback": feedback}


def from_langsmith_feedback(
    feedback: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Normalize LangSmith feedback ``{key, score, comment}`` (single or list) into ``{reward, scores, feedback}``."""
    items = [feedback] if isinstance(feedback, Mapping) else list(feedback)
    scores: dict[str, float] = {}
    comments: list[str] = []
    for item in items:
        key = str(item.get("key") or "score")
        val = item.get("score")
        if isinstance(val, bool):
            scores[key] = 1.0 if val else 0.0
        elif isinstance(val, (int, float)) and math.isfinite(float(val)):
            scores[key] = float(val)
        comment = item.get("comment")
        if isinstance(comment, str) and comment.strip():
            comments.append(f"{key}: {comment.strip()}" if len(items) > 1 else comment.strip())
    reward = sum(scores.values()) / len(scores) if scores else 0.0
    return {"reward": reward, "scores": scores, "feedback": "\n".join(comments) if comments else None}


def _percentile(sorted_values: Sequence[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * p
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_values[low])
    frac = rank - low
    return float(sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac)


def _task_id_of(task: Any, idx: int) -> str:
    if isinstance(task, Mapping) and task.get("id") is not None:
        return str(task["id"])
    tid = getattr(task, "id", None)
    if tid is not None:
        return str(tid)
    return f"task-{idx}"


@dataclass(frozen=True)
class ModelEvalSummary:
    """Aggregated evaluation metrics for one model in a :class:`ByoEvalReport`."""

    model: str
    total: int
    passed: int
    errors: int
    pass_rate: float
    mean_reward: float
    metric_averages: dict[str, float]
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float | None = None
    error_samples: tuple[str, ...] = ()


@dataclass
class ByoEvalReport:
    """Structured results from :func:`run_byo_eval`."""

    models: dict[str, ModelEvalSummary]
    trajectories: list[Trajectory]
    pass_threshold: float = 0.5

    def format_table(self) -> str:
        """Render a compact terminal summary table comparing every evaluated model."""
        headers = ["Model", "Tasks", "Pass%", "Mean", "P50 ms", "P95 ms", "In Tok", "Out Tok", "Err"]
        rows: list[list[str]] = []
        for summary in self.models.values():
            rows.append(
                [
                    summary.model,
                    str(summary.total),
                    f"{summary.pass_rate * 100.0:.1f}%",
                    f"{summary.mean_reward:.3f}",
                    f"{summary.p50_latency_ms:.0f}",
                    f"{summary.p95_latency_ms:.0f}",
                    str(summary.total_input_tokens),
                    str(summary.total_output_tokens),
                    str(summary.errors),
                ]
            )
        widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]

        def _fmt(cols: Sequence[str]) -> str:
            parts = []
            for idx, col in enumerate(cols):
                parts.append(col.ljust(widths[idx]) if idx == 0 else col.rjust(widths[idx]))
            return "  ".join(parts)

        lines = [_fmt(headers), "  ".join("-" * w for w in widths)]
        for row in rows:
            lines.append(_fmt(row))
        metric_lines: list[str] = []
        for summary in self.models.values():
            if summary.metric_averages:
                pairs = ", ".join(f"{k}={v:.3f}" for k, v in sorted(summary.metric_averages.items()))
                metric_lines.append(f"  {summary.model}: {pairs}")
        if metric_lines:
            lines.append("")
            lines.append("Metrics:")
            lines.extend(metric_lines)
        error_lines: list[str] = []
        for summary in self.models.values():
            if summary.error_samples:
                joined = "; ".join(summary.error_samples)
                error_lines.append(f"  {summary.model}: {joined}")
        if error_lines:
            lines.append("")
            lines.append("Errors:")
            lines.extend(error_lines)
        return "\n".join(lines)

    def save_jsonl(self, path: str | os.PathLike[str]) -> Path:
        """Write every captured trajectory as a ``grad.trajectory/1`` JSONL file."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as fh:
            for traj in self.trajectories:
                fh.write(json.dumps(trajectory_to_record(traj), ensure_ascii=False) + "\n")
        return dest

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_threshold": self.pass_threshold,
            "models": {
                name: {
                    "model": s.model,
                    "total": s.total,
                    "passed": s.passed,
                    "errors": s.errors,
                    "pass_rate": s.pass_rate,
                    "mean_reward": s.mean_reward,
                    "metric_averages": dict(s.metric_averages),
                    "p50_latency_ms": s.p50_latency_ms,
                    "p95_latency_ms": s.p95_latency_ms,
                    "total_input_tokens": s.total_input_tokens,
                    "total_output_tokens": s.total_output_tokens,
                    "total_cost_usd": s.total_cost_usd,
                    "error_samples": list(s.error_samples),
                }
                for name, s in self.models.items()
            },
            "trajectories": [trajectory_to_record(t) for t in self.trajectories],
        }


def _invoke_eval_fn(fn: Callable[[Any, RolloutSession], Any], task: Any, rollout: RolloutSession) -> Any:
    if inspect.iscoroutinefunction(fn):
        return asyncio.run(fn(task, rollout))
    res = fn(task, rollout)
    if inspect.isawaitable(res):
        async def _await_res() -> Any:
            return await res

        return asyncio.run(_await_res())
    return res


def _coerce_fn_result(result: Any, rollout: RolloutSession) -> Trajectory:
    if isinstance(result, Trajectory):
        return result
    if rollout.trajectory is not None:
        return rollout.trajectory
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        return rollout.finish(float(result))
    if isinstance(result, Mapping):
        reward = float(result.get("reward", 0.0))
        raw_scores = result.get("scores")
        scores = raw_scores if isinstance(raw_scores, Mapping) else None
        feedback = str(result["feedback"]) if result.get("feedback") is not None else None
        raw_msgs = result.get("messages", result.get("transcript"))
        msgs = raw_msgs if isinstance(raw_msgs, Sequence) and not isinstance(raw_msgs, (str, bytes)) else None
        raw_meta = result.get("metadata")
        meta = raw_meta if isinstance(raw_meta, Mapping) else None
        model = str(result["model"]) if isinstance(result.get("model"), str) else None
        return rollout.finish(
            reward,
            scores=scores,
            feedback=feedback,
            messages=msgs,
            metadata=meta,
            model=model,
        )
    return rollout.finish(0.0, finish_reason="error", error="Eval callback returned without calling rollout.finish(...).")


def _task_session_id_of(task: Any) -> str | None:
    raw = task.get("session_id") if isinstance(task, Mapping) else getattr(task, "session_id", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _estimate_trajectory_cost_usd(
    model_name: str | None,
    metrics: Mapping[str, Any],
    pricing: Mapping[str, float | Mapping[str, float]] | None,
) -> float | None:
    if not pricing or not model_name:
        return None
    spec = pricing.get(model_name)
    if spec is None:
        return None
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return float(spec)
    if isinstance(spec, Mapping):
        in_rate = spec.get("prompt", spec.get("input"))
        out_rate = spec.get("completion", spec.get("output"))
        if in_rate is None and out_rate is None:
            return None
        in_toks = float(metrics.get("input_tokens", 0.0) or 0.0)
        out_toks = float(metrics.get("output_tokens", 0.0) or 0.0)
        cost = (in_toks * float(in_rate or 0.0) + out_toks * float(out_rate or 0.0)) / 1_000_000.0
        return round(cost, 8)
    return None


def run_byo_eval(
    tasks: Sequence[Any],
    fn: Callable[[Any, RolloutSession], Any],
    *,
    models: Sequence[str] | None = None,
    proxy: RolloutProxy | None = None,
    system_prompt: str | None = None,
    pass_threshold: float = 0.5,
    max_concurrency: int = 4,
    timeout_s: float | None = None,
    retries: int = 0,
    score_name: str | None = None,
    pricing: Mapping[str, float | Mapping[str, float]] | None = None,
    upload_dataset: str | None = None,
    client: Grad | None = None,
) -> ByoEvalReport:
    """Run a local BYO eval callback ``fn(task, rollout)`` across tasks and models in parallel.

    Pass ``score_name`` (e.g. ``"pass"``) to mirror ``reward`` into ``scores[score_name]`` and
    ``pricing`` (per-model USD per 1M input/output tokens, or flat USD per request) to populate
    ``metrics.cost_usd`` so uploaded trajectories feed directly into :class:`RouterRecipe`.
    """
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency!r}.")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries!r}.")

    model_list: list[str | None] = list(models) if models is not None else [None]
    work_items: list[tuple[int, str | None, int, Any]] = []
    seq = 0
    for model_name in model_list:
        for task_idx, task in enumerate(tasks):
            work_items.append((seq, model_name, task_idx, task))
            seq += 1

    def _finalize_traj(traj: Trajectory, task: Any, task_id: str, task_idx: int, model_name: str | None) -> Trajectory:
        traj.task_id = task_id
        traj.task_index = task_idx
        task_sid = _task_session_id_of(task)
        if task_sid is not None:
            traj.session_id = task_sid
        if model_name and "model" not in traj.metadata:
            traj.metadata["model"] = model_name
        if score_name and not traj.failed and score_name not in traj.scores and traj.reward is not None:
            traj.scores[score_name] = float(traj.reward)
        if pricing and "cost_usd" not in traj.metrics:
            est_cost = _estimate_trajectory_cost_usd(
                str(traj.metadata.get("model") or model_name or ""),
                traj.metrics,
                pricing,
            )
            if est_cost is not None:
                traj.metrics["cost_usd"] = est_cost
        return traj

    def _run_one(model_name: str | None, task_idx: int, task: Any) -> Trajectory:
        task_id = _task_id_of(task, task_idx)
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            with start_rollout(
                task_id=task_id,
                model=model_name,
                proxy=proxy,
                system_prompt=system_prompt,
                metadata={"task_index": task_idx, "attempt": attempt},
            ) as rollout:
                try:
                    if timeout_s is not None:
                        with ThreadPoolExecutor(max_workers=1) as inner:
                            fut = inner.submit(_invoke_eval_fn, fn, task, rollout)
                            raw = fut.result(timeout=timeout_s)
                    else:
                        raw = _invoke_eval_fn(fn, task, rollout)
                    traj = _coerce_fn_result(raw, rollout)
                    return _finalize_traj(traj, task, task_id, task_idx, model_name)
                except FuturesTimeoutError as exc:
                    last_exc = exc
                    if attempt == retries:
                        traj = rollout.finish(
                            0.0,
                            finish_reason="timeout",
                            error=f"Task timed out after {timeout_s}s",
                            model=model_name,
                        )
                        return _finalize_traj(traj, task, task_id, task_idx, model_name)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt == retries:
                        traj = rollout.finish(
                            0.0,
                            finish_reason="error",
                            error=_redact_secrets(f"{type(exc).__name__}: {exc}"),
                            model=model_name,
                        )
                        return _finalize_traj(traj, task, task_id, task_idx, model_name)
        # Unreachable, kept for strict mypy exhaustiveness
        raise RuntimeError(f"Task {task_id} failed: {last_exc}")  # pragma: no cover

    results_by_seq: dict[int, Trajectory] = {}
    if max_concurrency == 1 or len(work_items) <= 1:
        for item_seq, model_name, task_idx, task in work_items:
            results_by_seq[item_seq] = _run_one(model_name, task_idx, task)
    else:
        with ThreadPoolExecutor(max_workers=min(max_concurrency, len(work_items))) as pool:
            future_map = {
                pool.submit(_run_one, model_name, task_idx, task): item_seq
                for item_seq, model_name, task_idx, task in work_items
            }
            for fut in as_completed(future_map):
                item_seq = future_map[fut]
                results_by_seq[item_seq] = fut.result()

    trajectories = [results_by_seq[i] for i in range(len(work_items))]
    grouped: dict[str, list[Trajectory]] = {}
    for traj in trajectories:
        model_label = str(traj.metadata.get("model") or "default")
        grouped.setdefault(model_label, []).append(traj)

    summaries: dict[str, ModelEvalSummary] = {}
    for model_label, group in grouped.items():
        total = len(group)
        rewards = [float(t.reward if t.reward is not None else 0.0) for t in group]
        passed = sum(1 for t, r in zip(group, rewards) if not t.failed and r >= pass_threshold)
        errors = sum(1 for t in group if t.failed)
        latencies = sorted(float(t.metrics.get("latency_ms", 0.0)) for t in group)
        in_toks = sum(int(t.metrics.get("input_tokens", 0.0)) for t in group)
        out_toks = sum(int(t.metrics.get("output_tokens", 0.0)) for t in group)
        metric_buckets: dict[str, list[float]] = {}
        for t in group:
            for k, v in t.scores.items():
                metric_buckets.setdefault(k, []).append(float(v))
        metric_avgs = {k: sum(vals) / len(vals) for k, vals in metric_buckets.items() if vals}
        costs = [float(t.metrics["cost_usd"]) for t in group if isinstance(t.metrics.get("cost_usd"), (int, float))]
        total_cost = round(sum(costs), 8) if costs else None
        seen_errs: list[str] = []
        for t in group:
            err_msg = t.error or (t.metadata.get("error") if isinstance(t.metadata, Mapping) else None)
            if t.failed and isinstance(err_msg, str) and err_msg and err_msg not in seen_errs:
                seen_errs.append(err_msg)
                if len(seen_errs) >= 3:
                    break
        summaries[model_label] = ModelEvalSummary(
            model=model_label,
            total=total,
            passed=passed,
            errors=errors,
            pass_rate=(passed / total) if total else 0.0,
            mean_reward=(sum(rewards) / total) if total else 0.0,
            metric_averages=metric_avgs,
            p50_latency_ms=_percentile(latencies, 0.50),
            p95_latency_ms=_percentile(latencies, 0.95),
            total_input_tokens=in_toks,
            total_output_tokens=out_toks,
            total_cost_usd=total_cost,
            error_samples=tuple(seen_errs),
        )

    report = ByoEvalReport(models=summaries, trajectories=trajectories, pass_threshold=pass_threshold)
    if upload_dataset is not None:
        if client is None:
            from .client import Grad as _Grad

            client = _Grad()
        client.datasets.push(upload_dataset, [trajectory_to_record(t) for t in trajectories])
    return report


def to_sft_records(
    trajectories: Sequence[Trajectory],
    *,
    min_reward: float = 0.8,
) -> list[Trajectory]:
    """Filter successful trajectories with ``reward >= min_reward`` for :class:`SFTRecipe`."""
    out: list[Trajectory] = []
    for traj in trajectories:
        if traj.failed or not traj.messages:
            continue
        reward = float(traj.reward if traj.reward is not None else traj.scores.get("reward", 0.0))
        if reward >= min_reward:
            out.append(copy.deepcopy(traj))
    return out


def _group_key_of(traj: Trajectory) -> str:
    if traj.task_id:
        return str(traj.task_id)
    if traj.group_id:
        return str(traj.group_id)
    if isinstance(traj.metadata.get("task_id"), str) and traj.metadata["task_id"]:
        return str(traj.metadata["task_id"])
    return traj.prompt or traj.session_id or "default"


def _trajectory_reward(traj: Trajectory) -> float:
    if traj.reward is not None:
        return float(traj.reward)
    if "reward" in traj.scores:
        return float(traj.scores["reward"])
    return 0.0


def to_dpo_pairs(
    trajectories: Sequence[Trajectory],
    *,
    min_margin: float = 0.2,
) -> list[PreferencePair]:
    """Pair highest-reward vs lowest-reward attempts per ``task_id`` for :class:`DPORecipe`."""
    by_task: dict[str, list[Trajectory]] = {}
    for traj in trajectories:
        if traj.failed or not traj.messages:
            continue
        by_task.setdefault(_group_key_of(traj), []).append(traj)

    pairs: list[PreferencePair] = []
    for task_key, group in by_task.items():
        if len(group) < 2:
            continue
        ranked = sorted(group, key=_trajectory_reward)
        worst = ranked[0]
        best = ranked[-1]
        margin = _trajectory_reward(best) - _trajectory_reward(worst)
        if margin < min_margin:
            continue
        prompt_msgs = best.input.messages or worst.input.messages
        chosen_turns = best.output.turns
        rejected_turns = worst.output.turns
        if not chosen_turns or not rejected_turns:
            continue
        pairs.append(
            PreferencePair(
                prompt=copy.deepcopy(prompt_msgs) if prompt_msgs else best.prompt,
                chosen=copy.deepcopy(chosen_turns),
                rejected=copy.deepcopy(rejected_turns),
                group_id=task_key,
                metadata={
                    "task_id": task_key,
                    "chosen_reward": _trajectory_reward(best),
                    "rejected_reward": _trajectory_reward(worst),
                    "margin": round(margin, 6),
                },
            )
        )
    return pairs


def to_grpo_groups(trajectories: Sequence[Trajectory]) -> dict[str, list[Trajectory]]:
    """Group trajectories by ``task_id`` and attach group-normalized GRPO advantages."""
    grouped: dict[str, list[Trajectory]] = {}
    for traj in trajectories:
        if traj.failed:
            continue
        grouped.setdefault(_group_key_of(traj), []).append(copy.deepcopy(traj))

    for group in grouped.values():
        rewards = [_trajectory_reward(t) for t in group]
        mean = sum(rewards) / len(rewards) if rewards else 0.0
        var = sum((r - mean) ** 2 for r in rewards) / len(rewards) if rewards else 0.0
        std = math.sqrt(var)
        for traj, r in zip(group, rewards):
            adv = (r - mean) / std if std > 1e-8 else 0.0
            traj.metrics["advantage"] = adv
            traj.metadata["advantage"] = adv
    return grouped
