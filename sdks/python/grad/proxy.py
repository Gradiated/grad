"""OpenAI + Anthropic-compatible local HTTP proxy backed by a live :class:`grad.Snapshot`.

Point any external agent harness (Claude Code, Codex, OpenCode, OpenAI SDK, Anthropic SDK,
LangGraph) at ``proxy.openai_url`` or ``proxy.anthropic_url``. Every multi-turn session whose
messages extend its previous turn is automatically sent as a ``continue`` prompt to
``snapshot.sample(...)``, capturing exact token-aligned :class:`grad.Trajectory` objects
(with ``TokenSegment`` and ``sampling_logprobs``) ready for :func:`grad.with_advantages`
and ``losses.PPO``.

Uses only the Python standard library (``http.server.ThreadingHTTPServer``) bound to loopback
by default.
"""

from __future__ import annotations

import copy
import contextlib
import http.server
import ipaddress
import json
import math
import socket
import threading
import time
import urllib.parse
import uuid
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._errors import GradAPIError, GradError, TrainerOpError, WaitTimeoutError
from .media import extract_media
from .recipes import _thinking
from .records import TokenSegment, Trajectory
from .trainers import LONG_POLL_S, SAMPLE_DEADLINE_S, Sample, _values

if TYPE_CHECKING:
    from .trainers import Snapshot

__all__ = ["MAX_BODY_BYTES", "SnapshotProxy"]

MAX_BODY_BYTES = 16 * 1024 * 1024
"""Maximum accepted HTTP request body size (16 MiB)."""

_OP_ERROR_STATUS: dict[str, tuple[int, str]] = {
    "invalid_continuation": (422, "invalid_request_error"),
    "invalid_datum": (422, "invalid_request_error"),
    "datum_too_long": (422, "invalid_request_error"),
    "snapshot_released": (409, "conflict_error"),
    "snapshot_not_found": (404, "not_found_error"),
    "deadline_exceeded": (504, "timeout_error"),
    "sample_queue_full": (429, "rate_limit_error"),
    "budget_exceeded": (402, "billing_error"),
}


class _ProxyHTTPError(Exception):
    def __init__(self, status: int, message: str, *, error_type: str = "invalid_request_error", code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code or error_type


def _map_grad_error(exc: GradError) -> _ProxyHTTPError:
    if isinstance(exc, WaitTimeoutError):
        return _ProxyHTTPError(504, str(exc), error_type="timeout_error", code=exc.code or "timeout")
    if isinstance(exc, TrainerOpError):
        status, etype = _OP_ERROR_STATUS.get(exc.code or "", (502, "api_error"))
        return _ProxyHTTPError(status, str(exc), error_type=etype, code=exc.code or "trainer_op_error")
    if isinstance(exc, GradAPIError):
        status = exc.status if exc.status is not None and 400 <= exc.status < 600 else 502
        etype = "invalid_request_error" if 400 <= status < 500 else "api_error"
        return _ProxyHTTPError(status, str(exc), error_type=etype, code=exc.code or "api_error")
    return _ProxyHTTPError(502, str(exc), error_type="api_error", code=exc.code or "grad_error")


# ----------------------------------------------------------------- translation helpers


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
        "function": {
            "name": str(fn.get("name") or ""),
            "arguments": args,
        },
    }


def _has_media_parts(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(item, Mapping) and item.get("type") in ("image_url", "input_audio")
        for item in content
    )


def _normalize_openai_message(raw: Mapping[str, Any]) -> dict[str, Any]:
    role = raw.get("role")
    if not isinstance(role, str) or not role:
        raise _ProxyHTTPError(400, "Each message must include a non-empty string 'role'.")
    raw_content = raw.get("content")
    content: Any = copy.deepcopy(raw_content) if _has_media_parts(raw_content) else _extract_text(raw_content)
    msg: dict[str, Any] = {"role": role, "content": content}
    if raw.get("name") is not None:
        msg["name"] = str(raw["name"])
    if raw.get("tool_call_id") is not None:
        msg["tool_call_id"] = str(raw["tool_call_id"])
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


def _canonical_tool_calls(calls: Any) -> list[dict[str, Any]]:
    if not isinstance(calls, list):
        return []
    out: list[dict[str, Any]] = []
    for raw in calls:
        if not isinstance(raw, Mapping):
            continue
        raw_fn = raw.get("function")
        fn: Mapping[str, Any] = raw_fn if isinstance(raw_fn, Mapping) else {}
        args = fn.get("arguments", "{}")
        parsed_args: Any = args
        if isinstance(args, str):
            stripped = args.strip()
            if not stripped:
                parsed_args = {}
            else:
                try:
                    parsed_args = json.loads(stripped)
                except ValueError:
                    parsed_args = args
        out.append(
            {
                "id": str(raw.get("id") or ""),
                "name": str(fn.get("name") or ""),
                "arguments": parsed_args,
            }
        )
    return out


def _canonical_message(msg: Mapping[str, Any]) -> dict[str, Any]:
    raw_content = msg.get("content")
    return {
        "role": str(msg.get("role") or ""),
        "content": copy.deepcopy(raw_content) if _has_media_parts(raw_content) else _extract_text(raw_content),
        "name": msg.get("name"),
        "tool_call_id": msg.get("tool_call_id"),
        "tool_calls": _canonical_tool_calls(msg.get("tool_calls")),
        "reasoning_content": str(msg.get("reasoning_content") or ""),
    }


def _tool_args_match(prev_args: Any, incoming_args: Any) -> bool:
    if prev_args == incoming_args:
        return True
    # _parse_tool_input wraps malformed JSON strings as {"_raw": s} and non-object JSON as {"_value": v}
    # for Anthropic tool_use blocks; treat those echoed wrappers as equivalent so continue stays aligned.
    if isinstance(prev_args, str) and incoming_args == {"_raw": prev_args}:
        return True
    if not isinstance(prev_args, Mapping) and incoming_args == {"_value": prev_args}:
        return True
    return False


def _tool_calls_match(prev_calls: Sequence[Mapping[str, Any]], incoming_calls: Sequence[Mapping[str, Any]]) -> bool:
    if len(prev_calls) != len(incoming_calls):
        return False
    for p, i in zip(prev_calls, incoming_calls):
        if p["id"] != i["id"] or p["name"] != i["name"]:
            return False
        if not _tool_args_match(p["arguments"], i["arguments"]):
            return False
    return True


def _messages_extend(prev: Sequence[Mapping[str, Any]], incoming: Sequence[Mapping[str, Any]]) -> bool:
    """True when ``incoming`` is a strict extension of ``prev`` (matching prefix)."""
    if not prev or len(incoming) <= len(prev):
        return False
    for p_raw, i_raw in zip(prev, incoming):
        p = _canonical_message(p_raw)
        i = _canonical_message(i_raw)
        for key in ("role", "content", "name", "tool_call_id"):
            if p[key] != i[key]:
                return False
        if not _tool_calls_match(p["tool_calls"], i["tool_calls"]):
            return False
        # Clients often omit reasoning_content/thinking when echoing prior assistant turns;
        # treat an omitted reasoning_content on incoming as compatible, but reject edits.
        if i["reasoning_content"] and p["reasoning_content"] != i["reasoning_content"]:
            return False
    return True


def _anthropic_system_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for block in system:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") in (None, "text") and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    raise _ProxyHTTPError(400, "'system' must be a string or a list of text blocks.")


def _anthropic_to_openai_messages(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    sys_text = _anthropic_system_text(body.get("system"))
    if sys_text:
        messages.append({"role": "system", "content": sys_text})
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
            before_len = len(messages)
            text_buf: list[str] = []

            def flush_text() -> None:
                if text_buf:
                    messages.append({"role": "user", "content": "".join(text_buf)})
                    text_buf.clear()

            for block in content:
                if isinstance(block, str):
                    text_buf.append(block)
                    continue
                if not isinstance(block, Mapping):
                    raise _ProxyHTTPError(400, "Each content block must be an object.")
                btype = block.get("type")
                if btype == "tool_result":
                    flush_text()
                    tool_use_id = block.get("tool_use_id")
                    if not isinstance(tool_use_id, str) or not tool_use_id:
                        raise _ProxyHTTPError(400, "'tool_result' block requires a non-empty 'tool_use_id'.")
                    res_text = _extract_text(block.get("content"))
                    messages.append({"role": "tool", "tool_call_id": tool_use_id, "content": res_text})
                elif btype == "text":
                    text_buf.append(str(block.get("text") or ""))
                else:
                    # Keep unknown text-bearing blocks non-fatal if they have text
                    if isinstance(block.get("text"), str):
                        text_buf.append(block["text"])
            flush_text()
            if len(messages) == before_len:
                messages.append({"role": "user", "content": ""})
        else:
            thinking_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                    continue
                if not isinstance(block, Mapping):
                    raise _ProxyHTTPError(400, "Each content block must be an object.")
                btype = block.get("type")
                if btype == "thinking":
                    thinking_parts.append(str(block.get("thinking") or ""))
                elif btype == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif btype == "tool_use":
                    name = block.get("name")
                    if not isinstance(name, str) or not name:
                        raise _ProxyHTTPError(400, "'tool_use' block requires a non-empty 'name'.")
                    raw_input = block.get("input")
                    args_obj: Any = dict(raw_input) if isinstance(raw_input, Mapping) else {}
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args_obj, sort_keys=True),
                            },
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
                "function": {
                    "name": name,
                    "description": str(item.get("description") or ""),
                    "parameters": params,
                },
            }
        )
    return out


def _anthropic_thinking_mode(raw: Any, default: str | None) -> str | None:
    if raw is None:
        return default
    if isinstance(raw, Mapping):
        kind = raw.get("type")
        if kind == "enabled":
            return "on"
        if kind == "disabled":
            return "off"
        if kind == "adaptive":
            return "auto"
        raise _ProxyHTTPError(400, f"Unsupported thinking.type {kind!r}; expected 'enabled', 'disabled', or 'adaptive'.")
    try:
        mode = _thinking(raw)
        return str(mode) if mode is not None else None
    except ValueError as exc:
        raise _ProxyHTTPError(400, str(exc)) from None


def _sample_message(sample: Sample) -> dict[str, Any]:
    if not sample.parsed:
        return {"role": "assistant", "content": sample.text}
    raw = sample.message if isinstance(sample.message, Mapping) else {"role": "assistant", "content": sample.text}
    msg: dict[str, Any] = {"role": "assistant", "content": _extract_text(raw.get("content"))}
    reasoning = raw.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        msg["reasoning_content"] = reasoning
    raw_calls = raw.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        msg["tool_calls"] = [_normalize_tool_call(tc) for tc in raw_calls if isinstance(tc, Mapping)]
    return msg


def _openai_finish_reason(sample: Sample, msg: Mapping[str, Any]) -> str:
    reason = str(sample.finish_reason or "stop")
    if reason in ("length", "context_full"):
        return "length"
    if msg.get("tool_calls"):
        return "tool_calls"
    return "stop"


def _parse_tool_input(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, Mapping):
                return dict(decoded)
            return {"_value": decoded}
        except ValueError:
            return {"_raw": raw_args}
    return {}


def _anthropic_blocks_and_stop(
    sample: Sample,
    msg: Mapping[str, Any],
    stop_sequences: Sequence[str] | None,
) -> tuple[list[dict[str, Any]], str, str | None]:
    blocks: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    text = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []
    if text or (not blocks and not tool_calls):
        blocks.append({"type": "text", "text": text})
    for tc in tool_calls:
        fn = tc.get("function") or {}
        blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name") or ""),
                "input": _parse_tool_input(fn.get("arguments")),
            }
        )
    reason = str(sample.finish_reason or "stop")
    if reason in ("length", "context_full"):
        return blocks, "max_tokens", None
    if tool_calls:
        return blocks, "tool_use", None
    if stop_sequences:
        for seq in stop_sequences:
            if seq and (sample.text.endswith(seq) or text.endswith(seq)):
                return blocks, "stop_sequence", seq
    return blocks, "end_turn", None


def _parse_float(value: Any, name: str, default: float, *, low: float | None = None, high: float | None = None) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise _ProxyHTTPError(400, f"'{name}' must be a finite number.")
    out = float(value)
    if low is not None and out < low:
        raise _ProxyHTTPError(400, f"'{name}' must be >= {low}.")
    if high is not None and out > high:
        raise _ProxyHTTPError(400, f"'{name}' must be <= {high}.")
    return out


def _parse_int(value: Any, name: str, default: int | None, *, low: int | None = None, high: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise _ProxyHTTPError(400, f"'{name}' must be an integer.")
    if low is not None and value < low:
        raise _ProxyHTTPError(400, f"'{name}' must be >= {low}.")
    if high is not None and value > high:
        raise _ProxyHTTPError(400, f"'{name}' must be <= {high}.")
    return value


def _parse_bool(value: Any, name: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise _ProxyHTTPError(400, f"'{name}' must be a boolean.")
    return value


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().strip("[]").lower()
    if cleaned == "localhost":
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


def _parse_stop(value: Any, name: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return list(value)
    raise _ProxyHTTPError(400, f"'{name}' must be a string or list of strings.")


def _copy_segment(seg: TokenSegment) -> TokenSegment:
    return TokenSegment(
        tokens=list(seg.tokens),
        weights=list(seg.weights),
        sampling_logprobs=list(seg.sampling_logprobs),
        turn_ids=list(seg.turn_ids),
        media=list(seg.media),
    )


def _copy_trajectory(traj: Trajectory) -> Trajectory:
    return Trajectory(
        messages=copy.deepcopy(traj.messages),
        session_id=traj.session_id,
        group_id=traj.group_id,
        tools=copy.deepcopy(traj.tools),
        scores=dict(traj.scores),
        metrics=dict(traj.metrics),
        metadata=copy.deepcopy(traj.metadata),
        expected_output=copy.deepcopy(traj.expected_output),
        role=traj.role,
        id=traj.id,
        source=traj.source,
        timestamp=traj.timestamp,
        segments=[_copy_segment(s) for s in traj.segments],
        reward=traj.reward,
        finish_reason=traj.finish_reason,
        error=traj.error,
        policy=dict(traj.policy),
        sampling=dict(traj.sampling),
        usage=dict(traj.usage),
        turns=traj.turns,
        task_id=traj.task_id,
        task_index=traj.task_index,
        sample_index=traj.sample_index,
        rollout_id=traj.rollout_id,
    )


# ----------------------------------------------------------------------- session state


@dataclass
class _BranchHead:
    traj: Trajectory
    current_segment: TokenSegment
    last_messages: list[dict[str, Any]]
    last_tools: list[dict[str, Any]] | None
    continuable: bool = True


@dataclass
class _SessionState:
    session_id: str
    turn_lock: threading.Lock = field(default_factory=threading.Lock)
    data_lock: threading.Lock = field(default_factory=threading.Lock)
    trajectories: list[Trajectory] = field(default_factory=list)
    heads: list[_BranchHead] = field(default_factory=list)


class _ProxyServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, server_address: tuple[str, int], proxy: SnapshotProxy) -> None:
        self.proxy = proxy
        if _is_ipv6_host(server_address[0]):
            self.address_family = socket.AF_INET6
        super().__init__(server_address, _ProxyRequestHandler)


class _ProxyRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _ProxyServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _clean_path(self) -> str:
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        return path or "/"

    def _is_anthropic_route(self, path: str) -> bool:
        return path == "/v1/messages"

    def _session_id(self) -> str:
        for header in ("X-Grad-Session", "X-Session-Id"):
            val = self.headers.get(header)
            if val and val.strip():
                return val.strip()
        return "default"

    def _read_exact(self, length: int) -> bytes:
        buf = bytearray()
        while len(buf) < length:
            chunk = self.rfile.read(length - len(buf))
            if not chunk:
                raise _ProxyHTTPError(400, "Unexpected end of request body.")
            buf.extend(chunk)
        return bytes(buf)

    def _read_chunked_body(self, limit: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            line = self.rfile.readline(65536)
            if not line or not line.endswith(b"\n"):
                raise _ProxyHTTPError(400, "Malformed chunked request body.")
            size_part = line.split(b";", 1)[0].strip()
            if not size_part or any(c not in b"0123456789abcdefABCDEF" for c in size_part):
                raise _ProxyHTTPError(400, "Invalid chunk size in Transfer-Encoding: chunked body.")
            chunk_size = int(size_part, 16)
            if chunk_size == 0:
                while True:
                    trailer = self.rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                return b"".join(chunks)
            total += chunk_size
            if total > limit:
                raise _ProxyHTTPError(413, f"Request body exceeds {limit} bytes.", error_type="request_too_large")
            chunks.append(self._read_exact(chunk_size))
            crlf = self.rfile.read(2)
            if crlf != b"\r\n":
                raise _ProxyHTTPError(400, "Malformed chunk terminator in Transfer-Encoding: chunked body.")

    def _read_json_body(self) -> dict[str, Any]:
        limit = self.server.proxy._max_body_bytes
        raw_te = self.headers.get_all("Transfer-Encoding")
        if raw_te:
            codings = [part.strip().lower() for hdr in raw_te for part in hdr.split(",") if part.strip()]
            if codings != ["chunked"]:
                raise _ProxyHTTPError(
                    501,
                    f"Unsupported Transfer-Encoding: {', '.join(codings) or '(empty)'}.",
                    error_type="not_implemented_error",
                )
            raw = self._read_chunked_body(limit)
        else:
            raw_lens = self.headers.get_all("Content-Length")
            if not raw_lens:
                raise _ProxyHTTPError(
                    411,
                    "Content-Length or Transfer-Encoding: chunked header is required.",
                    error_type="length_required",
                )
            parsed_lens: set[int] = set()
            for item in raw_lens:
                for piece in item.split(","):
                    try:
                        val = int(piece.strip())
                    except ValueError:
                        raise _ProxyHTTPError(400, "Invalid Content-Length header.") from None
                    if val < 0:
                        raise _ProxyHTTPError(400, "Invalid Content-Length header.")
                    parsed_lens.add(val)
            if len(parsed_lens) != 1:
                raise _ProxyHTTPError(400, "Conflicting Content-Length headers.")
            length = next(iter(parsed_lens))
            if length > limit:
                raise _ProxyHTTPError(413, f"Request body exceeds {limit} bytes.", error_type="request_too_large")
            raw = self._read_exact(length) if length else b""
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise _ProxyHTTPError(400, f"Request body must be valid JSON: {exc}") from None
        if not isinstance(parsed, dict):
            raise _ProxyHTTPError(400, "Request body must be a JSON object.")
        return parsed

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, err: _ProxyHTTPError, *, anthropic: bool) -> None:
        if anthropic:
            payload: dict[str, Any] = {
                "type": "error",
                "error": {"type": err.error_type, "message": err.message},
            }
        else:
            payload = {
                "error": {
                    "message": err.message,
                    "type": err.error_type,
                    "code": err.code,
                }
            }
        self._send_json(err.status, payload)

    def _start_sse(self) -> None:
        self._sse_started = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, data: str, *, event: str | None = None) -> None:
        if event is not None:
            self.wfile.write(f"event: {event}\n".encode("utf-8"))
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        path = self._clean_path()
        try:
            if path == "/v1/models":
                self._send_json(200, self.server.proxy._models_payload())
                return
            self._send_error(_ProxyHTTPError(404, f"Unknown endpoint GET {path}", error_type="not_found_error"), anthropic=False)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:  # noqa: N802
        self._sse_started = False
        path = self._clean_path()
        is_anthropic = self._is_anthropic_route(path)
        if path not in ("/v1/chat/completions", "/v1/messages"):
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self._send_error(_ProxyHTTPError(404, f"Unknown endpoint POST {path}", error_type="not_found_error"), anthropic=is_anthropic)
            return
        try:
            body = self._read_json_body()
            session_id = self._session_id()
            if is_anthropic:
                self._handle_anthropic_messages(session_id, body)
            else:
                self._handle_openai_chat(session_id, body)
        except (BrokenPipeError, ConnectionResetError):
            return
        except _ProxyHTTPError as err:
            if not self._sse_started:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self._send_error(err, anthropic=is_anthropic)
        except GradError as exc:
            if not self._sse_started:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self._send_error(_map_grad_error(exc), anthropic=is_anthropic)
        except Exception as exc:
            if not self._sse_started:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self._send_error(
                        _ProxyHTTPError(500, f"{type(exc).__name__}: {exc}", error_type="internal_error"),
                        anthropic=is_anthropic,
                    )

    def _handle_openai_chat(self, session_id: str, body: Mapping[str, Any]) -> None:
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise _ProxyHTTPError(400, "'messages' must be a non-empty list.")
        messages = [_normalize_openai_message(m) for m in raw_messages if isinstance(m, Mapping)]
        if len(messages) != len(raw_messages):
            raise _ProxyHTTPError(400, "Each entry in 'messages' must be an object.")
        tools = _normalize_openai_tools(body.get("tools"))
        max_tokens_raw = body.get("max_completion_tokens")
        if max_tokens_raw is None:
            max_tokens_raw = body.get("max_tokens")
        max_tokens = _parse_int(max_tokens_raw, "max_tokens", self.server.proxy._default_max_tokens, low=1)
        assert max_tokens is not None
        temperature = _parse_float(body.get("temperature"), "temperature", 1.0, low=0.0, high=2.0)
        top_p = _parse_float(body.get("top_p"), "top_p", 1.0, low=0.0, high=1.0)
        top_k = _parse_int(body.get("top_k"), "top_k", None, low=1, high=1000)
        n = _parse_int(body.get("n"), "n", 1, low=1)
        assert n is not None
        seed = _parse_int(body.get("seed"), "seed", None)
        stop = _parse_stop(body.get("stop"), "stop")
        stream = _parse_bool(body.get("stream"), "stream", False)
        thinking_raw = body.get("thinking")
        if thinking_raw is None:
            thinking_mode = self.server.proxy._thinking
        else:
            try:
                tm = _thinking(thinking_raw)
                thinking_mode = str(tm) if tm is not None else None
            except ValueError as exc:
                raise _ProxyHTTPError(400, str(exc)) from None
        preserve_thinking = _parse_bool(body.get("preserve_thinking"), "preserve_thinking", self.server.proxy._preserve_thinking)

        prompt_tokens, samples = self.server.proxy._sample_turn(
            session_id=session_id,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            num_samples=n,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
            seed=seed,
            thinking=thinking_mode,
            preserve_thinking=preserve_thinking,
        )
        model_id = str(body.get("model") or self.server.proxy._default_model_id())
        comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        prompt_tok_count = len(prompt_tokens)
        comp_tok_count = sum(len(_values(s.tokens)) for s in samples)
        usage = {
            "prompt_tokens": prompt_tok_count,
            "completion_tokens": comp_tok_count,
            "total_tokens": prompt_tok_count + comp_tok_count,
        }

        if not stream:
            choices = []
            for idx, smp in enumerate(samples):
                msg = _sample_message(smp)
                choices.append(
                    {
                        "index": idx,
                        "message": msg,
                        "finish_reason": _openai_finish_reason(smp, msg),
                    }
                )
            self._send_json(
                200,
                {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": choices,
                    "usage": usage,
                },
            )
            return

        self._start_sse()
        for idx, smp in enumerate(samples):
            msg = _sample_message(smp)
            finish_reason = _openai_finish_reason(smp, msg)
            base_chunk: dict[str, Any] = {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
            }
            self._write_sse(json.dumps({**base_chunk, "choices": [{"index": idx, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}))
            if msg.get("reasoning_content"):
                self._write_sse(
                    json.dumps(
                        {
                            **base_chunk,
                            "choices": [{"index": idx, "delta": {"reasoning_content": msg["reasoning_content"]}, "finish_reason": None}],
                        }
                    )
                )
            if msg.get("content"):
                self._write_sse(
                    json.dumps(
                        {
                            **base_chunk,
                            "choices": [{"index": idx, "delta": {"content": msg["content"]}, "finish_reason": None}],
                        }
                    )
                )
            for tc_idx, tc in enumerate(msg.get("tool_calls") or []):
                delta_tc = {
                    "index": tc_idx,
                    "id": tc["id"],
                    "type": tc.get("type", "function"),
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                }
                self._write_sse(
                    json.dumps(
                        {
                            **base_chunk,
                            "choices": [{"index": idx, "delta": {"tool_calls": [delta_tc]}, "finish_reason": None}],
                        }
                    )
                )
            final_chunk: dict[str, Any] = {
                **base_chunk,
                "choices": [{"index": idx, "delta": {}, "finish_reason": finish_reason}],
            }
            if idx == len(samples) - 1:
                final_chunk["usage"] = usage
            self._write_sse(json.dumps(final_chunk))
        self._write_sse("[DONE]")

    def _handle_anthropic_messages(self, session_id: str, body: Mapping[str, Any]) -> None:
        messages = _anthropic_to_openai_messages(body)
        tools = _anthropic_to_openai_tools(body.get("tools"))
        max_tokens = _parse_int(body.get("max_tokens"), "max_tokens", self.server.proxy._default_max_tokens, low=1)
        assert max_tokens is not None
        temperature = _parse_float(body.get("temperature"), "temperature", 1.0, low=0.0, high=2.0)
        top_p = _parse_float(body.get("top_p"), "top_p", 1.0, low=0.0, high=1.0)
        top_k = _parse_int(body.get("top_k"), "top_k", None, low=1, high=1000)
        stop_sequences = _parse_stop(body.get("stop_sequences"), "stop_sequences")
        thinking_mode = _anthropic_thinking_mode(body.get("thinking"), self.server.proxy._thinking)
        stream = _parse_bool(body.get("stream"), "stream", False)

        prompt_tokens, samples = self.server.proxy._sample_turn(
            session_id=session_id,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            num_samples=1,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop_sequences,
            seed=None,
            thinking=thinking_mode,
            preserve_thinking=self.server.proxy._preserve_thinking,
        )
        smp = samples[0]
        msg = _sample_message(smp)
        blocks, stop_reason, stop_sequence = _anthropic_blocks_and_stop(smp, msg, stop_sequences)
        model_id = str(body.get("model") or self.server.proxy._default_model_id())
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        input_tokens = len(prompt_tokens)
        output_tokens = len(_values(smp.tokens))

        if not stream:
            self._send_json(
                200,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    },
                },
            )
            return

        self._start_sse()
        self._write_sse(
            json.dumps(
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                    },
                }
            ),
            event="message_start",
        )
        for idx, block in enumerate(blocks):
            btype = block["type"]
            if btype == "thinking":
                self._write_sse(
                    json.dumps({"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}}),
                    event="content_block_start",
                )
                self._write_sse(
                    json.dumps({"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": block["thinking"]}}),
                    event="content_block_delta",
                )
            elif btype == "text":
                self._write_sse(
                    json.dumps({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}),
                    event="content_block_start",
                )
                self._write_sse(
                    json.dumps({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": block["text"]}}),
                    event="content_block_delta",
                )
            elif btype == "tool_use":
                self._write_sse(
                    json.dumps(
                        {
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
                        }
                    ),
                    event="content_block_start",
                )
                self._write_sse(
                    json.dumps(
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"], sort_keys=True)},
                        }
                    ),
                    event="content_block_delta",
                )
            self._write_sse(json.dumps({"type": "content_block_stop", "index": idx}), event="content_block_stop")
        self._write_sse(
            json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                    "usage": {"output_tokens": output_tokens},
                }
            ),
            event="message_delta",
        )
        self._write_sse(json.dumps({"type": "message_stop"}), event="message_stop")


# ------------------------------------------------------------------------ public proxy


class SnapshotProxy:
    """Local OpenAI + Anthropic HTTP proxy backed by a live :class:`grad.Snapshot`.

    Use via ``with snap.proxy() as proxy:`` (or ``with trainer.proxy() as proxy:``).
    Point external agent harnesses at ``proxy.openai_url`` (``OPENAI_BASE_URL``) or
    ``proxy.anthropic_url`` (``ANTHROPIC_BASE_URL``), then collect token-aligned RL
    trajectories via ``proxy.trajectories()``.
    """

    def __init__(
        self,
        snapshot: Snapshot,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        default_max_tokens: int = 1024,
        max_body_bytes: int = MAX_BODY_BYTES,
        own_snapshot: bool = False,
    ) -> None:
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise ValueError(f"port must be an integer in 0..65535, got {port!r}.")
        if isinstance(default_max_tokens, bool) or not isinstance(default_max_tokens, int) or default_max_tokens < 1:
            raise ValueError(f"default_max_tokens must be a positive integer, got {default_max_tokens!r}.")
        if isinstance(max_body_bytes, bool) or not isinstance(max_body_bytes, int) or max_body_bytes < 1:
            raise ValueError(f"max_body_bytes must be a positive integer, got {max_body_bytes!r}.")
        if not isinstance(preserve_thinking, bool):
            raise ValueError(f"preserve_thinking must be a bool, got {preserve_thinking!r}.")
        thinking_mode = _thinking(thinking) if thinking is not None else None
        self.snapshot = snapshot
        self._snapshot = snapshot
        self._host = host
        self._thinking: str | None = str(thinking_mode) if thinking_mode is not None else None
        self._preserve_thinking = preserve_thinking
        self._default_max_tokens = default_max_tokens
        self._max_body_bytes = max_body_bytes
        self._own_snapshot = own_snapshot
        self._created_at = int(time.time())
        self._sessions_lock = threading.Lock()
        self._sessions: dict[str, _SessionState] = {}
        self._closed = False
        self._close_lock = threading.Lock()
        if not _is_loopback_host(host):
            warnings.warn(
                f"SnapshotProxy is bound to non-loopback host {host!r} without authentication; "
                "any reachable client can sample from your snapshot and spend trainer budget.",
                UserWarning,
                stacklevel=2,
            )
        self._server = _ProxyServer((host, port), self)
        bound_host, bound_port = self._server.server_address[:2]
        self._bound_host = str(bound_host)
        self._port = int(bound_port)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"grad-proxy-{snapshot.trainer.id}-{snapshot.seq}",
            daemon=True,
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        """Proxy base URL (e.g. ``http://127.0.0.1:54321``)."""
        if self._bound_host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        elif self._bound_host == "::":
            host = "::1"
        else:
            host = self._bound_host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self._port}"

    @property
    def openai_url(self) -> str:
        """OpenAI-compatible base URL (pass as ``OPENAI_BASE_URL``)."""
        return f"{self.base_url}/v1"

    @property
    def anthropic_url(self) -> str:
        """Anthropic-compatible base URL (pass as ``ANTHROPIC_BASE_URL``; SDK appends ``/v1/messages``)."""
        return self.base_url

    def __repr__(self) -> str:
        return f"SnapshotProxy({self._snapshot.label}, base_url={self.base_url!r})"

    def __enter__(self) -> SnapshotProxy:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop the HTTP server and release the snapshot if this proxy created it (idempotent)."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)
        if self._own_snapshot:
            with contextlib.suppress(GradError):
                self._snapshot.release()

    def _default_model_id(self) -> str:
        model = getattr(self._snapshot.trainer, "model", "") or ""
        return model if model else f"snapshot:{self._snapshot.seq}"

    def _models_payload(self) -> dict[str, Any]:
        ids: list[str] = []
        trainer_model = getattr(self._snapshot.trainer, "model", "") or ""
        if trainer_model:
            ids.append(trainer_model)
        snap_id = f"snapshot:{self._snapshot.seq}"
        if snap_id not in ids:
            ids.append(snap_id)
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "created": self._created_at, "owned_by": "grad"}
                for mid in ids
            ],
        }

    def _get_session(self, session_id: str) -> _SessionState:
        with self._sessions_lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = _SessionState(session_id=session_id)
                self._sessions[session_id] = state
            return state

    def _sample_turn(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        num_samples: int,
        temperature: float,
        top_p: float,
        top_k: int | None,
        stop: Sequence[str] | None,
        seed: int | None,
        thinking: str | None,
        preserve_thinking: bool,
    ) -> tuple[list[int], list[Sample]]:
        state = self._get_session(session_id)
        with state.turn_lock:
            matched: _BranchHead | None = None
            with state.data_lock:
                for head in state.heads:
                    if head.last_tools == tools and _messages_extend(head.last_messages, messages):
                        matched = head
                        break
            fresh_prompt: dict[str, Any] = {"messages": messages}
            if tools:
                fresh_prompt["tools"] = tools
            if thinking is not None:
                fresh_prompt["thinking"] = thinking

            sample_kwargs: dict[str, Any] = {
                "max_tokens": max_tokens,
                "num_samples": num_samples,
                "temperature": temperature,
                "top_p": top_p,
                "stop": stop,
                "seed": seed,
            }
            if top_k is not None:
                sample_kwargs["top_k"] = top_k

            force_reset = False
            if matched is not None and matched.continuable:
                cont: dict[str, Any] = {
                    "tokens": list(matched.current_segment.tokens),
                    "messages": messages,
                    "preserve_thinking": preserve_thinking,
                }
                if tools:
                    cont["tools"] = tools
                if thinking is not None:
                    cont["thinking"] = thinking
                try:
                    fut = self._snapshot.sample({"continue": cont}, **sample_kwargs)
                    out = fut.result(timeout=SAMPLE_DEADLINE_S + LONG_POLL_S)
                except TrainerOpError as exc:
                    if exc.code != "invalid_continuation":
                        raise
                    force_reset = True
                    fut = self._snapshot.sample(fresh_prompt, **sample_kwargs)
                    out = fut.result(timeout=SAMPLE_DEADLINE_S + LONG_POLL_S)
            else:
                if matched is not None:
                    force_reset = True
                fut = self._snapshot.sample(fresh_prompt, **sample_kwargs)
                out = fut.result(timeout=SAMPLE_DEADLINE_S + LONG_POLL_S)
            if not out.results or not out.results[0].samples:
                raise GradError("Snapshot sample returned no results.", code="invalid_result")
            res = out.results[0]
            prompt_tokens = [int(t) for t in _values(res.prompt_tokens)]
            samples = list(res.samples)
            op_usage = (fut.op or {}).get("usage") or {}
            per_sample_cost = float(op_usage.get("cost_usd") or 0.0) / max(1, len(samples))

            did_reset = bool(res.reset) or force_reset
            if matched is not None and not did_reset:
                n_prev = len(matched.current_segment.tokens)
                if prompt_tokens[:n_prev] != matched.current_segment.tokens:
                    raise GradError(
                        f"The policy's prompt_tokens for turn {matched.traj.turns} do not extend the trajectory's tokens (and it did not say reset)."
                    )

            sampling_info: dict[str, Any] = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
            if top_k is not None:
                sampling_info["top_k"] = top_k
            policy_info = self._snapshot.info()

            with state.data_lock:
                base_traj = _copy_trajectory(matched.traj) if (matched is not None and len(samples) > 1) else None
                new_heads: list[_BranchHead] = []
                for idx, smp in enumerate(samples):
                    sampled_tokens = [int(t) for t in _values(smp.tokens)]
                    sampled_logprobs = [float(x) for x in _values(smp.logprobs)]
                    assistant_msg = _sample_message(smp)

                    if matched is not None and idx == 0:
                        traj = matched.traj
                        seg: TokenSegment | None = matched.current_segment
                    elif base_traj is not None:
                        traj = _copy_trajectory(base_traj)
                        traj.rollout_id = f"px_{uuid.uuid4().hex[:16]}"
                        seg = traj.segments[-1] if traj.segments else None
                        state.trajectories.append(traj)
                    else:
                        traj = Trajectory(
                            messages=copy.deepcopy(messages),
                            session_id=session_id,
                            tools=copy.deepcopy(tools),
                            policy=dict(policy_info),
                            sampling=dict(sampling_info),
                            usage={"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
                            rollout_id=f"px_{uuid.uuid4().hex[:16]}",
                        )
                        seg = None
                        state.trajectories.append(traj)

                    if not smp.parsed:
                        traj.metrics["parse_failures"] = traj.metrics.get("parse_failures", 0.0) + 1.0
                    traj.usage["prompt_tokens"] = int(traj.usage.get("prompt_tokens", 0)) + len(prompt_tokens)
                    traj.usage["completion_tokens"] = int(traj.usage.get("completion_tokens", 0)) + len(sampled_tokens)
                    traj.usage["cost_usd"] = float(traj.usage.get("cost_usd", 0.0)) + per_sample_cost

                    turn_idx = traj.turns
                    if seg is None or did_reset:
                        if seg is not None:
                            traj.metrics["resets"] = traj.metrics.get("resets", 0.0) + 1.0
                        seg = TokenSegment()
                        seg.add(prompt_tokens)
                        traj.segments.append(seg)
                    else:
                        seg.add(prompt_tokens[len(seg.tokens) :])
                    seg.add(sampled_tokens, turn_idx, sampled_logprobs)
                    seg_media = extract_media(messages)
                    if seg_media:
                        seg.media = seg_media

                    if top_p != 1.0 and float(traj.sampling.get("top_p", 1.0)) == 1.0:
                        traj.sampling["top_p"] = top_p
                    if top_k is not None:
                        traj.sampling.setdefault("top_k", top_k)
                    traj.messages = copy.deepcopy(messages) + [copy.deepcopy(assistant_msg)]
                    traj.turns = turn_idx + 1
                    raw_reason = str(smp.finish_reason or "stop")
                    traj.finish_reason = "done" if raw_reason == "stop" else raw_reason
                    traj.policy = dict(policy_info)
                    new_heads.append(
                        _BranchHead(
                            traj=traj,
                            current_segment=seg,
                            last_messages=copy.deepcopy(traj.messages),
                            last_tools=copy.deepcopy(tools),
                            continuable=(raw_reason == "stop" and bool(sampled_tokens)),
                        )
                    )
                state.heads = new_heads
            return prompt_tokens, samples

    def trajectories(self, session_id: str | None = None) -> list[Trajectory]:
        """Captured token-aligned :class:`grad.Trajectory` objects (copied so callers may attach rewards)."""
        with self._sessions_lock:
            if session_id is not None:
                s = self._sessions.get(session_id)
                states = [s] if s is not None else []
            else:
                states = list(self._sessions.values())
        out: list[Trajectory] = []
        for state in states:
            with state.data_lock:
                for traj in state.trajectories:
                    out.append(_copy_trajectory(traj))
        return out

    def reset_trajectories(self, session_id: str | None = None) -> None:
        """Clear captured trajectories (all sessions, or one ``session_id``)."""
        with self._sessions_lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)
