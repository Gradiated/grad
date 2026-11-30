"""Zero-dependency Model Context Protocol (MCP) client for :class:`grad.ToolsEnvironment`.

Speaks JSON-RPC 2.0 over two transports using only the Python standard library and ``httpx``:

* :meth:`MCP.stdio`: launches a local MCP server subprocess over newline-delimited stdin/stdout,
  drains stderr on a background thread without deadlocking, serialises concurrent tool calls,
  and guarantees clean subprocess shutdown on ``close()`` / ``with`` exit.
* :meth:`MCP.http`: connects to a Streamable HTTP MCP endpoint, handling ``Mcp-Session-Id``
  negotiation and both ``application/json`` and ``text/event-stream`` (SSE) responses.

Mount one or more servers directly in :class:`grad.ToolsEnvironment`::

    with MCP.stdio("python", ["my_mcp_server.py"], prefix="fs_") as server:
        env = ToolsEnvironment(mcp=server, rubric=rubric, max_turns=8)
        groups = env.rollout_groups(trainer, tasks, group_size=8)
"""

from __future__ import annotations

import collections
import contextlib
import json
import math
import os
import subprocess
import threading
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from ._errors import GradError
from ._version import __version__

__all__ = [
    "HttpMCPClient",
    "MAX_RESPONSE_BYTES",
    "MCP",
    "MCPClient",
    "MCPError",
    "MCPTool",
    "StdioMCPClient",
]

PROTOCOL_VERSION = "2024-11-05"
_CLOSE_WAIT_S = 2.0
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
"""Maximum bytes accepted in a single MCP HTTP response or stdio JSON-RPC line (16 MiB)."""
_MAX_STDERR_LINE_BYTES = 65536
_SENSITIVE_ENV_VARS = frozenset(
    {
        "GRADIATED_API_KEY",
        "GRAD_API_KEY",
        "GRAD_WORKER_TOKEN",
        "GRAD_SECRETS_KEY",
        "GRAD_PROXY_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
    }
)


class MCPError(GradError):
    """An MCP transport, protocol, timeout, or server error."""


def _validate_common(
    *,
    timeout_s: float,
    max_output_chars: int,
    prefix: str,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> tuple[float, int, str, int]:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}.")
    if isinstance(max_output_chars, bool) or not isinstance(max_output_chars, int) or max_output_chars < 1:
        raise ValueError(f"max_output_chars must be a positive integer, got {max_output_chars!r}.")
    if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or max_response_bytes < 1:
        raise ValueError(f"max_response_bytes must be a positive integer, got {max_response_bytes!r}.")
    if not isinstance(prefix, str):
        raise TypeError(f"prefix must be a str, got {type(prefix).__name__}.")
    return float(timeout_s), max_output_chars, prefix, max_response_bytes


def _format_mcp_result(result: Mapping[str, Any], *, max_output_chars: int) -> str:
    """Format an MCP ``tools/call`` result payload into a bounded string."""
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, Mapping):
                parts.append(str(item))
                continue
            kind = str(item.get("type") or "")
            if kind == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif kind == "resource" and isinstance(item.get("resource"), Mapping):
                res = item["resource"]
                if isinstance(res.get("text"), str):
                    parts.append(res["text"])
                else:
                    parts.append(json.dumps({"resource": dict(res)}, default=str))
            else:
                parts.append(json.dumps(dict(item), default=str))
    elif content is not None:
        parts.append(str(content))

    if not parts and "structuredContent" in result and result["structuredContent"] is not None:
        parts.append(json.dumps(result["structuredContent"], default=str))

    text = "\n".join(parts)
    if len(text) > max_output_chars:
        omitted = len(text) - max_output_chars
        text = f"{text[:max_output_chars]}\n... [truncated: {omitted} chars omitted]"

    if bool(result.get("isError")):
        return json.dumps({"error": text or "MCP tool returned an error."})
    return text


def _parse_sse_json_messages(payload: str) -> list[dict[str, Any]]:
    """Extract JSON objects from a ``text/event-stream`` payload."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def flush() -> None:
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise MCPError(f"Invalid JSON in MCP SSE stream: {exc}") from exc
        if isinstance(parsed, dict):
            messages.append(parsed)
        elif isinstance(parsed, list):
            messages.extend(item for item in parsed if isinstance(item, dict))

    for line in payload.splitlines():
        if line == "":
            flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[6:] if line.startswith("data: ") else line[5:])
    flush()
    return messages


@dataclass(frozen=True)
class MCPTool:
    """One tool discovered from an MCP server, callable as a Python function and directly usable
    in :class:`grad.ToolsEnvironment`."""

    name: str
    raw_name: str
    description: str
    input_schema: dict[str, Any]
    client: MCPClient

    @property
    def __name__(self) -> str:
        return self.name

    def to_openai_schema(self) -> dict[str, Any]:
        """OpenAI ``function`` tool definition preserving the MCP tool's JSON Schema."""
        params = dict(self.input_schema) if isinstance(self.input_schema, Mapping) else {"type": "object", "properties": {}}
        if "type" not in params:
            params["type"] = "object"
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }

    def __call__(self, **kwargs: Any) -> str:
        """Invoke this tool on its backing :class:`MCPClient`."""
        return self.client._call_raw_tool(self.raw_name, kwargs)


class MCPClient:
    """Base JSON-RPC 2.0 MCP client with tool filtering, prefixing, and output truncation."""

    def __init__(
        self,
        *,
        timeout_s: float = 30.0,
        allow: Sequence[str] | None = None,
        deny: Sequence[str] | None = None,
        prefix: str = "",
        max_output_chars: int = 16_000,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.timeout_s, self.max_output_chars, self.prefix, self.max_response_bytes = _validate_common(
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
            prefix=prefix,
            max_response_bytes=max_response_bytes,
        )
        self.allow: frozenset[str] | None = frozenset(allow) if allow is not None else None
        self.deny: frozenset[str] = frozenset(deny) if deny is not None else frozenset()
        self._init_lock = threading.RLock()
        self._id_lock = threading.Lock()
        self._next_id = 0
        self._initialized = False
        self._closed = False
        self.server_info: dict[str, Any] = {}
        self._known_raw_tools: set[str] = set()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(prefix={self.prefix!r}, closed={self._closed})"

    def __enter__(self) -> MCPClient:
        self._ensure_initialized()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _alloc_id(self) -> int:
        with self._id_lock:
            self._next_id += 1
            return self._next_id

    def _is_allowed(self, raw_name: str) -> bool:
        prefixed = f"{self.prefix}{raw_name}" if self.prefix else raw_name
        if raw_name in self.deny or prefixed in self.deny:
            return False
        if self.allow is not None and raw_name not in self.allow and prefixed not in self.allow:
            return False
        return True

    def _ensure_initialized(self) -> None:
        if self._closed:
            raise MCPError("MCP client is closed.")
        if self._initialized:
            return
        with self._init_lock:
            if self._closed:
                raise MCPError("MCP client is closed.")
            if self._initialized:
                return
            self._connect()
            try:
                result = self._request(
                    "initialize",
                    {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "grad-sdk", "version": __version__},
                    },
                )
                if isinstance(result, Mapping):
                    self.server_info = dict(result)
                self._notify("notifications/initialized", {})
            except BaseException:
                self._cleanup_failed_connect()
                raise
            self._initialized = True

    def _connect(self) -> None:
        """Transport-specific setup called once under ``_init_lock``."""

    def _cleanup_failed_connect(self) -> None:
        """Release transport resources if ``_ensure_initialized`` fails mid-handshake."""

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        raise NotImplementedError

    def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        raise NotImplementedError

    def close(self) -> None:
        """Close the transport cleanly (idempotent)."""
        self._closed = True

    def list_tools(self) -> list[MCPTool]:
        """Discover tools from the MCP server (handling pagination, allow/deny, and prefix)."""
        self._ensure_initialized()
        tools: list[MCPTool] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params: dict[str, Any] = {} if cursor is None else {"cursor": cursor}
            res = self._request("tools/list", params)
            if not isinstance(res, Mapping):
                raise MCPError(f"tools/list returned unexpected payload type {type(res).__name__}.")
            raw_tools = res.get("tools") or []
            if not isinstance(raw_tools, list):
                raise MCPError("tools/list response 'tools' field must be a list.")
            for item in raw_tools:
                if not isinstance(item, Mapping):
                    continue
                raw_name = str(item.get("name") or "")
                if not raw_name or not self._is_allowed(raw_name):
                    continue
                self._known_raw_tools.add(raw_name)
                schema = item.get("inputSchema")
                input_schema = dict(schema) if isinstance(schema, Mapping) else {"type": "object", "properties": {}}
                tools.append(
                    MCPTool(
                        name=f"{self.prefix}{raw_name}",
                        raw_name=raw_name,
                        description=str(item.get("description") or ""),
                        input_schema=input_schema,
                        client=self,
                    )
                )
            next_cursor = res.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return tools

    def as_tools(self) -> list[MCPTool]:
        """Return discovered MCP tools as callable :class:`MCPTool` objects."""
        return self.list_tools()

    def _call_raw_tool(self, raw_name: str, arguments: Mapping[str, Any] | None = None) -> str:
        self._ensure_initialized()
        if not self._is_allowed(raw_name):
            raise MCPError(f"MCP tool {raw_name!r} is disallowed by allow/deny policy.")
        res = self._request("tools/call", {"name": raw_name, "arguments": dict(arguments or {})})
        if not isinstance(res, Mapping):
            raise MCPError(f"tools/call for {raw_name!r} returned unexpected payload type {type(res).__name__}.")
        return _format_mcp_result(res, max_output_chars=self.max_output_chars)

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> str:
        """Call ``name`` (raw or prefixed) on the MCP server and return its formatted output."""
        raw_name = name
        if self.prefix and name.startswith(self.prefix):
            stripped = name[len(self.prefix) :]
            if stripped:
                # Always enforce allow/deny on the stripped name when prefix matches so a
                # prefixed call can never bypass a deny/allow policy targeting the raw name.
                if not self._is_allowed(stripped):
                    raise MCPError(f"MCP tool {name!r} is disallowed by allow/deny policy.")
                if name in self._known_raw_tools and stripped not in self._known_raw_tools:
                    raw_name = name
                else:
                    raw_name = stripped
        return self._call_raw_tool(raw_name, arguments)


@dataclass
class _PendingCall:
    event: threading.Event
    result: Any = None
    error: BaseException | None = None


class StdioMCPClient(MCPClient):
    """MCP client speaking newline-delimited JSON-RPC 2.0 over a subprocess's stdin/stdout."""

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        timeout_s: float = 30.0,
        allow: Sequence[str] | None = None,
        deny: Sequence[str] | None = None,
        prefix: str = "",
        max_output_chars: int = 16_000,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string.")
        super().__init__(
            timeout_s=timeout_s,
            allow=allow,
            deny=deny,
            prefix=prefix,
            max_output_chars=max_output_chars,
            max_response_bytes=max_response_bytes,
        )
        self.command = command
        self.args = tuple(str(a) for a in args)
        self.env = dict(env) if env is not None else None
        self.cwd = os.fspath(cwd) if cwd is not None else None
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, _PendingCall] = {}
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=64)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def __repr__(self) -> str:
        parts = [f"command={self.command!r}"]
        if self.args:
            parts.append(f"args={self.args!r}")
        if self.prefix:
            parts.append(f"prefix={self.prefix!r}")
        return f"StdioMCPClient({', '.join(parts)})"

    def _connect(self) -> None:
        # Scrub ambient Grad/cloud secrets from inherited env; explicit caller `env={...}` still applies.
        child_env = {k: v for k, v in os.environ.items() if k not in _SENSITIVE_ENV_VARS}
        if self.env is not None:
            child_env.update(self.env)
        try:
            proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=child_env,
                cwd=self.cwd,
            )
        except OSError as exc:
            raise MCPError(f"Failed to launch MCP stdio server {self.command!r}: {exc}") from exc
        self._proc = proc
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            args=(proc,),
            name=f"grad-mcp-stdout-{proc.pid}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            args=(proc,),
            name=f"grad-mcp-stderr-{proc.pid}",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:  # pragma: no cover - PIPE always sets stderr
            return
        try:
            while True:
                raw = stream.readline(_MAX_STDERR_LINE_BYTES)
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._stderr_lines.append(line)
        except Exception:  # pragma: no cover - closed pipe during teardown
            pass

    def _read_stdout(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:  # pragma: no cover - PIPE always sets stdout
            return
        exit_error: MCPError | None = None
        limit = self.max_response_bytes
        try:
            while True:
                raw = stream.readline(limit + 1)
                if not raw:
                    break
                if len(raw) > limit:
                    exit_error = MCPError(f"MCP stdio response line exceeded {limit} bytes.")
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict) or "id" not in msg or "method" in msg:
                    continue
                req_id = msg.get("id")
                if isinstance(req_id, bool) or not isinstance(req_id, int):
                    continue
                with self._pending_lock:
                    box = self._pending.pop(req_id, None)
                if box is None:
                    continue
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    detail = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                    code = err.get("code") if isinstance(err, Mapping) else None
                    box.error = MCPError(f"MCP error ({code}): {detail}" if code is not None else f"MCP error: {detail}")
                else:
                    box.result = msg.get("result")
                box.event.set()
        except (OSError, ValueError):  # pragma: no cover - closed pipe during teardown
            pass
        finally:
            if exit_error is not None:
                self._fail_all_pending(exit_error)
            else:
                rc = proc.poll()
                tail = " | ".join(list(self._stderr_lines)[-5:])
                reason = f"MCP stdio server exited (code={rc})" + (f": {tail}" if tail else "")
                self._fail_all_pending(MCPError(reason))

    def _fail_all_pending(self, exc: BaseException) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for box in pending:
            box.error = exc
            box.event.set()

    def _write_message(self, payload: Mapping[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise MCPError("MCP stdio process is not running.")
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except OSError as exc:
                tail = " | ".join(list(self._stderr_lines)[-5:])
                raise MCPError(f"Failed writing to MCP stdio server: {exc}" + (f" ({tail})" if tail else "")) from exc

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        req_id = self._alloc_id()
        box = _PendingCall(event=threading.Event())
        with self._pending_lock:
            self._pending[req_id] = box
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = dict(params)
        try:
            self._write_message(payload)
        except Exception:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise
        if not box.event.wait(timeout=self.timeout_s):
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise MCPError(f"MCP stdio request {method!r} timed out after {self.timeout_s:g}s.")
        if box.error is not None:
            raise box.error
        return box.result

    def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = dict(params)
        self._write_message(payload)

    def _shutdown_process(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=_CLOSE_WAIT_S)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=_CLOSE_WAIT_S)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        for t in (self._stdout_thread, self._stderr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=1.0)
        self._stdout_thread = None
        self._stderr_thread = None

    def _cleanup_failed_connect(self) -> None:
        self._fail_all_pending(MCPError("MCP stdio initialization failed."))
        self._shutdown_process()

    def close(self) -> None:
        """Terminate the MCP server subprocess cleanly (terminate -> wait -> kill)."""
        if self._closed:
            return
        self._closed = True
        self._fail_all_pending(MCPError("MCP stdio client closed."))
        self._shutdown_process()


class HttpMCPClient(MCPClient):
    """MCP client speaking Streamable HTTP (JSON and SSE responses, ``Mcp-Session-Id``)."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        allow: Sequence[str] | None = None,
        deny: Sequence[str] | None = None,
        prefix: str = "",
        max_output_chars: int = 16_000,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string.")
        cleaned = url.strip()
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"MCP HTTP url must use http:// or https:// with a host, got {url!r}.")
        super().__init__(
            timeout_s=timeout_s,
            allow=allow,
            deny=deny,
            prefix=prefix,
            max_output_chars=max_output_chars,
            max_response_bytes=max_response_bytes,
        )
        self.url = cleaned
        self.headers = dict(headers or {})
        self._client = client if client is not None else httpx.Client(timeout=self.timeout_s, follow_redirects=False)
        self._owns_client = client is None
        self._session_id: str | None = None
        self._session_lock = threading.Lock()

    def __repr__(self) -> str:
        parts = [f"url={self.url!r}"]
        if self.prefix:
            parts.append(f"prefix={self.prefix!r}")
        return f"HttpMCPClient({', '.join(parts)})"

    def _build_headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        with self._session_lock:
            if self._session_id:
                hdrs["Mcp-Session-Id"] = self._session_id
        return hdrs

    def _record_session(self, response: httpx.Response) -> None:
        sid = response.headers.get("mcp-session-id")
        if sid:
            with self._session_lock:
                self._session_id = sid

    def _post(self, payload: Mapping[str, Any]) -> tuple[httpx.Headers, bytes]:
        limit = self.max_response_bytes
        try:
            with self._client.stream(
                "POST",
                self.url,
                json=dict(payload),
                headers=self._build_headers(),
                timeout=self.timeout_s,
            ) as resp:
                self._record_session(resp)
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > limit:
                        raise MCPError(f"MCP HTTP response exceeded {limit} bytes.")
                status = resp.status_code
                headers = resp.headers
                raw = bytes(buf)
        except MCPError:
            raise
        except httpx.TimeoutException as exc:
            raise MCPError(f"MCP HTTP request to {self.url} timed out after {self.timeout_s:g}s.") from exc
        except httpx.HTTPError as exc:
            raise MCPError(f"MCP HTTP transport error for {self.url}: {exc}") from exc
        if not (200 <= status < 300):
            body = raw.decode("utf-8", errors="replace")[:400]
            raise MCPError(f"MCP HTTP server returned status {status}: {body}")
        return headers, raw

    def _cleanup_failed_connect(self) -> None:
        with self._session_lock:
            self._session_id = None

    def _extract_response(self, headers: httpx.Headers, raw: bytes, req_id: int) -> Any:
        ctype = (headers.get("content-type") or "").lower()
        text = raw.decode("utf-8", errors="replace")
        messages: list[dict[str, Any]]
        if "text/event-stream" in ctype:
            messages = _parse_sse_json_messages(text)
        else:
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise MCPError(f"MCP HTTP response was not valid JSON: {exc}") from exc
            if isinstance(parsed, dict):
                messages = [parsed]
            elif isinstance(parsed, list):
                messages = [item for item in parsed if isinstance(item, dict)]
            else:
                raise MCPError(f"Unexpected MCP HTTP JSON response type {type(parsed).__name__}.")

        matched: dict[str, Any] | None = None
        for msg in messages:
            if "method" in msg:
                continue
            msg_id = msg.get("id")
            if not isinstance(msg_id, bool) and msg_id == req_id:
                matched = msg
                break
        if matched is None:
            raise MCPError(f"MCP HTTP response did not include JSON-RPC id {req_id}.")
        if "error" in matched and matched["error"] is not None:
            err = matched["error"]
            detail = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            code = err.get("code") if isinstance(err, Mapping) else None
            raise MCPError(f"MCP error ({code}): {detail}" if code is not None else f"MCP error: {detail}")
        return matched.get("result")

    def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        req_id = self._alloc_id()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = dict(params)
        headers, raw = self._post(payload)
        return self._extract_response(headers, raw, req_id)

    def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = dict(params)
        self._post(payload)

    def close(self) -> None:
        """Close the MCP HTTP session (best-effort DELETE if a session id was negotiated)."""
        if self._closed:
            return
        self._closed = True
        with self._session_lock:
            sid = self._session_id
            self._session_id = None
        if sid:
            with contextlib.suppress(Exception):
                self._client.delete(self.url, headers={**self.headers, "Mcp-Session-Id": sid}, timeout=min(self.timeout_s, 5.0))
        if self._owns_client:
            self._client.close()


class MCP:
    """Constructors for MCP transports: :meth:`MCP.stdio` and :meth:`MCP.http`."""

    @staticmethod
    def stdio(
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        timeout_s: float = 30.0,
        allow: Sequence[str] | None = None,
        deny: Sequence[str] | None = None,
        prefix: str = "",
        max_output_chars: int = 16_000,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> StdioMCPClient:
        """Connect to a local MCP server over stdio."""
        return StdioMCPClient(
            command,
            args,
            env=env,
            cwd=cwd,
            timeout_s=timeout_s,
            allow=allow,
            deny=deny,
            prefix=prefix,
            max_output_chars=max_output_chars,
            max_response_bytes=max_response_bytes,
        )

    @staticmethod
    def http(
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        allow: Sequence[str] | None = None,
        deny: Sequence[str] | None = None,
        prefix: str = "",
        max_output_chars: int = 16_000,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        client: httpx.Client | None = None,
    ) -> HttpMCPClient:
        """Connect to a Streamable HTTP MCP server."""
        return HttpMCPClient(
            url,
            headers=headers,
            timeout_s=timeout_s,
            allow=allow,
            deny=deny,
            prefix=prefix,
            max_output_chars=max_output_chars,
            max_response_bytes=max_response_bytes,
            client=client,
        )
