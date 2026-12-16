"""Sandbox-backed :class:`grad.Environment` implementations for RL rollouts and agent evals.

* :class:`SandboxEnvironment`: standard multi-turn tool-calling environment executing tools
  inside an isolated :class:`~grad.sandboxes.Sandbox` per rollout.
* :class:`HarnessEnvironment`: runs external agent CLIs (Claude Code, Codex, OpenCode,
  Terminus, or any custom shell command) inside the sandbox, transparently wiring
  :class:`grad.TrainerEndpoint` (for exact token-aligned RL trajectories) or a forwarding
  proxy for any :class:`grad.policies.Policy` into the sandbox.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hmac
import http.server
import inspect
import json
import math
import os
import posixpath
import secrets
import shlex
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from . import _aio
from ._errors import GradError
from ._rollouts import _policy_scope, _rubric_items, _scores, tasks_of
from .compaction import ContextCompactor
from .environments import Action, Environment, Observation, tool_schema
from .mcp import MCPTool
from .policies import TurnRequest, TurnResult, info_of
from .recipes import _reasoning_effort
from .records import Task, Trajectory
from .rubrics import Rubric, Scorer, combine
from .sandboxes.base import ExecResult, Sandbox, SandboxError, SandboxProvider, SandboxSpec
from .sandboxes.docker import DockerProvider

__all__ = [
    "HarnessEnvironment",
    "SandboxEnvironment",
    "default_sandbox_provider",
    "parse_reward_json",
]

_DEFAULT_SEARCH_EXCLUDES: tuple[str, ...] = (
    "node_modules",
    ".git",
    "dist",
    "build",
    ".next",
    "coverage",
    ".venv",
    "__pycache__",
)
_NON_SCORE_REWARD_KEYS: frozenset[str] = frozenset({"metadata", "metrics"})


def default_sandbox_provider() -> SandboxProvider:
    """Return a local :class:`DockerProvider`."""
    return DockerProvider()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max(64, max_chars // 2 - 40)
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n... [{omitted} characters omitted] ...\n{text[-half:]}"


def _upload_file_mapping(sandbox: Sandbox, files: Mapping[str, str | Path | bytes]) -> None:
    for remote_path, content in files.items():
        if isinstance(content, Path):
            if content.is_dir():
                sandbox.upload_dir(content, remote_path)
            else:
                sandbox.write_file(remote_path, content.read_bytes())
        elif isinstance(content, (bytes, bytearray)):
            sandbox.write_file(remote_path, bytes(content))
        else:
            sandbox.write_file(remote_path, str(content))


def _coerce_score_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= float(value) <= 1.0:
        return float(value)
    return None


def parse_reward_json(parsed: Any) -> dict[str, float] | None:
    """Parse a strict ``reward.json`` payload into a ``{name: float in [0, 1]}`` score mapping.

    Contract:
    - Bare scalar in ``[0, 1]`` (or bool) -> ``{"reward": val}``.
    - JSON object with ``reward`` (scalar in ``[0, 1]``) and/or ``scores`` (``{name: float in [0, 1]}``):
      ``metadata``, ``metrics``, and arbitrary sibling counters (e.g. ``tests_passed``,
      ``tests_failed``, ``tests_total``, durations) are NEVER flattened or clamped into ``scores``.
    - Returns ``None`` if neither a valid ``reward`` nor any valid ``scores`` entry is found.
    """
    if isinstance(parsed, Mapping):
        if "reward" not in parsed and "scores" not in parsed:
            return None
        out: dict[str, float] = {}
        raw_scores = parsed.get("scores")
        if isinstance(raw_scores, Mapping):
            for key, val in raw_scores.items():
                coerced = _coerce_score_value(val)
                if coerced is not None:
                    out[str(key)] = coerced
        if "reward" in parsed:
            reward_val = _coerce_score_value(parsed["reward"])
            if reward_val is not None:
                out["reward"] = reward_val
        if not out:
            return None
        if "reward" not in out:
            out["reward"] = sum(out.values()) / len(out)
        return out

    coerced_scalar = _coerce_score_value(parsed)
    if coerced_scalar is not None:
        return {"reward": coerced_scalar}
    return None


def _parse_verify_output(result: ExecResult) -> dict[str, float]:
    """Parse verifier stdout (strict ``reward.json``, flat score dict, or float in [0, 1]) or exit code."""
    text = result.stdout.strip()
    candidates = [text]
    if "\n" in text:
        last_line = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
        if last_line and last_line != text:
            candidates.append(last_line)

    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except ValueError:
            parsed = None
        if parsed is not None:
            strict = parse_reward_json(parsed)
            if strict:
                return strict
            # Legacy flat verify_cmd stdout such as {"score": 0.5}: only accept if all
            # non-metadata values are valid scalars in [0, 1] (never clamp counts like 4).
            if isinstance(parsed, Mapping):
                legacy: dict[str, float] = {}
                all_valid = True
                for key, val in parsed.items():
                    if str(key) in _NON_SCORE_REWARD_KEYS:
                        continue
                    coerced = _coerce_score_value(val)
                    if coerced is None:
                        all_valid = False
                        break
                    legacy[str(key)] = coerced
                if all_valid and legacy:
                    return legacy

        try:
            num = float(candidate)
        except ValueError:
            num = math.nan
        if math.isfinite(num) and 0.0 <= num <= 1.0:
            return {"reward": num}

    return {"reward": 1.0 if result.ok else 0.0}


def _make_builtin_tools(mode: Literal["coding", "bash"], max_output_chars: int) -> list[Callable[..., Any]]:
    def bash(sandbox: Sandbox, command: str, timeout_s: float = 60.0) -> str:
        """Run a shell command inside the sandbox and return its stdout, stderr, and exit code."""
        bounded_timeout = max(1.0, min(float(timeout_s), 600.0))
        res = sandbox.exec(command, timeout_s=bounded_timeout)
        parts: list[str] = []
        if res.stdout:
            parts.append(res.stdout)
        if res.stderr:
            parts.append(f"[stderr]\n{res.stderr}")
        if res.timed_out:
            parts.append(f"[timed out after {bounded_timeout:g}s]")
        elif res.exit_code != 0:
            parts.append(f"[exit_code={res.exit_code}]")
        body = "\n".join(parts) if parts else "(no output)"
        return _truncate(body, max_output_chars)

    def read_file(sandbox: Sandbox, path: str, offset: int = 1, limit: int = 200) -> str:
        """Read up to limit lines starting at 1-indexed line offset from a file in the sandbox."""
        text = sandbox.read_text(path)
        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(offset))
        count = max(1, int(limit))
        end = start + count - 1
        slice_lines = lines[start - 1 : end]
        numbered = [f"{start + i}: {line}" for i, line in enumerate(slice_lines)]
        body = "\n".join(numbered)
        if end < total:
            body += f"\n... ({total - end} more lines; total {total} lines)"
        return _truncate(body or "(empty file)", max_output_chars)

    def write_file(sandbox: Sandbox, path: str, content: str) -> str:
        """Create or overwrite a file in the sandbox with UTF-8 content."""
        data = content.encode("utf-8")
        sandbox.write_file(path, data)
        return f"Wrote {len(data)} bytes to {path}."

    def edit_file(sandbox: Sandbox, path: str, old_string: str, new_string: str) -> str:
        """Replace one exact occurrence of old_string with new_string in a file."""
        if not old_string:
            raise ValueError("old_string must be non-empty.")
        original = sandbox.read_text(path)
        count = original.count(old_string)
        if count == 0:
            raise ValueError(f"old_string not found in {path}.")
        if count > 1:
            raise ValueError(f"old_string matched {count} times in {path}; include more surrounding context.")
        updated = original.replace(old_string, new_string, 1)
        sandbox.write_file(path, updated)
        return f"Updated {path} (1 replacement)."

    def _resolve_tool_path(sandbox: Sandbox, raw_path: str) -> str:
        trimmed = raw_path.strip() or "."
        if trimmed.startswith("/"):
            return posixpath.normpath(trimmed)
        return posixpath.normpath(posixpath.join(sandbox.spec.workdir, trimmed))

    def list_files(sandbox: Sandbox, path: str = ".") -> str:
        """List files and directories under path (up to depth 3, excluding build/VCS/dep caches)."""
        target = _resolve_tool_path(sandbox, path)
        prune_expr = " -o ".join(f"-name {shlex.quote(d)}" for d in _DEFAULT_SEARCH_EXCLUDES)
        cmd = (
            f"find {shlex.quote(target)} -maxdepth 3 \\( {prune_expr} \\) -prune "
            "-o -not -path '*/.*' -print 2>/dev/null | sort | head -n 500"
        )
        res = sandbox.exec(cmd, timeout_s=30.0)
        if not res.ok and not res.stdout:
            raise SandboxError(res.stderr.strip() or f"Failed to list files at {path!r}.")
        return _truncate(res.stdout.strip() or "(no files)", max_output_chars)

    def grep(sandbox: Sandbox, pattern: str, path: str = ".") -> str:
        """Search files under path for a regular expression pattern (excluding build/VCS/dep caches)."""
        target = _resolve_tool_path(sandbox, path)
        excludes = " ".join(f"--exclude-dir={shlex.quote(d)}" for d in _DEFAULT_SEARCH_EXCLUDES)
        cmd = (
            f"grep -rn --binary-files=without-match -E {excludes} -- {shlex.quote(pattern)} {shlex.quote(target)} "
            "2>/dev/null | head -n 200"
        )
        res = sandbox.exec(cmd, timeout_s=30.0)
        if res.exit_code == 1 and not res.stdout:
            return "No matches found."
        if res.exit_code not in (0, 1) and not res.stdout:
            raise SandboxError(res.stderr.strip() or f"grep failed (exit {res.exit_code}).")
        return _truncate(res.stdout.strip() or "No matches found.", max_output_chars)

    if mode == "bash":
        return [bash]
    return [bash, read_file, write_file, edit_file, list_files, grep]


class SandboxEnvironment(Environment[Sandbox]):
    """Multi-turn :class:`grad.Environment` running tools inside an isolated :class:`Sandbox`.

    Each rollout receives its own fresh sandbox in :meth:`setup` and tears it down in
    :meth:`teardown`. ``verify_files`` are strictly held back until :meth:`evaluate`, so
    the agent can never inspect grading tests during the rollout.
    """

    def __init__(
        self,
        spec: SandboxSpec | Callable[[Task], SandboxSpec] | None = None,
        *,
        image: str | None = None,
        dockerfile: str | Path | None = None,
        compose: str | Path | None = None,
        cpu: float = 2.0,
        memory_mb: int = 2048,
        network: Literal["none", "egress_allowlist", "full"] = "none",
        provider: SandboxProvider | None = None,
        tools: Literal["coding", "bash"] | Sequence[Callable[..., Any]] = "coding",
        setup_files: Mapping[str, str | Path | bytes] | None = None,
        setup_cmd: str | None = None,
        verify_cmd: str | None = None,
        verify_files: Mapping[str, str | Path | bytes] | None = None,
        rubric: Any = None,
        tasks: Any = None,
        max_turns: int = 20,
        system_prompt: str | None = None,
        max_output_chars: int = 16_000,
        compaction: ContextCompactor | None = None,
        version: str | None = None,
        _default_reward_rubric: bool = False,
    ) -> None:
        if spec is not None and any(x is not None for x in (image, dockerfile, compose)):
            raise ValueError("Pass either spec= or shorthand image=/dockerfile=/compose=, not both.")
        if spec is None:
            resolved_spec: SandboxSpec | Callable[[Task], SandboxSpec] = SandboxSpec(
                image=image,
                dockerfile=dockerfile,
                compose_file=compose,
                cpu=cpu,
                memory_mb=memory_mb,
                network=network,
            )
        else:
            resolved_spec = spec

        if isinstance(max_output_chars, bool) or max_output_chars < 256:
            raise ValueError(f"max_output_chars must be an integer >= 256, got {max_output_chars!r}.")

        self._spec = resolved_spec
        self._provider = provider
        self.setup_files: dict[str, str | Path | bytes] = dict(setup_files or {})
        self.setup_cmd = setup_cmd
        self.verify_cmd = verify_cmd
        self.verify_files: dict[str, str | Path | bytes] = dict(verify_files or {})
        self.max_output_chars = max_output_chars

        self._synthesized_rubric = False
        effective_rubric = rubric
        if effective_rubric is None and (verify_cmd is not None or _default_reward_rubric):
            effective_rubric = Rubric([Scorer("reward", fn=lambda _t: 0.0)])
            self._synthesized_rubric = True

        super().__init__(
            effective_rubric,
            tasks=tasks,
            max_turns=max_turns,
            system_prompt=system_prompt,
            version=version,
            compaction=compaction,
        )

        if isinstance(tools, str):
            if tools not in ("coding", "bash"):
                raise ValueError(f"tools must be 'coding', 'bash', or a sequence of callables, got {tools!r}.")
            tool_fns: list[Callable[..., Any]] = _make_builtin_tools(tools, max_output_chars)
        else:
            tool_fns = list(tools)

        self.functions: dict[str, Callable[..., Any]] = {}
        self._sandbox_param: dict[str, str] = {}
        for fn in tool_fns:
            name = fn.__name__
            if name in self.functions:
                raise ValueError(f"Tool function names must be unique (duplicate: {name!r}).")
            self.functions[name] = fn
            if not isinstance(fn, MCPTool):
                params = inspect.signature(fn).parameters
                if "sandbox" in params:
                    self._sandbox_param[name] = "sandbox"
                elif "state" in params:
                    self._sandbox_param[name] = "state"
        self._schemas = [tool_schema(fn, skip=("sandbox", "state")) for fn in tool_fns]

    @property
    def provider(self) -> SandboxProvider:
        """The sandbox provider (defaults to local :class:`DockerProvider`)."""
        if self._provider is None:
            self._provider = default_sandbox_provider()
        return self._provider

    def spec_for_task(self, task: Task) -> SandboxSpec:
        """Resolve the :class:`SandboxSpec` for a specific task."""
        if callable(self._spec):
            return self._spec(task)
        return self._spec

    def tools(self) -> list[dict[str, Any]] | None:
        return list(self._schemas) or None

    def setup(self, task: Task, rollout_id: str) -> Sandbox:
        spec = self.spec_for_task(task)
        sandbox = self.provider.create(spec, rollout_id=rollout_id)
        try:
            if self.setup_files:
                _upload_file_mapping(sandbox, self.setup_files)
            if self.setup_cmd:
                res = sandbox.exec(self.setup_cmd, timeout_s=min(spec.timeout_s, 300.0))
                if not res.ok:
                    raise SandboxError(
                        f"setup_cmd failed (exit={res.exit_code}, timed_out={res.timed_out}): {res.output[:500]}",
                        code="setup_failed",
                    )
            return sandbox
        except Exception:
            sandbox.close()
            raise

    def step(self, handle: Sandbox, action: Action) -> Observation:
        if not action.parsed or not action.tool_calls:
            return Observation(done=True)

        messages: list[dict[str, Any]] = []
        for call in action.tool_calls:
            fn = self.functions.get(call.name)
            if fn is None:
                content = json.dumps({"error": f"unknown tool {call.name!r}; available: {sorted(self.functions)}"})
            else:
                try:
                    kwargs = dict(call.arguments)
                    inject_as = self._sandbox_param.get(call.name)
                    if inject_as is not None:
                        kwargs[inject_as] = handle
                    result = _aio.resolve(fn(**kwargs))
                    raw_text = result if isinstance(result, str) else json.dumps(result, default=str)
                    content = _truncate(raw_text, self.max_output_chars)
                except Exception as exc:
                    content = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            msg: dict[str, Any] = {"role": "tool", "content": content, "train": False}
            if call.id:
                msg["tool_call_id"] = call.id
            messages.append(msg)

        return Observation(text="\n".join(m["content"] for m in messages), done=False, messages=messages)

    def evaluate(self, handle: Sandbox, trajectory: Trajectory) -> dict[str, float]:
        if self.verify_files:
            _upload_file_mapping(handle, self.verify_files)

        scores: dict[str, float] = {}
        if self.verify_cmd is not None:
            res = handle.exec(self.verify_cmd, timeout_s=min(handle.spec.timeout_s, 300.0))
            scores.update(_parse_verify_output(res))

        if self.rubric is not None and not self._synthesized_rubric:
            scores.update(self.rubric.score_local(trajectory, handle, skip_judges=True))

        if not scores:
            if self.verify_cmd is None and (self.rubric is None or self._synthesized_rubric):
                raise NotImplementedError(
                    f"{type(self).__name__} has no verify_cmd or rubric; pass verify_cmd= or rubric= or override evaluate()."
                )
            scores["reward"] = 0.0

        if self._synthesized_rubric and "reward" not in scores:
            scores["reward"] = sum(scores.values()) / len(scores)

        return scores

    def teardown(self, handle: Sandbox) -> None:
        handle.close()


# ------------------------------------------------------------------ HarnessEnvironment


def _is_snapshot_like(policy: Any) -> bool:
    return callable(getattr(policy, "sample", None)) and hasattr(policy, "trainer")


class _PolicyProxy:
    """Minimal local OpenAI + Anthropic HTTP proxy forwarding turns to any :class:`grad.policies.Policy`."""

    def __init__(
        self,
        policy: Any,
        *,
        auth_token: str | None = None,
        default_max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        self.policy = policy
        self.auth_token = auth_token
        self.default_max_tokens = default_max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.metadata = dict(metadata or {})
        self._lock = threading.Lock()
        self._traj: Trajectory | None = None
        self._closed = False

        proxy_self = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _send(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> bool:
                if not proxy_self.auth_token:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), proxy_self.auth_token):
                    return True
                api_key = self.headers.get("x-api-key", "").strip()
                if api_key and hmac.compare_digest(api_key, proxy_self.auth_token):
                    return True
                self._send(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
                return False

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    model_id = str(getattr(proxy_self.policy, "model", None) or getattr(proxy_self.policy, "label", "grad-model"))
                    self._send(200, {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "grad"}]})
                    return
                self._send(404, {"error": {"message": f"Unknown path {self.path}"}})

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    self._send(400, {"error": {"message": "Invalid JSON body"}})
                    return

                clean_path = self.path.split("?", 1)[0].rstrip("/")
                messages_api = clean_path in ("/v1/messages", "/messages")
                if not messages_api and clean_path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send(404, {"error": {"message": f"Unknown path {self.path}"}})
                    return
                if not isinstance(body, dict):
                    self._send(400, {"error": {"message": "Expected a JSON object"}})
                    return
                # Match the native trainer endpoints. The rollout effort is a default.
                output = body.get("output_config")
                effort = output.get("effort") if messages_api and isinstance(output, dict) else None
                if effort is None:
                    effort = body.get("reasoning_effort")
                if effort in ("high", "max"):
                    effort = "xhigh"
                elif effort in ("none", "minimal"):
                    effort = "low"
                try:
                    body["reasoning_effort"] = _reasoning_effort(effort) or reasoning_effort
                except ValueError:
                    self._send(400, {"error": {"message": "Invalid reasoning effort", "type": "invalid_request_error"}})
                    return
                if messages_api:
                    self._handle_anthropic(body)
                else:
                    self._handle_openai(body)

            def _handle_openai(self, body: dict[str, Any]) -> None:
                messages = [dict(m) for m in (body.get("messages") or []) if isinstance(m, Mapping)]
                tools = body.get("tools")
                raw_temp = body.get("temperature")
                raw_top_p = body.get("top_p")
                req = TurnRequest(
                    messages=messages,
                    tools=list(tools) if isinstance(tools, list) and tools else None,
                    max_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or proxy_self.default_max_tokens),
                    temperature=float(raw_temp) if raw_temp is not None else proxy_self.temperature,
                    top_p=float(raw_top_p) if raw_top_p is not None else proxy_self.top_p,
                    metadata=proxy_self.metadata,
                    reasoning_effort=body["reasoning_effort"],
                )
                try:
                    res = proxy_self._record_turn(messages, req.tools, req)
                except Exception as exc:
                    self._send(502, {"error": {"message": str(exc), "type": "api_error"}})
                    return
                model_id = str(body.get("model") or getattr(proxy_self.policy, "model", None) or getattr(proxy_self.policy, "label", "grad-model"))
                self._send(
                    200,
                    {
                        "id": f"chatcmpl_{uuid.uuid4().hex[:16]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": dict(res.message),
                                "finish_reason": "tool_calls" if res.message.get("tool_calls") else ("length" if res.finish_reason == "length" else "stop"),
                            }
                        ],
                        "usage": {
                            "prompt_tokens": int(res.usage.get("prompt_tokens") or 0),
                            "completion_tokens": int(res.usage.get("completion_tokens") or 0),
                            "total_tokens": int(res.usage.get("prompt_tokens") or 0) + int(res.usage.get("completion_tokens") or 0),
                        },
                    },
                )

            def _handle_anthropic(self, body: dict[str, Any]) -> None:
                messages: list[dict[str, Any]] = []
                system = body.get("system")
                if isinstance(system, str) and system:
                    messages.append({"role": "system", "content": system})
                for m in body.get("messages") or []:
                    if not isinstance(m, Mapping):
                        continue
                    content = m.get("content")
                    if isinstance(content, list):
                        text_parts = [
                            str(b.get("text", ""))
                            for b in content
                            if isinstance(b, Mapping) and b.get("type") == "text"
                        ]
                        content_str = "".join(text_parts)
                    else:
                        content_str = str(content or "")
                    messages.append({"role": str(m.get("role", "user")), "content": content_str})

                raw_temp = body.get("temperature")
                raw_top_p = body.get("top_p")
                req = TurnRequest(
                    messages=messages,
                    max_tokens=int(body.get("max_tokens") or proxy_self.default_max_tokens),
                    temperature=float(raw_temp) if raw_temp is not None else proxy_self.temperature,
                    top_p=float(raw_top_p) if raw_top_p is not None else proxy_self.top_p,
                    metadata=proxy_self.metadata,
                    reasoning_effort=body["reasoning_effort"],
                )
                try:
                    res = proxy_self._record_turn(messages, None, req)
                except Exception as exc:
                    self._send(502, {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
                    return
                model_id = str(body.get("model") or getattr(proxy_self.policy, "model", None) or getattr(proxy_self.policy, "label", "grad-model"))
                self._send(
                    200,
                    {
                        "id": f"msg_{uuid.uuid4().hex[:16]}",
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [{"type": "text", "text": str(res.message.get("content") or res.text or "")}],
                        "stop_reason": "max_tokens" if res.finish_reason == "length" else "end_turn",
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": int(res.usage.get("prompt_tokens") or 0),
                            "output_tokens": int(res.usage.get("completion_tokens") or 0),
                        },
                    },
                )

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"grad-policy-proxy-{self._port}",
            daemon=True,
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def _record_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        request: TurnRequest,
    ) -> TurnResult:
        res: TurnResult = self.policy.turn(request)
        with self._lock:
            if self._traj is None:
                self._traj = Trajectory(
                    messages=[],
                    tools=tools,
                    policy=info_of(self.policy),
                    sampling={"temperature": request.temperature, "top_p": request.top_p, "max_tokens": request.max_tokens},
                    usage={"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
                )
            self._traj.messages = [*messages, dict(res.message)]
            self._traj.turns += 1
            self._traj.finish_reason = "done" if res.finish_reason == "stop" else res.finish_reason
            for key in ("prompt_tokens", "completion_tokens"):
                self._traj.usage[key] = int(self._traj.usage.get(key, 0)) + int(res.usage.get(key) or 0)
            self._traj.usage["cost_usd"] = float(self._traj.usage.get("cost_usd", 0.0)) + float(res.usage.get("cost_usd") or 0.0)
        return res

    def trajectories(self) -> list[Trajectory]:
        with self._lock:
            if self._traj is None:
                return []
            return [self._traj]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> _PolicyProxy:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class HarnessEnvironment(SandboxEnvironment):
    """Run an external agent CLI (Claude Code, Codex, OpenCode, Terminus, ...) inside a :class:`Sandbox`.

    Starts a server-side :class:`grad.TrainerEndpoint` (for :class:`grad.Trainer` / :class:`grad.Snapshot`,
    capturing exact token-aligned :class:`grad.TokenSegment` trajectories) or a local forwarding proxy
    (for :class:`grad.policies.OpenAI` and other policies), exposes it inside the sandbox via
    :meth:`Sandbox.expose_proxy`, injects ``OPENAI_BASE_URL`` / ``ANTHROPIC_BASE_URL`` /
    ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY`` / ``GRAD_PROMPT``, executes ``agent_cmd``,
    collects the trajectory, and runs :meth:`evaluate` + :meth:`teardown`.
    """

    def __init__(
        self,
        agent_cmd: str | Callable[[Task], str],
        spec: SandboxSpec | Callable[[Task], SandboxSpec] | None = None,
        *,
        api_format: Literal["openai", "anthropic"] = "openai",
        agent_timeout_s: float = 600.0,
        agent_env: Mapping[str, str] | None = None,
        image: str | None = None,
        dockerfile: str | Path | None = None,
        compose: str | Path | None = None,
        cpu: float = 2.0,
        memory_mb: int = 2048,
        network: Literal["none", "egress_allowlist", "full"] = "none",
        provider: SandboxProvider | None = None,
        setup_files: Mapping[str, str | Path | bytes] | None = None,
        setup_cmd: str | None = None,
        verify_cmd: str | None = None,
        verify_files: Mapping[str, str | Path | bytes] | None = None,
        rubric: Any = None,
        tasks: Any = None,
        system_prompt: str | None = None,
        max_output_chars: int = 16_000,
        compaction: ContextCompactor | None = None,
        version: str | None = None,
        _default_reward_rubric: bool = False,
    ) -> None:
        if api_format not in ("openai", "anthropic"):
            raise ValueError(f"api_format must be 'openai' or 'anthropic', got {api_format!r}.")
        if isinstance(agent_timeout_s, bool) or not math.isfinite(agent_timeout_s) or agent_timeout_s <= 0:
            raise ValueError(f"agent_timeout_s must be positive, got {agent_timeout_s!r}.")

        self.agent_cmd = agent_cmd
        self.api_format = api_format
        self.agent_timeout_s = float(agent_timeout_s)
        self.agent_env: dict[str, str] = dict(agent_env or {})

        super().__init__(
            spec,
            image=image,
            dockerfile=dockerfile,
            compose=compose,
            cpu=cpu,
            memory_mb=memory_mb,
            network=network,
            provider=provider,
            tools=(),
            setup_files=setup_files,
            setup_cmd=setup_cmd,
            verify_cmd=verify_cmd,
            verify_files=verify_files,
            rubric=rubric,
            tasks=tasks,
            max_turns=1,
            system_prompt=system_prompt,
            max_output_chars=max_output_chars,
            compaction=compaction,
            version=version,
            _default_reward_rubric=_default_reward_rubric,
        )

    def tools(self) -> list[dict[str, Any]] | None:
        return None

    def _resolve_agent_cmd(self, task: Task) -> str:
        return self.agent_cmd(task) if callable(self.agent_cmd) else self.agent_cmd

    def _prompt_text(self, task: Task) -> str:
        if task.prompt is not None:
            return task.prompt
        parts: list[str] = []
        for msg in task.prompt_messages():
            content = msg.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
        return "\n\n".join(parts)

    def run_rollout(
        self,
        policy: Any,
        task: Task,
        *,
        rollout_id: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        timeout_s: float | None = None,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        reasoning_effort: Any = None,
        task_index: int | None = None,
        sample_index: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> Trajectory:
        """Execute one full external-harness rollout for ``task`` against ``policy``."""
        reasoning_effort = _reasoning_effort(reasoning_effort)
        rid = rollout_id or f"ro_{uuid.uuid4().hex[:16]}"
        effective_timeout = self.agent_timeout_s if timeout_s is None else float(timeout_s)
        token = f"grad_sbx_{secrets.token_hex(16)}"

        with _policy_scope(policy) as scoped_policy:
            endpoint: Any = None
            proxy: Any = None
            if _is_snapshot_like(scoped_policy) and callable(getattr(scoped_policy, "endpoint", None)):
                endpoint = scoped_policy.endpoint(
                    thinking=thinking,
                    preserve_thinking=preserve_thinking,
                    reasoning_effort=reasoning_effort,
                )
                api_key = str(endpoint.api_key)
                model_id = str(getattr(scoped_policy.trainer, "model", "") or f"snapshot:{scoped_policy.seq}")
            else:
                proxy = _PolicyProxy(
                    scoped_policy,
                    auth_token=token,
                    default_max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    top_p=top_p,
                    metadata=metadata,
                )
                api_key = token
                model_id = str(getattr(scoped_policy, "model", None) or getattr(scoped_policy, "label", "grad-model"))

            sandbox: Sandbox | None = None
            try:
                ctx = endpoint if endpoint is not None else proxy
                with ctx:
                    sandbox = self.setup(task, rid)
                    if endpoint is not None:
                        oai_raw = str(endpoint.openai_base_url).rstrip("/")
                        ant_raw = str(endpoint.anthropic_base_url).rstrip("/")
                        if oai_raw.endswith("/openai/v1") and ant_raw.endswith("/anthropic") and oai_raw[:-10] == ant_raw[:-10]:
                            sandbox_root = sandbox.expose_proxy(oai_raw[:-10], token=api_key).rstrip("/")
                            openai_base = f"{sandbox_root}/openai/v1"
                            anthropic_base = f"{sandbox_root}/anthropic"
                        else:
                            openai_base = sandbox.expose_proxy(oai_raw, token=api_key).rstrip("/")
                            anthropic_base = sandbox.expose_proxy(ant_raw, token=api_key).rstrip("/")
                    else:
                        sandbox_base = sandbox.expose_proxy(proxy.base_url, token=api_key).rstrip("/")
                        openai_base = f"{sandbox_base}/v1"
                        anthropic_base = sandbox_base

                    prompt_text = self._prompt_text(task)
                    env_vars: dict[str, str] = {
                        **self.agent_env,
                        "OPENAI_BASE_URL": openai_base,
                        "OPENAI_API_KEY": api_key,
                        "ANTHROPIC_BASE_URL": anthropic_base,
                        "ANTHROPIC_API_KEY": api_key,
                        "GRAD_MODEL": model_id,
                        "GRAD_API_FORMAT": self.api_format,
                        "GRAD_PROMPT": prompt_text,
                        "GRAD_SESSION_ID": rid,
                    }
                    if self.system_prompt:
                        env_vars["GRAD_SYSTEM_PROMPT"] = self.system_prompt

                    cmd = self._resolve_agent_cmd(task)
                    exec_res = sandbox.exec(cmd, env=env_vars, timeout_s=effective_timeout)
                    if endpoint is not None:
                        captured = list(endpoint.trajectories(rid))
                        if captured:
                            with contextlib.suppress(Exception):
                                endpoint.clear_sessions(rid)
                        else:
                            captured = list(endpoint.trajectories())
                    else:
                        captured = list(proxy.trajectories())

                    if captured:
                        traj: Trajectory = max(captured, key=lambda t: (len(t.segments), t.turns, len(t.messages)))
                    else:
                        msgs = task.prompt_messages()
                        if exec_res.output:
                            msgs.append({"role": "assistant", "content": _truncate(exec_res.output, self.max_output_chars)})
                        traj = Trajectory(
                            messages=msgs,
                            policy=info_of(scoped_policy),
                            sampling={"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens},
                            usage={"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
                            turns=0,
                        )

                    traj.rollout_id = rid
                    traj.task_id = task.id
                    traj.task_index = task_index
                    traj.sample_index = sample_index
                    traj.expected_output = task.expected_output
                    traj.metadata = {**task.metadata, **traj.metadata}
                    traj.metrics["agent_exit_code"] = float(exec_res.exit_code)
                    traj.metrics["agent_duration_s"] = round(exec_res.duration_s, 3)

                    if exec_res.timed_out:
                        traj.finish_reason = "timeout"
                        traj.error = f"Agent command timed out after {effective_timeout:g}s."
                        traj.reward = None
                        traj.scores = {}
                        return traj

                    raw_scores = self.evaluate(sandbox, traj)
                    scores = _scores(raw_scores, where=f"rollout {rid}")
                    traj.scores = scores
                    traj.reward = combine(_rubric_items(self.rubric, scores), scores)
                    traj.finish_reason = traj.finish_reason or "done"
                    return traj
            except Exception as exc:
                return Trajectory(
                    messages=task.prompt_messages(),
                    metadata=dict(task.metadata),
                    expected_output=task.expected_output,
                    finish_reason="error",
                    error=f"{type(exc).__name__}: {exc}",
                    policy=info_of(scoped_policy),
                    task_id=task.id,
                    task_index=task_index,
                    sample_index=sample_index,
                    rollout_id=rid,
                )
            finally:
                if sandbox is not None:
                    with contextlib.suppress(Exception):
                        self.teardown(sandbox)

    def iter_rollout_groups(
        self,
        policy: Any,
        tasks: Any = None,
        *,
        group_size: int = 8,
        max_turns: int | None = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_concurrency: int = 32,
        timeout_s: float = 600.0,
        seed: int | None = None,
        thinking: Any = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: Any = None,
    ) -> Iterator[list[Trajectory]]:
        del max_turns, seed
        if isinstance(group_size, bool) or group_size < 1 or isinstance(max_concurrency, bool) or max_concurrency < 1:
            raise ValueError("group_size and max_concurrency must be at least 1.")
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or not timeout_s > 0:
            raise ValueError("timeout_s must be positive.")

        task_list = tasks_of(self.tasks if tasks is None else tasks)
        if self.rubric is not None and self.rubric.judges:
            names = ", ".join(j.name for j in self.rubric.judges)
            raise ValueError(
                f"The rubric's Judge items ({names}) run only in evals; a training reward is computed in your process."
            )
        self.check_requirements()

        thinking_arg = "auto" if thinking is None else thinking
        preserve_arg = bool(preserve_thinking) if preserve_thinking is not None else False

        with _policy_scope(policy) as scoped_policy:
            groups: dict[int, list[Trajectory | None]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                futures = [
                    pool.submit(
                        self.run_rollout,
                        scoped_policy,
                        task,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        timeout_s=timeout_s,
                        thinking=thinking_arg,
                        preserve_thinking=preserve_arg,
                        reasoning_effort=reasoning_effort,
                        task_index=t_idx,
                        sample_index=s_idx,
                    )
                    for t_idx, task in enumerate(task_list)
                    for s_idx in range(group_size)
                ]
                for fut in concurrent.futures.as_completed(futures):
                    traj = fut.result()
                    key = traj.task_index or 0
                    bucket = groups.setdefault(key, [None] * group_size)
                    bucket[traj.sample_index or 0] = traj
                    if all(item is not None for item in bucket):
                        groups.pop(key)
                        ready = [item for item in bucket if item is not None]
                        if self.rubric is not None and self.rubric.group_scorers:
                            task_obj = task_list[key]
                            self.rubric.score_group(ready, task=task_obj, where=f"task {task_obj.id or key}")
                        yield ready
