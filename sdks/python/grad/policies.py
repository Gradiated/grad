"""Policies: what samples a rollout's turns.

A policy has a ``label`` and one blocking method, ``turn(TurnRequest) -> TurnResult``. Three
kinds ship:

* a :class:`grad.Trainer`: ``env.rollout_groups(trainer, ...)`` takes a snapshot of the
  current weights, samples every turn from it and releases it at the end;
* a :class:`grad.trainers.Snapshot` (``trainer.snapshot()``): frozen weights, for overlapping
  rollouts with training or evaluating a fixed step;
* :class:`OpenAI`: any OpenAI-compatible ``/chat/completions`` endpoint (vLLM, SGLang, the
  Cloud gateway) for evaluating artifacts and base models. It has no tokens, so its
  trajectories can be evaluated but not trained on.

Trainer and snapshot turns are exact: the first turn renders the chat on the worker, and each
later turn sends the trajectory's own tokens plus the new environment messages (a
``continue`` prompt), so sampled tokens are never re-tokenized.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from ._errors import GradError
from .media import MediaItem

__all__ = ["OpenAI", "Policy", "PolicyError", "TurnRequest", "TurnResult"]


@dataclass
class TurnRequest:
    """One turn to sample: the whole conversation so far and the sampling settings.

    ``tokens`` is the current token segment (prompt, sampled and environment tokens so far)
    on every turn after the first, ``None`` on the first; token policies continue from it.
    ``metadata`` carries ``eval_id`` / ``workspace_id`` when an eval runs the rollout.
    """

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tokens: list[int] | None = None
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int | None = None
    deadline_s: float = 900.0
    thinking: str | None = None
    preserve_thinking: bool | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    reasoning_effort: str | None = None


@dataclass
class TurnResult:
    """A sampled turn. ``message`` is the parsed assistant message (OpenAI form); when the
    reply could not be parsed (``parsed=False``, e.g. a malformed tool call) it is the raw
    ``text`` as content. ``finish_reason`` is ``stop``, ``length`` or ``context_full``.

    Token policies also return ``prompt_tokens`` (what the model conditioned on), the sampled
    ``tokens`` and their ``logprobs``, and ``reset`` when the chat template rewrote history
    so ``prompt_tokens`` starts a new segment instead of extending ``request.tokens``.
    """

    message: dict[str, Any]
    finish_reason: str = "stop"
    parsed: bool = True
    text: str = ""
    prompt_tokens: list[int] | None = None
    tokens: list[int] | None = None
    logprobs: list[float] | None = None
    reset: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    media: list[MediaItem] = field(default_factory=list)


@runtime_checkable
class Policy(Protocol):
    """Anything with a ``label`` and ``turn(TurnRequest) -> TurnResult`` (called from many
    threads at once). ``info()``, when present, is recorded as ``Trajectory.policy``."""

    label: str

    def turn(self, request: TurnRequest) -> TurnResult: ...


class PolicyError(GradError):
    """A policy call failed (the endpoint's HTTP error, a malformed reply): that rollout ends ``error``."""


#: Message keys an OpenAI-compatible endpoint takes; the rest (``train``) stay local.
_MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id", "reasoning_content")
_RETRY_STATUSES = (408, 429, 500, 502, 503, 504)


def _wire_message(message: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: message[k] for k in _MESSAGE_KEYS if message.get(k) is not None}
    calls = out.get("tool_calls")
    if calls:
        fixed = []
        for call in calls:
            fn = dict(call.get("function") or {})
            if not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(fn.get("arguments") or {})
            fixed.append({**call, "type": call.get("type", "function"), "function": fn})
        out["tool_calls"] = fixed
    if out.get("role") == "assistant" and "content" not in out:
        out["content"] = ""
    return out


class OpenAI:
    """An OpenAI-compatible chat endpoint as a policy (evals only: it returns no tokens).

    ``policies.OpenAI("qwen/qwen3-8b", base_url="http://localhost:8000/v1")``. ``api_key``
    is sent as a bearer token; ``headers`` are added to every request (the Cloud gateway's
    ``X-Grad-Workspace`` and ``X-Grad-Eval`` are added when an eval runs it). ``label`` names
    it in eval results (default: ``model``). Transient failures (connection errors, 408, 429,
    5xx) are retried ``retries`` times with backoff. Set ``forward_reasoning_effort=True``
    for endpoints that accept the rollout's effort. Explicit ``extra_body`` values take precedence.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        label: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        forward_reasoning_effort: bool = False,
        timeout_s: float = 600.0,
        retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not model:
            raise ValueError("policies.OpenAI needs a model name.")
        if not base_url:
            raise ValueError("policies.OpenAI needs base_url= (an OpenAI-compatible endpoint ending in /v1).")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"policies.OpenAI timeout_s must be a finite positive number, got {timeout_s!r}.")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError(f"policies.OpenAI retries must be a non-negative integer, got {retries!r}.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.label = label or model
        self.forward_reasoning_effort = forward_reasoning_effort
        self.extra_body = dict(extra_body) if extra_body is not None else None
        self.retries = retries
        auth = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout_s, headers={**auth, **dict(headers or {})}, transport=transport)

    def __repr__(self) -> str:
        return f"policies.OpenAI({self.model!r}, base_url={self.base_url!r})"

    def __enter__(self) -> OpenAI:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def info(self) -> dict[str, Any]:
        """``Trajectory.policy`` for its rollouts."""
        return {"label": self.label, "model": self.model, "base_url": self.base_url}

    def close(self) -> None:
        """Close the HTTP connections."""
        self._client.close()

    def validate_eval_settings(
        self, *, thinking: str | None, preserve_thinking: bool | None, pinned: bool
    ) -> None:
        """Check settings before sampling. On unpinned resume, either option can be None.

        A legacy request can forward earlier reasoning without guaranteeing
        the endpoint retains it. Forced modes always require endpoint support.
        """
        if thinking not in (None, "auto") or (pinned and preserve_thinking):
            raise ValueError(
                "policies.OpenAI cannot enforce forced thinking modes or pinned preserve_thinking=True. "
                "To resume, use a policy for the same model and label that implements the saved or requested settings. "
                "Otherwise start a new eval with endpoint defaults."
            )

    def turn(self, request: TurnRequest) -> TurnResult:
        """One ``/chat/completions`` call."""
        body: dict[str, Any] = dict(self.extra_body) if self.extra_body else {}
        messages = [_wire_message(m) for m in request.messages]
        if request.preserve_thinking is False:
            # Tool calls and their results are part of the current user turn.
            # Some endpoints require the assistant's reasoning to continue it.
            last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
            for message in messages[:last_user]:
                if message.get("role") == "assistant":
                    message.pop("reasoning_content", None)
        body.update(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "top_p": request.top_p,
            }
        )
        if request.tools:
            body["tools"] = request.tools
        if request.seed is not None:
            body["seed"] = request.seed
        if self.forward_reasoning_effort and request.reasoning_effort is not None:
            body.setdefault("reasoning_effort", request.reasoning_effort)
        headers = {}
        if request.metadata.get("workspace_id"):
            headers["X-Grad-Workspace"] = request.metadata["workspace_id"]
        if request.metadata.get("eval_id"):
            headers["X-Grad-Eval"] = request.metadata["eval_id"]
        reply = self._post(body, headers)
        try:
            choice = reply["choices"][0]
            message = dict(choice["message"])
        except (KeyError, IndexError, TypeError) as exc:
            raise PolicyError(f"{self.base_url}/chat/completions answered without choices[0].message: {str(reply)[:200]}") from exc
        message["role"] = "assistant"
        message.pop("refusal", None)
        if message.get("content") is None:
            message["content"] = ""
        if not message.get("tool_calls"):
            message.pop("tool_calls", None)
        if not message.get("reasoning_content"):
            message.pop("reasoning_content", None)
        reason = choice.get("finish_reason")
        usage = reply.get("usage") or {}
        return TurnResult(
            message=message,
            finish_reason="length" if reason == "length" else "stop",
            text=str(message.get("content") or ""),
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "cost_usd": float(usage.get("cost") or usage.get("cost_usd") or 0.0),
            },
        )

    def _post(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.retries + 1):
            last = attempt == self.retries
            try:
                response = self._client.post(url, json=body, headers=headers)
            except httpx.HTTPError as exc:
                if last:
                    raise PolicyError(f"POST {url} failed: {type(exc).__name__}: {exc}") from exc
            else:
                if response.status_code < 400:
                    try:
                        out = response.json()
                    except ValueError as exc:
                        raise PolicyError(f"POST {url} answered {response.status_code} with a body that is not JSON.") from exc
                    if not isinstance(out, dict):
                        raise PolicyError(f"POST {url} answered with a JSON {type(out).__name__}, not an object.")
                    return out
                if last or response.status_code not in _RETRY_STATUSES:
                    raise PolicyError(f"POST {url} answered {response.status_code}: {response.text[:300]}")
                retry_after = _retry_after_seconds(response.headers.get("retry-after"))
                if retry_after is not None:
                    time.sleep(retry_after)
                    continue
            time.sleep(min(8.0, 0.5 * 2**attempt) * (0.5 + random.random()))
        raise AssertionError("unreachable")  # pragma: no cover


def _retry_after_seconds(header: str | None) -> float | None:
    if not header:
        return None
    try:
        secs = float(header.strip())
    except ValueError:
        return None
    if not math.isfinite(secs) or secs < 0:
        return None
    return min(60.0, secs)


def label_of(policy: Any) -> str:
    """A policy's label (``trn_…@step`` for a snapshot once applied)."""
    return str(getattr(policy, "label", None) or type(policy).__name__)


def info_of(policy: Any) -> dict[str, Any]:
    """``Trajectory.policy`` for a policy: its ``info()``, else just its label."""
    info = getattr(policy, "info", None)
    return dict(info()) if callable(info) else {"label": label_of(policy)}


def check_policies(policies: Sequence[Any]) -> None:
    """Raise when something is not a policy."""
    for p in policies:
        if not callable(getattr(p, "turn", None)):
            raise TypeError(f"{p!r} is not a policy: pass a Trainer, trainer.snapshot(), policies.OpenAI(...) or an object with turn().")
