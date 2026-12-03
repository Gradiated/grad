"""Trained routers served on Gradiated Cloud: ask which model to call, then call it yourself.

``client.router(name, fallback=...)`` returns a :class:`Router`. :meth:`Router.select` sends the
chat ``messages`` to the router (a SystemOne ``choice`` question whose options are the candidate
models) and returns the model to call. It fails open: on a timeout or any error it returns the
``fallback`` model with ``fallback=True`` and logs a warning, unless ``strict=True``.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TYPE_CHECKING, Any, Callable, TypeVar
from urllib.parse import quote

import httpx

from ._errors import GradError

if TYPE_CHECKING:
    from .client import Grad

__all__ = ["DEFAULT_ROUTER_TIMEOUT", "Router", "RouterError", "RouterInfo", "RouterSelection"]

log = logging.getLogger("grad.router")
T = TypeVar("T")

DEFAULT_ROUTER_TIMEOUT = 0.3
"""Seconds ``select`` waits for the router before falling back."""

INFO_TTL = 300.0
"""Seconds the router's metadata (its production version's candidates) is reused before re-reading."""

INFO_LOAD_TIMEOUT = 5.0
"""Seconds a background metadata load may take; it never counts against a select's own timeout."""

_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()


def _executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="grad-router")
        return _EXECUTOR


def _bounded(call: Callable[[], T], deadline: float) -> T:
    """Run ``call`` with a hard overall deadline. httpx timeouts bound each phase of a request
    (connect, write, each read), not the whole request, so a slow trickle could outlast them."""
    future = _executor().submit(call)
    try:
        return future.result(timeout=max(0.0, deadline - time.monotonic()))
    except FutureTimeout:
        future.cancel()
        raise TimeoutError("timed out") from None

QUESTION = "model"
GENERATION_ID_HEADER = "x-gradiated-generation-id"


class RouterError(GradError):
    """A router call failed; raised by :meth:`Router.select` only with ``strict=True``."""


class _HTTPStatusError(RouterError):
    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


# A promoted version can change the candidates: these answers drop the cached metadata.
_STALE_METADATA = (400, 404, 409, 422)


@dataclass(frozen=True)
class RouterSelection:
    """The model to call for one prompt.

    ``probabilities`` are each offered candidate's calibrated success probability: independent
    estimates, not a distribution. ``decision_id`` is the gateway's generation ID for the router
    call and ``router_version`` the served router (``org/name/version``); tag your LLM call's
    metadata with them to join decisions to your traces. On a fallback, ``fallback`` is ``True``
    and the other fields are empty.
    """

    model: str
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    decision_id: str | None = None
    router_version: str | None = None
    fallback: bool = False


@dataclass(frozen=True)
class RouterInfo:
    """A published router's production version: what it chooses between and its trained fallback."""

    name: str
    version_id: str
    version_name: str
    candidates: tuple[str, ...]
    fallback_model: str


class Router:
    """A published router. Creating one makes no network call; see :meth:`Grad.router`."""

    def __init__(
        self,
        client: Grad,
        name: str,
        *,
        fallback: str,
        candidates: Sequence[str] | None = None,
        timeout: float = DEFAULT_ROUTER_TIMEOUT,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("router name is required, e.g. 'acme/support-router'.")
        if not isinstance(fallback, str) or not fallback.strip():
            raise ValueError("fallback is required: the model select() returns when the router cannot answer.")
        self._client = client
        self.name = name.strip()
        self.fallback = fallback.strip()
        self.candidates: tuple[str, ...] | None = _candidate_list(candidates) if candidates is not None else None
        self.timeout = _positive(timeout, "timeout")
        self._info: RouterInfo | None = None
        self._info_at = 0.0
        self._loading: Future[RouterInfo] | None = None
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"Router(name={self.name!r}, fallback={self.fallback!r})"

    def select(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        candidates: Sequence[str] | None = None,
        timeout: float | None = None,
        strict: bool = False,
        fallback: str | None = None,
    ) -> RouterSelection:
        """The model to call for ``messages`` (the chat messages exactly as you will send them).

        ``candidates`` restricts this call to some of the router's trained candidates (for example
        while a provider is down). Without them on the call or the handle, the trained candidates
        come from the router's metadata: loaded in the background under its own budget
        (``INFO_LOAD_TIMEOUT``), refreshed every 5 minutes while the cached copy keeps serving.
        Passing ``candidates`` to the handle makes every call a single round trip. ``timeout``
        (seconds, default the router's) is a hard deadline for the whole call. On any failure it
        returns the router's ``fallback`` with ``fallback=True`` and logs a warning;
        ``strict=True`` raises :class:`RouterError` instead. The fallback is always one this call
        allows: ``fallback`` if given, else the router's, else (when ``candidates`` leaves the
        router's out, as in a provider outage) the first of ``candidates``.
        """
        state = _messages(messages)
        offered = _candidate_list(candidates) if candidates is not None else None
        fallback = _call_fallback(fallback, self.fallback, offered)
        deadline = time.monotonic() + _positive(timeout if timeout is not None else self.timeout, "timeout")
        from_info = offered is None and not self.candidates
        try:
            model = self.name
            if offered is None:
                offered = self.candidates
            if offered is None:
                info = self._current_info(deadline)
                offered = info.candidates
                model = self._pinned(info)
            return _bounded(lambda: self._select(state, offered, model, deadline), deadline)
        except Exception as exc:  # noqa: BLE001 - every router failure falls back
            if from_info and getattr(exc, "status", None) in _STALE_METADATA:
                with self._lock:
                    self._info = None  # The next call re-reads the production version's candidates.
            reason = _reason(exc)
            if strict:
                raise RouterError(f"Router {self.name} failed: {reason}") from exc
            log.warning("router %s failed (%s); using fallback %s", self.name, reason, fallback)
            return RouterSelection(model=fallback, fallback=True)

    def info(self, *, refresh: bool = False, timeout: float | None = None) -> RouterInfo:
        """The production version's candidates and trained fallback (cached for 5 minutes, and dropped
        after the router rejects a request; ``refresh=True`` re-reads).

        Logs a warning when the trained fallback differs from this handle's ``fallback``."""
        if refresh:
            with self._lock:
                self._info = None
        pending = self._refresh()
        if pending is not None:
            pending.result(timeout=timeout if timeout is not None else INFO_LOAD_TIMEOUT + 1)
        with self._lock:
            assert self._info is not None
            return self._info

    # -- internals ------------------------------------------------------------------------

    def _pinned(self, info: RouterInfo) -> str:
        """``org/name/version``: the version whose candidates are offered (a production alias moves)."""
        return f"{self.name}/{info.version_name}" if len(self.name.split("/")) == 2 and info.version_name else self.name

    def _refresh(self) -> Future[RouterInfo] | None:
        """Start a background metadata load unless the cached copy is fresh or one is in flight."""
        with self._lock:
            if self._info is not None and time.monotonic() - self._info_at < INFO_TTL:
                return None
            if self._loading is None or self._loading.done():
                self._loading = _executor().submit(self._fetch_info, time.monotonic() + INFO_LOAD_TIMEOUT)
            return self._loading

    def _current_info(self, deadline: float) -> RouterInfo:
        """Cached metadata, stale or not, while a refresh runs; otherwise wait for the load until the
        caller's own deadline. The load keeps running for later calls when this one gives up."""
        pending = self._refresh()
        with self._lock:
            cached = self._info
        if cached is not None:
            return cached
        assert pending is not None
        try:
            return pending.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout:
            raise TimeoutError("timed out loading the router's metadata") from None

    def _select(
        self, state: list[dict[str, Any]], offered: Sequence[str], model: str, deadline: float
    ) -> RouterSelection:
        body = {"model": model, "state": state, "questions": {QUESTION: {"type": "choice", "criteria": list(offered)}}}
        resp = self._send("POST", "/v1/systemone", deadline, body)
        if resp.status_code == 404:
            raise _HTTPStatusError(
                f"HTTP 404 from {resp.request.url}: the router was not found, or this server is not Gradiated Cloud "
                "(routers are served on Gradiated Cloud only).",
                404,
            )
        _ok(resp)
        data = _json(resp)
        answer = (data.get("answers") or {}).get(QUESTION) if isinstance(data, dict) else None
        if not isinstance(answer, dict):
            raise RouterError("the router's answer is missing")
        choice, confidence, probabilities = answer.get("choice"), answer.get("confidence"), answer.get("probabilities")
        if not isinstance(choice, str) or choice not in offered:
            raise RouterError(f"the router chose {choice!r}, which was not offered")
        if not isinstance(probabilities, dict) or not all(_probability(v) for v in probabilities.values()):
            raise RouterError("the router's probabilities are invalid")
        if not _probability(confidence) or confidence is None:
            raise RouterError("the router's confidence is invalid")
        return RouterSelection(
            model=choice,
            confidence=float(confidence),
            probabilities={str(k): float(v) for k, v in probabilities.items()},
            decision_id=resp.headers.get(GENERATION_ID_HEADER),
            router_version=data.get("model") if isinstance(data.get("model"), str) else None,
        )

    def _fetch_info(self, deadline: float) -> RouterInfo:
        parts = self.name.split("/")
        if len(parts) not in (2, 3) or not all(parts):
            raise RouterError(f"router name {self.name!r} must be 'org/name' or 'org/name/version'")
        whoami = _json(_ok(self._send("GET", "/v1/whoami", deadline)))
        whoami = whoami if isinstance(whoami, dict) else {}
        if whoami.get("deployment_mode") == "self-hosted":
            raise RouterError("routers are served on Gradiated Cloud only")
        workspace = whoami.get("workspace_id")
        if not isinstance(workspace, str) or not workspace:
            raise RouterError("could not resolve the workspace for this API key")
        base = f"/api/v1/workspaces/{quote(workspace, safe='')}/tasks/{quote(parts[1], safe='')}"
        reference = parts[2] if len(parts) == 3 else None
        if reference is None:
            task = _json(_ok(self._send("GET", base, deadline)))
            reference = task.get("production_version_id") if isinstance(task, dict) else None
            if not isinstance(reference, str) or not reference:
                raise RouterError(f"router {self.name} has no production version")
        version = _json(_ok(self._send("GET", f"{base}/versions/{quote(reference, safe='')}", deadline)))
        adapter = version.get("adapter") if isinstance(version, dict) else None
        if not isinstance(adapter, dict) or adapter.get("format") != "router_bundle":
            raise RouterError(f"{self.name} is not a router")
        info = RouterInfo(
            name=self.name,
            version_id=str(version.get("id", "")),
            version_name=str(version.get("name", "")),
            candidates=_candidate_list(adapter.get("candidates")),
            fallback_model=str(adapter.get("fallback_model", "")),
        )
        if info.fallback_model != self.fallback:
            log.warning(
                "router %s was trained with fallback %s; this handle falls back to %s",
                self.name, info.fallback_model, self.fallback,
            )
        with self._lock:
            self._info, self._info_at = info, time.monotonic()
        return info

    def _send(self, method: str, path: str, deadline: float, body: Any = None) -> httpx.Response:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out")
        transport = self._client._transport
        payload = None if body is None else json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        headers = transport._headers(
            accept="application/json",
            content_type="application/json" if payload is not None else None,
            extra=None,
            auth=True,
            bearer=transport._resolve_bearer_token(),
        )
        # No retries: a router answer is only useful before the LLM call it precedes.
        return transport.http.request(
            method, transport.url(path), headers=headers, content=payload, timeout=httpx.Timeout(remaining)
        )


def _call_fallback(explicit: str | None, default: str, offered: Sequence[str] | None) -> str:
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError("fallback must be a model name.")
        if offered is not None and explicit.strip() not in offered:
            raise ValueError("fallback must be one of this call's candidates.")
        return explicit.strip()
    return default if offered is None or default in offered else offered[0]


def _messages(messages: Any) -> list[dict[str, Any]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise ValueError("messages must be a non-empty list of chat messages.")
    out = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError("each message must be a mapping such as {'role': 'user', 'content': '...'}.")
        out.append(dict(message))
    return out


def _candidate_list(candidates: Any) -> tuple[str, ...]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence) or not candidates:
        raise ValueError("candidates must be a non-empty list of model names.")
    names = tuple(str(c) for c in candidates)
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError("candidates must be distinct, non-empty model names.")
    return names


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds.")
    return float(value)


def _probability(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0


def _ok(resp: httpx.Response) -> httpx.Response:
    if resp.status_code // 100 != 2:
        detail = ""
        try:
            err = resp.json().get("error")
            message = err.get("message") if isinstance(err, dict) else None
            detail = f": {message}" if isinstance(message, str) else ""
        except Exception:  # noqa: BLE001 - the status is enough
            pass
        raise _HTTPStatusError(f"HTTP {resp.status_code} from {resp.request.url}{detail}", resp.status_code)
    return resp


def _json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        raise RouterError(f"invalid JSON from {resp.request.url}") from None


def _reason(exc: BaseException) -> str:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timed out"
    if isinstance(exc, httpx.HTTPError):
        return f"{type(exc).__name__}: {exc}"
    return str(exc) or type(exc).__name__
