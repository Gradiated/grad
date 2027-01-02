"""Trained routers served on Gradiated Cloud: ask which model to call, then call it yourself.

``client.router(name, candidates=Models)`` returns a :class:`Router`. :meth:`Router.select` sends
the chat ``messages`` to the router (a SystemOne ``choice`` question whose options are the candidate
models) and returns the model to call. ``candidates`` is optional: a ``Literal`` or ``Enum`` of model
IDs types ``pick.model`` and is checked against the deployed router's candidates. It fails open: on
a timeout, any error or a candidate mismatch it returns the fallback with ``fallback=True`` and
logs a warning, unless ``strict=True``.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Sequence
import enum
import typing
from dataclasses import dataclass, field
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TYPE_CHECKING, Any, Callable, TypeVar
from urllib.parse import quote

import httpx

from ._errors import GradError
from ._router_input import RouterFormat, RouterHistory, RouterObject, normalize_router_input
from .contracts import Contract, ContractCheck, ContractMismatch, contract_from_version
from .deployed import (
    MAX_METADATA_IN_FLIGHT, ModelRef, Slots, Usage, cloud_identity, inference_headers,
    require_inference_key, system_one_latency, system_one_request_id, timed_request,
)

if TYPE_CHECKING:
    from .client import Grad

__all__ = ["DEFAULT_ROUTER_TIMEOUT", "Router", "RouterError", "RouterInfo", "RouterSelection", "check_router"]

log = logging.getLogger("grad.router")
T = TypeVar("T")

DEFAULT_ROUTER_TIMEOUT = 3.0
"""Seconds ``select`` waits for the router before falling back. It leaves room for a new
connection: from ~93 ms away a call that has to make one takes about 424 ms (measured), so a
tighter timeout falls back on every first call and every call after the pool's idle connections
expire."""

INFO_TTL = 300.0
"""Seconds the router's metadata (its production version's candidates) is reused before re-reading."""

INFO_LOAD_TIMEOUT = 5.0

INFO_FAILURE_BACKOFF = 30.0
"""Seconds after a failed metadata load before another is tried; calls meanwhile fall back at once."""
"""Seconds a background metadata load may take; it never counts against a select's own timeout."""

_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()


def _executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="grad-router")
        return _EXECUTOR


QUESTION = "model"
GENERATION_ID_HEADER = "x-gradiated-generation-id"


class RouterError(GradError):
    """A router call failed or requires a workspace API key."""


class _HTTPStatusError(RouterError):
    def __init__(self, message: str, status: int, request_id: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.request_id = request_id


# A promoted version can change the candidates: these answers drop the cached metadata.
_STALE_METADATA = (400, 404, 409, 422)


@dataclass(frozen=True)
class RouterSelection:
    """The model to call for one prompt.

    ``probabilities`` are each offered candidate's calibrated success probability: independent
    estimates rather than a distribution. The router may choose a lower cost candidate with a lower
    probability. ``decision_id`` is the gateway's generation ID for the router
    call and ``router_version`` the served router (``org/name/version``); tag your LLM call's
    metadata with them to join decisions to your traces. On a fallback, ``fallback`` is ``True``
    and ``fallback_reason`` describes the failure.
    """

    model: Any
    """The model to call: a ``str``, or your ``Enum``'s member when ``candidates`` is an Enum."""
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    decision_id: str | None = None
    router_version: str | None = None
    fallback: bool = False
    fallback_reason: str | None = None
    request_id: str | None = None
    usage: Usage | None = None
    server_latency_ms: float | None = None

    @property
    def id(self) -> str | None:
        """The decision ID (the gateway's generation ID); same as ``decision_id``."""
        return self.decision_id

    @property
    def version(self) -> str | None:
        """The router version that answered (its name)."""
        if not self.router_version:
            return None
        return self.router_version.rsplit("/", 1)[-1] if self.router_version.count("/") == 2 else None


@dataclass(frozen=True)
class RouterInfo:
    """A published router's production version: what it chooses between and its trained fallback."""

    name: str
    version_id: str
    version_name: str
    candidates: tuple[str, ...]
    fallback_model: str
    fingerprint: str = ""
    """The deployed version's contract fingerprint (docs/MODEL_CONTRACTS.md)."""
    contract: Contract | None = field(default=None, compare=False, repr=False)


class Router:
    """A published router. Creating one makes no network call; see :meth:`Grad.router`."""

    def __init__(
        self,
        client: Grad,
        name: str,
        *,
        candidates: Any = None,
        fallback: Any = None,
        timeout: float = DEFAULT_ROUTER_TIMEOUT,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("router name is required, e.g. 'support-router' or 'support-router@v3'.")
        self.ref = ModelRef.parse(name)
        if fallback is not None and not (isinstance(fallback, (str, enum.Enum)) and _model_id(fallback).strip()):
            raise ValueError("fallback must be a model name.")
        self._client = client
        self.name = name.strip()
        self._enum: type[enum.Enum] | None = candidates if isinstance(candidates, type) and issubclass(candidates, enum.Enum) else None
        self.candidates: tuple[str, ...] | None = _native_candidates(candidates) if candidates is not None else None
        self.fallback: str | None = _model_id(fallback).strip() if fallback is not None else None
        if self.fallback is not None and self.candidates is not None and self.fallback not in self.candidates:
            raise ValueError("fallback must be one of the router's candidates.")
        self.timeout = _positive(timeout, "timeout")
        self._info: RouterInfo | None = None
        self._info_at = 0.0
        self._loading: Future[RouterInfo] | None = None
        self._failed: tuple[str, float] | None = None
        self._lock = threading.Lock()
        self._slots = Slots()
        self._metadata_slots = Slots(MAX_METADATA_IN_FLIGHT)

    def __repr__(self) -> str:
        return f"Router(name={self.name!r}, fallback={self.fallback!r})" if self.fallback else f"Router(name={self.name!r})"

    def select(
        self,
        messages: RouterHistory | None = None,
        *,
        input: RouterHistory | None = None,
        instructions: str | None = None,
        system: str | Sequence[RouterObject] | None = None,
        contents: RouterHistory | None = None,
        config: RouterObject | None = None,
        format: RouterFormat | None = None,
        candidates: Sequence[str] | None = None,
        timeout: float | None = None,
        strict: bool = False,
        fallback: str | None = None,
    ) -> RouterSelection:
        """The model to call for provider request history.

        Pass Chat Completions ``messages``, Responses ``input=`` with ``instructions=``,
        Anthropic ``messages`` with ``system=``, or Gemini ``contents=`` with ``config=``.
        Passing the provider request mapping directly also works. Use ``format=`` to
        disambiguate bare lists, and pass the original request to the selected provider.

        ``candidates`` restricts this call to some of the router's trained candidates (for example
        while a provider is down). Without them on the call or the handle, the trained candidates
        come from the router's metadata: loaded in the background under its own budget
        (``INFO_LOAD_TIMEOUT``), refreshed every 5 minutes while the cached copy keeps serving.
        Passing ``candidates`` to the handle makes every call a single round trip. ``timeout``
        (seconds, default the router's) bounds selection. With no known fallback the first
        metadata lookup gets up to five seconds before that timer starts. A training login
        without a workspace API key raises :class:`RouterError` with code ``api_key_required``.
        On service failures the router returns its ``fallback`` with ``fallback=True`` and logs a
        warning. With ``strict=True`` it raises :class:`RouterError` instead. The fallback is always one this call
        allows: ``fallback`` if given, else the router's, else (when ``candidates`` leaves the
        router's out, as in a provider outage) the first of ``candidates``.
        """
        if sum(value is not None for value in (messages, input, contents)) > 1:
            raise ValueError("Pass only one of messages, input, or contents.")
        if input is not None or instructions is not None:
            if contents is not None or system is not None or config is not None:
                raise ValueError("Responses takes input and instructions.")
            messages = {"input": input if input is not None else messages, "instructions": instructions}
        elif contents is not None or config is not None:
            if system is not None:
                raise ValueError("Pass Gemini instructions through config.system_instruction.")
            messages = {"contents": contents if contents is not None else messages, "config": config}
        elif system is not None:
            messages = {"messages": messages, "system": system}
        state = normalize_router_input(messages, format)
        offered = self._subset(candidates) if candidates is not None else None
        explicit = _model_id(fallback) if fallback is not None else None
        chosen = _call_fallback(explicit, self.fallback, offered) if (explicit is not None or self.fallback is not None) else None
        per_call = _positive(timeout if timeout is not None else self.timeout, "timeout")
        # Missing inference credentials are a configuration error, even with a fallback.
        require_inference_key(self._client, RouterError)
        if chosen is None:
            # No fallback known yet: the first metadata load (the trained fallback) gets its own
            # budget before selecting, so failing open never has nothing to fall back to.
            self._await_info()
        deadline = time.monotonic() + per_call
        model = self._direct_model()
        used_info = False
        try:
            if offered is None:
                offered = self.candidates
            if offered is None or model is None:
                used_info = True
                info = self._current_info(deadline)
                if offered is None:
                    offered = info.candidates
                model = self._pinned(info)
            elif self.candidates is not None:
                self._refresh()  # Load the contract in the background, to check the candidates.
            self._check_cached()
            pick = self._select(state, offered, model, deadline)
            return pick if self._enum is None else RouterSelection(**{**pick.__dict__, "model": self._enum(pick.model)})
        except Exception as exc:  # noqa: BLE001 - every router failure falls back
            if used_info and getattr(exc, "status", None) in _STALE_METADATA:
                with self._lock:
                    self._info = None  # The next call re-reads the production version's candidates.
            if strict and isinstance(exc, ContractMismatch):
                raise
            reason = _reason(exc)
            if strict:
                raise RouterError(f"Router {self.name} failed: {reason}") from exc
            if chosen is None:
                chosen = self._trained_fallback(offered)
            if chosen is None:
                raise RouterError(
                    f"Router {self.name} failed ({reason}) before its trained fallback was known: pass fallback= to fail open."
                ) from exc
            log.warning("router %s failed (%s); using fallback %s", self.name, reason, chosen)
            return RouterSelection(model=self._enum(chosen) if self._enum is not None else chosen, fallback=True, fallback_reason=reason, request_id=getattr(exc, "request_id", None))

    def check(self, *, timeout: float | None = None) -> ContractCheck:
        """Compare this handle's ``candidates`` with the deployed router's (what ``grad check`` runs)."""
        info = self.info(timeout=timeout)
        assert info.contract is not None
        return check_router(self.candidates, info.contract, fallback=self.fallback)

    def info(self, *, refresh: bool = False, timeout: float | None = None) -> RouterInfo:
        """The production version's candidates and trained fallback (cached for 5 minutes, and dropped
        after the router rejects a request; ``refresh=True`` re-reads).

        Logs a warning when the trained fallback differs from this handle's ``fallback``."""
        require_inference_key(self._client, RouterError)
        if refresh:
            with self._lock:
                self._info = None
        pending = self._refresh(force=True)
        if pending is not None:
            pending.result(timeout=timeout if timeout is not None else INFO_LOAD_TIMEOUT + 1)
        with self._lock:
            if self._info is None:
                raise RouterError(f"Router {self.name}: metadata unavailable")
            return self._info

    # -- internals ------------------------------------------------------------------------

    def _pinned(self, info: RouterInfo) -> str:
        """``org/name/version``: the version whose candidates are offered (a production alias moves)."""
        return info.contract.served_as if info.contract is not None else self.name

    def _direct_model(self) -> str | None:
        """The model to send without reading metadata: ``org/name`` (production) or
        ``org/name/version``, when the name gives the organization."""
        if self.ref.org is None:
            return None
        base = f"{self.ref.org}/{self.ref.model}"
        return f"{base}/{self.ref.version}" if self.ref.version else base

    def _subset(self, candidates: Any) -> tuple[str, ...]:
        names = _candidate_list([_model_id(c) for c in _iterable(candidates)])
        if self.candidates is not None:
            unknown = [n for n in names if n not in self.candidates]
            if unknown:
                raise ValueError(f"candidates {unknown} aren't among the router's candidates {list(self.candidates)}.")
        return names

    def _check_cached(self) -> None:
        """Raise ContractMismatch when typed candidates don't fit the loaded contract."""
        if self.candidates is None:
            return
        with self._lock:
            info = self._info
        if info is not None and info.contract is not None:
            check_router(self.candidates, info.contract, fallback=self.fallback).raise_for_mismatch()

    def _recent_failure(self) -> str | None:
        """Why the last metadata load failed, while within ``INFO_FAILURE_BACKOFF`` of it."""
        with self._lock:
            if self._failed is not None and time.monotonic() - self._failed[1] < INFO_FAILURE_BACKOFF:
                return self._failed[0]
            return None

    def _await_info(self) -> None:
        """Wait up to ``INFO_LOAD_TIMEOUT`` for metadata that isn't loaded yet (errors are left to
        the call: it falls back to a candidate, or raises when there's nothing to fall back to).
        After a failed load, calls don't wait again for ``INFO_FAILURE_BACKOFF``."""
        with self._lock:
            if self._info is not None:
                return
        if self._recent_failure() is not None:
            return
        pending = self._refresh()
        if pending is not None:
            try:
                pending.result(timeout=INFO_LOAD_TIMEOUT)
            except Exception:  # noqa: BLE001 - the call reports it
                pass

    def _trained_fallback(self, offered: Sequence[str] | None) -> str | None:
        with self._lock:
            info = self._info
        if info is None or not info.fallback_model:
            return offered[0] if offered else None
        return _call_fallback(None, info.fallback_model, offered)

    def _refresh(self, *, force: bool = False) -> Future[RouterInfo] | None:
        """Start a background metadata load unless the cached copy is fresh, one is in flight, or
        the last one failed under ``INFO_FAILURE_BACKOFF`` ago (``force`` ignores the backoff)."""
        with self._lock:
            if self._info is not None and time.monotonic() - self._info_at < INFO_TTL:
                return None
            if self._loading is None or self._loading.done():
                if not force and self._failed is not None and time.monotonic() - self._failed[1] < INFO_FAILURE_BACKOFF:
                    return None
                self._loading = _executor().submit(self._load_info, time.monotonic() + INFO_LOAD_TIMEOUT)
            return self._loading

    def _load_info(self, deadline: float) -> RouterInfo:
        try:
            info = self._fetch_info(deadline)
        except Exception as exc:
            with self._lock:
                self._failed = (_reason(exc), time.monotonic())
            raise
        with self._lock:
            self._failed = None
        return info

    def _current_info(self, deadline: float) -> RouterInfo:
        """Cached metadata, stale or not, while a refresh runs; otherwise wait for the load until the
        caller's own deadline. The load keeps running for later calls when this one gives up.
        Within ``INFO_FAILURE_BACKOFF`` of a failed load it fails at once (the call falls back)."""
        with self._lock:
            cached_now = self._info
        failure = self._recent_failure()
        if cached_now is None and failure is not None:
            raise RouterError(failure)
        pending = self._refresh()
        with self._lock:
            cached = self._info
        if cached is not None:
            return cached
        if pending is None:  # A load failed meanwhile and is backing off.
            raise RouterError(self._recent_failure() or "the router's metadata is unavailable")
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
                system_one_request_id(resp.headers),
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
            request_id=system_one_request_id(resp.headers),
            usage=Usage.from_api(data["usage"]) if isinstance(data.get("usage"), dict) else None,
            server_latency_ms=system_one_latency(data, resp.headers),
        )

    def _fetch_info(self, deadline: float) -> RouterInfo:
        def get(path: str, until: float) -> dict[str, Any]:
            data = _json(_ok(self._send("GET", path, until)))
            return data if isinstance(data, dict) else {}

        identity = cloud_identity(self._client, deadline, get)
        if self.ref.org is not None and self.ref.org != identity.org:
            raise RouterError(f"router {self.name} belongs to another organization than this API key ({identity.org})")
        base = f"/api/v1/workspaces/{quote(identity.workspace_id, safe='')}/models/{quote(self.ref.model, safe='')}"
        reference = self.ref.version
        if reference is None:
            task = _json(_ok(self._send("GET", base, deadline)))
            reference = task.get("production_version_id") if isinstance(task, dict) else None
            if not isinstance(reference, str) or not reference:
                raise RouterError(f"router {self.name} has no production version")
        version = _json(_ok(self._send("GET", f"{base}/versions/{quote(reference, safe='')}", deadline)))
        contract = contract_from_version(model=self.ref.model, org=identity.org, version=version if isinstance(version, dict) else {})
        if contract.kind != "router":
            raise RouterError(f"{self.name} is not a router")
        _candidate_list(contract.candidates)
        info = RouterInfo(
            name=self.name,
            version_id=contract.version_id,
            version_name=contract.version,
            candidates=contract.candidates,
            fallback_model=contract.fallback or "",
            fingerprint=contract.fingerprint,
            contract=contract,
        )
        if self.fallback is not None and info.fallback_model != self.fallback:
            log.warning(
                "router %s was trained with fallback %s; this handle falls back to %s",
                self.name, info.fallback_model, self.fallback,
            )
        if self.candidates is not None:
            check = check_router(self.candidates, contract, fallback=self.fallback)
            for warning in check.warnings:
                log.warning("router %s: %s", self.name, warning)
        with self._lock:
            self._info, self._info_at = info, time.monotonic()
        return info

    def _send(self, method: str, path: str, deadline: float, body: Any = None) -> httpx.Response:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out")
        transport = self._client._transport
        payload = None if body is None else json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        headers = inference_headers(self._client, payload)
        url = transport.url(path)
        resp, _ = timed_request(
            transport.http, method, url, headers=headers, content=payload, deadline=deadline,
            slots=self._metadata_slots if method == "GET" else self._slots,
        )
        return resp


def check_router(local: Sequence[str] | None, contract: Contract, *, fallback: str | None = None) -> ContractCheck:
    """Your candidates compared with the deployed router's: a candidate it can't choose is an error;
    trained candidates you leave out are a warning (they're never offered)."""
    from .contracts import fingerprint, structure

    trained = list(contract.candidates)
    mine = list(local) if local is not None else trained
    errors = [f"{c!r} is not a candidate the deployed router was trained on (trained: {', '.join(trained)})" for c in mine if c not in trained]
    warnings = [f"{c!r} is a trained candidate your candidates leave out (never offered)" for c in trained if c not in mine]
    if fallback is not None and contract.fallback and fallback != contract.fallback:
        warnings.append(f"the router was trained with fallback {contract.fallback!r}; this handle falls back to {fallback!r}")
    local_fp = fingerprint("router", structure("router", candidates=mine, fallback=fallback or contract.fallback))
    return ContractCheck(contract=contract, local_fingerprint=local_fp, errors=tuple(errors), warnings=tuple(warnings))


def _model_id(value: Any) -> str:
    return str(value.value) if isinstance(value, enum.Enum) else str(value)


def _iterable(candidates: Any) -> list[Any]:
    if isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be a list of model names, a Literal or an Enum, not one string.")
    if isinstance(candidates, type) and issubclass(candidates, enum.Enum):
        return [m.value for m in candidates]
    if typing.get_origin(candidates) is typing.Literal:
        return list(typing.get_args(candidates))
    if isinstance(candidates, Sequence) or isinstance(candidates, (set, frozenset)):
        return list(candidates)
    raise ValueError("candidates must be a Literal or Enum of model IDs, or a list of them.")


def _native_candidates(candidates: Any) -> tuple[str, ...]:
    return _candidate_list([_model_id(c) for c in _iterable(candidates)])


def _call_fallback(explicit: str | None, default: str | None, offered: Sequence[str] | None) -> str:
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError("fallback must be a model name.")
        if offered is not None and explicit.strip() not in offered:
            raise ValueError("fallback must be one of this call's candidates.")
        return explicit.strip()
    if default is None:
        raise ValueError("no fallback")
    return default if offered is None or default in offered else offered[0]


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
            problem = resp.json()
            err = problem.get("error")
            message = err.get("message") if isinstance(err, dict) else problem.get("detail")
            detail = f": {message}" if isinstance(message, str) else ""
        except Exception:  # noqa: BLE001 - the status is enough
            pass
        raise _HTTPStatusError(f"HTTP {resp.status_code} from {resp.request.url}{detail}", resp.status_code, system_one_request_id(resp.headers))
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
