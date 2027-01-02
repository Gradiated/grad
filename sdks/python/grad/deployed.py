"""The base every deployed-model handle shares (see docs/MODEL_CONTRACTS.md): name and version
resolution, the cached contract, retries under a hard deadline, typed errors, batching and async.

Shapes build on it: :class:`grad.DecisionModel` (``client.decision``), :class:`grad.Router`
(``client.router``). ``client.model(name)`` returns the untyped :class:`DeployedModel` for discovery.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import quote

import httpx

from ._errors import GradAPIError, GradConfigError, GradError
from ._transport import RETRY_STATUSES
from .contracts import Contract, ContractCheck, ContractMismatch, DeployedModelError, contract_from_version
from .deploy import ModelVersion

if TYPE_CHECKING:
    from .client import Grad

__all__ = [
    "ContractMismatch",
    "DeadlineExceeded",
    "DeployedModel",
    "DeployedModelError",
    "InvalidInput",
    "ModelNotFound",
    "ModelRef",
    "RateLimited",
    "Unavailable",
    "Usage",
]

log = logging.getLogger("grad.models")
T = TypeVar("T")
R = TypeVar("R")

CONTRACT_TTL = 300.0
"""Seconds a contract is reused before it is refreshed in the background."""

CONTRACT_LOAD_TIMEOUT = 10.0
"""Seconds a background contract load may take (a first load also gets the caller's deadline)."""

GENERATION_ID_HEADER = "x-gradiated-generation-id"
DEFAULT_CONCURRENCY = 8

_EXECUTOR: ThreadPoolExecutor | None = None
_VERSION_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()


def _reset_after_fork() -> None:
    # Parent workers and the thread holding the lock do not survive fork.
    global _EXECUTOR, _VERSION_EXECUTOR, _EXECUTOR_LOCK
    _EXECUTOR = _VERSION_EXECUTOR = None
    _EXECUTOR_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def executor(*, versions: bool = False) -> ThreadPoolExecutor:
    global _EXECUTOR, _VERSION_EXECUTOR
    with _EXECUTOR_LOCK:
        # Slow version reads and decoding must leave workers for contract loads.
        if versions:
            if _VERSION_EXECUTOR is None:
                _VERSION_EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="grad-versions")
            return _VERSION_EXECUTOR
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="grad-deployed")
        return _EXECUTOR


MAX_IN_FLIGHT = 64
"""Inference requests one handle runs at once (``decide_many`` raises it to its ``concurrency``); more wait
for a slot, and that wait doesn't count against their timeout."""


MAX_METADATA_IN_FLIGHT = 8
"""Independent per-handle limit for contract, version and artifact reads."""

DRAIN_GRACE = 2.0
"""Seconds a request may run past its caller's deadline to finish, so its connection goes back to
the pool instead of being torn down: a new connection's TCP and TLS handshakes can take longer
than a whole router deadline, so tearing one down could make every later call time out too."""

MAX_DRAINING = 8
"""Requests per slot group that may drain past their deadline. Each handle has separate
inference and metadata groups, so up to 2 * MAX_DRAINING requests can drain per handle."""

STALE_CONNECTION_ERRORS = (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)
"""What a request on a pooled connection the server already closed fails with (it answers
nothing); sent on a reused connection, such a request is retried once on a new one."""


class Slots:
    """Bounds a handle's request threads. A slot is held by the thread doing the request until it
    really ends, so threads abandoned at a deadline still count until they unwind."""

    def __init__(self, limit: int = MAX_IN_FLIGHT) -> None:
        self._cond = threading.Condition()
        self._limit = limit
        self._used = 0
        self._draining = 0

    def at_least(self, limit: int) -> None:
        with self._cond:
            if limit > self._limit:
                self._limit = limit
                self._cond.notify_all()

    def acquire(self, *, deadline: float | None = None) -> float:
        """Only inference calls exclude time queued behind other calls."""
        started = time.monotonic()
        with self._cond:
            while self._used >= self._limit:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    raise TimeoutError("timed out waiting for a request slot")
                self._cond.wait(None if left is None else min(left, threading.TIMEOUT_MAX))
            self._used += 1
        return time.monotonic() - started if deadline is None else 0.0

    def release(self) -> None:
        with self._cond:
            self._used -= 1
            self._cond.notify()

    def try_drain(self) -> bool:
        """Take one of the :data:`MAX_DRAINING` places for a request allowed to outlive its
        deadline; ``False`` when they're all taken."""
        with self._cond:
            if self._draining >= MAX_DRAINING:
                return False
            self._draining += 1
            return True

    def end_drain(self) -> None:
        with self._cond:
            self._draining -= 1

    @property
    def in_use(self) -> int:
        with self._cond:
            return self._used


def require_inference_key(client: Grad, error_type: type[GradError] = DeployedModelError) -> None:
    if client._transport.uses_training_login():
        raise error_type(
            "Inference requires a workspace API key. Set GRADIATED_API_KEY.", code="api_key_required",
        )


def inference_headers(client: Grad, payload: bytes | None) -> dict[str, str]:
    require_inference_key(client)
    return client._transport._headers(
        accept="application/json", content_type="application/json" if payload is not None else None, extra=None, auth=True,
    )


def timed_request(
    http: httpx.Client, method: str, url: str, *, headers: Mapping[str, str], content: bytes | None, deadline: float, slots: Slots,
    attempt_timeout: float | None = None, on_headers: Callable[[httpx.Response], bool] | None = None,
    stream_success: bool = False,
) -> tuple[httpx.Response, float]:
    """One HTTP request under a hard overall ``deadline``; returns the response (body read) and
    the deadline adjusted for time spent waiting for an inference slot.
    With ``stream_success``, the caller owns the successful response from headers onward.

    With an explicit ``attempt_timeout``, run a single transport attempt with that
    per-phase timeout. The deadline includes slot acquisition and there is no
    background drain or implicit retry. An admitted score POST gets at least
    its HTTP timeout from admission. The defaults below are for inference.
    A true result from ``on_headers`` skips the body for replay.

    httpx timeouts bound each phase (connect, write, each read), not the whole request, so a
    trickling body could outlast them: the request runs on its own thread, the caller stops
    waiting at the deadline, and the thread reads the body in chunks.

    The caller always gets its answer or ``TimeoutError`` by the deadline. The request itself
    may run until ``deadline + DRAIN_GRACE``: at the deadline it takes one of the pool's
    :data:`MAX_DRAINING` drain places if one is free and finishes in the background, so its
    connection returns to the pool warm (closing it would make the next call pay a new TCP and
    TLS handshake, which from far away needn't fit in a router's deadline). Without a place it
    is stopped at once. Cancellation shuts down an exclusively held HTTP/1.1 socket
    when available. Connection setup (including TLS) can continue until its phase
    timeout. Custom transports must honor timeouts. HTTP/2 multiplexes requests
    on a single socket, so timed calls reject it before sending request headers.

    A request sent on a reused connection that fails before any answer (the server, a NAT or a
    load balancer had dropped it) is sent once more at once, on a new connection, while the
    caller still waits: inference requests are idempotent, and httpx retries no POST itself.
    The server may have read the request before dropping the connection, so this can, rarely,
    run it twice."""
    # Polling and metadata reads count queue time against their deadlines.
    bounded_queue = method == "GET" or attempt_timeout is not None
    deadline += slots.acquire(deadline=deadline if bounded_queue else None)
    outcome: dict[str, Any] = {}
    lock = threading.Lock()
    state: dict[str, Any] = {
        "abandoned": False, "killed": False, "closing": False, "done": False,
        "drain": False, "timer": None, "response": None, "pending": None,
    }
    admitted = time.monotonic()
    if admitted >= deadline:
        slots.release()
        raise TimeoutError("timed out")
    if method == "POST" and attempt_timeout is not None:
        deadline = max(deadline, admitted + attempt_timeout)
    limit = deadline + DRAIN_GRACE if attempt_timeout is None else deadline

    def kill() -> None:
        """Stop the request: shut its connection's socket down, which unblocks any read or write."""
        with lock:
            state["killed"] = True
            if state["closing"] or state["done"]:
                return  # The connection is back in the pool, or about to be: not ours to close.
            resp = state["response"]
            if resp is not None:
                if resp.http_version in ("HTTP/1.0", "HTTP/1.1"):
                    _shutdown_stream(resp.extensions.get("network_stream"))
            elif state["pending"] is not None:
                _shutdown_stream(_pending_stream(http, state["pending"]))

    def send() -> httpx.Response:
        """Send the request; once more, at once, if a reused connection turns out to have been
        dropped before any answer."""
        for attempt in range(2):
            used = {"traced": False, "connected": False}
            setup_stream: Any = None

            def trace(event: str, info: Mapping[str, Any]) -> None:
                nonlocal setup_stream
                used["traced"] = True
                used["connected"] |= ".connect_" in event  # connect_tcp, connect_unix_socket, socks.connect_tcp
                if event.endswith((".connect_tcp.complete", ".connect_unix_socket.complete", ".start_tls.complete")):
                    setup_stream = info.get("return_value")
                elif event.endswith(".send_request_headers.started"):
                    if event.startswith("http2."):
                        raise GradConfigError("Deadline-bound requests require an HTTP/1.1 transport. Disable HTTP/2.")
                    # Pool assignment alone doesn't mean we own this connection.
                    # HTTP/1.1 has now claimed it exclusively for this request.
                    with lock:
                        if state["killed"]:
                            raise TimeoutError("timed out")
                        if event.startswith("http11."):
                            state["pending"] = request
                elif event.endswith(".response_closed.started"):
                    with lock:
                        state["pending"] = None
                elif state["killed"] and event.endswith((
                    ".connect_tcp.started", ".connect_unix_socket.started", ".start_tls.started",
                )):
                    # Between connect and TLS the pool cannot yet close the raw stream.
                    if event.endswith(".start_tls.started") and setup_stream is not None:
                        setup_stream.close()
                    raise TimeoutError("timed out")

            left = limit - time.monotonic()
            if left <= 0 or state["killed"]:
                raise TimeoutError("timed out")
            request = http.build_request(
                method, url, headers=headers, content=content, timeout=httpx.Timeout(left if attempt_timeout is None else attempt_timeout),
                extensions={"trace": trace},
            )
            try:
                return http.send(request, stream=True)
            except STALE_CONNECTION_ERRORS:
                reused = used["traced"] and not used["connected"]
                if attempt_timeout is not None or attempt or not reused or state["abandoned"] or time.monotonic() >= deadline:
                    raise
            finally:
                setup_stream = None
        raise AssertionError("unreachable")

    def run() -> None:
        try:
            resp = send()
            try:
                with lock:
                    state["pending"] = None
                    state["response"] = resp
                    state["closing"] = resp.is_closed
                if on_headers is not None and on_headers(resp):
                    outcome["value"] = resp
                    return
                if resp.is_stream_consumed:  # Already read (a mock transport).
                    outcome["value"] = resp
                    return
                if resp.is_closed:
                    raise httpx.ReadError("Response closed before its body was read", request=resp.request)
                if stream_success and resp.is_success:
                    # Transfer ownership under the same lock as deadline cancellation.
                    # A late response stays with this worker for cleanup.
                    with lock:
                        if not state["abandoned"] and time.monotonic() < deadline:
                            outcome["stream"] = resp
                        else:
                            raise TimeoutError("timed out")
                    return
                body = bytearray()
                try:
                    # iter_raw() closes on exhaustion. Keep ownership until the
                    # finally block marks the socket off limits to kill().
                    assert isinstance(resp.stream, httpx.SyncByteStream)
                    for chunk in resp.stream:
                        body += chunk
                        if state["killed"] or time.monotonic() >= limit:
                            raise TimeoutError("timed out")
                    outcome["value"] = httpx.Response(
                        resp.status_code, headers=resp.headers, content=bytes(body), request=resp.request, extensions=resp.extensions
                    )
                except (httpx.TransportError, httpx.DecodingError) as exc:
                    exc.request = resp.request
                    # Polls need status and Retry-After even on a truncated error
                    # body. Optional metadata also relies on the 403/404 status.
                    if method != "GET" or resp.is_success or time.monotonic() >= deadline:
                        raise
                    outcome["value"] = httpx.Response(resp.status_code, headers=resp.headers, content=b"", request=resp.request)
            finally:
                with lock:
                    state["closing"] = True
                if "stream" not in outcome:
                    resp.close()  # Fully read, the connection goes back to the pool.
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            outcome["error"] = exc
        finally:
            with lock:
                state["done"] = True
                drained, timer = state["drain"], state["timer"]
            if timer is not None:
                timer.cancel()
            if drained:
                slots.end_drain()
            slots.release()

    worker = threading.Thread(target=run, name="grad-call", daemon=True)
    try:
        worker.start()
    except BaseException:
        slots.release()
        raise
    try:
        # Platform locks limit individual waits even for a finite deadline.
        while worker.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            worker.join(min(remaining, threading.TIMEOUT_MAX))
        if worker.is_alive():
            # The caller gives up now; the request drains if a place is free, else it stops.
            with lock:
                if "stream" in outcome:
                    return outcome["stream"], deadline
                state["abandoned"] = True
                drain = attempt_timeout is None and not state["done"] and slots.try_drain()
                state["drain"] = drain
                if drain:
                    state["timer"] = timer = threading.Timer(max(0.0, limit - time.monotonic()), kill)
                    timer.daemon = True
            if drain:
                timer.start()
            else:
                kill()
            raise TimeoutError("timed out")
        if "error" in outcome:
            raise outcome["error"]
        if "stream" in outcome:
            return outcome["stream"], deadline
        return outcome["value"], deadline
    except BaseException:
        if stream_success:
            # An interrupt can land on either side of the worker's handoff.
            with lock:
                state["abandoned"] = True
                stream = outcome.get("stream")
            if stream is not None:
                stream.close()
            elif not state["killed"]:
                kill()
        raise


def _pending_stream(http: httpx.Client, request: httpx.Request) -> Any:
    """Find a claimed HTTP/1.1 stream before response headers arrive, if using httpcore."""
    try:
        # Select the same mount as HTTPX, including environment proxies.
        transport = http._transport_for_url(request.url)
        pool = transport._pool  # type: ignore[attr-defined]
        for pending in list(pool._requests):
            if pending.request.extensions is request.extensions:
                # A forwarding proxy wraps the HTTP connection one level deeper.
                connection = pending.connection
                for _ in range(3):
                    stream = getattr(connection, "_network_stream", None)
                    if stream is not None:
                        return stream
                    connection = getattr(connection, "_connection", None)
                return None
    except Exception:  # noqa: BLE001 - best effort: the phase timeouts still bound the request
        return None
    return None


def _shutdown_stream(stream: Any) -> None:
    """Unblock a read or write in progress on ``stream``'s socket (closing a socket another
    thread is reading from doesn't wake it; shutting it down does)."""
    sock = stream.get_extra_info("socket") if stream is not None else None
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


# -- errors --------------------------------------------------------------------------------


class ModelNotFound(DeployedModelError):
    """The model or version doesn't exist, isn't this shape, has no production version, or the
    server isn't Gradiated Cloud (code ``cloud_only``)."""


class RateLimited(DeployedModelError):
    """429 after retries. ``retry_after`` is the server's suggested wait in seconds, if it said."""

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class Unavailable(DeployedModelError):
    """The model couldn't answer: 5xx or connection failures after retries."""


class DeadlineExceeded(Unavailable, TimeoutError):
    """The call's ``timeout`` passed before an answer."""


class InvalidInput(DeployedModelError, ValueError):
    """The request was rejected (400/422), or the arguments are invalid for this model."""


@dataclass(frozen=True)
class Usage:
    """Input tokens a call used."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    @classmethod
    def from_api(cls, raw: Any) -> Usage:
        raw = raw if isinstance(raw, Mapping) else {}

        def count(key: str) -> int:
            v = raw.get(key)
            return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0

        return cls(count("input_tokens"), count("cached_input_tokens"), count("output_tokens"))


def from_api_error(exc: GradAPIError, what: str) -> DeployedModelError:
    """The typed error for an HTTP failure of a deployed-model call."""
    kwargs: dict[str, Any] = {"code": exc.code or f"http_{exc.status}", "status": exc.status, "cause": exc, "request_id": exc.request_id}
    detail = exc.detail or exc.title
    if exc.status == 404:
        return ModelNotFound(f"{what} was not found ({detail}). Deployed models are served on Gradiated Cloud only.", **kwargs)
    if exc.status == 429:
        return RateLimited(f"{what} is rate limited: {detail}", retry_after=exc.retry_after, **kwargs)
    if exc.status in (400, 413, 422):
        return InvalidInput(f"{what} rejected the request: {detail}", **kwargs)
    if (exc.status or 0) >= 500 or exc.status in (408, 409):
        return Unavailable(f"{what} is unavailable: {detail}", **kwargs)
    return DeployedModelError(f"{what} failed: {detail}", **kwargs)


# -- names ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelRef:
    """A parsed model name: ``name``, ``name@version``, ``name@live``, ``org/name``, ``org/name/version``."""

    model: str
    org: str | None = None
    version: str | None = None
    """``None``: the production version."""

    @classmethod
    def parse(cls, name: str, version: str | None = None) -> ModelRef:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("model name is required, e.g. 'support-triage' or 'support-triage@v3'.")
        text = name.strip()
        pinned: str | None = None
        if "@" in text:
            text, pinned = text.split("@", 1)
        parts = text.split("/")
        if len(parts) == 3 and pinned is None:
            parts, pinned = parts[:2], parts[2]
        if len(parts) not in (1, 2) or not all(parts) or (pinned is not None and (not pinned or "/" in pinned)):
            raise ValueError(f"model name {name!r} must be 'name', 'name@version', 'org/name' or 'org/name/version'.")
        if pinned == "live":
            pinned = None
        if version is not None:
            if not isinstance(version, str) or not version.strip() or "/" in version:
                raise ValueError("version must be a version name or id.")
            if pinned is not None and pinned != version.strip():
                raise ValueError(f"{name!r} already names version {pinned!r}; drop version={version!r}.")
            pinned = None if version.strip() == "live" else version.strip()
        return cls(model=parts[-1], org=parts[0] if len(parts) == 2 else None, version=pinned)

    def __str__(self) -> str:
        base = f"{self.org}/{self.model}" if self.org else self.model
        return f"{base}@{self.version}" if self.version else base


@dataclass(frozen=True)
class CloudIdentity:
    workspace_id: str
    org: str


def cloud_identity(client: Grad, deadline: float, get: Callable[[str, float], Mapping[str, Any]]) -> CloudIdentity:
    """The workspace and organization of the client's credential, read once per client."""
    cached = getattr(client, "_cloud_identity", None)
    if isinstance(cached, CloudIdentity):
        return cached
    whoami = get("/v1/whoami", deadline)
    if whoami.get("deployment_mode") != "cloud":
        raise ModelNotFound(
            f"Deployed models are served on Gradiated Cloud only; {client.base_url} is a "
            f"{whoami.get('deployment_mode') or 'self-hosted'} grad server. Download the artifact and use the reference "
            "loaders in docs/ARTIFACT_FORMATS.md instead.",
            code="cloud_only",
        )
    credential = get("/api/v1/credentials/current", deadline)
    workspace = credential.get("workspace_id") or whoami.get("workspace_id")
    org = credential.get("organization_slug")
    if not isinstance(workspace, str) or not workspace or not isinstance(org, str) or not org:
        raise ModelNotFound("Could not resolve the workspace and organization of this API key.", code="cloud_only")
    identity = CloudIdentity(workspace, org)
    client._cloud_identity = identity  # type: ignore[attr-defined]
    return identity


# -- the handle ----------------------------------------------------------------------------


def system_one_request_id(headers: httpx.Headers) -> str | None:
    request_id = headers.get("x-request-id") or headers.get("x-typesafe-request-id")
    return request_id if isinstance(request_id, str) else None


def system_one_latency(data: Mapping[str, Any], headers: httpx.Headers) -> float | None:
    latency = data.get("latency_ms")
    if isinstance(latency, (int, float)) and not isinstance(latency, bool):
        try:
            ms = float(latency)
        except OverflowError:
            ms = math.inf
        if math.isfinite(ms) and ms >= 0:
            return ms
    for metric in headers.get("server-timing", "").split(","):
        name, *params = metric.split(";")
        if name.strip() != "systemone":
            continue
        for param in params:
            key, _, value = param.partition("=")
            if key.strip() == "dur":
                try:
                    ms = float(value)
                except ValueError:
                    continue
                if math.isfinite(ms) and ms >= 0:
                    return ms
    return None


class DeployedModel:
    """A model deployed on Gradiated Cloud. Creating a handle makes no network call.

    ``client.model(name)`` returns one for discovery (:attr:`kind`, :meth:`contract`,
    :meth:`versions`, :meth:`typed`); the shape handles (decision, router) extend it.
    """

    _shape: str | None = None
    """The shape this handle calls (``None``: any)."""

    def __init__(self, client: Grad, name: str, *, version: str | None = None, timeout: float = 30.0) -> None:
        self._client = client
        self.ref = ModelRef.parse(name, version)
        self.timeout = positive(timeout, "timeout")
        self._contract: tuple[Contract, float] | None = None
        self._loading: Future[Contract] | None = None
        self._checked: str | None = None
        self._lock = threading.Lock()
        self._slots = Slots()
        self._metadata_slots = Slots(MAX_METADATA_IN_FLIGHT)

    @property
    def name(self) -> str:
        """The model name, e.g. ``support-triage``."""
        return self.ref.model

    @property
    def version(self) -> str | None:
        """The pinned version, or ``None`` for production."""
        return self.ref.version

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self.ref)!r})"

    def contract(self, *, refresh: bool = False, timeout: float | None = None) -> Contract:
        """The version's contract (cached for 5 minutes; ``refresh=True`` re-reads it)."""
        if refresh:
            self._forget()
        return self._current_contract(self._deadline(timeout))

    def versions(self, *, timeout: float | None = None) -> list[ModelVersion]:
        """The model's versions, newest first."""
        deadline = self._deadline(timeout)
        require_inference_key(self._client)
        # Each network request has its own cutoff. The outer wait also
        # covers JSON decoding and conversion of a large version history.
        pending = executor(versions=True).submit(self._load_versions, deadline)
        try:
            return pending.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout:
            pending.cancel()
            raise DeadlineExceeded(f"Timed out loading {self.ref}'s versions.", code="timeout") from None

    def _load_versions(self, deadline: float) -> list[ModelVersion]:
        identity = cloud_identity(self._client, deadline, self._get)
        data = self._get(f"{self._model_path(identity)}/versions", deadline)
        versions = []
        for row in data.get("data") or []:
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out")
            if isinstance(row, Mapping):
                versions.append(ModelVersion.from_api(row))
        return versions

    def typed(self, typing: Any = None, **options: Any) -> Any:
        """The shape's typed handle for this model: ``client.decision(name, typing)`` for a decision
        model (``typing`` is its schema), ``client.router(name, candidates=typing)`` for a router."""
        contract = self.contract()
        name = str(self.ref)
        if contract.kind == "decision":
            if typing is None:
                raise TypeError(f"{name} is a decision model: pass its schema, typed(Schema).")
            return self._client.decision(name, schema=typing, **options)
        if contract.kind == "router":
            return self._client.router(name, candidates=typing, **options)
        if contract.kind == "embedding":
            raise TypeError(f"Use the OpenAI SDK's embeddings.create with model={contract.served_as!r}.")
        raise TypeError(
            f"{name} is a {contract.kind} model: call it through the OpenAI or Anthropic SDK with model={contract.served_as!r}."
        )

    @property
    def kind(self) -> str:
        """The deployed version's shape: ``decision``, ``router``, ``chat``, ... (reads the contract)."""
        return self.contract().kind

    # -- for shapes -------------------------------------------------------------------------

    def _check(self, contract: Contract) -> ContractCheck | None:
        """Compare the handle's local typing with ``contract`` (shapes override)."""
        return None

    def _checked_contract(self, deadline: float) -> Contract:
        """The contract, checked against the local typing once per fingerprint: structural drift
        raises :class:`ContractMismatch`, wording drift logs a warning once."""
        contract = self._current_contract(deadline)
        if self._shape is not None and contract.kind != self._shape:
            raise ModelNotFound(f"{self.ref} is a {contract.kind} model, not a {self._shape} model.", code=f"not_a_{self._shape}")
        if self._checked != contract.fingerprint + contract.version_id:
            check = self._check(contract)
            if check is not None:
                check.raise_for_mismatch()
                for warning in check.warnings:
                    log.warning("%s@%s: %s", contract.model, contract.version, warning)
            self._checked = contract.fingerprint + contract.version_id
        return contract

    def _current_contract(self, deadline: float) -> Contract:
        # A busy worker pool must never turn a credential error into a decision fallback.
        require_inference_key(self._client)
        with self._lock:
            cached = self._contract
            if cached is not None and time.monotonic() - cached[1] < CONTRACT_TTL:
                return cached[0]
            pending = self._loading
            if pending is None or pending.done():
                budget = max(CONTRACT_LOAD_TIMEOUT, deadline - time.monotonic())
                pending = executor().submit(self._load, time.monotonic() + budget)
                self._loading = pending
        if cached is not None:
            return cached[0]
        try:
            return pending.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout:
            raise DeadlineExceeded(f"Timed out loading {self.ref}'s contract.", code="timeout") from None

    def _load(self, deadline: float) -> Contract:
        contract = self._fetch_contract(deadline)
        with self._lock:
            self._contract = (contract, time.monotonic())
        return contract

    def _fetch_contract(self, deadline: float) -> Contract:
        identity = cloud_identity(self._client, deadline, self._get)
        if self.ref.org is not None and self.ref.org != identity.org:
            raise ModelNotFound(f"{self.ref} belongs to another organization than this API key ({identity.org}).", code="not_found")
        base = self._model_path(identity)
        reference = self.ref.version
        if reference is None:
            reference = self._get(base, deadline).get("production_version_id")
            if not isinstance(reference, str) or not reference:
                raise ModelNotFound(
                    f"{self.ref} has no production version: deploy one (client.deploy or `grad deploy`) or pin a version.",
                    code="no_production_version",
                )
        version = self._get(f"{base}/versions/{quote(reference, safe='')}", deadline)
        definitions = None
        adapter = version.get("adapter")
        sent = version.get("contract")
        sent_decision = sent.get("decision") if isinstance(sent, Mapping) else None
        questions = sent_decision.get("questions") if isinstance(sent_decision, Mapping) else None
        if not isinstance(questions, Mapping) and isinstance(adapter, Mapping) and adapter.get("format") == "decision_bundle":
            questions = adapter.get("questions")
        # Versions published before the wording was kept have type and options only: the
        # trained wording comes from the source artifact's manifest.
        if isinstance(adapter, Mapping) and isinstance(questions, Mapping) and not all(
            isinstance(q, Mapping) and "criteria" in q for q in questions.values()
        ):
            definitions = self._definitions(adapter, deadline)
        return contract_from_version(model=self.ref.model, org=identity.org, version=version, definitions=definitions)

    def _definitions(self, adapter: Mapping[str, Any], deadline: float) -> Mapping[str, Any]:
        """The trained decision wording from the source artifact's manifest (``{}`` if it can't be read)."""
        source = adapter.get("source")
        artifact = source.get("artifact_id") if isinstance(source, Mapping) else None
        if not isinstance(artifact, str) or not artifact:
            return {}
        try:
            manifest = self._get(f"/v1/artifacts/{quote(artifact, safe='')}", deadline).get("manifest")
        except DeployedModelError as exc:
            if exc.status in (403, 404):
                return {}
            raise
        questions = manifest.get("questions") if isinstance(manifest, Mapping) else None
        return questions if isinstance(questions, Mapping) else {}

    def _model_path(self, identity: CloudIdentity) -> str:
        return f"/api/v1/workspaces/{quote(identity.workspace_id, safe='')}/models/{quote(self.ref.model, safe='')}"

    def _get(self, path: str, deadline: float) -> dict[str, Any]:
        data, _ = self._request("GET", path, deadline)
        return data if isinstance(data, dict) else {}

    def _forget(self) -> None:
        with self._lock:
            self._contract = None
            self._checked = None

    def _deadline(self, timeout: float | None) -> float:
        return time.monotonic() + positive(timeout if timeout is not None else self.timeout, "timeout")

    def _post(self, path: str, body: Any, deadline: float, *, retries: bool = True) -> tuple[Any, httpx.Headers]:
        payload = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        return self._request("POST", path, deadline, payload, retries=retries)

    def _request(
        self, method: str, path: str, deadline: float, payload: bytes | None = None, *, retries: bool = True,
    ) -> tuple[Any, httpx.Headers]:
        """Metadata and inference share one deadline through headers and body reads."""
        transport = self._client._transport
        url = transport.url(path)
        headers = inference_headers(self._client, payload)
        attempt = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DeadlineExceeded(f"{self.ref} didn't answer within the timeout.", code="timeout")
            try:
                resp, deadline = timed_request(
                    transport.http, method, url, headers=headers, content=payload, deadline=deadline,
                    slots=self._metadata_slots if method == "GET" else self._slots,
                )
            except (TimeoutError, httpx.TimeoutException) as exc:
                raise DeadlineExceeded(f"{self.ref} didn't answer within the timeout.", code="timeout", cause=exc) from exc
            except httpx.TransportError as exc:
                if retries and self._backoff(attempt, None, deadline):
                    attempt += 1
                    continue
                raise Unavailable(f"{self.ref} is unreachable: {transport.connection_error(method, url, exc)}", code="connection_error", cause=exc) from exc
            if resp.is_success:
                if method == "GET" and (resp.status_code in (204, 205) or not resp.content.strip()):
                    return {}, resp.headers
                try:
                    return resp.json(), resp.headers
                except ValueError:
                    raise Unavailable(f"{self.ref} answered with invalid JSON.", code="invalid_response", status=resp.status_code) from None
            error = transport._api_error(method, url, resp, resp.content)
            retryable = resp.status_code in RETRY_STATUSES
            if method == "GET":
                retryable = error.code != "queue_limit" and transport._retry_status(
                    method, resp.status_code, attempt, keyed=False, retry_after=error.retry_after,
                )
            if retries and retryable and self._backoff(attempt, error.retry_after, deadline):
                attempt += 1
                continue
            if method == "POST" and 400 <= resp.status_code < 500 and resp.status_code != 429:
                self._forget()
            raise from_api_error(error, str(self.ref)) from error

    def _backoff(self, attempt: int, retry_after: float | None, deadline: float) -> bool:
        transport = self._client._transport
        if attempt >= transport.retry.max_retries:
            return False
        delay = transport._backoff(attempt, retry_after)
        if time.monotonic() + delay >= deadline:
            return False
        transport.clock.sleep(delay)
        return True


def run_many(call: Callable[[T], R], items: Iterable[T], concurrency: int) -> list[R]:
    """``call`` over ``items`` with at most ``concurrency`` in flight; results in input order.
    The first failure (in input order) is raised after every call has finished."""
    items = list(items)
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer.")
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(concurrency, len(items)), thread_name_prefix="grad-many") as pool:
        futures = [pool.submit(call, item) for item in items]
    results: list[R] = []
    for future in futures:
        results.append(future.result())
    return results


async def run_async(call: Callable[..., R], *args: Any, _within: float | None = None, **kwargs: Any) -> R:
    """``call`` on its own thread (never queued behind a busy default executor), awaited without
    blocking the event loop. ``_within`` (seconds) is a hard limit from now: past it this raises
    ``asyncio.TimeoutError`` while the thread finishes on its own deadline."""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[R] = loop.create_future()

    def settle(value: Any, error: BaseException | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(value)

    def run() -> None:
        try:
            value = call(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the awaiting task
            _notify(loop, settle, None, exc)
        else:
            _notify(loop, settle, value, None)

    threading.Thread(target=run, name="grad-async", daemon=True).start()
    if _within is None:
        return await future
    return await asyncio.wait_for(future, _within)


def _notify(loop: asyncio.AbstractEventLoop, settle: Callable[[Any, BaseException | None], None], value: Any, error: BaseException | None) -> None:
    try:
        loop.call_soon_threadsafe(settle, value, error)
    except RuntimeError:  # The loop closed while the call ran.
        pass


def positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds.")
    return float(value)
