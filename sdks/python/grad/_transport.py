"""Request policy shared by every grad-sdk call: auth, retries, redirects and error mapping.

HTTP itself is ``httpx`` (pooling, proxies, streaming). This module adds the policy:

* Retries (``max_retries``, default 2) use exponential backoff with jitter and honour
  ``Retry-After`` (a ``Retry-After`` above 60 s raises at once instead). GET/HEAD/PUT/DELETE, and every request that carries an
  ``Idempotency-Key``, are retried on 408/429/500/502/503/504 and on connection
  failures. The generated client sends a fresh UUIDv4 key with every POST the server
  accepts one for (or the caller's ``idempotency_key=``) and reuses it across retries
  to avoid duplicate work. Replaying ``POST /v1/runs`` returns the existing run in
  its current state. Its status may have changed since the first attempt.
  A keyed request that gets 409 with ``Retry-After`` (the first attempt still
  running) is retried too. Other POSTs are retried only on 429 and when the
  connection failed before anything was sent. A 429 ``queue_limit`` (the
  workspace's queued-jobs cap) is never retried: it raises
  :class:`grad.QueueLimitError` at once.
* Redirects are never followed: grad-server does not redirect, so any 3xx raises
  :class:`grad.UnexpectedRedirectError` and the credentials stay with the API origin.
* Every request carries ``User-Agent: grad-python/<version>`` and an
  ``x-request-id`` (kept across retries); errors quote the id the server echoed.
"""

from __future__ import annotations

import json
import random
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import IO, Any

import httpx

from ._login import CliLogin
from ._config import ResolvedConfig, is_loopback
from ._errors import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    GradAPIError,
    GradConfigError,
    InvalidResponseError,
    error_from_response,
    parse_retry_after,
)
from ._version import __version__

USER_AGENT = f"grad-python/{__version__}"
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE", "OPTIONS"})
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
# Failures before any byte of the request left: retrying is safe for every method.
NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_CHUNK = 64 * 1024


@dataclass
class Clock:
    """Time source for retries and waits; tests inject a fake one."""

    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    random: Callable[[], float] = random.random


@dataclass(frozen=True)
class RetryPolicy:
    """Retry tuning. ``max_retries`` counts retries after the first attempt."""

    max_retries: int = 2
    initial_backoff: float = 0.5
    max_backoff: float = 8.0
    max_retry_after: float = 60.0


def encode_query(query: Mapping[str, Any] | None) -> str:
    """Encode query params: ``None`` dropped, booleans as ``true``/``false``, lists repeated."""
    if not query:
        return ""
    pairs: list[tuple[str, str]] = []
    for key, value in query.items():
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, bool):
                pairs.append((key, "true" if item else "false"))
            else:
                pairs.append((key, str(item)))
    return urllib.parse.urlencode(pairs)


def new_idempotency_key() -> str:
    """A UUIDv4 for the ``Idempotency-Key`` header (one per logical call)."""
    return str(uuid.uuid4())


def quote_path_param(value: Any, name: str) -> str:
    """Percent-encode one path segment; reject empty, ``.`` and ``..`` values."""
    text = str(value)
    if text in ("", ".", ".."):
        raise ValueError(f"Invalid {name} {value!r}: path parameters must be non-empty and not '.' or '..'.")
    return urllib.parse.quote(text, safe="@")


def _is_json(headers: Mapping[str, str]) -> bool:
    ctype = headers.get("content-type", "")
    return not ctype or "json" in ctype


def _problem_code(body: bytes) -> str | None:
    """The problem+json ``code`` of an error body, if it has one."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    code = parsed.get("code") if isinstance(parsed, dict) else None
    return code if isinstance(code, str) else None


def _new_request_id() -> str:
    return f"req_{uuid.uuid4().hex}"


def _chunks(fileobj: IO[bytes]) -> Iterator[bytes]:
    while block := fileobj.read(_CHUNK):
        yield block


CLOUD_HOST = "api.gradiated.com"

SELF_HOSTED_KEEPALIVE = 4.0
"""Seconds an idle connection to a self-hosted server stays pooled: below grad-server's (Node's)
5 s keep-alive, so a pooled connection is never reused just as the server closes it."""

CLOUD_KEEPALIVE = 235.0
"""Seconds an idle connection to Gradiated Cloud stays pooled, so a router called now and then
keeps a warm connection instead of paying a new TLS handshake. Cloud's load balancer closes idle
connections after 660 s; this stays below the shortest common idle timeout on the client's own
path too (Azure's NAT and load balancers drop idle flows after 4 minutes, silently)."""


def idle_keepalive(base_url: str) -> float:
    """How long idle connections to ``base_url`` stay pooled."""
    host = urllib.parse.urlsplit(base_url).hostname
    return CLOUD_KEEPALIVE if host == CLOUD_HOST else SELF_HOSTED_KEEPALIVE


class PollExpired(TimeoutError):
    """The enclosing wait ran out of time during a request or retry."""


class PollWriteResponseError(APIConnectionError):
    """The server acknowledged a write but its response body was lost."""


class Transport:
    """The policy layer over one pooled ``httpx.Client``."""

    def __init__(
        self,
        config: ResolvedConfig,
        *,
        timeout: float = 60.0,
        retry: RetryPolicy | None = None,
        clock: Clock | None = None,
        http_transport: httpx.BaseTransport | None = None,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        from .deployed import Slots

        self._poll_slots = Slots()
        self._poll_deadline: ContextVar[tuple[float | None, bool, bool] | None] = ContextVar("poll_deadline", default=None)
        self.config = config
        self._login = CliLogin(config.base_url, config.profile, config.login_session) if config.login_session else None
        self.base_url = config.base_url
        self.timeout = timeout
        self.retry = retry or RetryPolicy()
        self.clock = clock or Clock()
        self._default_headers = dict(default_headers or {})
        # A timed request may only interrupt a socket it owns exclusively.
        self.http = httpx.Client(
            http1=True,
            http2=False,
            transport=http_transport,
            follow_redirects=False,
            limits=httpx.Limits(keepalive_expiry=idle_keepalive(self.base_url)),
        )

    @contextmanager
    def poll_deadline(self, deadline: float | None, *, retry: bool = True, live_poll: bool = False) -> Iterator[None]:
        """Scope a wait to this caller, including retries through the generated client."""
        token = self._poll_deadline.set((deadline, retry, live_poll))
        try:
            yield
        finally:
            self._poll_deadline.reset(token)

    def _retry_sleep(self, delay: float, deadline: float | None) -> None:
        if deadline is not None:
            remaining = deadline - self.clock.monotonic()
            if remaining <= 0:
                raise PollExpired
            delay = min(delay, remaining)
        self.clock.sleep(delay)

    def close(self) -> None:
        """Close pooled connections."""
        self.http.close()

    def url(self, path: str, query: Mapping[str, Any] | None = None) -> str:
        """Absolute URL for an API path (or pass an absolute URL through)."""
        base = path if path.startswith(("http://", "https://")) else f"{self.base_url}{path}"
        encoded = encode_query(query)
        if not encoded:
            return base
        return f"{base}{'&' if '?' in base else '?'}{encoded}"

    def _headers(
        self,
        *,
        accept: str,
        content_type: str | None,
        extra: Mapping[str, str] | None,
        auth: bool,
    ) -> dict[str, str]:
        out = {"User-Agent": USER_AGENT, "Accept": accept, "Accept-Encoding": "identity", "x-request-id": _new_request_id()}
        out.update(self._default_headers)
        if content_type:
            out["Content-Type"] = content_type
        if auth and self.config.api_key:
            out["Authorization"] = f"Bearer {self.config.api_key}"
        if extra:
            out.update(extra)
        return out

    def _retry_status(self, method: str, status: int, attempt: int, *, keyed: bool, retry_after: float | None) -> bool:
        if attempt >= self.retry.max_retries:
            return False
        if retry_after is not None and retry_after > self.retry.max_retry_after:
            # The server asks for a longer wait than a call should block: raise (with retry_after).
            return False
        if status == 409:
            # The first attempt with this Idempotency-Key is still running server-side.
            return keyed and retry_after is not None
        if status not in RETRY_STATUSES:
            return False
        return keyed or method in IDEMPOTENT_METHODS or status == 429

    def _retry_failure(self, method: str, exc: httpx.TransportError | httpx.DecodingError, attempt: int, *, keyed: bool) -> bool:
        if attempt >= self.retry.max_retries:
            return False
        return isinstance(exc, NOT_SENT) or keyed or method in IDEMPOTENT_METHODS

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        base: float = min(self.retry.max_backoff, self.retry.initial_backoff * (2.0**attempt))
        return base * (0.5 + self.clock.random() / 2)

    def connection_error(self, method: str, url: str, exc: BaseException) -> APIConnectionError:
        """The typed error for a network failure of ``method url``."""
        where = f"{method} {url}"
        if isinstance(exc, httpx.TimeoutException):
            return APITimeoutError(
                f"Request timed out ({where}): no response within the timeout. Pass timeout= to Grad(...) for slower networks.",
                method=method,
                url=url,
                cause=exc,
            )
        if is_loopback(self.base_url):
            hint = "Is grad running? Start locally with `grad --profile local ui --no-open` or set GRADIATED_BASE_URL."
        else:
            hint = "Check GRADIATED_BASE_URL (or Grad(base_url=...)); for a local stack run `grad --profile local ui --no-open`."
        return APIConnectionError(
            f"Cannot reach grad-server at {self.base_url} ({where}): {type(exc).__name__}: {exc}. {hint}",
            method=method,
            url=url,
            cause=exc,
        )

    def _api_error(self, method: str, url: str, resp: httpx.Response, body: bytes) -> GradAPIError:
        if 300 <= resp.status_code < 400:
            target = resp.headers.get("location", "")
            detail = (
                f"Refusing to follow HTTP {resp.status_code} to {target or 'an unknown location'}: grad-server never redirects, "
                "and the SDK does not send your API key anywhere else. Set base_url to the final URL."
            )
            body = json.dumps({"code": "unexpected_redirect", "title": "Unexpected redirect", "detail": detail}).encode()
        hint = None
        if resp.status_code == 401 and not self.config.api_key and not self._login:
            hint = "No API key was sent: set GRADIATED_API_KEY or pass Grad(api_key=...)."
        return error_from_response(status=resp.status_code, headers=resp.headers, body=body, method=method, url=url, hint=hint)

    def uses_training_login(self, headers: Mapping[str, str] | None = None) -> bool:
        effective = self._default_headers if headers is None else headers
        return self._login is not None and not any(name.lower() == "authorization" for name in effective)

    def _login_for(self, url: str, headers: Mapping[str, str]) -> CliLogin | None:
        if not url.startswith(self.base_url + "/") or not self.uses_training_login(headers):
            return None
        if url.startswith((self.base_url + "/api/", self.base_url + "/v1/systemone")):
            raise GradConfigError("Inference and workspace operations require a workspace API key. Set GRADIATED_API_KEY.")
        return self._login

    def _poll_request(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float, deadline: float,
        login: CliLogin | None, token: str, replay: bool, streaming: bool,
    ) -> httpx.Response:
        """Bound a poll through its body, or through headers for a live event stream."""
        from .deployed import timed_request

        write_response: httpx.Response | None = None

        def on_headers(resp: httpx.Response) -> bool:
            nonlocal write_response
            if method == "POST":
                write_response = resp
            # The worker may see headers even if the body outlasts the poll.
            if resp.status_code != 401 or login is None:
                return False
            login.reject(token)
            return replay

        started = time.monotonic()
        remaining = deadline - self.clock.monotonic()
        if remaining <= 0:
            raise PollExpired
        # Score submissions are the only poll writes. Once admitted, give
        # the batch its normal HTTP timeout. Login and retries still use
        # the original wait deadline, including after a 401.
        try:
            response, _ = timed_request(
                self.http, method, url, headers=headers, content=body, stream_success=streaming,
                deadline=started + remaining, slots=self._poll_slots,
                attempt_timeout=timeout if method == "POST" else min(timeout, remaining), on_headers=on_headers,
            )
        except (httpx.TransportError, httpx.DecodingError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError) and (time.monotonic() >= started + remaining or self.clock.monotonic() >= deadline):
                raise PollExpired from exc
            if write_response is not None:
                if not write_response.is_success:
                    return httpx.Response(write_response.status_code, headers=write_response.headers, content=b"", request=write_response.request)
                # Retrying the send here could submit an accepted score batch twice.
                raise PollWriteResponseError("Lost the response to an acknowledged write.", method=method, url=url, cause=exc) from exc
            if isinstance(exc, TimeoutError):
                raise httpx.TimeoutException(str(exc)) from exc
            raise
        return response

    def _execute(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
        body: bytes | None = None,
        fileobj: IO[bytes] | None = None,
        auth: bool = True,
        streaming: bool = False,
    ) -> httpx.Response:
        """Send with retries; return the streaming 2xx response (the caller reads or closes it)."""
        scope = self._poll_deadline.get() if fileobj is None else None
        deadline, retry, live_poll = scope or (None, True, False)
        if deadline == float("inf"):
            deadline = None  # An unbounded wait only needs the usual HTTP timeouts.
        keyed = any(name.lower() == "idempotency-key" for name in headers)
        start = fileobj.tell() if fileobj is not None and fileobj.seekable() else None
        login = self._login_for(url, headers) if auth else None
        rejected: str | None = None
        token = ""
        attempt = 0
        while True:
            if login:
                if deadline is None:
                    token = login.token(rejected)
                else:
                    remaining = deadline - self.clock.monotonic()
                    if remaining <= 0:
                        raise PollExpired
                    try:
                        token = login.token(rejected, deadline=time.monotonic() + remaining)
                    except TimeoutError as exc:
                        raise PollExpired from exc
                headers["Authorization"] = f"Bearer {token}"
            content: bytes | Iterator[bytes] | None = body
            if fileobj is not None:
                if start is not None:
                    fileobj.seek(start)
                content = _chunks(fileobj)
            replayable = fileobj is None or start is not None
            try:
                if deadline is None:
                    request = self.http.build_request(method, url, headers=headers, content=content, timeout=httpx.Timeout(timeout))
                    resp = self.http.send(request, stream=True)
                else:
                    resp = self._poll_request(
                        method, url, headers, body, timeout, deadline, login, token, replayable and rejected is None, streaming,
                    )
            except (httpx.TransportError, httpx.DecodingError) as exc:
                # Retry the first corrupt live status or event poll even with
                # zero transport retries. Never restart this budget in the wait loop.
                recover_poll = live_poll and method == "GET" and attempt == 0 and isinstance(exc, httpx.DecodingError)
                if retry and replayable and (recover_poll or self._retry_failure(method, exc, attempt, keyed=keyed)):
                    self._retry_sleep(self._backoff(attempt, None), deadline)
                    attempt += 1
                    continue
                if isinstance(exc, httpx.DecodingError):
                    message = f"Could not decode the response to {method} {url}."
                    raise InvalidResponseError(message, method=method, url=url, status=None, request_id=None) from exc
                raise self.connection_error(method, url, exc) from exc
            if resp.is_success:
                return resp
            try:
                if resp.status_code == 401 and login:
                    if deadline is None:  # Timed polls already invalidated it on headers.
                        login.reject(token)
                    if not retry:
                        # Single-attempt snapshots invalidate the grant on headers.
                        # Leave renewal to the next regular request.
                        raise PollExpired
                    if replayable and rejected is None:
                        rejected = token
                        continue
                data = resp.read()
            except (httpx.TransportError, httpx.DecodingError):
                data = b""
            finally:
                resp.close()
            retry_after = parse_retry_after(resp.headers.get("retry-after"))
            if (
                retry
                and replayable
                and not (resp.status_code == 429 and _problem_code(data) == "queue_limit")
                and self._retry_status(method, resp.status_code, attempt, keyed=keyed, retry_after=retry_after)
            ):
                self._retry_sleep(self._backoff(attempt, retry_after), deadline)
                attempt += 1
                continue
            raise self._api_error(method, url, resp, data)

    def _read(self, method: str, url: str, resp: httpx.Response) -> bytes:
        try:
            return resp.read()
        except httpx.TransportError as exc:
            raise self.connection_error(method, url, exc) from exc
        finally:
            resp.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, Any] | None = None,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        auth: bool = True,
    ) -> Any:
        """Send a JSON request and return the decoded JSON body (``None`` when empty).

        ``auth=False`` sends no API key (a presigned URL is its own credential) and always
        decodes the response body as JSON regardless of ``Content-Type`` (e.g. S3 ``result_url``
        spills served as ``application/octet-stream``).
        """
        url = self.url(path, query)
        body = None if json_body is None else json.dumps(json_body, separators=(",", ":"), allow_nan=False).encode()
        hdrs = self._headers(
            accept="application/json",
            content_type="application/json" if body is not None else None,
            extra=headers,
            auth=auth,
        )
        resp = self._execute(method, url, headers=hdrs, timeout=timeout or self.timeout, body=body, auth=auth)
        data = self._read(method, url, resp)
        if not data.strip() or resp.status_code in (204, 205):
            return None
        if auth and not _is_json(resp.headers):
            ctype = resp.headers.get("content-type", "").lower()
            if "octet-stream" not in ctype:
                return data
        try:
            return json.loads(data.decode("utf-8-sig"))
        except ValueError:
            snippet = " ".join(data.decode("utf-8", errors="replace").split())[:200]
            raise InvalidResponseError(
                f"Expected JSON from {method} {url} (HTTP {resp.status_code}, content-type "
                f"{resp.headers.get('content-type', 'unknown')!r}) but got: {snippet!r}. Is base_url pointing at grad-server?",
                method=method,
                url=url,
                status=resp.status_code,
                request_id=resp.headers.get("x-request-id"),
            ) from None

    def stream(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, Any] | None = None,
        accept: str = "application/octet-stream",
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """Open a streaming response (2xx only). The caller must read or close it."""
        url = self.url(path, query)
        hdrs = self._headers(accept=accept, content_type=None, extra=headers, auth=True)
        return self._execute(method, url, headers=hdrs, timeout=timeout or self.timeout, streaming=True)

    def upload(
        self,
        url: str,
        fileobj: IO[bytes],
        *,
        length: int,
        headers: Mapping[str, str] | None = None,
        method: str = "PUT",
        timeout: float | None = None,
    ) -> None:
        """Stream a file to a (pre)signed upload URL. No API key is sent: the URL is the credential."""
        target = self.url(url)
        hdrs = self._headers(accept="*/*", content_type="application/octet-stream", extra=headers, auth=False)
        hdrs["Content-Length"] = str(length)
        self._read(method, target, self._execute(method, target, headers=hdrs, timeout=timeout or self.timeout, fileobj=fileobj, auth=False))


# --------------------------------------------------------------------------------------
# Server-Sent Events
# --------------------------------------------------------------------------------------


@dataclass
class ServerSentEvent:
    """One dispatched SSE event."""

    event: str
    data: str
    id: str | None
    retry: int | None


class SSEDecoder:
    """Line-oriented SSE decoder following the WHATWG event-stream rules."""

    def __init__(self) -> None:
        self._event = ""
        self._data: list[str] = []
        self._id: str | None = None
        self._retry: int | None = None
        self.last_event_id: str | None = None

    def feed(self, line: str) -> ServerSentEvent | None:
        """Process one line; return an event when a blank line dispatches it."""
        if line == "":
            if not self._data and not self._event:
                self._retry = None
                return None
            event = ServerSentEvent(self._event or "message", "\n".join(self._data), self._id, self._retry)
            if self._id is not None:
                self.last_event_id = self._id
            self._event, self._data, self._retry = "", [], None
            return event
        if line.startswith(":"):
            return None
        name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if name == "event":
            self._event = value
        elif name == "data":
            self._data.append(value)
        elif name == "id":
            if "\x00" not in value:
                self._id = value
        elif name == "retry":
            if value.isdigit():
                self._retry = int(value)
        return None


def iter_sse(lines: Iterator[str], decoder: SSEDecoder | None = None) -> Iterator[ServerSentEvent]:
    """Decode an iterator of lines into events."""
    dec = decoder or SSEDecoder()
    for line in lines:
        event = dec.feed(line)
        if event is not None:
            yield event
