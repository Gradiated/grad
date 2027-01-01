"""grad-server trainer worker: protocol v1 client (``grad.trainer-protocol/1``).

The worker claims ``train`` and ``import`` jobs (GRAD_WORKER_KINDS narrows that; ``eval`` jobs run on
``grad-server worker --kinds eval``), keeps the lease alive from a
background heartbeat thread, moves weights through upload tickets (presigned
S3 PUTs or the server's streaming blob proxy), and finishes every attempt with
``/complete`` so the server can bill it.

Every worker write is keyed by ``(job, attempt, seq|step)`` on the server, so
the client simply re-sends a request whose response was lost (connection reset,
timeout, 5xx): the replay is stored once.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import http.client
import importlib.util
import ipaddress
import json
import math
import os
import random
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import SimpleQueue
from typing import Any, BinaryIO, Callable, Iterator, Mapping, Sequence, TypeVar

import duckdb
import pyarrow as pa

from . import artifact_import
from . import bulk_import
from . import dataset_jobs
from . import limits, logs, prewarm
from . import import_runner as connector_import_runner
from .bundles import MAX_UPLOAD_BYTES, BundleInfo, bundle_directory, extract_bundle
from .errors import GPUOutOfMemoryError, InvalidManifestError, SourceUnavailableError
from .gpu import ALLOC_CONF, release_gpu_memory
from .loggers import Loggers
from .recipes import V0_RECIPES, RecipeRunner, get_recipe_runner
from .parts import Part, PartWriter, validate_part
from .records import MergedDataset
from .sources import redact
from .runner_types import BaseArtifact, Budget, ResumeState, RunCallbacks
from .telemetry import WorkerTelemetry, recording_setup, setup_step, setup_summary

PROTOCOL_VERSION = "grad.trainer-protocol/1"
JOB_KINDS = ("train", "import", "trainer", "dataset")
#: Setup steps of a train job that only download (CPU and network), so the kernel prewarm goes on.
_PREWARM_SETUP_STEPS = frozenset({"dataset", "resume", "base_artifact", "model_download"})
#: What this worker supports beyond the base protocol, sent on every claim: grad-server hands
#: provider syncs (merge syncs pinned to a dataset version), dataset jobs (which honor a
#: sync's provider snapshot and pending rows) and exports (which honor ``include_raw``) only to
#: workers that declare them, so an older worker never runs them.
CAPABILITIES = ("source_merge_sync", "export_include_raw", "dataset_provider_snapshots", "encoder_trainer_v1")
T = TypeVar("T")
_CHUNK = 1024 * 1024
#: How long a finished attempt retries a request grad-server doesn't answer (an upload ticket,
#: the artifact PUT, /complete: see ``TrainerWorker._until_answered``), counted from the first
#: failure, before it hands the attempt back (``worker_error``) and frees the GPU for the next
#: job. Long enough to ride out an API restart or a storage blip; short enough that a server
#: bug that refuses one payload can't hold a GPU for good. Little is lost: the run's last
#: checkpoint is already in, so the next attempt resumes there and only re-exports.
UNANSWERED_GIVE_UP_S = 30 * 60.0
#: A hand-back waits at most this long for the step report in flight: the hand-back carries the
#: attempt's tokens itself, and a hung tracker call must not keep a reclaimed or hung worker up.
_HAND_BACK_SETTLE_S = 10.0


def _log(message: str, level: str = "info", **fields: Any) -> None:
    logs.log(level, message, **fields)


_JOB_LOCK = ".grad-job.lock"


def _hold_job_dir(job_dir: Path) -> BinaryIO:
    """Locks ``job_dir`` for this process's lifetime (the OS drops it when the process dies)."""
    lock = (job_dir / _JOB_LOCK).open("wb")
    fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def sweep_stale_job_dirs(workdir: Path) -> int:
    """Deletes job directories a killed worker left behind; returns how many.

    The workdir (an emptyDir in Helm) outlives a container restart, and a
    worker killed mid-job (an OOM kill, SIGKILL after the grace period) never
    reaches its cleanup, so a crash loop would fill the node's disk with
    downloads and bundles. A live job holds its directory's lock; any other
    worker sharing the workdir keeps its own.
    """
    removed = 0
    for lock_path in workdir.glob(f"*/{_JOB_LOCK}"):
        try:
            with lock_path.open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(lock_path.parent, ignore_errors=True)
                removed += 1
        except OSError:
            continue  # held by a live job (or already gone)
    if removed:
        _log(f"removed {removed} job directories left by a killed worker in {workdir}")
    return removed


def _log_traceback(what: str, level: str = "error", **fields: Any) -> None:
    """Log the exception being handled, with its stack (call inside ``except``)."""
    logs.log(level, what, exc=True, **fields)


# --- transport -------------------------------------------------------------------


class ServerError(Exception):
    """HTTP error from grad-server or object storage, parsed from problem+json."""

    def __init__(self, status: int, code: str, detail: str, url: str) -> None:
        super().__init__(f"HTTP {status} {code} from {url}: {detail}")
        self.status = status
        self.code = code
        self.detail = detail

    @property
    def transient(self) -> bool:
        return self.status == 429 or self.status >= 500


class PresignedUrlExpired(ServerError):
    """Storage refused a read plan's presigned URL (403): it outlived the credentials that
    signed it (EKS Pod Identity credentials last hours, the URLs up to 7 days). Another
    attempt claims a fresh plan, so this is transient."""

    @property
    def transient(self) -> bool:
        return True


class WorkerAuthError(ServerError):
    """The server rejected the worker key (401/403); retrying cannot help."""


class ServerUnreachable(Exception):
    """Connection-level failure (refused, DNS, timeout, a body cut short)."""

    transient = True


class _WorkerProxyHandler(urllib.request.ProxyHandler):
    def proxy_open(self, req, proxy, type):
        # urllib does not understand CIDRs in NO_PROXY. Check each destination,
        # including local storage rewrites, before attaching proxy credentials.
        host = (urllib.parse.urlsplit(req.full_url).hostname or "").rstrip(".")
        if host == "localhost" or host.endswith(".localhost"):
            return None
        try:
            # Direct Python callers may supply IPv4 shorthand such as 127.1.
            address = ipaddress.ip_address(host if ":" in host else socket.inet_aton(host))
        except (ValueError, OSError):
            pass
        else:
            if address.is_loopback:
                return None
            # Use urllib's proxy snapshot (lowercase no_proxy takes precedence).
            # Only compare literals, so hostnames still use urllib's matching
            # without a DNS lookup on a network that may require the proxy.
            for entry in self.proxies.get("no", "").split(","):
                if "/" not in entry:
                    continue
                try:
                    network = ipaddress.ip_network(entry.strip(), strict=False)
                except ValueError:
                    continue
                if address in network:
                    return None
        return super().proxy_open(req, proxy, type)


class _UploadHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    """Keep urllib's proxy and TLS handling, but charge the PUT body against the header wait."""

    def do_open(self, http_class, req, **kwargs):
        deadline = getattr(req, "upload_deadline", None)
        if deadline is None:
            return super().do_open(http_class, req, **kwargs)

        class UploadConnection(http_class):
            def _update_timeout(self):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("PUT deadline elapsed")
                self.timeout = min(self.timeout, remaining)
                if self.sock is not None:
                    self.sock.settimeout(self.timeout)

            def connect(self):
                self._update_timeout()
                super().connect()

            def send(self, data):
                if self.sock is None and self.auto_open:
                    self.connect()
                self._update_timeout()
                return super().send(data)

            def getresponse(self):
                self._update_timeout()
                return super().getresponse()

        return super().do_open(UploadConnection, req, **kwargs)


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def _parse_problem(status: int, body: bytes, url: str, *, from_server: bool = True) -> ServerError:
    code, detail = f"http_{status}", body.decode("utf-8", errors="replace")[:1000]
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            code = str(parsed.get("code") or code)
            detail = str(parsed.get("detail") or parsed.get("title") or detail)
    except ValueError:
        pass
    if 300 <= status < 400:
        code, detail = "redirect", "redirects are refused by the trainer worker"
    # Only grad-server's 401/403 is about the worker token; storage's (an expired or refused
    # presigned URL) fails the request like any other error.
    cls = WorkerAuthError if from_server and status in (401, 403) else ServerError
    return cls(status, code, detail or f"HTTP {status}", url)


def backoff_delays(base_s: float, cap_s: float) -> Any:
    """Exponential backoff with full jitter: base, 2·base, ... capped at cap."""
    delay = base_s
    while True:
        yield random.uniform(delay / 2, delay)
        delay = min(cap_s, delay * 2)


class FileToken:
    """GRAD_WORKER_TOKEN_FILE: the worker token, re-read on every request so a rotated
    token (a projected service-account token, a re-minted lease token) is picked up.
    Never logs or reprs the token itself."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._warned = False

    def __call__(self) -> str | None:
        try:
            token = self.path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            if not self._warned:
                self._warned = True
                _log(f"cannot read GRAD_WORKER_TOKEN_FILE {self.path}: {exc.strerror or exc}", "error")
            return None
        self._warned = False
        return token or None

    def __repr__(self) -> str:
        return f"FileToken({str(self.path)!r})"


TokenSource = Callable[[], "str | None"]


def worker_token_from_env(env: Mapping[str, str]) -> str | TokenSource | None:
    """GRAD_WORKER_TOKEN, else GRAD_WORKER_TOKEN_FILE (re-read per request), else the
    static key names (TRAINER_API_KEY, GRAD_API_KEY, GRADIATED_API_KEY)."""
    token = (env.get("GRAD_WORKER_TOKEN") or "").strip()
    if token:
        return token
    path = (env.get("GRAD_WORKER_TOKEN_FILE") or "").strip()
    if path:
        return FileToken(path)
    return env.get("TRAINER_API_KEY") or env.get("GRAD_API_KEY") or env.get("GRADIATED_API_KEY")


def _read_reply(response: Any, deadline: float | None) -> bytes:
    if deadline is None or not isinstance(response, http.client.HTTPResponse):
        return response.read()

    # urllib's timeout is per socket operation. Recalculate it after the
    # headers and before each body read, including for a trickling response.
    # CPython exposes the connection through the buffered SocketIO reader.
    sock = getattr(getattr(response.fp, "raw", None), "_sock", None)
    body = bytearray()
    while not response.isclosed():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("POST deadline elapsed")
        if sock is not None:
            sock.settimeout(min(sock.gettimeout() or remaining, remaining))
        chunk = response.read1(65536)
        if not chunk:
            if response.length:
                raise http.client.IncompleteRead(bytes(body), response.length)
            break
        body.extend(chunk)
    return bytes(body)


class ProtocolClient:
    """Stdlib HTTP client that never follows redirects and only sends the worker
    token to the grad-server origin."""

    def __init__(
        self,
        base_url: str,
        api_key: str | TokenSource | None,
        *,
        timeout_s: float = 60.0,
        retry_base_s: float = 0.5,
        retry_cap_s: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"Invalid grad-server URL {base_url!r}; expected http(s)://host[:port]."
            )
        self.base_url = base_url.rstrip("/")
        self._origin = (parsed.scheme, parsed.netloc.lower())
        self._token: TokenSource = api_key if callable(api_key) else (lambda: api_key)
        self._rotating = callable(api_key)
        self.timeout_s = timeout_s
        self.retry_base_s = retry_base_s
        self.retry_cap_s = retry_cap_s
        self.sleep = sleep
        # The current job's W3C traceparent: its requests join the trace that created it.
        self.traceparent: str | None = None
        self._opener = urllib.request.build_opener(_WorkerProxyHandler(), _UploadHandler, _RefuseRedirects)

    def resolve(self, url: str) -> str:
        """Absolute URLs pass through; server paths are joined to the base URL."""
        if urllib.parse.urlparse(url).scheme:
            return url
        return f"{self.base_url}/{url.lstrip('/')}"

    def _same_origin(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        return (parsed.scheme, parsed.netloc.lower()) == self._origin

    def shown(self, url: str) -> str:
        """``url`` as errors may quote it: errors reach the tenant (run and import errors), so
        never a query string (presigned credentials and signatures)."""
        return urllib.parse.urlparse(self.resolve(url))._replace(query="", fragment="").geturl()

    def _open(
        self,
        method: str,
        url: str,
        *,
        data: bytes | BinaryIO | Iterator[bytes] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        deadline: float | None = None,
        require_code_for: tuple[int, ...] = (),
    ) -> Any:
        full = self.resolve(url)
        same_origin = self._same_origin(full)
        token = self._token() if same_origin else None
        for retry_401 in (True, False):
            hdrs = dict(headers or {})
            if same_origin:
                if token:
                    hdrs["Authorization"] = f"Bearer {token}"
                if self.traceparent:
                    hdrs["traceparent"] = self.traceparent
            # Route only relative job requests, using the same token as the
            # Authorization header even when a file rotates on a 401 retry.
            destination = full
            if token and token.startswith("gradwr_") and url.startswith("/v1/trainer-jobs/"):
                destination = self.resolve("/v1/workers" + url.removeprefix("/v1"))
            shown = self.shown(destination)
            port = os.environ.get("GRAD_LOCAL_STORAGE_PORT")
            if port and not same_origin and full.startswith("http://seaweedfs:8333/"):
                # The signed Host must survive the native worker's loopback connection.
                hdrs["Host"] = "seaweedfs:8333"
                destination = full.replace("http://seaweedfs:8333/", f"http://127.0.0.1:{int(port)}/", 1)
            req = urllib.request.Request(destination, data=data, headers=hdrs, method=method)
            try:
                timeout = timeout_s or self.timeout_s
                if deadline is not None:
                    timeout = min(timeout, deadline - time.monotonic())
                    if timeout <= 0:
                        raise ServerUnreachable(f"{method} deadline elapsed")
                    if method == "PUT":
                        req.upload_deadline = deadline
                return self._opener.open(req, timeout=timeout)
            except urllib.error.HTTPError as exc:
                try:
                    with exc:
                        body = _read_reply(exc.fp, deadline) if same_origin else b""
                except (OSError, http.client.HTTPException) as error:
                    if exc.code in require_code_for:
                        raise ServerUnreachable(f"{shown}: incomplete HTTP {exc.code} problem") from error
                    # Other statuses are definitive even without their detail.
                    body = b""
                # A token file rotated between the read and the request: one retry
                # with the new token (a body stream cannot be re-sent).
                if exc.code == 401 and retry_401 and self._rotating and (data is None or isinstance(data, bytes)):
                    fresh = self._token()
                    if fresh and fresh != token:
                        token = fresh
                        continue
                raise _parse_problem(exc.code, body, shown, from_server=same_origin) from None
            except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
                raise ServerUnreachable(f"{shown}: {getattr(exc, 'reason', exc)}") from exc
        raise AssertionError("unreachable")  # pragma: no cover

    def post_json(
        self, path: str, payload: dict[str, Any], *, attempts: int = 1,
        timeout_s: float | None = None, deadline: float | None = None,
        require_code_for: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """POST JSON; retries connection errors (also a response cut off after the
        server committed), 429 and 5xx. A monotonic deadline limits the socket
        timeout on each attempt to the time left after earlier attempts and backoff."""
        body = json.dumps(payload).encode("utf-8")
        delays = backoff_delays(self.retry_base_s, self.retry_cap_s)
        for attempt in range(1, attempts + 1):
            try:
                with self._open(
                    "POST",
                    path,
                    data=body,
                    timeout_s=timeout_s,
                    deadline=deadline,
                    require_code_for=require_code_for,
                    headers={"Content-Type": "application/json"},
                ) as resp:
                    try:
                        raw = _read_reply(resp, deadline)
                    except (http.client.HTTPException, OSError) as exc:
                        raise ServerUnreachable(f"{path}: response lost ({exc!r})") from exc
                return json.loads(raw) if raw else {}
            except (ServerError, ServerUnreachable) as exc:
                retryable = isinstance(exc, ServerUnreachable) or exc.transient
                if not retryable or attempt == attempts:
                    raise
                delay = next(delays)
                if deadline is not None and time.monotonic() + delay >= deadline:
                    raise
                self.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def get_json(self, path: str) -> dict[str, Any]:
        with self._open("GET", path, headers={"Accept": "application/json"}) as resp:
            return json.loads(resp.read())

    def download_planned(self, url: str, dest: Path) -> None:
        """``download`` for a read plan's presigned URL: a 403 is ``PresignedUrlExpired``."""
        try:
            self.download(url, dest)
        except ServerError as exc:
            if exc.status == 403 and not isinstance(exc, WorkerAuthError) and not self._same_origin(self.resolve(url)):
                raise PresignedUrlExpired(exc.status, exc.code, "the read plan's URL expired; another attempt fetches a fresh plan", self.shown(url)) from exc
            raise

    def download(self, url: str, dest: Path, *, attempts: int = 5) -> None:
        """GET ``url`` into ``dest``. A connection that drops mid-body, or a body shorter than
        its Content-Length (which ``http.client`` reads as a clean end), is retried from the
        start like a refused connection."""
        delays = backoff_delays(self.retry_base_s, self.retry_cap_s)
        for attempt in range(1, attempts + 1):
            try:
                with self._open("GET", url) as resp, dest.open("wb") as out:
                    expected = resp.headers.get("Content-Length")
                    received = 0
                    while True:
                        try:
                            chunk = resp.read(_CHUNK)
                        except (http.client.HTTPException, OSError) as exc:
                            raise ServerUnreachable(f"{self.shown(url)}: download interrupted ({exc!r})") from exc
                        if not chunk:
                            break
                        out.write(chunk)
                        received += len(chunk)
                    if expected is not None and expected.isdigit() and received != int(expected):
                        raise ServerUnreachable(
                            f"{self.shown(url)}: download ended after {received} of {expected} bytes"
                        )
                return
            except (ServerError, ServerUnreachable) as exc:
                retryable = isinstance(exc, ServerUnreachable) or exc.transient
                if not retryable or attempt == attempts:
                    raise
                self.sleep(next(delays))

    def put_file(
        self, url: str, path: Path, headers: dict[str, str], *, attempts: int = 6, deadline: float | None = None
    ) -> None:
        """PUT a bundle; storage throttling (S3 503 SlowDown) and resets back off about 15 s
        in all before this gives up (a checkpoint is then skipped; a final bundle gets a new
        ticket and tries again, see ``TrainerWorker._until_answered``)."""
        delays = backoff_delays(self.retry_base_s, self.retry_cap_s)
        size = path.stat().st_size

        def chunks(fh: BinaryIO) -> Iterator[bytes]:
            while chunk := fh.read(256 * 1024):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("PUT deadline elapsed")
                yield chunk

        for attempt in range(1, attempts + 1):
            hdrs = {"Content-Type": "application/octet-stream", **headers}
            hdrs["Content-Length"] = str(size)
            try:
                with (
                    path.open("rb") as fh,
                    self._open(
                        "PUT", url, data=fh if deadline is None else chunks(fh), headers=hdrs, deadline=deadline
                    ) as resp,
                ):
                    _read_reply(resp, deadline)
                return
            except (ServerError, ServerUnreachable) as exc:
                retryable = isinstance(exc, ServerUnreachable) or exc.transient
                if not retryable or attempt == attempts:
                    raise
                self.sleep(next(delays))


# --- job execution -------------------------------------------------------------


class LeaseLost(Exception):
    """Another claim owns the job now; this attempt must not complete."""


class _HandBack(Exception):
    """The worker's compute is going away: hand the attempt back now (``compute_reclaimed``)."""


class _Unanswered(Exception):
    """grad-server didn't take a finished attempt's request for ``UNANSWERED_GIVE_UP_S``."""


class _StopImport(Exception):
    pass


class BundleTooLarge(ValueError):
    """A bundle over grad-server's per-upload cap; retrying can't help."""


@dataclass
class _PendingCheckpoint:
    step: int
    score: float | None
    info: BundleInfo
    metadata: dict[str, Any]
    reason: str


@dataclass
class _JobState:
    job_id: str
    attempt: int
    kind: str = "train"
    stop: threading.Event = field(default_factory=threading.Event)
    stop_reason: str | None = None
    lease_lost: bool = False
    auth_error: WorkerAuthError | None = None
    max_tokens: int = 0
    final_status: str = "failed"
    # Lifecycle: the phase last reported (and when), log line numbering, step/checkpoint timing.
    phase: str | None = None
    phase_at: float | None = None
    step: int = 0
    notes: int = 0
    last_step_at: float | None = None
    step_seconds: float | None = None
    checkpoint_started: float | None = None
    checkpoint_seconds: float | None = None
    checkpoint_warning_sent: bool = False
    pending_checkpoint: _PendingCheckpoint | None = None
    # Setup up to the first training step (telemetry.setup_step seconds), reported once.
    setup: dict[str, float] | None = None
    setup_started: float | None = None
    setup_notice_phase: str | None = None
    setup_notice_at: float | None = None
    setup_notice_count: int = 0
    triton_cache_cold: bool = False
    triton_shared_writes: bool = False  # a prewarm was writing to the cache at the last tick
    # Triton cache entries when the first step started: more later means it is compiling kernels.
    triton_entries: int | None = None
    setup_progress: "_SetupProgress | None" = None
    # The step report in flight (sent while the next step trains).
    progress: Future[dict[str, Any]] | None = None
    tracker_logged: threading.Event = field(default_factory=threading.Event)
    reports: SimpleQueue[tuple[dict[str, Any], Future[dict[str, Any]]] | None] = field(default_factory=SimpleQueue)
    # Per attempt, owned by the single reporting thread until completion.
    pending_metrics: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=64))
    # Monotonic deadline shared by checkpointing and shutdown cleanup.
    reclaim_deadline: float | None = None
    emergency: bool = False
    handed_back: bool = False
    hand_back_done: threading.Event = field(default_factory=threading.Event)
    # A /complete is being sent: the reclaim deadline no longer hands it back.
    completing: bool = False

    # Single-use latch. A Python signal handler can reenter the worker's
    # RLock, so setup and hand-back must compete in one nonblocking operation.
    _setup_gate: threading.Lock = field(default_factory=threading.Lock, init=False)
    returned_before_setup: bool = field(default=False, init=False)

    def begin_setup(self) -> None:
        started = time.monotonic()
        if self.lease_lost or not self._setup_gate.acquire(blocking=False):
            raise LeaseLost()
        self.setup_started = started

    def mark_handed_back(self) -> None:
        self.returned_before_setup = self._setup_gate.acquire(blocking=False)
        # The runner can unwind before the background /complete even starts.
        self.final_status = "abandoned"
        self.handed_back = True

    def request_stop(self, reason: str) -> None:
        # A budget stop still allows publishing the adapter. A later
        # cancellation withdraws that permission, including during replay.
        if self.stop_reason is None or (
            reason == "cancelled" and self.stop_reason in ("budget", "insufficient_balance")
        ):
            self.stop_reason = reason
        self.stop.set()


_MAX_SETUP_NOTICES = 10


def _triton_installed() -> bool:
    return importlib.util.find_spec("triton") is not None


def _triton_entries() -> int | None:
    """Entries in Triton's kernel cache; None when it cannot be read (never fails setup)."""
    return prewarm.cache_entries(prewarm.triton_cache_dir())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class _Heartbeat(threading.Thread):
    def __init__(
        self, worker: "TrainerWorker", state: _JobState, interval_s: float
    ) -> None:
        super().__init__(name=f"heartbeat-{state.job_id}", daemon=True)
        self.worker = worker
        self.state = state
        self.interval_s = interval_s
        self.done = threading.Event()

    def run(self) -> None:
        wait = self.interval_s
        while not self.done.wait(wait):
            # After a failure, retry fast (1-5 s) instead of a full interval, so
            # the lease is renewed as soon as the server is back.
            wait = min(self.interval_s, random.uniform(1.0, 5.0))
            try:
                resp = self.worker.client.post_json(
                    f"/v1/trainer-jobs/{self.state.job_id}/heartbeat",
                    {
                        "worker_id": self.worker.worker_id,
                        "attempt": self.state.attempt,
                        "lease_seconds": self.worker.lease_seconds,
                        "stats": self.worker.telemetry.heartbeat_stats(),
                    },
                )
            except WorkerAuthError as exc:
                self.state.auth_error = exc
                self.state.request_stop("auth")
                return
            except ServerError as exc:
                if exc.status in (404, 409):
                    _log(f"lease lost for {self.state.job_id}: {exc.detail}", "warn", code=exc.code)
                    self.state.lease_lost = True
                    self.state.request_stop("lease_lost")
                    return
                _log(f"heartbeat failed ({exc}); retrying", "warn", status=exc.status, code=exc.code)
                continue
            except ServerUnreachable as exc:
                _log(f"heartbeat failed ({exc}); retrying", "warn")
                continue
            wait = self.interval_s
            if resp.get("should_stop"):
                self.state.request_stop(str(resp.get("stop_reason") or "cancelled"))
            idle = self.worker._stalled(self.state)
            if idle is not None:
                self.worker._abandon_stalled(self.state, idle)
                return


class _SetupProgress(threading.Thread):
    """Emits best-effort setup progress log events off the lease-renewal thread."""

    def __init__(self, worker: "TrainerWorker", state: _JobState) -> None:
        super().__init__(name=f"setup-progress-{state.job_id}", daemon=True)
        self.worker = worker
        self.state = state
        self.done = threading.Event()
        self.wake = threading.Event()

    def signal(self) -> None:
        self.wake.set()

    def stop(self) -> None:
        self.done.set()
        self.wake.set()

    def run(self) -> None:
        while not self.done.is_set():
            self.wake.clear()
            if self.done.is_set():
                return
            wait = self.worker._next_setup_notice_wait(self.state, time.monotonic())
            if wait is None:
                self.wake.wait()
                continue
            if wait > 0:
                self.wake.wait(wait)
                continue
            try:
                self.worker._maybe_report_setup_progress(self.state, time.monotonic())
            except WorkerAuthError as exc:
                self.state.auth_error = exc
                self.state.request_stop("auth")
                return
            except Exception as exc:
                _log(f"setup progress notice failed ({exc})", "warn")
                self.wake.wait(self.worker.setup_progress_interval_s)


class TrainerWorker:
    """Claims jobs from grad-server and runs them through the recipe-runner seam."""

    def __init__(
        self,
        *,
        server_url: str,
        api_key: str | TokenSource | None = None,
        worker_id: str | None = None,
        lease_seconds: int = 180,
        poll_interval_s: float = 1.0,
        workdir: str | os.PathLike[str] | None = None,
        recipe_runner_factory: Callable[[str], RecipeRunner] = get_recipe_runner,
        import_runner: Any = connector_import_runner,
        recipes: list[str] | None = None,
        heartbeat_interval_s: float | None = None,
        client: ProtocolClient | None = None,
        complete_attempts: int = 8,
        kinds: Sequence[str] = JOB_KINDS,
        telemetry: WorkerTelemetry | None = None,
        reclaim_grace_s: float = 25.0,
        termination_notice: str | None = None,
        gpu: dict[str, Any] | None | bool = True,
        stall_min_s: float = 1800.0,
        max_jobs: int | None = None,
        setup_notice_s: float = 15.0,
        setup_progress_interval_s: float = 30.0,
        prewarm_kernels: bool = False,
    ) -> None:
        unknown = sorted(set(kinds) - set(JOB_KINDS))
        if not kinds or unknown:
            hint = (
                " Eval jobs run on the grad-server image: `grad-server worker --kinds eval`."
                if "eval" in unknown
                else ""
            )
            raise ValueError(
                f"Job kinds must be a non-empty subset of {', '.join(JOB_KINDS)}; got {list(kinds)}.{hint}"
            )
        # Dataset jobs (folds) run where imports run: a CPU worker of the import pool.
        wanted = {*kinds, *(["dataset"] if "import" in kinds else [])}
        self.kinds = [k for k in JOB_KINDS if k in wanted]
        self.client = client or ProtocolClient(server_url, api_key)
        # The lease belongs to this process, not to the configured name: a
        # restarted container keeps its GRAD_WORKER_ID (a pod name), and must
        # take a new, billed attempt instead of re-entering its own (r8 B6/B7).
        base = worker_id or f"trainer-{socket.gethostname()}-{os.getpid()}"
        self.worker_id = f"{base[:150]}-{secrets.token_hex(3)}"
        logs.set_worker(worker_id=self.worker_id)
        self.lease_seconds = lease_seconds
        self.poll_interval_s = poll_interval_s
        self.workdir = (
            Path(workdir) if workdir else Path(tempfile.gettempdir()) / "grad-trainer"
        )
        self.recipe_runner_factory = recipe_runner_factory
        self.import_runner = import_runner
        self.recipes = recipes if recipes is not None else sorted(V0_RECIPES)
        self.heartbeat_interval_s = heartbeat_interval_s or max(1.0, lease_seconds / 3)
        self.complete_attempts = complete_attempts
        self.telemetry = telemetry or WorkerTelemetry()
        self.reclaim_grace_s = reclaim_grace_s
        if termination_notice not in (None, "aws"):
            raise ValueError(
                f"Unknown termination notice source {termination_notice!r}; supported: aws."
            )
        self.termination_notice = termination_notice
        # True: detect with nvidia-smi on first claim; a dict or None: use as given.
        self.device_caps: list[str] = []
        self._gpu: dict[str, Any] | None | bool = gpu
        # A training step this much past the run's pace (at least stall_min_s) is hung.
        self.stall_min_s = stall_min_s
        self.setup_notice_s = setup_notice_s
        self.setup_progress_interval_s = max(0.05, setup_progress_interval_s)
        if max_jobs is not None and max_jobs < 0:
            raise ValueError(f"max_jobs must be >= 0; got {max_jobs}")
        self.max_jobs: int | None = max_jobs if max_jobs else None
        self._exit: Callable[[int], None] = os._exit
        self._shutdown = threading.Event()
        self._current: _JobState | None = None
        # Reentrant: the SIGTERM handler takes it on the training thread, which may hold it.
        self._lock = threading.RLock()
        # Steps shorter than this report in the background (see _report_step).
        self.background_report_max_step_s = 10.0
        self.give_up_s = UNANSWERED_GIVE_UP_S
        # Compile GPU kernels in the background while idle (see prewarm.py).
        self.prewarm_kernels = prewarm_kernels
        self.prewarm_device: str | None = None  # the CUDA target configure_device selected
        self._compute_fd: int | None = None
        self._prewarm: prewarm.Prewarm | None = None
        self._prewarm_lock = threading.Lock()
        self._prewarm_resume = False  # a job stopped it part way: start it again once idle
        self._prewarm_stuck: prewarm.Prewarm | None = None  # stopped, but had not exited yet

    # -- public API ---------------------------------------------------------

    def request_shutdown(self, grace_s: float | None = None) -> None:
        """The worker's compute is going away (SIGTERM, a termination notice): stop
        claiming and save the running job if a checkpoint fits ``grace_s`` (default
        GRAD_RECLAIM_GRACE_SECONDS); otherwise hand it back at once. Either way the
        job is reported ``abandoned`` (``compute_reclaimed``) and requeues immediately."""
        # Also runs in the main thread's signal handler. A signal can
        # interrupt the logger while its lock is held, so log in the job instead.
        with self._lock:
            self._shutdown.set()
            state = self._current
            if state is None or state.reclaim_deadline is not None or state.handed_back:
                return
            now = time.monotonic()
            grace = self.reclaim_grace_s if grace_s is None else grace_s
            state.reclaim_deadline = now + grace
            if state.kind == "trainer":
                # The session stops its op between micro-batches (it changes nothing and runs
                # again later), saves the state and parks; past the grace, a hand-back.
                state.request_stop("reclaimed")
                self._arm_deadline(state, grace)
                return
            if state.phase in ("uploading", "completing"):
                # The result is nearly in: let it finish.
                return
            fits = state.phase in ("training", "evaluating", "checkpointing") and (
                self._remaining_step(state, now) + (state.checkpoint_seconds or 0.0)
                <= grace
            )
            if fits:
                state.request_stop("reclaimed")
                self._arm_deadline(state, grace)
                return
            state.mark_handed_back()
            state.request_stop("reclaimed")
        # Too little time to save: hand the attempt back now (off the signal handler).
        threading.Thread(target=self._send_hand_back, args=(state,), daemon=True).start()

    def _arm_deadline(self, state: _JobState, grace: float) -> None:
        """The grace is a promise to the platform: if the emergency save is still
        running when it ends (a slow checkpoint upload), hand the attempt back anyway,
        so it requeues now as a preemption instead of waiting out its lease as a
        failure once SIGKILL lands. (A finished run's own upload is let run.)"""

        def expire() -> None:
            with self._lock:
                if self._current is not state or state.handed_back or state.completing:
                    return
                _log(f"job {state.job_id}: the {grace:.0f}s grace ran out mid-{state.phase}; handing it back")
                state.mark_handed_back()
                state.request_stop("reclaimed")
            self._send_hand_back(state)

        timer = threading.Timer(grace, expire)
        timer.daemon = True
        timer.start()

    @staticmethod
    def _remaining_step(state: _JobState, now: float) -> float:
        if state.step_seconds is None or state.last_step_at is None:
            return 0.0
        return max(0.0, state.step_seconds - (now - state.last_step_at))

    def _hand_back(
        self, state: _JobState, reason: str = "compute_reclaimed", error: str | None = None
    ) -> dict[str, Any]:
        """Ends the attempt as ``abandoned`` so the job requeues now: one round of retries
        (``complete_attempts``) and a bounded wait for the step report in flight, so it never
        holds up a worker whose compute is going away or that must exit."""
        with self._lock:
            if state.handed_back:
                return {"job_id": state.job_id, "status": "handed_back"}
            state.mark_handed_back()
        return self._send_hand_back(state, reason, error)

    def _send_hand_back(
        self, state: _JobState, reason: str = "compute_reclaimed", error: str | None = None
    ) -> dict[str, Any]:
        """Only the caller that marked the attempt under the lock sends its completion."""
        payload: dict[str, Any] = {"status": "abandoned", "reason": reason, "tokens_processed": state.max_tokens}
        if reason == "compute_reclaimed":
            _log(f"job {state.job_id}: handing back reclaimed compute during {state.phase or 'setup'}")
            if state.kind in ("train", "import", "dataset") and state.returned_before_setup:
                payload["unstarted"] = True
        if error:
            payload["error"] = logs.redact_secrets(error)[:4000]
        self.telemetry.set_phase("completing")
        try:
            # During shutdown prioritize requeueing over the last metric. The
            # watchdog and immediate hand-back may have no grace left at all.
            if not self._shutdown.is_set():
                self._settle_progress(state, quiet=True, timeout=_HAND_BACK_SETTLE_S)
            return self._post(state, "complete", payload, attempts=self.complete_attempts, force=True)
        except LeaseLost:
            return {"job_id": state.job_id, "status": "lease_lost"}
        except Exception:  # the lease expiry requeues it anyway
            _log_traceback(f"hand-back of job {state.job_id} failed; its lease expiry requeues it", "warn")
            return {"job_id": state.job_id, "status": "handed_back"}
        finally:
            state.hand_back_done.set()

    def _stalled(self, state: _JobState) -> float | None:
        """Seconds since training last moved, when that is far past its pace (a hung step: a
        wedged GPU, a stuck read). Only the training phase is timed: a model download or a large
        eval has no pace to compare against."""
        if state.phase != "training" or state.handed_back or state.completing:
            return None
        since = max(t for t in (state.phase_at, state.last_step_at, 0.0) if t is not None)
        idle = time.monotonic() - since
        return idle if idle > max(self.stall_min_s, 10 * (state.step_seconds or 0.0)) else None

    def _abandon_stalled(self, state: _JobState, idle: float) -> None:
        """The heartbeat would keep a hung run's lease forever: hand it back, then exit so the
        container restarts (the training thread can't be interrupted, and its GPU may be wedged)."""
        message = (
            f"No training step finished in {idle / 60:.0f} min (last step {state.step}); the worker "
            "is restarting, and the run resumes from its last checkpoint."
        )
        _log(f"job {state.job_id}: {message}", "error", step=state.step, idle_s=round(idle))
        self._shutdown.set()  # claim nothing more
        state.request_stop("stalled")
        try:
            self._note(state, "warning", message)
            self._hand_back(state, reason="worker_error")
        except BaseException:  # nothing may stop the exit
            _log_traceback(f"hand-back of hung job {state.job_id} failed", "warn")
        finally:
            self._exit(70)

    def _report(self, state: _JobState, payload: dict[str, Any], *, attempts: int = 2) -> None:
        """Best effort: a lifecycle event never fails the job. Trainers have no run events
        (their ops are their history)."""
        if state.kind == "trainer":
            return
        try:
            self._post(state, "events", payload, attempts=attempts)
        except (LeaseLost, WorkerAuthError):
            raise
        except (ServerError, ServerUnreachable) as exc:
            _log(f"event not reported: {exc}", "warn")

    def _phase(self, state: _JobState, phase: str, step: int | None = None) -> None:
        if phase != "loading_model":  # a backstop: _prewarm_setup_hook stops it sooner
            self._stop_prewarm()  # the job is past its download and load: the GPU is its own
        # Probe Triton's cache outside self._lock so filesystem I/O never blocks SIGTERM/heartbeats.
        first_step = (
            phase == "training"
            and state.kind == "train"
            and state.setup is not None
            and isinstance(self._gpu, dict)
            and _triton_installed()
        )
        triton_entries = _triton_entries() if first_step else None
        setup_progress: _SetupProgress | None = None
        with self._lock:
            if state.phase == phase:
                return
            state.phase, state.phase_at = phase, time.monotonic()
            state.setup_notice_phase = None
            state.setup_notice_at = None
            state.setup_notice_count = 0
            if phase == "training" and state.setup is not None:
                state.triton_cache_cold = triton_entries == 0
                state.triton_entries = triton_entries
            setup_progress = state.setup_progress
        if setup_progress is not None:
            setup_progress.signal()
        self.telemetry.set_phase(phase)
        if state.kind != "trainer" or phase not in ("training", "waiting"):  # a trainer flips per op
            _log(f"phase {phase}", phase=phase, step=state.step if step is None else step)
        if phase == "checkpointing":
            state.checkpoint_started = time.monotonic()
        self._report(state, {"type": "phase", "phase": phase, "step": state.step if step is None else step})

    def _next_setup_notice_wait(self, state: _JobState, now: float) -> float | None:
        """Seconds until the next setup progress check while waiting for the first step."""
        with self._lock:
            if (
                state.kind != "train"
                or state.setup is None
                or state.last_step_at is not None
                or state.completing
                or state.stop.is_set()
                or state.lease_lost
                or state.handed_back
                or state.setup_notice_count >= _MAX_SETUP_NOTICES
                or self.setup_notice_s <= 0
                or state.phase not in ("loading_model", "training")
                or state.phase_at is None
            ):
                return None
            if state.setup_notice_phase != state.phase:
                due_at = state.phase_at + self.setup_notice_s
            else:
                base = state.setup_notice_at if state.setup_notice_at is not None else now
                due_at = base + self.setup_progress_interval_s
            return max(0.0, due_at - now)

    def _maybe_report_setup_progress(self, state: _JobState, now: float) -> None:
        """Emit periodic log events while a slow model load or cold first-step kernel compile runs."""
        # Outside self._lock, like _phase: new cache entries since the first step began mean
        # Triton is compiling, even when the cache held other kernels already.
        baseline = state.triton_entries
        # A prewarm writing to a shared cache (another worker's on the node) grows it too: while
        # one is seen, growth is not this job's alone, so count again from when it ends.
        entries: int | None = None
        if baseline is not None:
            if prewarm.warming(prewarm.triton_cache_dir()):
                state.triton_shared_writes = True
            elif state.triton_shared_writes:
                # It ended: count from here (this tick claims no growth). An unreadable cache
                # keeps the old baseline until a later tick can read it.
                fresh = _triton_entries()
                if fresh is not None:
                    state.triton_shared_writes = False
                    state.triton_entries = fresh
            else:
                entries = _triton_entries()
        message: str | None = None
        phase: str | None = None
        seq = 0
        step = 0
        with self._lock:
            if (
                state.kind != "train"
                or state.setup is None
                or state.last_step_at is not None
                or state.completing
                or state.stop.is_set()
                or state.lease_lost
                or state.handed_back
                or state.setup_notice_count >= _MAX_SETUP_NOTICES
                or self.setup_notice_s <= 0
                or state.phase not in ("loading_model", "training")
                or state.phase_at is None
            ):
                return
            elapsed = now - state.phase_at
            first_for_phase = state.setup_notice_phase != state.phase
            if first_for_phase:
                if elapsed < self.setup_notice_s:
                    return
            elif state.setup_notice_at is None or (now - state.setup_notice_at) < self.setup_progress_interval_s:
                return
            state.setup_notice_phase = state.phase
            state.setup_notice_at = now
            state.setup_notice_count += 1
            seq, state.notes = state.notes, state.notes + 1
            phase = state.phase
            step = state.step
            secs = max(1, int(round(elapsed)))
            if phase == "training":
                compiling = entries is not None and baseline is not None and entries > baseline
                if state.triton_cache_cold or compiling:
                    if first_for_phase:
                        message = (
                            f"Compiling GPU kernels for the first step ({secs} s elapsed; "
                            "first run on a fresh worker typically takes 1–2 min)"
                        )
                    else:
                        message = f"Still compiling GPU kernels for the first step ({secs} s elapsed)"
                else:
                    if first_for_phase:
                        message = f"Preparing the first training step ({secs} s elapsed)"
                    else:
                        message = f"Still preparing the first training step ({secs} s elapsed)"
            else:
                message = f"Still downloading and loading the model ({secs} s elapsed)"
        if message is not None:
            _log(message, phase=phase)
            try:
                self._report(
                    state,
                    {"type": "log", "seq": seq, "message": logs.redact_secrets(message)[:2000], "step": step},
                    attempts=1,
                )
            except LeaseLost:
                pass

    def _note(self, state: _JobState, kind: str, message: str) -> None:
        # The training and checkpoint threads both post notes; the server keeps one per seq.
        with self._lock:
            seq, state.notes = state.notes, state.notes + 1
        try:
            self._report(
                state, {"type": kind, "seq": seq, "message": logs.redact_secrets(message)[:2000], "step": state.step}
            )
        except LeaseLost:
            pass

    def _report_setup(self, state: _JobState, now: float) -> None:
        """Once, at the first step: where the time from the claim to it went (a run note,
        the worker's log and grad_trainer_setup_duration_seconds)."""
        with self._lock:
            setup, state.setup = state.setup or {}, None
            setup_progress = state.setup_progress
        if setup_progress is not None:
            setup_progress.stop()
        if state.phase == "training" and state.phase_at is not None:
            setup["first_step"] = now - state.phase_at
        total = now - (state.setup_started or now)
        self.telemetry.observe_setup({**setup, "total": total})
        summary = setup_summary(total, setup)
        _log(summary, **{f"{k}_s": round(v, 2) for k, v in setup.items()}, total_s=round(total, 2))
        self._note(state, "log", summary)

    def _report_step(self, state: _JobState, metric: dict[str, Any]) -> bool:
        """Reports a step: the trackers, then the /progress POST (a round trip to grad-server,
        100-250 ms from a GPU host on another continent). Short steps (under
        ``background_report_max_step_s``) don't wait for it: it runs while the next step
        trains, and its answer (stop, lease lost) applies one step later, at most that many
        seconds of extra compute. Longer steps wait, where the round trip costs under 2%."""
        point = {**metric}
        point.setdefault("timestamp", _now_iso())
        self._settle_progress(state)
        if state.progress is not None:
            # Reclaim or lease loss interrupted the previous report. A saved
            # step can lack metrics, but hand-back includes its token count.
            return True

        state.tracker_logged.clear()
        state.progress = Future()
        state.reports.put((point, state.progress))
        if state.step_seconds is None or state.step_seconds >= self.background_report_max_step_s:
            self._settle_progress(state)
        return state.stop.is_set()

    def _report_loop(self, state: _JobState, trackers: Loggers) -> None:
        pending = state.pending_metrics
        while (report := state.reports.get()) is not None:
            point, result = report
            try:
                try:
                    trackers.log(point)
                finally:
                    state.tracker_logged.set()
                if len(pending) == pending.maxlen:
                    # The connection may have recovered just as the buffer filled.
                    reply = self._flush_progress(state)
                    if len(pending) == pending.maxlen:
                        _log(f"progress buffer full; dropping step {pending[0].get('step')}", "warn")
                    pending.append(point)
                else:
                    pending.append(point)
                    reply = self._flush_progress(state)
            except BaseException as exc:
                result.set_exception(exc)
            else:
                result.set_result(reply)

    def _flush_progress(self, state: _JobState, *, finishing: bool = False) -> dict[str, Any]:
        # The server deduplicates by attempt and step, including lost responses.
        # Catch up one extra point per step in order. After the upload, give
        # the remaining tail ten seconds so metrics cannot strand a model.
        pending = state.pending_metrics
        # Live replies carry cancellation. Allow a slow response, but share
        # the step's socket timeout budget across retries and catch-up.
        deadline = time.monotonic() + (10 if finishing else 20)
        for index in range(len(pending) if finishing else min(2, len(pending))):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (finishing and self._shutdown.is_set()):
                break
            # A failed catch-up point stays first in line for the next step.
            attempts = 1 if finishing or index else 2
            # Replaying an older step must not delay the balance check.
            # Keep the original metric intact for history and deduplication.
            payload: dict[str, Any] = {"metric": pending[0]}
            if state.max_tokens != pending[0].get("tokens"):
                payload["tokens_processed"] = state.max_tokens
            try:
                reply = self._post(
                    state, "progress", payload, attempts=attempts,
                    timeout_s=min(self.client.timeout_s, 5.0) if finishing else None,
                    deadline=deadline,
                )
            except WorkerAuthError:
                if finishing:
                    break  # /complete reads the current token independently.
                raise
            except LeaseLost:
                raise
            except Exception as exc:
                if finishing and isinstance(exc, ServerError) and exc.status == 409:
                    break  # /complete will settle the cancellation or reject a stale attempt
                if _transient(exc):
                    _log(f"progress delayed; {len(pending)} steps buffered: {exc}", "warn")
                    break
                # A malformed point must not poison later steps or completion.
                _log(f"progress rejected for step {pending[0].get('step')}: {exc}", "warn")
                pending.popleft()
                continue
            pending.popleft()
            if isinstance(reply, dict) and reply.get("should_stop"):
                if not finishing:
                    return reply
                # Training has ended. A budget stop applies to new work, not
                # the remaining history within the same finishing deadline.
                state.request_stop(str(reply.get("stop_reason") or "cancelled"))
                if state.stop_reason not in ("budget", "insufficient_balance"):
                    break
        return {}

    def _settle_progress(self, state: _JobState, *, quiet: bool = False, timeout: float | None = None) -> None:
        """Waits for the step report in flight (at most ``timeout`` seconds) and applies its
        answer. ``quiet``: only wait (the job is ending; its /complete gets the final word)."""
        pending = state.progress
        if pending is None:
            return
        # A stalled POST must not delay checkpointing or releasing a lost lease.
        if timeout is None:
            while not pending.done() and not wait([pending], timeout=0.1).done:
                if state.lease_lost or state.reclaim_deadline is not None or state.handed_back:
                    return
        elif not wait([pending], timeout=timeout).done:
            _log(f"progress report still in flight after {timeout:.0f}s; not waiting for it", "warn")
            return
        state.progress = None
        try:
            resp = pending.result()
        except (LeaseLost, WorkerAuthError):
            if quiet:
                return
            raise
        except Exception as exc:  # the server, the network, a tracker: the step stays reported locally
            _log(f"progress report skipped: {exc}", "warn")
            return
        if resp.get("should_stop"):
            state.request_stop(str(resp.get("stop_reason") or "cancelled"))

    def _tracker_warning(self, state: _JobState, run: dict[str, Any], message: str) -> None:
        _log(f"run {run.get('id')}: {message}", "warn")
        if state.notes < 50:  # a flapping tracker must not flood the run's events
            self._note(state, "warning", message)

    def _watch_aws_notice(
        self, poll_s: float = 5.0, notice: Callable[[], float | None] | None = None
    ) -> None:
        """GRAD_TERMINATION_NOTICE=aws: poll EC2 metadata for a termination notice
        (about two minutes ahead) and treat it like SIGTERM with that much grace (less 5 s),
        longer or shorter than GRAD_RECLAIM_GRACE_SECONDS: the instance goes then."""
        check = notice or aws_termination_notice
        while not self._shutdown.wait(poll_s):
            seconds = check()
            if seconds is not None:
                _log(f"termination notice: the instance goes away in {seconds:.0f}s", "warn", seconds=round(seconds))
                self.request_shutdown(grace_s=max(1.0, seconds - 5.0))
                return

    def _gpu_info(self) -> dict[str, Any] | None:
        if self._gpu is True:
            self._gpu = detect_gpu()
        return self._gpu if isinstance(self._gpu, dict) else None

    def claim(self) -> dict[str, Any] | None:
        payload: dict[str, Any] = {
            "worker_id": self.worker_id,
            "lease_seconds": self.lease_seconds,
            "kinds": self.kinds,
            "capabilities": [*CAPABILITIES, *self.device_caps],
        }
        if self.recipes:
            payload["recipes"] = self.recipes
        gpu = self._gpu_info() if {"train", "trainer"} & set(self.kinds) else None
        # A GPU worker gets only runs whose min_gpu_memory_gb fits gpu.memory_gb.
        payload["device"] = "gpu" if gpu else "cpu"
        if gpu:
            payload["gpu"] = gpu
        resp = self.client.post_json("/v1/trainer-jobs/claim", payload, attempts=5)
        protocol = resp.get("protocol")
        if protocol not in (None, PROTOCOL_VERSION):
            raise RuntimeError(
                f"Unsupported trainer protocol {protocol!r}; expected {PROTOCOL_VERSION}."
            )
        job = resp.get("job")
        return job if isinstance(job, dict) else None

    def run_once(self) -> dict[str, Any] | None:
        """Claim and execute at most one job. Returns the /complete response,
        ``{"job_id", "status": "lease_lost"}``, or None when idle."""
        job = self.claim()
        if job is None:
            return None

        kind = str(job.get("kind") or "train")
        if kind == "trainer":
            # A train job keeps it through its downloads (see _prewarm_setup_hook) and imports and
            # dataset folds run on the CPU; a trainer session sizes its sampler by free GPU memory,
            # so it starts on a GPU of its own.
            self._stop_prewarm()
        state = _JobState(job_id=str(job["id"]), attempt=int(job["attempt"]), kind=kind)
        owner = job.get("run") or job.get("import") or job.get("artifact_import") or {}
        run = job.get("run") or {}
        with logs.job_context(
            job_id=state.job_id,
            kind=kind,
            attempt=state.attempt,
            run_id=run.get("id"),
            workspace_id=owner.get("workspace_id"),
        ):
            started = time.monotonic()
            _log(
                f"claimed {kind} job {state.job_id} attempt {state.attempt}",
                recipe_kind=run.get("recipe_kind"),
                resume_step=(job.get("resume") or {}).get("step"),
            )
            result = self._run_claimed(job, state, kind)
            outcome = (result or {}).get("status")
            clean = state.final_status in ("completed", "stopped_budget", "cancelled", "parked") and outcome not in (
                "lease_lost",
                "handed_back",
            )
            _log(
                f"{kind} job {state.job_id} attempt {state.attempt} finished: {outcome or state.final_status}",
                "info" if clean else "warn",
                status=state.final_status,
                stop_reason=state.stop_reason,
                outcome=outcome,
                tokens=state.max_tokens or None,
                duration_s=round(time.monotonic() - started, 1),
            )
            return result

    def _run_claimed(self, job: dict[str, Any], state: _JobState, kind: str) -> dict[str, Any] | None:
        self.telemetry.set_phase("importing" if kind == "import" else "starting")
        traceparent = job.get("traceparent")
        self.client.traceparent = traceparent if isinstance(traceparent, str) else None
        self._current = state
        self.workdir.mkdir(parents=True, exist_ok=True)
        job_dir = Path(tempfile.mkdtemp(prefix=f"{state.job_id}-", dir=self.workdir))
        job_lock = _hold_job_dir(job_dir)
        heartbeat = _Heartbeat(self, state, self.heartbeat_interval_s)
        heartbeat.start()
        setup_progress: _SetupProgress | None = None
        if kind == "train" and self.setup_notice_s > 0:
            setup_progress = _SetupProgress(self, state)
            state.setup_progress = setup_progress
            setup_progress.start()
        try:
            if self._shutdown.is_set() or state.handed_back:
                return self._hand_back(state)
            if job.get("artifact_import"):
                return self._run_artifact_import(job, state, job_dir)
            if job.get("kind") == "import":
                return self._run_import(job, state, job_dir)
            if job.get("kind") == "dataset":
                return self._run_dataset_job(job, state, job_dir)
            if job.get("kind") == "trainer":
                from .session import serve

                return serve(self, job, state, job_dir)
            return self._run_train(job, state, job_dir)
        except LeaseLost:
            return {"job_id": state.job_id, "status": "handed_back" if state.handed_back else "lease_lost"}
        except (WorkerAuthError, SystemExit, KeyboardInterrupt):
            raise
        except _HandBack:  # shutting down while the server didn't answer: a preemption
            return self._hand_back(state)
        except _Unanswered as exc:
            _log(f"job {state.job_id}: {exc}; handing the attempt back", "error")
            self._note(state, "warning", f"Attempt {state.attempt} was handed back: {exc}")
            return self._hand_back(state, "worker_error", str(exc))
        except Exception as exc:
            # Never silently drop a job (it would sit leased until expiry):
            # hand it back so another attempt runs it now.
            _log_traceback(f"job {state.job_id} attempt {state.attempt} crashed ({exc}); abandoning it")
            return self._hand_back(state, "worker_error")
        finally:
            if setup_progress is not None:
                setup_progress.stop()
                setup_progress.join(timeout=2)
            heartbeat.done.set()
            heartbeat.join(timeout=5)
            # A reclaim timer or signal handler can own the only /complete.
            # Give its daemon thread a short exit window even after grace expires.
            if state.handed_back:
                state.hand_back_done.wait(timeout=2)
            self.telemetry.observe_job(kind, state.final_status)
            self.telemetry.set_phase("idle")
            self.client.traceparent = None
            self._current = None
            shutil.rmtree(job_dir, ignore_errors=True)
            job_lock.close()
            # The runner, its model and outputs are out of scope now: give the GPU back.
            release_gpu_memory()
            if state.auth_error is not None:
                raise state.auth_error

    def serve_forever(self) -> int:
        """Run until a shutdown signal; returns a process exit code."""

        shutdown_signal = None

        def _handle(signum: int, _frame: Any) -> None:
            nonlocal shutdown_signal
            shutdown_signal = signum
            if self._shutdown.is_set():
                # A terminal hangup and a supervisor shutdown can both deliver
                # TERM. Only an explicit interrupt should cut short a save.
                if signum == signal.SIGTERM:
                    return
                raise SystemExit(128 + signum)
            self.request_shutdown()

        signal.signal(signal.SIGTERM, _handle)
        signal.signal(signal.SIGINT, _handle)
        sweep_stale_job_dirs(self.workdir)
        if not os.environ.get("GRAD_COMPUTE_LOCK"):
            self._start_prewarm()
        try:
            return self._serve()
        finally:
            self._stop_prewarm()
            if shutdown_signal is not None:
                _log(f"Worker exiting after {signal.Signals(shutdown_signal).name}", signal=shutdown_signal)

    def _poll(self) -> dict[str, Any] | None:
        # A registered worker shares the local runtime's admission lock.
        # Reserve before claiming so a busy device leaves the job queued.
        reservation = os.environ.get("GRAD_COMPUTE_LOCK")
        if not reservation:
            return self.run_once()
        with open(reservation, "ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            self._compute_fd = lock.fileno()
            try:
                return self.run_once()
            finally:
                self._compute_fd = None
                self._stop_prewarm()
                self._prewarm_resume = False  # never warm a shared GPU while idle

    def _serve(self) -> int:
        if self.termination_notice == "aws":
            threading.Thread(target=self._watch_aws_notice, name="termination-notice", daemon=True).start()
        delays = backoff_delays(max(self.poll_interval_s, 0.5), 30.0)
        jobs_run = 0
        drain = os.environ.get("GRAD_DRAIN_PATH")
        generation = os.environ.pop("GRAD_WORKER_START_ID", None)
        while not self._shutdown.is_set():
            if drain and Path(drain).exists():
                _log("Drained private machine.")
                return 0
            try:
                if drain and generation:
                    # Authenticate even when inference owns the device. An
                    # empty poll cannot lease work or advertise capacity.
                    self.client.post_json(
                        "/v1/trainer-jobs/claim", {"worker_id": self.worker_id, "kinds": []}, attempts=1
                    )
                    Path(drain).with_name("ready").write_text(generation)
                    generation = None
                result = self._poll()
            except WorkerAuthError as exc:
                if drain:
                    _log("Private worker registration rejected or revoked. Check grad worker list and restart with grad worker start --name NAME.", "error")
                    return 2
                _log(
                    f"the server rejected the worker token (HTTP {exc.status}: {exc.detail}). "
                    "Set GRAD_WORKER_TOKEN or GRAD_WORKER_TOKEN_FILE (a lease or service-account token), "
                    "or TRAINER_API_KEY (a static key from the server's TRAINER_KEYS_JSON / "
                    "TRAINER_API_KEY_HASH); workspace and admin keys cannot run jobs.",
                    "error",
                    status=exc.status,
                    code=exc.code,
                )
                return 2
            except ServerUnreachable as exc:
                wait = next(delays)
                _log(
                    f"grad-server unreachable at {self.client.base_url} ({exc}), retrying in {wait:.1f}s",
                    "warn",
                )
                self._shutdown.wait(wait)
                continue
            except Exception as exc:  # keep the daemon alive across bad jobs
                wait = next(delays)
                _log_traceback(f"job error: {exc}; retrying in {wait:.1f}s")
                self._shutdown.wait(wait)
                continue
            delays = backoff_delays(max(self.poll_interval_s, 0.5), 30.0)
            if result is None:
                if self._prewarm_resume:
                    self._prewarm_resume = False
                    self._start_prewarm()  # finishes what a job stopped; the cache keeps the rest
                self._shutdown.wait(self.poll_interval_s)
                continue
            jobs_run += 1
            if self.max_jobs is not None and jobs_run >= self.max_jobs:
                _log(
                    f"completed max_jobs={self.max_jobs}; exiting cleanly",
                    jobs_run=jobs_run,
                    max_jobs=self.max_jobs,
                )
                return 0
        return 0

    def _start_prewarm(self) -> None:
        if not self.prewarm_kernels or not {"train", "trainer"} & set(self.kinds):
            return
        gpu = self._gpu_info()
        if gpu is None or self.prewarm_device is None:
            return  # only on the CUDA device configure_device picked for this worker
        if self._prewarm_stuck is not None:
            if self._prewarm_stuck.alive():
                self._prewarm_resume = True  # never two on one GPU: try again at a later idle poll
                return
            self._prewarm_stuck = None
        try:
            started = prewarm.Prewarm.start(
                str(gpu["name"]), device=self.prewarm_device, compute_fd=self._compute_fd
            )
        except Exception as exc:  # never keeps the worker from taking jobs
            _log(f"GPU kernel prewarm did not start ({exc})", "warn")
            return
        with self._prewarm_lock:
            self._prewarm = started

    def _stop_prewarm(self) -> None:
        with self._prewarm_lock:
            running, self._prewarm = self._prewarm, None
        # Only a warm-up still running restarts: a finished one left its marker, a failed one
        # would fail again.
        if running is not None and running.stop():
            self._prewarm_resume = True
            if running.alive():
                self._prewarm_stuck = running

    def _prewarm_setup_hook(self, step: str, done: bool) -> None:
        """A train job lets the warm-up run through its downloads, and stops it before anything
        else in its setup (the model load, sampler planning, teacher generations) uses the GPU."""
        if done and step == "model_download" or not done and step not in _PREWARM_SETUP_STEPS:
            self._stop_prewarm()

    # -- shared helpers -------------------------------------------------------

    def _ref(self, state: _JobState) -> dict[str, Any]:
        return {"worker_id": self.worker_id, "attempt": state.attempt}

    def _post(
        self,
        state: _JobState,
        suffix: str,
        payload: dict[str, Any],
        *,
        attempts: int = 3,
        force: bool = False,
        timeout_s: float | None = None,
        deadline: float | None = None,
        provider_sync: bool = False,
    ) -> dict[str, Any]:
        needs_lease_code = suffix.startswith(("ops/", "samples/")) or suffix == "source-records"
        # Retry a cut-off problem within the normal request budget only when
        # its status alone cannot distinguish a lost lease from a job error.
        require_code_for = (404, 409) if needs_lease_code else ()
        if provider_sync or suffix == "source-page":
            require_code_for = (409,)
        if state.lease_lost or (state.handed_back and not force):
            raise LeaseLost()
        try:
            return self.client.post_json(
                f"/v1/trainer-jobs/{state.job_id}/{suffix}",
                {**self._ref(state), **payload},
                attempts=attempts,
                **({"timeout_s": timeout_s} if timeout_s is not None else {}),
                **({"deadline": deadline} if deadline is not None else {}),
                **({"require_code_for": require_code_for} if require_code_for else {}),
            )
        except ServerError as exc:
            if exc.status not in (404, 409) or exc.code in _SOURCE_SYNC_CONFLICTS:
                raise
            if needs_lease_code:
                if exc.code not in ("lease_lost", "trainer_job_not_found"):
                    raise
            elif suffix not in ("progress", "parts", "complete", "uploads", "source-page", "ready", "states", "park"):
                raise
            # Leave ambiguous conflicts to /complete so cancellation still
            # records final usage. Explicit lease loss ends checkpoint replay.
            if (exc.status == 409 and suffix == "progress" and state.completing) or (
                suffix == "uploads" and payload.get("kind") == "checkpoint" and deadline is not None
                and exc.code not in ("lease_lost", "trainer_job_not_found", "job_not_found")
            ):
                raise
            state.lease_lost = True
            state.request_stop("lease_lost")
            raise LeaseLost() from exc

    def _upload(
        self, state: _JobState, kind: str, path: Path, sha256: str, size: int, *, deadline: float | None = None
    ) -> str:
        if size > MAX_UPLOAD_BYTES:
            # grad-server refuses the ticket (400): no attempt could ever upload this bundle.
            raise BundleTooLarge(
                f"The {kind} bundle is {size / 1e9:.1f} GB, over the {MAX_UPLOAD_BYTES // 1024**3} GiB "
                "an upload may be."
            )
        try:
            ticket = self._post(
                state, "uploads", {"kind": kind, "sha256": sha256, "size_bytes": size},
                deadline=deadline, attempts=1 if deadline is not None else 3,
            )
        except ServerError as exc:
            # The server may enforce a smaller limit than the worker's upload cap.
            if exc.status == 422 and exc.code == "encrypted_model_too_large":
                raise BundleTooLarge(f"The {kind} bundle exceeds the encrypted storage limit.") from exc
            raise
        if ticket.get("method", "PUT") != "PUT":
            raise RuntimeError(f"Unsupported upload method {ticket.get('method')!r}.")
        headers = {str(k): str(v) for k, v in (ticket.get("headers") or {}).items()}
        started = time.monotonic()
        self.client.put_file(
            str(ticket["url"]), path, headers, deadline=deadline, attempts=1 if deadline is not None else 6
        )
        self.telemetry.observe_upload(kind, size, time.monotonic() - started)
        return str(ticket["upload_id"])

    def _retry_later(self, state: _JobState, why: str, error_code: str | None = None) -> dict[str, Any]:
        """Hand back an attempt that failed for a reason another attempt may not hit (grad-server
        or storage unreachable, a download cut short, the Hub down). It counts toward
        max_attempts, so an outage that outlasts them still fails the job."""
        _log(f"job {state.job_id}: {why}; handing it back for another attempt", "warn")
        self._note(state, "warning", f"Attempt {state.attempt} hit a transient error and will be retried: {why}")
        return self._complete(
            state,
            {
                "status": "abandoned", "reason": "worker_error", "error": why[:4000],
                "tokens_processed": state.max_tokens, **({"error_code": error_code} if error_code else {}),
            },
        )

    def _dataset_changed(self, state: _JobState) -> dict[str, Any]:
        """A sync handed back because its dataset changed meanwhile: when no attempt is left,
        grad-server fails it as busy, without counting it against the source."""
        return self._retry_later(state, "the dataset changed during the sync", "source_dataset_busy")

    def _complete(
        self, state: _JobState, payload: dict[str, Any], *, provider_sync: bool = False,
        oversized_bundle: str | None = None,
    ) -> dict[str, Any]:
        """Retries until the server answers (see ``_until_answered``): completion is
        idempotent per attempt, and the bundle stays on disk meanwhile."""
        self._settle_progress(state, quiet=True)
        if isinstance(payload.get("error"), str):
            payload = {**payload, "error": logs.redact_secrets(payload["error"])[:4000]}
        with self._lock:
            state.completing = True
            setup_progress = state.setup_progress
        if setup_progress is not None:
            setup_progress.stop()
        self.telemetry.set_phase("completing")
        if state.progress is None and state.pending_metrics and (
            not state.stop.is_set() or state.stop_reason in ("budget", "insufficient_balance")
        ):
            self._flush_progress(state, finishing=True)
        if state.progress is None and state.pending_metrics:
            _log(f"finishing without {len(state.pending_metrics)} undelivered progress reports", "warn")
        # A buffered step can be the first report to reach the server after
        # training. Keep the uploaded adapter for budget stops only.
        if state.kind == "train" and payload.get("status") in ("completed", "stopped_budget"):
            if state.stop_reason == "cancelled":
                payload = {"status": "cancelled", "tokens_processed": payload["tokens_processed"]}
            elif state.stop_reason in ("budget", "insufficient_balance"):
                payload = {**payload, "status": "stopped_budget", "stop_reason": state.stop_reason}
                payload.pop("examples", None)
            # Only a successful run requires a final artifact. A buffered
            # progress reply above may have made this a resumable stop.
            if oversized_bundle is not None and payload["status"] == "completed":
                payload = {
                    "status": "failed", "error": logs.redact_secrets(oversized_bundle)[:4000],
                    "tokens_processed": payload["tokens_processed"],
                }
        state.final_status = str(payload.get("status") or "failed")
        return self._until_answered(
            "/complete",
            lambda: self._post(
                state, "complete", payload, attempts=self.complete_attempts, provider_sync=provider_sync
            ),
        )

    def _until_answered(self, what: str, call: Callable[[], T]) -> T:
        """``call()`` again after a transient failure (unreachable, a lost response, 429/5xx)
        until it goes through. For the requests a finished attempt still has to make (its
        upload tickets and /complete, all idempotent, the bundle on disk meanwhile): a server
        blip there must not cost the attempt. Ends with LeaseLost when the lease is lost,
        ``_HandBack`` when the worker is shutting down (a preemption, not the attempt's fault),
        and ``_Unanswered`` after ``give_up_s`` of failures."""
        give_up_at: float | None = None
        while True:
            try:
                return call()
            except (ServerError, ServerUnreachable) as exc:
                if not _transient(exc):
                    raise
                error = exc
            give_up_at = give_up_at or time.monotonic() + self.give_up_s
            if self._shutdown.is_set():
                raise _HandBack() from error
            if time.monotonic() >= give_up_at:
                raise _Unanswered(
                    f"grad-server did not take the {what} for {self.give_up_s / 60:.0f} min (last error: {error})"
                ) from error
            _log(f"{what} failed ({error}); retrying until the server answers", "warn")
            if self._shutdown.wait(self.client.retry_cap_s):
                raise _HandBack() from error

    # -- train jobs -----------------------------------------------------------

    def _run_train(
        self, job: dict[str, Any], state: _JobState, job_dir: Path
    ) -> dict[str, Any]:
        with recording_setup(self._prewarm_setup_hook) as setup:
            state.begin_setup()
            state.setup = setup
            # A private GPU is reserved only between claim and hand-back.
            # Prewarm.start checks the GPU's completion marker. A partially
            # populated cache may belong to a previous interrupted download.
            if self._compute_fd is not None:
                self._start_prewarm()
            try:
                return self._setup_and_train(job, state, job_dir)
            finally:
                # A cancelled or reclaimed job may finish without a replay.
                self._discard_pending_checkpoint(state, job_ended=True)

    def _discard_pending_checkpoint(self, state: _JobState, *, job_ended: bool = False) -> None:
        pending, state.pending_checkpoint = state.pending_checkpoint, None
        if pending:
            if job_ended:
                _log(f"Job ended without confirming the checkpoint at step {pending.step}.", "warn", step=pending.step)
            else:
                _log(f"Discarding the local checkpoint backup for step {pending.step}.", step=pending.step)
            try:
                self.telemetry.observe_checkpoint(None, reason=pending.reason, ok=False)
            except Exception:
                _log_traceback(f"Could not report discarded checkpoint at step {pending.step}")

    def _setup_and_train(
        self, job: dict[str, Any], state: _JobState, job_dir: Path
    ) -> dict[str, Any]:
        run = job.get("run") or {}
        state.step = int((job.get("resume") or {}).get("step") or 0)
        self._phase(state, "loading_model")
        try:
            with setup_step("dataset"):
                records = self._load_dataset(job, job_dir)
            with setup_step("resume"):
                resume = self._load_resume(job, job_dir)
            with setup_step("base_artifact"):
                base = self._load_base(job, job_dir)
            runner = self.recipe_runner_factory(str(run["recipe_kind"]))
        except (LeaseLost, WorkerAuthError):
            raise
        except Exception as exc:
            if _transient(exc):
                return self._retry_later(state, f"setup failed: {exc}")
            return self._complete(
                state, {"status": "failed", "error": f"setup failed: {exc}"[:4000]}
            )

        trackers = Loggers(
            list(job.get("loggers") or []),
            {"id": run.get("id"), "name": run.get("name"), "config": run.get("resolved_config") or {}},
            lambda message: self._tracker_warning(state, run, message),
        )
        # Python joins executor threads at exit. A per-attempt daemon can leave a
        # stalled POST behind after the checkpoint and hand-back are acknowledged.
        threading.Thread(target=self._report_loop, args=(state, trackers), name="grad-progress", daemon=True).start()
        try:
            return self._train(job, run, state, job_dir, records, resume, base, runner)
        finally:
            state.reports.put(None)
            self._settle_progress(state, quiet=True)
            self._finish_trackers(state, trackers)

    def _finish_trackers(self, state: _JobState, trackers: Loggers) -> None:
        if not trackers.active:
            return
        # Completed uploads keep the remaining grace. On hand-back or lease
        # loss give log() and finish() two seconds without waiting on the POST.
        deadline = state.reclaim_deadline
        if state.handed_back or state.lease_lost or state.final_status == "abandoned":
            limit = time.monotonic() + 2.0
            deadline = limit if deadline is None else min(limit, deadline)
        if state.progress is not None:
            # Give a recycling worker time to finish. If logging outlives that
            # window on a revoked attempt, a continuing worker can finish later.
            if deadline is None or not state.tracker_logged.wait(max(0.0, deadline - time.monotonic())):
                if state.lease_lost and not self._shutdown.is_set():
                    state.progress.add_done_callback(lambda _: trackers.finish(state.final_status))
                return
        trackers.finish(state.final_status, deadline=deadline)

    def _train(
        self,
        job: dict[str, Any],
        run: dict[str, Any],
        state: _JobState,
        job_dir: Path,
        records: Sequence[dict[str, Any]],
        resume: ResumeState | None,
        base: BaseArtifact | None,
        runner: RecipeRunner,
    ) -> dict[str, Any]:
        def on_step(metric: dict[str, Any]) -> bool | str:
            now = time.monotonic()
            if state.setup is not None:
                self._report_setup(state, now)
            if state.last_step_at is not None:
                took = now - state.last_step_at
                state.step_seconds = took if state.step_seconds is None else 0.7 * state.step_seconds + 0.3 * took
            state.last_step_at = now
            state.step = int(metric.get("step") or state.step)
            stop = state.stop.is_set()
            if state.handed_back or state.lease_lost:
                raise LeaseLost()
            # A balance stop can skip progress but still save this completed step.
            tokens = metric.get("tokens")
            if isinstance(tokens, (int, float)):
                state.max_tokens = max(state.max_tokens, int(tokens))
            self.telemetry.observe_step(tokens if isinstance(tokens, (int, float)) else None)
            if stop and state.reclaim_deadline is None:
                return True
            stop = self._report_step(state, metric)
            # A heartbeat can revoke the lease during the progress POST.
            # Returning a normal stop would let the recipe evaluate and export.
            if state.handed_back or state.lease_lost:
                raise LeaseLost()
            if state.reclaim_deadline is None:
                return stop
            # Compute is being reclaimed: keep this step (billed), then save it if there's time.
            if time.monotonic() + (state.checkpoint_seconds or 0.0) <= state.reclaim_deadline:
                state.emergency = True
                _log(
                    "Saving a checkpoint before shutdown. Send SIGINT to force exit and interrupt the save.",
                    "warn",
                    step=state.step,
                )
                self._note(
                    state,
                    "log",
                    f"The worker is shutting down: saving a checkpoint at step {state.step} "
                    "before handing the run back",
                )
                return "checkpoint"
            raise _HandBack()

        def checkpoint_failed(step: int, reason: str, exc: Exception, *, retained: bool) -> None:
            # Count a retained save only when replay succeeds, fails or is abandoned.
            if not retained:
                self.telemetry.observe_checkpoint(None, reason=reason, ok=False)
            _log_traceback(f"checkpoint step {step} failed", step=step, reason=reason)
            if not state.checkpoint_warning_sent:
                state.checkpoint_warning_sent = True
                if retained:
                    message = (
                        f"Checkpoint at step {step} is unavailable ({exc}). The worker will retry only if "
                        "the final model uploads and no newer save has replaced this backup."
                    )
                else:
                    message = f"The checkpoint at step {step} was not saved ({exc})."
                self._note(state, "warning", f"{message} Only saved checkpoints can be used to resume training.")

        def clear_pending() -> None:
            if state.pending_checkpoint:
                state.pending_checkpoint.info.path.unlink(missing_ok=True)
                self._discard_pending_checkpoint(state)

        def pack(source: Path, path: Path, **options: Any) -> BundleInfo:
            try:
                return bundle_directory(source, path, **options)
            except OSError as exc:
                if exc.errno != errno.ENOSPC or not state.pending_checkpoint:
                    raise
                # A fresh checkpoint or the final model outranks the retained backup.
                clear_pending()
                return bundle_directory(source, path, **options)

        def on_checkpoint(
            step: int,
            eval_score: float | None,
            checkpoint_dir: Path | BundleInfo,
            metadata: dict[str, Any],
        ) -> None:
            # The training loop calls this from its checkpoint thread, one checkpoint at a
            # time and in order, while training continues.
            if state.stop_reason == "lease_lost" or state.handed_back:
                return
            bundle = job_dir / f"checkpoint-{step}.grad.tar.gz"
            started = time.monotonic()
            info = None
            # One short budget for the replay ticket, storage PUT and registration.
            deadline = started + 10 if isinstance(checkpoint_dir, BundleInfo) else None
            if isinstance(checkpoint_dir, BundleInfo):
                state.pending_checkpoint = None  # one retry, using the original packed file
            elif state.pending_checkpoint and state.pending_checkpoint.step == step:
                clear_pending()  # a fresh save will reuse this path

            def decide() -> tuple[str, dict[str, Any]]:
                # The save the worker hands the run back on (below) is the one a reclaim asked
                # for, so it counts as the emergency one, as does any save the runner marks
                # emergency. The loop marks each save when it takes it, so an earlier one still
                # uploading when the notice lands stays periodic.
                hands_back = state.emergency and step >= state.step
                marked = metadata.get("emergency") is True or metadata.get("reason") == "emergency"
                reason = "emergency" if marked or hands_back else "periodic"
                # Both marks say so, for the server (checkpoint_reason in grad_store::metrics)
                # and API clients alike; a reason of the runner's own is kept.
                marks: dict[str, Any] = {"emergency": True} if reason == "emergency" else {}
                if metadata.get("reason") in (None, "periodic", "emergency"):
                    marks["reason"] = reason
                return reason, marks

            reason, marks = decide()
            registering = False
            try:
                inner = dict(metadata.get("manifest") or {})
                fmt = metadata.get("artifact_format") or inner.get("format")
                info = checkpoint_dir if isinstance(checkpoint_dir, BundleInfo) else pack(
                    checkpoint_dir,
                    bundle,
                    manifest={**inner, "kind": "checkpoint", "step": step, "format": fmt},
                )
                upload_started = time.monotonic()
                upload_id = self._upload(
                    state, "checkpoint", bundle, info.sha256, info.size_bytes, deadline=deadline
                )
                upload_seconds = round(time.monotonic() - upload_started, 3)
                # A reclaim noticed during the upload can make this the save the run is
                # handed back on. From here on the label is the one the server gets.
                reason, marks = decide()
                registering = True
                self._post(
                    state,
                    "checkpoints",
                    {
                        "step": step,
                        # Progress may still be in flight when this save becomes resumable.
                        "tokens_processed": state.max_tokens,
                        "eval_score": eval_score,
                        "upload_id": upload_id,
                        "format": fmt,
                        "metadata": {**metadata, "upload_seconds": upload_seconds, **marks},
                    },
                    deadline=deadline, attempts=1 if deadline is not None else 3,
                )
            # A save that failed before its registration is labelled as of now: the notice may
            # have landed during the upload. One that failed registering keeps its label.
            except (LeaseLost, WorkerAuthError):
                reason = reason if registering else decide()[0]
                self.telemetry.observe_checkpoint(None, reason=reason, ok=False)
                raise
            except Exception as exc:
                reason = reason if registering else decide()[0]
                # A registration conflict can follow a lost acknowledgement.
                # A rejected upload ticket, however, never reached registration.
                if registering and isinstance(exc, ServerError) and exc.status == 409:
                    # A conflict is ambiguous. Warn again on the next definite failure.
                    state.checkpoint_warning_sent = False
                    self.telemetry.observe_checkpoint(None, reason=reason, ok=None)
                    _log(f"checkpoint step {step} ignored: {exc}", "warn", step=step, reason=reason)
                else:
                    retained = (
                        isinstance(checkpoint_dir, Path) and info is not None
                        and reason != "emergency" and not self._shutdown.is_set()
                        and isinstance(exc, (ServerError, ServerUnreachable)) and _transient(exc)
                    )
                    if retained:
                        clear_pending()
                        state.pending_checkpoint = _PendingCheckpoint(step, eval_score, info, metadata, reason)
                    if isinstance(checkpoint_dir, BundleInfo):
                        _log(f"Checkpoint at step {step} was not saved after retry.", "warn", step=step)
                    checkpoint_failed(step, reason, exc, retained=retained)
            else:
                # Registered: nothing from here on can count it as a lost save.
                clear_pending()
                state.checkpoint_warning_sent = False
                took = time.monotonic() - started
                try:
                    self.telemetry.observe_checkpoint(took, reason=reason, ok=True)
                    _log(
                        f"checkpoint step {step} saved",
                        step=step,
                        reason=reason,
                        size_bytes=info.size_bytes,
                        upload_s=upload_seconds,
                        duration_s=round(took, 3),
                    )
                except Exception:
                    _log_traceback(f"checkpoint step {step} saved, but reporting it failed", step=step)
            finally:
                if not state.pending_checkpoint or state.pending_checkpoint.info.path != bundle:
                    bundle.unlink(missing_ok=True)
                if state.checkpoint_started is not None:
                    state.checkpoint_seconds = time.monotonic() - state.checkpoint_started
            # As decided before the post, unless the notice landed during the post itself.
            if state.emergency and step >= state.step and deadline is None:
                raise _HandBack()

        def on_phase(phase: str, step: int) -> None:
            state.step = step
            self._phase(state, phase, step)


        config = dict(run.get("resolved_config") or {})
        model_id = str(config.get("model") or "").strip()
        if model_id and not model_id.startswith("test/") and self._gpu_info() is None:
            cpu_warning = "Running on CPU since no GPU available, training will be slow."
            _log(cpu_warning, "warn", model=model_id)
            self._note(state, "warning", cpu_warning)
        callbacks = RunCallbacks(
            on_step=on_step, on_checkpoint=on_checkpoint, on_phase=on_phase,
            before_checkpoint_write=clear_pending,
            has_pending_checkpoint=lambda: state.pending_checkpoint is not None,
        )
        budget = Budget(job.get("max_cost_usd"), float(job.get("price_per_million_tokens") or 0.0))
        work = job_dir / "work"
        self.telemetry.set_phase("loading_model")
        failure: str | None = None
        out_of_memory = False
        transient = False
        retried = False
        while True:
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir()
            retry_tokens: int | None = None
            try:
                output = runner.run(
                    config, records, budget=budget, callbacks=callbacks, resume=resume, workdir=work, base=base
                )
                break
            except (LeaseLost, WorkerAuthError):
                raise
            except _HandBack:
                return self._hand_back(state)
            except GPUOutOfMemoryError as exc:
                # Every v0 worker has the same GPU, so another attempt at the same settings
                # would run out too: retry here once at half the micro-batch, else fail.
                _log_traceback(f"job {state.job_id} ran out of GPU memory")
                if state.lease_lost or state.handed_back:
                    raise LeaseLost() from exc
                # A terminal OOM completes with the current token even if a
                # background step used an old one. A retry still needs a live lease.
                retryable = not retried and (exc.micro_batch_tokens or 0) >= 2048 and not state.stop.is_set()
                self._settle_progress(state, quiet=not retryable)
                if retryable and state.progress is None and not state.stop.is_set():
                    # The retry repeats step numbers under the same lease.
                    state.pending_metrics.clear()
                    retry_tokens = exc.micro_batch_tokens // 2
                else:
                    out_of_memory = True
                    failure = str(exc) + (" (already retried with micro_batch_tokens halved)" if retried else "")
            except Exception as exc:
                _log_traceback(f"job {state.job_id} failed")
                if state.lease_lost or state.handed_back:
                    raise LeaseLost() from exc
                transient = _transient(exc)
                failure = str(exc) or type(exc).__name__
            if retry_tokens is None:
                break
            # The failed attempt's model and activations are unreachable now; free them first.
            release_gpu_memory()
            self._note(state, "warning", f"The GPU ran out of memory at step {state.step}; retrying with micro_batch_tokens={retry_tokens}")
            _log(
                f"retrying job {state.job_id} once with micro_batch_tokens={retry_tokens}",
                "warn",
                micro_batch_tokens=retry_tokens,
            )
            clear_pending()
            config = {**config, "micro_batch_tokens": retry_tokens}
            retried = True
            self._phase(state, "loading_model")  # the retry reloads the model: not a hung step
        if failure is not None and not out_of_memory:
            # Honor a stop reply, but let completion authenticate with the current token.
            self._settle_progress(state, quiet=True)
        if state.lease_lost or state.handed_back:
            raise LeaseLost()
        if failure is not None:
            # Cancellation is final even when the recipe crashes while unwinding.
            if state.stop_reason == "cancelled":
                payload = {"status": "cancelled", "tokens_processed": state.max_tokens}
                if not (out_of_memory or transient):
                    payload["error"] = failure[:4000]
                return self._complete(state, payload)
            if out_of_memory or transient:
                if state.stop_reason == "reclaimed":
                    return self._hand_back(state)
                if state.stop_reason in ("budget", "insufficient_balance"):
                    return self._complete(state, {
                        "status": "stopped_budget",
                        "stop_reason": state.stop_reason,
                        "tokens_processed": state.max_tokens,
                    })
            if transient:
                return self._retry_later(state, failure)
            return self._complete(
                state,
                {"status": "failed", "error": failure[:4000], "tokens_processed": state.max_tokens},
            )

        tokens = max(int(output.tokens_processed or 0), state.max_tokens)
        status = str(output.status)
        if status == "cancelled" and state.stop_reason == "reclaimed":
            status = "abandoned"
        elif status == "cancelled" and state.stop_reason in ("budget", "insufficient_balance"):
            # Out of workspace balance completes like the run's own cap: resumable.
            status = "stopped_budget"

        if status in ("cancelled", "abandoned", "failed"):
            payload: dict[str, Any] = {"status": status, "tokens_processed": tokens}
            if status == "abandoned":
                payload["reason"] = "compute_reclaimed"
            if status == "failed":
                payload["error"] = str(
                    (output.eval_report or {}).get("error") or "recipe reported failure"
                )[:4000]
            return self._complete(state, payload)

        payload = {
            "status": status,
            "format": output.artifact_format,
            "manifest": output.manifest,
            "eval_report": output.eval_report or None,
            "tokens_processed": tokens,
        }
        if status == "completed" and output.examples:
            payload["examples"] = output.examples
        if status == "stopped_budget":
            # The server tells budget stops (resume with a higher cap) from balance stops
            # (top up) by this; the trainer's own cap check is a budget stop.
            payload["stop_reason"] = (
                "insufficient_balance" if state.stop_reason == "insufficient_balance" else "budget"
            )
        oversized_bundle = None
        artifact_dir = Path(output.artifact_dir)
        if artifact_dir.is_dir() and any(artifact_dir.iterdir()):
            self._phase(state, "uploading")
            bundle = job_dir / "artifact.grad.tar.gz"

            try:
                info = pack(
                    artifact_dir,
                    bundle,
                    manifest={
                        **output.manifest,
                        "format": output.artifact_format,
                        "provenance": {"source": "run", "run_id": state.job_id},
                    },
                    eval_report=output.eval_report or None,
                )
            except ValueError as exc:
                # A bundle that breaks its format spec won't pass on a retry either.
                return self._complete(
                    state,
                    {"status": "failed", "error": f"invalid artifact bundle: {exc}"[:4000], "tokens_processed": tokens},
                )
            self.telemetry.set_phase("uploading")
            try:
                payload["upload_id"] = self._until_answered(
                    "artifact upload", lambda: self._upload(state, "artifact", bundle, info.sha256, info.size_bytes)
                )
            except BundleTooLarge as exc:
                oversized_bundle = str(exc)
            else:
                payload["manifest"] = info.manifest
            pending = state.pending_checkpoint
            if pending and not self._shutdown.is_set() and state.stop_reason != "cancelled":
                _log(f"Retrying checkpoint step {pending.step} after reconnecting")
                on_checkpoint(pending.step, pending.score, pending.info, pending.metadata)
        self._phase(state, "completing")
        return self._complete(state, payload, oversized_bundle=oversized_bundle)

    def _load_dataset(self, job: dict[str, Any], job_dir: Path) -> Sequence[dict[str, Any]]:
        """The job's merged records, kept on disk (``MergedDataset``): its read plan's segments
        are downloaded and merged into one local Parquet file; only each record's split keys
        stay in memory."""
        dataset = job.get("dataset")
        if not dataset:
            return []
        plan = self.client.get_json(str(dataset["download_url"]))
        try:
            return MergedDataset.from_plan(plan, job_dir / "dataset", self.client.download_planned)
        except (pa.ArrowInvalid, duckdb.IOException, duckdb.InvalidInputException) as exc:
            # A segment cut short that still looked complete.
            raise ServerUnreachable(f"the dataset download is truncated or corrupt ({exc})") from exc

    def _load_resume(self, job: dict[str, Any], job_dir: Path) -> ResumeState | None:
        resume = job.get("resume")
        if not resume:
            return None
        archive = job_dir / "resume.grad.tar.gz"
        self.client.download(str(resume["download_url"]), archive)
        target = job_dir / "resume"
        extract_bundle(archive, target)
        archive.unlink(missing_ok=True)
        return ResumeState(step=int(resume["step"]), checkpoint_dir=target)

    def _load_base(self, job: dict[str, Any], job_dir: Path) -> BaseArtifact | None:
        """Continued training: download, verify and extract the starting artifact."""
        base = job.get("base")
        if not base:
            return None
        archive = job_dir / "base.grad.tar.gz"
        self.client.download(str(base["download_url"]), archive)
        digest = hashlib.sha256()
        with archive.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK), b""):
                digest.update(chunk)
        if digest.hexdigest() != base["sha256"]:
            raise ValueError(f"starting artifact '{base['artifact_id']}' failed its sha256 check")
        target = job_dir / "base"
        extract_bundle(archive, target)
        archive.unlink(missing_ok=True)
        return BaseArtifact(artifact_id=str(base["artifact_id"]), directory=target)

    # -- import jobs ----------------------------------------------------------

    def _run_artifact_import(
        self, job: dict[str, Any], state: _JobState, job_dir: Path
    ) -> dict[str, Any]:
        """``grad artifacts upload`` / ``import``: validate, bundle, upload, complete."""
        state.begin_setup()
        spec = job["artifact_import"]
        token = (spec.get("source") or {}).get("token")
        try:
            info = artifact_import.run(spec, workdir=job_dir, download=self.client.download)
        except (LeaseLost, WorkerAuthError):
            raise
        except artifact_import.InvalidArtifact as exc:
            return self._complete(
                state, {"status": "failed", "error_code": "invalid_artifact", "error": str(exc)[:4000]}
            )
        except (SourceUnavailableError, ServerError, ServerUnreachable) as exc:
            return self._complete(
                state,
                {"status": "failed", "error_code": "source_unavailable", "error": redact(str(exc), token)[:4000]},
            )
        self.telemetry.set_phase("uploading")
        try:
            upload_id = self._until_answered(
                "artifact upload", lambda: self._upload(state, "artifact", info.path, info.sha256, info.size_bytes)
            )
        except BundleTooLarge as exc:
            return self._complete(state, {"status": "failed", "error_code": "invalid_artifact", "error": str(exc)})
        return self._complete(
            state,
            {"status": "completed", "upload_id": upload_id, "format": spec["format"], "manifest": info.manifest},
        )

    def _run_dataset_job(self, job: dict[str, Any], state: _JobState, job_dir: Path) -> dict[str, Any]:
        """A fold (``dataset_jobs.run_fold``): its files upload as ``records`` and its result goes
        to ``/complete``."""
        state.begin_setup()
        spec = dict(job.get("dataset_job") or {})

        def upload(path: Path, sha256: str, size: int) -> str:
            return self._until_answered("fold upload", lambda: self._upload(state, "records", path, sha256, size))

        op = str(spec.get("op") or "fold")
        run = {"fold": dataset_jobs.run_fold, "filter": dataset_jobs.run_filter, "export": dataset_jobs.run_export}.get(op)
        if run is None:
            return self._complete(state, {"status": "failed", "error": f"Unknown dataset job op {op!r}."})
        try:
            extra: dict[str, Any] = {}
            if op == "fold":
                plan = f"/v1/trainer-jobs/{urllib.parse.quote(state.job_id)}/dataset?attempt={state.attempt}"
                extra["resign"] = lambda: self.client.get_json(plan)
                extra["progress"] = _fold_progress(spec)
            result = run(spec, job_dir / op, download=self.client.download_planned, upload=upload, should_stop=state.stop.is_set, **extra)
        except (LeaseLost, WorkerAuthError, _HandBack, _Unanswered):
            raise
        except InterruptedError:
            if state.lease_lost:
                raise LeaseLost() from None
            return self._complete(state, {"status": "abandoned"})
        except Exception as exc:
            if _transient(exc):
                return self._retry_later(state, str(exc))
            return self._complete(state, {"status": "failed", "error": str(exc)[:4000] or type(exc).__name__})
        _log(f"dataset job {op} on {spec.get('dataset_id')}: {result.rows_in} rows, {result.seconds:.1f} s")
        if op == "fold":
            return self._complete(state, {"status": "completed", "fold": result.payload})
        return self._complete(state, {"status": "completed", "dataset_result": result.payload})

    def _run_import(
        self, job: dict[str, Any], state: _JobState, job_dir: Path
    ) -> dict[str, Any]:
        state.begin_setup()
        spec = job.get("import") or {}
        runner = self.import_runner
        source = dict(spec.get("source") or {})
        # Provider keys and HF tokens arrive only in this claim; never echo them back.
        secrets = (source.get("secret"), source.get("token"))
        connector = spec.get("connector")
        try:
            if source.get("kind") == "upload":
                path = job_dir / "import-input"
                self.client.download(str(source["download_url"]), path)
                source = {
                    "kind": "file",
                    "path": str(path),
                    "format": source.get("format", "auto"),
                }
        except (LeaseLost, WorkerAuthError):
            raise
        except Exception as exc:
            if _transient(exc):
                return self._retry_later(state, f"download failed: {exc}")
            return self._complete(
                state, {"status": "failed", "error": redact(f"download failed: {exc}", *secrets)[:4000]}
            )

        def upload_part(part: Part) -> None:
            validate_part(part)
            upload_id = self._until_answered(
                "records upload", lambda: self._upload(state, "records", part.path, part.upload_sha256, part.size)
            )
            self._post(
                state,
                "parts",
                {
                    "seq": part.seq,
                    "upload_id": upload_id,
                    "sha256": part.sha256,
                    "count": part.count,
                    "resets": part.resets,
                    "records": part.records,
                    "score_updates": part.score_updates,
                    "detected_scores": part.scores[:1000],
                    "min_ts": part.min_ts,
                    "max_ts": part.max_ts,
                },
                # Slot wait (30s), validation (60s plus size), and transport margin.
                timeout_s=120 + part.size / 524288,
                attempts=5,
            )

        parts = PartWriter(job_dir, upload_part, id_prefix=f"{state.job_id}:{state.attempt}")

        def emit_batch(records: list[dict[str, Any]]) -> None:
            if state.stop.is_set():
                raise _StopImport()
            parts.write(records)

        def source_page(cursor: str | None) -> dict[str, Any]:
            if state.stop.is_set():
                raise _StopImport()
            return self._post(state, "source-page", {"cursor": cursor}, attempts=5)

        def source_records(
            ids: list[str], metadata_only: bool, cursor: str | None, replay_version: int | None = None,
        ) -> dict[str, Any]:
            body = {
                "version": source["dataset_version"],
                "ids": ids,
                "metadata_only": metadata_only,
                "cursor": cursor,
                **({"replay_version": replay_version} if replay_version is not None else {}),
            }
            waited = 0.0
            delays = backoff_delays(2.0, 30.0)
            while True:
                if state.stop.is_set():
                    raise _StopImport()
                try:
                    return self._post(state, "source-records", body, attempts=5)
                except ServerError as exc:
                    # The pinned version is committed but not folded yet: wait with the
                    # lease held (the heartbeat renews it) instead of spending an attempt.
                    if exc.code != "source_dataset_pending" or waited >= SOURCE_PENDING_WAIT_S:
                        raise
                delay = next(delays)
                waited += delay
                state.stop.wait(delay)

        work = job_dir / "work"
        work.mkdir()
        forced = None if connector in (None, "auto") else str(connector)

        def check_stop() -> None:
            if state.stop.is_set():
                raise _StopImport()

        try:
            if runner is connector_import_runner and bulk_import.eligible(source, forced):
                # A large JSONL upload: parsed on every core, one part per chunk.
                bulk = bulk_import.run(
                    Path(source["path"]),
                    forced,
                    workdir=work / "bulk",
                    id_prefix=f"{state.job_id}:{state.attempt}",
                    upload=upload_part,
                    check_stop=check_stop,
                )
                summary = bulk.summary
                parts.dropped, parts.reasons = bulk.dropped, bulk.reasons
            else:
                options: dict[str, Any] = (
                    {"source_records": source_records}
                    if runner is connector_import_runner and source.get("dataset_version") is not None
                    else {}
                )
                if runner is connector_import_runner and source.get("manifest") is not None:
                    options["manifest_download"] = self.client.download_planned
                summary = runner.run(
                    source,
                    forced,
                    emit_batch=emit_batch,
                    workdir=work,
                    source_page=source_page,
                    **options,
                )
                parts.close()
        except (LeaseLost, WorkerAuthError, _HandBack, _Unanswered):
            raise
        except _StopImport:
            if state.lease_lost:
                raise LeaseLost() from None
            return self._complete(state, {"status": "abandoned"})
        except Exception as exc:
            if isinstance(exc, ServerError) and exc.code == "source_dataset_version_changed":
                return self._dataset_changed(state)
            if _transient(exc):  # another attempt restages from scratch (this one's parts are dropped)
                return self._retry_later(state, redact(str(exc), *secrets))
            # A staged manifest that can't be read (bad JSON, a file it names isn't staged, a
            # shape the reader refuses) is the request's fault: grad-server doesn't count it
            # against the source.
            manifest_error = source.get("manifest") is not None and isinstance(exc, InvalidManifestError)
            return self._complete(
                state,
                {
                    "status": "failed",
                    "error": redact(str(exc), *secrets)[:4000] or type(exc).__name__,
                    **({"error_code": "invalid_source_manifest"} if manifest_error else {}),
                },
            )
        try:
            return self._complete(state, {
                "status": "completed",
                "import_summary": {
                    "dropped_count": int(summary.skipped) + parts.dropped,
                    "drop_reasons": [
                        logs.redact_secrets(redact(str(e), *secrets))[:1000]
                        for e in [*summary.errors, *parts.reasons][:101]
                    ],
                    **({"watermark": summary.watermark, "traces": int(summary.traces)} if summary.watermark is not None else {}),
                    **({"sync": summary.sync, "dataset_version": summary.dataset_version}
                       if summary.sync is not None else {}),
                },
            }, provider_sync=source.get("kind") == "provider")
        except ServerError as exc:
            if exc.code == "source_dataset_version_changed":
                return self._dataset_changed(state)
            if exc.code == "source_removed":
                return self._complete(state, {"status": "failed", "error": exc.detail})
            raise


# A provider sync's own 409s: the attempt still holds its lease, and the sync handler
# decides (retry from the new version, or fail the job), so these never mean LeaseLost.
_SOURCE_SYNC_CONFLICTS = frozenset({"source_dataset_version_changed", "source_removed"})

# How long a sync waits for its pinned dataset version to fold before handing the attempt
# back: a large dataset's fold is throttled, and waiting must not spend attempts.
SOURCE_PENDING_WAIT_S = 15 * 60


def _transient(exc: BaseException) -> bool:
    """A failure another attempt may not hit: grad-server or storage unreachable or answering
    429/5xx, a download cut short, a model download that failed on the network, this
    worker's disk full."""
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return True
    return bool(getattr(exc, "transient", False))


def detect_gpu(run: Callable[..., Any] = subprocess.run, *, uuid: str | None = None) -> dict[str, Any] | None:
    """Query nvidia-smi for the selected GPU, defaulting to the first device."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        if uuid:
            cmd.append("--id=" + (uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid))
        out = run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        name, mib = [part.strip() for part in out.splitlines()[0].split(",")[:2]]
        return {"name": name[:200], "memory_gb": round(float(mib) / 1024, 1)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


IMDS = "http://169.254.169.254"


def aws_termination_notice(timeout_s: float = 2.0) -> float | None:
    """Seconds until AWS reclaims this instance (IMDSv2 ``spot/instance-action``), or None."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirects)
    try:
        token_req = urllib.request.Request(
            f"{IMDS}/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        with opener.open(token_req, timeout=timeout_s) as resp:
            token = resp.read().decode()
        req = urllib.request.Request(
            f"{IMDS}/latest/meta-data/spot/instance-action",
            headers={"X-aws-ec2-metadata-token": token},
        )
        with opener.open(req, timeout=timeout_s) as resp:
            notice = json.loads(resp.read())
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):
        return None  # 404: no notice (or not on EC2)
    try:
        at = datetime.fromisoformat(str(notice["time"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return 0.0
    return max(0.0, (at - datetime.now(timezone.utc)).total_seconds())


def worker_from_env(env: Mapping[str, str]) -> TrainerWorker:
    """The worker `grad-trainer` runs, configured from the environment.

    GRAD_WORKER_KINDS (comma-separated, default ``train,import,trainer,dataset``) picks the jobs it
    claims (a worker that takes ``import`` also takes ``dataset``: the folds that make dataset
    versions readable):
    GPU pods take ``train``; CPU pods take ``import`` (imports and source syncs, the only
    jobs that carry workspace secrets). GRAD_WORKER_METRICS_PORT serves Prometheus
    metrics (``grad_trainer_*``) on that port.
    """
    server_url = (
        env.get("GRAD_SERVER_URL")
        or env.get("GRADIATED_BASE_URL")
        or "http://127.0.0.1:8787"
    )
    api_key = worker_token_from_env(env)
    kinds = [k.strip() for k in env.get("GRAD_WORKER_KINDS", "").split(",") if k.strip()]
    telemetry = WorkerTelemetry()
    port = env.get("GRAD_WORKER_METRICS_PORT", "").strip()
    if port:
        telemetry.serve(int(port), env.get("GRAD_WORKER_METRICS_HOST", "0.0.0.0"))
    return TrainerWorker(
        server_url=server_url,
        api_key=api_key,
        worker_id=env.get("GRAD_WORKER_ID") or None,
        lease_seconds=int(env.get("GRAD_LEASE_SECONDS", "180")),
        poll_interval_s=float(env.get("GRAD_POLL_INTERVAL_S", "1.0")),
        workdir=env.get("GRAD_WORKDIR") or None,
        kinds=kinds or JOB_KINDS,
        telemetry=telemetry,
        reclaim_grace_s=float(env.get("GRAD_RECLAIM_GRACE_SECONDS", "25")),
        termination_notice=env.get("GRAD_TERMINATION_NOTICE") or None,
        gpu=_gpu_from_env(env.get("GRAD_WORKER_GPU")),
        max_jobs=int(env["GRAD_MAX_JOBS"]) if env.get("GRAD_MAX_JOBS", "").strip() else None,
        # Not for local workers: they start for a run, and the user's GPU is not ours to keep busy.
        prewarm_kernels=env.get("GRAD_KERNEL_PREWARM", "1").strip() != "0" and not env.get("GRAD_LOCAL_WORKER_MARKER"),
    )


def _gpu_from_env(raw: str | None) -> dict[str, Any] | None | bool:
    """GRAD_WORKER_GPU: unset = detect, "none" = no GPU, else JSON {name, memory_gb}."""
    if not raw:
        return True
    if raw.strip().lower() == "none":
        return None
    value = json.loads(raw)
    if not isinstance(value, dict) or not {"name", "memory_gb"} <= value.keys():
        raise ValueError('GRAD_WORKER_GPU must be "none" or JSON {"name": ..., "memory_gb": ...}.')
    return {"name": str(value["name"]), "memory_gb": float(value["memory_gb"])}


def _fold_progress(spec: dict[str, Any], every_s: float = 30.0) -> Callable[[dict[str, Any]], None]:
    """Logs a fold's steps: each download and partition, and its buckets at most every
    ``every_s`` (and the last), so an hours-long fold shows it is moving."""
    last = [0.0]
    dataset_id = spec.get("dataset_id")

    def report(event: dict[str, Any]) -> None:
        now = time.monotonic()
        if event.get("step") == "bucket" and event.get("done") != event.get("total") and now - last[0] < every_s:
            return
        last[0] = now
        step = event.get("step")
        where = f" {event['done']}/{event['total']} buckets" if step == "bucket" else ""
        _log(f"fold of {dataset_id} version {spec.get('version')}: {step}{where}", dataset_id=dataset_id, version=spec.get("version"), **event)

    return report


def configure_device(worker: TrainerWorker) -> None:
    requested = os.environ.get("GRAD_TRAINER_DEVICE") or None
    if {"train", "trainer"}.intersection(worker.kinds) and (requested or importlib.util.find_spec("torch")):
        from .devices import select

        device = select(requested or "auto")
        if worker._gpu is True:
            # Preserve CUDA catalog thresholds using driver capacity. The torch
            # allocator can see less memory than the device's reported total.
            uuid = device.cuda_uuid
            driver = detect_gpu(uuid=uuid) if uuid and not uuid.startswith("MIG-") else None
            # A driver query can return the parent card for an unprefixed slice UUID.
            if driver and driver["memory_gb"] > math.ceil(device.memory_bytes / 2**30):
                driver = None
            worker._gpu = driver or device.gpu()
        worker.device_caps.append(f"backend_{device.backend}")
        if device.backend == "cuda":
            worker.prewarm_device = device.target
        _log(f"Training device: {device.backend} ({device.target}, {device.name})")
    if os.environ.get("GRAD_LOCAL_CPU_FALLBACK") == "1":
        worker.device_caps.append("local_cpu_fallback")


# LOCAL_WORKER_PROTOCOL 1: hold the readiness lock while serving and exit
# within the CLI drain timeout when the generation or parent disappears.
def lock_local_worker(marker: str) -> BinaryIO:
    active = Path(marker).with_name("active").open("ab")
    fcntl.flock(active, fcntl.LOCK_EX)
    active.truncate(0)  # Clear any stale pre-lock PID only after taking ownership.
    return active


def main() -> None:
    # Before torch loads: grow the CUDA cache in place instead of fragmenting it (r6: 45 -> 71 GiB).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOC_CONF)
    logs.install()
    limits.raise_open_files()
    worker = worker_from_env(os.environ)
    if os.environ.get("GRAD_WORKER_TOKEN", "").startswith("gradwr_"):
        del os.environ["GRAD_WORKER_TOKEN"]
    configure_device(worker)
    marker = os.environ.get("GRAD_LOCAL_WORKER_MARKER")
    active = None
    if marker:
        generation = os.environ["GRAD_LOCAL_WORKER_GENERATION"]
        active = lock_local_worker(marker)
        if not Path(marker).exists() or Path(marker).read_text() != generation:
            active.close()
            return

        active.write(str(os.getpid()).encode())
        active.flush()
        parent = int(os.environ.get("GRAD_LOCAL_PARENT_PID", "0"))

        def supervise() -> None:
            while not parent or os.getppid() == parent:
                try:
                    if Path(marker).read_text() != generation:
                        break
                except OSError:
                    break
                time.sleep(1)
            # Bound even a stalled upload. Only the supervised local process
            # exits, so no PID lookup or signal to another process is needed.
            deadline = threading.Timer(35, os._exit, args=(70,))
            deadline.daemon = True
            deadline.start()
            worker.request_shutdown(grace_s=30)

        threading.Thread(target=supervise, daemon=True).start()
    logs.set_worker(worker_id=worker.worker_id)
    _log(
        f"worker '{worker.worker_id}' ({','.join(worker.kinds)}) polling {worker.client.base_url}",
        kinds=",".join(worker.kinds),
    )
    try:
        sys.exit(worker.serve_forever())
    finally:
        if active:
            _log("Native trainer shutting down")
            try:
                # A final empty poll releases CPU fallback immediately. Older
                # servers reject it and expire the last sighting normally.
                worker.client.timeout_s = 2
                worker.client.post_json(
                    "/v1/trainer-jobs/claim", {"worker_id": worker.worker_id, "kinds": []}, attempts=1
                )
            except Exception:
                _log("Could not withdraw worker availability; waiting for presence expiry", "warn")
            finally:
                active.truncate(0)
                active.close()


if __name__ == "__main__":
    main()
