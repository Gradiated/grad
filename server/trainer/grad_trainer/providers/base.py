"""The provider base class. A provider implements only what is specific to it:

- ``to_record(raw)``: one provider row (an API result or a line of an export file) → a grad
  record, or ``None`` to skip it
- ``auth_headers(secret)``
- ``fetch_traces(since, cursor)``: one page of traces from the provider's export API
- ``fetch_scores(since, cursor)`` + ``to_score_update(raw)``: feedback, scores and corrections,
  including late ones on old traces (optional: skip both when trace rows carry their scores)
- ``detect(row)``: optional, recognises the provider's export rows for file auto-detection
- class attributes: ``name``, ``default_host``, ``page_size``, ``requests_per_minute``,
  ``filter_keys`` / ``pushdown_filters`` (see ``filters.py``) and, rarely, ``rescan_window`` /
  ``cursor_watermark``

Everything shared (HTTP, retries, pagination guards, watermark, batching, dedupe, merging)
lives in ``http.HttpClient`` and ``sync.SyncEngine``.
"""

from __future__ import annotations

import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cached_property
from typing import Any, Callable, ClassVar

from ..errors import SourceAPIChangedError, SourceUnavailableError
from ..records import SCORE_UPDATE, is_usable
from .filters import COMMON_FILTERS, Filters
from .http import HttpClient
from .raw import ProviderObject, content_hash, merge_objects, raw_record, read_objects

Raw = dict[str, Any]
REVISION_FIELDS = (
    "updatedAt", "updated_at", "modified_at", "createdAt", "created_at", "timestamp", "startTime", "start_time", "created",
)
RESCAN_WINDOW = timedelta(seconds=float(os.environ.get("GRAD_SOURCES_RESCAN_SECONDS") or 3600))
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


@dataclass(frozen=True)
class Page:
    items: list[Raw]
    cursor: str | None = None  # the next page of this fetch; None on the last page
    resume: str | None = None  # cursor_watermark providers only: where the next sync starts


@dataclass(frozen=True)
class ScoreUpdate:
    """Scores and/or a correction for one trace, merged into its record by id."""

    trace_id: str
    scores: dict[str, float] = field(default_factory=dict)
    expected_output: Any = None
    updated_at: str | None = None  # ISO 8601; None when the provider has no update time

    def merge(self, newer: "ScoreUpdate") -> "ScoreUpdate":
        if (parse_time(newer.updated_at) or EPOCH) < (parse_time(self.updated_at) or EPOCH):
            return newer.merge(self)
        return ScoreUpdate(
            self.trace_id,
            {**self.scores, **newer.scores},
            newer.expected_output if newer.expected_output is not None else self.expected_output,
            newer.updated_at or self.updated_at,
        )

    def to_record(self, source: str) -> Raw:
        record: Raw = {"id": self.trace_id, "source": source, "metadata": {SCORE_UPDATE: True}}
        if self.scores:
            record["scores"] = dict(self.scores)
        if self.expected_output is not None:
            record["expected_output"] = self.expected_output
        if self.updated_at:
            record["timestamp"] = self.updated_at
        return record


@dataclass(frozen=True)
class SourceSpec:
    """A configured source. ``pull`` is the job-scoped page function the worker hands to
    providers that read through grad-server (``gradiated``)."""

    host: str | None = None
    secret: str = field(default="", repr=False)
    project: str | None = None
    filters: dict[str, Any] = field(default_factory=dict)
    pull: Callable[[str | None], dict[str, Any]] | None = field(default=None, repr=False)
    project_scope: str | None = None


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def parse_time(value: Any) -> datetime | None:
    """ISO 8601 (``Z``, offsets, or naive = UTC) or epoch seconds/milliseconds → aware datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            f = float(value)
            if not math.isfinite(f):
                return None
            return datetime.fromtimestamp(f / 1000 if f > 1e11 else f, timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00").replace(" ", "T", 1))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def iso_or_none(value: Any) -> str | None:
    parsed = parse_time(value)
    return iso(parsed) if parsed else None


def identifier(value: Any) -> str | None:
    return str(value) if isinstance(value, (str, int)) and value != "" else None


class Provider(ABC):
    name: ClassVar[str]
    default_host: ClassVar[str | None] = None
    page_size: ClassVar[int] = 100
    requests_per_minute: ClassVar[float | None] = None
    # Scores are re-fetched from min(watermark, now - rescan_window), so edits that keep their
    # creation time still land. Bounded (GRAD_SOURCES_RESCAN_SECONDS, default 1 h): a busy
    # source re-reads only that much feedback per sync. None: the provider's own cursor covers
    # late scores (Braintrust's _xact_id, the Gradiated Cloud cursor).
    rescan_window: ClassVar[timedelta | None] = RESCAN_WINDOW
    # True: the provider returns Page.resume (an opaque cursor) and the engine stores that as
    # the watermark instead of a timestamp.
    cursor_watermark: ClassVar[bool] = False
    # True: a trace arrives as multiple per-generation rows (e.g. PostHog $ai_generation events
    # streamed from ai_events followed by legacy events), so SyncEngine skips empty-message
    # rows and prevents older/lower-revision generations from overwriting newer ones.
    multi_generation_traces: ClassVar[bool] = False
    # The filter keys this provider accepts (grad-server returns 422 for any other), and the
    # ones it sends to the provider's API. The engine applies every common key after fetching.
    filter_keys: ClassVar[frozenset[str]] = COMMON_FILTERS
    # MergeSync merges a trace's objects into one record, so a provider may fetch child
    # objects; the legacy SyncEngine maps each row on its own and needs trace roots only.
    whole_traces: bool = False
    # A full rescan sends only the provider's own filter keys, so traces the common filters
    # now exclude come back and the merge hides them.
    full_rescan: bool = False
    pushdown_filters: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: SourceSpec | None = None, **http_options: Any) -> None:
        self.spec = spec or SourceSpec()
        self._http_options = http_options
        self._sync_until: datetime | None = None
        self.notes: list[str] = []

    def note(self, message: str) -> None:
        if message not in self.notes:
            self.notes.append(message)

    # -- mapping (file imports and live sync) ----------------------------------------

    @abstractmethod
    def to_record(self, raw: Raw) -> Raw | None: ...

    def to_score_update(self, raw: Raw) -> ScoreUpdate | None:
        return None

    def object_project(self, raw: Raw) -> str:
        return str(raw.get("projectId") or raw.get("project_id") or self.spec.project_scope or self.spec.project or "default")

    def record_id(self, trace_id: str, *, project: str | None = None) -> str:
        host = (self.spec.host or self.default_host or "").rstrip("/")
        digest = content_hash([self.name, host, project or self.object_project({}), trace_id])
        return f"record_{digest[:40]}"

    def trace_id(self, raw: Raw) -> str | None:
        return identifier(raw.get("trace_id") or raw.get("id") or raw.get("uuid"))

    def score_trace_id(self, raw: Raw) -> str | None:
        return identifier(raw.get("trace_id") or raw.get("run_id"))

    def object_time(self, obj: ProviderObject) -> str | None:
        raw = obj.payload
        if obj.kind == "score":
            return iso_or_none(raw.get("created_at") or raw.get("timestamp") or raw.get("updated_at"))
        return iso_or_none(raw.get("start_time") or raw.get("created") or raw.get("timestamp") or raw.get("created_at"))

    def object_revision(self, raw: Raw) -> str | None:
        for key in REVISION_FIELDS:
            if revision := iso_or_none(raw.get(key)):
                return revision
        return None

    def provider_object(self, raw: Raw, trace_id: str, kind: str, *, omissions: tuple[str, ...] = ()) -> ProviderObject:
        return ProviderObject.create(
            provider=self.name,
            project=self.object_project(raw),
            trace_id=trace_id,
            kind=kind,
            # Gradiated Cloud feedback carries its ID as score_id.
            object_id=identifier(raw.get("id") or raw.get("uuid") or raw.get("score_id")),
            revision=self.object_revision(raw),
            payload=raw,
            omissions=omissions,
        )

    def trace_object(self, raw: Raw) -> ProviderObject | None:
        trace_id = self.trace_id(raw)
        return self.provider_object(raw, trace_id, "trace") if trace_id else None

    def score_object(self, raw: Raw) -> ProviderObject | None:
        trace_id = self.score_trace_id(raw)
        return self.provider_object(raw, trace_id, "score") if trace_id else None

    def merge_objects(self, existing: list[ProviderObject], incoming: list[ProviderObject]) -> list[ProviderObject]:
        return merge_objects(existing, incoming)

    def map_trace(self, objects: list[ProviderObject]) -> Raw | None:
        latest = max((obj for obj in objects if obj.kind == "trace"), key=lambda obj: obj.order, default=None)
        return self.to_record(latest.payload) if latest is not None else None

    def map_scores(self, record: Raw, objects: list[ProviderObject]) -> None:
        scores = dict(record.get("scores") or {})
        for obj in sorted((obj for obj in objects if obj.kind == "score"), key=lambda obj: obj.order):
            update = self.to_score_update(obj.payload)
            if update is None:
                continue
            scores.update(update.scores)
            if update.expected_output is not None:
                record["expected_output"] = update.expected_output
        if scores:
            record["scores"] = scores

    def map_objects(self, objects: list[ProviderObject], *, record_id: str | None = None) -> Raw | None:
        if not objects:
            return None
        record = self.map_trace(objects)
        if record is None or not is_usable(record):
            return None

        self.map_scores(record, objects)
        record["id"] = record_id or self.record_id(objects[0].trace_id, project=objects[0].project)
        record["raw"] = raw_record(sorted(objects, key=lambda obj: obj.identity))
        return record

    def map_stored(self, raw: Raw, *, record_id: str) -> Raw | None:
        return self.map_objects(read_objects(raw), record_id=record_id)

    @classmethod
    def detect(cls, row: Raw) -> bool:
        return False

    # -- live sync ----------------------------------------------------------------------

    @abstractmethod
    def auth_headers(self, secret: str) -> dict[str, str]: ...

    @abstractmethod
    def fetch_traces(self, since: str | None, cursor: str | None) -> Page: ...

    def fetch_scores(self, since: str | None, cursor: str | None) -> Page:
        return Page([])

    # -- helpers ------------------------------------------------------------------------

    @cached_property
    def filters(self) -> Filters:
        return Filters(self.spec.filters)

    @property
    def query_filters(self) -> Filters:
        """The filters a fetch sends to the provider's API (see ``full_rescan``)."""
        if not self.full_rescan:
            return self.filters
        return Filters({k: v for k, v in self.filters.raw.items() if k not in COMMON_FILTERS})

    def window_start(self, since: str | None) -> str | None:
        """Where a time-ordered trace fetch starts: ``since``, raised to the ``from`` filter."""
        start, at = self.query_filters.start, parse_time(since)
        return iso(start) if start and (at is None or at < start) else since

    def window_end(self) -> str | None:
        """The ``to`` filter (exclusive), for the provider's upper time bound."""
        end = self.query_filters.end
        if self._sync_until is not None:
            end = min(end, self._sync_until) if end else self._sync_until
        return iso(end) if end else None

    def set_sync_window(self, until: datetime) -> None:
        self._sync_until = until

    def sync_window_end(self) -> str | None:
        return iso(self._sync_until) if self._sync_until else None

    @cached_property
    def http(self) -> HttpClient:
        host = self.spec.host or self.default_host
        if not host:
            raise SourceUnavailableError(f"The {self.name} source needs a host.")
        secret = self.spec.secret
        return HttpClient(
            host,
            headers=self.auth_headers(secret),
            secrets=(secret, *secret.split(":")),
            # The documented default can be raised for a bigger plan (Langfuse Pro: 1000).
            requests_per_minute=float(
                os.environ.get(f"GRAD_SOURCES_{self.name.upper()}_REQUESTS_PER_MINUTE") or self.requests_per_minute or 0
            )
            or None,
            **self._http_options,
        )

    def set_deadline(self, deadline: float) -> None:
        """No request starts or continues after ``deadline`` (``time.monotonic()``): a sync's cap."""
        self._http_options["deadline"] = deadline
        if "http" in self.__dict__:
            self.http.deadline = deadline

    def require_project(self) -> str:
        if not self.spec.project:
            raise SourceUnavailableError(f"The {self.name} source needs a project.")
        return self.spec.project

    def items(self, body: Any, *keys: str) -> list[Raw]:
        """``body[keys...]`` as a list of objects, or a typed error naming what was missing."""
        value = body
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if not isinstance(value, list):
            raise SourceAPIChangedError(f"{self.name} response has no '{'.'.join(keys) or 'list'}' list")
        return [v for v in value if isinstance(v, dict)]
