"""Typed objects returned by the API, with the documented convenience methods.

Every object is a dataclass with attribute access to the fields in ``spec/openapi.yaml``,
``.raw`` (the JSON the server sent, including any newer fields), ``obj["field"]`` and
``to_dict()``. Objects returned by :class:`grad.Grad` have blocking convenience methods.
"""

from __future__ import annotations

import builtins
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from itertools import islice
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeVar

from ._errors import EvalFailedError, NotAvailableInV0Error, PaginationLoopError, RunFailedError
from ._format import format_eval_plan, format_eval_summary, format_plan, format_render, format_usage_summary
from .media import MediaItem
from .records import Trajectory

if TYPE_CHECKING:
    from ._env_evals import GateResult

T = TypeVar("T")
A = TypeVar("A", bound="APIObject")

__all__ = [
    "APIObject",
    "ApiKey",
    "Artifact",
    "AttrDict",
    "Checkpoint",
    "CursorTrail",
    "CreatedApiKey",
    "ArtifactImport",
    "Dataset",
    "Eval",
    "EvalFailures",
    "EvalModelSummary",
    "EvalOutput",
    "EvalPlan",
    "EvalReport",
    "EvalResult",
    "ImportJob",
    "MediaObject",
    "MetricPoint",
    "Model",
    "Page",
    "Plan",
    "RenderPreview",
    "RouterParetoSummary",
    "Run",
    "RunInterruption",
    "RunEvent",
    "UsageRecord",
    "UsageSummary",
    "UsageTotal",
    "PhaseEvent",
    "MetricEvent",
    "CheckpointEvent",
    "AttemptEvent",
    "WarningEvent",
    "LogEvent",
    "CompletedEvent",
]

TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "stopped_budget", "stopped_balance"})
TERMINAL_EVAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
TERMINAL_IMPORT_STATUSES = frozenset({"completed", "failed"})


class AttrDict(dict[str, Any]):
    """A dict that also allows attribute access (``report.eval_loss`` or ``report["eval_loss"]``)."""

    def __getattr__(self, key: str) -> Any:
        if key.startswith("__"):
            raise AttributeError(key)
        try:
            value = self[key]
        except KeyError:
            known = ", ".join(sorted(self)) or "none"
            raise AttributeError(f"No field {key!r} (fields: {known}).") from None
        return AttrDict(value) if isinstance(value, dict) and not isinstance(value, AttrDict) else value


def _attrdict(value: Any, _client: Any) -> Any:
    return AttrDict(value) if isinstance(value, Mapping) else value


@dataclass(kw_only=True, repr=False, eq=False)
class APIObject:
    """Base of every API object: typed fields plus ``.raw`` and ``obj["field"]``."""

    raw: dict[str, Any] = field(default_factory=dict)
    _client: Any = None

    _repr_fields: ClassVar[tuple[str, ...]] = ("id",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {}
    _aliases: ClassVar[dict[str, str]] = {}
    """Field name -> JSON key, for keys that are Python keywords (``from_`` is ``from``)."""

    @classmethod
    def from_api(cls: builtins.type[A], data: Mapping[str, Any] | None, client: Any = None) -> A:
        """Build the object from a JSON response."""
        payload = dict(data or {})
        kwargs: dict[str, Any] = {}
        converters = getattr(cls, "_converters", {})
        for f in fields(cls):
            if f.name in ("raw", "_client"):
                continue
            key = cls._aliases.get(f.name, f.name)
            if key in payload:
                value = payload[key]
            elif f.default is not MISSING:
                value = f.default
            elif f.default_factory is not MISSING:
                value = f.default_factory()
            else:
                value = None
            conv = converters.get(f.name)
            if conv is not None and value is not None:
                value = conv(value, client)
            kwargs[f.name] = value
        return cls(raw=payload, _client=client, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raw = self.__dict__.get("raw") or {}
        if name in raw:
            return raw[name]
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}.")

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    # Mark APIObject non-iterable by default so Python does not fall back to the
    # legacy __getitem__(0) sequence protocol (which raises a confusing KeyError(0)).
    # Iterable subclasses such as Page and EvalFailures override __iter__.
    __iter__: ClassVar[Any] = None

    def get(self, key: str, default: Any = None) -> Any:
        """``raw.get(key, default)``."""
        return self.raw.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """A copy of the JSON the server returned."""
        return dict(self.raw)

    def _update_from(self, other: APIObject) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(other, f.name))

    def _need_client(self) -> Any:
        if self._client is None:
            raise RuntimeError(f"This {type(self).__name__} is not bound to a client; get it through Grad() to call methods.")
        return self._client

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.raw == other.raw

    def __repr__(self) -> str:
        parts = []
        for name in self._repr_fields:
            value = getattr(self, name, None)
            if value is not None:
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


# ------------------------------------------------------------------------------- pages


MAX_COLLECT_ITEMS = 200_000
"""Upper bound on items a collect-all helper (``to_list()``, ``checkpoints()``, ``failures()``) buffers."""


def _too_many(endpoint: str, cursor: Any, max_items: int) -> PaginationLoopError:
    return PaginationLoopError(
        endpoint,
        str(cursor or ""),
        message=f"{endpoint} returned more than {max_items:,} items; iterate the pages instead of collecting them all.",
    )


class CursorTrail:
    """Remembers the cursors a list walk has followed so a server that repeats one cannot loop it forever.

    :meth:`follow` returns the cursor to request next, or ``None`` when the walk is over
    (no ``next_cursor``, or an empty page unless ``allow_empty=True``), and raises :class:`grad.PaginationLoopError`
    when ``next_cursor`` repeats a cursor this walk already requested.
    """

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._seen: dict[str, None] = {}
        self._lock = Lock()

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            return {"endpoint": self.endpoint, "_seen": self._seen.copy()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = Lock()

    def _record(self, cursor: str) -> None:
        if cursor in self._seen:
            raise PaginationLoopError(self.endpoint, cursor)
        self._seen[cursor] = None

    def _advance(self, depth: int, cursor: str, *, root: bool) -> CursorTrail:
        """Extend this walk in place, copying only the common prefix when it branches."""
        with self._lock:
            trail = self
            if root or depth < len(self._seen):
                # The root never retains a completed walk. Revisiting a later page
                # keeps its ancestors but discards cursors from the previous suffix.
                trail = CursorTrail(self.endpoint)
                trail._seen = dict.fromkeys(islice(self._seen, depth))
            trail._record(cursor)
            return trail

    def follow(self, next_cursor: Any, data: Sequence[Any], *, allow_empty: bool = False) -> str | None:
        """The next cursor to request after a page with ``data`` and ``next_cursor``."""
        if not next_cursor or (not data and not allow_empty):
            return None
        cursor = str(next_cursor)
        with self._lock:
            self._record(cursor)
        return cursor


class Page(Generic[T]):
    """One page of a list endpoint. Iterating it walks every following page too.

    The walk stops at an empty page and raises :class:`grad.PaginationLoopError` if the
    server repeats a cursor, so a buggy server cannot make iteration loop forever.
    Iterating again reuses this page and fetches later pages afresh. Changes on the
    server can shift page boundaries, so call the list endpoint again for a fresh first page.
    """

    def __init__(
        self,
        data: list[T],
        next_cursor: str | None,
        fetch_next: Callable[[str], Page[T]] | None = None,
        *,
        trail: CursorTrail | None = None,
    ) -> None:
        self.data = data
        self.next_cursor = next_cursor
        self._fetch_next = fetch_next
        self._trail = trail or CursorTrail("list")
        self._depth = len(self._trail._seen)
        self._root = True

    @property
    def has_more(self) -> bool:
        """True when another page exists (an empty page ends the list)."""
        return bool(self.next_cursor) and bool(self.data)

    def next_page(self) -> Page[T] | None:
        """Fetch the next page, or ``None`` at the end."""
        if self._fetch_next is None or not self.has_more:
            return None
        cursor = str(self.next_cursor)
        trail = self._trail._advance(self._depth, cursor, root=self._root)
        page = self._fetch_next(cursor)
        page._trail = trail
        page._depth = self._depth + 1
        page._root = False
        return page

    def iter_pages(self) -> Iterator[Page[T]]:
        """Yield this page and every following page."""
        page: Page[T] | None = self
        while page is not None:
            yield page
            page = page.next_page()

    def __iter__(self) -> Iterator[T]:
        for page in self.iter_pages():
            yield from page.data

    def to_list(self, *, max_items: int = MAX_COLLECT_ITEMS) -> list[T]:
        """Collect every item of every page (raises :class:`grad.PaginationLoopError` past ``max_items``)."""
        items: list[T] = []
        for page in self.iter_pages():
            items.extend(page.data)
            if len(items) > max_items:
                raise _too_many(self._trail.endpoint, page.next_cursor, max_items)
        return items

    def __repr__(self) -> str:
        return f"Page({len(self.data)} items, has_more={self.has_more})"


# ------------------------------------------------------------------------------ models


@dataclass(kw_only=True, repr=False, eq=False)
class Model(APIObject):
    """A trainable base model from the server catalog (the price source for plans)."""

    id: str
    hf_repo: str | None = None
    family: str | None = None
    modalities: list[str] = field(default_factory=lambda: ["text"])
    adapters: list[str] = field(default_factory=list)
    recipes: list[str] = field(default_factory=list)
    default_for: list[str] = field(default_factory=list)
    price_per_million_tokens_usd: float | None = None
    max_context_tokens: int | None = None
    template_revision: str | None = None
    calibrated_lrs: dict[str, float] = field(default_factory=dict)
    min_gpu_memory_gb: float | None = None
    """GPU memory training this base needs at the recipe defaults (v0 trains on one 80 GB GPU)."""

    def __str__(self) -> str:
        return self.id


# ---------------------------------------------------------------------------- datasets


@dataclass(kw_only=True, repr=False, eq=False)
class DatasetVersion(APIObject):
    """One version's readiness, provenance and row counts."""

    version: int
    state: str
    kind: str
    created_at: str
    ready_at: str | None = None
    job_id: str | None = None
    eval_id: str | None = None
    provider: str | None = None
    record_count: int | None = None
    record_count_exact: bool = False
    counts: AttrDict | None = None

    _repr_fields = ("version", "state", "kind", "record_count")
    _converters = {"counts": _attrdict}


@dataclass(kw_only=True, repr=False, eq=False)
class Dataset(APIObject):
    """A versioned dataset. Every push appends a new version; runs pin the version they used."""

    id: str
    name: str
    workspace_id: str | None = None
    version: int = 0
    #: The latest readable version (None from a server before folds).
    ready_version: int | None = None
    record_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None
    console_url: str | None = None

    _repr_fields = ("name", "version", "record_count")

    def __str__(self) -> str:
        return self.name


    def refresh(self) -> Dataset:
        """Reload from the server (in place) and return ``self``."""
        self._update_from(self._need_client().datasets.get(self.name))
        return self

    def delete(self) -> None:
        """Delete this dataset and its versions (raises :class:`grad.ConflictError` while referenced)."""
        self._need_client().datasets.delete(self.name)

    def count(self) -> int:
        """Current number of records (reloads the dataset)."""
        return self.refresh().record_count

    def push(self, records: Any, **kwargs: Any) -> Dataset:
        """Append records or a file (see ``client.datasets.push``); updates ``self``."""
        self._update_from(self._need_client().datasets.push(self.name, records, **kwargs))
        return self

    def import_file(
        self, path: str | Path, *,
        connector: str = "auto",
        format: str = "auto",
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> ImportJob:
        """Upload a JSONL/JSON/Parquet file and start an import job; call ``.wait()`` on it."""
        job: ImportJob = self._need_client().datasets.import_file(
            self.name, path, connector=connector, format=format, metadata=metadata, idempotency_key=idempotency_key,
        )
        return job

    def render(self, **kwargs: Any) -> RenderPreview:
        """Preview chat-template rendering and loss masks (see ``client.datasets.render``)."""
        preview: RenderPreview = self._need_client().datasets.render(self.name, **kwargs)
        return preview

    def records(
        self,
        *,
        version: int | None = None,
        limit: int | None = None,
        page_size: int | None = None,
    ) -> Iterator[AttrDict]:
        """Iterate the records of a version (the latest by default), scores merged in.

        ``limit`` caps the total number of yielded records; ``page_size`` controls the
        per-request server page size.
        """
        records: Iterator[AttrDict] = self._need_client().datasets.records(
            self.name, version=version, limit=limit, page_size=page_size
        )
        return records

    def versions(self, *, limit: int | None = None) -> Page[DatasetVersion]:
        """Dataset versions, newest first. Iteration follows every page."""
        versions: Page[DatasetVersion] = self._need_client().datasets.versions(self.name, limit=limit)
        return versions

    def record(self, record_id: str, *, version: int | None = None, include_raw: bool = False) -> AttrDict | None:
        """Look up one record. Missing record IDs return ``None``."""
        record: AttrDict | None = self._need_client().datasets.record(self.name, record_id, version=version, include_raw=include_raw)
        return record

    def score(self, rubric: Any, **kwargs: Any) -> DatasetScoring:
        """Score the records with a ``Judge``/``Scorer``/``Rubric`` server-side; ``.wait()`` returns
        the dataset with the scores (see ``client.datasets.score``)."""
        scoring: DatasetScoring = self._need_client().datasets.score(self, rubric, **kwargs)
        return scoring

    def filter(self, fn: Any = None, **kwargs: Any) -> Dataset:
        """A filtered view: ``filter(scores={"resolved": ">=0.8"})`` on the server, or
        ``filter(lambda t: ...)`` run locally (see ``client.datasets.filter``)."""
        view: Dataset = self._need_client().datasets.filter(self, fn, **kwargs)
        return view
    def add_source(
        self,
        provider: Any = None,
        *,
        integration: Any = None,
        project: str | None = None,
        filters: Mapping[str, Any] | None = None,
        schedule: str | None = None,
        idempotency_key: str | None = None,
        **limits: Any,
    ) -> Source:
        """Sync traces from an integration (``integration="langfuse"`` or an Integration), or by
        provider (``grad.sources.Langfuse(...)``: the workspace's only integration of it).
        ``schedule`` is a five-field UTC cron; leave it out to sync only on request. ``limits``:
        ``sample_rate``, ``max_records_per_sync``, ``max_records_per_day``, ``version_interval``."""
        source: Source = self._need_client().sources.create(
            self.name,
            provider,
            integration=integration,
            project=project,
            filters=filters,
            schedule=schedule,
            idempotency_key=idempotency_key,
            **limits,
        )
        return source

    def sources(self) -> list[Source]:
        """The sources syncing into this dataset."""
        found: list[Source] = list(self._need_client().sources.list(dataset=self.name))
        return found


@dataclass(kw_only=True, repr=False, eq=False)
class Integration(APIObject):
    """A connection to a provider (Langfuse, Hugging Face, W&B, ...) that sources, HF imports and
    training loggers use. Credentials are write-only and never returned; ``status`` is the last
    connection test's result (``pending`` until verified, ``active`` when it passed, or ``failing`` with ``last_error``), and
    ``used_by`` what references it."""

    name: str
    provider: str = ""
    host: str = ""
    id: str | None = None
    workspace_id: str | None = None
    status: str = "pending"
    last_error: str | None = None
    last_checked_at: str | None = None
    used_by: AttrDict = field(default_factory=AttrDict)
    created_at: str | None = None
    updated_at: str | None = None

    _repr_fields = ("name", "provider", "host", "status")
    _converters = {"used_by": _attrdict}

    def __str__(self) -> str:
        return self.name

    def test(self) -> Integration:
        """Test the connection (one cheap authenticated call to the provider); updates ``status``
        in place and returns ``self``."""
        self._update_from(self._need_client().integrations.test(self.name))
        return self

    def update(self, **changes: Any) -> Integration:
        """Rotate credentials or change the host (see ``client.integrations.update``); updates
        ``self`` and returns it. Paused sources that use it resume."""
        self._update_from(self._need_client().integrations.update(self.name, **changes))
        return self

    def refresh(self) -> Integration:
        """Reload from the server (in place) and return ``self``."""
        self._update_from(self._need_client().integrations.get(self.name))
        return self

    def delete(self) -> None:
        """Delete it (409 :class:`grad.ConflictError` with ``used_by`` while anything uses it)."""
        self._need_client().integrations.delete(self.name)


@dataclass(kw_only=True, repr=False, eq=False)
class Source(APIObject):
    """An observability provider synced into a dataset.

    A source feeds exactly one dataset; a dataset can have several sources. Deleting the dataset
    deletes its sources. A source starts at most one sync a minute. ``status`` is ``"paused"``
    after 10 failed syncs in a row (``paused_reason`` says why, ``last_error`` holds the last
    error); ``sync()`` or rotating its integration's credentials resumes it.
    """

    id: str
    dataset: str
    provider: AttrDict = field(default_factory=AttrDict)
    workspace_id: str | None = None
    schedule: str | None = None
    sample_rate: float = 1.0
    max_records_per_sync: int | None = None
    max_records_per_day: int | None = None
    records_today: int = 0
    version_interval: int = 900
    pending_records: int = 0
    next_sync_at: str | None = None
    status: str = "active"
    paused_reason: str | None = None
    last_error: str | None = None
    last_error_at: str | None = None
    consecutive_failures: int = 0
    pending_full: bool = False
    reconciliation_seconds: int | None = None
    last_synced_at: str | None = None
    last_sync: AttrDict | None = None
    created_at: str | None = None
    updated_at: str | None = None

    _repr_fields = ("id", "dataset", "schedule", "filters", "sample_rate")
    _converters = {"provider": _attrdict, "last_sync": _attrdict}

    @property
    def kind(self) -> str:
        """The provider (``langfuse``, ``langsmith``, ...)."""
        return str(self.provider.get("kind", ""))

    @property
    def filters(self) -> dict[str, Any]:
        """The effective filters, as the server validated them (single values as lists)."""
        return dict(self.provider.get("filters") or {})

    def update(self, **changes: Any) -> Source:
        """Change filters, ``sample_rate``, the record caps or the schedule from the next sync
        (see ``client.sources.update``); updates ``self`` and returns it."""
        self._update_from(self._need_client().sources.update(self.id, **changes))
        return self

    def refresh(self) -> Source:
        """Reload from the server (in place) and return ``self``."""
        self._update_from(self._need_client().sources.get(self.id))
        return self

    def sync(
        self,
        *,
        full: bool = False,
        from_time: str | None = None,
        to_time: str | None = None,
        replay: bool = False,
        manifest: Mapping[str, Any] | None = None,
    ) -> ImportJob:
        """Sync, repair a range, or replay the mapping (see ``client.sources.sync``)."""
        job: ImportJob = self._need_client().sources.sync(
            self.id, full=full, from_time=from_time, to_time=to_time, replay=replay, manifest=manifest,
        )
        return job

    def delete(self) -> None:
        """Disconnect the source. The dataset and its versions stay."""
        self._need_client().sources.delete(self.id)

    def remove(self) -> None:
        """Deprecated: use :meth:`delete`."""
        warnings.warn("Source.remove() is deprecated; use Source.delete()", DeprecationWarning, stacklevel=2)
        self.delete()


@dataclass(kw_only=True, repr=False, eq=False)
class ImportJob(APIObject):
    """An asynchronous import or source sync into a dataset."""

    id: str
    dataset: str
    status: str
    workspace_id: str | None = None
    source: dict[str, Any] = field(default_factory=dict)
    connector: str = "auto"
    attempt: int = 0
    imported_count: int = 0
    dropped_count: int = 0
    detected_scores: list[str] = field(default_factory=list)
    drop_reasons: list[str] = field(default_factory=list)
    dataset_version: int | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    sync: AttrDict | None = None
    sync_request: AttrDict | None = None

    _repr_fields = ("id", "dataset", "status", "imported_count", "dropped_count")
    _converters = {"sync": _attrdict, "sync_request": _attrdict}

    def _update_from(self, other: APIObject) -> None:
        if "sync_request" in self.raw and "sync_request" not in other.raw:
            other = type(self).from_api({**other.raw, "sync_request": self.raw["sync_request"]}, self._client)
        super()._update_from(other)

    @property
    def done(self) -> bool:
        """True once the import completed or failed."""
        return self.status in TERMINAL_IMPORT_STATUSES


    def refresh(self) -> ImportJob:
        """Reload from the server (in place)."""
        self._update_from(self._need_client().imports.get(self.id))
        return self

    def wait(self, *, timeout: float | None = None, poll_interval: float = 0.5) -> ImportJob:
        """Block until the import finishes; raises :class:`grad.ImportFailedError` if it failed."""
        from ._errors import ImportFailedError

        try:
            self._update_from(self._need_client().imports.wait(self.id, timeout=timeout, poll_interval=poll_interval))
        except ImportFailedError as error:
            self._update_from(error.job)
            error.resource = self
            raise
        return self

    def get_dataset(self) -> Dataset:
        """The dataset the records were imported into."""
        dataset: Dataset = self._need_client().datasets.get(self.dataset)
        return dataset


@dataclass(kw_only=True, repr=False, eq=False)
class RenderPreview(APIObject):
    """How records render under a model's chat template, with trained spans marked."""

    dataset: str
    model: str
    template_revision: str | None = None
    token_counts: str | None = None
    examples: list[dict[str, Any]] = field(default_factory=list)

    _repr_fields = ("dataset", "model", "template_revision")

    def __str__(self) -> str:
        return format_render(self)


@dataclass(kw_only=True, repr=False, eq=False)
class Whoami(APIObject):
    """Authenticated caller identity, workspace, and deployment mode."""

    workspace_id: str = ""
    workspace_name: str | None = None
    auth_kind: str = ""
    deployment_mode: str = ""

    _repr_fields = ("workspace_id", "auth_kind", "deployment_mode")


# -------------------------------------------------------------------------------- runs


@dataclass(kw_only=True, repr=False, eq=False)
class Plan(APIObject):
    """A $0 dry run: every resolved default, warnings, token and cost estimate. ``print(plan)``."""

    resolved_config: AttrDict = field(default_factory=AttrDict)
    dataset_version: int = 0
    usable_records: int = 0
    total_records: int = 0
    estimated_steps: int = 0
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    estimated_duration_s: int = 0
    """Cloud wall-clock estimate in seconds. Zero means unavailable, including for local workspaces."""
    min_gpu_memory_gb: float | None = None
    """GPU memory the run needs (the base's requirement plus a teacher loaded beside it)."""
    price_per_million_tokens: float = 0.0
    trained_token_fraction: float = 0.0
    labeling: dict[str, Any] | None = None
    """The labeling eval that runs first (router Judge rubrics, off-policy distillation), billed as an eval."""
    teacher: dict[str, Any] | None = None
    """On-policy distillation: the teacher's scoring tokens and cost (included in the estimate)."""
    cost_breakdown: dict[str, Any] | None = None
    """``estimated_cost_usd`` by what bills it: ``train_usd``, ``teacher_usd``, ``eval_usd`` (labeling, recipe.evals)."""
    router_summary: dict[str, Any] | None = None
    """Pre-flight router data health summary (router recipes only)."""
    warnings: list[str] = field(default_factory=list)
    max_cost_usd: float | None = None

    _repr_fields = ("estimated_steps", "estimated_tokens", "estimated_cost_usd", "estimated_duration_s")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"resolved_config": _attrdict}

    @property
    def resolved_recipe(self) -> AttrDict:
        """Alias of ``resolved_config`` (the name used in the docs)."""
        return self.resolved_config

    def __str__(self) -> str:
        return format_plan(self, self.max_cost_usd)


@dataclass(kw_only=True, repr=False, eq=False)
class MetricPoint(APIObject):
    """One training step's metrics (``m.step``, ``m.loss``, running ``m.tokens`` and ``m.cost_usd``)."""

    step: int = 0
    loss: float | None = None
    seq: int | None = None
    attempt: int | None = None
    eval_loss: float | None = None
    eval_metrics: dict[str, float | None] | None = None
    """Held-out metrics of an eval step by name (including the selection metric); ``None`` between evals."""
    grad_norm: float | None = None
    lr: float | None = None
    tokens_per_sec: float | None = None
    tokens: int = 0
    cost_usd: float = 0.0
    timestamp: str | None = None

    _repr_fields = ("step", "loss", "eval_metrics", "cost_usd")


@dataclass(kw_only=True, repr=False, eq=False)
class RunExample(APIObject):
    """A held-out example with the trained model's prediction (router and decision runs).

    ``router``: each candidate's ``scores`` (labels) and predicted ``probabilities``, the ``pick``,
    the ``oracle`` and whether the pick kept quality or was cheaper. ``decision``: per question
    ``answers[name]`` with ``gold``, ``predicted``, ``probabilities``, ``confidence``, ``correct``.
    Long messages are shortened (``truncated``)."""

    id: str = ""
    record_id: str | None = None
    session_id: str | None = None
    fold: str = "report"
    messages: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    router: AttrDict | None = None
    decision: AttrDict | None = None

    _repr_fields = ("id", "record_id", "fold")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"router": _attrdict, "decision": _attrdict}


@dataclass(kw_only=True, repr=False, eq=False)
class RunInterruption(APIObject):
    """A run's latest attempt that ended without a result (``run.last_interruption``)."""

    attempt: int = 0
    reason: str = ""
    """``lease_lost``, ``compute_reclaimed``, ``worker_error`` or ``oom``."""
    step: int = 0
    resume_step: int | None = None
    at: str | None = None
    message: str = ""

    _repr_fields = ("attempt", "reason", "step", "resume_step")


def _interruption(value: Any, client: Any) -> Any:
    return RunInterruption.from_api(value, client) if isinstance(value, Mapping) else value


@dataclass(kw_only=True, repr=False, eq=False)
class RouterParetoSummary(APIObject):
    """Router quality vs. cost on the held-out report fold, against the fallback model."""

    policy: str | None = None
    lambda_: float | None = None
    target_max_drop: float = 0.0
    routed_quality: float | None = None
    quality_drop: float | None = None
    quality_drop_ci95: list[float] | None = None
    offload_rate: float | None = None
    cost_savings_pct: float | None = None
    ece: float | None = None
    threshold: float | None = None
    temperature: float = 1.0

    _aliases = {"lambda_": "lambda"}
    _repr_fields = ("policy", "lambda_", "quality_drop", "quality_drop_ci95", "offload_rate", "cost_savings_pct", "ece")


def _pareto(value: Any, client: Any) -> Any:
    return RouterParetoSummary.from_api(value, client) if isinstance(value, Mapping) else value


@dataclass(kw_only=True, repr=False, eq=False)
class EvalReport(APIObject):
    """A run's held-out ``eval_report``: the shared core plus the fields its recipe writes.

    Fields a recipe does not write stay ``None``; every key the server sent is in ``.raw``.
    """

    metric_name: str = ""
    selected_step: int = 0
    best_step: int | None = None
    final_step: int = 0
    train_records: int = 0
    eval_records: int = 0
    warnings: list[str] = field(default_factory=list)
    eval_loss: float | None = None
    eval_token_accuracy: float | None = None
    preference_accuracy: float | None = None
    reward_margin: float | None = None
    eval_kl: float | None = None
    kl_reduction: float | None = None
    recall_at_1: float | None = None
    recall_at_5: float | None = None
    recall_at_10: float | None = None
    mrr: float | None = None
    ece: float | None = None
    candidates: list[str] | None = None
    fallback_model: str | None = None
    fallback_quality: float | None = None
    eval_examples: int | None = None
    selection_examples: int | None = None
    routes_any_traffic: bool | None = None
    selection_eval_loss: float | None = None
    heldout_eval_loss: float | None = None
    pareto_summary: RouterParetoSummary | None = None
    candidate_breakdown: AttrDict | None = None
    baselines: AttrDict | None = None
    pareto_curve: list[AttrDict] | None = None
    truncation_stats: AttrDict | None = None
    heads: AttrDict | None = None

    _repr_fields = ("metric_name", "selected_step", "eval_loss", "preference_accuracy", "eval_kl", "recall_at_10", "pareto_summary")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "pareto_summary": _pareto,
        "candidate_breakdown": _attrdict,
        "baselines": _attrdict,
        "pareto_curve": lambda value, _: [AttrDict(x) for x in value] if isinstance(value, list) else value,
        "truncation_stats": _attrdict,
        "heads": _attrdict,
    }

    @property
    def metric(self) -> float | None:
        """The value of the selection metric (``metric_name``)."""
        value = self.raw.get(self.metric_name)
        return float(value) if isinstance(value, (int, float)) else None


def _eval_report(value: Any, client: Any) -> Any:
    return EvalReport.from_api(value, client) if isinstance(value, Mapping) else value


def _metric(value: Any, client: Any) -> Any:
    return MetricPoint.from_api(value, client) if isinstance(value, Mapping) else value


@dataclass(kw_only=True, repr=False, eq=False)
class Run(APIObject):
    """A training run. ``wait()``, stream ``metrics(follow=True)``, then ``download()``."""

    id: str
    name: str
    status: str
    workspace_id: str | None = None
    local_workspace: bool = False
    compute: str | None = None
    project_id: str | None = None
    dataset_id: str | None = None
    dataset_name: str | None = None
    dataset_version: int | None = None
    recipe_kind: str | None = None
    resolved_config: AttrDict = field(default_factory=AttrDict)
    max_cost_usd: float | None = None
    price_per_million_tokens: float | None = None
    tokens_processed: int = 0
    cost_usd: float = 0.0
    current_step: int = 0
    total_steps: int = 0
    attempt: int = 0
    max_attempts: int | None = None
    phase: str | None = None
    """What the run is doing now (``queued``, ``waiting_for_compute``, ``starting``, ``loading_model``,
    ``training``, ``evaluating``, ``checkpointing``, ``uploading``, ``completing``; ``stopping`` once
    cancelled while its worker still holds it); ``None`` once the run has finished."""
    phase_since: str | None = None
    last_interruption: RunInterruption | None = None
    workers_online: int | None = None
    """While queued: workers of this kind holding a lease (all busy); ``None`` otherwise."""
    autoscaling: bool | None = None
    """While queued: ``True`` when workers scale from zero, so one is starting."""
    queue_position: int | None = None
    """While queued for a worker: about how many runs start first (fair across workspaces)."""
    queue_message: str | None = None
    """While queued for a worker: why it waits, ready to show ("Queued behind 3 runs",
    "Queued: workspace concurrency limit (8 running)", "Waiting for a GPU with ≥46 GB; ...")."""
    min_gpu_memory_gb: float | None = None
    """GPU memory (GB) the run needs; only workers with at least this much claim it."""
    latest_metric: MetricPoint | None = None
    eval_report: EvalReport | None = None
    checkpoint_evals: list[dict[str, Any]] = field(default_factory=list)
    artifact_id: str | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    finished_at: str | None = None
    console_url: str | None = None
    warnings: list[str] = field(default_factory=list)
    """On the run ``runs.create`` returns: the plan's warnings (such as another queued or running run
    with this name). Later reads leave it empty; they're also the run's first warning events."""

    _repr_fields = ("id", "name", "status", "current_step", "total_steps")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "resolved_config": _attrdict,
        "eval_report": _eval_report,
        "latest_metric": _metric,
        "last_interruption": _interruption,
    }

    @property
    def done(self) -> bool:
        """True once the run reached a terminal status."""
        return self.status in TERMINAL_RUN_STATUSES

    @property
    def succeeded(self) -> bool:
        """True when the run completed (or stopped at its budget with an artifact)."""
        return self.status == "completed" or (self.status in ("stopped_budget", "stopped_balance") and self.artifact_id is not None)

    def _no_artifact(self) -> RuntimeError:
        hint = "" if self.done else " It is still running: call run.wait() first."
        return RuntimeError(f"Run {self.id} ({self.status}) has no artifact.{hint}")


    def refresh(self) -> Run:
        """Reload from the server (in place)."""
        self._update_from(self._need_client().runs.get(self.id))
        return self

    def wait(
        self,
        *,
        timeout: float | None = None,
        on_metric: Callable[[MetricPoint], Any] | None = None,
        on_status: Callable[[Run], Any] | None = None,
        on_event: Callable[[RunEvent], Any] | None = None,
        progress: bool | None = None,
        raise_on_failure: bool = True,
    ) -> Run:
        """Block until the run finishes (in place). See ``client.runs.wait``.

        Raises :class:`grad.RunFailedError` unless the run completed; this run is updated first.
        """
        try:
            final = self._need_client().runs.wait(
                self.id,
                timeout=timeout,
                on_metric=on_metric,
                on_status=on_status,
                on_event=on_event,
                progress=progress,
                raise_on_failure=raise_on_failure,
            )
        except RunFailedError as exc:
            self._update_from(exc.run)
            raise
        self._update_from(final)
        return self

    def events(self, *, follow: bool = False, timeout: float | None = None) -> Iterator[RunEvent]:
        """The run's typed lifecycle events (see ``client.runs.events``)."""
        stream: Iterator[RunEvent] = self._need_client().runs.events(self.id, follow=follow, timeout=timeout)
        return stream

    def metrics(self, *, follow: bool = False) -> Iterator[MetricPoint]:
        """All metric points so far, or (``follow=True``) a live SSE stream until the run ends."""
        stream: Iterator[MetricPoint] = self._need_client().runs.metrics(self.id, follow=follow)
        return stream

    def cancel(self) -> Run:
        """Cancel the run (a running attempt stops and is billed)."""
        self._update_from(self._need_client().runs.cancel(self.id))
        return self

    def resume(self, *, max_cost_usd: float | None = None) -> Run:
        """Resume from the latest checkpoint, optionally raising the cap."""
        self._update_from(self._need_client().runs.resume(self.id, max_cost_usd=max_cost_usd))
        return self

    def examples(
        self, *, filter: str | None = None, q: str | None = None, question: str | None = None, cls: str | None = None, pick: str | None = None
    ) -> list[RunExample]:
        """Held-out examples with predictions (router and decision runs; see ``client.runs.examples``)."""
        examples: list[RunExample] = self._need_client().runs.examples(
            self.id, filter=filter, q=q, question=question, cls=cls, pick=pick
        )
        return examples

    def checkpoints(self) -> list[Checkpoint]:
        """Unexpired checkpoints, oldest step first."""
        checkpoints: list[Checkpoint] = self._need_client().runs.checkpoints(self.id)
        return checkpoints

    @property
    def artifact(self) -> Artifact | None:
        """The run's artifact (fetched), or ``None`` until it has one."""
        if not self.artifact_id:
            return None
        artifact: Artifact = self._need_client().artifacts.get(self.artifact_id)
        return artifact

    def download(self, path: str | Path, *, format: str | None = None, overwrite: bool = False) -> Path:
        """Download the run's artifact (see ``Artifact.download``)."""
        if not self.artifact_id:
            raise self._no_artifact()
        target: Path = self._need_client().artifacts.download(self.artifact_id, path, format=format, overwrite=overwrite)
        return target


@dataclass(kw_only=True, repr=False, eq=False)
class Checkpoint(APIObject):
    """A saved training checkpoint; ``promote(name=...)`` keeps it as an artifact."""

    id: str
    run_id: str | None = None
    trainer_id: str | None = None
    name: str | None = None
    base_model: str | None = None
    step: int = 0
    workspace_id: str | None = None
    attempt: int | None = None
    eval_score: float | None = None
    format: str | None = None
    sha256: str | None = None
    size_bytes: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    best: bool = False
    final: bool = False
    expires_at: str | None = None
    created_at: str | None = None
    console_url: str | None = None

    _repr_fields = ("id", "step", "eval_score", "best", "final")


    def promote(self, *, name: str | None = None) -> Artifact:
        """Copy this checkpoint into a new immutable artifact (``name@date-n``)."""
        artifact: Artifact = self._need_client().checkpoints.promote(self.id, name=name)
        return artifact

    def update(self, *, ttl_s: Any = ..., metadata: Mapping[str, Any] | None = None) -> Checkpoint:
        """Update this checkpoint's TTL (seconds or ``None`` for permanent) and/or metadata."""
        from .sources import UNSET

        ttl_arg = UNSET if ttl_s is ... else ttl_s
        self._update_from(self._need_client().checkpoints.update(self.id, ttl_s=ttl_arg, metadata=metadata))
        return self


# --------------------------------------------------------------------------- artifacts


@dataclass(kw_only=True, repr=False, eq=False)
class Artifact(APIObject):
    """An immutable trained artifact (``name@YYYY-MM-DD-n``)."""

    id: str
    name: str
    version: str
    workspace_id: str | None = None
    run_id: str | None = None
    checkpoint_id: str | None = None
    base_model: str | None = None
    recipe_kind: str | None = None
    format: str | None = None
    sha256: str | None = None
    size_bytes: int = 0
    manifest: AttrDict = field(default_factory=AttrDict)
    provenance: AttrDict = field(default_factory=AttrDict)
    """Where it came from: ``source`` is ``run`` (with ``run_id``), ``upload`` (``uploader``) or ``import`` (``uri``, ``hf://owner/name@<commit>``)."""
    eval_report: EvalReport | None = None
    created_at: str | None = None
    console_url: str | None = None

    _repr_fields = ("id", "format", "base_model", "size_bytes")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "manifest": _attrdict,
        "provenance": _attrdict,
        "eval_report": _eval_report,
    }

    @property
    def ref(self) -> str:
        """``name@version``, the reference you pass as ``model=``."""
        return f"{self.name}@{self.version}" if self.name and self.version else self.id

    def __str__(self) -> str:
        return self.ref


    def refresh(self) -> Artifact:
        """Reload from the server (in place)."""
        self._update_from(self._need_client().artifacts.get(self.id))
        return self

    def download(self, path: str | Path, *, format: str | None = None, overwrite: bool = False) -> Path:
        """Download and verify (SHA-256); auto-dispatches by ``self.format`` unless ``format`` is set."""
        target: Path = self._need_client().artifacts.download(self.ref, path, format=format, overwrite=overwrite)
        return target


@dataclass(kw_only=True, repr=False, eq=False)
class ArtifactImport(APIObject):
    """An upload or Hugging Face import an import worker validates and releases as an :class:`Artifact`."""

    id: str
    status: str
    name: str
    workspace_id: str | None = None
    base_model: str | None = None
    format: str | None = None
    source: AttrDict = field(default_factory=AttrDict)
    artifact_id: str | None = None
    error: str | None = None
    error_code: str | None = None
    attempt: int = 0
    created_at: str | None = None
    updated_at: str | None = None

    _repr_fields = ("id", "name", "status", "artifact_id")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"source": _attrdict}

    @property
    def done(self) -> bool:
        """True once the import completed or failed."""
        return self.status in TERMINAL_IMPORT_STATUSES

    def wait(self, *, timeout: float | None = None) -> Artifact:
        """Block until the import finishes and return the :class:`Artifact`.

        Raises :class:`grad.ArtifactImportFailedError` if the files failed validation
        (``code`` ``invalid_artifact``, ``error`` naming the file) or the source was unavailable.
        """
        artifact: Artifact = self._need_client().artifacts.wait_import(self.id, timeout=timeout)
        return artifact



@dataclass(kw_only=True, repr=False, eq=False)
class ApiKey(APIObject):
    """A scoped workspace API key (the secret is only shown once, at creation)."""

    id: str
    name: str
    prefix: str | None = None
    scopes: list[str] = field(default_factory=list)
    workspace_id: str | None = None
    created_at: str | None = None
    revoked_at: str | None = None

    _repr_fields = ("id", "name", "prefix", "scopes")


@dataclass(kw_only=True, repr=False, eq=False)
class UsageRecord(APIObject):
    """One billed increment of a run or eval attempt (``client.usage.list()``).

    ``kind`` is what the tokens paid for: ``training``, ``eval``, ``scoring``, ``labeling`` or
    ``teacher``. ``run_id`` is the run billed: the run itself, or the run whose labeling,
    teacher or checkpoint eval this is.
    """

    id: str
    kind: str
    ref_id: str
    ref_name: str | None = None
    run_id: str | None = None
    attempt: int = 0
    tokens_from: int = 0
    tokens_through: int = 0
    tokens: int = 0
    prompt_tokens: int | None = None
    sampled_tokens: int | None = None
    cost_usd: float = 0.0
    price_version: str | None = None
    #: ``grad``, or ``gateway``: on Gradiated Cloud the inference gateway bills eval tokens.
    billed_by: str = "grad"
    idempotency_key: str | None = None
    created_at: str | None = None

    _repr_fields = ("kind", "ref_id", "attempt", "tokens", "cost_usd")


@dataclass(kw_only=True, repr=False, eq=False)
class UsageTotal(APIObject):
    """Cost and tokens of one kind, run, eval or group in a :class:`UsageSummary`.

    ``key`` names a group (a UTC day or week start, a month, a model, a recipe or a kind);
    ``id``/``name`` name a top run or eval; ``kind`` is set for kinds and top refs.
    """

    key: str | None = None
    id: str | None = None
    name: str | None = None
    kind: str | None = None
    cost_usd: float = 0.0
    tokens: int = 0
    records: int = 0

    _repr_fields = ("key", "id", "name", "kind", "cost_usd", "tokens")


def _totals(value: Any, client: Any) -> Any:
    return [UsageTotal.from_api(v, client) for v in value] if isinstance(value, list) else value


@dataclass(kw_only=True, repr=False, eq=False)
class UsageSummary(APIObject):
    """Billed usage over ``[from_, to)`` (``client.usage.summary()``); ``print()`` it.

    ``by_kind``, ``top_runs``, ``top_evals`` and ``groups`` (with ``group_by``) are lists of
    :class:`UsageTotal`. ``from_`` is the JSON ``from``.
    """

    from_: str | None = None
    to: str | None = None
    cost_usd: float = 0.0
    tokens: int = 0
    sampled_tokens: int = 0
    records: int = 0
    by_kind: list[UsageTotal] = field(default_factory=list)
    top_runs: list[UsageTotal] = field(default_factory=list)
    top_evals: list[UsageTotal] = field(default_factory=list)
    group_by: str | None = None
    groups: list[UsageTotal] = field(default_factory=list)

    _repr_fields = ("from_", "to", "cost_usd", "tokens")
    _aliases: ClassVar[dict[str, str]] = {"from_": "from"}
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "by_kind": _totals,
        "top_runs": _totals,
        "top_evals": _totals,
        "groups": _totals,
    }

    def __str__(self) -> str:
        return format_usage_summary(self)


def _api_key(value: Any, client: Any) -> Any:
    return ApiKey.from_api(value, client) if isinstance(value, Mapping) else value


@dataclass(kw_only=True, repr=False, eq=False)
class CreatedApiKey(APIObject):
    """A newly created key; ``secret`` is the only copy (store it now)."""

    key: ApiKey | None = None
    secret: str = ""

    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"key": _api_key}

    def __repr__(self) -> str:
        return f"CreatedApiKey(key={self.key!r}, secret='{self.secret[:8]}…')"


# ------------------------------------------------------------------------ environments


@dataclass(kw_only=True, repr=False, eq=False)
class EnvironmentTaskMeta(APIObject):
    """Summary metadata for a single task inside a registered environment bundle."""

    name: str
    instruction_summary: str = ""
    timeout_s: float = 600.0
    cpus: float = 2.0
    memory_mb: int = 2048
    requires_compose: bool = False

    _repr_fields = ("name", "cpus", "memory_mb", "requires_compose")


def _env_tasks(value: Any, client: Any) -> Any:
    return [EnvironmentTaskMeta.from_api(v, client) for v in value] if isinstance(value, list) else value


@dataclass(kw_only=True, repr=False, eq=False)
class RegisteredEnvironment(APIObject):
    """A versioned Harbor or sandbox environment bundle registered on the server."""

    id: str
    workspace_id: str | None = None
    name: str
    version: str
    format: str = "harbor"
    bundle_sha256: str = ""
    bundle_bytes: int = 0
    task_count: int = 0
    tasks_meta: list[EnvironmentTaskMeta] = field(default_factory=list)
    default_spec: dict[str, Any] = field(default_factory=dict)
    requires_compose: bool = False
    created_at: str | None = None
    bundle_url: str | None = None

    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"tasks_meta": _env_tasks}
    _repr_fields = ("id", "name", "version", "format", "task_count")

    @property
    def ref(self) -> str:
        """Versioned reference ``name@version``."""
        return f"{self.name}@{self.version}"

    def refresh(self, *, include_bundle_url: bool = False) -> RegisteredEnvironment:
        """Reload from the server (in place) and return ``self``."""
        self._update_from(self._need_client().environments.get(self.id, include_bundle_url=include_bundle_url))
        return self

    def delete(self) -> bool:
        """Soft-delete this registered environment."""
        return bool(self._need_client().environments.delete(self.id))

    def load(self, **kwargs: Any) -> Any:
        """Fetch this environment's bundle and return a ready-to-rollout :class:`HarborEnvironment` or :class:`SandboxEnvironment`."""
        return self._need_client().environments.load(self, **kwargs)


# ------------------------------------------------------------------------------- evals


@dataclass(kw_only=True, repr=False, eq=False)
class EvalPlan(APIObject):
    """An eval dry run: tasks, model and judge calls, cost and warnings. ``print(plan)``."""

    task_source_kind: str | None = None
    dataset_version: int = 0
    estimated_tasks: int = 0
    estimated_model_calls: int = 0
    estimated_judge_calls: int = 0
    estimated_cost_usd: float = 0.0
    judge_models: list[str] = field(default_factory=list)
    local_scorers: list[str] = field(default_factory=list)
    pass_threshold: float | None = None
    warnings: list[str] = field(default_factory=list)

    _repr_fields = ("estimated_tasks", "estimated_model_calls", "estimated_cost_usd")

    def __str__(self) -> str:
        return format_eval_plan(self)


@dataclass(kw_only=True, repr=False, eq=False)
class EvalModelSummary(APIObject):
    """One model's aggregate: mean score with 95% CI, pass@k, paired delta vs baseline."""

    model: str
    overall: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    pass_at_k: dict[str, float] = field(default_factory=dict)
    vs_baseline: dict[str, float] | None = None
    tasks: int = 0
    errors: int = 0
    tokens_per_task: float = 0.0
    cost_per_1k_tasks_usd: float | None = None
    by_scorer: dict[str, float] = field(default_factory=dict)
    mean_turns: float | None = None
    parse_fail_rate: float | None = None

    _repr_fields = ("model", "overall", "ci_low", "ci_high")


def _summaries(value: Any, client: Any) -> Any:
    return [EvalModelSummary.from_api(v, client) for v in value] if isinstance(value, list) else value


@dataclass(kw_only=True, repr=False, eq=False)
class EvalOutput(APIObject):
    """One generated model output (one task × model × sample)."""

    id: str
    eval_id: str | None = None
    task_index: int | None = None
    task_id: str | None = None
    model: str | None = None
    sample_index: int = 0
    input: list[dict[str, Any]] = field(default_factory=list)
    output: str | None = None
    expected_output: Any = None
    record: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    trajectory_url: str | None = None
    usage: dict[str, int] = field(default_factory=dict)

    _repr_fields = ("id", "model", "task_id", "sample_index")

    def trajectory(self) -> Trajectory:
        """The output as a :class:`grad.Trajectory` (what local scorers receive)."""
        base = Trajectory.from_record(self.record or {})
        expected = self.expected_output if self.expected_output is not None else base.expected_output
        return Trajectory(
            messages=[*[dict(m) for m in self.input], {"role": "assistant", "content": self.output or ""}],
            session_id=base.session_id,
            group_id=base.group_id,
            tools=base.tools,
            scores=dict(base.scores),
            metrics=dict(base.metrics),
            metadata=dict(base.metadata),
            expected_output=expected,
            id=base.id,
        )


@dataclass(kw_only=True, repr=False, eq=False)
class EvalResult(APIObject):
    """One task's result for one model (combined over samples)."""

    task_id: str
    model: str
    score: float = 0.0
    passed: bool = False
    sample_scores: list[float] = field(default_factory=list)
    judge_model: str | None = None
    record: dict[str, Any] = field(default_factory=dict)

    _repr_fields = ("task_id", "model", "score", "passed")


class EvalFailures(Sequence[EvalResult]):
    """Failing tasks of an eval; ``to_dataset(name)`` saves them for the next training round."""

    def __init__(self, eval_id: str, items: list[EvalResult], client: Any) -> None:
        self.eval_id = eval_id
        self.items = items
        self._client = client

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: Any) -> Any:
        return self.items[index]

    def __iter__(self) -> Iterator[EvalResult]:
        return iter(self.items)

    def records(self) -> list[dict[str, Any]]:
        """The failing tasks' dataset records."""
        return [item.record for item in self.items if isinstance(item.record, Mapping) and item.record]

    def _records_or_raise(self) -> list[dict[str, Any]]:
        records = self.records()
        if not records:
            raise ValueError(f"Eval '{self.eval_id}' has no failing records to save.")
        return records

    def __repr__(self) -> str:
        return f"{type(self).__name__}(eval_id={self.eval_id!r}, {len(self.items)} failures)"


    def to_dataset(self, name: str, *, metadata: Mapping[str, Any] | None = None) -> Dataset:
        """Push the failing records into dataset ``name`` (tagged ``mined_from_eval``)."""
        dataset: Dataset = self._client.datasets.push(name, self._records_or_raise(), metadata={"mined_from_eval": self.eval_id, **(metadata or {})})
        return dataset


@dataclass(kw_only=True, repr=False, eq=False)
class Eval(APIObject):
    """A server-executed evaluation. ``wait()`` also runs your local Python scorers."""

    id: str
    name: str
    status: str
    workspace_id: str | None = None
    mode: str = "eval"
    models: list[str] = field(default_factory=list)
    baseline: str | None = None
    baseline_eval: AttrDict | None = None
    env: AttrDict | None = None
    task_source: dict[str, Any] = field(default_factory=dict)
    rubric: list[dict[str, Any]] = field(default_factory=list)
    samples: int = 1
    temperature: float | None = None
    max_tokens: int | None = None
    pass_threshold: float | None = None
    judge_models: list[str] = field(default_factory=list)
    local_scorers: list[str] = field(default_factory=list)
    progress: dict[str, int] = field(default_factory=dict)
    summary: list[EvalModelSummary] = field(default_factory=list)
    total_cost_usd: float = 0.0
    scored_dataset_version: int | None = None
    waiting_reason: str | None = None
    last_output_at: str | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    completed_at: str | None = None
    console_url: str | None = None

    _repr_fields = ("id", "name", "status")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "summary": _summaries,
        "baseline_eval": _attrdict,
        "env": _attrdict,
    }
    _local_rubric: Any = None
    _env_run: Any = None
    _gate: Any = None

    @property
    def gate(self) -> GateResult:
        """The gate's outcome (:class:`grad.GateResult`): ``passed``, ``regressed``, ``paired_tasks``,
        ``min_detectable_drop``, the client-side ``error_rates`` / ``errored`` and the CLI's ``exit_code``."""
        from ._env_evals import GateResult

        return GateResult.of(self, self._gate)

    @property
    def done(self) -> bool:
        """True once the eval completed, failed or was cancelled."""
        return self.status in TERMINAL_EVAL_STATUSES

    def summary_table(self, by: str | None = None, *, by_scorer: bool = False) -> str:
        """The side-by-side table: overall (95% CI), pass@k, vs baseline, optional per-scorer
        columns (``by_scorer=True``), ``mean_turns`` / ``parse_fail_rate`` (when present),
        tokens and cost per model."""
        if by not in (None, "model"):
            raise NotAvailableInV0Error(
                f"summary_table(by={by!r})",
                "the v0 server reports per-model aggregates only.",
                alternative="Use ev.summary_table(by_scorer=True) or ev.results() / ev.outputs() for per-task and per-check scores.",
            )
        summary = list(self.summary or [])
        has_turns = any(s.mean_turns is not None for s in summary)
        has_parse_fail = any(s.parse_fail_rate is not None for s in summary)
        if not by_scorer and not has_turns and not has_parse_fail:
            return format_eval_summary(self)
        return _format_eval_summary_extended(self, by_scorer=by_scorer)

    def __str__(self) -> str:
        return self.summary_table()

    def _update_from(self, other: APIObject) -> None:
        kept = (self._local_rubric, self._env_run, self._gate)
        super()._update_from(other)
        for name, value in zip(("_local_rubric", "_env_run", "_gate"), kept):
            if value is not None and getattr(other, name, None) is None:
                setattr(self, name, value)


    def refresh(self) -> Eval:
        """Reload from the server (in place)."""
        self._update_from(self._need_client().evals.get(self.id))
        return self

    def wait(self, *, timeout: float | None = None, rubric: Any = None, raise_on_failure: bool = True, on_progress: Any = None) -> Eval:
        """Block until the eval completes, scoring local ``Scorer`` functions when it awaits them.
        An agent eval (``evals.create(env=...)``) first runs its missing rollouts here
        (``on_progress(done, total)`` after each) and completes. Raises :class:`grad.EvalFailedError`
        unless the eval completed; this eval is updated first."""
        if self._env_run is not None:
            try:
                self.refresh()
                self._env_run.run(self, on_progress=on_progress)
            finally:
                self._env_run.release()
        try:
            final = self._need_client().evals.wait(self.id, timeout=timeout, rubric=rubric or self._local_rubric, raise_on_failure=raise_on_failure)
        except EvalFailedError as exc:
            self._update_from(exc.eval)
            raise
        self._update_from(final)
        return self

    def score_pending(self, rubric: Any = None) -> int:
        """Score every output still missing a local score once; returns how many were posted."""
        posted: int = self._need_client().evals.score_pending(self.id, rubric or self._local_rubric)
        return posted

    def failures(self, *, model: Any = None, threshold: float | None = None) -> EvalFailures:
        """Tasks scoring below ``threshold`` (default: the eval's pass threshold)."""
        failures: EvalFailures = self._need_client().evals.failures(self.id, model=model, threshold=threshold)
        return failures

    def results(self, *, model: Any = None) -> Page[EvalResult]:
        """Per-task, per-model results."""
        page: Page[EvalResult] = self._need_client().evals.results(self.id, model=model)
        return page

    def outputs(self, *, model: Any = None, fields: Any = None) -> Page[EvalOutput]:
        """Generated outputs with their per-check scores (or ``fields="key"`` for resume keys)."""
        page: Page[EvalOutput] = self._need_client().evals.outputs(self.id, model=model, fields=fields)
        return page

    def cancel(self) -> Eval:
        """Cancel the eval (in place)."""
        self._update_from(self._need_client().evals.cancel(self.id))
        return self


class DatasetScoring:
    """A ``dataset.score(...)`` job: an eval in mode ``score`` over the dataset's own answers.

    ``wait()`` blocks (running local ``Scorer`` functions when asked), then returns the dataset;
    its version ``eval.scored_dataset_version`` carries the scores in ``record.scores``.
    """

    def __init__(self, ev: Eval) -> None:
        self.eval = ev

    @property
    def id(self) -> str:
        return self.eval.id

    @property
    def status(self) -> str:
        return self.eval.status

    @property
    def total_cost_usd(self) -> float:
        return self.eval.total_cost_usd

    def __repr__(self) -> str:
        return f"<DatasetScoring {self.eval.id} {self.eval.status}>"

    def wait(self, *, timeout: float | None = None) -> Dataset:
        """Block until scored; returns the dataset (``refresh()``-ed, latest version)."""
        self.eval.wait(timeout=timeout)
        dataset: Dataset = self.eval._need_client().datasets.get(str(self.eval.task_source.get("dataset")))
        return dataset


# --------------------------------------------------------------------------------------
# Run events (GET /v1/runs/{id}/events): one typed object per ``type``
# --------------------------------------------------------------------------------------


@dataclass(kw_only=True, repr=False, eq=False)
class _RunEventBase(APIObject):
    type: str = ""
    run_id: str = ""
    seq: int = 0
    """Position in the run's event sequence (the SSE event id)."""
    attempt: int = 1
    timestamp: str | None = None

    _repr_fields: ClassVar[tuple[str, ...]] = ("seq", "attempt")


@dataclass(kw_only=True, repr=False, eq=False)
class PhaseEvent(_RunEventBase):
    """The run entered ``phase`` (``queued`` ... ``completing``, or ``stopping`` after a cancel)."""

    phase: str = ""
    step: int = 0
    workers_online: int | None = None
    autoscaling: bool | None = None
    queue_position: int | None = None
    """``queued``/``waiting_for_compute``: about how many runs start first, when the phase began."""
    message: str | None = None
    """``queued``/``waiting_for_compute``: why the run waits, ready to show (``None``: next in line)."""
    gpu: dict[str, Any] | None = None
    """``starting``: the worker's GPU, ``{"name", "memory_gb"}`` (``None`` without one)."""

    _repr_fields = ("seq", "attempt", "phase", "step")


@dataclass(kw_only=True, repr=False, eq=False)
class MetricEvent(_RunEventBase):
    """One training step's metrics (``event.metric``)."""

    step: int = 0
    metric: MetricPoint = field(default_factory=MetricPoint)

    _repr_fields = ("seq", "step", "metric")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"metric": _metric}


@dataclass(kw_only=True, repr=False, eq=False)
class CheckpointEvent(_RunEventBase):
    """A checkpoint was stored."""

    step: int = 0
    checkpoint_id: str = ""
    eval_score: float | None = None
    format: str | None = None

    _repr_fields = ("seq", "step", "checkpoint_id", "eval_score")


@dataclass(kw_only=True, repr=False, eq=False)
class AttemptEvent(_RunEventBase):
    """An attempt ``started``, was ``interrupted`` (``reason``), or the run ``gave_up``."""

    event: str = ""
    reason: str | None = None
    step: int | None = None
    resume_step: int | None = None
    max_attempts: int = 1
    message: str = ""

    _repr_fields = ("seq", "attempt", "event", "reason", "step", "resume_step")


@dataclass(kw_only=True, repr=False, eq=False)
class WarningEvent(_RunEventBase):
    """A warning from the planner, the worker or the eval report."""

    step: int | None = None
    message: str = ""

    _repr_fields = ("seq", "step", "message")


@dataclass(kw_only=True, repr=False, eq=False)
class LogEvent(_RunEventBase):
    """An informational line from the worker."""

    step: int | None = None
    message: str = ""

    _repr_fields = ("seq", "step", "message")


def _run(value: Any, client: Any) -> Any:
    return Run.from_api(value, client) if isinstance(value, Mapping) else value


@dataclass(kw_only=True, repr=False, eq=False)
class CompletedEvent(_RunEventBase):
    """The run finished: always the last event, with the final ``run``."""

    status: str = ""
    run: Run | None = None

    _repr_fields = ("seq", "status")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"run": _run}


RunEvent = PhaseEvent | MetricEvent | CheckpointEvent | AttemptEvent | WarningEvent | LogEvent | CompletedEvent
"""One event of ``run.events()``; switch on ``event.type`` or ``isinstance``."""

EVENT_TYPES: dict[str, builtins.type[_RunEventBase]] = {
    "phase": PhaseEvent,
    "metric": MetricEvent,
    "checkpoint": CheckpointEvent,
    "attempt": AttemptEvent,
    "warning": WarningEvent,
    "log": LogEvent,
    "completed": CompletedEvent,
}


def run_event_from_api(data: Mapping[str, Any], client: Any = None) -> RunEvent | None:
    """The typed event for one RunEvent JSON object; ``None`` for a type this SDK doesn't know."""
    cls = EVENT_TYPES.get(str(data.get("type")))
    if cls is None:
        return None
    event: RunEvent = cls.from_api(data, client)  # type: ignore[assignment]
    return event


@dataclass(kw_only=True, repr=False, eq=False)
class MediaObject(APIObject):
    """Metadata for a content-addressed uploaded media blob (``POST /v1/media``)."""

    id: str
    kind: str = "image"
    mime: str = "image/png"
    size_bytes: int = 0
    sha256: str = ""
    created_at: str | None = None

    _repr_fields = ("id", "kind", "mime", "size_bytes")

    @property
    def uri(self) -> str:
        """``grad://media/<id>`` URI usable in OpenAI ``image_url.url``."""
        return f"grad://media/{self.id}"

    def to_content_part(self, *, detail: Literal["auto", "low", "high"] | None = None) -> dict[str, Any]:
        """Build an OpenAI ``image_url`` or ``input_audio`` content part referencing this upload."""
        if self.kind == "audio":
            return {"type": "input_audio", "input_audio": {"media_id": self.id, "format": "wav"}}
        inner: dict[str, Any] = {"url": self.uri}
        if detail is not None:
            inner["detail"] = detail
        return {"type": "image_url", "image_url": inner}

    def to_media_item(self) -> MediaItem:
        """Build a wire :class:`grad.MediaItem` referencing this upload."""
        if self.kind == "audio":
            return MediaItem(kind="audio", mime=self.mime or "audio/wav", media_id=self.id)
        if self.kind == "image":
            return MediaItem(kind="image", mime=self.mime or None, media_id=self.id)
        raise ValueError(f"Unsupported MediaObject kind {self.kind!r}; expected 'image' or 'audio'.")


def _fmt_pct(value: Any) -> str:
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "—"


def _fmt_usd(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"${value:,.2f}" if value >= 0.01 or value == 0 else f"${value:.4f}"


def _fmt_table(headers: Sequence[str], rows: Sequence[Sequence[str]], right: set[int]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(c.rjust(widths[i]) if i in right else c.ljust(widths[i]) for i, c in enumerate(cells)).rstrip()

    return "\n".join([line(headers), *(line(r) for r in rows)])


def _extract_scorer_map(s: EvalModelSummary) -> dict[str, float]:
    if s.by_scorer:
        return {str(k): float(v) for k, v in s.by_scorer.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for key in ("by_scorer", "scores", "scorer_means"):
        raw_map = s.raw.get(key)
        if isinstance(raw_map, Mapping):
            return {str(k): float(v) for k, v in raw_map.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {}


def _format_eval_summary_extended(ev: Eval, *, by_scorer: bool) -> str:
    summary = list(ev.summary or [])
    source = ev.task_source or {}
    head = (
        f"{ev.name} · {ev.status} · {len(summary)} model(s) · samples={ev.samples} · temperature={ev.temperature}"
        f" · {source.get('dataset', '?')} v{source.get('version', '?')}"
    )
    if not summary:
        return head + "\n(no summary yet: wait() for the eval to complete)"

    scorer_by_model: dict[str, dict[str, float]] = {s.model: _extract_scorer_map(s) for s in summary}
    turns_by_model: dict[str, float | None] = {s.model: s.mean_turns for s in summary}
    parse_fail_by_model: dict[str, float | None] = {s.model: s.parse_fail_rate for s in summary}

    if by_scorer and not any(scorer_by_model.values()) and ev._client is not None:
        score_sums: dict[str, dict[str, float]] = {}
        score_counts: dict[str, dict[str, int]] = {}
        turn_sums: dict[str, float] = {}
        turn_counts: dict[str, int] = {}
        pf_sums: dict[str, float] = {}
        pf_turns: dict[str, float] = {}
        for out in ev.outputs():
            model = out.model or ""
            if not model:
                continue
            for k, v in (out.scores or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    score_sums.setdefault(model, {})[k] = score_sums.get(model, {}).get(k, 0.0) + float(v)
                    score_counts.setdefault(model, {})[k] = score_counts.get(model, {}).get(k, 0) + 1
            traj = out.raw.get("trajectory")
            if isinstance(traj, Mapping) and isinstance(traj.get("turns"), (int, float)) and not isinstance(traj.get("turns"), bool):
                tval = float(traj["turns"])
                turn_sums[model] = turn_sums.get(model, 0.0) + tval
                turn_counts[model] = turn_counts.get(model, 0) + 1
                tmetrics = traj.get("metrics")
                if isinstance(tmetrics, Mapping) and isinstance(tmetrics.get("parse_failures"), (int, float)):
                    pf_sums[model] = pf_sums.get(model, 0.0) + float(tmetrics["parse_failures"])
                    pf_turns[model] = pf_turns.get(model, 0.0) + tval
        for model, sums in score_sums.items():
            counts = score_counts.get(model, {})
            scorer_by_model[model] = {k: sums[k] / counts[k] for k in sums if counts.get(k, 0) > 0}
        for model, cnt in turn_counts.items():
            if turns_by_model.get(model) is None and cnt > 0:
                turns_by_model[model] = turn_sums[model] / cnt
        for model, ttot in pf_turns.items():
            if parse_fail_by_model.get(model) is None and ttot > 0:
                parse_fail_by_model[model] = pf_sums.get(model, 0.0) / ttot

    scorer_names: list[str] = []
    if by_scorer:
        rubric_order = [str(item["name"]) for item in (ev.rubric or []) if isinstance(item, Mapping) and item.get("name")]
        seen_names: set[str] = set()
        for name in rubric_order:
            if any(name in m for m in scorer_by_model.values()) and name not in seen_names:
                scorer_names.append(name)
                seen_names.add(name)
        for m in scorer_by_model.values():
            for name in sorted(m):
                if name not in seen_names:
                    scorer_names.append(name)
                    seen_names.add(name)

    show_turns = any(v is not None for v in turns_by_model.values())
    show_parse_fail = any(v is not None for v in parse_fail_by_model.values())

    def k_of(key: str) -> int | None:
        digits = "".join(ch for ch in str(key).rsplit("@", 1)[-1] if ch.isdigit())
        return int(digits) if digits else None

    def pass_at(s: EvalModelSummary, k: int) -> Any:
        for key, value in (s.pass_at_k or {}).items():
            if k_of(key) == k:
                return value
        return None

    ks = sorted({kv for s in summary for key in (s.pass_at_k or {}) if (kv := k_of(key)) is not None} or {1})
    headers: list[str] = ["Model", "overall (95% CI)", *[f"pass@{k}" for k in ks], "vs baseline", *scorer_names]
    if show_turns:
        headers.append("mean_turns")
    if show_parse_fail:
        headers.append("parse_fail_rate")
    headers.extend(["tokens/task", "cost/1k tasks", "errors"])

    rows: list[list[str]] = []
    for s in summary:
        vs = s.vs_baseline
        vs_text = f"{vs['delta'] * 100:+.1f} ({vs['ci_low'] * 100:+.1f}–{vs['ci_high'] * 100:+.1f})" if vs else "—"
        row: list[str] = [
            s.model,
            f"{_fmt_pct(s.overall)} ({s.ci_low * 100:.1f}–{s.ci_high * 100:.1f})",
            *[_fmt_pct(pass_at(s, k)) for k in ks],
            vs_text,
            *[_fmt_pct(scorer_by_model.get(s.model, {}).get(name)) for name in scorer_names],
        ]
        if show_turns:
            tv = turns_by_model.get(s.model)
            row.append(f"{tv:.2f}" if isinstance(tv, (int, float)) else "—")
        if show_parse_fail:
            pv = parse_fail_by_model.get(s.model)
            row.append(_fmt_pct(pv))
        row.extend([f"{s.tokens_per_task:,.0f}", _fmt_usd(s.cost_per_1k_tasks_usd), str(s.errors)])
        rows.append(row)

    return head + "\n\n" + _fmt_table(headers, rows, right=set(range(1, len(headers))))
