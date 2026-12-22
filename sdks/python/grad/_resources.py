"""Blocking resource namespaces of :class:`grad.Grad` (``client.datasets``, ``client.runs``, ...)."""

from __future__ import annotations

import base64
import builtins
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import typing
import warnings
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx

from . import _helpers as h
from . import _progress
from ._errors import (
    GradError,
    APIConnectionError,
    ArtifactImportFailedError,
    EvalFailedError,
    GradAPIError,
    ImportFailedError,
    InvalidResponseError,
    LoginUnavailable,
    NotFoundError,
    RateLimitError,
    RunFailedError,
    ServerError,
    ValidationError,
    WaitTimeoutError,
)
from ._models import (
    ApiKey,
    Artifact,
    AttrDict,
    Checkpoint,
    CreatedApiKey,
    CursorTrail,
    Dataset,
    DatasetVersion,
    DatasetScoring,
    ArtifactImport,
    Eval,
    EvalFailures,
    EvalOutput,
    EvalPlan,
    EvalResult,
    ImportJob,
    CompletedEvent,
    MediaObject,
    MetricEvent,
    MetricPoint,
    Model,
    Page,
    PhaseEvent,
    Plan,
    RegisteredEnvironment,
    RenderPreview,
    Run,
    RunEvent,
    RunExample,
    run_event_from_api,
    Integration,
    Source,
    UsageRecord,
    UsageSummary,
    TERMINAL_EVAL_STATUSES,
    TERMINAL_IMPORT_STATUSES,
    TERMINAL_RUN_STATUSES,
)
from ._generated.client import LIST_EVAL_OUTPUTS_LIMIT_MAX, ArtifactDownloadUrl, RunCounts
from ._transport import PollExpired, PollWriteResponseError, SSEDecoder, iter_sse, quote_path_param
from .recipes import _thinking
from .records import Trajectory
from .sources import UNSET, integration_name, provider_body
from .rubrics import model_ref

if TYPE_CHECKING:
    from .client import Grad

_T = typing.TypeVar("_T")

TRANSIENT = (APIConnectionError, ServerError, RateLimitError, LoginUnavailable)
SSE_READ_TIMEOUT = 45.0
# Leave headroom for platforms that convert a relative sleep to an absolute deadline.
_MAX_SLEEP = threading.TIMEOUT_MAX / 2
#: Dropped or refused event streams in a row before ``events(follow=True)`` gives up.
#: A temporary CLI renewal failure also uses this budget before the stream opens.
#: Other initial connection failures surface after the usual request retries.
MAX_EVENT_RECONNECTS = 20
#: Page size of ``runs.events()`` JSON pages.
EVENTS_PAGE_LIMIT = 100


#: ``wait()`` gives up after this long when no ``timeout`` is passed (as the Rust SDK).
DEFAULT_WAIT_TIMEOUT = 24 * 3600.0


class _Resource:
    def __init__(self, client: Grad) -> None:
        self._client = client
        self._wire = client.wire

    @property
    def _clock(self) -> Any:
        return self._client._transport.clock

    def _deadline(self, timeout: float | None) -> float:
        """``timeout=None`` means the 24 h default: no wait() can hang forever."""
        return float(self._clock.monotonic()) + (DEFAULT_WAIT_TIMEOUT if timeout is None else timeout)

    def _expired(self, deadline: float | None) -> bool:
        return deadline is not None and self._clock.monotonic() >= deadline

    def _sleep(self, seconds: float, deadline: float | None) -> None:
        if deadline is not None:
            seconds = max(0.0, min(seconds, deadline - self._clock.monotonic()))
        if not math.isfinite(seconds):
            raise ValueError("Polling delay must be finite")
        if seconds > _MAX_SLEEP:
            wake_at = self._clock.monotonic() + seconds
            while seconds > _MAX_SLEEP:
                self._clock.sleep(_MAX_SLEEP)
                seconds = max(0.0, wake_at - self._clock.monotonic())
        self._clock.sleep(seconds)

    def _poll_read(self, fetch: Callable[[], _T], deadline: float, backoff: h.Backoff) -> _T:
        while not self._expired(deadline):
            try:
                with self._client._transport.poll_deadline(deadline, live_poll=True):
                    return fetch()
            except TRANSIENT as exc:
                delay = backoff.next()
                if isinstance(exc, GradAPIError):
                    delay = max(delay, exc.retry_after or 0.0)
                self._sleep(delay, deadline)
        raise PollExpired

    def _page(self, cls: Any, fetch: Callable[[str | None], Mapping[str, Any]], cursor: str | None = None, *, trail: CursorTrail | None = None) -> Page[Any]:
        trail = trail or CursorTrail(f"list of {cls.__name__} objects")
        data = fetch(cursor)
        return Page(
            [cls.from_api(item, self._client) for item in data.get("data") or []],
            data.get("next_cursor"),
            lambda nxt: self._page(cls, fetch, nxt, trail=trail),
            trail=trail,
        )


class Models(_Resource):
    """``client.models``: the trainable base-model catalog."""

    def list(self) -> list[Model]:
        """Every trainable base model, with prices and supported recipes."""
        return [Model.from_api(m, self._client) for m in self._wire.list_base_models().get("data") or []]

    def get(self, model_id: str) -> Model:
        """One catalog model; raises :class:`grad.NotFoundError` if the server does not offer it."""
        for model in self.list():
            if model.id == model_id:
                return model
        raise NotFoundError(
            status=404,
            code="model_not_found",
            title="Model not found",
            detail=f"Model {model_id!r} is not in this server's catalog (see client.models.list()).",
            request_id=None,
            method="GET",
            url=self._client._transport.url("/v1/base-models"),
        )


class Datasets(_Resource):
    """``client.datasets``: versioned training and eval data."""

    def create(self, name: str, *, metadata: Mapping[str, Any] | None = None) -> Dataset:
        """Create an empty dataset (raises :class:`grad.ConflictError` if it exists)."""
        body: dict[str, Any] = {"name": h.check_slug(name, "dataset name")}
        if metadata is not None:
            body["metadata"] = dict(metadata)
        return Dataset.from_api(self._wire.create_dataset(body), self._client)

    def get(self, name: str) -> Dataset:
        """A dataset by name."""
        return Dataset.from_api(self._wire.get_dataset(h.dataset_name(name)), self._client)

    def versions(self, dataset: Any, *, limit: int | None = None) -> Page[DatasetVersion]:
        """Dataset versions, newest first. Iteration follows every page."""
        name = h.dataset_name(dataset)
        return self._page(DatasetVersion, lambda cursor: self._wire.list_dataset_versions(name, limit=limit, cursor=cursor))

    def record(self, dataset: Any, record_id: str, *, version: int | None = None, include_raw: bool = False) -> AttrDict | None:
        """Look up one record using its ID and optional pinned version."""
        page = self._wire.list_dataset_records(
            h.dataset_name(dataset), id=record_id, version=version, limit=1, include_raw=True if include_raw else None,
        )
        return next((AttrDict(record) for record in page["data"] if record.get("id") == record_id), None)

    def delete(self, name: Any) -> None:
        """Delete a dataset and its versions (raises :class:`grad.ConflictError` while referenced)."""
        self._wire.delete_dataset(h.dataset_name(name))

    def list(self, *, search: str | None = None, limit: int | None = None) -> Page[Dataset]:
        """Datasets, newest first (iterating walks every page); ``search`` keeps names containing it (any case) or the exact id."""
        return self._page(Dataset, lambda cursor: self._wire.list_datasets(limit=limit, cursor=cursor, q=search))

    def count(self, dataset: Any) -> int:
        """Record count of the latest version."""
        return self.get(h.dataset_name(dataset)).record_count

    def push(
        self,
        name: str,
        records: Iterable[Any] | str | os.PathLike[str],
        *,
        metadata: Mapping[str, Any] | None = None,
        chunk_size: int = h.DEFAULT_CHUNK_RECORDS,
        connector: str = "auto",
        format: str = "auto",
        timeout: float | None = None,
        idempotency_key: str | None = None,
    ) -> Dataset:
        """Append records (dicts, ``Trajectory``/``Record`` objects, any iterable) or a file.

        Small pushes that fit in one inline chunk are sent in a single request. Larger pushes
        are gzipped to JSONL, uploaded once via ``/v1/uploads``, and committed atomically as
        one dataset version. A path (``"./train.jsonl"``, ``.json``, ``.parquet``) is uploaded
        and imported server-side (with ``connector``), waiting up to ``timeout`` seconds.
        """
        h.check_slug(name, "dataset name")
        if h.is_path_like(records):
            job = self.import_file(name, records, connector=connector, format=format)  # type: ignore[arg-type]
            job.wait(timeout=timeout)
            return self.get(name)
        if isinstance(records, (str, bytes, Mapping)):
            raise TypeError(
                "push() takes a list/iterable of records or a path to a .jsonl/.json/.parquet file; "
                f"{records!r:.60} is neither (does the file exist?)."
            )
        chunks = h.chunk_records(typing.cast(Iterable[Any], records), max_records=chunk_size)
        first_item = next(chunks, None)
        if first_item is None:
            raise ValueError("push() got no records; pass at least one record (or create an empty dataset with datasets.create).")
        _, first_chunk = first_item
        second_item = next(chunks, None)
        if second_item is None:
            body: dict[str, Any] = {"records": first_chunk}
            if metadata is not None:
                body["metadata"] = dict(metadata)
            return Dataset.from_api(
                self._wire.push_dataset_records(name, body, idempotency_key=idempotency_key, timeout=timeout),
                self._client,
            )

        return self._push_staged_atomic(
            name,
            first_chunk,
            second_item[1],
            (chunk for _, chunk in chunks),
            metadata=metadata,
            timeout=timeout,
            idempotency_key=idempotency_key,
        )

    def _push_staged_atomic(
        self,
        name: str,
        first_chunk: builtins.list[dict[str, Any]],
        second_chunk: builtins.list[dict[str, Any]],
        rest_chunks: Iterator[builtins.list[dict[str, Any]]],
        *,
        metadata: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        idempotency_key: str | None = None,
    ) -> Dataset:
        chunk_sizes: list[int] = []
        with tempfile.TemporaryFile() as raw_fh:
            # The compressed bytes determine the upload ID. A retry must not
            # incorporate the wall clock or a platform-specific temp filename.
            with gzip.GzipFile(filename="", fileobj=raw_fh, mode="wb", mtime=0) as gz_fh:
                for chunk in chain((first_chunk, second_chunk), rest_chunks):
                    chunk_sizes.append(len(chunk))
                    for rec in chunk:
                        gz_fh.write((json.dumps(rec, separators=(",", ":"), default=str) + "\n").encode("utf-8"))
            size_bytes = raw_fh.tell()
            raw_fh.seek(0)
            digest = hashlib.sha256()
            for block in iter(lambda: raw_fh.read(1024 * 1024), b""):
                digest.update(block)
            sha256_hex = digest.hexdigest()
            ticket = self._wire.create_upload(
                {
                    "purpose": "dataset_import",
                    "filename": f"{name}.jsonl.gz"[:255],
                    "size_bytes": size_bytes,
                    "sha256": sha256_hex,
                },
                timeout=timeout,
            )
            raw_fh.seek(0)
            self._client._transport.upload(
                ticket["url"],
                raw_fh,
                length=size_bytes,
                headers=ticket.get("headers") or {},
                method=ticket.get("method") or "PUT",
                timeout=max(self._client._transport.timeout, timeout or 0.0, 300.0),
            )
            commit_body: dict[str, Any] = {"upload_id": ticket["upload_id"], "format": "jsonl.gz"}
            if metadata is not None:
                commit_body["metadata"] = dict(metadata)
            try:
                return Dataset.from_api(
                    self._wire.push_dataset_records(name, commit_body, idempotency_key=idempotency_key, timeout=timeout),
                    self._client,
                )
            except ValidationError as exc:
                if exc.code != "unknown_field" or "upload_id" not in str(exc):
                    raise

            # Older servers need inline pushes. Replay the staged rows in their
            # original chunks, reusing each chunk's idempotency key on retries.
            raw_fh.seek(0)
            last_resp: Any = None
            with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz_fh:
                for idx, size in enumerate(chunk_sizes):
                    chunk_body: dict[str, Any] = {"records": [json.loads(gz_fh.readline()) for _ in range(size)]}
                    if metadata is not None and idx == len(chunk_sizes) - 1:
                        chunk_body["metadata"] = dict(metadata)
                    chunk_idem = f"{idempotency_key}:chunk:{idx}" if idempotency_key else None
                    last_resp = self._wire.push_dataset_records(
                        name, chunk_body, idempotency_key=chunk_idem, timeout=timeout
                    )
            return Dataset.from_api(last_resp, self._client)

    def import_file(self, name: str, path: str | os.PathLike[str], *, connector: str = "auto", format: str = "auto") -> ImportJob:
        """Upload a local file and start a server-side import job (``.wait()`` on the result)."""
        file_path = Path(path).expanduser()
        h.check_slug(name, "dataset name")
        h.check_connector(connector)
        fmt = h.file_format(file_path, format)
        ticket = self._wire.create_upload(h.upload_request(file_path))
        with open(file_path, "rb") as fh:
            self._client._transport.upload(
                ticket["url"],
                fh,
                length=file_path.stat().st_size,
                headers=ticket.get("headers") or {},
                method=ticket.get("method") or "PUT",
                timeout=max(self._client._transport.timeout, 300.0),
            )
        source = {"kind": "upload", "upload_id": ticket["upload_id"], "format": fmt}
        return ImportJob.from_api(self._wire.create_dataset_import(name, {"source": source, "connector": connector}), self._client)

    def from_hf(
        self,
        repo: str,
        *,
        split: str = "train",
        config: str | None = None,
        subset: str | None = None,
        revision: str | None = None,
        columns: Mapping[str, str] | None = None,
        messages: str | None = None,
        prompt: str | None = None,
        completion: str | None = None,
        answer: str | None = None,
        chosen: str | None = None,
        rejected: str | None = None,
        query: str | None = None,
        positive: str | None = None,
        metadata_columns: Mapping[str, str] | Sequence[str] | None = None,
        keep_extra_metadata: bool = False,
        limit: int | None = None,
        name: str | None = None,
        connector: str = "auto",
        integration: Any = None,
        wait: bool = True,
        timeout: float | None = None,
    ) -> Dataset:
        """Import a Hugging Face dataset server-side (nothing is downloaded locally).

        Gated or private datasets use a Hugging Face integration (``integration="hf"``; default:
        the workspace's only one, else public access): the worker receives its token from the
        server, never from this process.

        Common column shorthands (``messages=``, ``prompt=``, ``completion=``, ``answer=``,
        ``chosen=``/``rejected=``, ``query=``/``positive=``) and the full ``columns={...}`` mapping
        (also supporting ``system``, ``input``, ``output``, ``expected_output``, ``tools``,
        ``negatives``, ``scores``, ``label``, ``id``, ``group_id``, ``session_id``) accept top-level
        column names or dotted nested paths (e.g. ``"data.question"``). When omitted, standard
        ShareGPT/OpenHermes, Alpaca, and QA/Math layouts are auto-detected.
        Pass ``metadata_columns={"key": "column"}`` (or a list of column names) to preserve
        specific non-native columns in ``record["metadata"]``, or ``keep_extra_metadata=True``
        to preserve all unmapped columns. ``subset`` is an alias of ``config``. The dataset name
        defaults to the repo slug.
        """
        if subset is not None and config is not None and subset != config:
            raise ValueError("Pass either config= or subset= (they are the same setting).")
        cfg = config if config is not None else subset
        source = h.hf_source(
            repo,
            split=split,
            config=cfg,
            revision=revision,
            columns=columns,
            column_kwargs={
                "messages": messages,
                "prompt": prompt,
                "completion": completion,
                "answer": answer,
                "chosen": chosen,
                "rejected": rejected,
                "query": query,
                "positive": positive,
            },
            metadata_columns=metadata_columns,
            keep_extra_metadata=keep_extra_metadata,
            limit=limit,
        )
        hf = integration_name(integration)
        if hf is not None:
            source["integration"] = hf
        ds_name = h.check_slug(name or h.hf_dataset_name(repo, split, cfg), "dataset name")
        job = ImportJob.from_api(
            self._wire.create_dataset_import(ds_name, {"source": source, "connector": h.check_connector(connector)}),
            self._client,
        )
        if wait:
            job.wait(timeout=timeout)
        return self.get(ds_name)

    def from_benchmark(
        self,
        benchmark: str,
        *,
        limit: int | None = None,
        name: str | None = None,
        wait: bool = True,
        timeout: float | None = None,
    ) -> Dataset:
        """Import a built-in benchmark (``"gsm8k"``, ``"mmlu"``, ``"mmlu_pro"``,
        ``"arc_challenge"``, ``"arc_easy"``, ``"hellaswag"``, ``"winogrande"``,
        ``"truthfulqa_mc1"``, ``"boolq"``, ``"openbookqa"``, ``"commonsense_qa"``,
        ``"math500"``, ``"aime24"``, ``"aime25"``, ``"ifeval"``)
        from Hugging Face at a pinned revision, with fixed prompts and its answer check: an eval
        on the dataset without ``rubric=`` scores with it. ``limit`` takes the first N problems;
        the dataset is named ``<benchmark>-<limit>`` (or ``<benchmark>``) unless ``name`` is given.
        """
        ds_name = h.check_slug(name or (f"{benchmark}-{limit}" if limit else benchmark), "dataset name")
        source: dict[str, Any] = {"kind": "benchmark", "benchmark": benchmark}
        if limit is not None:
            source["limit"] = limit
        job = ImportJob.from_api(self._wire.create_dataset_import(ds_name, {"source": source, "connector": "auto"}), self._client)
        if wait:
            job.wait(timeout=timeout)
        return self.get(ds_name)

    def score(
        self,
        dataset: Any,
        rubric: Any,
        *,
        version: int | None = None,
        name: str | None = None,
        limit: int | None = None,
        idempotency_key: str | None = None,
    ) -> DatasetScoring:
        """Score the records' own answers with a ``Judge``, ``Scorer`` or ``Rubric`` (server-side,
        billed like an eval); ``.wait()`` returns the dataset whose next version carries the
        scores in ``record.scores``. Records that already have every score are skipped."""
        ds = h.dataset_name(dataset)
        items, local = h.rubric_items(rubric)
        if not items:
            raise ValueError("dataset.score() needs a Judge, Scorer, validator or Rubric.")
        if local is not None and local.local_scorers:
            sample = next(iter(self.records(ds, version=version, limit=1)), None)
            if sample is not None:
                local.dry_run(sample)
        body: dict[str, Any] = {"rubric": items}
        if version is not None:
            body["version"] = version
        if name is not None:
            body["name"] = h.check_slug(name, "scoring job name")
        if limit is not None:
            body["limit"] = limit
        ev = Eval.from_api(self._wire.score_dataset(ds, body, idempotency_key=idempotency_key), self._client)
        ev._local_rubric = local
        return DatasetScoring(ev)

    def filter(
        self,
        dataset: Any,
        fn: Callable[[Trajectory], bool] | None = None,
        *,
        scores: Mapping[str, str | int | float] | None = None,
        metadata: Mapping[str, Any] | None = None,
        created_after: Any = None,
        created_before: Any = None,
        ids: Sequence[str] | None = None,
        sample: int | None = None,
        seed: int = 0,
        version: int | None = None,
        name: str | None = None,
    ) -> Dataset:
        """Save a filtered view and return it as a dataset.

        Field filters run on the server and cost nothing. ``scores`` maps score names to an exact
        number (``{"resolved": 1}``) or a comparison string using ``>=``, ``>``, ``<=``, ``<``,
        ``==``, or ``!=`` (e.g. ``scores={"resolved": ">=0.8"}``). ``metadata`` matches exact
        values (``{"env": "prod"}``) and ``created_after=``/``created_before=`` bound the record
        timestamp. ``sample=N`` keeps a deterministic random sample of N of the matches (the same
        ``seed`` picks the same records). A function ``fn(trajectory) -> bool`` runs here: the
        records stream to this machine once and the matching ids are saved as the view. The same
        filter on the same version returns the same view. The filter runs as a dataset job on the
        server; this waits until the view is readable.
        """
        ds = h.dataset_name(dataset)
        body: dict[str, Any] = {}
        if fn is not None:
            if not callable(fn):
                raise TypeError("dataset.filter(fn) takes a function (Trajectory) -> bool; use scores= for score conditions.")
            if scores or metadata or created_after or created_before or ids:
                raise ValueError("Pass either a filter function or field filters, not both.")
            version = version or self.get(ds).version
            body["ids"] = [
                str(rec["id"]) for rec in self.records(ds, version=version) if rec.get("id") and fn(Trajectory.from_record(rec))
            ]
        if scores:
            body["scores"] = {str(k): v if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v) for k, v in scores.items()}
        if metadata:
            body["metadata"] = dict(metadata)
        for key, value in (("created_after", created_after), ("created_before", created_before)):
            if value is not None:
                body[key] = h.time_bound(value)
        if ids is not None:
            body["ids"] = [str(i) for i in ids]
        if sample is not None:
            if isinstance(sample, bool) or not isinstance(sample, int) or sample < 1:
                raise ValueError(f"sample must be a positive integer, got {sample!r}.")
            body["sample"] = {"size": sample, "seed": int(seed)}
        if version is not None:
            body["version"] = version
        if name is not None:
            body["name"] = h.check_slug(name, "view name")
        view = Dataset.from_api(self._wire.filter_dataset(ds, body), self._client)
        return self.wait_ready(view)

    def wait_ready(self, dataset: Any, *, timeout: float | None = None, poll_interval: float = 0.5) -> Dataset:
        """Block until the dataset's current version is readable (``ready_version >= version``).

        A new version is pending until the server's fold job merges it: seconds for a small
        dataset, a few minutes for a large or constantly syncing one."""
        deadline = self._deadline(timeout)
        backoff = h.Backoff(poll_interval)
        ds = dataset if isinstance(dataset, Dataset) else None
        name = ds.name if ds is not None else h.dataset_name(dataset)
        try:
            if ds is None:
                ds = self._poll_read(lambda: self.get(name), deadline, backoff)
            while ds.ready_version is not None and ds.ready_version < ds.version:
                self._sleep(backoff.next(), deadline)
                ds = self._poll_read(lambda: self.get(name), deadline, backoff)
            return ds
        except PollExpired:
            budget = DEFAULT_WAIT_TIMEOUT if timeout is None else timeout
            if ds is None:
                raise WaitTimeoutError(f"Dataset '{name}' readiness is unknown after {budget:g}s.", resource=None) from None
            raise WaitTimeoutError(
                f"Dataset '{ds.name}' version {ds.version} is still being folded after {budget:g}s (is a CPU worker of the import pool running?).",
                resource=ds,
            ) from None

    def download(
        self,
        dataset: Any,
        path: str | os.PathLike[str],
        *,
        format: str = "jsonl",
        version: int | None = None,
        include_raw: bool = False,
        timeout: float | None = None,
        poll_interval: float = 1.0,
    ) -> Path:
        """Download a dataset version (default: its latest readable one) to ``path``.

        ``format="jsonl"`` (default) writes JSON Lines, one record per line (gzip-compressed when
        ``path`` ends in ``.gz``). ``format="parquet"`` writes the grad.dataset/2 columns
        (docs/DATASET_STORAGE.md): one file at ``path`` when the export has one file, else a
        directory of ``part-*.parquet``. The export runs as a dataset job on the server; this
        waits for it, then streams its files from storage. ``include_raw=True`` exports original
        provider payloads when available."""
        if format not in ("jsonl", "parquet"):
            raise ValueError(f"format must be 'jsonl' or 'parquet', got {format!r}.")
        ds = h.dataset_name(dataset)
        body: dict[str, Any] = {"format": format}
        if version is not None:
            body["version"] = version
        if include_raw:
            body["include_raw"] = True
        exp = self._wire.create_dataset_export(ds, body)
        deadline = self._deadline(timeout)
        backoff = h.Backoff(poll_interval)
        export_id = exp["id"]
        while exp["status"] in ("queued", "running"):
            self._sleep(backoff.next(), deadline)
            try:
                exp = self._poll_read(lambda: self._wire.get_dataset_export(ds, export_id), deadline, backoff)
            except PollExpired:
                budget = DEFAULT_WAIT_TIMEOUT if timeout is None else timeout
                raise WaitTimeoutError(f"Export {export_id} of '{ds}' is still {exp['status']} after {budget:g}s.", resource=exp) from None
        if exp["status"] != "completed":
            raise GradError(f"Export {exp['id']} of '{ds}' {exp['status']}: {exp.get('error') or 'no detail'}")
        target = Path(path)
        files = list(exp.get("files") or [])
        fetch_timeout = max(self._client._transport.timeout, 300.0)

        def url_of(i: int) -> str:
            # The URLs last an hour: after the first file, each one is fetched fresh.
            if i == 0:
                return str(files[0]["url"])
            return str(self._wire.get_dataset_export(ds, export_id)["files"][i]["url"])

        if format == "parquet":
            if len(files) == 1:
                target.parent.mkdir(parents=True, exist_ok=True)
                _fetch_to(url_of(0), target, fetch_timeout)
            else:
                target.mkdir(parents=True, exist_ok=True)
                names = {f"part-{i:05d}.parquet" for i in range(len(files))}
                for i in range(len(files)):
                    _fetch_to(url_of(i), target / f"part-{i:05d}.parquet", fetch_timeout)
                for stale in target.glob("part-*.parquet"):  # left by an earlier, bigger download
                    if stale.name not in names:
                        stale.unlink()
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.part")
        opener = gzip.open if target.suffix == ".gz" else open
        with opener(tmp, "wb") as out:
            for i in range(len(files)):
                with httpx.stream("GET", url_of(i), timeout=fetch_timeout, follow_redirects=True) as resp:
                    resp.raise_for_status()
                    decompress = gzip.GzipFile(fileobj=_Chunks(resp.iter_bytes()), mode="rb")
                    shutil.copyfileobj(decompress, out, 1024 * 1024)
        tmp.replace(target)
        return target

    def records(
        self,
        name: Any,
        *,
        version: int | None = None,
        limit: int | None = None,
        page_size: int | None = None,
    ) -> Iterator[AttrDict]:
        """Iterate the records of a version (latest by default), page by page.

        Each yielded record is an :class:`AttrDict` (a ``dict`` subclass supporting both
        ``r["messages"]`` and ``r.messages``). ``limit`` caps the total number of yielded
        records; ``page_size`` sets the per-request server page size.
        """
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError(f"limit must be a non-negative integer, got {limit!r}.")
        if page_size is not None and (isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1):
            raise ValueError(f"page_size must be a positive integer, got {page_size!r}.")
        if limit == 0:
            return
        ds = h.dataset_name(name)
        trail = CursorTrail(f"GET /v1/datasets/{ds}/records")
        cursor: str | None = None
        yielded = 0
        while True:
            req_limit = page_size
            if limit is not None:
                remaining = limit - yielded
                if req_limit is None:
                    req_limit = min(remaining, 1000)
                elif remaining < req_limit:
                    req_limit = remaining
            page = self._wire.list_dataset_records(ds, version=version, limit=req_limit, cursor=cursor)
            raw_items = page.get("data") or []
            for rec in raw_items:
                yield AttrDict(rec) if isinstance(rec, Mapping) else rec
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            cursor = trail.follow(page.get("next_cursor"), raw_items)
            if cursor is None:
                return

    def render(
        self,
        dataset: Any,
        *,
        model: Any = None,
        train_on: str | None = None,
        thinking: Any = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: Any = None,
        limit: int | None = None,
    ) -> RenderPreview:
        """Preview chat-template rendering and which tokens are trained (``print()`` it)."""
        from .recipes import _reasoning_effort

        body: dict[str, Any] = {}
        if model is not None:
            body["model"] = model_ref(model)
        if train_on is not None:
            body["train_on"] = train_on
        if thinking is not None:
            body["thinking"] = _thinking(thinking)
        if preserve_thinking is not None:
            body["preserve_thinking"] = preserve_thinking
        if reasoning_effort is not None:
            body["reasoning_effort"] = _reasoning_effort(reasoning_effort)
        if limit is not None:
            body["limit"] = limit
        return RenderPreview.from_api(self._wire.render_dataset(h.dataset_name(dataset), body), self._client)


class Usage(_Resource):
    """Billed usage: a summary over a period, and the billed rows behind it.

    Periods are UTC. ``from_`` is inclusive; ``to`` as a ``date`` or ``"YYYY-MM-DD"`` covers that
    whole day, and as a ``datetime`` or ISO timestamp is exclusive. A naive ``datetime`` is UTC.
    """

    def summary(self, *, from_: Any = None, to: Any = None, group_by: str | None = None) -> UsageSummary:
        """Total cost and tokens, by kind, the top runs and evals, and ``group_by`` groups
        (``day``, ``week``, ``month``, ``model``, ``recipe`` or ``kind``). Default period: this month."""
        return UsageSummary.from_api(
            self._wire.get_usage_summary(
                from_=_bound(from_), to=_bound(to), group_by=typing.cast(Any, group_by)
            ),
            self._client,
        )

    def list(
        self,
        *,
        from_: Any = None,
        to: Any = None,
        run_id: Any = None,
        eval_id: Any = None,
        kind: str | None = None,
        limit: int | None = None,
    ) -> Page[UsageRecord]:
        """Billed rows, newest first (iterate the page to follow every page).

        ``run_id`` takes a run or its id and also matches the evals the run started (labeling,
        teacher answers, checkpoint evals); ``eval_id`` takes an eval or its id; ``kind`` is
        ``training``, ``eval``, ``scoring``, ``labeling`` or ``teacher``.
        """
        run, ev = _ref_id(run_id), _ref_id(eval_id)
        from_s, to_s = _bound(from_), _bound(to)
        return self._page(
            UsageRecord,
            lambda cursor: self._wire.list_usage(
                limit=limit,
                cursor=cursor,
                from_=from_s,
                to=to_s,
                run_id=run,
                eval_id=ev,
                kind=typing.cast(Any, kind),
            ),
        )


def _bound(value: Any) -> str | None:
    return None if value is None else h.time_bound(value)


def _ref_id(value: Any) -> str | None:
    return None if value is None else str(getattr(value, "id", value))


def _statuses(value: str | Iterable[str] | None) -> str | None:
    """A ``status`` filter on the wire: comma-separated, and absent when empty."""
    if value is None:
        return None
    joined = value if isinstance(value, str) else ",".join(value)
    return joined or None


_CREDENTIAL_FIELDS = ("public_key", "secret_key", "api_key", "personal_api_key", "token")


def _credentials(credentials: Mapping[str, Any]) -> dict[str, str]:
    """Credentials on the wire: the provider's fields (``public_key``, ``secret_key``, ``api_key``,
    ``personal_api_key``, ``token``), non-empty strings."""
    if not isinstance(credentials, Mapping):
        raise TypeError("credentials must be a mapping such as {'public_key': ..., 'secret_key': ...}.")
    out: dict[str, str] = {}
    for key, value in credentials.items():
        if key not in _CREDENTIAL_FIELDS:
            raise ValueError(f"Unknown credential field {key!r}; the fields are {', '.join(_CREDENTIAL_FIELDS)}.")
        if not isinstance(value, str) or not value:
            raise ValueError(f"Credential {key!r} must be a non-empty string.")
        out[key] = value
    return out


def _integration_slug(integration: Any) -> str:
    return h.check_slug(integration_name(integration) or "", "integration name")


class Integrations(_Resource):
    """Connections to providers (Langfuse, LangSmith, Braintrust, PostHog, Hugging Face, W&B,
    MLflow) that sources, HF imports and training loggers use. Credentials are write-only."""

    def create(
        self,
        provider: str,
        *,
        name: str | None = None,
        host: str | None = None,
        credentials: Mapping[str, Any] | None = None,
    ) -> Integration:
        """Connect a provider. ``credentials``: Langfuse ``public_key`` + ``secret_key``; LangSmith,
        Braintrust and W&B ``api_key``; PostHog ``personal_api_key``; Hugging Face ``token``;
        MLflow ``token`` (optional). ``host`` defaults to the provider's public host (required
        for MLflow); ``name`` to the provider
        (``langfuse``, then ``langfuse-2``, ...). It starts ``pending``: call ``.test()``."""
        body: dict[str, Any] = {"provider": provider}
        if name is not None:
            body["name"] = h.check_slug(name, "integration name")
        if host is not None:
            body["host"] = host
        if credentials is not None:
            body["credentials"] = _credentials(credentials)
        return Integration.from_api(self._wire.create_integration(body), self._client)

    def get(self, integration: Any) -> Integration:
        """An integration (never its credentials)."""
        return Integration.from_api(self._wire.get_integration(_integration_slug(integration)), self._client)

    def list(self, *, provider: str | None = None, limit: int | None = None) -> Page[Integration]:
        """Integrations, optionally of one provider."""
        return self._page(Integration, lambda cursor: self._wire.list_integrations(limit=limit, cursor=cursor, provider=cast(Any, provider)))

    def update(self, integration: Any, *, host: Any = UNSET, credentials: Mapping[str, Any] | None = None) -> Integration:
        """Rotate credentials (fields left out keep their value: ``credentials={"secret_key": ...}``
        rotates a Langfuse secret key) or change the host (``None``: the provider's public host;
        a host change needs every credential again). Paused sources that use it resume."""
        body: dict[str, Any] = {}
        if host is not UNSET:
            body["host"] = host
        if credentials is not None:
            body["credentials"] = _credentials(credentials)
        return Integration.from_api(self._wire.update_integration(_integration_slug(integration), body), self._client)

    def delete(self, integration: Any) -> None:
        """Delete an integration (409 :class:`grad.ConflictError` with ``used_by`` while anything uses it)."""
        self._wire.delete_integration(_integration_slug(integration))

    def test(self, integration: Any) -> Integration:
        """Test the connection; returns the integration with its new ``status``."""
        return Integration.from_api(self._wire.test_integration(_integration_slug(integration)), self._client)


class Sources(_Resource):
    """Observability sources that sync traces and feedback into datasets.

    A source feeds exactly one dataset; a dataset can have several sources (one per provider or
    project). Deleting a dataset deletes its sources."""

    def create(
        self,
        dataset: Any,
        provider: Any = None,
        *,
        integration: Any = None,
        project: str | None = None,
        filters: Mapping[str, Any] | None = None,
        schedule: str | None = None,
        sample_rate: float | None = None,
        max_records_per_sync: int | None = None,
        max_records_per_day: int | None = None,
        version_interval: int | None = None,
        idempotency_key: str | None = None,
    ) -> Source:
        """Sync ``integration`` (an Integration or its name; its provider, host and credentials
        apply) into ``dataset`` (created if missing), or pick by ``provider``
        (``grad.sources.Langfuse(...)``: the workspace's only integration of it). ``project`` and
        ``filters`` merge over the provider's. ``schedule`` is a five-field UTC cron, so it fires at
        most once a minute. ``sample_rate`` (0-1] keeps that share of traces, chosen by trace id;
        ``max_records_per_sync`` / ``max_records_per_day`` cap the new traces taken.
        ``version_interval`` applies to legacy scheduled workers. Current workers publish changes
        and checkpoints together."""
        body: dict[str, Any] = {"provider": provider_body(provider, integration=integration, project=project, filters=filters)}
        for key, value in (
            ("schedule", schedule),
            ("sample_rate", sample_rate),
            ("max_records_per_sync", max_records_per_sync),
            ("max_records_per_day", max_records_per_day),
            ("version_interval", version_interval),
        ):
            if value is not None:
                body[key] = value
        return Source.from_api(
            self._wire.create_dataset_source(h.dataset_name(dataset), body, idempotency_key=idempotency_key),
            self._client,
        )

    def update(
        self,
        source: Any,
        *,
        filters: Any = UNSET,
        schedule: Any = UNSET,
        sample_rate: Any = UNSET,
        max_records_per_sync: Any = UNSET,
        max_records_per_day: Any = UNSET,
        version_interval: Any = UNSET,
    ) -> Source:
        """Change a source from its next sync. Arguments left out (or ``None`` for ``filters``,
        ``sample_rate`` and ``version_interval``) keep their value; ``filters`` replaces all of
        them (``{}`` clears them), ``None`` clears the schedule or a cap. Traces already synced
        stay; ``sync(full=True)`` rescans provider history with the new settings."""
        body: dict[str, Any] = {
            key: value
            for key, value in (
                ("schedule", schedule),
                ("max_records_per_sync", max_records_per_sync),
                ("max_records_per_day", max_records_per_day),
            )
            if value is not UNSET
        }
        # The server takes no null for these: None means "keep", like leaving them out.
        for key, value in (("filters", filters), ("sample_rate", sample_rate), ("version_interval", version_interval)):
            if value is not UNSET and value is not None:
                body[key] = dict(value) if key == "filters" else value
        source_id = source.id if isinstance(source, Source) else str(source)
        return Source.from_api(self._wire.update_source(source_id, body), self._client)

    def get(self, source_id: str) -> Source:
        return Source.from_api(self._wire.get_source(source_id), self._client)

    def list(self, *, dataset: Any = None, limit: int | None = None) -> Page[Source]:
        """Sources, newest first; ``dataset=`` keeps one dataset's."""
        name = None if dataset is None else h.dataset_name(dataset)
        return self._page(Source, lambda cursor: self._wire.list_sources(limit=limit, cursor=cursor, dataset=name))

    def sync(
        self,
        source: Any,
        *,
        full: bool = False,
        from_time: str | None = None,
        to_time: str | None = None,
        replay: bool = False,
        manifest: Mapping[str, Any] | None = None,
    ) -> ImportJob:
        """Queue a sync. Call ``.wait()`` on the job to block.

        Pass both RFC 3339 timestamps for a half-open repair range, or ``replay=True`` to
        reapply the mapping to stored payloads. The returned job's ``sync_request.disposition`` reports
        when an active or recent job was returned instead. ``manifest`` supplies the keys and
        upload IDs of an export manifest and its files staged with purpose ``dataset_import``.
        """
        source_id = source.id if isinstance(source, Source) else str(source)
        body: dict[str, Any] = {"full": full}
        if from_time is not None:
            body["from"] = from_time
        if to_time is not None:
            body["to"] = to_time
        if replay:
            body["replay"] = True
        if manifest is not None:
            body["manifest"] = dict(manifest)
        return ImportJob.from_api(self._wire.sync_source(source_id, body), self._client)

    def delete(self, source: Any) -> None:
        """Disconnect a source; its dataset and versions stay."""
        self._wire.delete_source(source.id if isinstance(source, Source) else str(source))

    def remove(self, source: Any) -> None:
        """Deprecated: use :meth:`delete`."""
        warnings.warn("sources.remove() is deprecated; use sources.delete()", DeprecationWarning, stacklevel=2)
        self.delete(source)


class Imports(_Resource):
    """``client.imports``: dataset import jobs."""

    def get(self, import_id: str) -> ImportJob:
        """An import job."""
        return ImportJob.from_api(self._wire.get_import(import_id), self._client)

    def list(self, *, status: str | Iterable[str] | None = None, dataset: Any = None, limit: int | None = None) -> Page[ImportJob]:
        """Import jobs, newest first; ``status`` keeps these statuses, ``dataset`` one dataset's imports."""
        name = None if dataset is None else h.dataset_name(dataset)
        statuses = _statuses(status)
        return self._page(ImportJob, lambda cursor: self._wire.list_imports(limit=limit, cursor=cursor, status=statuses, dataset=name))

    def wait(self, import_id: str, *, timeout: float | None = None, poll_interval: float = 0.5) -> ImportJob:
        """Block until the import finishes and its dataset version is readable (its fold ran).

        Status and readiness polls share one timeout. On expiry, :class:`grad.WaitTimeoutError`
        carries the last known job in ``resource``, or ``None`` if no status arrived.
        A nonpositive timeout expires without a request. Use ``imports.get()`` to check once.
        A failed import raises :class:`grad.ImportFailedError`.
        """
        deadline = self._deadline(timeout)
        backoff = h.Backoff(poll_interval)
        job: ImportJob | None = None
        while not self._expired(deadline):
            retry_after = 0.0
            try:
                with self._client._transport.poll_deadline(deadline, live_poll=True):
                    job = self.get(import_id)
                    if job.status == "failed":
                        raise ImportFailedError(f"Import {job.id} into '{job.dataset}' failed: {job.error}", resource=job, error=job.error)
                    if job.status in TERMINAL_IMPORT_STATUSES:
                        if job.dataset_version is None:
                            return job
                        if self._expired(deadline):
                            break
                        if self._ready(job):
                            return job
            except PollExpired:
                break
            except (APIConnectionError, LoginUnavailable):
                pass  # Keep the last successful status for WaitTimeoutError.
            except GradAPIError as exc:
                if not isinstance(exc, (ServerError, RateLimitError)) and exc.status != 408:
                    raise
                retry_after = exc.retry_after or 0.0
            self._sleep(max(backoff.next(), retry_after), deadline)

        status = job.status if job is not None else "unknown"
        budget = DEFAULT_WAIT_TIMEOUT if timeout is None else timeout
        if status == "completed":
            message = f"Import {import_id} completed but dataset readiness was not confirmed after {budget:g}s."
        else:
            message = f"Import {import_id} is still {status} after {budget:g}s (is a trainer worker running?)."
        raise WaitTimeoutError(message, resource=job)

    def _ready(self, job: ImportJob) -> bool:
        ds = self._client.datasets.get(job.dataset)
        return ds.ready_version is None or ds.ready_version >= int(job.dataset_version or 0)


# Plan warnings that runs.create already issued as Python warnings, by run id.
_WARNED: dict[str, frozenset[str]] = {}


class Projects(_Resource):
    """Workspace projects containing both managed runs and interactive trainers."""

    def create(self, name: str, *, origin: str | None = None, repository: str | None = None,
               directory: str | None = None, git_ref: str | None = None) -> dict[str, Any]:
        """Get or create by workspace name. A different source is a conflict."""
        source = dict(origin=origin, repository=repository, directory=directory, git_ref=git_ref)
        fields = {"name": name, **{k: v for k, v in source.items() if v is not None}}
        try:
            return dict(self._wire.create_project(fields))
        except GradAPIError as error:
            if error.status != 409:
                raise
            # Another launch may have created the same project concurrently.
            existing = self._wire.list_projects(name=name)
            if existing.get("matched_name") != name.strip() or len(existing["projects"]) != 1:
                raise
            row = existing["projects"][0]
            if any(row.get(k) != v for k, v in source.items()):
                raise
            return dict(row)

    def current(self, directory: str = ".") -> str:
        """Link the directory if needed. Explicit GRAD_PROJECT takes precedence."""
        from ._projects import current

        return current(self._client, directory)

    @staticmethod
    def snapshot(paths: list[str], *, root: Path | None = None) -> dict[str, str]:
        """Capture a bounded list of project source files. Review before publishing."""
        from ._projects import snapshot

        return snapshot(paths, root=root)

    def fork(self, project: str, publication: str) -> dict[str, Any]:
        """Import an authorized checkpoint, without starting a trainer."""
        return self._wire.import_publication(project, {"publication_id": publication})

    def runs(self, project: str, *, run_id: str | None = None) -> list[dict[str, Any]]:
        """Recent executions. Request a single ID to include its private source files."""
        return [dict(row) for row in self._wire.list_project_runs(project, run_id=run_id)["data"]]

    def list(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._wire.list_projects()["projects"]]


class Runs(_Resource):
    """``client.runs``: plan, launch, watch and manage training runs."""

    def plan(
        self,
        dataset: Any = None,
        *,
        name: str,
        recipe: Any,
        split: Any = None,
        max_cost_usd: float | None = None,
    ) -> Plan:
        """Dry-run a recipe at $0: resolved defaults, warnings, tokens and cost (``print(plan)``)."""
        body = h.run_body(dataset=dataset, name=name, recipe=recipe, split=split, max_cost_usd=max_cost_usd)
        project = self._client._submission_project()
        if project is not None:
            body["project"] = project
        plan = Plan.from_api(self._wire.plan_run(body), self._client)
        plan.max_cost_usd = max_cost_usd
        return plan

    def create(
        self,
        dataset: Any = None,
        *,
        name: str,
        recipe: Any,
        split: Any = None,
        max_cost_usd: float | None = None,
        project_id: str | None = None,
        launch: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Run:
        """Create and enqueue a run (pins the dataset version). Chain ``.wait()``.

        To keep training from a finished run, pass its artifact as the recipe's model:
        ``SFTRecipe(model=run.artifact)``. ``idempotency_key`` makes a retried call (even from
        another process) return the run the first call created instead of starting a second one.
        The plan's warnings (such as another queued or running run with this ``name``) are on
        ``run.warnings`` and are issued as Python warnings.
        """
        body = h.run_body(dataset=dataset, name=name, recipe=recipe, split=split, max_cost_usd=max_cost_usd)
        if project_id is not None:
            body["project_id"] = project_id
        if launch is not None:
            body["launch"] = dict(launch)
        from ._projects import prepare

        prepare(self._client, body)
        run = Run.from_api(self._wire.create_run(body, idempotency_key=idempotency_key), self._client)
        for message in run.warnings:
            warnings.warn(message, stacklevel=2)
        # wait()'s progress line doesn't print these a second time.
        _WARNED[run.id] = frozenset(run.warnings)
        return run

    def get(self, run_id: str) -> Run:
        """A run by id."""
        return Run.from_api(self._wire.get_run(run_id), self._client)

    def list(self, *, status: str | Iterable[str] | None = None, search: str | None = None, limit: int | None = None) -> Page[Run]:
        """Runs, newest first; ``status`` keeps these statuses (``"failed"`` or ``["failed", "cancelled"]``),
        ``search`` names containing it (any case) or the exact id."""
        statuses = _statuses(status)
        return self._page(Run, lambda cursor: self._wire.list_runs(limit=limit, cursor=cursor, status=statuses, q=search))

    def counts(self, *, search: str | None = None) -> RunCounts:
        """Runs per status (``{"total": n, "by_status": {"failed": 2, ...}}``), optionally of the runs ``search`` matches."""
        return self._wire.count_runs(q=search)

    def cancel(self, run_id: str) -> Run:
        """Cancel a queued or running run."""
        return Run.from_api(self._wire.cancel_run(run_id), self._client)

    def resume(self, run_id: str, *, max_cost_usd: float | None = None) -> Run:
        """Resume a stopped, failed or cancelled run from its latest checkpoint (optionally raise the cap)."""
        if max_cost_usd is not None and (
            isinstance(max_cost_usd, bool)
            or not isinstance(max_cost_usd, (int, float))
            or not math.isfinite(max_cost_usd)
            or max_cost_usd <= 0
        ):
            raise ValueError(f"max_cost_usd must be a positive number, got {max_cost_usd!r}.")
        body = {} if max_cost_usd is None else {"max_cost_usd": max_cost_usd}
        return Run.from_api(self._wire.resume_run(run_id, body), self._client)

    def checkpoints(self, run_id: str) -> builtins.list[Checkpoint]:
        """Unexpired checkpoints of a run (best and final never expire)."""
        page = self._page(Checkpoint, lambda cursor: self._wire.list_run_checkpoints(run_id, cursor=cursor))
        return sorted(page.to_list(), key=lambda c: (c.step, c.attempt or 0))

    def examples(
        self,
        run_id: str,
        *,
        filter: str | None = None,
        q: str | None = None,
        question: str | None = None,
        cls: str | None = None,
        pick: str | None = None,
    ) -> builtins.list[RunExample]:
        """A finished router or decision run's held-out examples with predictions (at most 500).

        ``filter``: ``disagree``, ``cheap``, ``strong``, ``quality_lost`` (router) or ``wrong``,
        ``low_confidence`` (decision); ``question`` and ``cls`` narrow a decision run to one
        question and label; ``pick`` keeps a router run's examples sent to one model; ``q`` searches
        messages. Empty for runs that recorded none."""
        page = self._page(
            RunExample,
            lambda cursor: self._wire.list_run_examples(
                run_id, limit=500, cursor=cursor, q=q, filter=cast(Any, filter), question=question, class_=cls, pick=pick
            ),
        )
        return page.to_list()

    def metrics(self, run_id: str, *, follow: bool = False, after_step: int | None = None) -> Iterator[MetricPoint]:
        """Metric points so far; ``follow=True`` streams live (SSE) until the run finishes."""
        if follow:
            return (
                event.metric
                for event in self._follow_events(run_id, None)
                if isinstance(event, MetricEvent) and (after_step is None or event.metric.step > after_step)
            )
        return self._metric_pages(run_id, after_step)

    def events(self, run_id: str, *, follow: bool = False, timeout: float | None = None) -> Iterator[RunEvent]:
        """The run's typed lifecycle events, oldest first.

        ``follow=False`` returns the events stored so far (a terminal run's end with
        :class:`grad.CompletedEvent`). ``follow=True`` streams live (SSE) until the run finishes,
        reconnecting with ``Last-Event-ID`` behind the scenes; ``timeout`` bounds the stream.
        """
        if follow:
            return self._follow_events(run_id, self._deadline(timeout))
        return self._event_pages(run_id)

    def _event_pages(
        self, run_id: str, deadline: float | None = None, on_resume: Callable[[], bool] | None = None,
    ) -> Generator[RunEvent, None, None]:
        trail = CursorTrail(f"GET /v1/runs/{run_id}/events")
        cursor: str | None = None
        while True:
            # A stalled page must not hold a known result for the full wait.
            # Callbacks and earlier pages only count against the overall deadline.
            page_deadline = deadline
            if deadline is not None:
                page_deadline = min(deadline, self._clock.monotonic() + self._client._transport.timeout)
            with self._client._transport.poll_deadline(page_deadline):
                page = self._wire.list_run_events(run_id, cursor=cursor, limit=EVENTS_PAGE_LIMIT)
            if deadline is not None and not isinstance(page, dict):
                # A proxy can return an SSE body even for a JSON replay.
                return
            data = page.get("data") or []
            for raw in data:
                event = run_event_from_api(raw, self._client)
                if event is not None:
                    yield event
            if on_resume is not None and page.get("status") in ("queued", "running"):
                if not on_resume():
                    return
                # The run finished again during the refresh. Drain the remaining
                # history, including events appended after the old last page.
                # A second stop can itself be resumed on a later page.
                after = page.get("next_cursor") or page.get("tail_cursor")
                if not page.get("next_cursor") and after == cursor:
                    return
                nxt: str | None = trail.follow(after, data, allow_empty=True)
            else:
                nxt = trail.follow(page.get("next_cursor"), data)
            if nxt is None:
                return
            cursor = nxt

    def _follow_events(self, run_id: str, deadline: float | None, last_seq: int | None = None) -> Generator[RunEvent, None, None]:
        """Live events until ``completed`` (or the deadline); reconnects resume after the last seq."""
        failures = 0
        connected = False
        retry_ms = 1000
        path = f"/v1/runs/{quote_path_param(run_id, 'id')}/events"
        while True:
            try:
                with self._client._transport.poll_deadline(deadline):
                    resp = self._wire.list_run_events_stream(run_id, last_event_id=None if last_seq is None else str(last_seq), timeout=SSE_READ_TIMEOUT)
            except PollExpired:
                return
            except TRANSIENT as exc:
                failures += 1
                if (not connected and not isinstance(exc, LoginUnavailable)) or failures > MAX_EVENT_RECONNECTS:
                    raise exc
                if self._expired(deadline):
                    return
                self._sleep(min(10.0, retry_ms / 1000 * failures), deadline)
                continue
            if "text/event-stream" not in resp.headers.get("content-type", ""):
                resp.close()
                yield from self._poll_events(run_id, deadline, last_seq)
                return
            connected = True
            try:
                for sse in iter_sse(self._lines_until(resp, deadline), SSEDecoder()):
                    if sse.retry is not None:
                        retry_ms = sse.retry
                    event = run_event_from_api(_json(sse.data), self._client) if sse.data else None
                    if event is None:
                        continue
                    if isinstance(event, CompletedEvent):
                        yield event
                        return
                    if last_seq is not None and event.seq <= last_seq:
                        continue
                    last_seq = event.seq
                    failures = 0
                    yield event
            except (httpx.TransportError, APIConnectionError):
                pass
            finally:
                resp.close()
            if self._expired(deadline):
                return
            failures += 1
            if failures > MAX_EVENT_RECONNECTS:
                raise APIConnectionError(
                    f"Lost the event stream for run {run_id} {failures} times in a row.",
                    method="GET",
                    url=self._client._transport.url(path),
                )
            self._sleep(min(10.0, retry_ms / 1000 * failures), deadline)

    def _poll_events(self, run_id: str, deadline: float | None, last_seq: int | None) -> Iterator[RunEvent]:
        # Fallback when a proxy strips the event stream: poll JSON pages with backoff.
        cursor: str | None = None
        backoff = h.Backoff()
        while True:
            try:
                with self._client._transport.poll_deadline(deadline, live_poll=True):
                    page = self._wire.list_run_events(run_id, cursor=cursor, limit=EVENTS_PAGE_LIMIT)
            except PollExpired:
                return
            except TRANSIENT:
                page = None
            if page is not None:
                fresh = False
                for raw in page.get("data") or []:
                    event = run_event_from_api(raw, self._client)
                    if event is None:
                        continue
                    if isinstance(event, CompletedEvent):
                        yield event
                        return
                    if last_seq is None or event.seq > last_seq:
                        last_seq = event.seq
                        fresh = True
                        yield event
                cursor = page.get("tail_cursor") or cursor
                if fresh:
                    backoff.reset()
            if self._expired(deadline):
                return
            self._sleep(backoff.next(), deadline)

    def _metric_pages(self, run_id: str, after_step: int | None) -> Iterator[MetricPoint]:
        trail = CursorTrail(f"GET /v1/runs/{run_id}/metrics")
        cursor: str | None = None
        while True:
            page = self._wire.list_run_metrics(run_id, cursor=cursor, after_step=after_step)
            data = page.get("data") or []
            for point in data:
                yield MetricPoint.from_api(point, self._client)
            # The server applies after_step after paging, so an empty page can have a successor.
            nxt = trail.follow(page.get("next_cursor"), data, allow_empty=after_step is not None)
            if nxt is None:
                return
            cursor = nxt

    def _lines_until(self, resp: Any, deadline: float | None) -> Iterator[str]:
        for line in resp.iter_lines():
            yield line
            if self._expired(deadline):
                return

    def wait(
        self,
        run_id: str,
        *,
        timeout: float | None = None,
        on_metric: Callable[[MetricPoint], Any] | None = None,
        on_status: Callable[[Run], Any] | None = None,
        on_event: Callable[[RunEvent], Any] | None = None,
        progress: bool | None = None,
        raise_on_failure: bool = True,
        poll_interval: float = 0.5,
    ) -> Run:
        """Block until the run reaches a terminal status and return it.

        ``on_event`` receives every typed event (:class:`grad.PhaseEvent`, ``MetricEvent``,
        ``CheckpointEvent``, ``AttemptEvent``, ``WarningEvent``, ``LogEvent``, then
        ``CompletedEvent``) live; ``on_metric`` each :class:`grad.MetricPoint`; ``on_status``
        each status or phase change. ``progress`` draws a live progress line in a terminal (an
        auto-updating display in Jupyter): ``None`` (default) only when interactive, ``False``
        never. Transient errors are retried. Raises :class:`grad.RunFailedError` for ``failed``,
        ``cancelled``, ``stopped_budget`` and ``stopped_balance`` runs, as every SDK does
        (unless ``raise_on_failure=False``), and :class:`grad.WaitTimeoutError` after
        ``timeout`` seconds (the run keeps going). Ctrl-C stops waiting, not the run.
        """
        try:
            run = self._wait_terminal(run_id, timeout, poll_interval, on_metric, on_status, on_event, progress)
        except KeyboardInterrupt:
            print(
                f"\nStopped waiting; run {run_id} keeps going on the server. "
                f"Call wait() again to follow it, or cancel() to stop it.",
                file=sys.stderr,
            )
            raise
        if run.status != "completed" and raise_on_failure:
            hint = {
                "stopped_budget": " Raise the cap and continue with run.resume(max_cost_usd=...).",
                "stopped_balance": " Top up the workspace balance, then continue with run.resume().",
            }.get(run.status, "")
            raise RunFailedError(
                f"Run {run.id} ({run.name}) ended {run.status}: {run.error or 'no error reported'}.{hint}",
                resource=run,
                error=run.error,
                code=f"run_{run.status}",
            )
        return run

    def _wait_terminal(
        self,
        run_id: str,
        timeout: float | None,
        poll_interval: float,
        on_metric: Callable[[MetricPoint], Any] | None,
        on_status: Callable[[Run], Any] | None,
        on_event: Callable[[RunEvent], Any] | None,
        progress: bool | None,
    ) -> Run:
        deadline = self._deadline(timeout)
        run: Run | None = None
        last: tuple[str, str | None] | None = None

        def timed_out() -> WaitTimeoutError:
            return WaitTimeoutError(
                f"Run {run_id} is still {run.status if run else 'unknown'} after {timeout if timeout is not None else DEFAULT_WAIT_TIMEOUT:g}s; it keeps running "
                "server-side. Call wait() again, or cancel() it.",
                resource=run,
            )

        def status_changed(current: Run) -> None:
            nonlocal last, run
            run = current
            key = (current.status, current.phase)
            if key != last:
                last = key
                if on_status is not None:
                    on_status(current)

        def terminal() -> bool:
            return run is not None and run.status in TERMINAL_RUN_STATUSES

        # A rate limit on the status endpoint must not delay event delivery.
        next_status_at = self._clock.monotonic()

        def read_status(until: float, *, retry: bool) -> Run | None:
            nonlocal next_status_at
            try:
                with self._client._transport.poll_deadline(until, retry=retry, live_poll=True):
                    return self.get(run_id)
            except InvalidResponseError as exc:
                # An optional snapshot must not interrupt a working event stream.
                if not retry and isinstance(exc.__cause__, httpx.DecodingError):
                    return None
                raise
            except TRANSIENT as exc:
                if isinstance(exc, GradAPIError):
                    next_status_at = self._clock.monotonic() + (exc.retry_after or 0.0)
                return None

        def refresh_status() -> None:
            # Reserve time for live events even if the optional status read stalls.
            now = self._clock.monotonic()
            if now < next_status_at:
                return
            refresh_by = now + min(self._client._transport.timeout, (deadline - now) / 2)
            try:
                current = read_status(refresh_by, retry=False)
            except PollExpired:
                return
            if current is not None:
                status_changed(current)

        def refresh_resumed() -> bool:
            nonlocal run
            if run is not None and run.status == "completed":
                return True
            run = None
            refresh_status()
            return terminal()

        def wait_events() -> Iterator[RunEvent]:
            # Switch from SSE to finite history as soon as a GET reports a
            # terminal run. Any outcome except completion can resume during replay.
            last_seq: int | None = None
            while True:
                replay = terminal()
                if replay:
                    events = self._event_pages(run_id, deadline, refresh_resumed)
                else:
                    events = self._follow_events(run_id, deadline, last_seq)
                try:
                    for event in events:
                        # The synthetic completion shares the last persisted seq.
                        if isinstance(event, CompletedEvent):
                            yield event
                            return
                        if last_seq is not None and event.seq <= last_seq:
                            continue
                        last_seq = event.seq
                        yield event
                        if terminal() != replay:
                            break
                    else:
                        if replay and not terminal():
                            continue
                        return
                except TRANSIENT:
                    if not terminal():
                        raise
                    return
                finally:
                    events.close()

        reporter = _progress.create(progress)
        if reporter is not None:
            reporter.shown.update(_WARNED.pop(run_id, ()))
        if on_event is not None or on_metric is not None or reporter is not None:
            try:
                if reporter is not None or on_status is not None:
                    start = read_status(deadline, retry=False)
                    if start is not None:
                        status_changed(start)
                        if reporter is not None:
                            reporter.start(start)
                for event in wait_events():
                    if reporter is not None:
                        reporter.event(event)
                    if on_event is not None:
                        on_event(event)
                    if on_metric is not None and isinstance(event, MetricEvent):
                        on_metric(event.metric)
                    if isinstance(event, CompletedEvent) and event.run is not None:
                        if event.run.status in TERMINAL_RUN_STATUSES:
                            run = event.run
                    elif (
                        isinstance(event, PhaseEvent)
                        and on_status is not None
                        and (run is None or run.status not in {"completed", "failed", "cancelled"})
                    ):
                        refresh_status()
            except PollExpired as exc:
                if run is None or run.status not in TERMINAL_RUN_STATUSES:
                    raise timed_out() from exc
            finally:
                if reporter is not None:
                    reporter.close()
        backoff = h.Backoff(poll_interval)
        delay = 0.0
        while run is None or run.status not in TERMINAL_RUN_STATUSES:
            delay = max(delay, next_status_at - self._clock.monotonic())
            if delay > 0:
                self._sleep(delay, deadline)
            if self._expired(deadline):
                raise timed_out()
            try:
                current = read_status(deadline, retry=True)
            except PollExpired as exc:
                raise timed_out() from exc
            if current is not None:
                run = current
                status_changed(current)
                if terminal():
                    break
            delay = backoff.next()
        status_changed(run)
        return run


class Checkpoints(_Resource):
    """``client.checkpoints``."""

    def get(self, checkpoint_id: str) -> Checkpoint:
        """Get an active checkpoint by id."""
        return Checkpoint.from_api(self._wire.get_checkpoint(checkpoint_id), self._client)

    def promote(self, checkpoint_id: str, *, name: str | None = None) -> Artifact:
        """Copy a checkpoint into a new immutable artifact."""
        body = {} if name is None else {"name": h.check_slug(name, "artifact name")}
        return Artifact.from_api(self._wire.promote_checkpoint(checkpoint_id, body), self._client)

    def update(
        self,
        checkpoint_id: str,
        *,
        ttl_s: Any = UNSET,
        metadata: Mapping[str, Any] | None = None,
    ) -> Checkpoint:
        """Update an active checkpoint's TTL (seconds or ``None`` for permanent) and/or metadata."""
        body: dict[str, Any] = {}
        if ttl_s is not UNSET:
            body["ttl_s"] = ttl_s
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if not body:
            raise ValueError("Pass at least one of ttl_s= or metadata= to checkpoints.update().")
        return Checkpoint.from_api(self._wire.update_checkpoint(checkpoint_id, body), self._client)


class Artifacts(_Resource):
    """``client.artifacts``: immutable trained artifacts (``name@YYYY-MM-DD-n``, ``name@latest``)."""

    def get(self, ref: Any) -> Artifact:
        """An artifact by ``name@version``, ``name@latest`` or id."""
        return Artifact.from_api(self._wire.get_artifact(model_ref(ref)), self._client)

    def list(self, *, name: str | None = None, search: str | None = None, limit: int | None = None) -> Page[Artifact]:
        """Artifacts, newest first; ``name`` keeps one name's versions, ``search`` names containing it (any case) or the exact id."""
        return self._page(Artifact, lambda cursor: self._wire.list_artifacts(name=name, q=search, limit=limit, cursor=cursor))

    def upload(
        self,
        path: str | os.PathLike[str],
        *,
        base: Any,
        format: str = "peft_lora",
        name: str | None = None,
        idempotency_key: str | None = None,
    ) -> ArtifactImport:
        """Register local weights as an artifact; ``.wait()`` on the result returns it (``name@YYYY-MM-DD-n``).

        ``path`` is a directory (tarred), a single file or a ``.tar``/``.tar.gz``. An import
        worker checks the files against the format spec and ``base`` (a catalog model id):
        for ``peft_lora``, ``adapter_config.json``, the base model and revision, the target
        modules and every tensor shape against the base's ``config.json``. A failure raises
        :class:`grad.ArtifactImportFailedError` from ``wait()`` (``code`` ``invalid_artifact``,
        status 422) naming the file. The result downloads, evaluates and continues training like a
        trained artifact. ``name`` defaults to the file or directory name.
        """
        source = Path(path).expanduser()
        body: dict[str, Any] = {
            "base_model": model_ref(base),
            "format": h.check_artifact_format(format),
            "name": h.check_slug(name if name is not None else h.artifact_name(source), "artifact name"),
        }
        with tempfile.TemporaryDirectory(prefix="grad-upload-") as workdir:
            packed = h.pack_artifact(source, Path(workdir))
            ticket = self._wire.create_upload(h.artifact_upload_request(packed))
            with open(packed, "rb") as fh:
                self._client._transport.upload(
                    ticket["url"],
                    fh,
                    length=packed.stat().st_size,
                    headers=ticket.get("headers") or {},
                    method=ticket.get("method") or "PUT",
                    timeout=max(self._client._transport.timeout, 300.0),
                )
        body["source"] = {"kind": "upload", "upload_id": ticket["upload_id"]}
        return self._create_import(body, idempotency_key)

    def from_hf(
        self,
        uri: str,
        *,
        base: Any,
        format: str = "peft_lora",
        name: str | None = None,
        revision: str | None = None,
        integration: Any = None,
        idempotency_key: str | None = None,
    ) -> ArtifactImport:
        """Import weights from the Hugging Face Hub (``hf://owner/name[@revision]``); ``.wait()`` returns the artifact.

        The same checks as :meth:`upload`; the artifact pins the commit it imported
        (``provenance.uri``). ``integration`` names the Hugging Face integration whose token reads
        gated or private repos (default: the workspace's only one). ``name`` defaults to the repo's name.
        """
        repo, rev = h.parse_hf_uri(uri, revision)
        source: dict[str, Any] = {"kind": "hf", "repo": repo}
        if rev is not None:
            source["revision"] = rev
        hf = integration_name(integration)
        if hf is not None:
            source["integration"] = hf
        body: dict[str, Any] = {"source": source, "base_model": model_ref(base), "format": h.check_artifact_format(format)}
        if name is not None:
            body["name"] = h.check_slug(name, "artifact name")
        return self._create_import(body, idempotency_key)

    def get_import(self, import_id: str) -> ArtifactImport:
        """An upload or HF import (``artifacts.upload`` and ``from_hf`` wait for it)."""
        return ArtifactImport.from_api(self._wire.get_artifact_import(import_id), self._client)

    def list_imports(self, *, status: str | Iterable[str] | None = None, limit: int | None = None) -> Page[ArtifactImport]:
        """Artifact import jobs, newest first; ``status`` keeps these statuses."""
        statuses = _statuses(status)
        return self._page(ArtifactImport, lambda cursor: self._wire.list_artifact_imports(limit=limit, cursor=cursor, status=statuses))

    def _create_import(self, body: dict[str, Any], idempotency_key: str | None) -> ArtifactImport:
        return ArtifactImport.from_api(self._wire.create_artifact_import(body, idempotency_key=idempotency_key), self._client)

    def wait_import(self, import_id: str, *, timeout: float | None = None) -> Artifact:
        """Block until an upload or HF import finishes and return its artifact.

        Raises :class:`grad.ArtifactImportFailedError` (``code`` ``invalid_artifact``, status
        422, for files that break the format spec) when it failed.
        """
        deadline = self._deadline(timeout)
        backoff = h.Backoff()
        job: ArtifactImport | None = None
        try:
            job = self._poll_read(lambda: self.get_import(import_id), deadline, backoff)
            while job.status not in TERMINAL_IMPORT_STATUSES:
                self._sleep(backoff.next(), deadline)
                job = self._poll_read(lambda: self.get_import(import_id), deadline, backoff)
            if job.status == "failed" or not job.artifact_id:
                code = job.error_code or "artifact_import_failed"
                exc = ArtifactImportFailedError(f"Artifact import {job.id} ('{job.name}') failed: {job.error}", resource=job, error=job.error, code=code)
                exc.status = 422 if code == "invalid_artifact" else None
                raise exc
            artifact_id = job.artifact_id
            return self._poll_read(lambda: self.get(artifact_id), deadline, backoff)
        except PollExpired:
            budget = DEFAULT_WAIT_TIMEOUT if timeout is None else timeout
            if job is not None and job.status == "completed" and job.artifact_id:
                raise WaitTimeoutError(
                    f"Artifact import {import_id} completed, but fetching artifact {job.artifact_id} "
                    f"exceeded the {budget:g}s wait budget. Call client.artifacts.get() to retrieve it.",
                    resource=job,
                ) from None
            status = job.status if job else "unknown"
            raise WaitTimeoutError(
                f"Timed out waiting for artifact import {import_id} after {budget:g}s (last status: {status}).",
                resource=job,
            ) from None

    def download_url(self, ref: Any, *, timeout: float | None = None) -> ArtifactDownloadUrl:
        """A presigned URL of the artifact's bundle, valid 15 minutes: ``{url, expires_at, sha256, size_bytes, filename}``.

        Fetch it straight from storage (no API key); verify ``sha256``.
        """
        return self._wire.get_artifact_download_url(model_ref(ref), timeout=timeout)

    def download(
        self,
        ref: Any,
        path: str | os.PathLike[str] | None = None,
        *,
        format: str | None = None,
        overwrite: bool = False,
        timeout: float | None = None,
    ) -> Path:
        """Download an artifact, verifying its SHA-256 while streaming (nothing is buffered in memory).

        * ``format=None`` / ``"auto"`` (default): auto-dispatches from ``art.format`` —
          ``"peft"`` for ``peft_lora`` / ``merged_safetensors``, ``"files"`` for routers,
          embeddings, cartridges, decision/reward/reference bundles.
        * ``format="peft"``: extract into directory ``path``, checking every file
          against the bundle manifest; the result loads with
          ``vllm serve <base> --enable-lora --max-lora-rank 32 --lora-modules name=<path>``
          (or is merged weights). Raise ``--max-lora-rank`` to the adapter's ``r`` above 32: vLLM
          refuses an adapter above it (its own default is 16).
        * ``format="files"``: extract any artifact (routers, embeddings, cartridges).
        * ``format="bundle"``: keep the ``.grad.tar.gz`` (``path`` may be a file or a directory).

        Without ``path`` it goes to ``./<name>-<version>`` (``.grad.tar.gz`` for a bundle).
        ``overwrite=True`` replaces an existing directory, never the current one or its parents.

        A checksum mismatch or an unsafe archive entry deletes the partial download and raises.
        """
        art = self.get(ref)
        if format is None or format == "auto":
            resolved_format = "peft" if art.format in (None, "peft_lora", "merged_safetensors") else "files"
        else:
            resolved_format = format
        name = h.safe_file_name(str(art.name))
        filename = f"{name}-{art.version}.grad.tar.gz"
        plan = h.plan_download(path, fmt=resolved_format, filename=filename, overwrite=overwrite)
        resp = self._wire.download_artifact(art.ref, timeout=timeout or max(self._client._transport.timeout, 120.0))
        writer = h.HashingWriter(plan.temp_dir, f".{name}.")
        url = str(resp.url)
        try:
            try:
                for chunk in resp.iter_bytes():
                    writer.write(chunk)
            except httpx.TransportError as exc:
                raise self._client._transport.connection_error("GET", url, exc) from exc
            digest = writer.finish()
            h.verify_digest(digest, h.expected_sha(resp.headers.get("x-artifact-sha256"), art.sha256, url), url)
            if plan.format == "bundle":
                h.finalize_file(writer.path, plan.target)
                return plan.target
            return _extract(writer.path, plan, art.format, overwrite)
        except BaseException:
            writer.discard()
            raise
        finally:
            resp.close()
            if writer.path.exists() and plan.format != "bundle":
                writer.discard()


def _extract(bundle: Path, plan: h.DownloadPlan, artifact_format: str | None, overwrite: bool) -> Path:
    staging = Path(tempfile.mkdtemp(dir=plan.temp_dir, prefix=f".{plan.target.name}.extract-"))
    try:
        h.safe_extract_bundle(bundle, staging)
        if plan.format == "peft":
            h.check_peft_dir(staging, artifact_format)
        h.finalize_dir(staging, plan.target, overwrite=overwrite)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return plan.target


def _json(text: str) -> Any:
    return json.loads(text)


class Keys(_Resource):
    """``client.keys``: scoped workspace API keys."""

    def create(self, *, name: str, scopes: Sequence[str] | None = None, expires_at: str | None = None) -> CreatedApiKey:
        """Create a key; the returned ``secret`` is shown only once.

        Without ``scopes`` it is an ``admin`` key on a self-hosted server, or one
        with your role on Gradiated Cloud (after ``grad login``). ``expires_at``
        (RFC 3339) is Cloud-only.
        """
        body: dict[str, Any] = {"name": h.check_slug(name, "key name")}
        if scopes is not None:
            body["scopes"] = list(scopes)
        if expires_at is not None:
            body["expires_at"] = expires_at
        return CreatedApiKey.from_api(self._wire.create_api_key(body), self._client)

    def get(self, key_id: str) -> ApiKey:
        """Get a workspace API key by id (metadata only)."""
        return ApiKey.from_api(self._wire.get_api_key(key_id), self._client)

    def list(self, *, limit: int | None = None) -> Page[ApiKey]:
        """Workspace keys."""
        return self._page(ApiKey, lambda cursor: self._wire.list_api_keys(limit=limit, cursor=cursor))

    def revoke(self, key_id: str) -> ApiKey:
        """Revoke a key."""
        return ApiKey.from_api(self._wire.revoke_api_key(key_id), self._client)


class Evals(_Resource):
    """``client.evals``: server-executed evaluations with optional local Python scorers."""

    def plan(
        self,
        *,
        models: Sequence[Any],
        dataset: Any = None,
        rubric: Any = None,
        name: str | None = None,
        baseline: Any = None,
        baseline_eval: Any = None,
        gate: Any = None,
        samples: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        limit: int | None = None,
        pass_threshold: float | None = None,
        dataset_version: int | None = None,
    ) -> EvalPlan:
        """Estimate tasks, model/judge calls and cost ($0)."""
        body, _ = h.eval_body(**_eval_kwargs(locals()))
        if gate is not None:
            if baseline is None and baseline_eval is None:
                raise ValueError("A gate compares against a baseline: pass baseline= (one of the models) or baseline_eval=.")
            body["gate"] = gate.to_wire()
        if baseline_eval is not None:
            from ._env_evals import _baseline_eval

            body["baseline_eval"] = _baseline_eval(self._client, baseline_eval)
        return EvalPlan.from_api(self._wire.plan_eval(body), self._client)

    def create(
        self,
        *,
        models: Sequence[Any],
        dataset: Any = None,
        rubric: Any = None,
        name: str | None = None,
        baseline: Any = None,
        samples: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        limit: int | None = None,
        pass_threshold: float | None = None,
        dataset_version: int | None = None,
        idempotency_key: str | None = None,
        gate: Any = None,
        baseline_eval: Any = None,
        env: Any = None,
        tasks: Any = None,
        max_turns: int | None = None,
        max_concurrency: int = 16,
        timeout_s: float = 600.0,
        seed: int | None = None,
        thinking: Any = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: Any = None,
    ) -> Eval:
        """Queue an eval; chain ``.wait()`` (which also runs local ``Scorer`` functions).

        Local scorers are dry-run once on a sample record first, so a broken function fails
        before any model is called. The eval is billed (``ev.total_cost_usd``); ``evals.plan``
        estimates the cost at $0.

        ``gate=grad.Gate(max_drop=0.02)`` fails the eval's gate when a model regresses against
        ``baseline`` (a model of this eval) or ``baseline_eval`` (``(eval_id, model)`` of a
        completed eval on the same dataset and rubric).

        **Agent evals:** ``env=`` (an :class:`grad.Environment`) makes ``models`` policies
        (``policies.OpenAI(...)``, a Trainer, a snapshot) whose rollouts run here, on
        ``dataset`` or ``tasks``. ``wait()`` runs them with ``max_concurrency`` across all models
        (``timeout_s`` of environment time per rollout), posts outputs and trajectories, and
        waits for the judges and the summary. A resend with the same ``idempotency_key`` (CI:
        ``$GITHUB_RUN_ID``) returns the same eval, and ``wait()`` then runs only the missing cells.
        """
        if env is not None:
            from ._env_evals import create_env_eval

            if rubric is not None:
                raise ValueError("An agent eval scores with its environment's rubric: pass rubric= to the environment, not to evals.create.")
            if pass_threshold is not None:
                raise ValueError("pass_threshold is not supported for agent evals yet.")
            return create_env_eval(
                self._client, env=env, models=models, dataset=dataset, tasks=tasks, name=name, baseline=baseline, baseline_eval=baseline_eval,
                gate=gate, samples=samples, temperature=temperature, max_tokens=max_tokens, max_turns=max_turns, limit=limit,
                dataset_version=dataset_version, max_concurrency=max_concurrency, timeout_s=timeout_s, seed=seed,
                thinking=thinking, preserve_thinking=preserve_thinking, reasoning_effort=reasoning_effort,
                idempotency_key=idempotency_key,
            )
        if tasks is not None:
            raise ValueError("tasks= is for agent evals (env=); a single-turn eval runs on dataset=.")
        if thinking is not None or preserve_thinking is not None or reasoning_effort is not None:
            raise ValueError("thinking=, preserve_thinking= and reasoning_effort= are for agent evals (env=).")
        body, local = h.eval_body(**_eval_kwargs(locals()))
        if gate is not None:
            if baseline is None and baseline_eval is None:
                raise ValueError("A gate compares against a baseline: pass baseline= (one of the models) or baseline_eval=.")
            body["gate"] = gate.to_wire()
        if baseline_eval is not None:
            from ._env_evals import _baseline_eval

            body["baseline_eval"] = _baseline_eval(self._client, baseline_eval)
        if local is not None and local.local_scorers and dataset is not None:
            sample = next(iter(self._client.datasets.records(dataset, limit=1)), None)
            if sample is not None:
                local.dry_run(sample)
        ev = Eval.from_api(self._wire.create_eval(body, idempotency_key=idempotency_key), self._client)
        ev._local_rubric = local
        ev._gate = gate
        return ev

    def get(self, eval_id: str) -> Eval:
        """An eval by id."""
        return Eval.from_api(self._wire.get_eval(eval_id), self._client)

    def resume(
        self,
        eval_id: str,
        *,
        env: Any,
        models: Sequence[Any],
        gate: Any = None,
        max_turns: int | None = None,
        max_concurrency: int = 16,
        timeout_s: float = 600.0,
        seed: int | None = None,
        thinking: Any = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: Any = None,
    ) -> Eval:
        """Resume an agent eval by id; ``.wait()`` runs only the cells it has no output for."""
        from ._env_evals import resume_env_eval

        return resume_env_eval(
            self._client,
            eval_id,
            env=env,
            models=models,
            gate=gate,
            max_turns=max_turns,
            max_concurrency=max_concurrency,
            timeout_s=timeout_s,
            seed=seed,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            reasoning_effort=reasoning_effort,
        )

    def list(
        self, *, status: str | Iterable[str] | None = None, search: str | None = None, limit: int | None = None
    ) -> Page[Eval]:
        """Evals, newest first; ``status`` keeps these statuses (``"running"`` or a list), ``search`` names
        containing it (any case) or the exact id."""
        statuses = _statuses(status)
        return self._page(Eval, lambda cursor: self._wire.list_evals(limit=limit, cursor=cursor, status=statuses, q=search))

    def cancel(self, eval_id: str) -> Eval:
        """Cancel a queued, running or awaiting_scores eval."""
        return Eval.from_api(self._wire.cancel_eval(eval_id), self._client)

    def outputs(
        self,
        eval_id: str,
        *,
        model: Any = None,
        missing_scorer: str | None = None,
        fields: typing.Literal["key"] | None = None,
        limit: int | None = None,
    ) -> Page[EvalOutput]:
        """Generated outputs (optionally only those still missing ``missing_scorer``, or ``fields="key"`` for resume keys)."""
        ref = None if model is None else model_ref(model)
        return self._page(
            EvalOutput,
            lambda cursor: self._wire.list_eval_outputs(eval_id, model=ref, missing_scorer=missing_scorer, fields=fields, limit=limit, cursor=cursor),
        )

    def results(self, eval_id: str, *, model: Any = None, limit: int | None = None) -> Page[EvalResult]:
        """Per-task, per-model results."""
        ref = None if model is None else model_ref(model)
        return self._page(EvalResult, lambda cursor: self._wire.list_eval_results(eval_id, model=ref, limit=limit, cursor=cursor))

    def failures(self, eval_id: str, *, model: Any = None, threshold: float | None = None) -> EvalFailures:
        """Tasks scoring below ``threshold`` (default: the eval's pass threshold), all pages."""
        ref = None if model is None else model_ref(model)
        page = self._page(EvalResult, lambda cursor: self._wire.list_eval_failures(eval_id, model=ref, threshold=threshold, cursor=cursor))
        return EvalFailures(eval_id, page.to_list(), self._client)

    def post_scores(self, eval_id: str, scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Post ``{"output_id", "scorer", "score"}`` items in requests of 1,000.

        Returns the last response with ``accepted`` summed over every request."""
        result: dict[str, Any] = {}
        accepted = 0
        items = list(scores)
        for start in range(0, len(items), h.SCORES_PER_REQUEST):
            result = dict(self._wire.post_eval_scores(eval_id, {"scores": items[start : start + h.SCORES_PER_REQUEST]}))
            accepted += int(result.get("accepted") or 0)
        return {**result, "accepted": accepted} if result else result

    def score_pending(self, eval_id: str, rubric: Any) -> int:
        """Run local scorers on every output still missing their score and post them."""
        return self._score_pending(eval_id, rubric, None)

    def _score_pending(self, eval_id: str, rubric: Any, deadline: float | None) -> int:
        transport = self._client._transport
        with transport.poll_deadline(deadline):
            ev = self.get(eval_id)
        if ev.status != "awaiting_scores" or not ev.local_scorers:
            return 0
        scorers = h.local_scorers_for(rubric, ev.local_scorers, eval_id)
        posted = 0
        for name, scorer in scorers.items():
            previous: set[str] = set()
            while True:
                with transport.poll_deadline(deadline):
                    outputs = self._wire.list_eval_outputs(eval_id, missing_scorer=name, limit=LIST_EVAL_OUTPUTS_LIMIT_MAX).get("data") or []
                if not outputs:
                    break
                ids = {o["id"] for o in outputs}
                if ids & previous:
                    raise GradAPIError(
                        status=409,
                        code="scores_not_accepted",
                        title="Scores not accepted",
                        detail=f"The server still reports outputs missing '{name}' after they were scored.",
                        request_id=None,
                        method="POST",
                        url=self._client._transport.url(f"/v1/evals/{eval_id}/scores"),
                    )
                previous = ids
                batch = []
                for raw in outputs:
                    out = EvalOutput.from_api(raw, self._client)
                    batch.append({"output_id": out.id, "scorer": name, "score": scorer.score(out.trajectory(), where=f"output {out.id} ({out.model})")})
                with transport.poll_deadline(deadline):
                    self.post_scores(eval_id, batch)
                posted += len(batch)
        return posted

    def wait(self, eval_id: str, *, timeout: float | None = None, rubric: Any = None, raise_on_failure: bool = True, poll_interval: float = 0.5) -> Eval:
        """Block until the eval completes, scoring local Python scorers when it awaits them.

        The wait deadline bounds polling and login. A local scorer can finish
        its work, and a score submission started in time gets its HTTP timeout.
        """
        deadline = self._deadline(timeout)
        backoff = h.Backoff(poll_interval)
        ev: Eval | None = None
        while True:
            try:
                with self._client._transport.poll_deadline(deadline, live_poll=True):
                    ev = self.get(eval_id)
            except PollExpired:
                break
            except TRANSIENT:
                ev = None
            if ev is not None:
                if ev.status == "awaiting_scores":
                    try:
                        if self._score_pending(eval_id, rubric, deadline):
                            backoff.reset(poll_interval)
                            continue
                    except PollExpired:
                        break
                    except (LoginUnavailable, PollWriteResponseError):
                        pass  # Check which scores are still missing on the next poll.
                elif ev.status in TERMINAL_EVAL_STATUSES:
                    if ev.status == "failed" and raise_on_failure:
                        raise EvalFailedError(f"Eval {ev.id} ({ev.name}) failed: {ev.error or 'no error reported'}", resource=ev, error=ev.error)
                    ev._local_rubric = rubric
                    return ev
            if self._expired(deadline):
                break
            self._sleep(backoff.next(), deadline)
        raise WaitTimeoutError(f"Eval {eval_id} is still {ev.status if ev else 'unknown'} after {timeout if timeout is not None else DEFAULT_WAIT_TIMEOUT:g}s.", resource=ev)


def _eval_kwargs(values: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "models",
        "name",
        "dataset",
        "dataset_version",
        "rubric",
        "baseline",
        "samples",
        "temperature",
        "max_tokens",
        "limit",
        "pass_threshold",
    )
    return {k: values[k] for k in keys}


class Environments(_Resource):
    """``client.environments``: versioned Harbor & sandbox environment registry."""

    def push(
        self,
        path: str | os.PathLike[str],
        *,
        name: str | None = None,
        version: str | None = None,
        format: str | None = None,
        default_spec: Mapping[str, Any] | None = None,
    ) -> RegisteredEnvironment:
        """Pack a local environment directory (or `.tar.gz`), upload via presigned ticket, and register it."""
        source = Path(path).expanduser()
        env_name = h.check_slug(name if name is not None else h.artifact_name(source), "environment name")
        bundle = h.pack_environment_bundle(source)
        sha256 = hashlib.sha256(bundle).hexdigest()
        ticket = self._wire.create_upload(
            {
                "purpose": "environment_bundle",
                "filename": f"{env_name}.tar.gz"[:255],
                "size_bytes": len(bundle),
                "sha256": sha256,
            }
        )
        self._client._transport.upload(
            ticket["url"],
            io.BytesIO(bundle),
            length=len(bundle),
            headers=ticket.get("headers") or {},
            method=ticket.get("method") or "PUT",
            timeout=max(self._client._transport.timeout, 300.0),
        )
        body: dict[str, Any] = {
            "name": env_name,
            "upload_id": ticket["upload_id"],
        }
        if version is not None:
            body["version"] = version
        if format is not None:
            body["format"] = format
        if default_spec is not None:
            body["default_spec"] = dict(default_spec)
        return RegisteredEnvironment.from_api(self._wire.create_environment(body), self._client)

    def list(
        self,
        *,
        name: str | None = None,
        q: str | None = None,
        limit: int | None = None,
    ) -> Page[RegisteredEnvironment]:
        """List registered environments, newest first."""
        return self._page(
            RegisteredEnvironment,
            lambda cursor: self._wire.list_environments(name=name, q=q, limit=limit, cursor=cursor),
        )

    def get(self, ref: Any, *, include_bundle_url: bool = False) -> RegisteredEnvironment:
        """Fetch an environment by ``env_...`` id, ``name@version``, or ``name@latest``."""
        raw_ref = h.environment_ref(ref)
        return RegisteredEnvironment.from_api(
            self._wire.get_environment(raw_ref, include_bundle_url=True if include_bundle_url else None),
            self._client,
        )

    def delete(self, ref: Any) -> dict[str, Any]:
        """Soft-delete a registered environment by id or ``name@version``."""
        return dict(self._wire.delete_environment(h.environment_ref(ref)))

    def pull(self, ref: Any, dest: str | os.PathLike[str]) -> Path:
        """Download and safely unpack a registered environment bundle into ``dest``."""
        from .sandboxes.base import unpack_tar_gz_safe

        meta = self.get(ref, include_bundle_url=True)
        if not meta.bundle_url:
            raise InvalidResponseError(
                f"Environment {meta.ref!r} response did not include bundle_url.",
                method="GET",
                url=self._client._transport.url(f"/v1/environments/{meta.id}"),
                status=200,
                request_id=None,
            )
        raw_bytes = self._download_bundle(meta.bundle_url, expected_sha256=meta.bundle_sha256 or None)
        target = Path(dest).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        unpack_tar_gz_safe(raw_bytes, target)
        return target

    def load(
        self,
        ref: Any,
        *,
        provider: Any = None,
        cache_dir: str | os.PathLike[str] | None = None,
        tools: Any = "coding",
        max_turns: int = 30,
        harness_cmd: Any = None,
        api_format: Any = "openai",
        agent_env: Mapping[str, str] | None = None,
        rubric: Any = None,
        system_prompt: str | None = None,
        max_output_chars: int = 16_000,
        compaction: Any = None,
    ) -> Any:
        """Fetch a registered environment bundle and return a ready-to-rollout :class:`HarborEnvironment` or :class:`SandboxEnvironment`.

        Uses local :class:`DockerProvider` by default. Pass ``provider=`` to override.
        """
        from .harbor import HarborEnvironment, _discover_harbor_dirs
        from .records import Task
        from .sandbox_env import SandboxEnvironment
        from .sandboxes.base import SandboxError, unpack_tar_gz_safe
        from .sandboxes.docker import DockerProvider

        meta = self.get(ref, include_bundle_url=True)
        if not meta.bundle_url:
            raise InvalidResponseError(
                f"Environment {meta.ref!r} response did not include bundle_url.",
                method="GET",
                url=self._client._transport.url(f"/v1/environments/{meta.id}"),
                status=200,
                request_id=None,
            )

        base_cache = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else (Path.home() / ".cache" / "grad" / "environments").resolve()
        )
        cache_key = meta.bundle_sha256 or hashlib.sha256(f"{meta.id}:{meta.version}".encode("utf-8")).hexdigest()
        extract_dir = base_cache / cache_key
        ready_marker = extract_dir / ".grad_ready"

        if not ready_marker.is_file():
            raw_bytes = self._download_bundle(meta.bundle_url, expected_sha256=meta.bundle_sha256 or None)
            base_cache.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f"{cache_key[:12]}-", dir=str(base_cache)))
            try:
                unpack_tar_gz_safe(raw_bytes, staging)
                (staging / ".grad_ready").write_text(meta.ref + "\n", encoding="utf-8")
                if extract_dir.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                else:
                    staging.rename(extract_dir)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise

        root = _unwrap_single_env_dir(extract_dir)
        resolved_provider: Any = provider if provider is not None else DockerProvider()

        if meta.format == "harbor" or _discover_harbor_dirs(root):
            return HarborEnvironment.from_source(
                root,
                provider=resolved_provider,
                tools=tools,
                max_turns=max_turns,
                harness_cmd=harness_cmd,
                api_format=api_format,
                agent_env=agent_env,
                rubric=rubric,
                system_prompt=system_prompt,
                max_output_chars=max_output_chars,
                compaction=compaction,
                version=meta.version,
            )

        spec = _sandbox_spec_from_extracted_dir(root, meta.default_spec)
        inst_file = root / "instruction.md"
        readme_file = root / "README.md"
        instruction = (
            inst_file.read_text(encoding="utf-8")
            if inst_file.is_file()
            else (readme_file.read_text(encoding="utf-8") if readme_file.is_file() else f"Complete the task in {meta.ref}.")
        )
        tests_dir = root / "tests"
        verify_files: dict[str, Path] | None = {"/tests": tests_dir} if tests_dir.is_dir() else None
        verify_cmd = "bash /tests/test.sh" if (tests_dir / "test.sh").is_file() else None
        task = Task(prompt=instruction, id=meta.name, metadata={"environment": meta.ref, "environment_id": meta.id})

        if spec is None:
            raise SandboxError(
                f"Registered environment {meta.ref!r} has neither Harbor tasks nor a Dockerfile/Compose file.",
                code="invalid_environment_bundle",
            )
        return SandboxEnvironment(
            spec=spec,
            provider=resolved_provider,
            tools=tools,
            verify_cmd=verify_cmd,
            verify_files=verify_files,
            rubric=rubric,
            tasks=[task],
            max_turns=max_turns,
            system_prompt=system_prompt,
            max_output_chars=max_output_chars,
            compaction=compaction,
            version=meta.version,
            _default_reward_rubric=verify_cmd is not None and rubric is None,
        )

    def _download_bundle(self, bundle_url: str, *, expected_sha256: str | None) -> bytes:
        resp = httpx.get(bundle_url, timeout=max(self._client._transport.timeout, 120.0), follow_redirects=True)
        if resp.status_code >= 400:
            raise GradAPIError(
                status=resp.status_code,
                code="bundle_download_failed",
                title="Bundle download failed",
                detail=f"Failed to download environment bundle (HTTP {resp.status_code}).",
                request_id=resp.headers.get("x-request-id"),
                method="GET",
                url=bundle_url,
            )
        raw = resp.content
        if expected_sha256:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected_sha256:
                raise InvalidResponseError(
                    f"Environment bundle SHA-256 mismatch: expected {expected_sha256}, got {actual}.",
                    method="GET",
                    url=bundle_url,
                    status=resp.status_code,
                    request_id=resp.headers.get("x-request-id"),
                )
        return raw


def _unwrap_single_env_dir(root: Path) -> Path:
    entries = [p for p in root.iterdir() if p.name != ".grad_ready"]
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        compose_names = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
        is_env = (
            (inner / "task.toml").is_file()
            or (inner / "Dockerfile").is_file()
            or (inner / "environment" / "Dockerfile").is_file()
            or any((inner / c).is_file() or (inner / "environment" / c).is_file() for c in compose_names)
        )
        if is_env:
            return inner
    return root


def _sandbox_spec_from_extracted_dir(root: Path, default_spec: Mapping[str, Any]) -> Any:
    from .sandboxes.base import SandboxSpec

    compose_names = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
    env_dir = root / "environment"
    search_dir = env_dir if env_dir.is_dir() else root

    compose_file: Path | None = None
    for name in compose_names:
        candidate = search_dir / name
        if candidate.is_file():
            compose_file = candidate
            break
    dockerfile: Path | None = None
    if compose_file is None and (search_dir / "Dockerfile").is_file():
        dockerfile = search_dir / "Dockerfile"

    image_val = default_spec.get("image")
    image = str(image_val).strip() if isinstance(image_val, str) and image_val.strip() else None
    if image is None and compose_file is None and dockerfile is None:
        return None

    raw_net = default_spec.get("network")
    network: typing.Literal["none", "egress_allowlist", "full"] = (
        raw_net if raw_net in ("none", "egress_allowlist", "full") else "none"
    )
    raw_shm = default_spec.get("shm_size_mb")
    shm_size_mb = int(raw_shm) if isinstance(raw_shm, int) and not isinstance(raw_shm, bool) and raw_shm > 0 else None
    raw_env = default_spec.get("env")
    env_vars = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else {}
    return SandboxSpec(
        image=image,
        dockerfile=None if (image or compose_file) else dockerfile,
        compose_file=compose_file,
        cpu=float(default_spec.get("cpus", default_spec.get("cpu", 2.0))),
        memory_mb=int(default_spec.get("memory_mb", 2048)),
        disk_mb=int(default_spec.get("disk_mb", 10240)),
        shm_size_mb=shm_size_mb,
        gpu=int(default_spec.get("gpu", 0)),
        network=network,
        egress_allowlist=tuple(str(x) for x in (default_spec.get("egress_allowlist") or ())),
        env=env_vars,
        workdir=str(default_spec.get("workdir") or "/workspace"),
        timeout_s=float(default_spec.get("timeout_s", 600.0)),
    )


class Media(_Resource):
    """``client.media``: content-addressed image & WAV audio uploads for multimodal trainer ops."""

    def upload(
        self,
        source: Any,
        *,
        kind: str | None = None,
        mime: str | None = None,
    ) -> MediaObject:
        """Upload an image (PNG/JPEG/WebP) or WAV audio blob via ``POST /v1/media``.

        Accepts a :class:`grad.Image`, :class:`grad.Audio`, :class:`grad.MediaObject`,
        ``data:`` URI, ``grad://media/<id>`` / ``med_...`` ref, file path (``str`` / ``Path``),
        or raw ``bytes``. Already-uploaded refs short-circuit without a network POST; binary
        uploads send raw bytes with ``Content-Type`` directly when supported by the transport.
        Idempotent per workspace by SHA-256.
        """
        from ._transport import new_idempotency_key
        from .media import Audio, Image, _extract_media_id

        if isinstance(source, MediaObject):
            return source

        raw_bytes: bytes
        resolved_kind: str
        resolved_mime: str

        if isinstance(source, Image):
            if source.media_id is not None:
                return MediaObject(
                    id=source.media_id,
                    kind="image",
                    mime=source.mime or "image/png",
                    size_bytes=len(source.data),
                    _client=self._client,
                )
            raw_bytes, resolved_kind, resolved_mime = source.data, "image", source.mime or "image/png"
        elif isinstance(source, Audio):
            if source.media_id is not None:
                return MediaObject(
                    id=source.media_id,
                    kind="audio",
                    mime="audio/wav",
                    size_bytes=len(source.data),
                    _client=self._client,
                )
            raw_bytes, resolved_kind, resolved_mime = source.data, "audio", "audio/wav"
        elif isinstance(source, (bytes, bytearray, memoryview)):
            raw = bytes(source)
            is_wav = kind == "audio" or mime == "audio/wav" or (len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE")
            if is_wav:
                aud = Audio.from_bytes(raw)
                raw_bytes, resolved_kind, resolved_mime = aud.data, "audio", "audio/wav"
            else:
                img = Image.from_bytes(raw, mime=mime)
                assert img.mime is not None
                raw_bytes, resolved_kind, resolved_mime = img.data, "image", img.mime
        elif isinstance(source, (str, Path)):
            if isinstance(source, str):
                existing_id = _extract_media_id(source)
                if existing_id is not None:
                    return self.get(existing_id)
                if source.startswith("data:"):
                    if source.lower().startswith("data:audio/") or kind == "audio" or mime == "audio/wav":
                        aud = Audio.from_data_uri(source)
                        raw_bytes, resolved_kind, resolved_mime = aud.data, "audio", "audio/wav"
                    else:
                        img = Image.from_data_uri(source)
                        assert img.mime is not None
                        raw_bytes, resolved_kind, resolved_mime = img.data, "image", img.mime
                else:
                    p = Path(source)
                    is_wav = kind == "audio" or mime == "audio/wav" or p.suffix.lower() == ".wav"
                    if is_wav:
                        aud = Audio.from_file(p)
                        raw_bytes, resolved_kind, resolved_mime = aud.data, "audio", "audio/wav"
                    else:
                        img = Image.from_file(p, mime=mime)
                        assert img.mime is not None
                        raw_bytes, resolved_kind, resolved_mime = img.data, "image", img.mime
            else:
                p = Path(source)
                is_wav = kind == "audio" or mime == "audio/wav" or p.suffix.lower() == ".wav"
                if is_wav:
                    aud = Audio.from_file(p)
                    raw_bytes, resolved_kind, resolved_mime = aud.data, "audio", "audio/wav"
                else:
                    img = Image.from_file(p, mime=mime)
                    assert img.mime is not None
                    raw_bytes, resolved_kind, resolved_mime = img.data, "image", img.mime
        else:
            raise TypeError(f"media.upload expects Image, Audio, MediaObject, Path, str, or bytes; got {type(source).__name__}.")

        transport = getattr(self._client, "_transport", None)
        if transport is not None and callable(getattr(transport, "_execute", None)):
            url = transport.url("/v1/media")
            hdrs = transport._headers(
                accept="application/json",
                content_type=resolved_mime,
                extra={"Idempotency-Key": new_idempotency_key()},
                auth=True,
            )
            resp = transport._execute("POST", url, headers=hdrs, timeout=transport.timeout, body=raw_bytes)
            data = transport._read("POST", url, resp)
            try:
                parsed = json.loads(data.decode("utf-8"))
            except ValueError:
                snippet = " ".join(data.decode("utf-8", errors="replace").split())[:200]
                raise InvalidResponseError(
                    f"Expected JSON from POST {url} (HTTP {resp.status_code}) but got: {snippet!r}.",
                    method="POST",
                    url=url,
                    status=resp.status_code,
                    request_id=resp.headers.get("x-request-id"),
                ) from None
            return MediaObject.from_api(parsed, self._client)

        import base64

        payload = {"kind": resolved_kind, "mime": resolved_mime, "data": base64.b64encode(raw_bytes).decode("ascii")}
        return MediaObject.from_api(self._wire.upload_media(payload), self._client)

    def get(self, media_id: str) -> MediaObject:
        """Fetch metadata for an uploaded media object by ``med_...`` id."""
        return MediaObject.from_api(self._wire.get_media(media_id), self._client)


class _Chunks(io.RawIOBase):
    """A byte iterator as a readable stream (for gzip over a streamed download)."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._buf = b""

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        while not self._buf:
            try:
                self._buf = next(self._chunks)
            except StopIteration:
                return 0
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def _fetch_to(url: str, target: Path, timeout: float) -> None:
    """Streams a presigned URL to ``target`` (atomically)."""
    tmp = target.with_name(f".{target.name}.part")
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as resp, tmp.open("wb") as out:
        resp.raise_for_status()
        for chunk in resp.iter_bytes():
            out.write(chunk)
    tmp.replace(target)
