"""Import jobs: file uploads, Hugging Face datasets and source syncs → DatasetRecord batches.

``run(source, connector, *, emit_batch, workdir, source_page=None) -> ImportSummary``

``source`` is one of

- ``{"kind": "file", "path": ..., "format": ...}`` (the worker downloads the upload first);
- ``{"kind": "hf", "repo": ..., "split": ..., "config": ..., "columns": {field: column},
  "limit": n}`` (column mappings may also be top-level keys, e.g. ``"prompt": "question"``);
- ``{"kind": "provider", "provider": "langfuse", "host": ..., "secret": ..., "project": ...,
  "filters": {...}, "sample_rate": 0..1, "max_records": n | None, "watermark": {...} | None,
  "full": bool}``: a sync from an observability provider. The summary carries the new
  ``watermark`` and the number of new ``traces`` (what the source's caps count); ``source_page`` is the worker's job-scoped page
  function for providers that read through grad-server (``gradiated``).

For files and HF, ``connector`` forces one parser (``None`` auto-detects per row). Bad rows are
skipped and reported in ``errors`` (capped), never fatal; an unreadable source raises a
``SourceUnavailableError`` subclass. ``errors`` also names the HF columns auto-detection ignored.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from .errors import InvalidManifestError, SourceUnavailableError
from .formats import FORMATS, IncompleteSpan, is_otel, is_standard_layout
from .providers import PROVIDERS, SyncEngine, build_provider
from .providers.langfuse_manifest import LangfuseManifestProvider
from .providers.merge_sync import Lookup, MergeSync
from .records import is_score_update, is_usable
from .runner_types import ImportSummary
from .sources import file_rows, hf_rows, ignored_columns_note

DEFAULT_BATCH_SIZE = 500
#: A batch of JSONL file rows is also emitted once the lines it was parsed from reach this (a
#: bulk chunk's size), so a run of large records doesn't wait in memory for 500 of them.
BATCH_BYTES = 64 * 1024 * 1024
MAX_ERRORS = 100
SUPPORTED_CONNECTORS = (*FORMATS, *PROVIDERS)


def detect_source(row: dict[str, Any]) -> str:
    """Auto-detect the file format of a single row."""
    if is_otel(row):
        return "otel"
    if is_standard_layout(row):
        return "grad_trajectories"
    for name, provider in PROVIDERS.items():
        if provider.detect(row):
            return name
    return "grad_trajectories"


def parse_row(row: Any, source: str = "auto") -> tuple[dict[str, Any] | None, str | None]:
    """Parse one row. Returns (record, None) or (None, skip reason)."""
    if source != "auto" and source not in SUPPORTED_CONNECTORS:
        raise ValueError(f"Unknown trace connector '{source}'. Supported: {', '.join(SUPPORTED_CONNECTORS)}.")
    if not isinstance(row, dict):
        return None, "not_an_object"
    name = detect_source(row) if source == "auto" else source
    try:
        record = FORMATS[name](row) if name in FORMATS else PROVIDERS[name]().to_record(row)
    except IncompleteSpan:
        return None, f"{name}:incomplete"
    if record is None:
        return None, f"{name}:no_messages"
    # A score update (metadata.score_update, an id, scores) overlays an earlier record.
    if not is_usable(record) and not (is_score_update(record) and record.get("id")):
        return None, f"{name}:no_messages"
    return record, None


def normalize_traces_with_stats(rows: Iterable[Any], *, source: str = "auto") -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for row in rows:
        record, reason = parse_row(row, source)
        if record is None:
            skipped[str(reason)] += 1
        else:
            records.append(record)
    return records, dict(skipped)


def normalize_traces(rows: Iterable[Any], *, source: str = "auto") -> list[dict[str, Any]]:
    return normalize_traces_with_stats(rows, source=source)[0]


def _sync(
    source: dict[str, Any], emit_batch: Callable[[list[dict[str, Any]]], None], source_page: Any,
    source_records: Lookup | None, workdir: Path, manifest_download: Callable[[str, Path], None] | None,
) -> ImportSummary:
    provider = build_provider(source, pull=source_page)
    if source.get("manifest") is not None:
        if source_records is None or manifest_download is None or provider.name != "langfuse":
            raise InvalidManifestError("A Langfuse manifest needs a staged source sync job")
        manifest = source["manifest"]
        staging = workdir / "langfuse-manifest"
        staging.mkdir()
        index = {entry["key"]: (seq, entry) for seq, entry in enumerate(manifest["files"])}

        def staged(entry: dict[str, Any], path: Path) -> Path:
            if not path.exists():
                manifest_download(entry["download_url"], path)
                if path.stat().st_size != entry["size_bytes"]:
                    raise InvalidManifestError("The staged Langfuse file changed size during download")
            return path

        def open_file(key: str) -> Path:
            try:
                seq, entry = index[key]
            except KeyError:
                raise InvalidManifestError("The Langfuse manifest references a file that has not been staged") from None
            return staged(entry, staging / f"file-{seq}")

        path = staged(manifest, staging / "manifest.json")
        try:
            contents = json.loads(path.read_bytes())
        except ValueError:
            raise InvalidManifestError("The staged Langfuse manifest is not valid JSON") from None
        if not isinstance(contents, dict):
            raise InvalidManifestError("The staged Langfuse manifest must be a JSON object")
        provider = LangfuseManifestProvider(provider.spec, manifest["key"], contents, open_file)
    if source_records is not None:
        result = MergeSync(provider, source, source_records, emit_batch, workdir).run()
        return ImportSummary(
            records=result.records, skipped=result.error_count, errors=result.errors,
            watermark=result.checkpoint, traces=result.new_rows, sync=result.stats(),
            dataset_version=int(source["dataset_version"]),
        )

    batch_size = int(source.get("batch_size", DEFAULT_BATCH_SIZE))
    max_records = source.get("max_records")
    engine = SyncEngine(
        provider,
        emit_batch=emit_batch,
        batch_size=batch_size,
        sample_rate=float(source.get("sample_rate", 1.0)),
        max_records=None if max_records is None else int(max_records),
    )
    result = engine.run(source.get("watermark"), full=bool(source.get("full")))
    return ImportSummary(
        records=result.records,
        skipped=result.skipped,
        errors=[*result.notes(), *getattr(provider, "notes", ()), *result.errors],
        watermark=result.watermark,
        traces=result.traces,
    )


def run(
    source: dict[str, Any],
    connector: str | None,
    *,
    emit_batch: Callable[[list[dict[str, Any]]], None],
    workdir: Path,
    source_page: Callable[[str | None], dict[str, Any]] | None = None,
    source_records: Lookup | None = None,
    manifest_download: Callable[[str, Path], None] | None = None,
) -> ImportSummary:
    if connector is not None and connector not in SUPPORTED_CONNECTORS:
        raise SourceUnavailableError(f"Unknown connector '{connector}'. Supported: {', '.join(SUPPORTED_CONNECTORS)}.")
    kind = str(source.get("type") or source.get("kind") or "file").lower()
    if kind == "provider":
        return _sync(source, emit_batch, source_page, source_records, workdir, manifest_download)
    if kind == "file":
        if not source.get("path"):
            raise SourceUnavailableError("File source needs a local 'path'.")
        read = 0

        def count(size: int) -> None:
            nonlocal read
            read += size

        rows = file_rows(Path(source["path"]), str(source.get("format") or "auto"), count=count)
        batch_size = max(1, int(source.get("batch_size", DEFAULT_BATCH_SIZE)))
        return emit_rows(rows, connector, emit_batch=emit_batch, batch_size=batch_size, input_bytes=lambda: read)
    ignored_columns: set[str] = set()
    if kind in ("hf", "huggingface"):
        rows = hf_rows(source, ignored_columns=ignored_columns)
    else:
        raise SourceUnavailableError(f"Unknown import source type '{kind}' (file, hf or provider).")

    batch_size = max(1, int(source.get("batch_size", DEFAULT_BATCH_SIZE)))
    summary = emit_rows(rows, connector, emit_batch=emit_batch, batch_size=batch_size)
    if ignored_columns:
        summary.errors.insert(0, ignored_columns_note(ignored_columns))
    return summary


def emit_rows(
    rows: Iterable[tuple[str, Any, str | None]],
    connector: str | None,
    *,
    emit_batch: Callable[[list[dict[str, Any]]], None],
    batch_size: int = DEFAULT_BATCH_SIZE,
    input_bytes: Callable[[], int] | None = None,
) -> ImportSummary:
    """Parses file rows ``(location, row, error)`` into records, emitted in batches of
    ``batch_size``, or sooner once the input read for a batch (``input_bytes``, a running
    total) reaches ``BATCH_BYTES``. Batches only group the calls to ``emit_batch``: the
    records, their order and the rows' locations don't depend on where a batch ends."""
    summary = ImportSummary(records=0, skipped=0, errors=[])
    batch: list[dict[str, Any]] = []
    emitted_at = 0

    def fail(location: str, message: str) -> None:
        summary.skipped += 1
        if len(summary.errors) < MAX_ERRORS:
            summary.errors.append(f"{location}: {message}")
        elif len(summary.errors) == MAX_ERRORS:
            summary.errors.append("further errors omitted")

    for location, row, error in rows:
        if error is not None:
            fail(location, error)
            continue
        try:
            record, reason = parse_row(row, connector or "auto")
        except Exception as exc:  # a malformed row must not stop the import
            fail(location, f"{type(exc).__name__}: {exc}")
            continue
        if record is None:
            fail(location, f"skipped ({reason})")
            continue
        batch.append(record)
        if len(batch) >= batch_size or (input_bytes is not None and input_bytes() - emitted_at >= BATCH_BYTES):
            emit_batch(batch)
            summary.records += len(batch)
            batch = []
            emitted_at = input_bytes() if input_bytes is not None else 0
    if batch:
        emit_batch(batch)
        summary.records += len(batch)
    return summary
