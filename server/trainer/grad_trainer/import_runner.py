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

For files and HF, ``connector`` forces one parser (``None`` auto-detects per row). Bad rows
are skipped and reported in ``errors`` (capped). An unreadable source or an invalid
row in a pinned benchmark raises ``SourceUnavailableError``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from .errors import InvalidManifestError, SourceUnavailableError
from .formats import FORMATS, BinaryModelLabelError, is_otel, is_standard_layout
from .providers import PROVIDERS, SyncEngine, build_provider
from .providers.langfuse import _field as langfuse_field
from .providers.langfuse_manifest import LangfuseManifestProvider
from .providers.posthog import PostHogProvider
from .providers.merge_sync import Lookup, MergeSync
from .records import BinaryContentError, contains_binary, is_score_update, is_usable
from .runner_types import ImportSummary
from .sources import (
    BINARY_MODEL_LABEL_ERROR, file_reader, hf_rows, json_safe, metadata_fields, model_label_error, needs_conversion,
)
from .sources import file_rows as file_rows

DEFAULT_BATCH_SIZE = 500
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


def _metadata_maps(row: dict[str, Any], name: str) -> dict[str, Any]:
    if name == "posthog":
        if isinstance(row.get("properties"), list):
            return {**row, "properties": metadata_fields(row["properties"])}
        return row
    if name == "otel":
        return row
    if isinstance(row.get("metadata"), list):
        row = {**row, "metadata": metadata_fields(row["metadata"])}
    metadata = row.get("metadata")
    if name == "langsmith" and not isinstance(metadata, dict):
        extra = row.get("extra")
        if isinstance(extra, dict) and isinstance(extra.get("metadata"), (dict, list)):
            fallback = metadata_fields(extra["metadata"])
            if isinstance(fallback, dict):
                return {**row, "metadata": fallback}
    return row


def _binary_input_error(row: dict[str, Any], name: str) -> str | None:
    # coerce_scores checks names and selected values after discarding unused fields.
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    if name == "otel":
        return None  # parse_otel checks selected model values and binary OTLP identifiers.
    elif name in FORMATS:
        values = [row.get(k) for k in ("id", "session_id", "group_id")]
    elif name == "langfuse":
        # Langfuse preserves the selected model's type. Check it after provider mapping.
        values = [langfuse_field(row, "traceId") or row.get("id"), langfuse_field(row, "sessionId")]
    elif name == "langsmith":
        extra = row.get("extra")
        if not isinstance(row.get("metadata"), dict) and isinstance(extra, dict) and isinstance(extra.get("metadata"), dict):
            meta = extra["metadata"]
        thread = row.get("thread_id") or meta.get("thread_id") or meta.get("session_id") or meta.get("conversation_id")
        values = [row.get("id"), thread]
    elif name == "posthog":
        props = PostHogProvider._props(row)
        values = [
            row.get("trace_id") or props.get("$ai_trace_id") or row.get("uuid") or row.get("id"),
            row.get("session_id") or props.get("$ai_session_id"),
        ]
    elif name == "braintrust":
        session = meta.get("session_id") or meta.get("thread_id") or row.get("root_span_id")
        values = [row.get("id"), session]
    elif name == "gradiated":
        values = [row.get("trace_id") or row.get("id"), row.get("session_id")]
    else:
        return None
    return "binary_content" if contains_binary(values) else None


def parse_row(row: Any, source: str = "auto", *, decoded_json: bool = False) -> tuple[dict[str, Any] | None, str | None]:
    """Parse one row. Returns (record, None) or (None, skip reason)."""
    if source != "auto" and source not in SUPPORTED_CONNECTORS:
        raise ValueError(f"Unknown trace connector '{source}'. Supported: {', '.join(SUPPORTED_CONNECTORS)}.")
    if not isinstance(row, dict):
        return None, "not_an_object"
    try:
        name = detect_source(row) if source == "auto" else source
        if not decoded_json:
            try:
                row = _metadata_maps(row, name)
            except ValueError:
                return None, "binary_metadata"
            if reason := _binary_input_error(row, name):
                return None, reason
        record = FORMATS[name](row) if name in FORMATS else PROVIDERS[name]().to_record(row)
    except BinaryModelLabelError:
        return None, "binary_model_label"
    except BinaryContentError:
        return None, "binary_content"
    if record is None:
        return None, f"{name}:no_messages"
    # Native Parquet uploads can carry binary labels even without a Hub mapping.
    if not decoded_json and needs_conversion(record):
        metadata = record.get("metadata")
        if model_label_error(metadata):
            return None, "binary_model_label"
        # Check selected provider labels after mapping, so an unused binary
        # fallback cannot reject the row or become a shared size-marker label.
        if name in ("langfuse", "langsmith") and isinstance(metadata, dict):
            labels = ("version", "release", "environment", "user_id", "tags", "name")
            if any(contains_binary(metadata.get(key)) for key in labels):
                return None, "binary_metadata"
        if metadata is not None and needs_conversion(metadata):
            invalid = "binary_metadata" if contains_binary(metadata) else "invalid_metadata"
            # DatasetRecord requires an object, even when the scalar values are convertible.
            if not isinstance(metadata, dict):
                return None, invalid
            try:
                record["metadata"] = json_safe(metadata)
            except RecursionError:
                return None, invalid
            if contains_binary(record["metadata"]):
                return None, "binary_metadata"
        # Native include_raw exports can have attachments unrelated to
        # training. Never replace bytes in the selected messages or labels.
        if isinstance(record.get("raw"), dict) and needs_conversion(record["raw"]):
            try:
                record["raw"] = json_safe(record["raw"])
            except RecursionError:
                return None, "invalid_record"
        if contains_binary(record):
            return None, "binary_content"
        if needs_conversion(record):
            try:
                record = json_safe(record)
            except RecursionError:
                return None, "invalid_record"
            # json_safe converts values only. Non-JSON keys remain invalid.
            if needs_conversion(record):
                return None, "invalid_record"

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
    check_stop: Callable[[], None] | None,
) -> ImportSummary:
    if check_stop is not None:
        check_stop()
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
        provider = LangfuseManifestProvider(provider.spec, manifest["key"], contents, open_file, check_stop=check_stop)
    if source_records is not None:
        result = MergeSync(provider, source, source_records, emit_batch, workdir, check_stop=check_stop).run()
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
        check_stop=check_stop,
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
    check_stop: Callable[[], None] | None = None,
) -> ImportSummary:
    if connector is not None and connector not in SUPPORTED_CONNECTORS:
        raise SourceUnavailableError(f"Unknown connector '{connector}'. Supported: {', '.join(SUPPORTED_CONNECTORS)}.")
    kind = str(source.get("type") or source.get("kind") or "file").lower()
    if kind == "provider":
        return _sync(source, emit_batch, source_page, source_records, workdir, manifest_download, check_stop)
    if kind == "file":
        if not source.get("path"):
            raise SourceUnavailableError("File source needs a local 'path'.")
        rows, decoded_json = file_reader(Path(source["path"]), str(source.get("format") or "auto"))
    elif kind in ("hf", "huggingface"):
        rows = hf_rows(source)
        decoded_json = False
    else:
        raise SourceUnavailableError(f"Unknown import source type '{kind}' (file, hf or provider).")

    batch_size = max(1, int(source.get("batch_size", DEFAULT_BATCH_SIZE)))
    summary = emit_rows(rows, connector, emit_batch=emit_batch, batch_size=batch_size, check_stop=check_stop, decoded_json=decoded_json)
    if kind in ("hf", "huggingface") and source.get("benchmark") and summary.skipped:
        # Include the location and skip category, never an exception's raw value.
        detail = ": ".join(summary.errors[0].split(": ", 2)[:2])
        raise SourceUnavailableError(
            f"A benchmark row could not be imported ({detail}). Check the pinned revision and connector."
        )
    return summary


def emit_rows(
    rows: Iterable[tuple[str, Any, str | None]],
    connector: str | None,
    *,
    emit_batch: Callable[[list[dict[str, Any]]], None],
    batch_size: int = DEFAULT_BATCH_SIZE,
    check_stop: Callable[[], None] | None = None,
    decoded_json: bool = False,
) -> ImportSummary:
    """Parses file rows ``(location, row, error)`` into records, emitted in batches."""
    summary = ImportSummary(records=0, skipped=0, errors=[])
    batch: list[dict[str, Any]] = []

    def fail(location: str, message: str) -> None:
        summary.skipped += 1
        if len(summary.errors) < MAX_ERRORS:
            summary.errors.append(f"{location}: {message}")
        elif len(summary.errors) == MAX_ERRORS:
            summary.errors.append("further errors omitted")

    for location, row, error in rows:
        if check_stop is not None:
            check_stop()
        if error is not None:
            fail(location, error)
            continue
        try:
            record, reason = parse_row(row, connector or "auto", decoded_json=decoded_json)
        except Exception as exc:  # a malformed row must not stop the import
            fail(location, f"{type(exc).__name__}: {exc}")
            continue
        if record is None:
            if reason == "binary_model_label":
                fail(location, BINARY_MODEL_LABEL_ERROR)
            elif reason == "binary_metadata":
                fail(location, "binary metadata. Use a shallow object with text keys.")
            elif reason == "invalid_metadata":
                fail(location, "invalid metadata. Use a shallow object with text keys.")
            elif reason == "invalid_record":
                fail(location, "invalid record. Use text keys and reduce nesting for JSON conversion.")
            elif reason == "binary_content":
                fail(location, "binary content. Use JSON-compatible values outside metadata and raw provider payloads.")
            else:
                fail(location, f"skipped ({reason})")
            continue
        batch.append(record)
        if len(batch) >= batch_size:
            emit_batch(batch)
            summary.records += len(batch)
            batch = []
    if batch:
        emit_batch(batch)
        summary.records += len(batch)
    return summary
