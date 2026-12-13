"""Read a completed Langfuse export using a caller-supplied staged-object reader."""

from __future__ import annotations

import gzip
import itertools
import json
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator

import pyarrow as pa

from ..errors import InvalidManifestError, SourceUnavailableError
from ..records import BinaryContentError, check_content, contains_binary, score_value
from ..sources import Row, file_rows, json_safe
from .base import REVISION_FIELDS, Page, Raw, SourceSpec, identifier, iso, parse_time
from .langfuse import FILE_ALIASES, LangfuseProvider, _field, _score_target, _score_type, _score_value
from .raw import FIELDS_LIMITED, OmittedBytes, ProviderObject, content_hash

MAX_PAGE_BYTES = 8 * 1024 * 1024
Position = tuple[int, int]  # file index, rows consumed
RowStream = Iterator[tuple[Position, Raw]]


@dataclass(frozen=True)
class ManifestFile:
    key: str
    table: str
    format: str
    row_count: int | None
    size: int


class LangfuseManifestProvider(LangfuseProvider):
    cursor_watermark = True
    rescan_window = None

    def __init__(
        self, spec: SourceSpec, key: str, manifest: Raw, open_file: Callable[[str], Path],
        *, check_stop: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(spec)
        folder, separator, leaf = key.rpartition("/manifests/")
        window = manifest.get("window")
        if not (separator and folder and leaf.endswith(".json") and "/" not in leaf and isinstance(window, dict)):
            raise InvalidManifestError("Expected a completed Langfuse export manifest and its object key")
        start, end = parse_time(window.get("minTimestamp")), parse_time(window.get("maxTimestamp"))
        if start is None or end is None or start > end:
            raise InvalidManifestError("Langfuse export manifest has an invalid time window")
        self.key = key
        self.digest = content_hash(manifest)
        self.window = (iso(start), iso(end))
        self.project_id = folder.rsplit("/", 1)[-1]
        if manifest.get("version") != 1 or manifest.get("projectId") != self.project_id:
            raise InvalidManifestError("Langfuse manifest version or project does not match the export key")
        if spec.project and spec.project != self.project_id:
            raise InvalidManifestError("Langfuse manifest project does not match the configured source project")
        prefix = folder + "/"
        entries = manifest.get("files")
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            raise InvalidManifestError("Langfuse manifest is missing its files list")
        self.files = [_manifest_file(prefix, entry) for entry in entries]
        if not any(f.table == "observations_v2" for f in self.files):
            raise InvalidManifestError("The Langfuse manifest does not include enriched observations")
        if len({f.key for f in self.files}) != len(self.files):
            raise InvalidManifestError("Langfuse manifest names a file more than once")
        self.open_file = open_file
        self.check_stop = check_stop
        self._streams: dict[str, tuple[Position, RowStream]] = {}

    def fetch_traces(self, since: str | None, cursor: str | None) -> Page:
        return self._page("observations_v2", since, cursor)

    def fetch_scores(self, since: str | None, cursor: str | None) -> Page:
        return self._page("scores", since, cursor)

    def object_project(self, raw: Raw) -> str:
        return str(raw.get("project_id") or self.project_id)

    @property
    def langfuse_project(self) -> str:  # the export key's
        return self.project_id

    # Export rows carry fewer fields than the API's: they add to a stored revision.
    def trace_object(self, raw: Raw) -> ProviderObject | None:
        obj = super().trace_object(raw)
        return replace(obj, omissions=(FIELDS_LIMITED,)) if obj is not None else None

    def score_object(self, raw: Raw) -> ProviderObject | None:
        obj = super().score_object(raw)
        return replace(obj, omissions=(FIELDS_LIMITED,)) if obj is not None else None

    def _page(self, table: str, since: str | None, cursor: str | None) -> Page:
        checkpoint = self._decode(since)
        if checkpoint and checkpoint["key"] == self.key:
            if checkpoint["digest"] != self.digest:
                raise InvalidManifestError("A completed Langfuse export manifest changed at the same key")
            return Page([], resume=since)

        prior = self._decode(cursor)
        if cursor and (prior is None or prior["key"] != self.key or prior["digest"] != self.digest):
            raise InvalidManifestError("Langfuse manifest cursor does not match this export")
        # The file and the rows read in it; a cursor of the earlier table-wide form restarts.
        position = (prior["file"], prior["row"]) if prior and "file" in prior else (0, 0)
        # A generator that raises is exhausted. Cache it again only after a
        # successful page, or a retry could mistake the failure for EOF.
        cached = self._streams.pop(table, None)
        feed = cached[1] if cached and cached[0] == position else self._rows(table, position)
        items = []
        size = 0
        for position, item in itertools.islice(feed, self.page_size):
            items.append(item)
            size += len(json.dumps(item, ensure_ascii=False).encode())
            if size >= MAX_PAGE_BYTES:
                break
        else:
            if len(items) < self.page_size:
                resume = since if checkpoint and checkpoint.get("until", "") > self.window[1] else self._encode((0, 0))
                return Page(items, resume=resume)

        self._streams[table] = (position, feed)
        return Page(items, self._encode(position))

    def _rows(self, table: str, start: Position) -> RowStream:
        """The table's rows from ``start`` (file index, rows read in it), each with the
        position after it. A file's last row points past the file only once its end was
        read, so files before ``start`` are complete and not opened again."""
        first, skip = start
        for index, entry in enumerate(self.files):
            if entry.table != table or index < first:
                continue
            if entry.size == 0 and entry.row_count == 0 and entry.format == "jsonl":
                continue
            if self.check_stop is not None:
                self.check_stop()
            path = self.open_file(entry.key)
            if path.stat().st_size != entry.size:
                raise InvalidManifestError(f"Langfuse {table} export size differs from the completed manifest")
            count = 0
            held: Raw | None = None
            for at, row, error in _decoded(path, entry.format, table):
                if self.check_stop is not None:
                    self.check_stop()
                if error or not isinstance(row, dict):
                    raise InvalidManifestError(f"Invalid Langfuse {table} export object at {at}")
                if row.get("project_id", self.project_id) != self.project_id:
                    raise InvalidManifestError("Langfuse export contains a row from a different project")
                count += 1
                if index == first and count <= skip:
                    continue
                if held is not None:
                    yield (index, count - 1), held
                held = _parquet_object(row, table, at, index) if entry.format == "parquet" else row
            if entry.row_count is not None and count != entry.row_count:
                raise InvalidManifestError(f"Langfuse {table} export row count differs from the completed manifest")
            if held is not None:
                yield (index + 1, 0), held

    def _encode(self, position: Position) -> str:
        file, row = position
        return json.dumps(
            {"key": self.key, "digest": self.digest, "file": file, "row": row, "until": self.window[1]}, separators=(",", ":")
        )

    @staticmethod
    def _decode(cursor: str | None) -> Raw | None:
        if not cursor:
            return None
        try:
            value = json.loads(cursor)
        except ValueError:
            return None
        if not (isinstance(value, dict) and isinstance(value.get("key"), str) and isinstance(value.get("digest"), str)):
            return None
        if all(type(value.get(name)) is int and value[name] >= 0 for name in ("file", "row")):
            return value
        if type(value.get("offset")) is int and value["offset"] >= 0:
            return {k: v for k, v in value.items() if k not in ("file", "row")}  # the earlier form
        return None


# Retain unused export columns in the raw payload with binary size markers.
def _selected_fields(row: Raw, table: str) -> Iterator[object]:
    yield row.get("id") or row.get("uuid") or row.get("score_id")
    yield row.get("project_id")
    # Match Provider.object_revision, stopping at the first valid time.
    for key in REVISION_FIELDS:
        value = row.get(key)
        yield value
        if parse_time(value) is not None:
            break
    if table == "scores":
        # Manifest scores use the file cursor. Only revision lookup can
        # select their timestamp. The mapper checks observation root times.
        yield _field(row, "dataType")
    else:
        trace_id = _field(row, "traceId")
        yield trace_id
        if trace_id:  # _is_root accepts a fallback trace without consulting either flag.
            yield _field(row, "isRootObservation")
            if _field(row, "isRootObservation") is None:
                yield _field(row, "parentObservationId")
        yield row.get("type")


def _score_aggregate(value: object) -> object:
    # Preserve Arrow map keys before JSON staging turns tuple pairs into
    # ordinary lists. The trace mapper selects and validates the root's avg.
    if isinstance(value, list) and value and all(
        isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str) for pair in value
    ):
        return dict(value)
    return value


def _parquet_object(row: Raw, table: str, at: str, file_index: int = 0) -> Raw:
    if table == "observations_v2" and isinstance(scores := row.get("scores"), dict):
        row = {**row, "scores": {key: _score_aggregate(value) for key, value in scores.items()}}
    if contains_binary(row):
        # A later merge folds aliases onto canonical fields. Discard shadowed
        # binary aliases before they can replace the selected value with a marker.
        row = {**row}
        for field, alias in FILE_ALIASES.items():
            if field in row and contains_binary(row.get(alias)):
                del row[alias]
        # Unsupported subjects never enter the spool. Check the actual
        # identity before a size marker could turn bytes into a valid ID.
        skipped_score = False
        if table == "scores":
            subject = row.get("subject")
            target = _score_target(row)
            if contains_binary(target) or (isinstance(subject, dict) and contains_binary(subject.get("kind"))):
                raise InvalidManifestError(f"Binary content in Langfuse {table} export at {at}")
            skipped_score = identifier(target) is None
        if not skipped_score and any(contains_binary(value) for value in _selected_fields(row, table)):
            raise InvalidManifestError(f"Binary content in Langfuse {table} export at {at}")
        try:
            # Use the same selection as the mapper before replacing raw bytes
            # with size markers. An unused comment or alternate value is safe.
            def omitted(text: str) -> OmittedBytes:
                marker = OmittedBytes(text)
                marker.position = (file_index, int(at.removeprefix("row ")))
                return marker

            safe = json_safe(row, marker=omitted)
            if table == "scores" and not skipped_score:
                kind = _score_type(row)
                if kind == "CORRECTION":
                    check_content(_score_value(row))
                elif kind in ("NUMERIC", "BOOLEAN") and safe.get("name"):
                    check_content(_score_value(row))
                    if score_value(_score_value(row)) is not None:
                        check_content(row["name"])
        except BinaryContentError:
            raise InvalidManifestError(f"Binary content in Langfuse {table} export at {at}") from None
        except RecursionError:
            raise InvalidManifestError(f"Unsupported Langfuse {table} metadata at {at}") from None
        if contains_binary(safe):
            raise InvalidManifestError(f"Unsupported Langfuse {table} metadata at {at}")
        return safe
    # Arrow exports can contain timestamps and fixed-precision decimals.
    return json.loads(json.dumps(json_safe(row), default=str))


def _decoded(path: Path, fmt: str, table: str) -> Iterator[Row]:
    """``file_rows``, with a corrupt file (of its declared size) as an invalid manifest."""
    try:
        yield from file_rows(path, fmt)
    except (gzip.BadGzipFile, EOFError, zlib.error, pa.ArrowException) as error:
        raise InvalidManifestError(f"A Langfuse {table} export file is corrupt: {type(error).__name__}") from error
    except SourceUnavailableError as error:  # a Parquet footer that can't be read, say
        raise InvalidManifestError(str(error)) from error


def _manifest_file(prefix: str, entry: Raw) -> ManifestFile:
    key, table = entry.get("key"), entry.get("table")
    if not isinstance(key, str) or not key.startswith(prefix) or {"..", ""} & set(key.split("/")):
        raise InvalidManifestError("Langfuse manifest file key is outside its project prefix")
    if not isinstance(table, str) or not table:
        raise InvalidManifestError("Langfuse manifest file is missing its table")

    fmt = str(entry.get("format") or "").lower()
    if table in ("scores", "observations_v2") and fmt not in ("jsonl-raw", "jsonl-gzip", "parquet"):
        raise InvalidManifestError("Configure Langfuse to export manifest files as JSONL or Parquet")
    count = entry.get("rowCount")
    if count is not None and (type(count) is not int or count < 0):
        raise InvalidManifestError("Langfuse manifest file has an invalid row count")
    size = entry.get("sizeBytes")
    if type(size) is not int or size < 0:
        raise InvalidManifestError("Langfuse manifest file has an invalid byte size")
    return ManifestFile(key, table, fmt.split("-", 1)[0], count, size)
