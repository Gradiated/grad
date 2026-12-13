"""The dataset parts an import writes: Parquet segments the worker uploads straight to storage.

An import buffers its records into parts of up to ``PART_RECORDS`` records or ``PART_BYTES``
of JSON (``GRAD_IMPORT_PART_RECORDS`` / ``GRAD_IMPORT_PART_BYTES``) and hands each full part
to ``upload`` as a ``grad.dataset/2`` segment (``segments.py``): the worker PUTs it to a
presigned URL (content-addressed key, checksum) and registers it with ``/parts``, keyed by
(job, attempt, seq). grad-server checks the object and never reads the records, so it stays
off the data path. A small import is one small part. A reset marker (a full source resync)
drops the part's earlier rows and marks the part ``resets``: readers start the version there.

Before a record is written its boolean scores become 1.0 / 0.0, it is checked against the API's
``DatasetRecord`` schema (``record.schema.json``, generated from ``spec/openapi.yaml``), and a
record without an id gets a deterministic one, so a retried attempt writes the same bytes.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from datetime import datetime, timedelta, timezone

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from . import schema_check, segments
from .records import is_reset

PART_RECORDS = int(os.environ.get("GRAD_IMPORT_PART_RECORDS") or 1_000_000)
PART_BYTES = int(os.environ.get("GRAD_IMPORT_PART_BYTES") or 128 * 1024 * 1024)
MAX_REASONS = 100
SCHEMA = Path(__file__).resolve().parent / "record.schema.json"


@functools.cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(SCHEMA.read_text()))


@functools.cache
def _fast_check() -> Callable[[Any], bool]:
    """The compiled check (schema_check); jsonschema's own if the schema outgrows it."""
    try:
        return schema_check.compile_schema(json.loads(SCHEMA.read_text()))
    except schema_check.UnsupportedSchema:
        return _validator().is_valid


def numeric_scores(record: Any) -> Any:
    """``record`` with boolean scores as 1.0 / 0.0, as the API stores them (``DatasetRecord.scores``)."""
    scores = record.get("scores") if isinstance(record, dict) else None
    if isinstance(scores, dict) and any(isinstance(v, bool) for v in scores.values()):
        return {**record, "scores": {k: float(v) if isinstance(v, bool) else v for k, v in scores.items()}}
    return record


def record_error(record: Any) -> str | None:
    """Why ``record`` is not a valid DatasetRecord, or ``None``."""
    if _fast_check()(record):
        return None
    validator = _validator()
    if validator.is_valid(record):
        return None
    error = best_match(validator.iter_errors(record))
    where = "/".join(str(p) for p in error.absolute_path) if error else ""
    return f"{where or 'record'}: {error.message if error else 'invalid'}"[:300]


@dataclass
class Part:
    seq: int
    path: Path
    sha256: str  # content hash: sha256 of the records as JSONL, in arrival order
    upload_sha256: str  # of the Parquet file: the upload id and its checksum
    size: int
    records: int  # rows: records plus score updates
    count: int  # distinct ids with content (what the dataset gains)
    resets: bool
    score_updates: int
    scores: list[str]
    min_ts: str | None = None
    max_ts: str | None = None


def _iso(micros: int | None) -> str | None:
    if micros is None:
        return None
    try:
        stamp = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=micros)
    except OverflowError:  # A UTC offset can move the date outside years 1..9999.
        return None
    return stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class PartWriter:
    workdir: Path
    upload: Callable[[Part], None]
    #: Names deterministic ids: ``rec_<sha256(f"{id_prefix}:{seq}:{index}")[:16]>``.
    id_prefix: str
    max_records: int = field(default_factory=lambda: PART_RECORDS)
    max_bytes: int = field(default_factory=lambda: PART_BYTES)
    dropped: int = 0
    reasons: list[str] = field(default_factory=list)
    seq: int = 0
    # Rows, not records: the payload is already JSON text (about the record's size).
    _rows: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _sha: Any = field(default_factory=hashlib.sha256, repr=False)
    _bytes: int = 0
    _resets: bool = False

    def write(self, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            self._add(record)

    def close(self) -> None:
        """Uploads the last, partial part (nothing if it holds no records and no reset)."""
        self._flush()

    def _add(self, record: dict[str, Any]) -> None:
        if is_reset(record):
            # Everything before a full resync drops out: this part restarts the dataset.
            self._rows, self._sha, self._bytes, self._resets = [], hashlib.sha256(), 0, True
            return
        record = numeric_scores(record)
        error = record_error(record)
        if error is not None:
            self.dropped += 1
            if len(self.reasons) < MAX_REASONS:
                self.reasons.append(f"invalid record: {error}")
            return
        if not record.get("id"):
            digest = hashlib.sha256(f"{self.id_prefix}:{self.seq}:{len(self._rows)}".encode()).hexdigest()
            record = {**record, "id": f"rec_{digest[:16]}"}
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        except (ValueError, TypeError, RecursionError) as exc:
            self.dropped += 1
            if len(self.reasons) < MAX_REASONS:
                if isinstance(exc, RecursionError):
                    reason = "nested too deeply for JSON"
                elif isinstance(exc, ValueError) and str(exc).startswith("Out of range float values"):
                    reason = "a number is NaN or infinite"
                elif isinstance(exc, TypeError) and (match := re.fullmatch(
                    r"Object of type (\w{1,64}) is not JSON serializable", str(exc)
                )):
                    # Only surface the encoder's type name, never a record value.
                    reason = f"{match[1]} is not JSON serializable"
                else:
                    reason = "not JSON serializable"
                self.reasons.append(f"invalid record: {reason}")
            return
        self._sha.update(line.encode())
        self._bytes += len(line)
        self._rows.append(segments.record_to_row(record, len(self._rows)))
        if len(self._rows) >= self.max_records or self._bytes >= self.max_bytes:
            self._flush()

    def _flush(self) -> None:
        if not self._rows and not self._resets:
            return
        path = self.workdir / f"part-{self.seq}.parquet"
        info = segments.encode_rows(self._rows, path)
        upload_sha = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                upload_sha.update(chunk)
        part = Part(
            seq=self.seq,
            path=path,
            sha256=self._sha.hexdigest(),
            upload_sha256=upload_sha.hexdigest(),
            size=path.stat().st_size,
            records=info.rows,
            count=info.count,
            resets=self._resets,
            score_updates=info.updates,
            scores=info.scores,
            min_ts=_iso(info.min_ts),
            max_ts=_iso(info.max_ts),
        )
        self._rows, self._sha, self._bytes, self._resets = [], hashlib.sha256(), 0, False
        try:
            self.upload(part)
        finally:
            path.unlink(missing_ok=True)
        self.seq += 1
