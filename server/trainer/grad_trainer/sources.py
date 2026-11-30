"""Row sources for import jobs: local files (JSONL / JSON array, optionally gzip) and HF datasets."""

from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path
from typing import IO, Any, Iterator

from . import benchmarks
from .records import NATIVE_FIELDS
from .errors import SourceUnavailableError
from .models import is_offline

def redact(text: str, *secrets: Any) -> str:
    """``text`` with every secret (and each ``:``-separated part of one) replaced by ``***``."""
    parts = {p for s in secrets if isinstance(s, str) and s for p in (s, *s.split(":")) if len(p) >= 4}
    for part in sorted(parts, key=len, reverse=True):
        text = text.replace(part, "***")
    return text


# A row is (location for error messages, parsed object or None, error or None).
Row = tuple[str, Any, str | None]

# Hugging Face column mappings onto record fields; the rest map onto the field of the same name.
HF_FIELD_ALIASES = {"answer": "expected_output"}
HF_MAPPABLE = (*NATIVE_FIELDS, *HF_FIELD_ALIASES)


# Hub ids, as the server's ImportSourceSchema checks them: one or two segments that start
# alphanumeric (no '.' or '..' segments).
_HF_REPO = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")
_GZIP_MAGIC = b"\x1f\x8b"
_PARQUET_MAGIC = b"PAR1"


def _sniff(path: Path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read(4)


def _open(path: Path) -> IO[bytes]:
    if _sniff(path)[:2] == _GZIP_MAGIC:
        return gzip.open(path, "rb")  # type: ignore[return-value]
    return open(path, "rb")


def _parquet_rows(path: Path) -> Iterator[Row]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SourceUnavailableError("Parquet imports need the 'pyarrow' package in the trainer image.") from exc
    try:
        table = pq.ParquetFile(path)
    except Exception as exc:
        raise SourceUnavailableError(f"{path.name} is not a valid Parquet file: {exc}") from exc
    index = 0
    for batch in table.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            yield f"row {index}", row, None
            index += 1


def file_rows(path: Path, fmt: str = "auto") -> Iterator[Row]:
    """Rows of a JSONL, JSON-array or Parquet file; gzip is detected by content, not name."""
    if not path.is_file():
        raise SourceUnavailableError(f"Import file {path} does not exist.")
    fmt = (fmt or "auto").lower()
    if fmt not in ("auto", "jsonl", "json", "parquet"):
        raise SourceUnavailableError(f"Unknown import file format '{fmt}' (auto, jsonl, json or parquet).")
    if fmt == "parquet" or (fmt == "auto" and _sniff(path) == _PARQUET_MAGIC):
        yield from _parquet_rows(path)
        return
    # Bytes, decoded per line (json.loads detects UTF-8/16/32 and a BOM): one row that isn't
    # valid UTF-8 or JSON, or nests too deep to parse, is dropped with its line number
    # instead of failing the import.
    with _open(path) as fh:
        head = fh.read(4096)
        fh.seek(0)
        if fmt == "json" or (fmt == "auto" and head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"[")):
            try:
                rows = json.load(fh)
            except (ValueError, RecursionError) as exc:
                raise SourceUnavailableError(f"{path.name} is not a valid JSON array: {exc}") from exc
            if not isinstance(rows, list):
                raise SourceUnavailableError(f"{path.name} must contain a JSON array of records.")
            for index, row in enumerate(rows):
                yield f"item {index}", row, None
            return
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                yield f"line {number}", json.loads(line), None
            except UnicodeDecodeError:
                yield f"line {number}", None, "invalid UTF-8"
            except RecursionError:
                yield f"line {number}", None, "invalid JSON (nested too deeply)"
            except ValueError as exc:
                yield f"line {number}", None, f"invalid JSON ({getattr(exc, 'msg', exc)})"


def hf_rows(source: dict[str, Any]) -> Iterator[Row]:
    repo = source.get("repo") or source.get("dataset") or source.get("path")
    if not repo:
        raise SourceUnavailableError("Hugging Face source needs 'repo' (for example 'HuggingFaceH4/ultrachat_200k').")
    repo = str(repo)
    # load_dataset() loads a local directory when one has the repo's name: only Hub ids,
    # and never one that names a path on the worker.
    if not _HF_REPO.fullmatch(repo) or ".." in repo or os.path.exists(repo):
        raise SourceUnavailableError(f"'{repo}' is not a Hugging Face dataset id (expected 'owner/name').")
    if is_offline():
        raise SourceUnavailableError(
            f"Can't load Hugging Face dataset '{repo}': offline mode is on (HF_HUB_OFFLINE/GRAD_OFFLINE). "
            "Download it elsewhere and import the JSONL file instead."
        )
    try:
        import datasets
    except ImportError as exc:
        raise SourceUnavailableError("Hugging Face imports need the 'datasets' package in the trainer image.") from exc

    split = source.get("split", "train")
    config = source.get("config") or source.get("subset") or source.get("name")
    columns: dict[str, str] = dict(source.get("columns") or {})
    columns.update({f: str(source[f]) for f in HF_MAPPABLE if isinstance(source.get(f), str) and f not in ("id",)})
    raw_meta_cols = source.get("metadata_columns")
    if isinstance(raw_meta_cols, dict):
        meta_columns: dict[str, str] = {str(k): str(v) for k, v in raw_meta_cols.items()}
    elif isinstance(raw_meta_cols, (list, tuple)):
        meta_columns = {str(c): str(c) for c in raw_meta_cols}
    else:
        meta_columns = {}
    keep_extra_metadata = bool(source.get("keep_extra_metadata", False))
    limit = source.get("limit")
    try:
        ds = datasets.load_dataset(
            str(repo), config, split=split, revision=source.get("revision"), streaming=True,
            # The workspace's token or none: never the worker's own HF login.
            token=source.get("token") or False,
        )
    except Exception as exc:
        detail = redact(str(exc), source.get("token"))
        raise SourceUnavailableError(f"Can't load Hugging Face dataset '{repo}' split '{split}': {detail}") from exc

    benchmark = source.get("benchmark")
    checked = False
    for index, row in enumerate(ds):
        if limit is not None and index >= int(limit):
            return
        if benchmark:
            yield f"row {index}", benchmarks.to_record(str(benchmark), row, index), None
            continue
        if not checked:
            expected_cols = (*columns.values(), *meta_columns.values())
            missing = sorted({c for c in expected_cols if c not in row})
            if missing:
                raise SourceUnavailableError(
                    f"Dataset '{repo}' has no column(s) {missing}; available: {sorted(row)}."
                )
            checked = True
        if columns:
            record = {HF_FIELD_ALIASES.get(field, field): row[column] for field, column in columns.items()}
        else:
            record = {k: v for k, v in row.items() if k in NATIVE_FIELDS}
        if meta_columns or keep_extra_metadata:
            existing_meta = record.get("metadata")
            meta: dict[str, Any] = dict(existing_meta) if isinstance(existing_meta, dict) else {}
            if keep_extra_metadata:
                mapped_cols = set(columns.values()) if columns else set(NATIVE_FIELDS)
                for col, val in row.items():
                    if col not in mapped_cols:
                        meta[col] = val
            for meta_key, col_name in meta_columns.items():
                meta[meta_key] = row[col_name]
            if meta:
                record["metadata"] = meta
        record.setdefault("id", f"{repo}:{split}:{index}")
        yield f"row {index}", record, None
