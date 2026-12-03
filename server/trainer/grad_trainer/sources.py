"""Row sources for import jobs: local files (JSONL / JSON array, optionally gzip) and HF datasets."""

from __future__ import annotations

import gzip
import json
import math
import os
import re
from pathlib import Path
from typing import IO, Any, Iterable, Iterator

from . import benchmarks
from .errors import SourceUnavailableError
from .formats import detect_standard_layout, is_sharegpt_conversations, normalize_sharegpt_messages
from .models import is_offline
from .records import NATIVE_FIELDS, coerce_messages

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
HF_EXTRA_FIELDS = ("system", "label")
HF_MAPPABLE = (*NATIVE_FIELDS, *HF_FIELD_ALIASES, *HF_EXTRA_FIELDS)

_COL_PATH_RE = re.compile(r"^[^\x00-\x1f\x7f.]+(?:\.[^\x00-\x1f\x7f.]+)*$")

_LABEL_BOOLS: dict[str, float] = {"true": 1.0, "false": 0.0}

_AUX_HF_FIELDS = (
    "id",
    "session_id",
    "group_id",
    "tools",
    "negatives",
    "scores",
    "metrics",
    "metadata",
    "expected_output",
    "role",
    "source",
    "timestamp",
)


def _validate_column_path(col: str) -> str:
    if (
        not isinstance(col, str)
        or not col
        or len(col) > 128
        or not _COL_PATH_RE.fullmatch(col)
        or any(not seg.strip() for seg in col.split("."))
    ):
        raise SourceUnavailableError(
            f"Invalid Hugging Face column path {col!r}: expected non-empty dot-separated segments with no '..' or control characters."
        )
    return col


def _get_nested(row: Any, col: str, *, repo: str = "") -> Any:
    """Resolve a top-level or dotted nested column path (e.g. ``data.question``) from ``row``."""
    if isinstance(row, dict) and col in row:
        return row[col]
    parts = col.split(".")
    cur: Any = row
    traversed: list[str] = []
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            where = ".".join(traversed)
            avail = sorted(cur) if isinstance(cur, dict) else type(cur).__name__
            prefix = f"Dataset '{repo}' " if repo else ""
            if where:
                raise SourceUnavailableError(
                    f"{prefix}has no column '{col}' (missing segment '{part}' under '{where}'; available: {avail})."
                )
            raise SourceUnavailableError(f"{prefix}has no column '{col}'; available: {avail}.")
        cur = cur[part]
        traversed.append(part)
    return cur


def _coerce_label(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _LABEL_BOOLS:
            return _LABEL_BOOLS[low]
        try:
            f = float(low)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _map_hf_columns(row: dict[str, Any], columns: dict[str, str], *, repo: str) -> dict[str, Any]:
    raw = {field: _get_nested(row, col, repo=repo) for field, col in columns.items()}
    record: dict[str, Any] = {}
    for field in (
        "id",
        "session_id",
        "group_id",
        "messages",
        "prompt",
        "completion",
        "chosen",
        "rejected",
        "query",
        "positive",
        "tools",
        "scores",
    ):
        if field in raw and raw[field] is not None:
            record[field] = raw[field]
    if "expected_output" in raw and raw["expected_output"] is not None:
        record["expected_output"] = raw["expected_output"]
    elif "answer" in raw and raw["answer"] is not None:
        record["expected_output"] = raw["answer"]
    if "negatives" in raw and raw["negatives"] is not None:
        negs = raw["negatives"]
        record["negatives"] = [negs] if isinstance(negs, str) else [str(x) for x in negs] if isinstance(negs, list) else negs
    if "input" in raw and raw["input"] is not None:
        inp = raw["input"]
        if "prompt" in record and isinstance(record["prompt"], str):
            if isinstance(inp, str) and inp.strip():
                record["prompt"] = f"{record['prompt']}\n\n{inp}"
        elif isinstance(inp, dict) and "messages" in inp:
            record["input"] = inp
        else:
            record["prompt"] = inp
    if "output" in raw and raw["output"] is not None and "completion" not in record:
        out = raw["output"]
        if isinstance(out, dict) and "turns" in out:
            record["output"] = out
        else:
            record["completion"] = out
    sys_val = raw.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        if "messages" in record:
            raw_msgs = record["messages"]
            msgs = (
                normalize_sharegpt_messages(raw_msgs)
                if is_sharegpt_conversations(raw_msgs)
                else coerce_messages(raw_msgs)
            )
            if not msgs or msgs[0].get("role") != "system":
                msgs = [{"role": "system", "content": sys_val}, *msgs]
            record["messages"] = msgs
        elif "chosen" in record or "rejected" in record:
            prompt_msgs = coerce_messages(record.get("prompt"), default_role="user") if "prompt" in record else []
            if not prompt_msgs or prompt_msgs[0].get("role") != "system":
                prompt_msgs = [{"role": "system", "content": sys_val}, *prompt_msgs]
            record["prompt"] = prompt_msgs
        elif "prompt" in record or "completion" in record:
            msgs = [{"role": "system", "content": sys_val}]
            if "prompt" in record:
                msgs.extend(coerce_messages(record.pop("prompt"), default_role="user"))
            if "completion" in record:
                msgs.extend(coerce_messages(record.pop("completion"), default_role="assistant"))
            record["messages"] = msgs
    if "label" in raw and raw["label"] is not None and "scores" not in columns:
        num = _coerce_label(raw["label"])
        if num is not None:
            record["scores"] = {"label": num}
    return record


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
        yield from jsonl_rows(fh)


def jsonl_rows(lines: Iterable[bytes], start: int = 1) -> Iterator[Row]:
    """Rows of JSONL lines numbered from ``start``; a bad line is an error row, never fatal."""
    for number, line in enumerate(lines, start=start):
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
    columns: dict[str, str] = {str(k): _validate_column_path(str(v)) for k, v in (source.get("columns") or {}).items()}
    for f in HF_MAPPABLE:
        if isinstance(source.get(f), str) and f not in ("id",):
            columns[f] = _validate_column_path(str(source[f]))
    if "answer" in columns and "expected_output" in columns and columns["answer"] != columns["expected_output"]:
        raise SourceUnavailableError("Specify either 'answer' or 'expected_output' in columns, not two different columns.")
    raw_meta_cols = source.get("metadata_columns")
    if isinstance(raw_meta_cols, dict):
        meta_columns: dict[str, str] = {str(k): _validate_column_path(str(v)) for k, v in raw_meta_cols.items()}
    elif isinstance(raw_meta_cols, (list, tuple)):
        meta_columns = {str(c): _validate_column_path(str(c)) for c in raw_meta_cols}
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
            for col in expected_cols:
                _get_nested(row, col, repo=repo)
            checked = True
        if columns:
            record = _map_hf_columns(row, columns, repo=repo)
            mapped_roots = {c.split(".", 1)[0] for c in columns.values()}
        else:
            detected = detect_standard_layout(row)
            if detected is not None:
                record, consumed = detected
                for k in _AUX_HF_FIELDS:
                    if k not in record and k not in consumed and row.get(k) is not None:
                        record[k] = row[k]
                mapped_roots = consumed | (set(record) & set(row))
            else:
                record = {k: v for k, v in row.items() if k in NATIVE_FIELDS}
                mapped_roots = set(NATIVE_FIELDS)
        if meta_columns or keep_extra_metadata:
            existing_meta = record.get("metadata")
            meta: dict[str, Any] = dict(existing_meta) if isinstance(existing_meta, dict) else {}
            if keep_extra_metadata:
                for col, val in row.items():
                    if col not in mapped_roots:
                        meta[col] = val
            for meta_key, col_name in meta_columns.items():
                meta[meta_key] = _get_nested(row, col_name, repo=repo)
            if meta:
                record["metadata"] = meta
        record.setdefault("id", f"{repo}:{split}:{index}")
        yield f"row {index}", record, None
