"""Row sources for import jobs: local files (JSONL / JSON array, optionally gzip) and HF datasets."""

from __future__ import annotations

import functools
import gzip
import json
import math
import os
import posixpath
import re
import threading
from collections.abc import Mapping
from datetime import date, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import IO, Any, Iterable, Iterator
from urllib.parse import urlparse

from . import benchmarks
from .errors import SourceUnavailableError
from .formats import detect_standard_layout, is_sharegpt_conversations, normalize_sharegpt_messages
from .models import is_offline
from .records import NATIVE_FIELDS, BinaryContentError, check_content, coerce_messages, contains_binary, contains_type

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


def _map_hf_columns(raw: dict[str, Any]) -> dict[str, Any]:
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
        check_content(inp)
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
    if "label" in raw and raw["label"] is not None and "scores" not in raw:
        check_content(raw["label"])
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
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SourceUnavailableError("Parquet imports need the 'pyarrow' package in the trainer image.") from exc
    try:
        table = pq.ParquetFile(path)
    except Exception as exc:
        raise SourceUnavailableError(f"{path.name} is not a valid Parquet file: {exc}") from exc
    index = 0
    maps = [
        field.name for field in table.schema_arrow
        if field.name in ("metadata", "scores", "metrics") and pa.types.is_map(field.type)
        and (field.name == "metadata" or pa.types.is_string(field.type.key_type) or pa.types.is_large_string(field.type.key_type))
    ]
    for batch in table.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            # An empty Arrow map and an ordinary empty list both decode as [].
            for name in maps:
                if row.get(name) is not None and (name != "metadata" or row[name] == []):
                    row[name] = dict(row[name])
            yield f"row {index}", row, None
            index += 1


def file_rows(path: Path, fmt: str = "auto") -> Iterator[Row]:
    """Rows of a JSONL, JSON-array or Parquet file; gzip is detected by content, not name."""
    rows, _ = file_reader(path, fmt)
    yield from rows


def file_reader(path: Path, fmt: str = "auto") -> tuple[Iterator[Row], bool]:
    """Return the selected decoder and whether it produces only JSON values."""
    if not path.is_file():
        raise SourceUnavailableError(f"Import file {path} does not exist.")
    fmt = (fmt or "auto").lower()
    if fmt not in ("auto", "jsonl", "json", "parquet"):
        raise SourceUnavailableError(f"Unknown import file format '{fmt}' (auto, jsonl, json or parquet).")
    if fmt == "parquet" or (fmt == "auto" and _sniff(path) == _PARQUET_MAGIC):
        return _parquet_rows(path), False
    return _json_rows(path, fmt), True


def _json_rows(path: Path, fmt: str) -> Iterator[Row]:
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


# A Hugging Face import reads only files stored in the named Hub dataset repo. The repo's
# dataset card is the tenant's: `datasets` resolves its `data_files` / `data_dir`, and takes an
# absolute URL, another fsspec protocol or a local path as it stands. Three allowlists hold the
# import inside the repo, whatever the card says:
#   1. every pattern `datasets` resolves while it builds the dataset must be relative to a base
#      inside the repo, checked before the pattern is looked up (no request, no file access).
#      The check covers the whole process while a dataset is being built, whichever thread asks;
#   2. every data file the builder ends up with must be inside the repo, and the builder must be
#      one that reads nothing but its data files;
#   3. media columns are not decoded, since decoding opens the path a row names.
_HF_BUILDERS = frozenset({"arrow", "csv", "json", "parquet", "text"})


class _HfImport:
    """The import whose dataset is being built, and the first pattern refusal it met."""

    def __init__(self, repo: str) -> None:
        self.repo = repo
        self.refusal: SourceUnavailableError | None = None


# One dataset is built at a time in a process (the lock), and while it is, `_hf_building` names
# it. Both are process-wide on purpose: a thread `datasets` starts shares neither thread-local
# state nor a ContextVar with the import that started it.
_hf_build_lock = threading.Lock()
_hf_building: _HfImport | None = None


def _inside_hf_repo(path: Any, repo: str) -> bool:
    """Whether ``path`` is ``hf://datasets/<repo>@<commit>`` or a path below it."""
    if not isinstance(path, str) or "::" in path or ".." in re.split(r"[/\\]", path):
        return False
    return re.match(rf"hf://datasets/{re.escape(repo)}@[0-9a-f]{{40,64}}(?:/|$)", path) is not None


def _outside_repo(repo: str, what: str) -> SourceUnavailableError:
    return SourceUnavailableError(
        f"Can't import Hugging Face dataset '{repo}': {what}. "
        "An import reads only csv, json, parquet, arrow or text files stored in the dataset's own Hub repository."
    )


def _check_hf_pattern(repo: str, pattern: Any, base_path: Any) -> None:
    try:
        # `datasets` joins a pattern to the base path only when urlparse() finds no scheme and
        # the path isn't absolute; anything else it hands to fsspec as it stands. So 'word:rest'
        # can't be let through as a file name: `datasets` would look it up on the worker's disk.
        relative = (
            isinstance(pattern, str)
            and bool(pattern)
            and "://" not in pattern
            and urlparse(pattern).scheme == ""
            and not os.path.isabs(pattern)
            and not pattern.startswith(("/", "\\", "~"))
        )
    except ValueError:
        relative = False
    if not _inside_hf_repo(base_path, repo):
        raise _outside_repo(repo, "it would be read from a directory outside the repository")
    if not relative or not _inside_hf_repo(posixpath.join(base_path, pattern), repo):
        raise _outside_repo(repo, "its dataset card points at data outside the repository")


def _scope_hf_data_files(datasets: Any) -> None:
    """Wraps ``datasets.data_files.resolve_pattern``, the one place a data file pattern is looked up.

    While ``_open_hf_stream`` builds a dataset the wrapper checks every call in the process against
    that import's repo, from any thread; at other times it passes calls through unchanged.
    """
    module = getattr(datasets, "data_files", None)
    resolve = getattr(module, "resolve_pattern", None)
    if not callable(resolve):
        raise SourceUnavailableError(
            "Hugging Face imports don't support the installed 'datasets' version (no data_files.resolve_pattern)."
        )
    if getattr(resolve, "_grad_scoped", False):
        return

    @functools.wraps(resolve)
    def scoped(pattern: Any, base_path: Any = None, *args: Any, **kwargs: Any) -> Any:
        building = _hf_building
        if building is not None:
            try:
                _check_hf_pattern(building.repo, pattern, base_path)
            except SourceUnavailableError as refusal:
                # Kept for _open_hf_stream: `datasets` may swallow it, or it is another thread's.
                if building.refusal is None:
                    building.refusal = refusal
                raise
        return resolve(pattern, base_path, *args, **kwargs)

    scoped._grad_scoped = True  # type: ignore[attr-defined]
    module.resolve_pattern = scoped


def _check_hf_builder(builder: Any, repo: str) -> None:
    name = getattr(builder, "name", None)
    if name == "cache":
        # `datasets` falls back to a copy in the worker's cache when the Hub lookup fails.
        raise SourceUnavailableError(
            f"Can't load Hugging Face dataset '{repo}': it couldn't be read from the Hugging Face Hub "
            "(the Hub was unreachable or the dataset wasn't found), and a cached copy is not used."
        )
    if name not in _HF_BUILDERS:
        raise _outside_repo(repo, f"its files need the '{name}' loader")
    files = getattr(getattr(builder, "config", None), "data_files", None)
    if not isinstance(files, dict) or not files or not all(files.values()):
        raise _outside_repo(repo, "no data files were found in the repository")
    if not _inside_hf_repo(getattr(builder, "base_path", None), repo):
        raise _outside_repo(repo, "it would be read from outside the repository")
    for split_files in files.values():
        for data_file in split_files:
            if not _inside_hf_repo(data_file, repo):
                raise _outside_repo(repo, "it would read a file outside the repository")


def _without_media_decoding(datasets: Any, ds: Any) -> Any:
    """``ds`` with image, audio and other media columns left as stored (bytes and path).

    Decoding one opens the path the row gives, which a data file can set to any URL or local file.
    Json columns still decode: that only parses the stored string.
    """
    features = getattr(ds, "features", None)
    if not features:
        return ds  # untyped rows are never decoded
    try:
        from datasets.features.features import _visit
    except ImportError:
        return ds.decode(False)
    json_type = getattr(datasets, "Json", ())
    features = features.copy()
    changed: list[Any] = []

    def leave_stored(feature: Any) -> None:
        if getattr(feature, "decode", False) and not isinstance(feature, json_type):
            feature.decode = False
            changed.append(feature)

    _visit(features, leave_stored)
    return ds.cast(features) if changed else ds


def _open_hf_stream(datasets: Any, repo: str, config: Any, *, split: Any, revision: Any, token: Any) -> Any:
    """``datasets.load_dataset(..., streaming=True)``, held to the files of ``repo`` on the Hub."""
    global _hf_building
    _scope_hf_data_files(datasets)
    with _hf_build_lock:
        building = _hf_building = _HfImport(repo)
        try:
            try:
                builder = datasets.load_dataset_builder(repo, config, revision=revision, token=token)
            finally:
                if building.refusal is not None:
                    raise building.refusal
            _check_hf_builder(builder, repo)
            ds = builder.as_streaming_dataset(split=split)
            if building.refusal is not None:
                raise building.refusal
        finally:
            _hf_building = None
    return _without_media_decoding(datasets, ds)


BINARY_MODEL_LABEL_ERROR = "binary model label. Store the model label as text or omit it."


def model_label_error(metadata: Any) -> str | None:
    # A size marker in a router identity would merge unrelated labels.
    if isinstance(metadata, dict) and contains_binary(metadata.get("model")):
        return BINARY_MODEL_LABEL_ERROR
    return None


def metadata_fields(value: Any) -> Any:
    # Arrow returns maps as lists of key/value tuples. Never stringify a binary key.
    if isinstance(value, list) and value and all(isinstance(pair, tuple) and len(pair) == 2 for pair in value):
        if any(contains_binary(key) for key, _ in value):
            raise ValueError("invalid metadata map")
        if all(isinstance(key, str) for key, _ in value):
            return dict(value)
    return value


class _BenchmarkRow(Mapping[str, Any]):
    """Check only the columns read by the selected benchmark before it formats them."""

    def __init__(self, row: dict[str, Any]) -> None:
        self._row = row

    def __contains__(self, key: object) -> bool:
        return key in self._row

    def __len__(self) -> int:
        return len(self._row)

    def __iter__(self) -> Iterator[str]:
        return iter(self._row)

    def __getitem__(self, key: str) -> Any:
        value = self._row[key]
        check_content(value)
        return value

    def copy(self) -> dict[str, Any]:
        return dict(self)


_ARROW_SCALARS = (date, time, timedelta, Decimal)


def needs_conversion(value: Any) -> bool:
    return contains_type(value, (bytes, bytearray, memoryview, *_ARROW_SCALARS))


def json_safe(value: Any) -> Any:
    """Undecoded media keeps its raw bytes, which a JSON record can't hold: note their size instead."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{value.nbytes if isinstance(value, memoryview) else len(value)} bytes omitted>"
    if isinstance(value, _ARROW_SCALARS):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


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
        ds = _open_hf_stream(
            datasets, repo, config, split=split, revision=source.get("revision"),
            # The workspace's token or none: never the worker's own HF login.
            token=source.get("token") or False,
        )
    except SourceUnavailableError:
        raise
    except Exception as exc:
        detail = redact(str(exc), source.get("token"))
        raise SourceUnavailableError(f"Can't load Hugging Face dataset '{repo}' split '{split}': {detail}") from exc

    benchmark = source.get("benchmark")
    benchmark_failed = False
    checked = False
    for index, row in enumerate(ds):
        if limit is not None and index >= int(limit):
            break
        if benchmark:
            try:
                record = benchmarks.to_record(str(benchmark), _BenchmarkRow(row), index)
            except BinaryContentError:
                benchmark_failed = True
                yield f"row {index}", None, "binary content in benchmark input"
                continue
            except benchmarks.InvalidBenchmarkRow as exc:
                benchmark_failed = True
                yield f"row {index}", None, str(exc)
                continue
            checked = True
            yield f"row {index}", record, None
            continue
        if not checked:
            expected_cols = (*columns.values(), *meta_columns.values())
            for col in expected_cols:
                _get_nested(row, col, repo=repo)
            checked = True
        if columns:
            raw = {field: _get_nested(row, col, repo=repo) for field, col in columns.items()}
            try:
                check_content(raw.get("negatives"))
                check_content(raw.get("system"))
                record = _map_hf_columns(raw)
            except BinaryContentError:
                yield f"row {index}", None, "binary content in mapped Hugging Face columns"
                continue
            mapped_roots = {c.split(".", 1)[0] for c in columns.values()}
        else:
            try:
                detected = detect_standard_layout(row)
            except BinaryContentError:
                yield f"row {index}", None, "binary content in Hugging Face input"
                continue
            if detected is not None:
                record, consumed = detected
                for k in _AUX_HF_FIELDS:
                    if k not in record and k not in consumed and row.get(k) is not None:
                        record[k] = row[k]
                mapped_roots = consumed | (set(record) & set(row))
            else:
                record = {k: v for k, v in row.items() if k in NATIVE_FIELDS}
                mapped_roots = set(NATIVE_FIELDS)
        try:
            metadata = metadata_fields(record.get("metadata"))
        except ValueError:
            yield f"row {index}", None, f"Hugging Face dataset '{repo}' split '{split}': binary metadata map keys"
            continue
        if meta_columns or keep_extra_metadata:
            metadata = dict(metadata) if isinstance(metadata, dict) else {}
            if keep_extra_metadata:
                for col, val in row.items():
                    if col not in mapped_roots:
                        metadata[col] = val
            for meta_key, col_name in meta_columns.items():
                metadata[meta_key] = _get_nested(row, col_name, repo=repo)

        if error := model_label_error(metadata):
            yield f"row {index}", None, f"Hugging Face dataset '{repo}' split '{split}': {error}"
            continue

        if isinstance(metadata, dict) and metadata:
            try:
                record["metadata"] = json_safe(metadata) if needs_conversion(metadata) else metadata
            except RecursionError:
                kind = "binary metadata" if contains_binary(metadata) else "metadata"
                yield f"row {index}", None, f"Hugging Face dataset '{repo}' split '{split}': {kind} nested too deeply"
                continue

        record.setdefault("id", f"{repo}:{split}:{index}")
        yield f"row {index}", record, None

    if benchmark_failed and not checked:
        raise SourceUnavailableError(
            f"No rows matched benchmark '{benchmark}' in '{repo}' split '{split}'. "
            "Check the expected columns and values. The pinned revision may have changed upstream."
        )
