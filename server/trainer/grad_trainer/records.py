"""The grad dataset record: its fields, value coercion shared by every parser, and the merge
that applies score updates.

Records are immutable dataset parts (Parquet segments, ``segments.py``). A source sync appends
trace records and *score-update* records (``metadata.score_update = true``: an ``id``,
``scores`` and/or ``expected_output``, no content). A version reads merged, one record per id
(docs/DATASET_STORAGE.md): later content replaces earlier content, later scores win per name,
and an update for a trace that never arrives is dropped. ``MergedDataset`` is a job's version
merged on disk; ``merge_records`` is the same rule over records in memory.

A source with score filters (``has_feedback``, ``min_score``) can't judge a trace when it syncs
it, because feedback arrives later. It writes the rule on the record (``metadata.score_filter``)
and the merge keeps the record only once its merged scores pass (``passes_score_filter``).
"""

from __future__ import annotations

import bisect
import json
import math
import shutil
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from itertools import accumulate
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, overload

import pyarrow as pa
import pyarrow.parquet as pq

from . import dataset_sql, segments

MAX_DEPTH = 8
SCORE_UPDATE = "score_update"
DATASET_RESET = "dataset_reset"
SCORE_FILTER = "score_filter"
# A full source sync starts with this record: everything before it is dropped on read.
RESET_RECORD: dict[str, Any] = {"id": "grad:reset", "metadata": {DATASET_RESET: True}}

# DatasetRecord fields kept verbatim from native rows (server/api/src/contracts/datasets.ts).
NATIVE_FIELDS = (
    "id", "session_id", "group_id", "messages", "tools", "prompt", "completion", "chosen",
    "rejected", "query", "positive", "negatives", "state", "questions", "expected_output",
    "scores", "metrics", "metadata", "schema", "role", "input", "output", "source", "timestamp",
)  # fmt: skip
CONTENT_FIELDS = (
    "messages", "prompt", "completion", "chosen", "rejected", "query", "positive", "state",
    "questions", "expected_output", "input",
)  # fmt: skip


def contains_type(value: Any, types: tuple[type, ...]) -> bool:
    pending = [value]
    visited: set[int] = set()
    while pending:
        item = pending.pop()
        if isinstance(item, types):
            return True
        if not isinstance(item, (dict, list, tuple)) or id(item) in visited:
            continue
        visited.add(id(item))
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        else:
            pending.extend(item)
    return False


def contains_binary(value: Any) -> bool:
    return contains_type(value, (bytes, bytearray, memoryview))


_ARROW_SCALARS = (date, time, timedelta, Decimal)


def needs_conversion(value: Any) -> bool:
    return contains_type(value, (bytes, bytearray, memoryview, *_ARROW_SCALARS))


def json_safe(value: Any, *, preserve_binary: bool = False, marker: Callable[[str], str] = str) -> Any:
    """Normalize Arrow values. Keep bytes until selected message content has been checked."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        if preserve_binary:
            return value
        return marker(f"<{value.nbytes if isinstance(value, memoryview) else len(value)} bytes omitted>")
    if isinstance(value, datetime) and value.utcoffset() is None:
        value = value.replace(tzinfo=timezone.utc)
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (timedelta, Decimal)):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v, preserve_binary=preserve_binary, marker=marker) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v, preserve_binary=preserve_binary, marker=marker) for v in value]
    return value


class BinaryContentError(Exception):
    """A selected field would lose its binary type during conversion to text."""


def check_content(value: Any) -> None:
    if value is not None and not isinstance(value, str) and contains_binary(value):
        raise BinaryContentError


def is_usable(record: dict[str, Any]) -> bool:
    return bool(record.get("messages")) or any(
        record.get(f) is not None for f in CONTENT_FIELDS if f != "messages"
    )


def is_score_update(record: dict[str, Any]) -> bool:
    meta = record.get("metadata")
    return isinstance(meta, dict) and meta.get(SCORE_UPDATE) is True


def maybe_json(value: Any) -> Any:
    """Providers often send JSON as a string (Langfuse io, OTel attributes); decode it if so."""
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def drop_none(**fields: Any) -> dict[str, Any]:
    return {k: v for k, v in fields.items() if v is not None and v != [] and v != {}}


def record_metadata(source: str, extra: Any = None, **fields: Any) -> dict[str, Any]:
    """``metadata`` of a provider record: the provider's own metadata, then the mapped fields
    (model, version, release, tags, user_id, ...) where they are set."""
    meta = dict(extra) if isinstance(extra, dict) else {}
    meta.update(drop_none(**fields))
    meta["source"] = source
    return meta


def score_value(value: Any) -> float | None:
    """A numeric score: finite numbers and booleans (true = 1.0); anything else is not a score."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, Decimal)):
        try:
            f = float(value)
        except (OverflowError, ValueError):
            return None
        return f if math.isfinite(f) else None
    return None


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                check_content(block.get("type"))
                check_content(block.get("text"))
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif block.get("type") == "tool_result":
                    parts.append(_flatten_content(block.get("content")))
            else:
                check_content(block)
        return "\n".join(parts)
    check_content(content)
    return str(content)


def _anthropic_tool_calls(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    calls = []
    for b in content:
        if not isinstance(b, dict):
            continue
        check_content(b.get("type"))
        if b.get("type") != "tool_use":
            continue
        check_content([b.get("id"), b.get("name"), b.get("input")])
        calls.append({
            "id": str(b.get("id", "")),
            "type": "function",
            "function": {"name": str(b.get("name", "")), "arguments": b.get("input", {})},
        })
    return calls


def _has_media_parts(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") in ("image_url", "input_audio") for b in content
    )


def message(item: dict[str, Any], default_role: str) -> dict[str, Any]:
    content = item.get("content")
    for field in ("role", "tool_call_id", "name", "reasoning_content", "reasoning"):
        check_content(item.get(field))
    calls = item.get("tool_calls") or _anthropic_tool_calls(content)
    is_tool_result = isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
    )
    role = str(item.get("role", default_role))
    msg: dict[str, Any] = {
        # OpenAI's `developer` role is the system prompt of its newer models (as trainer-endpoint.ts maps it).
        "role": "tool" if is_tool_result else ("system" if role == "developer" else role),
    }
    if _has_media_parts(content):
        check_content(content)
        msg["content"] = content
    elif content is None and calls:
        if "content" in item:
            msg["content"] = None
    else:
        msg["content"] = _flatten_content(content)
    if calls:
        msg["tool_calls"] = calls
    if item.get("tool_call_id") is not None:
        msg["tool_call_id"] = str(item["tool_call_id"])
    if isinstance(item.get("name"), str):
        msg["name"] = item["name"]
    if isinstance(item.get("train"), bool):
        msg["train"] = item["train"]
    if isinstance(item.get("reasoning_content"), str):
        msg["reasoning_content"] = item["reasoning_content"]
    if isinstance(item.get("reasoning"), str):
        msg["reasoning"] = item["reasoning"]
    return msg


def coerce_messages(value: Any, default_role: str = "user", depth: int = 0) -> list[dict[str, Any]]:
    """Chat messages from the many shapes providers use: a string, a message, a list of
    messages, ``{"messages": [...]}``, ``{"message": ...}`` or ``{"content": ...}``."""
    if value is None or value == {} or depth > MAX_DEPTH:
        return []
    if isinstance(value, str):
        return [{"role": default_role, "content": value}]
    if isinstance(value, dict):
        if "role" in value:
            return [message(value, default_role)]
        if isinstance(value.get("messages"), list):
            return coerce_messages(value["messages"], default_role, depth + 1)
        if "message" in value:
            return coerce_messages(value["message"], default_role, depth + 1)
        if isinstance(value.get("content"), (str, list)):
            return [message({"role": default_role, **value}, default_role)]
        check_content(value)
        return [{"role": default_role, "content": json.dumps(json_safe(value, preserve_binary=True), sort_keys=True)}]
    if isinstance(value, list):
        out: list[dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict) and "role" in item:
                out.append(message(item, default_role))
            elif isinstance(item, dict) and "message" in item:
                out.extend(coerce_messages(item["message"], default_role, depth + 1))
            elif isinstance(item, str):
                out.append({"role": default_role, "content": item})
            elif isinstance(item, (bytes, bytearray, memoryview)):
                raise BinaryContentError
        return out
    check_content(value)
    return [{"role": default_role, "content": str(value)}]


def coerce_scores(raw: Any) -> dict[str, float]:
    """``{name: number}``, ``[{name, value}]`` or aggregated ``{name: {avg}}`` → ``{name: float}``."""
    out: dict[str, float] = {}
    # PyArrow represents maps as lists of tuples. Check names before
    # converting them to strings and inspect only the aggregate we retain.
    if isinstance(raw, list) and all(isinstance(pair, tuple) and len(pair) == 2 for pair in raw):
        raw = dict(raw)
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                check_content(item)
                continue
            check_content(item.get("name"))
            if item.get("name"):
                val = item.get("value")
                if isinstance(val, (list, tuple, dict)):
                    continue
                check_content(val)
                if not isinstance(val, bool) and (num := score_value(val)) is not None:
                    out[str(item["name"])] = num
        return out
    if not isinstance(raw, dict):
        check_content(raw)
        return out
    for k, v in raw.items():
        check_content(k)
        if isinstance(v, list) and all(isinstance(pair, tuple) and len(pair) == 2 for pair in v):
            v = dict(v)
        if isinstance(v, dict):
            v = v.get("avg")
        if isinstance(v, (list, tuple, dict)):
            continue  # Non-scalar debug data is never a score.
        check_content(v)
        if not isinstance(v, bool) and (num := score_value(v)) is not None:
            out[str(k)] = num
    return out


def is_reset(record: dict[str, Any]) -> bool:
    meta = record.get("metadata")
    return isinstance(meta, dict) and meta.get(DATASET_RESET) is True


def merge_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold records (in arrival order) into one record per ``id``, the way a dataset version
    reads (``segments.merge_rows``, docs/DATASET_STORAGE.md): per-field last write wins, an
    update for an id that never arrives is dropped, a reset marker drops everything before it,
    and a record with a score filter shows once its merged scores pass. Records without an id
    pass through."""
    items = list(records)
    start = max((i + 1 for i, r in enumerate(items) if is_reset(r)), default=0)
    rows, anonymous = [], set()
    for i, rec in enumerate(items[start:]):
        rid = rec.get("id")
        if not isinstance(rid, str) or not rid:
            rid = f"\x00{i}"
            anonymous.add(rid)
            rec = {**rec, "id": rid}
        rows.append(segments.record_to_row(rec, i))
    out = []
    for row in segments.merge_rows(rows):
        record = segments.row_to_record(row, admitted=True)
        if row["id"] in anonymous:
            del record["id"]
        out.append(record)
    return out


def passes_score_filter(record: dict[str, Any]) -> bool:
    """A merged record's ``metadata.score_filter`` (``segments.passes_score_filter``)."""
    meta = record.get("metadata")
    rule = meta.get(SCORE_FILTER) if isinstance(meta, dict) else None
    return segments.passes_score_filter(
        {
            "score_filter": None if rule is None else json.dumps(rule),
            "scores": record.get("scores"),
            "expected_output": None if record.get("expected_output") is None else json.dumps(record["expected_output"]),
        }
    )


# -- on-disk merged dataset -------------------------------------------------------------------

_SPLIT_KEYS = ("id", "session_id", "group_id")


class SplitHeads(Sequence[dict[str, Any]]):
    """Each record's split keys (id, session_id, group_id) as Arrow columns: about the ids'
    bytes per record, not a Python dict each (a 100M-record version would need ~40 GB of
    dicts). A head is built when it is read."""

    def __init__(self, columns: dict[str, pa.Array]) -> None:
        self._columns = columns
        self._len = len(columns["id"])

    @classmethod
    def of(cls, batches: list[pa.RecordBatch]) -> "SplitHeads":
        return cls({k: pa.concat_arrays([b.column(k) for b in batches]) if batches else pa.array([], pa.string()) for k in _SPLIT_KEYS})

    def __len__(self) -> int:
        return self._len

    def _head(self, i: int) -> dict[str, Any]:
        head = {"id": self._columns["id"][i].as_py()}
        for k in ("session_id", "group_id"):
            v = self._columns[k][i].as_py()
            if v is not None:
                head[k] = v
        return head

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self._head(i) for i in range(*index.indices(self._len))]
        if index < 0:
            index += self._len
        if not 0 <= index < self._len:
            raise IndexError(index)
        return self._head(index)

    def take(self, indices: list[int]) -> "SplitHeads":
        chosen = pa.array(indices, pa.int64())
        return SplitHeads({k: v.take(chosen) for k, v in self._columns.items()})


class MergedDataset(Sequence[dict[str, Any]]):
    """A dataset version's merged records in a local Parquet file, read a row group at a time.

    ``from_plan`` downloads the version's segments (a job's read plan) and writes the merge
    (``dataset_sql``) bucket by bucket into ``dataset.parquet``: memory is DuckDB's (bounded,
    spilling to the job dir) and a batch, never the version. Only each record's split keys
    (``heads``: id, session_id, group_id) stay in memory; a record is decoded from its row when
    a recipe reads it, so a recipe that encodes records as it iterates (SFT) never holds the raw
    dataset.
    """

    def __init__(self, path: Path, heads: SplitHeads, index: Sequence[int] | None = None) -> None:
        self.path = path
        self.heads = heads
        self._index = index
        self._file = pq.ParquetFile(path)
        self._starts = list(accumulate((self._file.metadata.row_group(g).num_rows for g in range(self._file.num_row_groups)), initial=0))
        self._cached: tuple[int, list[dict[str, Any]]] | None = None

    @classmethod
    def from_plan(
        cls, plan: dict[str, Any], workdir: Path, download: Callable[[str, Path], None]
    ) -> "MergedDataset":
        """Downloads the plan's segments into ``workdir`` and merges them into ``dataset.parquet``."""
        local: dict[str, str] = {}
        segs = workdir / "segments"
        segs.mkdir(parents=True, exist_ok=True)
        for i, ref in enumerate([*(plan.get("base") or []), *(plan.get("deltas") or [])]):
            path = segs / f"{i}.parquet"
            download(str(ref["url"]), path)
            local[str(ref["url"])] = str(path)
        wire = {
            "bucket_bits": plan.get("bucket_bits") or 0,
            "base": [{**f, "url": local[str(f["url"])]} for f in plan.get("base") or []],
            "deltas": [{**d, "url": local[str(d["url"])]} for d in plan.get("deltas") or []],
        }
        out = workdir / "dataset.parquet"
        con = dataset_sql.connect(temp_dir=str(workdir / "duckdb-tmp"))
        try:
            columns = (*dataset_sql.MERGED_COLUMNS, "json_extract_string(payload, '$.group_id') AS group_id")
            schema = None
            writer: pq.ParquetWriter | None = None
            keys: list[pa.RecordBatch] = []
            for batch in dataset_sql.iter_merged(con, dataset_sql.Plan.from_wire(wire), columns=columns):
                if writer is None:
                    schema = batch.schema
                    writer = pq.ParquetWriter(out, schema, compression="zstd")
                writer.write_batch(batch, row_group_size=_ROW_GROUP)
                keys.append(_own_copy(batch.select(list(_SPLIT_KEYS))))
            if writer is None:
                empty = con.execute(f"SELECT {', '.join(columns)} FROM ({dataset_sql._EMPTY})").to_arrow_table()
                pq.write_table(empty, out)
            else:
                writer.close()
        finally:
            con.close()
            shutil.rmtree(segs, ignore_errors=True)
        return cls(out, SplitHeads.of(keys))

    def select(self, indices: Iterable[int]) -> "MergedDataset":
        chosen = list(indices)
        rows = [self._row_of(i) for i in chosen]
        return MergedDataset(self.path, self.heads.take(chosen), rows)

    def __len__(self) -> int:
        return len(self.heads)

    def _row_of(self, i: int) -> int:
        return i if self._index is None else self._index[i]

    def _group(self, group: int) -> list[dict[str, Any]]:
        if self._cached is None or self._cached[0] != group:
            self._cached = (group, self._file.read_row_group(group).to_pylist())
        return self._cached[1]

    def _record(self, row: int) -> dict[str, Any]:
        group = bisect.bisect_right(self._starts, row) - 1
        raw = self._group(group)[row - self._starts[group]]
        return segments.row_to_record(raw, admitted=True, include_raw=False)

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self._record(self._row_of(i)) for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._record(self._row_of(index))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self)):
            yield self._record(self._row_of(i))


_ROW_GROUP = 8192


def _own_copy(batch: pa.RecordBatch) -> pa.RecordBatch:
    """``batch`` in buffers of its own. DuckDB hands its batches over Arrow's C interface, and
    an imported batch is freed only when every column of it is: a kept selection of columns
    holds the whole batch (payloads and all). Kept for every batch, that was the whole version
    in memory during the load (29.6 GB RSS reading 10M records)."""
    return pa.RecordBatch.from_arrays([pa.concat_arrays([c]) for c in batch.columns], schema=batch.schema)
