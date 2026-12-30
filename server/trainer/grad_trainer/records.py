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

# DatasetRecord fields kept verbatim from native rows (spec/openapi.yaml).
NATIVE_FIELDS = (
    "id", "session_id", "group_id", "messages", "tools", "prompt", "completion", "chosen",
    "rejected", "query", "positive", "negatives", "state", "questions", "expected_output",
    "scores", "metrics", "metadata", "schema", "role", "input", "output", "source", "timestamp",
)  # fmt: skip
CONTENT_FIELDS = (
    "messages", "prompt", "completion", "chosen", "rejected", "query", "positive", "state",
    "questions", "expected_output", "input",
)  # fmt: skip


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
    if isinstance(value, (int, float)):
        try:
            f = float(value)
        except OverflowError:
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
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif block.get("type") == "tool_result":
                    parts.append(_flatten_content(block.get("content")))
        return "\n".join(parts)
    return str(content)


def _anthropic_tool_calls(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return [
        {
            "id": str(b.get("id", "")),
            "type": "function",
            "function": {"name": str(b.get("name", "")), "arguments": b.get("input", {})},
        }
        for b in content
        if isinstance(b, dict) and b.get("type") == "tool_use"
    ]


def _has_media_parts(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") in ("image_url", "input_audio") for b in content
    )


def message(item: dict[str, Any], default_role: str) -> dict[str, Any]:
    content = item.get("content")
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


def _result_content(content: Any) -> Any:
    """A ``tool_result`` block's content: text or content blocks as they are, other data as JSON."""
    if content is None or content == []:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # A file listing can have a "type" too. Only flatten a list of actual content parts.
        if any(_result_media(b) for b in content) or all(
            isinstance(b, str) or (
                isinstance(b, dict) and b.get("type") in (None, "text", "input_text", "output_text")
                and isinstance(b.get("text"), str)
            )
            for b in content
        ):
            return content
    # Arrow returns native datetime and Decimal scalars, including inside nested structures.
    return json.dumps(content, ensure_ascii=False, default=str)


def _result_media(block: Any) -> bool:
    # Preserve OpenAI media and keep unsupported Anthropic media out of training text.
    if not isinstance(block, dict):
        return False
    kind = block.get("type")
    if kind in ("image_url", "input_audio"):
        return block.get(kind) is not None
    if kind in ("image", "audio", "video") and isinstance(block.get("data"), str):
        mime = block.get("mimeType")
        if isinstance(mime, str) and mime.lower().startswith(f"{kind}/"):
            return True
    return (kind in ("image", "document") and "source" in block) or (kind == "search_result" and "content" in block)


def _group_calls(parts: list[Any], explicit: list[Any], results: list[dict[str, Any]]) -> list[Any]:
    """Merge parallel calls in explicit order, keeping inline-only calls near their neighbors."""
    inline = _anthropic_tool_calls(parts)
    if not inline or not explicit:
        return inline or explicit
    ids = [str(c["id"]) if isinstance(c, dict) and c.get("id") else "" for c in explicit]
    indices = {cid: i for i, cid in enumerate(ids) if cid}
    inline_ids = {c["id"] for c in inline}
    order = {str(r["tool_use_id"]): i for i, r in enumerate(results) if r.get("tool_use_id")}
    calls = []
    start = 0
    for call in inline:
        cid = call["id"]
        index = indices.get(cid)
        if index is None:
            # Independent calls in the two lists have no mutual ordering.
            # Break ties by result position without crossing a shared call.
            while (
                start < len(ids)
                and ids[start] not in inline_ids
                and order.get(ids[start], len(results)) < order.get(cid, -1)
            ):
                calls.append(explicit[start])
                start += 1
            calls.append(call)
        elif index >= start:
            calls.extend(explicit[start:index + 1])
            start = index + 1
    calls.extend(explicit[start:])
    return calls


def turn_messages(item: dict[str, Any], default_role: str) -> list[dict[str, Any]]:
    """One provider turn as chat messages. Anthropic puts the results of parallel tool calls, and any
    text the user adds, in one user turn: each ``tool_result`` block becomes its own ``tool`` message
    with its call's id, and the blocks around them keep the turn's role and order."""
    content = item.get("content")
    if not isinstance(content, list) or not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
        return [message(item, default_role)]
    # Each fragment owns the consecutive results that follow it. An explicit
    # call belongs at its inline tool_use, or otherwise with its matching result.
    groups: list[tuple[list[Any], list[dict[str, Any]]]] = [([], [])]
    positions: dict[str, int] = {}
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "tool_result":
            groups[-1][1].append(block)
            call_id = block.get("tool_use_id") or item.get("tool_call_id")
            if call_id:
                positions.setdefault(str(call_id), len(groups) - 1)
        else:
            if groups[-1][1]:
                # Blocks that would render nothing do not interrupt parallel results.
                if kind != "tool_use" and not _has_media_parts([block]) and not _flatten_content([block]):
                    continue
                groups.append(([], []))
            groups[-1][0].append(block)
            if kind == "tool_use" and block.get("id"):
                positions[str(block["id"])] = len(groups) - 1

    # Bucket in the original tool_calls order, independent of result order.
    calls_by_group: list[list[Any]] = [[] for _ in groups]
    for call in item.get("tool_calls") or []:
        cid = str(call["id"]) if isinstance(call, dict) and call.get("id") else ""
        calls_by_group[positions.get(cid, 0)].append(call)

    once = {k: item[k] for k in ("reasoning_content", "reasoning") if item.get(k)}
    base = {k: v for k, v in item.items() if k not in ("tool_calls", "reasoning_content", "reasoning")}
    tool_name = item.get("name") if item.get("role", default_role) == "tool" else None
    out: list[dict[str, Any]] = []
    for (parts, results), explicit in zip(groups, calls_by_group):
        calls = _group_calls(parts, explicit, results)
        if parts or calls or once:
            turn = message({**base, **once, "content": parts, "tool_calls": calls}, default_role)
            if turn["content"] or calls or once:
                out.append(turn)
            once.clear()
        for block in results:
            call_id = block.get("tool_use_id") or item.get("tool_call_id")
            result = {"content": _result_content(block.get("content")), "tool_call_id": call_id, "name": tool_name}
            out.append(message(result, "tool"))
    return out


def coerce_messages(value: Any, default_role: str = "user", depth: int = 0) -> list[dict[str, Any]]:
    """Chat messages from the many shapes providers use: a string, a message, a list of
    messages, ``{"messages": [...]}``, ``{"message": ...}`` or ``{"content": ...}``."""
    if value is None or value == {} or depth > MAX_DEPTH:
        return []
    if isinstance(value, str):
        return [{"role": default_role, "content": value}]
    if isinstance(value, dict):
        if "role" in value:
            return turn_messages(value, default_role)
        if isinstance(value.get("messages"), list):
            return coerce_messages(value["messages"], default_role, depth + 1)
        if "message" in value:
            return coerce_messages(value["message"], default_role, depth + 1)
        if isinstance(value.get("content"), (str, list)):
            return turn_messages({"role": default_role, **value}, default_role)
        return [{"role": default_role, "content": json.dumps(value, sort_keys=True)}]
    if isinstance(value, list):
        out: list[dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict) and "role" in item:
                out.extend(turn_messages(item, default_role))
            elif isinstance(item, dict) and "message" in item:
                out.extend(coerce_messages(item["message"], default_role, depth + 1))
            elif isinstance(item, str):
                out.append({"role": default_role, "content": item})
        return out
    return [{"role": default_role, "content": str(value)}]


def coerce_scores(raw: Any) -> dict[str, float]:
    """``{name: number}``, ``[{name, value}]`` or aggregated ``{name: {avg}}`` → ``{name: float}``."""
    out: dict[str, float] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("name"):
                val = item.get("value")
                if isinstance(val, (int, float)) and not isinstance(val, bool) and (num := score_value(val)) is not None:
                    out[str(item["name"])] = num
        return out
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (num := score_value(v)) is not None:
            out[str(k)] = num
        elif isinstance(v, dict) and isinstance(v.get("avg"), (int, float)) and not isinstance(v.get("avg"), bool):
            if (num := score_value(v["avg"])) is not None:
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
            schema = None
            writer: pq.ParquetWriter | None = None
            keys: list[pa.RecordBatch] = []
            plan_local = dataset_sql.Plan.from_wire(wire)
            for batch in dataset_sql.training_batches(con, plan_local):
                if writer is None:
                    schema = batch.schema
                    writer = pq.ParquetWriter(out, schema, compression="zstd")
                writer.write_batch(batch, row_group_size=_ROW_GROUP)
                keys.append(_own_copy(batch.select(list(_SPLIT_KEYS))))
            if writer is None:
                empty = con.execute(f"SELECT {', '.join(dataset_sql.TRAINING_COLUMNS)} FROM ({dataset_sql._EMPTY})").to_arrow_table()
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
