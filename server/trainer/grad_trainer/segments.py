"""The ``grad.dataset/2`` segment: one Parquet file of dataset rows (docs/DATASET_STORAGE.md).

A row is a record (``kind = "record"``) or a score update (``kind = "update"``). Typed columns
carry what filters and the merge read (``id``, ``id_hash``, ``seq``, ``ts``, ``session_id``,
``source``, ``tags``, ``scores``, ``metadata``, ``score_filter``, ``expected_output``) and
``payload`` holds the rest of the record as JSON, so a record round-trips exactly.
``server/api/src/segments/format.ts`` writes the same columns.

``SegmentWriter`` buffers rows, sorts a segment over ``SORT_ABOVE_ROWS`` rows by
``(id_hash, seq)`` (so every bucket is a row range) and writes it with zstd, statistics and the
page index.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

FORMAT = "grad.dataset/2"
SORTED_KEY = "grad.sorted"
SCORE_UPDATE = "score_update"
SCORE_FILTER = "score_filter"
DATASET_RESET = "dataset_reset"
SORT_ABOVE_ROWS = 65_536
ROW_GROUP_ROWS = 65_536
ROW_GROUP_BYTES = 64 * 1024 * 1024
DATA_PAGE_BYTES = 1024 * 1024
ZSTD_LEVEL = 3

_SPLIT_FIELDS = frozenset(("id", "scores", "expected_output", "metadata"))
_FLAG_KEYS = frozenset((SCORE_UPDATE, SCORE_FILTER, DATASET_RESET))

SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("id_hash", pa.uint64(), nullable=False),
        pa.field("seq", pa.int64(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("ts", pa.timestamp("us", tz="UTC")),
        pa.field("session_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("scores", pa.map_(pa.string(), pa.float64())),
        pa.field("metadata", pa.map_(pa.string(), pa.string())),
        pa.field("score_filter", pa.string()),
        pa.field("expected_output", pa.string()),
        pa.field("payload", pa.string()),
    ],
    metadata={"grad.format": FORMAT},
)
COLUMNS = tuple(SCHEMA.names)


def id_hash(record_id: str) -> int:
    """First 8 bytes of ``md5(utf8(id))``, big-endian (``format.ts::idHash``)."""
    return int.from_bytes(hashlib.md5(record_id.encode()).digest()[:8], "big")


def bucket_of(hashed: int, bits: int) -> int:
    return 0 if bits == 0 else hashed >> (64 - bits)


def bucket_range(bucket: int, bits: int) -> tuple[int, int]:
    """The ``[lo, hi)`` hash range of ``bucket`` (``hi`` is ``2**64`` for the last)."""
    if bits == 0:
        return 0, 1 << 64
    shift = 64 - bits
    return bucket << shift, (bucket + 1) << shift


_ISO = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?\s*(Z|z|[+-]\d{2}:?\d{2})?$"
)


def parse_ts(text: Any) -> int | None:
    """An ISO 8601 timestamp as microseconds since the epoch (UTC), or None
    (``format.ts::parseTimestamp``): a missing zone is UTC, digits past micros are dropped."""
    if not isinstance(text, str):
        return None
    m = _ISO.match(text.strip())
    if not m:
        return None
    y, mo, d, h, mi, s, frac, zone = m.groups()
    year, month, day = int(y), int(mo), int(d)
    hour, minute, second = int(h or 0), int(mi or 0), int(s or 0)
    if not (1 <= year <= 9999 and 1 <= month <= 12) or hour > 23 or minute > 59 or second > 59:
        return None
    if not 1 <= day <= calendar.monthrange(year, month)[1]:
        return None
    seconds = calendar.timegm((year, month, day, hour, minute, second, 0, 0, 0))
    offset = 0
    if zone and zone.upper() != "Z":
        sign = -1 if zone.startswith("-") else 1
        digits = zone[1:].replace(":", "")
        offset = sign * (int(digits[:2]) * 60 + int(digits[2:4]))
    micros = int((frac or "").ljust(6, "0")[:6])
    return (seconds - offset * 60) * 1_000_000 + micros


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def record_to_row(record: dict[str, Any], seq: int) -> dict[str, Any]:
    """A DatasetRecord as a stored row (``seq``: its arrival position in the segment)."""
    rid = record.get("id")
    if not isinstance(rid, str) or not rid:
        raise ValueError("a stored record needs an id")
    meta = record.get("metadata")
    meta = meta if isinstance(meta, dict) else None
    kind = "update" if meta is not None and meta.get(SCORE_UPDATE) is True else "record"
    metadata = None
    if meta is not None:
        metadata = [(k, _dumps(v)) for k, v in meta.items() if k not in _FLAG_KEYS]
    tags = meta.get("tags") if meta is not None else None
    rest = {k: v for k, v in record.items() if k not in _SPLIT_FIELDS}
    scores = record.get("scores")
    session_id, source = record.get("session_id"), record.get("source")
    return {
        "id": rid,
        "id_hash": id_hash(rid),
        "seq": seq,
        "kind": kind,
        "ts": parse_ts(record.get("timestamp")),
        "session_id": session_id if isinstance(session_id, str) else None,
        "source": source if isinstance(source, str) else None,
        "tags": tags if isinstance(tags, list) and all(isinstance(t, str) for t in tags) else None,
        "scores": None if scores is None else [(str(k), float(v)) for k, v in scores.items()],
        "metadata": metadata,
        "score_filter": _dumps(meta[SCORE_FILTER]) if meta is not None and SCORE_FILTER in meta else None,
        "expected_output": _dumps(record["expected_output"]) if "expected_output" in record else None,
        "payload": _dumps(rest) if rest else None,
    }


def _pairs(value: Any) -> Iterable[tuple[str, Any]]:
    if value is None:
        return ()
    return value.items() if isinstance(value, dict) else value


def row_to_record(row: dict[str, Any], *, admitted: bool = False, include_raw: bool = True) -> dict[str, Any]:
    """A stored row as its DatasetRecord. ``admitted``: a merged record that passed its score
    filter, so the rule is not shown."""
    record: dict[str, Any] = {"id": row["id"]}
    if row.get("payload") is not None:
        record.update(json.loads(row["payload"]))
    if not include_raw:
        record.pop("raw", None)
    if row.get("scores") is not None:
        record["scores"] = {str(k): float(v) for k, v in _pairs(row["scores"])}
    if row.get("expected_output") is not None:
        record["expected_output"] = json.loads(row["expected_output"])
    flags: dict[str, Any] = {}
    if row.get("kind") == "update":
        flags[SCORE_UPDATE] = True
    if row.get("score_filter") is not None and not admitted:
        flags[SCORE_FILTER] = json.loads(row["score_filter"])
    if row.get("metadata") is not None or flags:
        metadata = {str(k): json.loads(v) for k, v in _pairs(row.get("metadata"))}
        if admitted:
            for key in ("_grad_provider_revisions", "_grad_provider_project", "_grad_source_id", "_grad_source_filter"):
                metadata.pop(key, None)
        record["metadata"] = {**metadata, **flags}
    return record


def content_sha256(records: Iterable[dict[str, Any]]) -> str:
    """sha256 of the records as JSONL in arrival order: a segment's content address."""
    digest = hashlib.sha256()
    for record in records:
        digest.update((_dumps(record) + "\n").encode())
    return digest.hexdigest()


def rows_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def write_table(table: pa.Table, path: Path, *, sorted_by_hash: bool) -> None:
    """Writes a segment: zstd, statistics, page index, row groups by rows and bytes."""
    meta = dict(SCHEMA.metadata or {})
    if sorted_by_hash:
        meta[SORTED_KEY.encode()] = b"id_hash"
    table = table.replace_schema_metadata(meta)
    with pq.ParquetWriter(
        path,
        table.schema,
        compression="zstd",
        compression_level=ZSTD_LEVEL,
        write_statistics=True,
        write_page_index=True,
        data_page_size=DATA_PAGE_BYTES,
        use_dictionary=["kind", "source"],
    ) as writer:
        for group in _row_groups(table):
            writer.write_table(group, row_group_size=max(1, group.num_rows))


def _row_groups(table: pa.Table) -> Iterator[pa.Table]:
    """Slices of at most ``ROW_GROUP_ROWS`` rows and about ``ROW_GROUP_BYTES``."""
    if table.num_rows == 0:
        yield table
        return
    per_row = max(1, table.nbytes // table.num_rows)
    rows = max(1, min(ROW_GROUP_ROWS, ROW_GROUP_BYTES // per_row))
    for start in range(0, table.num_rows, rows):
        yield table.slice(start, rows)


def encode_rows(rows: list[dict[str, Any]], path: Path) -> "SegmentInfo":
    """Writes rows (``record_to_row``, in arrival order) as one ingest segment at ``path``: sorted
    by ``(id_hash, seq)`` past ``SORT_ABOVE_ROWS`` rows. ``sha256`` is left to the caller."""
    info = SegmentInfo.of(rows)
    table = rows_table(rows)
    sort = len(rows) > SORT_ABOVE_ROWS
    if sort:
        table = table.sort_by([("id_hash", "ascending"), ("seq", "ascending")])
    write_table(table, path, sorted_by_hash=sort)
    return info


def encode_records(records: list[dict[str, Any]], path: Path) -> "SegmentInfo":
    """Writes ``records`` (each with an id) as one ingest segment at ``path``."""
    info = encode_rows([record_to_row(r, i) for i, r in enumerate(records)], path)
    info.sha256 = content_sha256(records)
    return info


@dataclass
class SegmentInfo:
    """What the catalog stores about a segment (``grad_dataset_parts``)."""

    rows: int = 0
    updates: int = 0
    count: int = 0  # distinct ids with content: what the dataset gains
    min_ts: int | None = None
    max_ts: int | None = None
    scores: list[str] = field(default_factory=list)
    sha256: str = ""

    @classmethod
    def of(cls, rows: list[dict[str, Any]]) -> "SegmentInfo":
        info = cls(rows=len(rows))
        ids: set[str] = set()
        names: set[str] = set()
        for row in rows:
            if row["kind"] == "update":
                info.updates += 1
            else:
                ids.add(row["id"])
                ts = row["ts"]
                if ts is not None:
                    info.min_ts = ts if info.min_ts is None else min(info.min_ts, ts)
                    info.max_ts = ts if info.max_ts is None else max(info.max_ts, ts)
            for name, _ in row["scores"] or ():
                names.add(name)
        info.count = len(ids)
        info.scores = sorted(names)
        return info


def _apply(facts: dict[str, Any], row: dict[str, Any]) -> None:
    if row.get("score_filter") is not None:
        rule = json.loads(row["score_filter"])
        if isinstance(rule, dict) and rule.get("provider_snapshot") is True:
            facts.clear()
    if row.get("scores") is not None:
        facts["scores"] = {**(facts.get("scores") or {}), **dict(_pairs(row["scores"]))}
    expected = row.get("expected_output")
    if expected is not None and expected != "null":
        facts["expected"] = expected


def passes_score_filter(row: dict[str, Any]) -> bool:
    """A merged row's score filter (``metadata.score_filter``): ``has_feedback`` (a score or a
    correction), ``min_score`` as a number (at least one score, every score at least it) or as
    ``{name: number}`` (each named score present and at least it). No rule passes."""
    if row.get("score_filter") is None:
        return True
    rule = json.loads(row["score_filter"])
    if not isinstance(rule, dict):
        return True
    if rule.get("provider_pending") is True:
        return False
    named = dict(_pairs(row.get("scores")))
    if rule.get("has_feedback") is True and not named and row.get("expected_output") in (None, "null"):
        return False
    minimum = rule.get("min_score")
    if isinstance(minimum, (int, float)) and not isinstance(minimum, bool):
        return bool(named) and all(v >= minimum for v in named.values())
    if isinstance(minimum, dict):
        return all(
            isinstance(floor, (int, float)) and not isinstance(floor, bool) and name in named and named[name] >= floor
            for name, floor in minimum.items()
        )
    return True


def provisional_rows(base: Iterable[dict[str, Any]], delta: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reference of what readers show for a base plus a delta (tests): a delta record is read as
    the delta has it, so an id with a record in the delta drops its base rows; every other id
    merges exactly. A major fold restores the exact merge (``merge_rows`` of everything)."""
    later = list(delta)
    resent = {r["id"] for r in later if r.get("kind", "record") == "record"}
    return merge_rows([*(r for r in base if r["id"] not in resent), *later])


def merge_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reference merge of rows in ingestion order (tests): one row per id with content, in the
    order of each id's latest content, score filters applied, pending ids dropped."""
    state: dict[str, dict[str, Any]] = {}
    for at, row in enumerate(rows):
        entry = state.setdefault(row["id"], {"content": None, "at": -1, "facts": {}})
        _apply(entry["facts"], row)
        if row["kind"] == "record":
            entry["content"], entry["at"] = row, at
    out = []
    for entry in sorted((e for e in state.values() if e["content"] is not None), key=lambda e: e["at"]):
        facts = entry["facts"]
        merged = {**entry["content"]}
        merged["scores"] = None if facts.get("scores") is None else list(facts["scores"].items())
        if "scores" not in facts:
            merged["scores"] = None
        merged["expected_output"] = facts.get("expected") or entry["content"]["expected_output"]
        if passes_score_filter(merged):
            out.append(merged)
    return out


def read_records(path: Path | str) -> list[dict[str, Any]]:
    """Every row of a segment as its record, in file order (tests, converters)."""
    table = pq.read_table(path)
    return [row_to_record(row) for row in table.to_pylist()]
