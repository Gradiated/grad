"""DuckDB over a dataset version's Parquet segments (docs/DATASET_STORAGE.md).

A version is read through a *plan*: ``bits`` bucket bits, the base files of each bucket (merged:
one row per id, in order) and the delta segments after the base (in ingestion order, rows in
``seq`` order per id). For each bucket the delta is merged first (it is small), then the base
is scanned with filters pushed into it and joined with the delta:

- base rows whose id has no newer content in the delta keep their content and take the delta's
  later scores / expected output;
- delta content rows are read as the delta has them (readers never look up base rows; a major
  fold's state, ``state_bucket_sql``, merges both exactly).

The merge rule (``server/api/src/segments/merge.ts``): per-field last write wins in ingestion
order: the latest ``record`` row's content, per-name latest scores, the latest non-null
``expected_output``. Ids with only updates are pending and never returned; a record with a score
filter is returned once its merged scores pass.

Merged order is the API's (``segments/read.ts``): bucket; base files in order, then delta segments
in order, each id at its latest content row.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from . import segments
from .segments import bucket_range

# Columns of a merged row (the segment's, without seq/kind).
MERGED_COLUMNS = (
    "id", "id_hash", "ts", "session_id", "source", "tags", "scores", "metadata",
    "score_filter", "expected_output", "payload",
)  # fmt: skip
_CONTENT = ("ts", "session_id", "source", "tags", "metadata", "score_filter", "expected_output", "payload")

# A merged record's score filter (``segments.passes_score_filter``) as SQL over its columns.
PASSES = """(
  score_filter IS NULL
  OR json_type(score_filter) <> 'OBJECT'
  OR (
    NOT (coalesce(json_extract(score_filter, '$.has_feedback') = 'true'::JSON, false)
         AND cardinality(coalesce(scores, MAP {})) = 0
         AND (expected_output IS NULL OR expected_output = 'null'))
    AND CASE coalesce(json_type(json_extract(score_filter, '$.min_score')), 'NULL')
      WHEN 'DOUBLE' THEN cardinality(coalesce(scores, MAP {})) > 0
        AND list_min(map_values(scores)) >= json_extract(score_filter, '$.min_score')::DOUBLE
      WHEN 'BIGINT' THEN cardinality(coalesce(scores, MAP {})) > 0
        AND list_min(map_values(scores)) >= json_extract(score_filter, '$.min_score')::DOUBLE
      WHEN 'UBIGINT' THEN cardinality(coalesce(scores, MAP {})) > 0
        AND list_min(map_values(scores)) >= json_extract(score_filter, '$.min_score')::DOUBLE
      WHEN 'OBJECT' THEN coalesce(list_bool_and([
          coalesce(
            json_type(json_extract(score_filter, '$.min_score.' || to_json(k)::VARCHAR))
              IN ('DOUBLE', 'BIGINT', 'UBIGINT')
            AND scores[k] >= json_extract(score_filter, '$.min_score.' || to_json(k)::VARCHAR)::DOUBLE,
            false)
          FOR k IN json_keys(score_filter, '$.min_score')]), true)
      ELSE true
    END
  )
)"""


@dataclass
class Plan:
    """A version's read plan; URIs are local paths or presigned https URLs."""

    bits: int = 0
    base: list[list[str]] = field(default_factory=list)
    deltas: list[str] = field(default_factory=list)

    @property
    def buckets(self) -> int:
        return 1 << self.bits

    @classmethod
    def from_wire(cls, wire: dict[str, Any]) -> "Plan":
        """The ``dataset`` read plan of a job claim."""
        bits = int(wire.get("bucket_bits") or 0)
        base: list[list[str]] = [[] for _ in range(1 << bits)]
        for f in wire.get("base") or []:
            base[int(f["bucket"])].append(str(f["url"]))
        return cls(bits=bits, base=base, deltas=[str(d["url"]) for d in wire.get("deltas") or []])


def connect(*, memory_limit: str | None = None, temp_dir: str | None = None, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB with bounded memory, spilling to ``temp_dir``."""
    con = duckdb.connect(":memory:")
    limit = memory_limit or os.environ.get("GRAD_DUCKDB_MEMORY_LIMIT")
    if limit:
        con.execute(f"SET memory_limit = '{_safe(limit)}'")
    if temp_dir:
        con.execute(f"SET temp_directory = '{_safe(temp_dir)}'")
    n = threads or int(os.environ.get("GRAD_DUCKDB_THREADS") or 0)
    if n:
        con.execute(f"SET threads = {int(n)}")
    con.execute("SET TimeZone = 'UTC'")  # timestamps and date bounds are UTC
    con.execute("SET preserve_insertion_order = true")
    con.execute("SET enable_progress_bar = false")
    return con


def _safe(text: str) -> str:
    return text.replace("'", "''")


def _lit(uri: str) -> str:
    return f"'{_safe(uri)}'"


# An empty relation with the merged columns' types (a bucket with no base files).
_EMPTY = (
    "SELECT NULL::VARCHAR AS id, NULL::UBIGINT AS id_hash, NULL::TIMESTAMPTZ AS ts, NULL::VARCHAR AS session_id,"
    " NULL::VARCHAR AS source, NULL::VARCHAR[] AS tags, NULL::MAP(VARCHAR, DOUBLE) AS scores,"
    " NULL::MAP(VARCHAR, VARCHAR) AS metadata, NULL::VARCHAR AS score_filter, NULL::VARCHAR AS expected_output,"
    " NULL::VARCHAR AS payload, NULL::VARCHAR AS kind WHERE false"
)


def _hash_filter(bits: int, bucket: int) -> str:
    if bits == 0:
        return "true"
    lo, hi = bucket_range(bucket, bits)
    upper = "" if hi >= 1 << 64 else f" AND id_hash < {hi}::UBIGINT"
    return f"id_hash >= {lo}::UBIGINT{upper}"


def _delta_rows(plan: Plan, bucket: int, scope: tuple[int, int] | None = None) -> str:
    """The delta rows of ``bucket``, or of the narrower hash range ``scope`` (bits, bucket)."""
    where = _hash_filter(*scope) if scope else _hash_filter(plan.bits, bucket)
    parts = [
        f"SELECT id, id_hash, kind, {', '.join(_CONTENT)}, scores, {rank} AS rank, seq, file_row_number AS frow "
        f"FROM read_parquet({_lit(uri)}, file_row_number = true) WHERE {where}"
        for rank, uri in enumerate(plan.deltas)
    ]
    return " UNION ALL ".join(parts)


def _merge_delta_sql(plan: Plan, bucket: int, scope: tuple[int, int] | None = None) -> str:
    """The bucket's delta merged by id: content (with its position), folded facts."""
    order = "rank * 1099511627776 + seq"  # rank * 2^40 + seq: ingestion order
    content = ", ".join(f"{c} := {c}" for c in _CONTENT)
    return f"""
    SELECT id, any_value(id_hash) AS id_hash,
      arg_max(struct_pack({content}, rank := rank, frow := frow, seq := seq), {order}) FILTER (WHERE kind = 'record') AS c,
      max({order}) AS last_ord,
      list_reduce(list(scores ORDER BY {order}) FILTER (WHERE scores IS NOT NULL), (a, b) -> map_concat(a, b)) AS d_scores,
      arg_max(expected_output, {order}) FILTER (WHERE expected_output IS NOT NULL AND expected_output <> 'null') AS d_expected
    FROM ({_delta_rows(plan, bucket, scope)}) GROUP BY id
    """


def _base_rows(files: Sequence[str], where: str = "true") -> str:
    cols = ", ".join(MERGED_COLUMNS)
    return " UNION ALL ".join(
        f"SELECT {cols}, kind, {i} AS ford, file_row_number AS frow FROM read_parquet({_lit(uri)}, file_row_number = true) WHERE {where}"
        for i, uri in enumerate(files)
    )


def _merged_scores(earlier: str, later: str) -> str:
    return f"CASE WHEN {earlier} IS NULL THEN {later} WHEN {later} IS NULL THEN {earlier} ELSE map_concat({earlier}, {later}) END"


def merged_bucket_sql(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, where: str | None = None) -> str:
    """SQL for bucket ``bucket``'s merged, visible rows matching ``where`` (SQL over the merged
    columns), in merged order. Registers the bucket's merged delta as temp table ``grad_delta``."""
    has_delta = bool(plan.deltas)
    files = plan.base[bucket] if bucket < len(plan.base) else []
    if has_delta:
        con.execute(f"CREATE OR REPLACE TEMP TABLE grad_delta AS {_merge_delta_sql(plan, bucket)}")
    pred = f"({where})" if where else "true"
    cols = ", ".join(MERGED_COLUMNS)
    branches: list[str] = []
    if files:
        if has_delta:
            base_merged = f"""
            SELECT b.id, b.id_hash, b.ts, b.session_id, b.source, b.tags,
              {_merged_scores('b.scores', 'd.d_scores')} AS scores, b.metadata, b.score_filter,
              coalesce(d.d_expected, b.expected_output) AS expected_output, b.payload,
              0 AS phase, b.ford AS k1, b.frow AS k2
            FROM ({_base_rows(files)}) b
              LEFT JOIN (SELECT id, c IS NOT NULL AS has_c, d_scores, d_expected FROM grad_delta) d ON d.id = b.id
            WHERE b.kind = 'record' AND d.has_c IS NOT TRUE"""
        else:
            base_merged = f"""
            SELECT {cols}, 0 AS phase, ford AS k1, frow AS k2
            FROM ({_base_rows(files)}) WHERE kind = 'record'"""
        branches.append(f"SELECT * FROM ({base_merged}) WHERE {pred} AND {PASSES}")
    if has_delta:
        # A delta record is read as the delta has it: no base lookup. Score names only the base
        # has are hidden until the next major fold restores the exact merge (docs: "Provisional
        # reads").
        delta_merged = f"""
        SELECT d.id, d.id_hash, struct_extract(d.c, 'ts') AS ts,
          struct_extract(d.c, 'session_id') AS session_id, struct_extract(d.c, 'source') AS source,
          struct_extract(d.c, 'tags') AS tags, d.d_scores AS scores,
          struct_extract(d.c, 'metadata') AS metadata, struct_extract(d.c, 'score_filter') AS score_filter,
          coalesce(d.d_expected, struct_extract(d.c, 'expected_output')) AS expected_output,
          struct_extract(d.c, 'payload') AS payload, 1 AS phase,
          struct_extract(d.c, 'rank') AS k1, struct_extract(d.c, 'frow') AS k2
        FROM grad_delta d WHERE d.c IS NOT NULL"""
        branches.append(f"SELECT * FROM ({delta_merged}) WHERE {pred} AND {PASSES}")
    if not branches:
        return f"SELECT {cols}, 0 AS phase, 0 AS k1, 0 AS k2 FROM ({_EMPTY})"
    return " UNION ALL ".join(branches) + " ORDER BY phase, k1, k2"


def state_bucket_sql(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, scope: tuple[int, int] | None = None) -> str:
    """SQL for bucket ``bucket``'s full merged state, as a compaction stores it: one row per id,
    ``kind = 'update'`` for pending ids, records failing their score filter kept (a later score
    may admit them). Unordered; registers ``grad_delta`` like ``merged_bucket_sql``. ``scope``
    (bits, bucket), a part of ``bucket``'s hash range, limits every row read to that range: a
    split merges each new bucket from its own rows, not the whole parent 64 times."""
    files = plan.base[bucket] if bucket < len(plan.base) else []
    cols = ", ".join(MERGED_COLUMNS)
    where = _hash_filter(*scope) if scope else "true"
    if not plan.deltas:
        return f"SELECT {cols}, kind, 0::BIGINT AS arrival FROM ({_base_rows(files, where) if files else _EMPTY})"
    con.execute(f"CREATE OR REPLACE TEMP TABLE grad_delta AS {_merge_delta_sql(plan, bucket, scope)}")
    base = f"SELECT {cols}, kind FROM ({_base_rows(files, where) if files else _EMPTY})"
    picked = ", ".join(
        f"CASE WHEN d.c IS NOT NULL THEN struct_extract(d.c, '{c}') ELSE b.{c} END AS {c}"
        for c in _CONTENT
        if c != "expected_output"
    )
    b_expected = "CASE WHEN b.expected_output = 'null' THEN NULL ELSE b.expected_output END"
    return f"""
    SELECT coalesce(d.id, b.id) AS id, coalesce(d.id_hash, b.id_hash) AS id_hash, {picked},
      {_merged_scores('b.scores', 'd.d_scores')} AS scores,
      coalesce(d.d_expected, {b_expected},
        CASE WHEN d.c IS NOT NULL THEN struct_extract(d.c, 'expected_output') ELSE b.expected_output END)
        AS expected_output,
      CASE WHEN d.c IS NOT NULL OR b.kind = 'record' THEN 'record' ELSE 'update' END AS kind,
      -- A delta's order: each id at its latest content (or latest update), in arrival order.
      CASE WHEN d.c IS NOT NULL
        THEN struct_extract(d.c, 'rank') * 1099511627776 + struct_extract(d.c, 'seq')
        ELSE d.last_ord END AS arrival
    FROM ({base}) b FULL OUTER JOIN grad_delta d ON d.id = b.id
    """


def write_query(con: duckdb.DuckDBPyConnection, sql: str, path: Any, *, sorted_by_hash: bool, batch_rows: int = 65_536) -> int:
    """Streams ``sql`` (the segment columns) into a segment at ``path`` with pyarrow's writer (zstd,
    page index, bounded row groups), a batch at a time. Returns the rows written."""
    meta = dict(segments.SCHEMA.metadata or {})
    if sorted_by_hash:
        meta[segments.SORTED_KEY.encode()] = b"id_hash"
    schema = segments.SCHEMA.with_metadata(meta)
    rows = 0
    with pq.ParquetWriter(
        path,
        schema,
        compression="zstd",
        compression_level=segments.ZSTD_LEVEL,
        write_statistics=True,
        write_page_index=True,
        data_page_size=segments.DATA_PAGE_BYTES,
        use_dictionary=["kind", "source"],
    ) as writer:
        for batch in con.execute(sql).to_arrow_reader(batch_rows):
            if batch.num_rows == 0:
                continue
            table = pa.Table.from_batches([batch]).select(list(segments.COLUMNS)).cast(schema)
            for group in segments._row_groups(table):
                writer.write_table(group, row_group_size=max(1, group.num_rows))
            rows += batch.num_rows
    return rows


_SEGMENT_SELECT = (
    "SELECT id, id_hash, {seq} AS seq, kind, ts, session_id, source, tags, scores, metadata,"
    " score_filter, expected_output, payload FROM grad_state"
)


def write_base(
    con: duckdb.DuckDBPyConnection,
    plan: Plan,
    bits: int,
    out: Any,
    *,
    buckets: Sequence[int] | None = None,
    max_rows: int = 4_000_000,
) -> dict[int, list[dict[str, Any]]]:
    """Folds ``plan`` into base files at ``bits`` (``>= plan.bits``): for each bucket, files of its
    merged state sorted by ``(ts, id_hash)``, at most ``max_rows`` rows each, written by
    ``out(bucket, ordinal) -> path``. A new bucket reads only its parent bucket. Returns
    ``{bucket: [{path, ordinal, rows, records, min_ts, max_ts}]}``."""
    if bits < plan.bits:
        raise ValueError("bucket bits never shrink")
    written: dict[int, list[dict[str, Any]]] = {}
    for bucket in buckets if buckets is not None else range(1 << bits):
        parent = bucket >> (bits - plan.bits)
        state = state_bucket_sql(con, plan, parent, scope=(bits, bucket))
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE grad_state AS SELECT *, row_number() OVER (ORDER BY ts NULLS FIRST, id_hash) - 1 AS pos"
            f" FROM ({state})"
        )
        total = int(con.execute("SELECT count(*) FROM grad_state").fetchone()[0])  # type: ignore[index]
        files: list[dict[str, Any]] = []
        for ordinal, start in enumerate(range(0, total, max_rows)):
            path = out(bucket, ordinal)
            window = f"pos >= {start} AND pos < {start + max_rows}"
            write_query(
                con,
                _SEGMENT_SELECT.format(seq="0::BIGINT") + f" WHERE {window} ORDER BY pos",
                path,
                sorted_by_hash=False,
            )
            stats = con.execute(
                f"SELECT count(*), count(*) FILTER (WHERE kind = 'record' AND {PASSES}),"
                " epoch_us(min(ts) FILTER (WHERE kind = 'record')), epoch_us(max(ts) FILTER (WHERE kind = 'record'))"
                f" FROM grad_state WHERE {window}"
            ).fetchone()
            assert stats is not None
            files.append({"path": str(path), "ordinal": ordinal, "rows": int(stats[0]), "records": int(stats[1]), "min_ts": stats[2], "max_ts": stats[3]})
        written[bucket] = files
    con.execute("DROP TABLE IF EXISTS grad_state")
    return written


def write_delta(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, path: Any) -> dict[str, Any] | None:
    """Bucket ``bucket``'s merged state of ``plan`` (no base: the delta's own) as one delta file in
    arrival order (each id at its latest content), or None when it has no rows."""
    state = state_bucket_sql(con, plan, bucket)
    con.execute(f"CREATE OR REPLACE TEMP TABLE grad_state AS SELECT *, row_number() OVER (ORDER BY arrival, id_hash) - 1 AS pos FROM ({state})")
    rows = int(con.execute("SELECT count(*) FROM grad_state").fetchone()[0])  # type: ignore[index]
    if rows == 0:
        con.execute("DROP TABLE grad_state")
        return None
    write_query(con, _SEGMENT_SELECT.format(seq="pos") + " ORDER BY pos", path, sorted_by_hash=False)
    stats = con.execute(
        f"SELECT count(*) FILTER (WHERE kind = 'record' AND {PASSES}),"
        " epoch_us(min(ts) FILTER (WHERE kind = 'record')), epoch_us(max(ts) FILTER (WHERE kind = 'record'))"
        " FROM grad_state"
    ).fetchone()
    assert stats is not None
    con.execute("DROP TABLE grad_state")
    return {"path": str(path), "bucket": bucket, "ordinal": 0, "rows": rows, "records": int(stats[0]), "min_ts": stats[1], "max_ts": stats[2]}


def iter_merged(
    con: duckdb.DuckDBPyConnection,
    plan: Plan,
    *,
    where: str | None = None,
    columns: Sequence[str] = MERGED_COLUMNS,
    batch_rows: int = 8192,
    buckets: Sequence[int] | None = None,
) -> Iterator[pa.RecordBatch]:
    """The plan's merged, visible rows (``where`` applied) as Arrow batches, bucket by bucket."""
    cols = ", ".join(columns)
    for bucket in buckets if buckets is not None else range(plan.buckets):
        sql = merged_bucket_sql(con, plan, bucket, where)
        reader = con.execute(f"SELECT {cols} FROM ({sql})").to_arrow_reader(batch_rows)
        for batch in reader:
            if batch.num_rows:
                yield batch


def count(con: duckdb.DuckDBPyConnection, plan: Plan, *, where: str | None = None) -> int:
    """Merged, visible records (``where`` applied)."""
    total = 0
    for bucket in range(plan.buckets):
        sql = merged_bucket_sql(con, plan, bucket, where)
        total += int(con.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0])  # type: ignore[index]
    return total
