"""DuckDB over a dataset version's Parquet segments (docs/DATASET_STORAGE.md).

A version is read through a *plan*: ``bits`` bucket bits, the base files of each bucket (merged:
one row per id, in order) and the delta segments after the base (in ingestion order, rows in
``seq`` order per id). For each bucket the delta is merged first (it is small), then the base
is scanned with filters pushed into it and joined with the delta:

- base rows whose id has no newer content in the delta keep their content and take the delta's
  later scores / expected output;
- delta content rows are read as the delta has them (readers never look up base rows; a major
  fold's state, ``state_bucket_branches``, merges both exactly).

The merge rule (``server/store/src/segments.rs``): per-field last write wins in ingestion
order: the latest ``record`` row's content, per-name latest scores, the latest non-null
``expected_output``. Ids with only updates are pending and never returned; a record with a score
filter is returned once its merged scores pass.

Merged order is the API's (``segments/read.ts``): bucket; base files in order, then delta segments
in order, each id at its latest content row.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import limits, segments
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
    NOT coalesce(json_extract(score_filter, '$.provider_pending') = 'true'::JSON, false)
    AND NOT (coalesce(json_extract(score_filter, '$.has_feedback') = 'true'::JSON, false)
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
    #: The deltas are a version's merged delta files (one row per id), not ingest parts.
    merged: bool = False
    #: Each delta's bucket, when known (a bucket then reads only its own).
    delta_buckets: list[int] | None = None
    #: The deltas carry their own ``rank`` column (``partition_by_bucket``'s files): one file
    #: holds rows of several inputs, in order.
    ranked: bool = False
    # Training restores payloads by physical file position after merging metadata.
    omit_payload: bool = False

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
        deltas = list(wire.get("deltas") or [])
        # A server's plan lists each merged delta with its bucket; deltas without buckets are
        # read as ingest parts (merged by id), which is always correct.
        bucketed = all("bucket" in d for d in deltas)
        return cls(
            bits=bits,
            base=base,
            deltas=[str(d["url"]) for d in deltas],
            merged=bucketed,
            delta_buckets=[int(d["bucket"]) for d in deltas] if bucketed else None,
        )


def _default_memory() -> str:
    """40% of the container's memory limit (the rest is pyarrow's batches and the worker),
    at most 4 GB. Measured: 2M-row folds fit 800 MB with 2 threads at a 1.3 GB peak."""
    limit = limits.memory_limit() or limits.available_memory()
    if not limit:
        return "4GB"
    return f"{max(256, min(4096, int(limit * 0.4) >> 20))}MB"


#: Bytes a bucket's buffer holds before ``partition_by_bucket`` writes it (bounds its memory).
_PARTITION_FLUSH_BYTES = 2 << 20
#: Row groups a bucket file takes before the partition starts that bucket's next file. An open
#: writer keeps every row group's metadata until it closes: without a cap that grew with the
#: input (about 20 MB per million rows; a 94M-row fold passed 2 GiB).
_PARTITION_FILE_GROUPS = 128
#: A partition batch's decoded bytes (from the input's row-group sizes): 16k narrow rows, or
#: 256 rows of 32 KB. A worker holds a few copies of one (decode, cast, sort).
_PARTITION_BATCH_BYTES = 8 << 20
_PARTITION_BATCH_ROWS = (64, 16384)


def _row_bytes(path: str) -> int:
    """A Parquet file's uncompressed bytes per row, from its footer (no data read)."""
    meta = pq.read_metadata(path)
    groups = [meta.row_group(g) for g in range(meta.num_row_groups)]
    rows = sum(g.num_rows for g in groups)
    return max(1, -(-sum(g.total_byte_size for g in groups) // rows)) if rows else 1


def _batch_rows(row_bytes: int) -> int:
    low, high = _PARTITION_BATCH_ROWS
    return max(low, min(high, _PARTITION_BATCH_BYTES // max(1, row_bytes)))


def _worker_bytes(row_bytes: int, bits: int) -> int:
    """A partition worker's memory, about: four copies of a batch, a row group's column chunk
    being read (writers cap row groups at 64 MB), and per bucket a flush buffer, the row that
    crosses it and its open writer's page (~1 MB). Measured: 32 KB rows into 64 buckets,
    one worker, about 350 MB."""
    batch = _batch_rows(row_bytes) * row_bytes
    return 4 * batch + segments.ROW_GROUP_BYTES + (1 << bits) * (_PARTITION_FLUSH_BYTES + row_bytes + (1 << 20))


def partition_workers(inputs: int, bits: int, row_bytes: int = 4096) -> int:
    """Threads for partition_by_bucket: ``GRAD_DATASET_PARTITION_THREADS``, or the CPU quota (at
    most 8), within a quarter of the container's free memory at ``row_bytes`` per row (the
    widest input's), and at most one per input."""
    configured = int(os.environ.get("GRAD_DATASET_PARTITION_THREADS") or 0)
    n = configured or max(1, min(8, int(limits.cpus())))
    free = limits.available_memory()
    if free is not None and not configured:
        n = min(n, max(1, free // 4 // _worker_bytes(row_bytes, bits)))
    return max(1, min(n, inputs))


def partition_by_bucket(
    paths: Sequence[str],
    bits: int,
    out: Path,
    *,
    ranked: bool = True,
    workers: int | None = None,
    consume: bool = False,
    should_stop: Callable[[], bool] = lambda: False,
) -> dict[int, list[str]]:
    """Splits segment files into files per bucket (at ``bits``) in one streaming pass: each input
    is read once, a batch at a time, never once per bucket. Each of ``workers`` threads
    (partition_workers by default) takes a contiguous run of the inputs and writes its own file
    per bucket, so a bucket has up to ``workers`` files. With ``ranked``, each row keeps its
    input's position as a ``rank`` column (ingestion order across inputs and files; read with
    ``Plan(ranked=True)``). Memory per worker: a batch of about 8 MB (sized from each input's
    row-group sizes) plus up to 2 MB per bucket. With ``consume``, each input is deleted once
    read, so the disk never holds all the inputs and all their copies. ``should_stop`` is checked
    between inputs (raising InterruptedError)."""
    out.mkdir(parents=True, exist_ok=True)
    if not paths:
        return {}
    widths = [_row_bytes(p) for p in paths]
    n = max(1, min(workers or partition_workers(len(paths), bits, max(widths)), len(paths)))
    step = -(-len(paths) // n)
    ranked_paths = [(rank, path, width) for rank, (path, width) in enumerate(zip(paths, widths))]
    groups = [(g, ranked_paths[i : i + step]) for g, i in enumerate(range(0, len(paths), step))]

    def run(group: tuple[int, list[tuple[int, str, int]]]) -> dict[int, str]:
        return _partition_group(group[1], bits, out / f"g{group[0]}", ranked, consume, should_stop)

    if len(groups) == 1:
        found = [run(groups[0])]
    else:
        # pyarrow decodes, encodes and compresses without the GIL: the threads run in parallel.
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            found = list(pool.map(run, groups))
    merged: dict[int, list[str]] = {}
    for files in found:
        for bucket, paths in files.items():
            merged.setdefault(bucket, []).extend(paths)
    return dict(sorted(merged.items()))


def _partition_group(
    inputs: list[tuple[int, str, int]], bits: int, out: Path, ranked: bool, consume: bool, should_stop: Callable[[], bool]
) -> dict[int, list[str]]:
    """One worker of partition_by_bucket: (rank, path, bytes per row) inputs into files per
    bucket in ``out``, a new one every ``_PARTITION_FILE_GROUPS`` row groups."""
    out.mkdir(parents=True, exist_ok=True)
    shift = 64 - bits
    writers: dict[int, pq.ParquetWriter] = {}
    groups: dict[int, int] = {}
    files: dict[int, list[str]] = {}
    buffers: dict[int, list[pa.Table]] = {}
    sizes: dict[int, int] = {}

    def flush(bucket: int) -> None:
        if not buffers.get(bucket):
            return
        table = pa.concat_tables(buffers.pop(bucket))
        sizes[bucket] = 0
        if bucket not in writers:
            path = out / f"bucket-{bucket}-{len(files.get(bucket, []))}.parquet"
            # Scratch files read whole by the merge: no statistics (a payload column's min/max
            # alone was KBs per row group, held in memory until the writer closes).
            writers[bucket] = pq.ParquetWriter(path, table.schema, compression="zstd", compression_level=1, write_statistics=False)
            files.setdefault(bucket, []).append(str(path))
            groups[bucket] = 0
        writers[bucket].write_table(table)
        groups[bucket] += 1
        if groups[bucket] >= _PARTITION_FILE_GROUPS:
            writers.pop(bucket).close()

    def add(table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        if bits:
            buckets = pc.shift_right(table.column("id_hash").combine_chunks(), pa.scalar(shift, pa.uint64()))
            # One stable sort (sort_indices is stable), then a slice per run of one bucket: rows
            # keep their order within a bucket. pyarrow only: the reference worker has no numpy.
            order = pc.sort_indices(buckets)
            table = table.take(order)
            runs = pc.run_end_encode(buckets.take(order))
            start, pieces = 0, []
            for end, b in zip(runs.run_ends.to_pylist(), runs.values.to_pylist()):
                pieces.append((int(b), table.slice(start, end - start)))
                start = end
        else:
            pieces = [(0, table)]
        for b, piece in pieces:
            buffers.setdefault(b, []).append(piece)
            sizes[b] = sizes.get(b, 0) + piece.nbytes
            if sizes[b] >= _PARTITION_FLUSH_BYTES:
                flush(b)

    try:
        for rank, path, width in inputs:
            if should_stop():
                raise InterruptedError("stopped")
            # One input open at a time, however many there are, its pages streamed: a base file's
            # row groups (~40 MB of columns each) are never read whole.
            with pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False) as file:
                for batch in file.iter_batches(batch_size=_batch_rows(width), use_threads=False):
                    # Every input (an ingest part, a merged delta, a base file) to the segment
                    # schema (segments.SCHEMA, metadata dropped), so files from different writers mix.
                    table = pa.Table.from_batches([batch]).select(list(segments.COLUMNS)).cast(segments.SCHEMA.remove_metadata())
                    if ranked:
                        table = table.append_column("rank", pa.repeat(pa.scalar(rank, pa.int64()), table.num_rows))
                    add(table)
            if consume:
                Path(path).unlink(missing_ok=True)
        for b in list(buffers):
            flush(b)
    finally:
        for w in writers.values():
            w.close()
    return {b: files[b] for b in sorted(files)}


def connect(*, memory_limit: str | None = None, temp_dir: str | None = None, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB with bounded memory (``GRAD_DUCKDB_MEMORY_LIMIT``; default 40% of the
    container's cgroup memory, at most 4 GB) and threads (``GRAD_DUCKDB_THREADS``; default its CPU
    quota), spilling to ``temp_dir``. Measured: 2M-row folds fit 800 MB / 2 threads."""
    con = duckdb.connect(":memory:")
    limit = memory_limit or os.environ.get("GRAD_DUCKDB_MEMORY_LIMIT") or _default_memory()
    con.execute(f"SET memory_limit = '{_safe(limit)}'")
    if temp_dir:
        con.execute(f"SET temp_directory = '{_safe(temp_dir)}'")
    n = threads or int(os.environ.get("GRAD_DUCKDB_THREADS") or 0) or max(1, int(limits.cpus()))
    if n:
        con.execute(f"SET threads = {int(n)}")
    # Every ordered output sorts explicitly; keeping insertion order would buffer wide rows.
    con.execute("SET TimeZone = 'UTC'")  # timestamps and date bounds are UTC
    con.execute("SET preserve_insertion_order = false")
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


_EMPTY_DELTA = (
    "SELECT NULL::VARCHAR AS id, NULL::UBIGINT AS id_hash, NULL::VARCHAR AS kind, NULL::BIGINT AS seq,"
    " NULL::MAP(VARCHAR, DOUBLE) AS scores, NULL::TIMESTAMPTZ AS ts, NULL::VARCHAR AS session_id,"
    " NULL::VARCHAR AS source, NULL::VARCHAR[] AS tags, NULL::MAP(VARCHAR, VARCHAR) AS metadata,"
    " NULL::VARCHAR AS score_filter, NULL::VARCHAR AS expected_output, NULL::VARCHAR AS payload WHERE false"
)
# The delta's facts a base row needs: never its content.
_NARROW_DELTA = "SELECT id, c IS NOT NULL AS has_c, d_scores, d_expected, last_ord FROM grad_delta"


def _hash_filter(bits: int, bucket: int) -> str:
    if bits == 0:
        return "true"
    lo, hi = bucket_range(bucket, bits)
    upper = "" if hi >= 1 << 64 else f" AND id_hash < {hi}::UBIGINT"
    return f"id_hash >= {lo}::UBIGINT{upper}"


def _segment_scan(uri: str, omit_payload: bool) -> str:
    scan = f"read_parquet({_lit(uri)}, file_row_number = true)"
    return f"(SELECT * REPLACE (NULL::VARCHAR AS payload) FROM {scan})" if omit_payload else scan


def _delta_rows(plan: Plan, bucket: int, columns: str, scope: tuple[int, int] | None = None) -> str:
    """The delta rows of ``bucket`` (``columns`` plus rank, fi and frow), or of the narrower
    hash range ``scope`` (bits, bucket) inside it. ``(fi, frow)`` (the file's index in
    ``plan.deltas``, the row's position in it) names a row: one input's rows can span several
    files (a partition rotates its bucket files), so ``(rank, frow)`` alone repeats."""
    where = _hash_filter(*scope) if scope else _hash_filter(plan.bits, bucket)
    parts = [
        f"SELECT {columns}, {'rank' if plan.ranked else fi} AS rank, {fi} AS fi, file_row_number AS frow "
        f"FROM {_segment_scan(uri, plan.omit_payload)} WHERE {where}"
        for fi, uri in enumerate(plan.deltas)
        if plan.delta_buckets is None or plan.delta_buckets[fi] == bucket
    ]
    if not parts:
        return f"SELECT {columns}, 0 AS rank, 0 AS fi, 0::BIGINT AS frow FROM ({_EMPTY_DELTA})"
    return " UNION ALL ".join(parts)


def _build_delta(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, scope: tuple[int, int] | None = None) -> None:
    """Registers temp table ``grad_delta``: the bucket's delta merged by id, its content (with
    its position) and its folded facts.

    The GROUP BY keeps only narrow state per id (a pointer to the latest content row, scores,
    the latest expected output) in its own table; the content is then joined back by that
    pointer with the narrow table as the build side. An aggregate holding the content itself
    (``arg_max`` of a struct with the payload) can't spill, and needed ~15 KB of RAM per delta
    row (measured)."""
    order = "rank * 1099511627776 + seq"  # rank * 2^40 + seq: ingestion order
    snapshot = "json_extract(score_filter, '$.provider_snapshot') = 'true'::JSON"
    if plan.merged:
        # A version's delta is merged already (one row per id): no aggregate, no join.
        packed = ", ".join(f"{c} := {c}" for c in _CONTENT)
        rows = _delta_rows(plan, bucket, "id, id_hash, kind, seq, scores, " + ", ".join(_CONTENT), scope)
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE grad_delta AS
        SELECT id, id_hash,
          CASE WHEN kind = 'record' THEN struct_pack({packed}, rank := rank, frow := frow, seq := seq) END AS c,
          {order} AS last_ord, scores AS d_scores, coalesce({snapshot}, false) AS snapshot,
          CASE WHEN expected_output IS NOT NULL AND expected_output <> 'null' THEN expected_output END AS d_expected
        FROM ({rows})
        """)
        return
    columns = "id, id_hash, kind, seq, scores, expected_output"
    count_and_snapshots = _delta_rows(plan, bucket, "score_filter", scope)
    total, has_snapshots = con.execute(
        f"SELECT count(*), coalesce(bool_or({snapshot}), false) FROM ({count_and_snapshots})"
    ).fetchone()  # type: ignore[misc]
    if has_snapshots:
        columns += ", score_filter"
    # The per-id aggregate runs over hash sub-ranges of at most about SORT_CHUNK_ROWS rows each
    # (its ordered score lists don't spill: measured, 1M ids failed at 800 MB / 2 threads).
    split = 0
    while total >> split > SORT_CHUNK_ROWS:
        split += 1
    bits, at = scope if scope else (plan.bits, bucket)
    for sub in range(1 << split):
        narrow = _delta_rows(plan, bucket, columns, (bits + split, (at << split) | sub) if split else scope)
        if has_snapshots:
            narrow = f"SELECT *, max({order}) FILTER (WHERE {snapshot}) OVER (PARTITION BY id) AS snapshot_ord FROM ({narrow})"
        after_snapshot = f"AND {order} >= coalesce(snapshot_ord, -1)" if has_snapshots else ""
        snapshot_exists = "max(snapshot_ord) IS NOT NULL" if has_snapshots else "false"
        verb = "CREATE OR REPLACE TEMP TABLE grad_facts AS" if sub == 0 else "INSERT INTO grad_facts"
        con.execute(f"""
        {verb}
        SELECT id, any_value(id_hash) AS id_hash,
          arg_max(struct_pack(rank := rank, fi := fi, frow := frow, seq := seq), {order}) FILTER (WHERE kind = 'record') AS ptr,
          max({order}) AS last_ord,
          {snapshot_exists} AS snapshot,
          list_reduce(list(scores ORDER BY {order}) FILTER (WHERE scores IS NOT NULL {after_snapshot}), (a, b) -> map_concat(a, b)) AS d_scores,
          arg_max(expected_output, {order}) FILTER (WHERE expected_output IS NOT NULL AND expected_output <> 'null' {after_snapshot}) AS d_expected
        FROM ({narrow}) GROUP BY id
        """)
    wide = _delta_rows(plan, bucket, ", ".join(_CONTENT), scope)
    content = ", ".join(f"{c} := w.{c}" for c in _CONTENT)
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE grad_delta AS
    SELECT f.id, f.id_hash, struct_pack({content}, rank := f.ptr.rank, frow := f.ptr.frow, seq := f.ptr.seq) AS c,
      f.last_ord, f.d_scores, f.snapshot, f.d_expected
    FROM ({wide}) w JOIN grad_facts f ON w.fi = f.ptr.fi AND w.frow = f.ptr.frow
    UNION ALL
    SELECT f.id, f.id_hash, NULL AS c, f.last_ord, f.d_scores, f.snapshot, f.d_expected FROM grad_facts f WHERE f.ptr IS NULL
    """)
    con.execute("DROP TABLE grad_facts")


def _base_rows(files: Sequence[str], where: str = "true", *, omit_payload: bool = False) -> str:
    cols = ", ".join(MERGED_COLUMNS)
    return " UNION ALL ".join(
        f"SELECT {cols}, kind, {i} AS ford, file_row_number AS frow FROM {_segment_scan(uri, omit_payload)} WHERE {where}"
        for i, uri in enumerate(files)
    )


def _merged_scores(earlier: str, later: str) -> str:
    return f"CASE WHEN {earlier} IS NULL THEN {later} WHEN {later} IS NULL THEN {earlier} ELSE map_concat({earlier}, {later}) END"


def _carried_score_filter() -> str:
    rule = "struct_extract(d.c, 'score_filter')"
    # A later content row without a rule (a push) still carries the snapshot marker.
    return f"""CASE WHEN d.snapshot THEN
      json_merge_patch(coalesce({rule}, '{{}}'), '{{"provider_snapshot":true}}'::JSON)::VARCHAR
      ELSE {rule} END"""


def merged_bucket_branches(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, where: str | None = None) -> list[str]:
    """SQL for bucket ``bucket``'s merged, visible rows matching ``where`` (SQL over the merged
    columns), in merged order. Registers the bucket's merged delta as temp table ``grad_delta``."""
    has_delta = bool(plan.deltas)
    files = plan.base[bucket] if bucket < len(plan.base) else []
    if has_delta:
        _build_delta(con, plan, bucket)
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
            FROM ({_base_rows(files, omit_payload=plan.omit_payload)}) b LEFT JOIN ({_NARROW_DELTA}) d ON d.id = b.id
            WHERE b.kind = 'record' AND d.has_c IS NOT TRUE"""
        else:
            base_merged = f"""
            SELECT {cols}, 0 AS phase, ford AS k1, frow AS k2
            FROM ({_base_rows(files, omit_payload=plan.omit_payload)}) WHERE kind = 'record'"""
        branches.append(f"SELECT * FROM ({base_merged}) WHERE {pred} AND {PASSES}")
    if has_delta:
        # A delta record is read as the delta has it: no base lookup. Score names only the base
        # has are hidden until the next major fold restores the exact merge (docs: "Provisional
        # reads").
        delta_merged = f"""
        SELECT d.id, d.id_hash, struct_extract(d.c, 'ts') AS ts,
          struct_extract(d.c, 'session_id') AS session_id, struct_extract(d.c, 'source') AS source,
          struct_extract(d.c, 'tags') AS tags, d.d_scores AS scores,
          struct_extract(d.c, 'metadata') AS metadata, {_carried_score_filter()} AS score_filter,
          coalesce(d.d_expected, struct_extract(d.c, 'expected_output')) AS expected_output,
          struct_extract(d.c, 'payload') AS payload, 1 AS phase,
          struct_extract(d.c, 'rank') AS k1, struct_extract(d.c, 'frow') AS k2
        FROM grad_delta d WHERE d.c IS NOT NULL"""
        branches.append(f"SELECT * FROM ({delta_merged}) WHERE {pred} AND {PASSES}")
    if not branches:
        return [f"SELECT {cols}, 0 AS phase, 0 AS k1, 0::BIGINT AS k2 FROM ({_EMPTY})"]
    return branches


def state_bucket_branches(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, scope: tuple[int, int] | None = None) -> list[str]:
    """SQL for bucket ``bucket``'s full merged state, as a compaction stores it: one row per id,
    ``kind = 'update'`` for pending ids, records failing their score filter kept (a later score
    may admit them). Unordered; registers ``grad_delta`` like ``merged_bucket_branches``.

    Base rows join only narrow delta facts, and delta rows only the narrow base facts of their
    ids: no join holds payloads on both sides. ``scope`` (bits, bucket), a part of ``bucket``'s
    hash range, limits every row read to that range: a split merges each new bucket from its
    own rows, not the whole parent 64 times."""
    files = plan.base[bucket] if bucket < len(plan.base) else []
    cols = ", ".join(MERGED_COLUMNS)
    where = _hash_filter(*scope) if scope else "true"
    if not plan.deltas:
        return [f"SELECT {cols}, kind, 0::BIGINT AS arrival FROM ({_base_rows(files, where) if files else _EMPTY})"]
    _build_delta(con, plan, bucket, scope)
    picked = ", ".join(
        f"{_carried_score_filter() if c == 'score_filter' else f'struct_extract(d.c, {c!r})'} AS {c}"
        for c in _CONTENT if c != "expected_output"
    )
    arrival = "CASE WHEN d.c IS NOT NULL THEN struct_extract(d.c, 'rank') * 1099511627776 + struct_extract(d.c, 'seq') ELSE d.last_ord END"
    if not files:
        return [f"""
        SELECT d.id, d.id_hash, {picked}, d.d_scores AS scores,
          coalesce(d.d_expected, struct_extract(d.c, 'expected_output')) AS expected_output,
          CASE WHEN d.c IS NOT NULL THEN 'record' ELSE 'update' END AS kind, {arrival} AS arrival
        FROM grad_delta d
        """]
    base = f"SELECT {cols}, kind FROM ({_base_rows(files, where)})"
    kept = ", ".join(f"b.{c}" for c in _CONTENT if c != "expected_output")
    unnull = "CASE WHEN {e} = 'null' THEN NULL ELSE {e} END"
    # Base ids that only the delta's updates touch keep their base row (branch 1).
    updated_in_base = f"SELECT id FROM ({base}) WHERE id IN (SELECT id FROM grad_delta WHERE c IS NULL)"
    return [f"""
    SELECT b.id, b.id_hash, {kept}, {_merged_scores('b.scores', 'd.d_scores')} AS scores,
      coalesce(d.d_expected, {unnull.format(e='b.expected_output')}, b.expected_output) AS expected_output,
      b.kind AS kind, d.last_ord AS arrival
    FROM ({base}) b LEFT JOIN ({_NARROW_DELTA}) d ON d.id = b.id
    WHERE d.has_c IS NOT TRUE
    """, f"""
    SELECT d.id, d.id_hash, {picked},
      CASE WHEN d.snapshot THEN d.d_scores ELSE {_merged_scores('p.scores', 'd.d_scores')} END AS scores,
      coalesce(d.d_expected, CASE WHEN NOT d.snapshot THEN {unnull.format(e='p.expected_output')} END,
        struct_extract(d.c, 'expected_output')) AS expected_output,
      CASE WHEN d.c IS NOT NULL THEN 'record' ELSE 'update' END AS kind, {arrival} AS arrival
    FROM grad_delta d
      LEFT JOIN (SELECT id, scores, expected_output FROM ({base}) WHERE id IN (SELECT id FROM grad_delta WHERE c IS NOT NULL)) p
      ON p.id = d.id
    WHERE d.c IS NOT NULL OR d.id NOT IN ({updated_in_base})
    """]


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


def materialize(con: duckdb.DuckDBPyConnection, table: str, branches: Sequence[str], where: str | None = None) -> None:
    """Temp table ``table`` of the branches' rows, one branch at a time: DuckDB runs a UNION
    ALL's branches together, which doubles their joins' memory."""
    filtered = f" WHERE {where}" if where else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS SELECT * FROM ({branches[0]}){filtered}")
    for branch in branches[1:]:
        con.execute(f"INSERT INTO {table} SELECT * FROM ({branch}){filtered}")


#: The most rows one DuckDB sort holds. A sort of wide rows (payloads) doesn't spill in DuckDB
#: 1.5: measured, 2 GB / 4 threads sorted 1M trace rows and failed at 2M. Bigger inputs are
#: sorted in chunks (``sorted_sqls``).
SORT_CHUNK_ROWS = int(os.environ.get("GRAD_DUCKDB_SORT_CHUNK_ROWS") or 250_000)
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1


def _temp_dir(con: duckdb.DuckDBPyConnection) -> str | None:
    try:
        value = con.execute("SELECT current_setting('temp_directory')").fetchone()
    except duckdb.Error:
        return None
    return str(value[0]) if value and value[0] else None


def sorted_sqls(con: duckdb.DuckDBPyConnection, table: str, k1: str, k2: str, columns: str) -> Iterator[str]:
    """Queries that, run in order, return ``columns`` of table ``table`` sorted by ``(k1, k2)``
    (BIGINT and UBIGINT expressions over its columns, never NULL, unique together), each
    sorting at most about ``SORT_CHUNK_ROWS`` rows. A bigger table is split by a narrow window
    over the keys into chunk files (one streaming pass), which are sorted one at a time."""
    total = int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])  # type: ignore[index]
    if total <= SORT_CHUNK_ROWS:
        yield f"SELECT {columns} FROM {table} ORDER BY {k1}, {k2}"
        return
    edges = con.execute(
        f"SELECT a, b FROM (SELECT a, b, row_number() OVER (ORDER BY a, b) AS rn FROM (SELECT {k1} AS a, {k2} AS b FROM {table}))"
        f" WHERE rn % {SORT_CHUNK_ROWS} = 0 ORDER BY rn"
    ).fetchall()
    case = " ".join(f"WHEN a < {a} OR (a = {a} AND b <= {b}::UBIGINT) THEN {i}" for i, (a, b) in enumerate(edges))
    spill = _temp_dir(con)
    if spill:
        os.makedirs(spill, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="grad-sort-", dir=spill))
    try:
        writers: dict[int, pq.ParquetWriter] = {}
        sql = f"SELECT *, CASE {case} ELSE {len(edges)} END AS grad_chunk FROM (SELECT *, {k1} AS a, {k2} AS b FROM {table})"
        for batch in con.execute(sql).to_arrow_reader(16_384):
            chunk_ids = batch.column(batch.schema.get_field_index("grad_chunk"))
            for c in pc.unique(chunk_ids).to_pylist():
                part = pa.Table.from_batches([batch.filter(pc.equal(chunk_ids, c))]).drop_columns(["grad_chunk"])
                if c not in writers:
                    writers[c] = pq.ParquetWriter(tmp / f"chunk-{c}.parquet", part.schema, compression="lz4")
                writers[c].write_table(part)
        for w in writers.values():
            w.close()
        for c in sorted(writers):
            yield f"SELECT {columns} FROM read_parquet({_lit(str(tmp / f'chunk-{c}.parquet'))}) ORDER BY a, b"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_sorted(
    con: duckdb.DuckDBPyConnection,
    sqls: Iterable[str],
    out: Callable[[int], Any],
    *,
    max_rows: int | None,
    number_seq: bool,
    batch_rows: int = 16_384,
) -> list[dict[str, Any]]:
    """Streams ``sqls``' rows in turn (the segment columns plus ``_visible``, in file order) into files
    ``out(0)``, ``out(1)``, ... of at most ``max_rows`` rows. ``number_seq`` numbers ``seq`` by
    position. Stats come from the stream, so nothing re-reads the files or windows the rows."""
    schema = segments.SCHEMA
    seq_at = list(segments.COLUMNS).index("seq")
    files: list[dict[str, Any]] = []
    writer: pq.ParquetWriter | None = None
    cur: dict[str, Any] = {}
    pos = 0

    def close() -> None:
        nonlocal writer
        if writer is not None:
            writer.close()
            files.append(cur.copy())
            writer = None

    for batch in (b for sql in sqls for b in con.execute(sql).to_arrow_reader(batch_rows)):
        offset = 0
        while offset < batch.num_rows:
            if writer is None or (max_rows is not None and cur["rows"] >= max_rows):
                close()
                path = out(len(files))
                writer = pq.ParquetWriter(
                    path,
                    schema,
                    compression="zstd",
                    compression_level=segments.ZSTD_LEVEL,
                    write_statistics=True,
                    write_page_index=True,
                    data_page_size=segments.DATA_PAGE_BYTES,
                    use_dictionary=["kind", "source"],
                )
                cur.clear()
                cur.update({"path": str(path), "ordinal": len(files), "rows": 0, "records": 0, "min_ts": None, "max_ts": None})
            room = batch.num_rows - offset if max_rows is None else min(batch.num_rows - offset, max_rows - cur["rows"])
            table = pa.Table.from_batches([batch.slice(offset, room)])
            cur["records"] += int(pc.sum(table.column("_visible")).as_py() or 0)
            ts = pc.filter(table.column("ts"), pc.equal(table.column("kind"), "record"))
            if len(ts) and ts.null_count < len(ts):
                lo, hi = pc.min_max(ts).values()
                lo_us, hi_us = lo.cast(pa.int64()).as_py(), hi.cast(pa.int64()).as_py()
                cur["min_ts"] = lo_us if cur["min_ts"] is None else min(cur["min_ts"], lo_us)
                cur["max_ts"] = hi_us if cur["max_ts"] is None else max(cur["max_ts"], hi_us)
            table = table.select(list(segments.COLUMNS))
            if number_seq:
                table = table.set_column(seq_at, "seq", pa.array(range(pos, pos + room), pa.int64()))
            table = table.cast(schema)
            for group in segments._row_groups(table):
                writer.write_table(group, row_group_size=max(1, group.num_rows))
            cur["rows"] += room
            pos += room
            offset += room
    close()
    return files


_STATE_COLUMNS = (
    "id, id_hash, 0::BIGINT AS seq, kind, ts, session_id, source, tags, scores, metadata,"
    " score_filter, expected_output, payload, (kind = 'record' AND " + PASSES + ") AS _visible"
)
_TS_KEY = f"coalesce(epoch_us(ts), {_I64_MIN})"  # NULLS FIRST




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
        materialize(con, "grad_state", state_bucket_branches(con, plan, parent, scope=(bits, bucket)))
        written[bucket] = _write_sorted(
            con,
            sorted_sqls(con, "grad_state", _TS_KEY, "id_hash", _STATE_COLUMNS),
            lambda ordinal, b=bucket: out(b, ordinal),
            max_rows=max_rows,
            number_seq=False,
        )
    con.execute("DROP TABLE IF EXISTS grad_state")
    return written


def write_delta(con: duckdb.DuckDBPyConnection, plan: Plan, bucket: int, path: Any) -> dict[str, Any] | None:
    """Bucket ``bucket``'s merged state of ``plan`` (no base: the delta's own) as one delta file in
    arrival order (each id at its latest content), or None when it has no rows."""
    materialize(con, "grad_state", state_bucket_branches(con, plan, bucket))
    arrival = f"coalesce(arrival, {_I64_MAX})"
    files = _write_sorted(con, sorted_sqls(con, "grad_state", arrival, "id_hash", _STATE_COLUMNS), lambda _ordinal: path, max_rows=None, number_seq=True)
    con.execute("DROP TABLE grad_state")
    if not files:
        return None
    return {**files[0], "bucket": bucket, "ordinal": 0}


_TRAINING_SCHEMA = pa.schema([segments.SCHEMA.field(k) for k in MERGED_COLUMNS] + [pa.field("group_id", pa.string())])
TRAINING_COLUMNS = (*MERGED_COLUMNS, "json_extract_string(payload, '$.group_id') AS group_id")


def _training_file(path: str, columns: list[str] | None = None) -> Iterator[pa.RecordBatch]:
    try:
        with pq.ParquetFile(path) as file:
            for group in range(file.num_row_groups):
                yield from file.iter_batches(batch_size=8192, row_groups=[group], columns=columns, use_threads=False)
    except OSError as exc:
        # Arrow can report malformed Thrift metadata as OSError. Let the worker
        # hand the attempt back, just as for DuckDB's corrupt segment errors.
        raise pa.ArrowInvalid("Could not read the downloaded training segment") from exc


def _training_merge(con: duckdb.DuckDBPyConnection, plan: Plan) -> Iterator[pa.RecordBatch]:
    """Merge only metadata. Within a bucket (phase, k1, k2) is already in
    file and physical row order, so restoring payloads needs a forward scan."""
    narrow = replace(plan, omit_payload=True)
    columns = (*MERGED_COLUMNS, "phase", "k1", "k2")
    for bucket in range(plan.buckets):
        current = None
        stream: Iterator[pa.RecordBatch] = iter(())
        end = 0
        block = None
        for batch in iter_merged(con, narrow, columns=columns, buckets=[bucket]):
            files = list(zip(batch.column("phase").to_pylist(), batch.column("k1").to_pylist()))
            offsets = batch.column("k2").to_pylist()
            start = 0
            while start < batch.num_rows:
                if files[start] != current:
                    current = files[start]
                    phase, ordinal = current
                    path = plan.deltas[ordinal] if phase else plan.base[bucket][ordinal]
                    stream = _training_file(path, ["payload"])
                    end = 0
                while offsets[start] >= end:
                    block = next(stream, None)
                    if block is None:
                        raise pa.ArrowInvalid("Missing training payload row")
                    end += block.num_rows
                assert block is not None
                stop = start + 1
                while stop < batch.num_rows and files[stop] == current and offsets[stop] < end:
                    stop += 1
                base = end - block.num_rows
                payload = block.column(0).take(pa.array([i - base for i in offsets[start:stop]], type=pa.int64())).cast(pa.string())
                rows = batch.slice(start, stop - start).select(list(MERGED_COLUMNS))
                yield rows.set_column(rows.schema.get_field_index("payload"), "payload", payload)
                start = stop


def _training_groups(batches: Iterable[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
    """Pack small file slices for group-id extraction without collecting a full image dataset."""
    pending: list[pa.RecordBatch] = []
    size = rows = 0
    for batch in batches:
        if pending and (rows + batch.num_rows > 8192 or size + batch.nbytes > segments.ROW_GROUP_BYTES):
            yield from pa.Table.from_batches(pending).combine_chunks().to_batches()
            pending.clear()
            size = rows = 0
        # A tiny selection may otherwise pin the parent metadata batch.
        pending.append(batch.take(pa.array(range(batch.num_rows))) if batch.num_rows < 128 else batch)
        rows += batch.num_rows
        size += batch.nbytes
    if pending:
        yield from pa.Table.from_batches(pending).combine_chunks().to_batches()


def training_batches(con: duckdb.DuckDBPyConnection, plan: Plan) -> Iterator[pa.RecordBatch]:
    """Stream ordered, folded files directly when no base/delta reconciliation is needed."""
    if not plan.merged or plan.delta_buckets is None or not plan.deltas or any(plan.base):
        if plan.ranked or (not plan.deltas and not any(plan.base)):
            yield from iter_merged(con, plan, columns=TRAINING_COLUMNS)
            return
        with con.cursor() as reader:
            for rows in _training_groups(_training_merge(con, plan)):
                reader.register("grad_training_rows", rows.append_column("pos", pa.array(range(rows.num_rows))))
                groups = reader.execute(
                    "SELECT json_extract_string(payload, '$.group_id') FROM grad_training_rows ORDER BY pos"
                ).to_arrow_table()
                yield rows.append_column("group_id", groups.column(0).combine_chunks()).cast(_TRAINING_SCHEMA)
        return

    # A folded delta has one row per id in file order. Keep the bucket and file
    # order of merged_bucket_branches and filter pending updates and hidden rows.
    # Only sort positions, never the inline payload. Each file is closed before
    # opening the next and record batches never span Parquet row groups.
    for bucket, path in sorted(zip(plan.delta_buckets, plan.deltas), key=lambda pair: pair[0]):
        for batch in _training_file(path):
            source = batch.append_column("pos", pa.array(range(batch.num_rows), type=pa.int64()))
            con.register("grad_training_batch", source)
            try:
                selected = con.execute(f"""
                    SELECT pos, json_extract_string(payload, '$.group_id') AS group_id
                    FROM (SELECT * REPLACE (nullif(expected_output, 'null') AS expected_output)
                          FROM grad_training_batch)
                    WHERE kind = 'record' AND {_hash_filter(plan.bits, bucket)} AND {PASSES}
                    ORDER BY pos
                """).to_arrow_table()
            finally:
                con.unregister("grad_training_batch")
            if not selected.num_rows:
                continue
            rows = batch.select(list(MERGED_COLUMNS)).take(selected["pos"].combine_chunks())
            expected = rows.column("expected_output")
            rows = rows.set_column(
                rows.schema.get_field_index("expected_output"), "expected_output", pc.if_else(pc.equal(expected, "null"), None, expected)
            )
            yield rows.append_column("group_id", selected["group_id"].combine_chunks()).cast(_TRAINING_SCHEMA)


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
        materialize(con, "grad_merged", merged_bucket_branches(con, plan, bucket, where))
        # Merged order (phase, file or rank, row) as one key: phase << 61 | k1 << 40 | k2.
        key = "(phase::BIGINT << 61) + (k1::BIGINT << 40) + k2::BIGINT"
        for chunk in sorted_sqls(con, "grad_merged", key, "0::UBIGINT", cols):
            for batch in con.execute(chunk).to_arrow_reader(batch_rows):
                if batch.num_rows:
                    yield batch
        con.execute("DROP TABLE grad_merged")


def count(con: duckdb.DuckDBPyConnection, plan: Plan, *, where: str | None = None) -> int:
    """Merged, visible records (``where`` applied)."""
    total = 0
    for bucket in range(plan.buckets):
        for branch in merged_bucket_branches(con, plan, bucket, where):
            total += int(con.execute(f"SELECT count(*) FROM ({branch})").fetchone()[0])  # type: ignore[index]
    return total
