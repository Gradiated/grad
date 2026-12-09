"""Dataset jobs (docs/DATASET_STORAGE.md): the fold that makes a dataset's new versions readable.

This is the one place that merges ingest parts. A claim's ``dataset_job`` holds the dataset's
latest ready state (its base files per bucket and its delta files) and the ingest parts
committed since, all as presigned URLs.

- **minor**: the delta and the parts fold into a new delta: one row per id, ``id_hash``-sorted,
  one file per bucket. The base is untouched.
- **major**: the base, the delta and the parts fold into a new base at ``bucket_bits``: per
  bucket, files sorted by ``(ts, id_hash)``. A bucket that no delta row or part touches keeps its
  files (the server reuses them), unless the bucket bits grew.

Each output file is uploaded with a ``records`` ticket and listed in ``/complete``'s ``fold``:
the server records the fold and marks the version ready, so readers only ever overlay one delta
on a base.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import dataset_sql, segments

log = logging.getLogger(__name__)

Download = Callable[[str, Path], None]
Upload = Callable[[Path, str, int], str]  # (path, sha256, size) -> upload_id


@dataclass
class FoldResult:
    payload: dict[str, Any]
    rows_in: int
    seconds: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(micros: Any) -> str | None:
    if micros is None:
        return None
    return datetime.fromtimestamp(int(micros) / 1e6, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _fetch(refs: list[dict[str, Any]], into: Path, download: Download, prefix: str) -> list[dict[str, Any]]:
    """Downloads ``refs`` and returns them with a local ``path`` (``<prefix>-<i>.parquet``)."""
    out = []
    for i, ref in enumerate(refs):
        path = into / f"{prefix}-{i}.parquet"
        download(str(ref["url"]), path)
        out.append({**ref, "path": str(path)})
    return out


Progress = Callable[[dict[str, Any]], None]

#: A fold partitions into at most 2^PARTITION_BITS groups of buckets (see run_fold).
PARTITION_BITS = 6


def run_fold(
    spec: dict[str, Any],
    workdir: Path,
    *,
    download: Download,
    upload: Upload,
    should_stop: Callable[[], bool] = lambda: False,
    memory_limit: str | None = None,
    resign: Callable[[], dict[str, Any]] | None = None,
    progress: Progress = lambda _event: None,
) -> FoldResult:
    """Runs a fold job and returns the ``fold`` result for ``/complete``. ``resign`` returns the
    fold's input plan freshly signed (``GET /v1/trainer-jobs/{id}/dataset``): a major fold that
    runs longer than the credentials that signed its base URLs asks for new ones. ``progress``
    receives each step (``downloaded``, ``partitioned``, ``bucket`` with ``done``/``total``), so a
    long fold shows it is moving."""
    started = time.monotonic()
    inputs = workdir / "inputs"
    outputs = workdir / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    # The delta and parts (bounded by the delta cap) come first; a major fold then takes the
    # base one input bucket at a time: download, write, upload, delete. Disk holds the changes
    # plus one input bucket and its output, never the whole base. A split partitions that
    # bucket into its children's files, deleting each base file once read: about one copy of
    # the bucket (plus at most one base file) at a time.
    base_refs = list(spec.get("base") or [])
    delta = _fetch(list(spec.get("delta") or []), inputs, download, "delta")
    parts = _fetch(list(spec.get("parts") or []), inputs, download, "part")
    progress({"step": "downloaded", "inputs": len(delta) + len(parts), "seconds": round(time.monotonic() - started, 1)})
    bits_in = int(spec.get("input_bucket_bits") or 0)
    bits = int(spec.get("bucket_bits") or 0)
    mode = str(spec["mode"])
    max_rows = int(spec.get("max_file_rows") or 4_000_000)
    rows_in = sum(int(r.get("rows") or 0) for r in [*base_refs, *delta, *parts])

    # Ingestion order: the delta (already merged) first, then the parts in order.
    changes = [d["path"] for d in delta] + [p["path"] for p in parts]
    listed: list[dict[str, Any]] = []

    def ship(f: dict[str, Any], bucket: int) -> None:
        path = Path(f["path"])
        sha = _sha256(path)
        upload_id = upload(path, sha, path.stat().st_size)
        listed.append(
            {
                "upload_id": upload_id,
                "bucket": bucket,
                "ordinal": int(f.get("ordinal", 0)),
                "rows": int(f["rows"]),
                "records": int(f["records"]),
                "min_ts": _iso(f.get("min_ts")),
                "max_ts": _iso(f.get("max_ts")),
            }
        )
        path.unlink(missing_ok=True)

    def connect() -> duckdb.DuckDBPyConnection:
        return dataset_sql.connect(temp_dir=str(workdir / "duckdb-tmp"), memory_limit=memory_limit)

    # A fresh connection per bucket: one kept across buckets held memory outside DuckDB's limit
    # that grew bucket after bucket (measured +270 MB over 12 buckets; flat when reconnected).
    con = connect()

    def fresh() -> duckdb.DuckDBPyConnection:
        nonlocal con
        con.close()
        con = connect()
        return con

    rewritten: list[int] = []
    try:
        # One pass puts every change row in its output bucket's file: each input is read once,
        # and each bucket's merge reads only its own rows (not every input once per bucket).
        # Each input is deleted once read, so the disk holds about one copy of the changes.
        # At most 64 groups (the top PARTITION_BITS of the output bits): a dataset of 256 or
        # 1,024 buckets partitions into 64 groups, and each bucket's merge keeps its own hash
        # range of its group's files. The pass's writers and buffers never grow with the
        # bucket count.
        pbits = min(bits, PARTITION_BITS)
        by_group = dataset_sql.partition_by_bucket(changes, pbits, inputs / "changes", consume=True, should_stop=should_stop)
        progress({"step": "partitioned", "groups": len(by_group), "seconds": round(time.monotonic() - started, 1)})

        def group_of(bucket: int) -> int:
            return bucket >> (bits - pbits)

        def children_of(group: int) -> range:
            return range(group << (bits - pbits), (group + 1) << (bits - pbits))

        def done_with(bucket: int) -> None:
            """Deletes a group's change files after its last bucket."""
            if bucket == children_of(group_of(bucket))[-1]:
                for changed in by_group.get(group_of(bucket), []):
                    Path(changed).unlink(missing_ok=True)

        def plan_of(bucket: int, base_files: list[str]) -> dataset_sql.Plan:
            base_at = [[] for _ in range(1 << bits)]
            base_at[bucket] = base_files
            own = by_group.get(group_of(bucket), [])
            return dataset_sql.Plan(bits=bits, base=base_at, deltas=own, ranked=True)

        if mode == "minor":
            delta_rows = 0
            visible = 0
            minor_buckets = [b for g in sorted(by_group) for b in children_of(g)]
            for done, bucket in enumerate(minor_buckets, start=1):
                if should_stop():
                    raise InterruptedError("stopped")
                written = dataset_sql.write_delta(fresh(), plan_of(bucket, []), bucket, outputs / f"delta-{bucket}.parquet")
                if written:
                    delta_rows += written["rows"]
                    visible += written["records"]
                    ship(written, bucket)
                done_with(bucket)
                progress({"step": "bucket", "done": done, "total": len(minor_buckets), "rows_out": delta_rows,
                          "seconds": round(time.monotonic() - started, 1)})
            # A minor fold never reads the base, so its count is an upper bound (exact without
            # a base), exact again at the next major fold: the base's visible records, the
            # delta's, and as many base rows (hidden by a score filter, or pending) as the
            # delta has rows that could admit them.
            base_records = int(spec.get("base_records") or 0)
            hidden = max(0, int(spec.get("base_rows") or 0) - base_records)
            records = base_records + visible + min(delta_rows - visible, hidden)
            kind = "delta"
        else:
            # Every bucket of a group with changes (at most 64 groups: past 64 buckets a group's
            # untouched children are rewritten too), or all of them in a split or a first base.
            touched = {b for g in by_group for b in children_of(g)} if bits == bits_in and base_refs else set(range(1 << bits))
            records = 0
            by_parent: dict[int, list[int]] = {}
            for bucket in sorted(touched):
                by_parent.setdefault(bucket >> (bits - bits_in), []).append(bucket)
            for parent, children in sorted(by_parent.items()):
                if should_stop():
                    raise InterruptedError("stopped")
                held = inputs / f"base-{parent}"
                held.mkdir(parents=True, exist_ok=True)
                try:
                    local = _fetch([r for r in base_refs if int(r["bucket"]) == parent], held, download, "base")
                except Exception as exc:
                    if resign is None or getattr(exc, "status", None) != 403:
                        raise
                    # The base URLs outlived their credentials: sign them again, retry this bucket.
                    before = sum(1 for r in base_refs if int(r["bucket"]) == parent)
                    base_refs = list(resign().get("base") or [])
                    after = [r for r in base_refs if int(r["bucket"]) == parent]
                    if len(after) != before:
                        raise RuntimeError(f"bucket {parent} lists {len(after)} base files after signing again, not {before}") from exc
                    shutil.rmtree(held, ignore_errors=True)
                    held.mkdir(parents=True, exist_ok=True)
                    local = _fetch(after, held, download, "base")
                paths = [f["path"] for f in local]
                if bits > bits_in and paths:
                    # A split: the parent's base into its children's groups (at most 64), in one
                    # pass too; each child keeps its own hash range of its group's files.
                    gbits = min(bits, bits_in + PARTITION_BITS)
                    split = dataset_sql.partition_by_bucket(paths, gbits, held / "split", ranked=False, consume=True, should_stop=should_stop)
                    base_of = {b: split.get(b >> (bits - gbits), []) for b in children}
                else:
                    base_of = {parent: paths}
                for bucket in children:
                    if should_stop():
                        raise InterruptedError("stopped")
                    for f in dataset_sql.write_base(
                        fresh(),
                        plan_of(bucket, base_of.get(bucket, [])),
                        bits,
                        lambda b, o: outputs / f"base-{b}-{o}.parquet",
                        buckets=[bucket],
                        max_rows=max_rows,
                    ).get(bucket, []):
                        records += int(f["records"])
                        ship(f, bucket)
                    rewritten.append(bucket)
                    done_with(bucket)
                    progress({"step": "bucket", "done": len(rewritten), "total": len(touched), "records_out": records,
                              "seconds": round(time.monotonic() - started, 1)})
                shutil.rmtree(held, ignore_errors=True)
            records += _kept_records(spec, touched)
            delta_rows = 0
            kind = "base"
    finally:
        con.close()

    shutil.rmtree(inputs, ignore_errors=True)
    return FoldResult(
        payload={
            "kind": kind,
            "bucket_bits": bits,
            "files": listed,
            "rewritten": sorted(rewritten),
            "rows": delta_rows,
            "records": int(records),
        },
        rows_in=rows_in,
        seconds=time.monotonic() - started,
    )


def _kept_records(spec: dict[str, Any], touched: set[int]) -> int:
    """Visible records in the base files of the buckets a major fold keeps."""
    return sum(int(f.get("records") or 0) for f in spec.get("base") or [] if int(f["bucket"]) not in touched)


# -- filter and export ------------------------------------------------------------------------

_CONDITION = re.compile(r"^\s*(>=|<=|==|!=|>|<)?\s*(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)\s*$")


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def filter_sql(con: Any, flt: dict[str, Any]) -> str | None:
    """A DatasetFilter (server/api/src/services/dataset-filter.ts) as SQL over merged columns; ``ids``
    become the temp table ``grad_ids``. None when it filters nothing."""
    clauses: list[str] = []
    for name, raw in (flt.get("scores") or {}).items():
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            op, value = "==", float(raw)
        else:
            m = _CONDITION.match(str(raw))
            if not m:
                raise ValueError(f"score condition {name!r}: {raw!r} is not '<op><number>'")
            op, value = m.group(1) or "==", float(m.group(2))
        sql_op = {"==": "=", "!=": "<>"}.get(op, op)
        clauses.append(f"scores[{_quote(str(name))}] {sql_op} {value!r}")
    for key, want in (flt.get("metadata") or {}).items():
        field = f"metadata[{_quote(str(key))}]"
        if isinstance(want, bool):
            clauses.append(f"{field} = {_quote('true' if want else 'false')}")
        elif isinstance(want, (int, float)):
            clauses.append(f"TRY_CAST({field} AS DOUBLE) = {float(want)!r}")
        else:
            clauses.append(f"{field} = {_quote(json.dumps(want, ensure_ascii=False))}")
    if flt.get("created_after"):
        clauses.append(f"ts >= {_quote(str(flt['created_after']))}::TIMESTAMPTZ")
    if flt.get("created_before"):
        clauses.append(f"ts < {_quote(str(flt['created_before']))}::TIMESTAMPTZ")
    if flt.get("ids") is not None:
        con.execute("CREATE OR REPLACE TEMP TABLE grad_ids (id VARCHAR)")
        con.executemany("INSERT INTO grad_ids VALUES (?)", [[str(i)] for i in flt["ids"]])
        clauses.append("id IN (SELECT id FROM grad_ids)")
    return " AND ".join(clauses) if clauses else None


def _remote_plan(con: Any, wire: dict[str, Any]) -> dataset_sql.Plan | None:
    """The plan read in place over its presigned URLs (DuckDB httpfs: only the columns and row
    groups a query needs, e.g. a time filter on the time-sorted base), or None when httpfs isn't
    available or a file can't be opened (the job then downloads the files)."""
    if os.environ.get("GRAD_DATASET_REMOTE_READS", "1") == "0":
        return None
    urls = [str(f["url"]) for f in [*(wire.get("base") or []), *(wire.get("deltas") or [])]]
    if not urls or not all(u.startswith(("http://", "https://")) for u in urls):
        return None
    try:
        try:
            con.execute("LOAD httpfs")
        except duckdb.Error:
            con.execute("INSTALL httpfs")  # bundled in the worker image; elsewhere, once
            con.execute("LOAD httpfs")
        con.execute(f"SELECT count(*) FROM parquet_metadata({dataset_sql._lit(urls[0])})").fetchone()
    except duckdb.Error as exc:
        log.warning("dataset job: reading the plan over its URLs failed (%s); downloading it", exc)
        return None
    return dataset_sql.Plan.from_wire(wire)


def _plan(wire: dict[str, Any], inputs: Path, download: Download, con: Any = None) -> dataset_sql.Plan:
    """A read plan read in place (``con`` given and httpfs works) or with its files downloaded
    into ``inputs``."""
    if con is not None:
        remote = _remote_plan(con, wire)
        if remote is not None:
            return remote
    base = _fetch(list(wire.get("base") or []), inputs, download, "base")
    deltas = _fetch(list(wire.get("deltas") or []), inputs, download, "delta")
    return dataset_sql.Plan.from_wire(
        {
            "bucket_bits": wire.get("bucket_bits") or 0,
            "base": [{**f, "url": f["path"]} for f in base],
            "deltas": [{**d, "url": d["path"]} for d in deltas],
        }
    )


def _write_parts(
    batches: Iterable[pa.RecordBatch],
    outputs: Path,
    max_rows: int,
    done: Callable[[Path, int, int | None, int | None, set[str]], None],
    should_stop: Callable[[], bool],
) -> None:
    """Streams segment-column batches into ingest parts of at most ``max_rows`` (``seq`` the
    row's position in its part), calling ``done(path, rows, min_ts_us, max_ts_us, score_names)``
    for each."""
    schema = segments.SCHEMA
    seq_at = list(segments.COLUMNS).index("seq")
    writer: pq.ParquetWriter | None = None
    path = outputs / "part-0.parquet"
    state: dict[str, Any] = {}

    def close() -> None:
        nonlocal writer
        if writer is not None:
            writer.close()
            writer = None
            done(path, state["rows"], state["lo"], state["hi"], state["names"])

    for batch in batches:
        if should_stop():
            raise InterruptedError("stopped")
        offset = 0
        while offset < batch.num_rows:
            if writer is None or state["rows"] >= max_rows:
                close()
                path = outputs / f"part-{len(state.get('done', []))}.parquet"
                state.setdefault("done", []).append(path)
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
                state.update(rows=0, lo=None, hi=None, names=set())
            take = min(batch.num_rows - offset, max_rows - state["rows"])
            table = pa.Table.from_batches([batch.slice(offset, take)]).select(list(segments.COLUMNS))
            table = table.set_column(seq_at, "seq", pa.array(range(state["rows"], state["rows"] + take), pa.int64())).cast(schema)
            ts = table.column("ts")
            if ts.null_count < len(ts):
                lo, hi = pc.min_max(ts).values()
                lo_us, hi_us = lo.cast(pa.int64()).as_py(), hi.cast(pa.int64()).as_py()
                state["lo"] = lo_us if state["lo"] is None else min(state["lo"], lo_us)
                state["hi"] = hi_us if state["hi"] is None else max(state["hi"], hi_us)
            for chunk in table.column("scores").chunks:
                state["names"].update(k for k in pc.unique(chunk.keys).to_pylist() if k is not None)
            for group in segments._row_groups(table):
                writer.write_table(group, row_group_size=max(1, group.num_rows))
            state["rows"] += take
            offset += take
    close()


_OUT_COLUMNS = "id, id_hash, ts, session_id, source, tags, scores, metadata, score_filter, expected_output, payload"


def _run_filter_once(
    spec: dict[str, Any],
    workdir: Path,
    *,
    download: Download,
    upload: Upload,
    should_stop: Callable[[], bool] = lambda: False,
    memory_limit: str | None = None,
    remote: bool = True,
) -> FoldResult:
    """A filtered (and optionally sampled) view: the source version's merged records that match,
    written as ingest parts of the view (each at most ``max_part_rows``)."""
    started = time.monotonic()
    inputs, outputs = workdir / "inputs", workdir / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    max_rows = int(spec.get("max_part_rows") or 1_000_000)
    con = dataset_sql.connect(temp_dir=str(workdir / "duckdb-tmp"), memory_limit=memory_limit)
    parts: list[dict[str, Any]] = []
    try:
        plan = _plan(spec["plan"], inputs, download, con if remote else None)
        where = filter_sql(con, dict(spec.get("filter") or {}))
        sample = spec.get("sample")
        if sample:
            # The sample: the matches with the lowest keys overall (narrow: ids and keys only).
            key = f"md5_number({_quote(str(int(sample.get('seed') or 0)))} || ':' || id)"
            con.execute("CREATE OR REPLACE TEMP TABLE grad_keys (id VARCHAR, k UHUGEINT)")
            for bucket in range(plan.buckets):
                if should_stop():
                    raise InterruptedError("stopped")
                for branch in dataset_sql.merged_bucket_branches(con, plan, bucket, where):
                    con.execute(f"INSERT INTO grad_keys SELECT id, {key} FROM ({branch})")
            con.execute(f"CREATE OR REPLACE TEMP TABLE grad_sample AS SELECT id FROM grad_keys ORDER BY k LIMIT {int(sample['size'])}")
            con.execute("DROP TABLE grad_keys")
            where = f"({where or 'true'}) AND id IN (SELECT id FROM grad_sample)"

        def done(path: Path, rows: int, lo: int | None, hi: int | None, names: set[str]) -> None:
            sha = _sha256(path)
            parts.append(
                {
                    "upload_id": upload(path, sha, path.stat().st_size),
                    "sha256": sha,
                    "rows": rows,
                    "count": rows,
                    "min_ts": _iso(lo),
                    "max_ts": _iso(hi),
                    "score_names": sorted(names),
                }
            )
            path.unlink(missing_ok=True)

        # Merged order (bucket, then the bucket's own), streamed into parts of max_rows.
        columns = [*_OUT_COLUMNS.split(", "), "'record' AS kind", "0::BIGINT AS seq"]
        batches = dataset_sql.iter_merged(con, plan, where=where, columns=columns, batch_rows=16_384)
        _write_parts(batches, outputs, max_rows, done, should_stop)
    finally:
        con.close()
        shutil.rmtree(inputs, ignore_errors=True)
    return FoldResult(payload={"parts": parts}, rows_in=sum(p["rows"] for p in parts), seconds=time.monotonic() - started)


def _run_export_once(
    spec: dict[str, Any],
    workdir: Path,
    *,
    download: Download,
    upload: Upload,
    should_stop: Callable[[], bool] = lambda: False,
    memory_limit: str | None = None,
    remote: bool = True,
) -> FoldResult:
    """A version's merged records as downloadable files: gzip JSONL (one record per line, as the
    API returns them) or Parquet (the segment columns), each at most ``max_file_rows``."""
    started = time.monotonic()
    inputs, outputs = workdir / "inputs", workdir / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    fmt = str(spec.get("format") or "jsonl")
    include_raw = spec.get("include_raw") is True
    max_rows = int(spec.get("max_file_rows") or 5_000_000)
    con = dataset_sql.connect(temp_dir=str(workdir / "duckdb-tmp"), memory_limit=memory_limit)
    files: list[dict[str, Any]] = []
    state: dict[str, Any] = {"out": None, "rows": 0, "path": None, "writer": None}

    def close_file() -> None:
        if state["path"] is None:
            return
        if state["writer"] is not None:
            state["writer"].close()
        else:
            state["out"].close()
        path = state["path"]
        sha = _sha256(path)
        files.append({"upload_id": upload(path, sha, path.stat().st_size), "rows": state["rows"], "bytes": path.stat().st_size})
        path.unlink(missing_ok=True)
        state.update(out=None, rows=0, path=None, writer=None)

    def open_file() -> None:
        path = outputs / f"part-{len(files):05d}.{'parquet' if fmt == 'parquet' else 'jsonl.gz'}"
        state["path"] = path
        if fmt == "parquet":
            state["writer"] = pq.ParquetWriter(path, _EXPORT_SCHEMA, compression="zstd")
        else:
            state["out"] = _GzipPipe(path)

    try:
        plan = _plan(spec["plan"], inputs, download, con if remote else None)
        columns = dataset_sql.MERGED_COLUMNS
        if fmt == "parquet":
            # As in JSONL (segments.row_to_record(admitted=True)): no provider sync bookkeeping,
            # and no score filter, which every exported record passed.
            internal = ", ".join(f"'{key}'" for key in _SYNC_METADATA)
            exported = {
                "metadata": f"map_from_entries(list_filter(map_entries(metadata), e -> e.key NOT IN ({internal}))) AS metadata",
                "score_filter": "NULL::VARCHAR AS score_filter",
            }
            if not include_raw:
                exported["payload"] = "CASE WHEN json_exists(payload, '$.raw') THEN CAST(json_merge_patch(payload, '{\"raw\":null}') AS VARCHAR) ELSE payload END AS payload"
            columns = tuple(exported.get(field, field) for field in columns)
        for batch in dataset_sql.iter_merged(con, plan, columns=columns, batch_rows=8192):
            if should_stop():
                raise InterruptedError("stopped")
            for start in range(0, batch.num_rows, max_rows):
                piece = batch.slice(start, max_rows)
                if state["path"] is None:
                    open_file()
                room = max_rows - state["rows"]
                piece, rest = piece.slice(0, room), piece.slice(room)
                if fmt == "parquet":
                    state["writer"].write_table(pa.Table.from_batches([piece]).select(_EXPORT_COLUMNS).cast(_EXPORT_SCHEMA))
                else:
                    state["out"].write(_jsonl(piece, include_raw))
                state["rows"] += piece.num_rows
                if state["rows"] >= max_rows:
                    close_file()
                if rest.num_rows:
                    open_file()
                    if fmt == "parquet":
                        state["writer"].write_table(pa.Table.from_batches([rest]).select(_EXPORT_COLUMNS).cast(_EXPORT_SCHEMA))
                    else:
                        state["out"].write(_jsonl(rest, include_raw))
                    state["rows"] += rest.num_rows
        close_file()
    finally:
        if state["out"] is not None:
            state["out"].abort()
        con.close()
        shutil.rmtree(inputs, ignore_errors=True)
    return FoldResult(payload={"files": files}, rows_in=sum(f["rows"] for f in files), seconds=time.monotonic() - started)


def _jsonl(batch: pa.RecordBatch, include_raw: bool) -> bytes:
    """A batch's rows as JSON Lines, one record per line as the API returns them."""
    return "".join(
        json.dumps(segments.row_to_record(row, admitted=True, include_raw=include_raw), ensure_ascii=False) + "\n"
        for row in batch.to_pylist()
    ).encode()


class _GzipPipe:
    """A gzip file written on a thread of its own: zlib runs without the GIL, so compressing
    one batch overlaps serializing the next (gzip at level 6 was half a JSONL export's time).
    At most a few batches wait in between."""

    def __init__(self, path: Path) -> None:
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        self._error: BaseException | None = None
        self._file = gzip.open(path, "wb", compresslevel=6)
        self._thread = threading.Thread(target=self._run, name="export-gzip", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        ended = False
        try:
            while (data := self._queue.get()) is not None:
                self._file.write(data)
            ended = True
            # Inside the try: the close flushes the last block and writes the gzip trailer, and
            # its error (a full disk) must fail the export, not leave a truncated file.
            self._file.close()
        except BaseException as exc:  # noqa: BLE001 - raised again on the caller's thread
            if self._error is None:
                self._error = exc
            try:
                self._file.close()
            except BaseException:  # noqa: BLE001, S110 - the first error is the one raised
                pass
            while not ended:  # drain, so the producer never blocks
                ended = self._queue.get() is None

    def write(self, data: bytes) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put(data)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error

    def abort(self) -> None:
        """Stops the thread (after an error elsewhere); the file is discarded by the caller."""
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()


_EXPORT_COLUMNS = [c for c in segments.COLUMNS if c not in ("seq", "kind")]
_SYNC_METADATA = ("_grad_provider_revisions", "_grad_provider_project", "_grad_source_id", "_grad_source_filter")
_EXPORT_SCHEMA = pa.schema([segments.SCHEMA.field(c) for c in _EXPORT_COLUMNS], metadata={"grad.format": "grad.dataset/2-export"})


def _remote_failure(exc: BaseException) -> bool:
    """Whether a DuckDB error came from reading over HTTP(S), not from the local disk."""
    if isinstance(exc, duckdb.HTTPException):
        return True
    text = str(exc).lower()
    return ("http://" in text or "https://" in text or "http " in text) and "no space left" not in text


def _remote_then_download(once: Callable[..., FoldResult]) -> Callable[..., FoldResult]:
    def run(spec: dict[str, Any], workdir: Path, **kwargs: Any) -> FoldResult:
        try:
            return once(spec, workdir, **kwargs, remote=True)
        except (duckdb.HTTPException, duckdb.IOException) as exc:
            # A local disk error (a full spill directory) is not a remote read failing:
            # downloading would need more disk, not less.
            if not _remote_failure(exc):
                raise
            # A URL that expired or a connection that broke mid-scan: start over from downloads
            # (parts already uploaded become orphans the sweep removes).
            log.warning("dataset job: a remote read failed (%s); retrying from downloaded files", exc)
            shutil.rmtree(workdir, ignore_errors=True)
            workdir.mkdir(parents=True, exist_ok=True)
            return once(spec, workdir, **kwargs, remote=False)

    run.__doc__ = once.__doc__
    return run


run_filter = _remote_then_download(_run_filter_once)
run_export = _remote_then_download(_run_export_once)
