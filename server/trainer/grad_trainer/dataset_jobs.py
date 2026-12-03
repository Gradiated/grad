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

import hashlib
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import dataset_sql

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


def _fetch(refs: list[dict[str, Any]], into: Path, download: Download) -> list[dict[str, Any]]:
    """Downloads ``refs`` and returns them with a local ``path``."""
    out = []
    for i, ref in enumerate(refs):
        path = into / f"{len(list(into.iterdir()))}-{i}.parquet"
        download(str(ref["url"]), path)
        out.append({**ref, "path": str(path)})
    return out


def _hash_filter(bits: int, bucket: int) -> str:
    return dataset_sql._hash_filter(bits, bucket)


def run_fold(
    spec: dict[str, Any],
    workdir: Path,
    *,
    download: Download,
    upload: Upload,
    should_stop: Callable[[], bool] = lambda: False,
    memory_limit: str | None = None,
) -> FoldResult:
    """Runs a fold job and returns the ``fold`` result for ``/complete``."""
    started = time.monotonic()
    inputs = workdir / "inputs"
    outputs = workdir / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    base = _fetch(list(spec.get("base") or []), inputs, download)
    delta = _fetch(list(spec.get("delta") or []), inputs, download)
    parts = _fetch(list(spec.get("parts") or []), inputs, download)
    bits_in = int(spec.get("input_bucket_bits") or 0)
    bits = int(spec.get("bucket_bits") or 0)
    mode = str(spec["mode"])
    max_rows = int(spec.get("max_file_rows") or 4_000_000)
    rows_in = sum(int(r.get("rows") or 0) for r in [*base, *delta, *parts])

    # Ingestion order: the delta (already merged) first, then the parts in order.
    changes = [d["path"] for d in delta] + [p["path"] for p in parts]
    base_by_bucket: list[list[str]] = [[] for _ in range(1 << bits_in)]
    for f in base:
        base_by_bucket[int(f["bucket"])].append(f["path"])

    con = dataset_sql.connect(temp_dir=str(workdir / "duckdb-tmp"), memory_limit=memory_limit)
    files: list[dict[str, Any]] = []
    rewritten: list[int] = []
    try:
        if mode == "minor":
            plan = dataset_sql.Plan(bits=bits, base=[[] for _ in range(1 << bits)], deltas=changes)
            delta_rows = 0
            for bucket in range(1 << bits):
                if should_stop():
                    raise InterruptedError("stopped")
                written = dataset_sql.write_delta(con, plan, bucket, outputs / f"delta-{bucket}.parquet")
                if written:
                    files.append(written)
                    delta_rows += written["rows"]
            # A minor fold never reads the base, so its count is an upper bound (exact without
            # a base), exact again at the next major fold: the base's visible records, the
            # delta's, and as many base rows (hidden by a score filter, or pending) as the
            # delta has rows that could admit them.
            visible = sum(int(f["records"]) for f in files)
            base_records = int(spec.get("base_records") or 0)
            hidden = max(0, int(spec.get("base_rows") or 0) - base_records)
            records = base_records + visible + min(delta_rows - visible, hidden)
            kind = "delta"
        else:
            plan = dataset_sql.Plan(bits=bits_in, base=base_by_bucket, deltas=changes)
            touched = _touched(con, changes, bits) if bits == bits_in and base else set(range(1 << bits))
            records = 0
            for bucket in sorted(touched):
                if should_stop():
                    raise InterruptedError("stopped")
                for f in dataset_sql.write_base(
                    con,
                    plan,
                    bits,
                    lambda b, o: outputs / f"base-{b}-{o}.parquet",
                    buckets=[bucket],
                    max_rows=max_rows,
                ).get(bucket, []):
                    files.append({**f, "bucket": bucket})
                rewritten.append(bucket)
            records = sum(f["records"] for f in files) + _kept_records(spec, touched)
            delta_rows = 0
            kind = "base"
    finally:
        con.close()

    listed = []
    for f in files:
        path = Path(f["path"])
        sha = _sha256(path)
        upload_id = upload(path, sha, path.stat().st_size)
        listed.append(
            {
                "upload_id": upload_id,
                "bucket": int(f["bucket"]),
                "ordinal": int(f.get("ordinal", 0)),
                "rows": int(f["rows"]),
                "records": int(f["records"]),
                "min_ts": _iso(f.get("min_ts")),
                "max_ts": _iso(f.get("max_ts")),
            }
        )
        path.unlink(missing_ok=True)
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


def _touched(con: Any, changes: list[str], bits: int) -> set[int]:
    """The buckets (at ``bits``) that any delta row or part touches."""
    if not changes:
        return set()
    files = ", ".join(dataset_sql._lit(p) for p in changes)
    shift = 64 - bits
    rows = con.execute(
        f"SELECT DISTINCT (id_hash >> {shift})::BIGINT AS b FROM read_parquet([{files}])"
        if bits
        else f"SELECT 0 AS b FROM read_parquet([{files}]) LIMIT 1"
    ).fetchall()
    return {int(r[0]) for r in rows}


def _kept_records(spec: dict[str, Any], touched: set[int]) -> int:
    """Visible records in the base files of the buckets a major fold keeps."""
    return sum(int(f.get("records") or 0) for f in spec.get("base") or [] if int(f["bucket"]) not in touched)
