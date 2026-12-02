"""Bytes per row of the same tracegen records as raw JSONL, gzip JSONL, zstd JSONL and
grad.dataset/2 Parquet, by column (harness.py's ``compression`` step).

    compression.py --rows 200000 [--seed 7] [--profile small] [--tmp DIR]

Parquet is written by grad_trainer.segments (this checkout's writer: zstd 3, page index) in
two layouts: ingest segments (``--segment-rows`` rows, sorted by id_hash as imports write
them) and fold-style files sorted by time. Prints one JSON line.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracegen  # noqa: E402

import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def column_bytes(paths: list[Path]) -> tuple[dict[str, int], dict[str, int]]:
    comp: dict[str, int] = {}
    raw: dict[str, int] = {}
    for path in paths:
        meta = pq.ParquetFile(path).metadata
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            for c in range(rg.num_columns):
                col = rg.column(c)
                top = col.path_in_schema.split(".")[0]
                comp[top] = comp.get(top, 0) + col.total_compressed_size
                raw[top] = raw.get(top, 0) + col.total_uncompressed_size
    return comp, raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--profile", default="small")
    ap.add_argument("--span-rows", type=int, default=0)
    ap.add_argument("--segment-rows", type=int, default=100_000)
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/grad-ds-compression"))
    args = ap.parse_args()
    seg = tracegen.segments_module()
    tmp = args.tmp
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    span = args.span_rows or args.rows
    raw_path = tmp / "records.jsonl"
    stats = tracegen.write_jsonl(raw_path, tracegen.records(args.seed, 0, args.rows, span, profile=args.profile))
    n = stats["rows"]
    raw = stats["raw_bytes"]
    gz_path = tmp / "records.jsonl.gz"
    with open(raw_path, "rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, 16 << 20)
    gz = gz_path.stat().st_size
    zst = None
    if shutil.which("zstd"):
        subprocess.run(["zstd", "-q", "-3", "-f", str(raw_path), "-o", str(tmp / "records.jsonl.zst")], check=True)
        zst = (tmp / "records.jsonl.zst").stat().st_size

    ingest: list[Path] = []
    timed: list[Path] = []
    batch: list[dict] = []

    def flush() -> None:
        if not batch:
            return
        k = len(ingest)
        path = tmp / f"ingest-{k:04d}.parquet"
        seg.encode_records(batch, path)
        ingest.append(path)
        rows = [seg.record_to_row(r, i) for i, r in enumerate(batch)]
        table = seg.rows_table(rows)
        table = table.take(pc.sort_indices(table, sort_keys=[("ts", "ascending"), ("id_hash", "ascending")]))
        tpath = tmp / f"time-{k:04d}.parquet"
        seg.write_table(table, tpath, sorted_by_hash=False)
        timed.append(tpath)
        batch.clear()

    with open(raw_path, "rb") as fh:
        for line in fh:
            batch.append(json.loads(line))
            if len(batch) >= args.segment_rows:
                flush()
    flush()
    ic, iu = column_bytes(ingest)
    tc, _ = column_bytes(timed)
    ingest_total = sum(p.stat().st_size for p in ingest)
    timed_total = sum(p.stat().st_size for p in timed)
    typed_i = sum(v for k, v in ic.items() if k != "payload")
    typed_t = sum(v for k, v in tc.items() if k != "payload")
    out = {
        "rows": n, "profile": args.profile, "segment_rows": args.segment_rows,
        "raw_jsonl_bytes_per_row": round(raw / n, 1),
        "gzip6_jsonl_bytes_per_row": round(gz / n, 1),
        "zstd3_jsonl_bytes_per_row": round(zst / n, 1) if zst else None,
        "parquet_ingest_bytes_per_row": round(ingest_total / n, 1),
        "parquet_time_sorted_bytes_per_row": round(timed_total / n, 1),
        "parquet_typed_columns_bytes_per_row": round(typed_i / n, 1),
        "parquet_payload_bytes_per_row": round(ic.get("payload", 0) / n, 1),
        "parquet_typed_columns_time_sorted_bytes_per_row": round(typed_t / n, 1),
        "parquet_payload_time_sorted_bytes_per_row": round(tc.get("payload", 0) / n, 1),
        "ratio_raw_over_parquet": round(raw / ingest_total, 2),
        "ratio_gzip_over_parquet": round(gz / ingest_total, 3),
        "payload_uncompressed_bytes_per_row": round(iu.get("payload", 0) / n, 1),
        "columns": {k: {"ingest": round(ic[k] / n, 1), "time_sorted": round(tc.get(k, 0) / n, 1)} for k in sorted(ic, key=lambda c: -ic[c])},
    }
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
