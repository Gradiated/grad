"""A trainer's read of a claimed job's dataset, with the worker's own loader (harness.py's
``train-read`` step): ``train_read.py BASE_URL TRAINER_KEY DIR`` with the claim in DIR/job.json.

It calls ``TrainerWorker._load_dataset`` (whatever this checkout's worker does: download and
merge, or a read plan), then iterates every record once, and prints one JSON line: rows, load
and iterate seconds, rows/s, the bytes the load left on disk and this process's peak RSS.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

from grad_trainer import worker as w


def main() -> int:
    base, key, directory = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    job = json.loads((directory / "job.json").read_text())
    holder = type("Reader", (), {})()
    holder.client = w.ProtocolClient(base, key)
    job_dir = directory / "job"
    job_dir.mkdir(exist_ok=True)
    t0 = time.monotonic()
    records = w.TrainerWorker._load_dataset(holder, job, job_dir)
    loaded = time.monotonic()
    rows = 0
    chars = 0
    for record in records:
        rows += 1
        if rows <= 100_000:  # sample the record size without serializing everything
            chars += len(json.dumps(record, separators=(",", ":")))
    done = time.monotonic()
    disk = sum(p.stat().st_size for p in job_dir.rglob("*") if p.is_file())
    load_s, iterate_s = loaded - t0, done - loaded
    mean = chars / max(1, min(rows, 100_000))
    print(json.dumps({
        "rows": rows, "len": len(records), "load_s": round(load_s, 3), "iterate_s": round(iterate_s, 3),
        "rows_per_s": round(rows / max(1e-9, load_s + iterate_s), 1),
        "iterate_rows_per_s": round(rows / max(1e-9, iterate_s), 1),
        "mb_per_s": round(rows * mean / 1048576 / max(1e-9, load_s + iterate_s), 2),
        "record_json_bytes_mean": round(mean, 1), "local_disk_mb": round(disk / 1048576, 1),
        "reader_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
