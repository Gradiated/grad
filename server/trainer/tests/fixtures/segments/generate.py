"""Regenerates the segment parity fixtures read by server/api/test/segments.test.ts.

    cd server/trainer && PYTHONPATH=. python tests/fixtures/segments/generate.py

A version as Python writes it: a base at 1 bucket bit compacted from three ingest segments, then
three more ingest segments (one sorted by id_hash), and its merged records in merged order.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from grad_trainer import dataset_sql, segments  # noqa: E402
from tests.test_segments import _random_records  # noqa: E402


def main() -> None:
    for old in HERE.glob("py_*"):
        old.unlink()
    records = _random_records(random.Random(11), 600, 150)
    chunks = [records[i : i + 100] for i in range(0, 600, 100)]
    deltas = []
    for i, chunk in enumerate(chunks):
        path = HERE / f"py_ingest_{i}.parquet"
        segments.SORT_ABOVE_ROWS = 0 if i == 4 else 65_536
        segments.encode_records(chunk, path)
        deltas.append(path)
    con = dataset_sql.connect(threads=1)
    head = dataset_sql.Plan(bits=0, base=[[]], deltas=[str(p) for p in deltas[:3]])
    written = dataset_sql.write_base(con, head, 1, lambda b, o: HERE / f"py_base_{b}_{o}.parquet", max_rows=40)
    for p in deltas[:3]:
        p.unlink()
    plan = dataset_sql.Plan(
        bits=1,
        base=[[f["path"] for f in written[b]] for b in range(2)],
        deltas=[str(p) for p in deltas[3:]],
    )
    merged = [r for batch in dataset_sql.iter_merged(con, plan) for r in batch.to_pylist()]
    rel = lambda p: Path(p).name  # noqa: E731
    (HERE / "py_plan.json").write_text(
        json.dumps(
            {
                "bits": 1,
                "base": [[{"file": rel(f["path"]), "rows": f["rows"]} for f in written[b]] for b in range(2)],
                "deltas": [{"file": rel(p), "rows": 100} for p in plan.deltas],
            },
            indent=1,
        )
        + "\n"
    )
    expected = [segments.row_to_record(r, admitted=True) for r in merged]
    (HERE / "py_expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=0) + "\n")
    print(f"{len(expected)} merged records")


if __name__ == "__main__":
    main()
