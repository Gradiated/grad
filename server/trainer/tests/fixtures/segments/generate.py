"""Regenerates the segment parity fixtures read by server/api/test/segments.test.ts.

    cd server/trainer && PYTHONPATH=. python tests/fixtures/segments/generate.py

A version as Python writes it: a base at 1 bucket bit compacted from three ingest segments, then
three more ingest segments (one sorted by id_hash), and its merged records in merged order.
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from grad_trainer import dataset_sql, segments  # noqa: E402
from tests.test_segments import _random_records  # noqa: E402


def realistic_records(rng: random.Random, n: int) -> list[dict]:
    """Records shaped like real traces: chats with tool calls, unicode and emoji, nested and
    large metadata maps, nulls, long payloads, score updates and score filters."""
    words = ["héllo", "naïve", "日本語", "😀", "Ω≈ç√", "tab\tnew\nline", '"quoted"', "back\\slash", "plain"]
    out = []
    for i in range(n):
        rid = f"trace-{i // 2 if i % 7 == 0 else i}"
        if i % 11 == 0:
            out.append({"id": rid, "metadata": {"score_update": True}, "scores": {f"s{j}": rng.random() for j in range(rng.randrange(1, 40))}})
            continue
        text = " ".join(rng.choice(words) for _ in range(rng.randrange(1, 3000 if i % 50 == 0 else 60)))
        rec = {
            "id": rid,
            "session_id": None if i % 5 == 0 else f"sess-{i % 13}",
            "source": rng.choice(["langfuse", "posthog", None]),
            "timestamp": f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}T{i % 24:02d}:{i % 60:02d}:00.{i % 1000:03d}Z",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": text},
                {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "lookup", "arguments": {"q": text[:40], "n": i, "deep": {"x": [1, None, {"y": "z"}]}}}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": rng.choice(words)},
                {"role": "assistant", "content": text[::-1][:200]},
            ],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            "metadata": {
                "env": rng.choice(["prod", "dev"]),
                "tags": ["a", "b", rng.choice(words)],
                "nested": {"k": [1, 2.5, None, {"deep": True}], "empty": {}},
                "nothing": None,
                **{f"k{j}": rng.choice([j, f"v{j}", None, [j]]) for j in range(rng.randrange(0, 80))},
            },
        }
        if rng.random() < 0.5:
            rec["scores"] = {f"s{j}": rng.random() for j in range(rng.randrange(0, 30))}
        if rng.random() < 0.2:
            rec["expected_output"] = rng.choice([None, text[:100], {"answer": i, "steps": [text[:20]]}])
        if rng.random() < 0.1:
            rec["metadata"]["score_filter"] = {"min_score": 0.2}
        out.append(rec)
    return out


def realistic() -> None:
    """``py_realistic.parquet``: a multi-row-group, multi-page zstd segment with a page index,
    and its records (``py_realistic.json.gz``) for the TS reader to match."""
    records = realistic_records(random.Random(23), 700)
    old = (segments.ROW_GROUP_ROWS, segments.DATA_PAGE_BYTES)
    segments.ROW_GROUP_ROWS, segments.DATA_PAGE_BYTES = 100, 16 * 1024
    try:
        segments.SORT_ABOVE_ROWS = 0
        segments.encode_records(records, HERE / "py_realistic.parquet")
    finally:
        segments.ROW_GROUP_ROWS, segments.DATA_PAGE_BYTES = old
        segments.SORT_ABOVE_ROWS = 65_536
    rows = sorted(enumerate(records), key=lambda p: (segments.id_hash(p[1]["id"]), p[0]))
    with gzip.open(HERE / "py_realistic.json.gz", "wt", encoding="utf-8") as fh:
        json.dump([r for _, r in rows], fh, ensure_ascii=False)


def main() -> None:
    for old in HERE.glob("py_*"):
        old.unlink()
    records = _random_records(random.Random(11), 600, 150)
    chunks = [records[i : i + 100] for i in range(0, 600, 100)]
    parts = []
    for i, chunk in enumerate(chunks):
        path = HERE / f"py_ingest_{i}.parquet"
        segments.SORT_ABOVE_ROWS = 0 if i == 4 else 65_536
        segments.encode_records(chunk, path)
        parts.append(str(path))
    segments.SORT_ABOVE_ROWS = 65_536
    con = dataset_sql.connect(threads=1)
    # A base at 1 bucket bit from the first three parts (a major fold)...
    head = dataset_sql.Plan(bits=0, base=[[]], deltas=parts[:3])
    written = dataset_sql.write_base(con, head, 1, lambda b, o: HERE / f"py_base_{b}_{o}.parquet", max_rows=40)
    base = [[f["path"] for f in written[b]] for b in range(2)]
    # ...and a merged delta per bucket from the last three (a minor fold).
    tail = dataset_sql.Plan(bits=1, base=[[], []], deltas=parts[3:])
    deltas = [dataset_sql.write_delta(con, tail, b, HERE / f"py_delta_{b}.parquet") for b in range(2)]
    for p in parts:
        Path(p).unlink()
    plan = dataset_sql.Plan(bits=1, base=base, deltas=[d["path"] for d in deltas if d])
    merged = [r for batch in dataset_sql.iter_merged(con, plan) for r in batch.to_pylist()]
    rel = lambda p: Path(p).name  # noqa: E731
    (HERE / "py_plan.json").write_text(
        json.dumps(
            {
                "bits": 1,
                "base": [[{"file": rel(f["path"]), "rows": f["rows"]} for f in written[b]] for b in range(2)],
                "delta": [{"file": rel(d["path"]), "rows": d["rows"]} if d else None for d in deltas],
            },
            indent=1,
        )
        + "\n"
    )
    expected = [segments.row_to_record(r, admitted=True) for r in merged]
    (HERE / "py_expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=0) + "\n")
    realistic()
    print(f"{len(expected)} merged records")


if __name__ == "__main__":
    main()
