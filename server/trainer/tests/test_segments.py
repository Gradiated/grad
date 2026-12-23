"""Parquet segments and the DuckDB merge (docs/DATASET_STORAGE.md)."""

from __future__ import annotations

import json
import os
import sys
import random
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from grad_trainer import dataset_sql, segments

FIXTURES = Path(__file__).parent / "fixtures" / "segments"


def _random_records(rng: random.Random, n: int, ids: int) -> list[dict[str, Any]]:
    """Records, re-sends and late score updates over ``ids`` ids, in arrival order."""
    out: list[dict[str, Any]] = []
    for i in range(n):
        rid = f"r{rng.randrange(ids)}"
        roll = rng.random()
        if roll < 0.35:
            update: dict[str, Any] = {"id": rid, "metadata": {"score_update": True}}
            if rng.random() < 0.8:
                update["scores"] = {rng.choice("abc"): round(rng.random(), 3)}
            if rng.random() < 0.3:
                update["expected_output"] = rng.choice([None, f"fix {i}", {"k": i}])
            out.append(update)
            continue
        rec: dict[str, Any] = {
            "id": rid,
            "messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}],
            "timestamp": f"2025-0{rng.randrange(1, 10)}-1{rng.randrange(10)}T0{rng.randrange(10)}:00:00Z",
        }
        if rng.random() < 0.5:
            rec["scores"] = {rng.choice("abc"): round(rng.random(), 3)}
        if rng.random() < 0.3:
            rec["expected_output"] = rng.choice([None, f"ref {i}"])
        meta: dict[str, Any] = {}
        if rng.random() < 0.5:
            meta["env"] = rng.choice(["prod", "dev"])
        if rng.random() < 0.15:
            meta["score_filter"] = rng.choice([{"has_feedback": True}, {"min_score": 0.5}, {"min_score": {"a": 0.3}}])
        if rng.random() < 0.2:
            meta["tags"] = ["x", "y"][: rng.randrange(1, 3)]
        if meta or rng.random() < 0.1:
            rec["metadata"] = meta
        if rng.random() < 0.3:
            rec["session_id"] = f"s{rng.randrange(5)}"
        out.append(rec)
    return out


def _as_records(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["id"]: segments.row_to_record(r, admitted=True) for r in rows}


class SegmentCodecTest(unittest.TestCase):
    def test_records_round_trip_exactly(self) -> None:
        records = [
            {"id": "a", "messages": [{"role": "user", "content": "hé"}], "timestamp": "2024-01-02T03:04:05.123456Z",
             "scores": {"x": 1.0}, "metadata": {"env": "prod", "n": 3, "tags": ["t"], "nested": {"k": [1, None]}}},
            {"id": "b", "metadata": {"score_update": True}, "scores": {"y": 0.5}, "expected_output": None},
            {"id": "c", "prompt": "p", "chosen": "c", "rejected": "r", "metadata": {"score_filter": {"min_score": 0.5}}},
            {"id": "d", "schema": "grad.trajectory/1", "input": {"messages": []}, "output": None, "metadata": {}},
            {"id": "e", "scores": {}},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.parquet"
            info = segments.encode_records(records, path)
            self.assertEqual(segments.read_records(path), records)
            self.assertEqual((info.rows, info.updates, info.count), (5, 1, 4))
            self.assertEqual(info.scores, ["x", "y"])
            meta = pq.ParquetFile(path).metadata
            self.assertEqual(meta.metadata[b"grad.format"], b"grad.dataset/2")
            self.assertNotIn(segments.SORTED_KEY.encode(), meta.metadata)

    def test_large_segments_sort_by_hash(self) -> None:
        records = [{"id": f"r{i}", "prompt": "p"} for i in range(segments.SORT_ABOVE_ROWS + 10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.parquet"
            segments.encode_records(records, path)
            f = pq.ParquetFile(path)
            self.assertEqual(f.metadata.metadata[segments.SORTED_KEY.encode()], b"id_hash")
            hashes = f.read(columns=["id_hash"]).column(0).to_pylist()
            self.assertEqual(hashes, sorted(hashes))
            self.assertGreater(f.metadata.num_row_groups, 1)

    def test_timestamps_parse_like_the_api(self) -> None:
        cases = {
            "2024-01-02T03:04:05Z": 1704164645000000,
            "2024-01-02T03:04:05.1234567+01:00": 1704164645123456 - 3600_000_000,
            "2024-01-02": 1704153600000000,
            "2024-01-02 03:04": 1704164640000000,
            "0024-01-01T00:00:00Z": int((datetime(24, 1, 1, tzinfo=timezone.utc).timestamp())) * 1_000_000,
            "2024-02-30T00:00:00Z": None,
            "yesterday": None,
            None: None,
        }
        for text, micros in cases.items():
            self.assertEqual(segments.parse_ts(text), micros, text)
        self.assertEqual(segments.id_hash("a"), int("0cc175b9c0f1b6a8", 16))
        self.assertEqual(segments.bucket_of(1 << 63, 1), 1)
        self.assertEqual(segments.bucket_range(1, 2), (1 << 62, 2 << 62))

    def test_reads_segments_the_api_writes(self) -> None:
        # Legacy writer fixture (hyparquet-writer, snappy).
        expected = json.loads((FIXTURES / "ts_records.json").read_text())
        self.assertEqual(segments.read_records(FIXTURES / "ts_segment.parquet"), expected)


class MergeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.con = dataset_sql.connect(threads=2)

    def tearDown(self) -> None:
        self.con.close()
        self.tmp.cleanup()

    def _write(self, chunks: list[list[dict[str, Any]]], sort_above: int | None = None) -> list[str]:
        paths = []
        old = segments.SORT_ABOVE_ROWS
        try:
            if sort_above is not None:
                segments.SORT_ABOVE_ROWS = sort_above
            for i, chunk in enumerate(chunks):
                path = self.dir / f"d{len(list(self.dir.iterdir()))}-{i}.parquet"
                segments.encode_records(chunk, path)
                paths.append(str(path))
        finally:
            segments.SORT_ABOVE_ROWS = old
        return paths

    def _merged(self, plan: dataset_sql.Plan, where: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for batch in dataset_sql.iter_merged(self.con, plan, where=where):
            rows.extend(batch.to_pylist())
        return rows

    def _compact(self, plan: dataset_sql.Plan, bits: int) -> list[list[str]]:
        """A base at ``bits`` from ``plan``'s state (the maintenance job's output)."""
        n = len(list(self.dir.iterdir()))
        written = dataset_sql.write_base(
            self.con, plan, bits, lambda b, o: self.dir / f"base-{n}-{b}-{o}.parquet", max_rows=50
        )
        return [[f["path"] for f in written[b]] for b in range(1 << bits)]

    def test_matches_the_reference_merge(self) -> None:
        rng = random.Random(7)
        records = _random_records(rng, 1500, 300)
        chunks = [records[i : i + 200] for i in range(0, len(records), 200)]
        expected_rows = segments.merge_rows(
            segments.record_to_row(r, i) for i, r in enumerate(records)
        )
        expected = _as_records(expected_rows)

        # Deltas only, small segments in arrival order: same records, same order.
        plan = dataset_sql.Plan(bits=0, base=[[]], deltas=self._write(chunks))
        rows = self._merged(plan)
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in expected_rows])
        self.assertEqual(_as_records(rows), expected)

        # Sorted segments: same records.
        sorted_plan = dataset_sql.Plan(bits=0, base=[[]], deltas=self._write(chunks, sort_above=0))
        self.assertEqual(_as_records(self._merged(sorted_plan)), expected)

        # A base compacted from the first chunks, at 1 bit, plus the later chunks as deltas.
        head = dataset_sql.Plan(bits=0, base=[[]], deltas=plan.deltas[:4])
        base = self._compact(head, 1)
        self.assertTrue(all(len(files) > 1 for files in base))  # split by max_rows
        tail = dataset_sql.Plan(bits=1, base=base, deltas=plan.deltas[4:])
        # Read before the next major fold: a record re-sent in the delta is read as the delta has it.
        rows_in = [segments.record_to_row(r, i) for i, r in enumerate(records)]
        provisional = _as_records(segments.provisional_rows(rows_in[:800], rows_in[800:]))
        self.assertEqual(_as_records(self._merged(tail)), provisional)
        self.assertNotEqual(provisional, expected, "the fixture re-sends records whose base scores differ")
        # Compacting again (growing to 2 bits) restores the exact merge: it is associative.
        rebase = dataset_sql.Plan(bits=2, base=self._compact(tail, 2), deltas=[])
        self.assertEqual(_as_records(self._merged(rebase)), expected)
        self.assertEqual(dataset_sql.count(self.con, tail), len(provisional))

    def test_filters_apply_after_the_merge(self) -> None:
        records = [
            {"id": "a", "prompt": "p", "timestamp": "2025-01-01T00:00:00Z", "scores": {"s": 0.1}},
            {"id": "b", "prompt": "p", "timestamp": "2025-06-01T00:00:00Z", "metadata": {"env": "prod"}},
            {"id": "a", "metadata": {"score_update": True}, "scores": {"s": 0.9}},
            # b's newer content moves it out of the time range.
            {"id": "b", "prompt": "p2", "timestamp": "2025-01-05T00:00:00Z", "metadata": {"env": "dev"}},
        ]
        base_plan = dataset_sql.Plan(bits=0, base=[[]], deltas=self._write([records[:2]]))
        base = self._compact(base_plan, 0)
        plan = dataset_sql.Plan(bits=0, base=base, deltas=self._write([records[2:]]))
        ids = lambda where: sorted(r["id"] for r in self._merged(plan, where))  # noqa: E731
        self.assertEqual(ids("scores['s'] >= 0.5"), ["a"])
        self.assertEqual(ids("ts >= '2025-03-01'::TIMESTAMPTZ"), [])
        self.assertEqual(ids("ts < '2025-02-01'::TIMESTAMPTZ"), ["a", "b"])
        self.assertEqual(ids("metadata['env'] = '\"prod\"'"), [])

    def test_score_filters_admit_records_once_their_scores_pass(self) -> None:
        records = [
            {"id": "a", "prompt": "p", "metadata": {"score_filter": {"has_feedback": True}}},
            {"id": "b", "prompt": "p", "metadata": {"score_filter": {"min_score": 0.5}}, "scores": {"x": 0.2}},
            {"id": "c", "prompt": "p", "metadata": {"score_filter": {"min_score": {"x": 0.5}}}},
        ]
        updates = [
            {"id": "a", "metadata": {"score_update": True}, "expected_output": "fixed"},
            {"id": "b", "metadata": {"score_update": True}, "scores": {"x": 0.7}},
            {"id": "c", "metadata": {"score_update": True}, "scores": {"y": 0.9}},
        ]
        first = dataset_sql.Plan(deltas=self._write([records]), base=[[]])
        self.assertEqual(self._merged(first), [])
        both = dataset_sql.Plan(deltas=first.deltas + self._write([updates]), base=[[]])
        merged = _as_records(self._merged(both))
        self.assertEqual(sorted(merged), ["a", "b"])
        self.assertEqual(merged["a"]["expected_output"], "fixed")
        self.assertNotIn("score_filter", merged["a"].get("metadata", {}))
        # A compacted base keeps the record that hasn't passed yet: a later score admits it.
        base = self._compact(first, 0)
        later = dataset_sql.Plan(base=base, deltas=self._write([updates]))
        self.assertEqual(sorted(_as_records(self._merged(later))), ["a", "b"])
        late_c = self._write([[{"id": "c", "metadata": {"score_update": True}, "scores": {"x": 0.6}}]])
        self.assertEqual(
            sorted(_as_records(self._merged(dataset_sql.Plan(base=base, deltas=later.deltas + late_c)))),
            ["a", "b", "c"],
        )


if __name__ == "__main__":
    unittest.main()


class MergedDatasetTest(unittest.TestCase):
    def test_sort_width_weights_files_by_row_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            files = [str(Path(tmp) / f"{n}.parquet") for n in (1, 100)]
            segments.encode_records([{"id": "image", "messages": [{"role": "user", "content": "x" * 100_000}]}], Path(files[0]))
            segments.encode_records([{"id": str(i), "messages": []} for i in range(100)], Path(files[1]))
            self.assertLess(dataset_sql.mean_row_bytes(files), dataset_sql.mean_row_bytes(files[:1]) // 50)

    def test_wide_rows_split_the_training_sort_without_changing_order(self) -> None:
        import shutil
        from unittest import mock

        from grad_trainer import records

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "wide.parquet"
            rows = [
                {"id": str(i), "group_id": f"g{i}", "messages": [{"role": "user", "content": str(i) * 4096}]}
                for i in range(9)
            ]
            segments.encode_records(rows, src)
            plan = {"deltas": [{"url": str(src)}]}
            with mock.patch.object(records, "_TRAIN_SORT_BYTES", 10_000):
                ds = records.MergedDataset.from_plan(plan, Path(tmp) / "job", shutil.copyfile)
            self.assertGreater(pq.read_metadata(ds.path).num_row_groups, 1)
            self.assertEqual([row["id"] for row in ds], [str(i) for i in range(9)])
            self.assertEqual(ds.heads[7]["group_id"], "g7")
            self.assertEqual(ds[3]["messages"], rows[3]["messages"])


    @unittest.skipUnless(Path("/proc/self/status").is_file(), "needs /proc")
    def test_a_load_keeps_the_split_keys_not_the_rows(self) -> None:
        """DuckDB's Arrow batches live as long as any column of them: keeping a view of the
        keys kept every row (10M records held 29.6 GB). In a fresh process, a load of 750 MB
        of DuckDB rows must not hold them at its peak."""
        import subprocess
        import sys

        probe = """
import sys
from pathlib import Path
from unittest import mock
import duckdb
from grad_trainer import dataset_sql, records

def peak():  # this process's own high-water mark (ru_maxrss carries the parent's over exec)
    return int(next(l for l in open("/proc/self/status") if l.startswith("VmHWM")).split()[1]) << 10

def rows(*_a, **_kw):
    con = duckdb.connect()
    con.execute("SET threads = 2")
    sql = ("SELECT 'r' || i AS id, 's' || (i % 7) AS session_id, NULL::VARCHAR AS group_id,"
           " md5(i::VARCHAR) || repeat(md5((i + 1)::VARCHAR), 80) AS payload FROM range(300000) t(i)")
    yield from con.execute(sql).to_arrow_reader(8192)

before = peak()
with mock.patch.object(dataset_sql, "iter_merged", rows):
    ds = records.MergedDataset.from_plan({"bucket_bits": 0, "base": [], "deltas": []}, Path(sys.argv[1]), lambda u, d: None)
assert len(ds) == 300000 and ds.heads[9] == {"id": "r9", "session_id": "s2"}, ds.heads[9]
print((peak() - before) >> 20)
"""
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")])}
            out = subprocess.run([sys.executable, "-c", probe, str(Path(tmp) / "job")], env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            held = int(out.stdout.split()[-1])
            self.assertLess(held, 500, f"peak grew {held} MB loading 750 MB of rows")

    def test_a_plan_merges_into_a_local_file_read_a_row_group_at_a_time(self) -> None:
        from grad_trainer import records as records_module

        rng = random.Random(5)
        recs = _random_records(rng, 3000, 900)
        for r in recs:
            if rng.random() < 0.3 and r.get("metadata", {}).get("score_update") is not True:
                r["group_id"] = f"g{rng.randrange(9)}"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            deltas = []
            for i in range(0, 3000, 1000):
                path = src / f"{i}.parquet"
                segments.encode_records(recs[i : i + 1000], path)
                deltas.append({"url": str(path), "bytes": path.stat().st_size, "rows": 1000})
            plan = {"bucket_bits": 0, "base": [], "deltas": deltas}
            fetched: list[str] = []

            def download(url: str, dest: Path) -> None:
                fetched.append(url)
                dest.write_bytes(Path(url).read_bytes())

            old = records_module._ROW_GROUP
            records_module._ROW_GROUP = 100
            try:
                ds = records_module.MergedDataset.from_plan(plan, Path(tmp) / "job", download)
            finally:
                records_module._ROW_GROUP = old
            expected = records_module.merge_records(recs)
            self.assertEqual(len(fetched), 3)
            self.assertEqual(len(ds), len(expected))
            self.assertEqual(list(ds), expected)
            self.assertEqual(ds[-1], expected[-1])
            self.assertEqual(ds[3:5], expected[3:5])
            with self.assertRaises(IndexError):
                ds[len(ds)]
            self.assertEqual(
                ds.heads[:50],
                [{k: r[k] for k in ("id", "session_id", "group_id") if k in r} for r in expected[:50]],
            )
            picked = ds.select([7, 2, 300])
            self.assertEqual(list(picked), [expected[7], expected[2], expected[300]])
            self.assertEqual(len(picked), 3)
            self.assertFalse((Path(tmp) / "job" / "segments").exists())

    def test_an_empty_plan_is_an_empty_dataset(self) -> None:
        from grad_trainer.records import MergedDataset

        with tempfile.TemporaryDirectory() as tmp:
            ds = MergedDataset.from_plan({"bucket_bits": 0, "base": [], "deltas": []}, Path(tmp), lambda u, d: None)
            self.assertEqual((len(ds), list(ds)), (0, []))
