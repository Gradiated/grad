"""Fold jobs (dataset_jobs.run_fold): minor folds into the delta, major folds into the base."""

from __future__ import annotations

import random
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from grad_trainer import dataset_jobs, dataset_sql, segments
from tests.test_segments import _as_records, _random_records


class FoldTest(unittest.TestCase):
    """Drives run_fold the way grad-server does: each fold's files become the next fold's inputs."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.store = self.dir / "store"
        self.store.mkdir()
        self.n = 0
        self.uploads: dict[str, Path] = {}
        # The dataset's ready state, as the catalog holds it.
        self.bits = 0
        self.base: list[dict[str, Any]] = []
        self.delta: list[dict[str, Any]] = []

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _download(self, url: str, dest: Path) -> None:
        shutil.copyfile(url, dest)

    def _upload(self, path: Path, sha: str, size: int) -> str:
        kept = self.store / f"{sha}.parquet"
        shutil.copyfile(path, kept)
        self.uploads[sha] = kept
        return sha

    def _part(self, records: list[dict[str, Any]], sort: bool = False) -> dict[str, Any]:
        self.n += 1
        path = self.store / f"part-{self.n}.parquet"
        old = segments.SORT_ABOVE_ROWS
        segments.SORT_ABOVE_ROWS = 0 if sort else old
        try:
            info = segments.encode_records(records, path)
        finally:
            segments.SORT_ABOVE_ROWS = old
        return {"url": str(path), "bytes": path.stat().st_size, "rows": info.rows}

    def _fold(self, parts: list[dict[str, Any]], mode: str, bits: int) -> dict[str, Any]:
        spec = {
            "mode": mode,
            "input_bucket_bits": self.bits,
            "bucket_bits": bits,
            # As grad-server sends it: base files for a major fold only, and the base's count.
            "base": self.base if mode == "major" else [],
            "base_records": sum(int(f.get("records") or 0) for f in self.base),
            "delta": self.delta,
            "parts": parts,
            "max_file_rows": 50,
        }
        work = self.dir / f"job-{self.n}"
        self.n += 1
        result = dataset_jobs.run_fold(spec, work, download=self._download, upload=self._upload)
        files = [
            {"bucket": f["bucket"], "url": str(self.uploads[f["upload_id"]]), "rows": f["rows"], "records": f["records"], "bytes": 1}
            for f in result.payload["files"]
        ]
        if result.payload["kind"] == "delta":
            self.delta = files
        else:
            kept = [f for f in self.base if f["bucket"] not in result.payload["rewritten"]] if bits == self.bits else []
            self.base, self.delta = kept + files, []
        self.bits = bits
        return result.payload

    def _read(self) -> dict[str, dict[str, Any]]:
        base: list[list[str]] = [[] for _ in range(1 << self.bits)]
        for f in self.base:
            base[f["bucket"]].append(f["url"])
        # As a worker's read plan (Plan.from_wire): merged deltas, each with its bucket.
        plan = dataset_sql.Plan(
            bits=self.bits, base=base, deltas=[f["url"] for f in self.delta], merged=True, delta_buckets=[f["bucket"] for f in self.delta]
        )
        con = dataset_sql.connect(threads=2)
        try:
            rows = [r for b in dataset_sql.iter_merged(con, plan) for r in b.to_pylist()]
        finally:
            con.close()
        return _as_records(rows)

    def test_minor_then_major_folds_equal_the_reference_merge(self) -> None:
        rng = random.Random(3)
        records = _random_records(rng, 2400, 500)
        chunks = [records[i : i + 300] for i in range(0, 2400, 300)]
        based: list[dict[str, Any]] = []  # folded into the base
        since: list[dict[str, Any]] = []  # since the last major fold

        def rows(rs: list[dict[str, Any]], at: int = 0) -> list[dict[str, Any]]:
            return [segments.record_to_row(r, at + i) for i, r in enumerate(rs)]

        def exact() -> dict[str, dict[str, Any]]:
            return _as_records(segments.merge_rows(rows(based + since)))

        def provisional() -> dict[str, dict[str, Any]]:
            # What readers show before the next major fold (docs: "Provisional reads").
            return _as_records(segments.provisional_rows(rows(based), rows(since, len(based))))

        def major() -> None:
            based.extend(since)
            since.clear()

        # Minor folds without a base: the delta holds the whole dataset, merged exactly.
        for chunk in chunks[:3]:
            since += chunk
            out = self._fold([self._part(chunk)], "minor", 0)
            self.assertEqual((out["kind"], len(out["files"])), ("delta", 1))
            self.assertEqual(self._read(), exact())
            self.assertEqual(out["records"], len(exact()))

        # The split: a major fold into 4 buckets (2 bits) from no base.
        since += chunks[3]
        out = self._fold([self._part(chunks[3], sort=True)], "major", 2)
        major()
        self.assertEqual(out["kind"], "base")
        self.assertEqual(sorted(out["rewritten"]), [0, 1, 2, 3])
        self.assertTrue(any(f["ordinal"] > 0 for f in out["files"]), "buckets split past max_file_rows")
        self.assertEqual(self._read(), exact())
        self.assertEqual(out["records"], len(exact()))
        base_records = out["records"]

        # Minor folds over the base: never read the base; reads are provisional, and the
        # count is the base's plus the delta's (an upper bound).
        for chunk in chunks[4:6]:
            since += chunk
            out = self._fold([self._part(chunk)], "minor", 2)
            self.assertEqual(out["kind"], "delta")
            self.assertEqual(self._read(), provisional())
            delta_only = _as_records(segments.merge_rows(rows(since)))
            self.assertEqual(out["records"], base_records + len(delta_only))
            self.assertGreaterEqual(out["records"], len(exact()))
        self.assertNotEqual(provisional(), exact(), "re-sent records differ until the major fold")

        # A major fold touching only some buckets keeps the others' files, and is exact again.
        late = [{"id": r["id"], "metadata": {"score_update": True}, "scores": {"late": 1.0}} for r in based if segments.bucket_of(segments.id_hash(r["id"]), 2) == 1][:20]
        since += late
        out = self._fold([self._part(late)], "major", 2)
        major()
        self.assertEqual(self._read(), exact())
        self.assertEqual(out["records"], len(exact()))

        since += chunks[6] + chunks[7]
        self._fold([self._part(chunks[6]), self._part(chunks[7])], "minor", 2)
        self.assertEqual(self._read(), provisional())
        out = self._fold([], "major", 2)
        major()
        self.assertEqual(self._read(), exact())
        self.assertEqual(out["records"], len(exact()))

    def test_a_minor_fold_never_downloads_the_base(self) -> None:
        records = [{"id": f"r{i}", "prompt": "p"} for i in range(200)]
        self._fold([self._part(records)], "major", 0)
        fetched: list[str] = []
        download = self._download
        self._download = lambda url, dest: (fetched.append(url), download(url, dest))[1]  # type: ignore[method-assign]
        part = self._part([{"id": "new", "prompt": "q"}])
        out = self._fold([part], "minor", 0)
        self.assertEqual(fetched, [part["url"]])
        self.assertEqual(out["records"], 201)

    def test_a_one_bucket_base_splits_on_a_later_major_fold(self) -> None:
        rng = random.Random(8)
        records = _random_records(rng, 900, 400)
        seen: list[dict[str, Any]] = []

        def expected() -> dict[str, dict[str, Any]]:
            rows = [segments.record_to_row(r, i) for i, r in enumerate(seen)]
            return _as_records(segments.merge_rows(rows))

        seen += records[:300]
        out = self._fold([self._part(records[:300])], "major", 0)  # a first base, one bucket
        self.assertEqual((out["kind"], out["rewritten"]), ("base", [0]))
        seen += records[300:450]
        self._fold([self._part(records[300:450])], "minor", 0)
        rows = [segments.record_to_row(r, i) for i, r in enumerate(seen)]
        self.assertEqual(self._read(), _as_records(segments.provisional_rows(rows[:300], rows[300:])))
        seen += records[450:]
        out = self._fold([self._part(records[450:])], "major", 2)  # the split
        self.assertEqual(sorted(out["rewritten"]), [0, 1, 2, 3])
        self.assertEqual({f["bucket"] for f in self.base}, {0, 1, 2, 3})
        self.assertEqual(self._read(), expected())
        self.assertEqual(out["records"], len(expected()))

    def test_a_major_fold_rewrites_only_touched_buckets(self) -> None:
        records = [{"id": f"r{i}", "prompt": "p", "timestamp": f"2025-01-{1 + i % 28:02d}"} for i in range(400)]
        self._fold([self._part(records)], "major", 2)
        one = next(r["id"] for r in records if segments.bucket_of(segments.id_hash(r["id"]), 2) == 3)
        out = self._fold([self._part([{"id": one, "metadata": {"score_update": True}, "scores": {"s": 1.0}}])], "major", 2)
        self.assertEqual(out["rewritten"], [3])
        self.assertEqual(out["records"], 400)
        self.assertEqual(self._read()[one]["scores"], {"s": 1.0})


if __name__ == "__main__":
    unittest.main()


class FilterExportTest(FoldTest):
    """Filter and export jobs over a folded version (a base and a delta)."""

    def _version(self) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        records = [
            {"id": f"r{i}", "prompt": "p", "timestamp": f"2025-0{1 + i % 9}-01T00:00:00Z",
             "scores": {"q": (i % 10) / 10}, "metadata": {"env": "prod" if i % 3 else "dev", "n": i % 4}}
            for i in range(300)
        ]  # fmt: skip
        self._fold([self._part(records)], "major", 2)
        late = [{"id": f"r{i}", "metadata": {"score_update": True}, "scores": {"q": 1.0}} for i in range(0, 300, 7)]
        self._fold([self._part(late)], "minor", 2)
        return self._wire(), self._read()

    def _wire(self) -> dict[str, Any]:
        return {
            "bucket_bits": self.bits,
            "base": [{"bucket": f["bucket"], "url": f["url"], "bytes": 1, "rows": f["rows"]} for f in self.base],
            "deltas": [{"bucket": f["bucket"], "url": f["url"], "bytes": 1, "rows": f["rows"]} for f in self.delta],
        }

    def _parts_records(self, payload: dict[str, Any], key: str = "parts") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in payload[key]:
            out += segments.read_records(self.uploads[p["upload_id"]])
        return out

    def test_filters_run_on_the_merged_version(self) -> None:
        plan, merged = self._version()

        def run(flt: dict[str, Any], sample: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            spec = {"plan": plan, "filter": flt, "sample": sample, "max_part_rows": 40}
            result = dataset_jobs.run_filter(spec, self.dir / f"f-{self.n}", download=self._download, upload=self._upload)
            self.n += 1
            return self._parts_records(result.payload)

        high = run({"scores": {"q": ">=0.9"}})
        # Late scores count: r0, r7, ... reached 1.0 after the base was written.
        self.assertEqual(sorted(r["id"] for r in high), sorted(i for i, r in merged.items() if r["scores"]["q"] >= 0.9))
        self.assertIn("r7", {r["id"] for r in high})
        self.assertTrue(all(r == merged[r["id"]] for r in high))
        prod = run({"metadata": {"env": "prod", "n": 1}, "created_after": "2025-03-01", "created_before": "2025-06-01"})
        want = [i for i, r in merged.items() if r["metadata"]["env"] == "prod" and r["metadata"]["n"] == 1 and "2025-03" <= r["timestamp"][:7] < "2025-06"]
        self.assertEqual(sorted(r["id"] for r in prod), sorted(want))
        self.assertEqual(sorted(r["id"] for r in run({"ids": ["r1", "r2", "nope"]})), ["r1", "r2"])
        self.assertEqual(len(run({})), 300)
        sample = run({"metadata": {"env": "prod"}}, {"size": 25, "seed": 3})
        self.assertEqual(len(sample), 25)
        self.assertEqual(sample, run({"metadata": {"env": "prod"}}, {"size": 25, "seed": 3}), "a seed's sample is stable")
        self.assertNotEqual({r["id"] for r in sample}, {r["id"] for r in run({"metadata": {"env": "prod"}}, {"size": 25, "seed": 4})})
        with self.assertRaises(ValueError):
            run({"scores": {"q": "about 3"}})

    def test_exports_jsonl_and_parquet(self) -> None:
        import gzip as gz
        import json as js

        import pyarrow.parquet as pq

        plan, merged = self._version()
        for fmt in ("jsonl", "parquet"):
            spec = {"plan": plan, "format": fmt, "max_file_rows": 70}
            result = dataset_jobs.run_export(spec, self.dir / f"e-{fmt}", download=self._download, upload=self._upload)
            files = result.payload["files"]
            self.assertEqual(sum(f["rows"] for f in files), 300)
            self.assertEqual(len(files), 5)
            if fmt == "jsonl":
                got = [js.loads(line) for f in files for line in gz.open(self.uploads[f["upload_id"]], "rt")]
                self.assertEqual({r["id"]: r for r in got}, merged)
            else:
                table = pq.read_table([str(self.uploads[f["upload_id"]]) for f in files])
                self.assertNotIn("kind", table.column_names)
                got = [segments.row_to_record(r, admitted=True) for r in table.to_pylist()]
                self.assertEqual({r["id"]: r for r in got}, merged)
