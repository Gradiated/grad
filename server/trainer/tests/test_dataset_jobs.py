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
            "base": self.base,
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
        plan = dataset_sql.Plan(bits=self.bits, base=base, deltas=[f["url"] for f in self.delta])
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
        seen: list[dict[str, Any]] = []

        def expected() -> dict[str, dict[str, Any]]:
            rows = [segments.record_to_row(r, i) for i, r in enumerate(seen)]
            return _as_records(segments.merge_rows(rows))

        # Minor folds without a base: the delta holds the whole dataset.
        for chunk in chunks[:3]:
            seen += chunk
            out = self._fold([self._part(chunk)], "minor", 0)
            self.assertEqual((out["kind"], len(out["files"])), ("delta", 1))
            self.assertEqual(self._read(), expected())
            self.assertEqual(out["records"], len(expected()))

        # The split: a major fold into 4 buckets (2 bits) from no base.
        seen += chunks[3]
        out = self._fold([self._part(chunks[3], sort=True)], "major", 2)
        self.assertEqual(out["kind"], "base")
        self.assertEqual(sorted(out["rewritten"]), [0, 1, 2, 3])
        self.assertTrue(any(f["ordinal"] > 0 for f in out["files"]), "buckets split past max_file_rows")
        self.assertEqual(self._read(), expected())
        self.assertEqual(out["records"], len(expected()))

        # Minor folds over the base: a delta file per touched bucket.
        for chunk in chunks[4:6]:
            seen += chunk
            out = self._fold([self._part(chunk)], "minor", 2)
            self.assertEqual(out["kind"], "delta")
            self.assertEqual(self._read(), expected())
            self.assertEqual(out["records"], len(expected()))

        # A major fold touching only some buckets keeps the others' files.
        late = [{"id": r["id"], "metadata": {"score_update": True}, "scores": {"late": 1.0}} for r in seen if segments.bucket_of(segments.id_hash(r["id"]), 2) == 1][:20]
        seen += late
        out = self._fold([self._part(late)], "major", 2)
        self.assertEqual(self._read(), expected())
        self.assertEqual(out["records"], len(expected()))

        seen += chunks[6] + chunks[7]
        self._fold([self._part(chunks[6]), self._part(chunks[7])], "minor", 2)
        out = self._fold([], "major", 2)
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
