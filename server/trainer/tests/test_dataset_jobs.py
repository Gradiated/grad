"""Fold jobs (dataset_jobs.run_fold): minor folds into the delta, major folds into the base."""

from __future__ import annotations

import http.server
import os
import random
import threading
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb

from grad_trainer import dataset_jobs, dataset_sql, segments
from tests.test_segments import _as_records, _random_records


class _FoldHarness(unittest.TestCase):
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
            "base_rows": sum(int(f.get("rows") or 0) for f in self.base),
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
        self.events: list[dict[str, Any]] = []
        result = dataset_jobs.run_fold(spec, work, download=self._download, upload=self._upload, progress=self.events.append)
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


class FoldTest(_FoldHarness):
    def test_snapshot_base_preserves_physical_order_across_sequence_resets(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from grad_trainer.records import MergedDataset

        # A rebuilt snapshot is a single base file. Older native writers reset
        # seq every 16,384 rows. Resuming must preserve the same task indexes.
        ids = [str(i) for i in range(16_385)]
        part = self._part([{"id": key} for key in ids])
        plan = {"base": [dict(part, bucket=0)], "deltas": [], "bucket_bits": 0}
        path = part["url"]
        table = pq.read_table(path)
        for name, seq in (("legacy", [*range(16_384), 0]), ("current", range(len(ids)))):
            batch = table.set_column(table.schema.get_field_index("seq"), table.schema.field("seq"), pa.array(seq))
            pq.write_table(batch, path)
            ds = MergedDataset.from_plan(plan, self.dir / name, self._download)
            self.assertEqual([row["id"] for row in ds.heads[:]], ids)

    def test_training_streams_folded_deltas_in_order_and_applies_score_filters(self) -> None:
        from grad_trainer.records import MergedDataset

        rows = [
            {"id": "a", "messages": [{"role": "user", "content": "x" * 8000}], "group_id": "g"},
            {"id": "pending", "metadata": {"score_update": True}, "scores": {"ok": 1.0}},
            {"id": "hidden", "metadata": {"score_filter": {"has_feedback": True}}},
            {"id": "b", "expected_output": None, "metadata": {"tag": 3}},
            {"id": "c", "session_id": "s", "scores": {"ok": 1.0}, "metadata": {"score_filter": {"min_score": 0.5}}},
        ]
        with mock.patch.object(segments, "ROW_GROUP_BYTES", 1024):
            self._fold([self._part(rows)], "minor", 0)
        plan = {"deltas": self.delta}
        with mock.patch.object(dataset_sql, "sorted_sqls", side_effect=AssertionError("sorted folded payloads")):
            ds = MergedDataset.from_plan(plan, self.dir / "train", self._download)
        self.assertEqual([r["id"] for r in ds], ["a", "b", "c"])
        self.assertEqual(ds.heads[:], [{"id": "a", "group_id": "g"}, {"id": "b"}, {"id": "c", "session_id": "s"}])
        self.assertEqual(ds.select([2, 0])[1]["messages"], rows[0]["messages"])
        self.assertIsNone(ds[1]["expected_output"])
        self.assertNotIn("expected_output", ds[0])
        self.assertEqual(ds[2]["scores"], {"ok": 1.0})

    def test_unreadable_delta_metadata_uses_the_corrupt_segment_retry_path(self) -> None:
        import pyarrow as pa

        plan = dataset_sql.Plan.from_wire({"deltas": [{"bucket": 0, "url": "bad.parquet"}]})
        with mock.patch.object(dataset_sql.pq, "ParquetFile", side_effect=OSError("bad footer")):
            with self.assertRaises(pa.ArrowInvalid), dataset_sql.connect() as con:
                list(dataset_sql.training_batches(con, plan))

    def test_training_normalizes_different_delta_schemas(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from grad_trainer.records import MergedDataset

        files = [self._part([{"id": k, "group_id": k}]) for k in ("a", "b")]
        path = files[1]["url"]
        table = pq.read_table(path)
        pq.write_table(table.set_column(table.schema.get_field_index("payload"), "payload", table["payload"].cast(pa.large_string())), path)
        ds = MergedDataset.from_plan({"deltas": [dict(f, bucket=0) for f in files]}, self.dir / "train", self._download)
        self.assertEqual([r["group_id"] for r in ds], ["a", "b"])

    def test_training_packs_small_parts_without_crossing_byte_budget(self) -> None:
        import pyarrow.parquet as pq

        from grad_trainer.records import MergedDataset

        parts = [self._part([{"id": str(i), "group_id": str(i), "prompt": "x" * 2048}]) for i in range(12)]
        with mock.patch.object(segments, "ROW_GROUP_BYTES", 8192):
            ds = MergedDataset.from_plan({"deltas": parts}, self.dir / "train", self._download)
        groups = pq.read_metadata(ds.path).num_row_groups
        self.assertGreater(groups, 1)
        self.assertLess(groups, len(parts))
        self.assertEqual([r["group_id"] for r in ds], [str(i) for i in range(12)])

    def test_training_keeps_base_delta_reconciliation(self) -> None:
        from grad_trainer.records import MergedDataset

        self._fold([self._part([{"id": "a", "group_id": "original"}, {"id": "b", "group_id": "base"}])], "major", 0)
        self._fold([self._part([{"id": "a", "group_id": "new"}])], "minor", 0)
        ds = MergedDataset.from_plan({"base": self.base, "deltas": self.delta}, self.dir / "train", self._download)
        self.assertEqual(ds.heads[:], [{"id": "b", "group_id": "base"}, {"id": "a", "group_id": "new"}])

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
            self.assertGreaterEqual(out["records"], len(exact()))
            self.assertGreaterEqual(out["records"], len(provisional()))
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

    def test_provider_score_snapshot_replaces_changed_names_and_corrections(self) -> None:
        old = {"id": "p", "prompt": "question", "expected_output": "old correction", "scores": {"old": 0.9}}
        self._fold([self._part([old])], "major", 0)
        patch = {"id": "p", "prompt": "question", "scores": {"new": 0.6},
                 "metadata": {"score_filter": {"provider_snapshot": True}}}
        self._fold([self._part([patch])], "minor", 0)
        self.assertEqual(self._read()["p"]["scores"], {"new": 0.6})
        self.assertNotIn("expected_output", self._read()["p"])

        # A regular feedback overlay still merges after the provider's new complete snapshot.
        score = {"id": "p", "scores": {"manual": 1.0}, "metadata": {"score_update": True}}
        self._fold([self._part([score])], "major", 0)
        merged = self._read()["p"]
        self.assertEqual(merged["scores"], {"new": 0.6, "manual": 1.0})
        self.assertNotIn("expected_output", merged)

    def test_a_push_after_a_provider_snapshot_keeps_dropped_scores_dropped(self) -> None:
        old = {"id": "p", "prompt": "question", "expected_output": "old correction", "scores": {"old": 0.9}}
        self._fold([self._part([old])], "major", 0)
        snapshot = {"id": "p", "prompt": "question", "scores": {"new": 0.6},
                    "metadata": {"score_filter": {"provider_snapshot": True}}}
        self._fold([self._part([snapshot])], "minor", 0)
        pushed = {"id": "p", "prompt": "edited"}  # no score filter
        self._fold([self._part([pushed])], "minor", 0)
        # API readers overlay this delta row on the base: it must still mark the snapshot.
        (row,) = [r for f in self.delta for r in segments.read_records(f["url"]) if r["id"] == "p"]
        self.assertEqual(row["metadata"]["score_filter"], {"provider_snapshot": True})
        rows = [segments.record_to_row(r, i) for i, r in enumerate([old, snapshot, pushed])]
        exact = _as_records(segments.merge_rows(rows))["p"]
        self.assertEqual((exact["scores"], exact["prompt"]), ({"new": 0.6}, "edited"))
        self.assertNotIn("expected_output", exact)
        for fold in ("minor", "major"):
            if fold == "major":
                self._fold([], "major", 0)
            merged = self._read()["p"]
            self.assertEqual((merged["scores"], merged["prompt"]), ({"new": 0.6}, "edited"), fold)
            self.assertNotIn("expected_output", merged, fold)

    def test_a_minor_fold_counts_base_records_a_late_score_admits(self) -> None:
        # 100 traces shown only once they have feedback: none visible in the base.
        traces = [{"id": f"t{i}", "prompt": "p", "metadata": {"score_filter": {"has_feedback": True}}} for i in range(100)]
        out = self._fold([self._part(traces)], "major", 0)
        self.assertEqual(out["records"], 0)
        feedback = [{"id": f"t{i}", "metadata": {"score_update": True}, "scores": {"user_feedback": 1.0}} for i in range(50)]
        out = self._fold([self._part(feedback)], "minor", 0)
        self.assertEqual(len(self._read()), 50)
        self.assertGreaterEqual(out["records"], 50, "an upper bound, never under the readers' count")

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

    def test_a_major_fold_holds_one_bucket_on_disk_at_a_time(self) -> None:
        records = [{"id": f"r{i}", "prompt": "p" * 50} for i in range(400)]
        self._fold([self._part(records)], "major", 2)
        late = [{"id": r["id"], "metadata": {"score_update": True}, "scores": {"s": 1.0}} for r in records[::7]]
        work = self.dir / f"job-{self.n}"  # the next _fold's workdir
        seen: list[tuple[str, int, int]] = []
        download, upload = self._download, self._upload

        def held() -> tuple[int, int]:
            inputs = [d for d in (work / "inputs").glob("base-*")] if (work / "inputs").exists() else []
            outputs = {p.name.split("-")[1] for p in (work / "outputs").glob("base-*")} if (work / "outputs").exists() else set()
            return len(inputs), len(outputs)

        def watched_download(url: str, dest: Path) -> None:
            seen.append(("download", *held()))
            download(url, dest)

        def watched_upload(path: Path, sha: str, size: int) -> str:
            seen.append(("upload", *held()))
            return upload(path, sha, size)

        self._download, self._upload = watched_download, watched_upload  # type: ignore[method-assign]
        out = self._fold([self._part(late)], "major", 2)
        self.assertEqual(sorted(out["rewritten"]), [0, 1, 2, 3])
        self.assertTrue(any(kind == "download" for kind, _, _ in seen))
        # Never two buckets' base inputs, nor two buckets' outputs, on disk at once.
        self.assertTrue(all(inputs <= 1 and outputs <= 1 for _, inputs, outputs in seen), seen)

    def test_a_major_fold_signs_its_base_again_when_urls_expire(self) -> None:
        records = [{"id": f"r{i}", "prompt": "p"} for i in range(400)]
        self._fold([self._part(records)], "major", 2)
        expired = {f["url"] for f in self.base if f["bucket"] == 2}

        class Expired(Exception):
            status = 403

        download = self._download

        def picky(url: str, dest: Path) -> None:
            if url in expired:
                raise Expired(url)
            download(url, dest)

        signed = {"n": 0}

        def resign() -> dict[str, Any]:
            signed["n"] += 1
            fresh = []
            for f in self.base:  # the same files under new (copied) names
                copy = Path(f["url"]).with_name(f"fresh-{Path(f['url']).name}")
                shutil.copyfile(f["url"], copy)
                fresh.append({**f, "url": str(copy)})
            return {"base": fresh, "deltas": []}

        late = [{"id": r["id"], "metadata": {"score_update": True}, "scores": {"s": 1.0}} for r in records[::5]]
        spec = {"mode": "major", "input_bucket_bits": 2, "bucket_bits": 2, "base": self.base, "delta": [], "parts": [self._part(late)],
                "max_file_rows": 50, "base_records": 400, "base_rows": 400}  # fmt: skip
        result = dataset_jobs.run_fold(spec, self.dir / "resigned", download=picky, upload=self._upload, resign=resign)
        self.assertEqual(signed["n"], 1)
        self.assertEqual(sorted(result.payload["rewritten"]), [0, 1, 2, 3])
        self.assertEqual(result.payload["records"], 400)
        # A plan signed again must list the same files.
        with self.assertRaises(RuntimeError):
            dataset_jobs.run_fold(spec, self.dir / "changed", download=picky, upload=self._upload, resign=lambda: {"base": [], "deltas": []})
        # Without a way to sign again, the 403 stands (the attempt is handed back).
        with self.assertRaises(Expired):
            dataset_jobs.run_fold(spec, self.dir / "unsigned", download=picky, upload=self._upload)

    def test_folds_mix_a_merged_delta_with_new_parts(self) -> None:
        """The partition pass reads a written delta and ingest parts (different writers) together."""
        rng = random.Random(12)
        first = _random_records(rng, 300, 120)
        later = _random_records(rng, 300, 120)  # records, re-sends and score updates
        rows = lambda rs, at=0: [segments.record_to_row(r, at + i) for i, r in enumerate(rs)]  # noqa: E731
        self._fold([self._part(first)], "minor", 0)  # a delta, as write_delta writes it
        self.assertTrue(self.delta)
        out = self._fold([self._part(later[:150]), self._part(later[150:], sort=True)], "minor", 0)
        self.assertEqual(out["kind"], "delta")
        self.assertEqual(self._read(), _as_records(segments.merge_rows(rows(first + later))))
        # A split over the same delta plus more parts: exact, in 4 buckets.
        more = _random_records(rng, 200, 120)
        out = self._fold([self._part(more)], "major", 2)
        self.assertEqual(sorted(out["rewritten"]), [0, 1, 2, 3])
        self.assertEqual(self._read(), _as_records(segments.merge_rows(rows(first + later + more))))

    @unittest.skipUnless(Path("/proc/self/fd").is_dir(), "needs /proc")
    def test_a_fold_opens_its_parts_a_few_at_a_time(self) -> None:
        """Open files don't scale with the part count: 120 parts fold under a limit of ~40 more."""
        import resource

        rng = random.Random(5)
        batches = [_random_records(rng, 6, 300) for _ in range(120)]
        parts = [self._part(b) for b in batches]
        rows = [segments.record_to_row(r, i) for i, r in enumerate(r for b in batches for r in b)]
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")) + 40, hard))
        try:
            with mock.patch.dict(os.environ, {"GRAD_DATASET_PARTITION_THREADS": "2", "GRAD_DUCKDB_THREADS": "2"}):
                self._fold(parts[:60], "minor", 0)
                self._fold(parts[60:], "major", 2)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        self.assertEqual(self._read(), _as_records(segments.merge_rows(rows)))

    def test_folds_stay_exact_when_one_input_spans_several_bucket_files(self) -> None:
        """A rotated partition puts one input's rows for a bucket in several files, each
        numbering its rows from 0: the merge's pointer must name the file, not just the input
        (with (rank, frow) alone, two content rows joined to one id)."""
        rng = random.Random(33)
        first = _random_records(rng, 400, 150)  # one input: records, re-sends and score updates
        later = _random_records(rng, 400, 150)
        rows = lambda rs: [segments.record_to_row(r, i) for i, r in enumerate(rs)]  # noqa: E731
        with mock.patch.object(dataset_sql, "_PARTITION_FILE_GROUPS", 1), mock.patch.object(dataset_sql, "_PARTITION_FLUSH_BYTES", 1), \
                mock.patch.object(dataset_sql, "_PARTITION_BATCH_ROWS", (64, 64)):
            out = self._fold([self._part(first)], "minor", 0)
            self.assertEqual(out["records"], len(segments.merge_rows(rows(first))))
            self.assertEqual(self._read(), _as_records(segments.merge_rows(rows(first))))
            out = self._fold([self._part(later)], "major", 2)
            merged = segments.merge_rows(rows(first + later))
            self.assertEqual(out["records"], len(merged))
            self.assertEqual(self._read(), _as_records(merged))

    def test_more_buckets_than_partition_groups_merge_exactly(self) -> None:
        """Past 2^PARTITION_BITS buckets a fold partitions into groups and each bucket keeps its
        own hash range: a first base, a minor fold, a re-fold and a split, all exact."""
        rng = random.Random(21)
        batches = [_random_records(rng, 250, 150) for _ in range(4)]
        rows = lambda rs: [segments.record_to_row(r, i) for i, r in enumerate(rs)]  # noqa: E731
        with mock.patch.object(dataset_jobs, "PARTITION_BITS", 1):
            out = self._fold([self._part(batches[0])], "major", 3)
            self.assertEqual(sorted(out["rewritten"]), list(range(8)))
            self.assertEqual(self._read(), _as_records(segments.merge_rows(rows(batches[0]))))
            self._fold([self._part(batches[1])], "minor", 3)
            # A minor fold's reads are provisional (a re-sent record reads as the delta has it).
            every = rows(batches[0] + batches[1])
            self.assertEqual(self._read(), _as_records(segments.provisional_rows(every[:250], every[250:])))
            self._fold([self._part(batches[2])], "major", 3)
            self.assertEqual(self._read(), _as_records(segments.merge_rows(rows(batches[0] + batches[1] + batches[2]))))
            out = self._fold([self._part(batches[3])], "major", 5)
            self.assertEqual(sorted(out["rewritten"]), list(range(32)))
            self.assertEqual(self._read(), _as_records(segments.merge_rows(rows([r for b in batches for r in b]))))

    def test_a_fold_reports_its_progress(self) -> None:
        rng = random.Random(9)
        self._fold([self._part(_random_records(rng, 300, 200)), self._part(_random_records(rng, 300, 200))], "major", 2)
        steps = [e["step"] for e in self.events]
        self.assertEqual(steps[:2], ["downloaded", "partitioned"])
        buckets = [e for e in self.events if e["step"] == "bucket"]
        self.assertEqual([(e["done"], e["total"]) for e in buckets], [(1, 4), (2, 4), (3, 4), (4, 4)])
        self.assertEqual(self.events[0]["inputs"], 2)

    def test_a_major_fold_rewrites_only_touched_buckets(self) -> None:
        records = [{"id": f"r{i}", "prompt": "p", "timestamp": f"2025-01-{1 + i % 28:02d}"} for i in range(400)]
        self._fold([self._part(records)], "major", 2)
        one = next(r["id"] for r in records if segments.bucket_of(segments.id_hash(r["id"]), 2) == 3)
        out = self._fold([self._part([{"id": one, "metadata": {"score_update": True}, "scores": {"s": 1.0}}])], "major", 2)
        self.assertEqual(out["rewritten"], [3])
        self.assertEqual(out["records"], 400)
        self.assertEqual(self._read()[one]["scores"], {"s": 1.0})


class PartitionTest(unittest.TestCase):
    """partition_by_bucket: a fold reads each input once, not once per bucket."""

    def test_each_input_is_read_once_into_its_buckets(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = random.Random(1)
            inputs = []
            for k in range(3):
                path = root / f"in-{k}.parquet"
                segments.encode_records(_random_records(rng, 400, 300), path)
                inputs.append(str(path))
            opened: list[str] = []
            real = pq.ParquetFile

            def counting(path: Any, *a: Any, **kw: Any) -> Any:
                opened.append(str(path))
                return real(path, *a, **kw)

            for workers in (1, 2, 3):
                opened.clear()
                with mock.patch.object(pq, "ParquetFile", counting):
                    out = dataset_sql.partition_by_bucket(inputs, 2, root / f"out-{workers}", workers=workers)
                self.assertEqual(sorted(opened), sorted(inputs), "one open per input")
                total = 0
                for bucket, paths in out.items():
                    self.assertLessEqual(len(paths), workers)
                    table = pa.concat_tables([pq.read_table(p) for p in paths])
                    total += table.num_rows
                    self.assertTrue(all(segments.bucket_of(h, 2) == bucket for h in table.column("id_hash").to_pylist()))
                    ranks = table.column("rank").to_pylist()
                    self.assertEqual(ranks, sorted(ranks), "inputs stay in order within a bucket")
                self.assertEqual(total, sum(pq.ParquetFile(p).metadata.num_rows for p in inputs))
            self.assertEqual(dataset_sql.partition_by_bucket([], 2, root / "none"), {})

    def _inputs(self, root: Path, sizes: list[int]) -> list[str]:
        rng = random.Random(3)
        paths = []
        for k, n in enumerate(sizes):
            path = root / f"in-{k}.parquet"
            segments.encode_records(_random_records(rng, n, 300) if n else [], path)
            paths.append(str(path))
        return paths

    def test_inputs_are_deleted_once_read_and_empty_ones_make_no_files(self) -> None:
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self._inputs(root, [200, 0, 200, 200])
            left: list[list[str]] = []
            real = pq.ParquetFile

            def opening(path: Any, *a: Any, **kw: Any) -> Any:
                left.append([p for p in inputs if Path(p).exists()])
                return real(path, *a, **kw)

            with mock.patch.object(pq, "ParquetFile", opening):
                out = dataset_sql.partition_by_bucket(inputs, 2, root / "out", workers=1, consume=True)
            # Each open sees the earlier inputs gone: the disk never holds them all plus copies.
            self.assertEqual(left, [inputs, inputs[1:], inputs[2:], inputs[3:]])
            self.assertFalse(any(Path(p).exists() for p in inputs))
            self.assertEqual(sum(pq.ParquetFile(p).metadata.num_rows for ps in out.values() for p in ps), 600)
            # A zero-row part alone makes no bucket file.
            (root / "e").mkdir()
            self.assertEqual(dataset_sql.partition_by_bucket(self._inputs(root / "e", [0]), 0, root / "none"), {})

    def test_bucket_files_rotate_keep_order_and_carry_no_statistics(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self._inputs(root, [300, 300, 300])
            # Every batch flushes and every 2 row groups start a file: an open writer's
            # metadata stays bounded however big the input.
            with mock.patch.object(dataset_sql, "_PARTITION_FILE_GROUPS", 2), mock.patch.object(dataset_sql, "_PARTITION_FLUSH_BYTES", 1), \
                    mock.patch.object(dataset_sql, "_PARTITION_BATCH_ROWS", (64, 64)):
                out = dataset_sql.partition_by_bucket(inputs, 1, root / "out", workers=1)
            total = 0
            for bucket, paths in out.items():
                self.assertGreater(len(paths), 1, "a bucket spans several files")
                for path in paths:
                    meta = pq.ParquetFile(path).metadata
                    self.assertLessEqual(meta.num_row_groups, 2)
                    self.assertIsNone(meta.row_group(0).column(0).statistics)
                table = pa.concat_tables([pq.read_table(p) for p in paths])
                total += table.num_rows
                ranks = table.column("rank").to_pylist()
                self.assertEqual(ranks, sorted(ranks), "files listed in order keep ingestion order")
            self.assertEqual(total, 900)

    def test_a_stop_is_checked_between_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = self._inputs(root, [50, 50, 50])
            calls = iter([False, True])
            with self.assertRaises(InterruptedError):
                dataset_sql.partition_by_bucket(inputs, 2, root / "out", workers=1, should_stop=lambda: next(calls))

    def test_batches_are_sized_by_bytes(self) -> None:
        self.assertEqual(dataset_sql._batch_rows(200), 16384)
        self.assertEqual(dataset_sql._batch_rows(32 << 10), 256)
        self.assertEqual(dataset_sql._batch_rows(4 << 20), 64)
        gb = 1 << 30
        with mock.patch.dict(os.environ, {"GRAD_DATASET_PARTITION_THREADS": ""}), mock.patch.object(dataset_sql.limits, "cpus", return_value=8.0):
            with mock.patch.object(dataset_sql.limits, "available_memory", return_value=2 * gb):
                narrow = dataset_sql.partition_workers(100, 6, 2 << 10)
                wide = dataset_sql.partition_workers(100, 6, 1 << 20)
            self.assertGreaterEqual(narrow, wide)
            self.assertEqual(wide, 1, "1 MB rows: 64-row batches and a row per bucket fill a 2 GB pool's quarter")

    @unittest.skipUnless(Path("/proc/self/status").is_file(), "needs /proc")
    def test_wide_rows_partition_in_bounded_memory(self) -> None:
        """32 KB rows (agent traces): 5,000 of them (160 MB) in one input. At a fixed 16k-row
        batch the pass decoded the whole input at once, several times over (575 MB here; a 2 GiB
        fold was killed). Batches of about 8 MB keep it to a row group and a few buffers."""
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "wide.parquet"
            records = [{"id": f"w{i}", "prompt": os.urandom(16 << 10).hex()} for i in range(5000)]
            segments.encode_records(records, path)
            del records
            probe = (
                "import sys\n"
                "from pathlib import Path\n"
                "from grad_trainer import dataset_sql\n"
                "hwm = lambda: int(next(l for l in open('/proc/self/status') if l.startswith('VmHWM')).split()[1])\n"
                "before = hwm()\n"
                "out = dataset_sql.partition_by_bucket([sys.argv[1]], 2, Path(sys.argv[2]), workers=1)\n"
                "assert len(out) == 4, len(out)\n"
                "print((hwm() - before) >> 10)\n"
            )
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")])}
            done = subprocess.run([sys.executable, "-c", probe, str(path), str(root / "out")], env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            grew = int(done.stdout.split()[-1])
            self.assertLess(grew, 400, f"peak grew {grew} MB partitioning 160 MB of wide rows")


class FilterExportTest(_FoldHarness):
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

    def test_exports_provider_raw_only_when_requested(self) -> None:
        import gzip
        import json

        import pyarrow.parquet as pq

        raw = {"version": 1, "objects": [{"id": "vendor-1", "payload": {"observed": True}}]}
        record = {"id": "r1", "prompt": "text", "raw": raw}
        self._fold([self._part([record])], "major", 0)
        for fmt in ("jsonl", "parquet"):
            for include_raw in (False, True):
                result = dataset_jobs.run_export(
                    {"plan": self._wire(), "format": fmt, "include_raw": include_raw},
                    self.dir / f"export-{fmt}-{include_raw}",
                    download=self._download,
                    upload=self._upload,
                )
                path = self.uploads[result.payload["files"][0]["upload_id"]]
                if fmt == "jsonl":
                    with gzip.open(path, "rt") as stream:
                        exported = json.loads(stream.readline())
                else:
                    exported = segments.row_to_record(pq.read_table(path).to_pylist()[0], admitted=True)
                self.assertEqual(exported, record if include_raw else {"id": "r1", "prompt": "text"})


    def test_parquet_exports_omit_provider_sync_bookkeeping_like_jsonl(self) -> None:
        import gzip
        import json

        import pyarrow.parquet as pq

        bookkeeping = {"_grad_provider_revisions": [["observation", "o", None, "h"]], "_grad_provider_project": "p",
                       "_grad_source_id": "s", "_grad_source_filter": "f"}
        synced = {"id": "r1", "prompt": "text", "scores": {"q": 0.9},
                  "metadata": {"env": "prod", **bookkeeping, "score_filter": {"min_score": 0.5, "provider_snapshot": True}}}
        plain = {"id": "r2", "prompt": "text"}
        self._fold([self._part([synced, plain])], "major", 0)
        exported = {}
        for fmt in ("jsonl", "parquet"):
            result = dataset_jobs.run_export(
                {"plan": self._wire(), "format": fmt}, self.dir / f"export-{fmt}", download=self._download, upload=self._upload
            )
            path = self.uploads[result.payload["files"][0]["upload_id"]]
            if fmt == "jsonl":
                with gzip.open(path, "rt") as stream:
                    exported[fmt] = {r["id"]: r for r in map(json.loads, stream)}
            else:
                rows = pq.read_table(path).to_pylist()
                self.assertEqual({r["id"]: (r["metadata"], r["score_filter"]) for r in rows},
                                 {"r1": ([("env", '"prod"')], None), "r2": (None, None)})
                exported[fmt] = {r["id"]: segments.row_to_record(r) for r in rows}
        self.assertEqual(exported["parquet"], exported["jsonl"])
        self.assertEqual(exported["jsonl"]["r1"]["metadata"], {"env": "prod"})


    def test_a_jsonl_exports_close_error_reaches_the_job(self) -> None:
        """The close writes the last block and the gzip trailer: its error (a full disk) fails
        the export instead of uploading a truncated file as complete."""
        pipe = dataset_jobs._GzipPipe(self.dir / "y.jsonl.gz")
        pipe.write(b"{}\n")
        with mock.patch.object(pipe._file, "close", side_effect=OSError("No space left on device")):
            with self.assertRaises(OSError):
                pipe.close()
        pipe.abort()

    def test_a_jsonl_exports_compression_error_reaches_the_job(self) -> None:
        """The gzip thread's error (a full disk) fails the export, and nothing hangs."""
        pipe = dataset_jobs._GzipPipe(self.dir / "x.jsonl.gz")
        with mock.patch.object(pipe._file, "write", side_effect=OSError("No space left on device")):
            for _ in range(10):  # more than the queue holds: the producer never blocks
                try:
                    pipe.write(b"{}\n")
                except OSError:
                    break
            with self.assertRaises(OSError):
                pipe.close()
        pipe.abort()


class _RangeFiles(http.server.BaseHTTPRequestHandler):
    """Serves a directory with Range requests (as S3 does), counting the bytes sent."""

    root: Path
    sent = 0

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(head=True)

    def do_GET(self) -> None:  # noqa: N802
        self._serve(head=False)

    def _serve(self, head: bool) -> None:
        path = self.root / self.path.split("?")[0].lstrip("/")
        if not path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, b = rng[6:].split("-")
            start, end = (int(a), int(b) if b else size - 1) if a else (size - int(b), size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if not head:
            with path.open("rb") as fh:
                fh.seek(start)
                data = fh.read(end - start + 1)
            self.wfile.write(data)
            type(self).sent += len(data)

    def log_message(self, *_args: object) -> None:
        pass


class RemoteReadTest(FilterExportTest):
    """Filter and export jobs read the plan in place over its URLs (DuckDB httpfs)."""

    def setUp(self) -> None:
        super().setUp()
        handler = type("Files", (_RangeFiles,), {"root": self.store, "sent": 0})
        self.files = handler
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.http = f"http://127.0.0.1:{self.server.server_address[1]}"
        con = duckdb.connect()
        try:
            con.execute("INSTALL httpfs")
            con.execute("LOAD httpfs")
        except duckdb.Error:
            self.skipTest("DuckDB httpfs is not available here")

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def _wire(self) -> dict[str, Any]:
        wire = super()._wire()
        url = lambda f: f"{self.http}/{Path(f['url']).name}"  # noqa: E731
        return {**wire, "base": [{**f, "url": url(f)} for f in wire["base"]], "deltas": [{**d, "url": url(d)} for d in wire["deltas"]]}

    def _download(self, url: str, dest: Path) -> None:
        if url.startswith("http"):
            raise AssertionError(f"downloaded {url}: a remote plan reads in place")
        super()._download(url, dest)

    def test_a_time_filter_reads_only_the_row_groups_it_needs(self) -> None:
        # Payloads big enough that data, not footers, dominates what is read.
        rng = random.Random(4)
        text = lambda: " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "omega"]) + str(rng.randrange(999)) for _ in range(600))  # noqa: E731
        records = [{"id": f"r{i}", "prompt": text(), "timestamp": f"2025-0{1 + i % 9}-01T00:00:00Z"} for i in range(450)]
        self._fold([self._part(records)], "major", 0)
        plan, merged = self._wire(), self._read()

        def run(flt: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
            self.files.sent = 0
            spec = {"plan": plan, "filter": flt, "max_part_rows": 40}
            result = dataset_jobs.run_filter(spec, self.dir / f"remote-{self.n}", download=self._download, upload=self._upload)
            self.n += 1
            return self._parts_records(result.payload), self.files.sent

        everything, all_bytes = run({})
        self.assertEqual(len(everything), len(merged))
        got, sept_bytes = run({"created_after": "2025-09-01"})
        self.assertEqual(sorted(r["id"] for r in got), sorted(i for i, r in merged.items() if r["timestamp"] >= "2025-09"))
        self.assertLess(sept_bytes, all_bytes * 0.8, "base files outside the range send only their footers")

    def test_a_local_disk_error_is_not_a_remote_failure(self) -> None:
        self.assertTrue(dataset_jobs._remote_failure(duckdb.HTTPException("HTTP 403")))
        self.assertTrue(dataset_jobs._remote_failure(duckdb.IOException("IO Error: Could not read https://s3.test/a")))
        self.assertFalse(dataset_jobs._remote_failure(duckdb.IOException("IO Error: No space left on device: /tmp/duckdb")))
        plan, _ = self._version()
        calls = {"n": 0}

        def full(*_a: Any, **_k: Any) -> Any:
            calls["n"] += 1
            raise duckdb.IOException("Could not write file \"/work/duckdb-tmp/x\": No space left on device")

        with mock.patch.object(dataset_sql, "iter_merged", full), self.assertRaises(duckdb.IOException):
            dataset_jobs.run_export({"plan": plan, "format": "jsonl"}, self.dir / "full", download=self._download, upload=self._upload)
        self.assertEqual(calls["n"], 1, "no retry from downloads")

    def test_a_failed_remote_read_falls_back_to_downloads(self) -> None:
        plan, merged = self._version()
        real = dataset_sql.iter_merged
        calls = {"n": 0}

        def flaky(con: Any, p: Any, **kw: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise duckdb.HTTPException("HTTP 403 (the presigned URL expired)")
            return real(con, p, **kw)

        local = {**plan, "base": [{**f, "url": str(self.store / Path(f["url"]).name)} for f in plan["base"]],
                 "deltas": [{**d, "url": str(self.store / Path(d["url"]).name)} for d in plan["deltas"]]}  # fmt: skip
        with mock.patch.object(dataset_sql, "iter_merged", flaky), mock.patch.object(dataset_jobs, "_remote_plan", return_value=None):
            result = dataset_jobs.run_export({"plan": local, "format": "jsonl", "max_file_rows": 1000}, self.dir / "e", download=self._download, upload=self._upload)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sum(f["rows"] for f in result.payload["files"]), len(merged))


if __name__ == "__main__":
    unittest.main()
