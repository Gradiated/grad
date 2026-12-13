"""bulk_import: a JSONL file parsed by a process pool, one part per chunk, equals the per-row path."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from grad_trainer import bulk_import, dataset_sql, import_runner, limits, parts, segments
from tests.test_segments import _random_records


def _lines(rng: random.Random) -> list[str]:
    """Trace records with every kind of row a real upload has."""
    out = [json.dumps(r) for r in _random_records(rng, 400, 150)]
    out += [json.dumps({"messages": [{"role": "user", "content": f"no id {i}"}]}) for i in range(30)]
    out += ["{not json", "", "   ", '"a string"', json.dumps({"metadata": {"env": "x"}})]
    out += [json.dumps({"id": "bad", "messages": [{"role": 7, "content": "x"}]})]  # schema-invalid
    out += [json.dumps({"metadata": {"score_update": True}, "scores": {"a": 1}})]  # an update needs an id
    rng.shuffle(out)
    return out


class BulkImportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write(self, lines: list[str], name: str = "in.jsonl", gz: bool = False) -> Path:
        path = self.dir / name
        data = ("\n".join(lines) + "\n").encode()
        path.write_bytes(gzip.compress(data) if gz else data)
        return path

    def _bulk(self, path: Path, workdir: str, **kw: Any) -> tuple[bulk_import.BulkResult, list[dict[str, Any]], list[str]]:
        got: list[dict[str, Any]] = []
        shas: list[str] = []
        seqs: list[int] = []

        def upload(part: parts.Part) -> None:
            seqs.append(part.seq)
            shas.append(hashlib.sha256(part.path.read_bytes()).hexdigest())
            got.extend(segments.read_records(part.path))

        result = bulk_import.run(path, None, workdir=self.dir / workdir, id_prefix="job:1", upload=upload, **kw)
        self.assertEqual(seqs, list(range(len(seqs))), "contiguous seqs in file order")
        return result, got, shas

    def _per_row(self, path: Path) -> tuple[Any, parts.PartWriter, list[dict[str, Any]]]:
        got: list[dict[str, Any]] = []
        writer = parts.PartWriter(self.dir / "seq", lambda p: got.extend(segments.read_records(p.path)), id_prefix="job:1")
        (self.dir / "seq").mkdir()
        summary = import_runner.emit_rows(import_runner.file_rows(path, "auto"), None, emit_batch=writer.write)
        writer.close()
        return summary, writer, got

    def test_jsonl_chunk_skips_the_binary_scan(self) -> None:
        chunk = bulk_import._Chunk(0, 1, [b'{"prompt":"test"}'])

        with mock.patch.object(import_runner, "contains_binary", side_effect=AssertionError) as scan:
            result = bulk_import._encode(chunk, None, str(self.dir), "job")

        scan.assert_not_called()
        self.assertEqual(result.summary.records, 1)

    def test_equals_the_per_row_path(self) -> None:
        path = self._write(_lines(random.Random(5)))
        summary, writer, want = self._per_row(path)
        result, got, _ = self._bulk(path, "bulk", workers=2, chunk_size=2048)
        self.assertGreater(result.parts, 10, "many chunks")
        # Same records in the same order; only generated ids differ (they name the chunk).
        strip = lambda rs: [{k: v for k, v in r.items() if not (k == "id" and str(v).startswith("rec_"))} for r in rs]  # noqa: E731
        self.assertEqual(strip(got), strip(want))
        self.assertEqual(len({r["id"] for r in got}), len({r["id"] for r in want}))
        self.assertTrue(any(segments.SCORE_UPDATE in (r.get("metadata") or {}) for r in got), "score updates are imported")
        self.assertEqual((result.summary.records, result.summary.skipped), (summary.records, summary.skipped))
        self.assertEqual(sorted(result.summary.errors), sorted(summary.errors), "same line numbers")
        self.assertEqual((result.dropped, sorted(result.reasons)), (writer.dropped, sorted(writer.reasons)))
        self.assertEqual(result.dropped, 1)
        self.assertFalse(list((self.dir / "bulk").glob("chunk-*")), "chunk files are cleaned up")

    def test_a_retry_writes_the_same_bytes_and_gzip_reads_the_same(self) -> None:
        lines = _lines(random.Random(9))
        _, first, shas = self._bulk(self._write(lines), "a", workers=3, chunk_size=4096)
        _, again, shas_again = self._bulk(self._write(lines), "b", workers=2, chunk_size=4096)
        self.assertEqual(shas, shas_again)
        _, zipped, _ = self._bulk(self._write(lines, "in.jsonl.gz", gz=True), "c", workers=2, chunk_size=4096)
        self.assertEqual(first, again)
        self.assertEqual(first, zipped)

    def test_a_stop_aborts_between_chunks(self) -> None:
        path = self._write(_lines(random.Random(2)))
        calls = 0

        def stop() -> None:
            nonlocal calls
            calls += 1
            if calls > 3:
                raise RuntimeError("stopped")

        with self.assertRaises(RuntimeError):
            bulk_import.run(path, None, workdir=self.dir / "s", id_prefix="j", upload=lambda p: None, check_stop=stop, workers=2, chunk_size=1024)

    def test_eligibility(self) -> None:
        jsonl = self._write(['{"id": "a", "prompt": "p", "completion": "c"}'] * 50)
        array = self.dir / "arr.json"
        array.write_text(json.dumps([{"id": "a", "prompt": "p"}] * 50))
        pq = self.dir / "seg.parquet"
        segments.encode_records([{"id": "a", "prompt": "p"}], pq)
        env = {"GRAD_IMPORT_BULK_MIN_BYTES": "30", "GRAD_IMPORT_PROCESSES": "2"}
        with mock.patch.dict(os.environ, env):
            self.assertTrue(bulk_import.eligible({"kind": "file", "path": str(jsonl)}, None))
            self.assertTrue(bulk_import.eligible({"kind": "file", "path": str(self._write(['{"a": 1}'] * 50, "z.gz", gz=True))}, None))
            self.assertFalse(bulk_import.eligible({"kind": "file", "path": str(array)}, None))
            self.assertFalse(bulk_import.eligible({"kind": "file", "path": str(pq), "format": "auto"}, None))
            self.assertFalse(bulk_import.eligible({"kind": "file", "path": str(jsonl), "format": "parquet"}, None))
            self.assertFalse(bulk_import.eligible({"kind": "hf", "repo": "x/y"}, None))
            self.assertFalse(bulk_import.eligible({"kind": "file", "path": str(jsonl)}, "nope"))
        with mock.patch.dict(os.environ, {**env, "GRAD_IMPORT_BULK_MIN_BYTES": str(10**9)}):
            self.assertFalse(bulk_import.eligible({"kind": "file", "path": str(jsonl)}, None))
        with mock.patch.dict(os.environ, {**env, "GRAD_IMPORT_PROCESSES": "1"}):
            self.assertFalse(bulk_import.eligible({"kind": "file", "path": str(jsonl)}, None))
        with mock.patch.dict(os.environ, {"GRAD_IMPORT_PROCESSES": ""}), mock.patch.object(bulk_import, "_available_memory", return_value=1):
            self.assertEqual(bulk_import.processes(), 1, "no free memory: one process")


    def test_the_pool_fits_the_container_not_the_host(self) -> None:
        def cgroup(files: dict[str, str]) -> Path:
            root = self.dir / f"cg-{len(list(self.dir.iterdir()))}"
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            return root

        gb = 1 << 30
        with mock.patch.dict(os.environ, {"GRAD_IMPORT_PROCESSES": "", "GRAD_IMPORT_BULK_CHUNK_BYTES": str(64 << 20)}), mock.patch.object(
            os, "sched_getaffinity", return_value=set(range(16)), create=True
        ):
            # cgroup v2, 2 CPUs: one process (the per-row path).
            small = cgroup({"cpu.max": "200000 100000", "memory.max": str(8 * gb), "memory.current": str(gb)})
            self.assertEqual(bulk_import.processes(small), 1)
            # 16 CPUs but 4 GB: half of it holds two 64 MiB chunks' pool processes.
            tight = cgroup({"cpu.max": "max 100000", "memory.max": str(4 * gb), "memory.current": "0"})
            self.assertEqual(bulk_import.processes(tight), 2)
            # cgroup v1, a 4-CPU quota and no memory limit.
            v1 = cgroup({"cpu/cpu.cfs_quota_us": "400000", "cpu/cpu.cfs_period_us": "100000", "memory/memory.limit_in_bytes": str((1 << 63) - 4096)})
            with mock.patch.object(bulk_import, "_available_memory", return_value=64 * gb):
                self.assertEqual(bulk_import.processes(v1), 3)
            self.assertEqual(bulk_import._cpus(v1), 4.0)
            # DuckDB gets 40% of the container's memory (a 2 Gi import pool: 819 MB).
            self.assertEqual(limits.memory_limit(small), 8 * gb)
            self.assertIsNone(limits.memory_limit(v1))
            with mock.patch.object(limits, "memory_limit", return_value=2 * gb):
                self.assertEqual(dataset_sql._default_memory(), "819MB")

    def test_partition_threads_fit_the_container(self) -> None:
        gb = 1 << 30
        with mock.patch.dict(os.environ, {"GRAD_DATASET_PARTITION_THREADS": ""}), mock.patch.object(limits, "cpus", return_value=16.0):
            with mock.patch.object(limits, "available_memory", return_value=2 * gb):
                # A quarter of 2 GB over ~290 MB per thread (8 MB batches, a 64 MB row group,
                # 64 buckets x ~3 MB of buffer and writer): one thread. 4 buckets (~108 MB): four.
                self.assertEqual(dataset_sql.partition_workers(100, 6), 1)
                self.assertEqual(dataset_sql.partition_workers(100, 2), 4)
            with mock.patch.object(limits, "available_memory", return_value=64 * gb):
                self.assertEqual(dataset_sql.partition_workers(100, 6), 8, "at most 8")
                self.assertEqual(dataset_sql.partition_workers(3, 6), 3, "at most one per input")
        with mock.patch.dict(os.environ, {"GRAD_DATASET_PARTITION_THREADS": "5"}):
            self.assertEqual(dataset_sql.partition_workers(100, 6), 5)

    def test_the_worker_raises_its_open_file_limit(self) -> None:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and hard < 1024:
            self.skipTest("hard limit below 1024")
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
            self.assertEqual(limits.raise_open_files(1024), 1024)
            self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE), (1024, hard))
            self.assertEqual(limits.raise_open_files(512), 1024, "never lowers it")
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


if __name__ == "__main__":
    unittest.main()
