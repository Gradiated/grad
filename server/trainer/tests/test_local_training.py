"""Local SFT planning, disk-backed examples and stable checkpoint identity."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from grad_trainer.calibrate import _measure
from grad_trainer.local_data import JsonRows, snapshot_digest
from grad_trainer.local_plan import Measurements, recommend, record_peak_rss
from grad_trainer.placement import Device
from grad_trainer.recipes.token_store import TokenStore


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = {"performance_db": str(self.root / "perf.db"), "grad_version": "test", "local_memory_bytes": 12 << 30}
        self.device = Device("cpu", "test")
        self.config = {"model": "qwen/qwen3.5-0.8b", "batch_size": 4}
        self.plan = {"resolved_config": self.config, "local_data": {"parameters_b": 0.8, "longest_tokens": 70,
                     "estimated_truncated": 0}, "estimated_tokens": 500, "warnings": []}
        self.samples = Measurements(self.args, self.device, self.config)

    def test_streamed_snapshot_preserves_digest_and_split_order(self):
        path = self.root / "records.jsonl"
        rows = [json.dumps({"id": i, "prompt": "α\nβ"}, ensure_ascii=False).encode() for i in range(10)]
        path.write_bytes(b"\n".join(rows) + b"\n")
        self.assertEqual(snapshot_digest(path), hashlib.sha256(b"[" + b",".join(rows) + b"]").hexdigest())
        subset = JsonRows(path).select([7, 0, 9])
        self.assertEqual(len(subset), 3)
        for _ in range(2):
            self.assertEqual([r["id"] for r in subset], [7, 0, 9])

    def test_spill_matches_in_memory_examples_across_epochs(self):
        store = TokenStore(limit=655)
        self.addCleanup(store.close)
        for i in range(1, 21):
            store.append((np.arange(i, dtype=np.int32), np.arange(i) % 2 == 0))
        self.assertIsNotNone(store.file)
        self.assertEqual(len(store), 20)
        store.file.seek(0)
        self.assertEqual([store.tokens(i) for i in range(20)], list(range(1, 21)))
        self.assertEqual(store.file.tell(), 0)
        for i in (0, 18, 19, 0, 10):
            ids, mask = store[i]
            np.testing.assert_array_equal(ids, np.arange(i + 1))
            np.testing.assert_array_equal(mask, ids % 2 == 0)
        self.assertEqual(len(store[-3:]), 3)

    def test_partial_calibration_survives_oom_only(self):
        def step(tokens):
            if tokens > 128:
                raise RuntimeError("MPS backend out of memory")
            return 1.0

        self.assertEqual(_measure(step, 64), {64: [1.0], 128: [1.0]})
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            _measure(step, 256)
        def broken(tokens):
            if tokens > 64:
                raise RuntimeError("unknown error")
            return 1.0
        with self.assertRaisesRegex(RuntimeError, "unknown error"):
            _measure(broken, 64)

    def test_capped_length_drives_memory_estimate(self):
        self.plan["local_data"].update(longest_tokens=100_000, longest_capped_tokens=512, estimated_truncated=1)
        result = recommend(self.args, self.device, self.plan, self.samples)
        self.assertEqual(result["fit"], "likely fits")
        self.assertIn("truncated", self.plan["warnings"][0])

    def test_calibration_scope_and_explicit_precedence(self):
        self.assertTrue(self.samples.save("calibration", 256))
        self.assertTrue(self.samples.save("rate/4/256/7", 25))
        def local():
            return recommend(self.args, self.device, self.plan, self.samples)
        self.assertEqual(local()["source"], "calibration")
        self.assertIsNone(local()["estimated_seconds"])  # Ignore legacy throughput samples.
        self.args["micro_batch_tokens"] = 512
        self.assertEqual(local()["micro_batch_tokens"], 512)
        self.assertIsNone(local()["estimated_seconds"])
        del self.args["micro_batch_tokens"]
        self.plan["local_data"]["longest_tokens"] = 4096
        self.assertEqual(local()["source"], "machine estimate")
        self.assertIsNone(Measurements(self.args, self.device, {**self.config, "model": "other"}).get("calibration"))
        self.assertIsNone(Measurements(self.args, Device("cpu", "other"), self.config).get("calibration"))

    def test_memory_pressure_preserves_recipe_and_long_example(self):
        self.args["local_memory_bytes"] = 2 << 30
        result = recommend(self.args, self.device, self.plan, self.samples)
        self.assertEqual(result["fit"], "over budget")
        self.assertEqual(result["micro_batch_tokens"], 512)
        self.assertEqual(self.config["batch_size"], 4)
        self.assertTrue(self.plan["warnings"])

    def test_mps_memory_warning_only_suggests_lower_precision_when_available(self):
        device = Device("mps", "test")
        self.args["local_memory_bytes"] = 1 << 30
        for bits in (None, 8, 4):
            with self.subTest(bits=bits):
                self.plan["warnings"].clear()
                self.args["engine"] = "mlx" if bits else "torch"
                self.config["mlx_bits"] = bits
                result = recommend(self.args, device, self.plan, self.samples)
                self.assertEqual(result["fit"], "over budget")
                self.assertEqual("--mlx-bits 4" in self.plan["warnings"][0], bits != 4)

    def test_actual_cpu_peak_informs_matching_plans(self):
        self.plan["device"] = {"id": "cpu"}
        self.plan["local_plan"] = recommend(self.args, self.device, self.plan, self.samples)
        record_peak_rss(self.samples, self.plan)
        updated = recommend(self.args, self.device, self.plan, self.samples)
        self.assertIsNone(updated["estimated_seconds"])
        self.assertGreater(updated["previous_peak_rss_gib"], 0)

    def test_unavailable_optional_cache(self):
        Path(self.args["performance_db"]).write_bytes(b"corrupt")
        self.assertIsNone(self.samples.get("calibration"))
        self.assertFalse(self.samples.save("calibration", 128))
