"""PartWriter: the Parquet dataset parts an import uploads straight to storage."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

from grad_trainer import segments
from grad_trainer.parts import Part, PartWriter, record_error
from grad_trainer.records import RESET_RECORD

MSG = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


class PartWriterTests(unittest.TestCase):
    def test_deep_json_reports_nesting_and_continues(self) -> None:
        from unittest import mock

        writer = self.writer()
        with mock.patch("grad_trainer.parts.json.dumps", side_effect=RecursionError):
            writer.write([{"messages": MSG}])
        writer.write([{"messages": MSG}])
        writer.close()

        self.assertEqual(writer.reasons, ["invalid record: nested too deeply for JSON"])
        self.assertEqual(self.parts[0][0].count, 1)

    def test_arrow_timestamp_keeps_the_last_millisecond_of_year_9999(self) -> None:
        from datetime import datetime
        from grad_trainer.import_runner import parse_row

        record, reason = parse_row({"messages": MSG, "timestamp": datetime.max})
        self.assertIsNone(reason)
        writer = self.writer()
        writer.write([record])
        writer.close()

        part, _ = self.parts[0]
        self.assertEqual(part.max_ts, "9999-12-31T23:59:59.999Z")

    def test_unsupported_value_reports_only_its_type(self) -> None:
        from decimal import Decimal

        writer = self.writer()
        writer.write([{"messages": MSG, "metadata": {"cost": Decimal("12.34")}}, {"messages": MSG}])
        writer.close()
        self.assertEqual(writer.reasons, ["invalid record: Decimal is not JSON serializable"])
        self.assertEqual(self.parts[0][0].count, 1)

    def test_non_json_keys_do_not_abort_the_following_records(self) -> None:
        from datetime import date

        writer = self.writer()
        writer.write([{"messages": MSG, "state": {date(2026, 1, 1): "x"}}, {"messages": MSG}])
        writer.close()

        self.assertEqual(writer.dropped, 1)
        self.assertEqual(self.parts[0][0].count, 1)

    def test_timestamps_and_a_reset_only_part(self) -> None:
        w = self.writer()
        w.write([{"id": "a", "messages": MSG, "timestamp": "2025-01-02T03:04:05Z"}, {"id": "b", "messages": MSG, "timestamp": "2024-06-01"}])
        w.close()
        part, _ = self.parts[0]
        self.assertEqual((part.min_ts, part.max_ts), ("2024-06-01T00:00:00.000Z", "2025-01-02T03:04:05.000Z"))
        w = self.writer()
        w.write([dict(RESET_RECORD)])
        w.close()
        part, blob = self.parts[1]
        self.assertEqual((part.records, part.resets), (0, True))
        self.assertEqual(segments.read_records(io.BytesIO(blob)), [])

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.parts: list[tuple[Part, bytes]] = []

    def upload(self, part: Part) -> None:
        self.parts.append((part, part.path.read_bytes()))

    def writer(self, **kw: Any) -> PartWriter:
        return PartWriter(self.dir, self.upload, id_prefix="imp_1:1", **kw)

    def test_parts_split_by_records_and_bytes_and_carry_their_counts(self) -> None:
        w = self.writer(max_records=3)
        w.write([{"id": f"t{i}", "messages": MSG, "scores": {"q": 1.0}} for i in range(4)])
        w.write([{"id": "t0", "scores": {"r": 0.5}, "metadata": {"score_update": True}}])
        w.close()
        w.close()  # nothing left: no empty part
        self.assertEqual([(p.seq, p.records, p.count, p.score_updates) for p, _ in self.parts], [(0, 3, 3, 0), (1, 2, 1, 1)])
        self.assertEqual(self.parts[1][0].scores, ["q", "r"])
        part, blob = self.parts[0]
        records = segments.read_records(io.BytesIO(blob))
        self.assertEqual(segments.content_sha256(records), part.sha256)
        self.assertEqual(hashlib.sha256(blob).hexdigest(), part.upload_sha256)
        self.assertEqual(len(blob), part.size)
        self.assertEqual([r["id"] for r in records], ["t0", "t1", "t2"])
        self.assertFalse(part.path.exists(), "the local file goes once uploaded")
        small = self.writer(max_bytes=10)
        small.write([{"messages": MSG}, {"messages": MSG}])
        self.assertEqual(len(self.parts), 4, "a part past max_bytes is uploaded at once")

    def test_same_records_make_the_same_bytes_and_ids(self) -> None:
        for _ in range(2):
            w = self.writer()
            w.write([{"messages": MSG}, {"messages": MSG}])
            w.close()
        (first, a), (second, b) = self.parts
        self.assertEqual((a, first.upload_sha256), (b, second.upload_sha256))
        ids = [r["id"] for r in segments.read_records(io.BytesIO(a))]
        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(all(i.startswith("rec_") for i in ids))

    def test_a_reset_restarts_the_count_and_invalid_records_are_dropped(self) -> None:
        w = self.writer()
        w.write([{"id": "old", "messages": MSG}, dict(RESET_RECORD), {"id": "new", "messages": MSG}, {"messages": "nope"}, {"foo": 1}])
        w.close()
        part, blob = self.parts[0]
        # The rows before the reset are dropped; readers start the version at this part.
        self.assertEqual((part.records, part.count, part.resets), (1, 1, True))
        self.assertEqual([r["id"] for r in segments.read_records(io.BytesIO(blob))], ["new"])
        self.assertEqual(w.dropped, 2)
        self.assertEqual(len(w.reasons), 2)
        self.assertIn("messages", w.reasons[0])

    def test_a_record_with_nan_or_infinity_is_dropped(self) -> None:
        w = self.writer()
        w.write([{"id": "ok", "messages": MSG}, {"id": "nan", "messages": MSG, "metadata": {"cost": float("nan")}}])
        w.close()
        self.assertEqual([r["id"] for r in segments.read_records(io.BytesIO(self.parts[0][1]))], ["ok"])
        self.assertEqual((w.dropped, w.reasons), (1, ["invalid record: a number is NaN or infinite"]))

    def test_cyclic_metadata_is_not_reported_as_a_nonfinite_number(self) -> None:
        writer = self.writer()
        metadata = {}
        metadata["cycle"] = metadata
        writer.write([{"messages": MSG, "metadata": metadata}])
        writer.close()
        self.assertEqual(writer.reasons, ["invalid record: not JSON serializable"])

    def test_the_schema_is_the_apis(self) -> None:
        self.assertIsNone(record_error({"id": "x", "messages": MSG, "scores": {"q": 1}, "metadata": {"a": [1]}}))
        self.assertIn("scores", record_error({"scores": {"q": "high"}}) or "")
        self.assertIsNotNone(record_error({"unknown_field": 1}))
        self.assertIsNotNone(record_error([]))

    def test_boolean_scores_are_stored_as_numbers(self) -> None:
        """As the API's DatasetRecord.scores: true / false become 1.0 / 0.0, other scores untouched."""
        from grad_trainer.parts import numeric_scores

        record = {"id": "x", "messages": MSG, "scores": {"ok": True, "bad": False, "q": 0.5}}
        self.assertEqual(numeric_scores(record)["scores"], {"ok": 1.0, "bad": 0.0, "q": 0.5})
        self.assertIsNone(record_error(numeric_scores(record)))
        plain = {"id": "y", "scores": {"q": 1}}
        self.assertIs(numeric_scores(plain), plain)


if __name__ == "__main__":
    unittest.main()
