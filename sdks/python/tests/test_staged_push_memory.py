"""Staged Python dataset pushes write incrementally and replay legacy chunks from disk."""

import gzip
import json
import tracemalloc
import unittest

from _fakes import fixture, json_reply, make_client


TICKET = fixture("python-upload-ticket.json")
DATASET = fixture("python-dataset.json")
PUT_PATH = TICKET["url"].split("?")[0]


class StagedPushTests(unittest.TestCase):
    def test_stages_large_iterable_without_retaining_all_records(self) -> None:
        count = 1000
        client, sender, _ = make_client({
            "POST /v1/uploads": json_reply(TICKET, status=201),
            f"PUT {PUT_PATH}": json_reply({}),
            "POST /v1/datasets/streamed/records": json_reply({**DATASET, "name": "streamed", "record_count": count}),
        })
        self.addCleanup(client.close)
        tracemalloc.start()
        try:
            records = ({"prompt": f"question-{i:04d}-" + "x" * 16384} for i in range(count))
            result = client.datasets.push("streamed", records, chunk_size=16)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(result.record_count, count)
        staged = sender.sent[1].body
        assert staged is not None
        self.assertEqual(len(gzip.decompress(staged).splitlines()), count)
        self.assertLess(peak, 5 * 1024 * 1024, f"peak allocation was {peak} bytes for a 16 MiB input")

    def test_legacy_server_receives_the_same_chunk_boundaries(self) -> None:
        rejected = json_reply({"code": "unknown_field", "detail": "Unknown field upload_id"}, 422)
        done = json_reply({**DATASET, "name": "streamed", "record_count": 5})
        client, sender, _ = make_client({
            "POST /v1/uploads": json_reply(TICKET, status=201),
            f"PUT {PUT_PATH}": json_reply({}),
            "POST /v1/datasets/streamed/records": [rejected, done],
        })
        self.addCleanup(client.close)
        records = ({"prompt": str(i)} for i in range(5))
        client.datasets.push("streamed", records, chunk_size=2, metadata={"source": "test"}, idempotency_key="test-push")

        chunks = sender.sent[3:]
        self.assertEqual([request.header("Idempotency-Key") for request in chunks],
                         ["test-push:chunk:0", "test-push:chunk:1", "test-push:chunk:2"])
        self.assertEqual([request.json for request in chunks], [
            {"records": [{"prompt": "0"}, {"prompt": "1"}]},
            {"records": [{"prompt": "2"}, {"prompt": "3"}]},
            {"records": [{"prompt": "4"}], "metadata": {"source": "test"}},
        ])
        staged = sender.sent[1].body
        assert staged is not None
        self.assertEqual([json.loads(line)["prompt"] for line in gzip.decompress(staged).splitlines()], list(map(str, range(5))))
