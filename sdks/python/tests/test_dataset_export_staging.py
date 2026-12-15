"""Dataset exports preserve existing files when a storage download fails."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from _fakes import json_reply, make_client


class InterruptedObject:
    def __init__(self, data: bytes, fail: bool) -> None:
        self.data = data
        self.fail = fail

    def __enter__(self) -> InterruptedObject:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def raise_for_status(self) -> None:
        pass

    def iter_bytes(self):
        yield self.data
        if self.fail:
            raise httpx.ReadError("storage connection dropped")


class DatasetExportStagingTests(unittest.TestCase):
    def test_failed_part_keeps_the_previous_multipart_parquet_export(self) -> None:
        self.check_interrupted_export("parquet", ["part-00000.parquet", "part-00001.parquet"], part_count=2)

    def test_failed_file_keeps_the_previous_single_parquet_export(self) -> None:
        self.check_interrupted_export("parquet", [], part_count=1)

    def test_failed_jsonl_download_cleans_up_the_temporary_copy(self) -> None:
        self.check_interrupted_export("jsonl", [], part_count=2)

    def check_interrupted_export(self, format: str, old_names: list[str], *, part_count: int) -> None:
        export = {
            "id": "dsj_1", "dataset": "logs", "version": 2, "format": format, "status": "completed",
            "error": None, "created_at": "x", "finished_at": "x",
            "files": [{"url": f"https://s3.test/{i}", "bytes": 5, "rows": 1} for i in range(part_count)],
        }
        client, _, _ = make_client({
            "POST /v1/datasets/logs/exports": json_reply(export, 202),
            "GET /v1/datasets/logs/exports/dsj_1": json_reply(export),
        })
        self.addCleanup(client.close)

        def stream(_method: str, url: str, **_kwargs: object) -> InterruptedObject:
            part = int(url.rsplit("/", 1)[-1])
            data = gzip.compress(b'{"id":"new"}\n') if format == "jsonl" else b"PAR1new"
            return InterruptedObject(data, fail=part == part_count - 1)

        with tempfile.TemporaryDirectory() as tmp, patch("grad._resources.httpx.stream", side_effect=stream):
            directory = Path(tmp)
            target = directory / "export"
            if old_names:
                target.mkdir()
                for name in old_names:
                    (target / name).write_bytes(b"PAR1old")
            else:
                target.write_bytes(b"old")

            with self.assertRaises(httpx.ReadError):
                client.datasets.download("logs", target, format=format)

            self.assertEqual(list(directory.iterdir()), [target])
            if old_names:
                self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, dict.fromkeys(old_names, b"PAR1old"))
            else:
                self.assertEqual(target.read_bytes(), b"old")
