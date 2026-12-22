"""Model downloads and cache ownership, with no network or device requirements."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from grad_trainer import model_cache as cache


class Response:
    def __init__(self, chunks, offset):
        self.chunks = chunks
        self.status_code = 206 if offset else 200
        self.headers = {"content-range": f"bytes {offset}-5/6"}

    def raise_for_status(self):
        pass

    def iter_bytes(self, _):
        return iter(self.chunks)


class ModelCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = "qwen/qwen3.5-0.8b"
        self.root = Path(tmp.name) / self.model
        self.folder = self.root / cache.INFERENCE_MODELS[self.model].revision
        self.folder.mkdir(parents=True)
        self.args = {"cache": tmp.name, "model": self.model}
        self.meta = {"size": 6, "digest": hashlib.sha256(b"abcdef").hexdigest()}

    def test_partial_download_resumes_and_verifies(self):
        dest = self.folder / "model.safetensors"
        dest.with_suffix(".safetensors.partial").write_bytes(b"abc")
        client = MagicMock()
        with patch.object(cache, "emit"):
            client.stream.return_value.__enter__.return_value = Response([b"def"], 3)
            cache.fetch(client, "test", dest, self.meta, cache.Transfer(self.model))
            self.assertEqual(client.stream.call_args.kwargs["headers"]["Range"], "bytes=3-")
        self.assertEqual(dest.read_bytes(), b"abcdef")

    def test_bad_digest_never_publishes_weights(self):
        dest = self.folder / "bad.safetensors"
        client = MagicMock()
        with patch.object(cache, "emit"):
            client.stream.return_value.__enter__.return_value = Response([b"123456"], 0)
            with self.assertRaisesRegex(cache.SetupError, "Invalid"):
                cache.fetch(client, "test", dest, self.meta, cache.Transfer(self.model))
        self.assertFalse(dest.exists())

    def test_offline_cache_hit_then_missing_file(self):
        path = self.folder / "model.safetensors"
        path.write_bytes(b"abcdef")
        (self.root / "current.json").write_text(
            json.dumps({"revision": self.folder.name, "files": {path.name: self.meta}})
        )
        with patch.object(cache, "emit") as emit:
            self.assertEqual(cache.prepare(dict(self.args, offline=True), self.root), self.folder)
            self.assertEqual(emit.call_args.args[0]["event"], "download.cached")
            path.write_bytes(b"ghijkl")
            with self.assertRaisesRegex(cache.SetupError, "grad models pull"):
                cache.prepare(dict(self.args, offline=True), self.root)
            path.unlink()
            with self.assertRaisesRegex(cache.SetupError, "grad models pull"):
                cache.prepare(dict(self.args, offline=True), self.root)

    def test_preview_prune_and_remove_respect_ownership(self):
        old = self.root / ("1" * 40)
        old.mkdir()
        user = self.root / "other"
        user.mkdir()
        args = dict(self.args, operation="prune", yes=False)
        self.assertEqual(cache.cleanup(args)["paths"], [str(old)])
        self.assertTrue(old.exists())
        cache.cleanup(dict(args, yes=True))
        self.assertFalse(old.exists())
        self.assertTrue(self.folder.exists())
        with cache.locked(self.root), self.assertRaisesRegex(cache.SetupError, "in use"):
            cache.cleanup(dict(args, operation="remove", yes=True))
        cache.cleanup(dict(args, operation="remove", yes=True))
        self.assertFalse(self.folder.exists())
        self.assertTrue(user.exists())

    def test_metadata_change_only_rehashes_once(self):
        path = self.folder / "model.safetensors"
        path.write_bytes(b"abcdef")
        meta = dict(self.meta, verified=cache.fingerprint(path))
        cache.publish(self.root / "current.json", {"revision": self.folder.name, "files": {path.name: meta}})
        with patch.object(cache, "valid", wraps=cache.valid) as verify:
            self.assertEqual(cache.installed(Path(self.args["cache"])), [self.model])
            verify.assert_not_called()
            replacement = self.folder / "replacement"
            replacement.write_bytes(b"abcdef")
            replacement.replace(path)
            self.assertEqual(cache.installed(Path(self.args["cache"])), [self.model])
            self.assertEqual(cache.installed(Path(self.args["cache"])), [self.model])
            verify.assert_called_once()
            path.write_bytes(b"broken")
            self.assertEqual(cache.installed(Path(self.args["cache"])), [])
