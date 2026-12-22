"""Model downloads and cache ownership, with no network or device requirements."""

import hashlib
import json
import os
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

    def seed_marker(self):
        path = self.folder / "model.safetensors"
        path.write_bytes(b"abcdef")
        marker = self.root / "current.json"
        cache.publish(marker, {"revision": self.folder.name, "files": {path.name: self.meta.copy()}})
        return path, marker

    def test_listing_neither_locks_nor_hashes_legacy_entries(self):
        path, _ = self.seed_marker()
        with patch.object(cache, "valid") as verify, patch.object(cache, "locked") as lock:
            self.assertEqual(cache.installed(Path(self.args["cache"])), [self.model])
            path.unlink()
            self.assertEqual(cache.installed(Path(self.args["cache"])), [])
            verify.assert_not_called()
            lock.assert_not_called()

    def test_refresh_failure_does_not_invalidate_verified_weights(self):
        self.seed_marker()
        with patch.object(cache, "publish", side_effect=PermissionError), patch.object(cache, "emit"):
            self.assertEqual(cache.prepare(dict(self.args, offline=True), self.root), self.folder)

    def test_stable_metadata_reuses_digest_after_refresh(self):
        path, marker = self.seed_marker()
        spec = cache.INFERENCE_MODELS[self.model]
        # A restore can preserve a future mtime. The ctime precedes verification.
        future = path.stat().st_ctime_ns + 86400_000_000_000
        os.utime(path, ns=(future, future))
        later = path.stat().st_ctime_ns + 2_000_000_000
        with patch.object(cache, "valid", wraps=cache.valid) as verify, patch.object(
            cache, "verification_tick", return_value=later
        ):
            self.assertEqual(cache.cached_bytes(self.root, spec), 6)
            self.assertEqual(cache.cached_bytes(self.root, spec), 6)
            verify.assert_called_once()
            replacement = self.folder / "replacement"
            replacement.write_bytes(b"broken")
            replacement.replace(path)
            self.assertIsNone(cache.cached_bytes(self.root, spec))

    def test_same_tick_middle_edit_requires_full_digest(self):
        path, marker = self.seed_marker()
        original = b"a" * 16384
        path.write_bytes(original)
        identity = cache.fingerprint(path)
        meta = dict(size=len(original), digest=hashlib.sha256(original).hexdigest(), verified=identity, verified_at=identity[3])
        cache.publish(marker, {"revision": self.folder.name, "files": {path.name: meta}})
        tick = identity[3] + 2_000_000_000  # The marker is published on a later tick.
        os.utime(marker, ns=(tick, tick))
        with path.open("r+b") as stream:
            stream.seek(8192)
            stream.write(b"b")
        with patch.object(cache, "fingerprint", return_value=identity):
            self.assertIsNone(cache.cached_bytes(self.root, cache.INFERENCE_MODELS[self.model]))

    def test_contention_announces_wait_then_blocks_until_lock_available(self):
        with patch.object(cache.fcntl, "flock", side_effect=[BlockingIOError, None]) as lock:
            with patch.object(cache, "emit") as emit, cache.locked(self.root, wait_for=self.model):
                emit.assert_called_once_with({"event": "download.waiting", "model": self.model})
                self.assertEqual(lock.call_args.args[1], cache.fcntl.LOCK_EX)

    def test_configured_lock_timeout(self):
        with cache.locked(self.root):
            with patch.dict(os.environ, GRAD_MODEL_LOCK_TIMEOUT_SECONDS="0"):
                with self.assertRaises(cache.SetupError) as error:
                    with cache.locked(self.root, wait_for=self.model):
                        self.fail("unexpected lock acquisition")
                self.assertEqual(error.exception.code, "model_busy")
            with patch.dict(os.environ, GRAD_MODEL_LOCK_TIMEOUT_SECONDS="nan"):
                with self.assertRaises(cache.SetupError) as error:
                    with cache.locked(self.root, wait_for=self.model):
                        self.fail("unexpected lock acquisition")
                self.assertEqual(error.exception.code, "invalid_timeout")
