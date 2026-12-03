"""A read plan's presigned URL that storage refuses (403) hands the attempt back for a fresh plan."""

from __future__ import annotations

import http.server
import tempfile
import threading
import unittest
from pathlib import Path

from grad_trainer import worker as worker_module
from grad_trainer.worker import PresignedUrlExpired, ProtocolClient, ServerError


class _Storage(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path.startswith("/expired"):
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b"<Error><Code>AccessDenied</Code></Error>")
            return
        body = b"PAR1"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


class PresignedUrlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.storage = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Storage)
        threading.Thread(target=self.storage.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.storage.server_address[1]}"
        # grad-server elsewhere: storage URLs are another origin.
        self.client = ProtocolClient("http://127.0.0.1:9", "grad_worker_key", retry_base_s=0.001, retry_cap_s=0.002)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.storage.shutdown()
        self.storage.server_close()
        self.tmp.cleanup()

    def test_an_expired_plan_url_is_transient(self) -> None:
        dest = Path(self.tmp.name) / "seg.parquet"
        self.client.download_planned(f"{self.url}/ok?X-Amz-Signature=s", dest)
        self.assertEqual(dest.read_bytes(), b"PAR1")
        with self.assertRaises(PresignedUrlExpired) as caught:
            self.client.download_planned(f"{self.url}/expired?X-Amz-Signature=s", dest)
        self.assertTrue(worker_module._transient(caught.exception))
        self.assertNotIn("X-Amz-Signature=s", str(caught.exception))
        # Plain downloads (checkpoints, artifacts) keep failing on a 403.
        with self.assertRaises(ServerError) as plain:
            self.client.download(f"{self.url}/expired", dest)
        self.assertNotIsInstance(plain.exception, PresignedUrlExpired)
        self.assertFalse(worker_module._transient(plain.exception))


if __name__ == "__main__":
    unittest.main()
