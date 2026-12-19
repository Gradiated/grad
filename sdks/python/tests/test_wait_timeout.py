"""``imports.wait(timeout=...)`` must bound each status request, not only the gap between them (issue #247)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from grad import Grad, WaitTimeoutError

DELAY = 0.5


class _SlowImport(BaseHTTPRequestHandler):
    """Answers every import-status request after DELAY seconds, like a stalled server."""

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        time.sleep(DELAY)
        body = json.dumps({"id": "imp_demo", "dataset": "demo", "status": "running"}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:  # the client stopped waiting for this poll, which is the point
            pass

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def slow_server() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowImport)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_wait_timeout_bounds_the_in_flight_poll(slow_server: str) -> None:
    client = Grad(api_key="grad_test_key", base_url=slow_server, _env={})
    started = time.monotonic()
    with pytest.raises(WaitTimeoutError):
        client.imports.wait("imp_demo", timeout=0.05)
    elapsed = time.monotonic() - started
    # One poll takes DELAY seconds. A 0.05 s budget must not wait for it to finish.
    assert elapsed < DELAY * 0.6, f"wait() took {elapsed:.2f}s for a 0.05s budget"
