"""Start the shared live stack (grad-test-stack, no worker, AUTH_MODE=none) for live worker tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[4]
TARGET = REPO / os.environ.get("CARGO_TARGET_DIR", "target")
STACK = REPO / os.environ.get("GRAD_TEST_STACK", TARGET / "debug" / "grad-test-stack")


def http(
    url: str,
    method: str = "GET",
    payload: Any = None,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    hdrs = dict(headers or {})
    if payload is not None:
        data = json.dumps(payload).encode()
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.read(), dict(resp.headers)


def http_json(url: str, method: str = "GET", payload: Any = None) -> Any:
    return json.loads(http(url, method, payload)[1])


def wait_for_import(url: str) -> dict:
    """Poll the public import just as a client would, including worker publication."""
    deadline = time.monotonic() + 30
    while True:
        job = http_json(url)
        if job["status"] in ("completed", "failed"):
            return job
        if time.monotonic() >= deadline:
            raise AssertionError(f"Import {job['id']} still {job['status']} after 30s")
        time.sleep(0.1)


class LiveServer:
    """A grad-server on its own Postgres; ``base`` is its URL and ``dir`` a scratch directory."""

    def __init__(self, case: unittest.TestCase, *extra_args: str, auth: str = "none") -> None:
        if os.environ.get("GRAD_SKIP_LIVE") == "1":
            case.skipTest("GRAD_SKIP_LIVE=1")
        if not STACK.exists() and "GRAD_TEST_STACK" not in os.environ:
            case.skipTest(f"{STACK} not built")
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        case.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log_path = self.dir / "server.log"
        with self.log_path.open("wb") as log:
            self.proc = subprocess.Popen(
                [str(STACK), "--auth", auth, "--worker", "none", *extra_args],
                cwd=REPO,
                # The stack's fold worker runs on this interpreter (it has duckdb and pyarrow).
                env={"GRAD_TRAINER_PYTHON": sys.executable, **os.environ},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
            )
        case.addCleanup(self.proc.stdout.close)  # type: ignore[union-attr]
        case.addCleanup(self.proc.wait, 30)
        case.addCleanup(self.proc.stdin.close)  # type: ignore[union-attr]
        line = self.proc.stdout.readline()  # type: ignore[union-attr]
        if not line:
            raise RuntimeError(f"live stack failed to start:\n{self.log_tail()}")
        self.info: dict[str, Any] = json.loads(line)
        self.base: str = self.info["base_url"]
        # AUTH_MODE=none only applies to users. Workers still authenticate on every request.
        self.trainer_key: str = self.info["trainer_key"]
        self.worker_env = {
            "GRAD_SERVER_URL": self.info["worker_url"],
            "GRAD_WORKER_TOKEN": self.trainer_key,
        }

    def log_tail(self, chars: int = 4000) -> str:
        return self.log_path.read_text(errors="replace")[-chars:]
