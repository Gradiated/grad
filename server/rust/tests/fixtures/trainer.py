#!/usr/bin/env python3
"""Exercise the local worker protocol without installing any model dependencies."""

import hashlib
import io
import json
import os
import signal
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

request = json.load(sys.stdin)
assert request["action"] == "local_worker"
assert os.getenv("GRAD_TRAINER_DEVICE") == "cpu"
assert {"DATABASE_URL", "ADMIN_API_KEY_HASH", "GRAD_DATABASE_URL"}.isdisjoint(os.environ)


def call(path, **body):
    req = urllib.request.Request(
        request["url"] + path,
        data=json.dumps({"worker_id": "fixture", **body}).encode() if body else None,
        headers={"Authorization": "Bearer " + request["key"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as response:
        return json.load(response)


def artifact(job_id):
    manifest = json.dumps({
        "format": "peft_lora",
        "provenance": {"source": "run", "run_id": job_id},
    }).encode()
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        member = tarfile.TarInfo("manifest.json")
        member.size = len(manifest)
        archive.addfile(member, io.BytesIO(manifest))
    return output.getvalue()


while True:
    job = call("/v1/trainer-jobs/claim", kinds=["train"])["job"]
    if not job:
        time.sleep(0.05)
        continue
    path = "/v1/trainer-jobs/" + job["id"]
    attempt = job["attempt"]
    assert job["run"]["resolved_config"]["model"] == "test/tiny-qwen3"
    assert job["dataset"]["record_count"] == 1
    plan = call(job["dataset"]["download_url"])
    assert plan["base"] or plan["deltas"]
    name = job["run"]["name"]
    if name == "drain":
        stopping = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stopping.set())
        call(path + "/progress", attempt=attempt, metric={"step": 1, "loss": 0.125, "tokens": 8})
        assert stopping.wait(timeout=12)
        # This must reach the server before it closes the worker API.
        call(path + "/complete", attempt=attempt, status="abandoned", reason="compute_reclaimed")
        break
    if name == "malformed":
        try:
            call(path + "/progress", attempt=attempt, metric={"step": "invalid"})
        except urllib.error.HTTPError as error:
            assert error.code == 422
        else:
            raise AssertionError("Invalid metric accepted")
        call(path + "/complete", attempt=attempt, status="failed", error="Invalid metric")
        continue
    call(path + "/progress", attempt=attempt, metric={"step": 1, "loss": 0.125, "tokens": 8})
    if name == "cancel":
        # A cancelled lease allows one last usage report. It cannot be renewed.
        while True:
            time.sleep(0.1)
            stop = call(path + "/heartbeat", attempt=attempt, lease_seconds=180)
            if stop["should_stop"]:
                assert stop["stop_reason"] == "cancelled"
                break
        done = call(path + "/complete", attempt=attempt, status="cancelled", tokens_processed=8)
        assert done["status"] == "cancelled"
        try:
            call(path + "/heartbeat", attempt=attempt, lease_seconds=180)
        except urllib.error.HTTPError as error:
            assert error.code == 409
        else:
            raise AssertionError("Cancelled attempt still owns a lease")
    elif name == "budget":
        call(path + "/complete", attempt=attempt, status="stopped_budget")
    else:
        data = artifact(job["id"])
        ticket = call(path + "/uploads", attempt=attempt, kind="artifact",
                      sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        url = urllib.parse.urljoin(request["url"], ticket["url"])
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="PUT"), timeout=5):
            pass
        call(path + "/complete", attempt=attempt, status="completed", upload_id=ticket["upload_id"])
