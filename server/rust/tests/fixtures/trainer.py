#!/usr/bin/env python3
"""Exercise the local worker protocol without installing any model dependencies."""

import io
import json
import os
import pathlib
import sys
import tarfile
import time

request = json.load(sys.stdin)
assert request["action"] == "execute"
assert request["config"]["model"] == "test/tiny-qwen3"
assert os.getenv("GRAD_TRAINER_DEVICE") == "cpu"
assert {"DATABASE_URL", "ADMIN_API_KEY_HASH", "GRAD_DATABASE_URL"}.isdisjoint(os.environ)
records = json.loads(pathlib.Path(request["records_path"]).read_text())
assert len(records) == 1 and records[0]["completion"] == "world"

name = request["config"]["name"]
if name == "malformed":
    print("malformed metric")
    sys.exit(0)

print(json.dumps({"step": 1, "loss": 0.125, "tokens": 8}), flush=True)
if name == "budget":
    sys.exit(42)
if name == "cancel":
    time.sleep(20)
    sys.exit(1)

manifest = json.dumps({
    "format": "peft_lora",
    "provenance": {"source": "run", "run_id": request["run_id"]},
}).encode()
path = pathlib.Path(request["directory"]) / "artifact.grad.tar.gz"
with tarfile.open(path, "w:gz") as archive:
    member = tarfile.TarInfo("manifest.json")
    member.size = len(manifest)
    archive.addfile(member, io.BytesIO(manifest))
