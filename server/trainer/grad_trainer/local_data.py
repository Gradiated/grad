"""Private direct-training snapshots. Raw rows stay on disk, including during retries."""
from __future__ import annotations

from array import array
import hashlib
import json
from pathlib import Path


class JsonRows:
    def __init__(self, path: Path, offsets=None):
        self.path = path
        if offsets is None:
            offsets = array("Q")
            with path.open("rb") as stream:
                offset = 0
                for line in stream:
                    offsets.append(offset)
                    offset += len(line)
        self.offsets = offsets

    def select(self, indices):
        return JsonRows(self.path, array("Q", (self.offsets[i] for i in indices)))

    def __len__(self):
        return len(self.offsets)

    def __iter__(self):
        with self.path.open("rb") as stream:
            for offset in self.offsets:
                stream.seek(offset)
                yield json.loads(stream.readline())


def snapshot_digest(path: Path) -> str:
    """Preserve the exact compact JSON array identity used by older checkpoints."""
    with path.open("rb") as stream:
        if path.suffix != ".jsonl":
            return hashlib.file_digest(stream, "sha256").hexdigest()
        h = hashlib.sha256(b"[")
        for i, line in enumerate(stream):
            if i:
                h.update(b",")
            h.update(line.removesuffix(b"\n"))
        h.update(b"]")
        return h.hexdigest()
