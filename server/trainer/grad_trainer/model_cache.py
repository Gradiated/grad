"""Resumable, revision-pinned model downloads for the direct CLI runtime."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from .models import INFERENCE_MODELS, is_offline


class SetupError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def emit(record):
    # The supervisor filters dependency chatter and renders only these records.
    print("GRAD_EVENT " + json.dumps(record, separators=(",", ":")), file=sys.stderr, flush=True)


class Transfer:
    def __init__(self, model):
        self.model = model
        self.total = self.done = self.initial = 0
        self.start = self.last = time.monotonic()

    def event(self, state, **extra):
        now = time.monotonic()
        if state == "progress" and now - self.last < 1:
            return
        self.last = now
        speed = int((self.done - self.initial) / max(now - self.start, 0.001))
        emit(
            dict(
                event=f"download.{state}",
                model=self.model,
                component="weights",
                bytes=self.done,
                total_bytes=self.total,
                bytes_per_second=speed or None,
                eta_seconds=round((self.total - self.done) / speed) if speed else None,
                **extra,
            )
        )


def wait_for_lock(lock, model):
    value = os.environ.get("GRAD_MODEL_LOCK_TIMEOUT_SECONDS")
    if value is None:
        emit({"event": "download.waiting", "model": model})
        fcntl.flock(lock, fcntl.LOCK_EX)
        return
    try:
        timeout = float(value)
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError
    except ValueError:
        raise SetupError("invalid_timeout", "GRAD_MODEL_LOCK_TIMEOUT_SECONDS must be finite and nonnegative.") from None
    deadline = time.monotonic() + timeout
    if timeout:
        emit({"event": "download.waiting", "model": model})
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(remaining, 0.25))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            continue
    raise SetupError("model_busy", f"Timed out waiting for {model}. Retry when the active operation finishes.")


@contextmanager
def locked(root, *, wait_for=None):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if wait_for is None:
                raise SetupError("model_busy", "Model is in use. Retry after the active operation finishes.") from None
            wait_for_lock(lock, wait_for)
        yield


def manifest(client, spec):
    url = f"https://huggingface.co/api/models/{spec.repo}/revision/{spec.revision}"
    response = client.get(url, params={"blobs": "true"})
    response.raise_for_status()
    data = response.json()
    if data["sha"] != spec.revision:
        raise SetupError("revision_mismatch", "The model revision changed.")
    files = {}
    for item in data["siblings"]:
        name = item["rfilename"]
        if Path(name).name != name or not name.endswith(
            (".json", ".txt", ".model", ".jinja", ".safetensors", ".tiktoken")
        ):
            continue
        files[name] = {"size": item["size"], "digest": item["lfs"]["sha256"] if item.get("lfs") else item["blobId"]}
    if "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise SetupError("invalid_model", "Missing configuration or model weights.")
    return files


def valid(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    with path.open("rb") as stream:
        if len(meta["digest"]) == 64:
            digest = hashlib.file_digest(stream, "sha256")
        else:
            # Small files are identified by their Git blob IDs.
            digest = hashlib.sha1(f"blob {meta['size']}\0".encode(), usedforsecurity=False)
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest() == meta["digest"]


def fetch(client, url, dest, meta, progress):
    part = dest.with_name(dest.name + ".partial")
    offset = part.stat().st_size if part.exists() else 0
    if offset < meta["size"]:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            if offset and (
                response.status_code != 206
                or not response.headers.get("content-range", "").startswith(f"bytes {offset}-")
            ):
                part.unlink()
                raise SetupError("resume_failed", "Server could not resume. Retry for a clean download.")
            with part.open("ab") as out:
                for chunk in response.iter_bytes(1024 * 1024):
                    if out.tell() + len(chunk) > meta["size"]:
                        raise SetupError("size_mismatch", "Transfer exceeded the expected model size.")
                    out.write(chunk)
                    progress.done += len(chunk)
                    progress.event("progress")
    progress.event("verifying", file=dest.name)
    if not valid(part, meta):
        part.unlink(missing_ok=True)
        raise SetupError("verification_failed", f"Invalid {dest.name}. Retry the pull.")
    part.replace(dest)


def fingerprint(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns]


def verification_tick(root):
    # Sample the cache filesystem's own clock before hashing. Never advance an
    # earlier shard's verification time when publishing a later shard.
    lock = root / ".lock"
    try:
        lock.touch()
        return lock.stat().st_ctime_ns
    except OSError:
        return 0  # Read-only: validate now, without assuming the result is reusable.


def publish(marker, saved):
    # Only the holder of the model lock replaces the marker.
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(saved))
    temp.replace(marker)


def cached_bytes(root, spec, *, verify=True):
    """Listing checks presence. Pull and generation also verify integrity under the model lock."""
    try:
        marker = root / "current.json"
        saved = json.loads(marker.read_text())
        if saved["revision"] != spec.revision:
            return None
        files = saved["files"]
        if not files or not any(name.endswith(".safetensors") for name in files):
            return None
        total = 0
        changed = False
        for name, meta in files.items():
            path = root / spec.revision / name
            if Path(name).name != name or not path.is_file() or path.stat().st_size != meta["size"]:
                return None
            if verify:
                identity = fingerprint(path)
                # ctime tracks writes even if the original mtime was restored.
                # A future mtime is part of identity, never a freshness cutoff.
                if meta.get("verified") != identity or identity[3] >= meta.get("verified_at", 0):
                    tick = verification_tick(root)
                    if not valid(path, meta) or fingerprint(path) != identity:
                        return None
                    meta.update(verified=identity, verified_at=tick)
                    changed = True
            total += meta["size"]
        if changed:
            # Refreshing verification metadata is optional after successful validation.
            try:
                publish(marker, saved)
            except OSError:
                pass
        return total
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def installed(directory):
    return [
        model for model, spec in INFERENCE_MODELS.items() if cached_bytes(directory / model, spec, verify=False) is not None
    ]


def prepare(args, root):
    model = args["model"]
    spec = INFERENCE_MODELS[model]
    dest = root / spec.revision
    marker = root / "current.json"
    progress = Transfer(model)
    cached = cached_bytes(root, spec)
    if cached is not None:
        progress.total = progress.done = progress.initial = cached
        progress.event("cached")
        return dest
    if args.get("offline") or is_offline():
        raise SetupError("offline_cache_miss", f"Local weights are missing or failed verification. Run grad models pull {model}")
    import httpx2 as httpx
    from huggingface_hub import try_to_load_from_cache

    dest.mkdir(exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        files = manifest(client, spec)
        pending = []
        for name, meta in files.items():
            path = dest / name
            progress.total += meta["size"]
            if not path.exists():
                cached = try_to_load_from_cache(spec.repo, name, revision=spec.revision)
                if isinstance(cached, str) and valid(Path(cached), meta):
                    try:
                        os.link(Path(cached).resolve(), path)
                    except OSError:
                        pass
            identity = fingerprint(path) if path.is_file() else None
            tick = verification_tick(root) if identity else 0
            if valid(path, meta) and identity == fingerprint(path):
                meta.update(verified=identity, verified_at=tick)
                progress.done += meta["size"]
                continue
            part = path.with_name(name + ".partial")
            if part.exists():
                if part.stat().st_size > meta["size"]:
                    part.unlink()
                else:
                    progress.done += part.stat().st_size
            pending.append(name)
        remaining = progress.total - progress.done
        progress.initial = progress.done
        progress.start = time.monotonic()
        progress.event("started", remaining_bytes=remaining, destination=str(dest))
        limit = args.get("max_download_gb")
        if limit is not None and remaining > limit * 1e9:
            raise SetupError("download_limit", f"Need {remaining} bytes, above --max-download-gb.")
        if remaining > shutil.disk_usage(dest).free:
            raise SetupError("disk_full", f"Need {remaining} bytes of free disk space.")
        for name in pending:
            url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{quote(name)}"
            fetch(client, url, dest / name, files[name], progress)
        publish(marker, {"revision": spec.revision, "files": files})
        progress.event("completed")
        return dest


def cleanup(args):
    import re

    removed = []
    for model, spec in INFERENCE_MODELS.items():
        if args.get("model") and args["model"] != model:
            continue
        root = Path(args["cache"]) / model
        if not root.is_dir():
            continue
        with locked(root):
            for folder in root.iterdir():
                if not re.fullmatch("[a-f0-9]{40}", folder.name) or folder.is_symlink() or not folder.is_dir():
                    continue
                if args["operation"] == "prune" and folder.name == spec.revision:
                    continue
                removed.append(str(folder))
                if args["yes"]:
                    if folder.name == spec.revision:
                        (root / "current.json").unlink(missing_ok=True)
                    shutil.rmtree(folder)
    label = "Removed" if args["yes"] else "Preview (repeat with --yes to remove)"
    return {
        "paths": removed,
        "applied": args["yes"],
        "summary": f"{label}: {len(removed)} revision(s)\n" + "\n".join(removed),
    }
