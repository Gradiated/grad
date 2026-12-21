"""Portable run records. Inspection never loads user modules or contacts a backend."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ._projects import _resolve, project_root

if TYPE_CHECKING:
    from .client import Grad


def _read(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Missing, linked or oversized project input: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized input")
    return data


def branch(reference: str | None = None, root: Path = Path(".")) -> dict[str, Any] | None:
    """Inspect the checkout or an explicit NAME@STEP without claiming any state."""
    root = project_root(root.resolve())
    path = root / ".grad/fork.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("Expected local Grad state")
    if not path.exists():
        return checkpoint(reference, root) if reference is not None else None
    if reference is not None:
        raise ValueError("This checkout already specifies a checkpoint. Start from a base checkout.")
    parent = json.loads(_read(path, 8_388_608))
    if not isinstance(parent, dict) or not parent.get("checkpoint_id") or not parent.get("parent_id"):
        raise ValueError("Invalid fork record")
    return parent


class Destination(NamedTuple):
    workspace_id: str
    project_id: str
    checkpoint_id: str | None


def destination(client: Grad, parent: dict[str, Any] | None, root: Path = Path(".")) -> Destination:
    """Link the project and claim the selected checkpoint only when training starts."""
    who = client.whoami()
    if parent is not None:
        if "resource" in parent:
            if parent.get("publication_id") or parent.get("workspace_id") or parent.get("base_url"):
                raise ValueError("Conflicting checkpoint origins")
        else:
            workspace = None if parent.get("publication_id") else who.workspace_id
            if (client.base_url.rstrip("/") != str(parent.get("base_url", "")).rstrip("/")
                    or parent.get("workspace_id") != workspace):
                raise ValueError("Checkpoint belongs to another workspace or server")

    project = _resolve(client, project_root(root.resolve()), who)
    checkpoint_id = None
    if parent is not None:
        if "resource" in parent:
            checkpoint_id = restore(client, parent)
        elif parent.get("publication_id"):
            checkpoint_id = client.projects.fork(project, parent["publication_id"])["checkpoint_id"]
        else:
            checkpoint_id = parent["checkpoint_id"]
        if not isinstance(checkpoint_id, str) or not checkpoint_id:
            raise ValueError("Missing checkpoint ID")
    return Destination(who.workspace_id, project, checkpoint_id)


def checkpoint(reference: str, root: Path = Path(".")) -> dict[str, Any]:
    """Resolve a published NAME@STEP on disk, without fetching weights."""
    name, _, step = reference.rpartition("@")
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}", name) or not step.isdecimal():
        raise ValueError("Use a published run directory and step, e.g. baseline@32")
    folder = root / "runs" / name
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Expected a regular runs directory")
    record = json.loads(_read(folder / "run.json", 1_048_576))
    metrics = _read(folder / "metrics.jsonl", 8_388_608)
    if record.get("version") != 1 or record.get("metrics_sha256") != hashlib.sha256(metrics).hexdigest():
        raise ValueError("Unsupported run record or changed metric history")
    states = [
        s for s in record["checkpoints"]
        if s["step"] == int(step) and s.get("format") == "trainer_state"
        and type(s.get("cursor")) is int and s["cursor"] >= 0 and isinstance(s.get("driver"), str)
    ]
    if len(states) != 1:
        raise ValueError("Select exactly one retained trainer state with a data cursor")
    state = states[0]
    launch = record["launch"]
    return {
        "parent_id": record["id"], "checkpoint_id": state["id"], "step": int(step),
        "driver": state["driver"], "cursor": state["cursor"], "variant": launch["variant"],
        "settings": {**launch["settings"], "model": record["model"]},
        "metrics": [json.loads(row) for row in metrics.splitlines() if row.strip()],
        "resource": state,
    }


def restore(client: Grad, parent: dict[str, Any]) -> str:
    """Import an explicitly trusted archive into a self-hosted backend."""
    resource = parent["resource"]
    sha = resource["sha256"]
    size = resource["size_bytes"]
    if not re.fullmatch("[a-f0-9]{64}", sha) or not 0 < size <= 20 * 1024**2:
        raise ValueError("Invalid checkpoint digest or unsupported archive size")
    archive = resource.get("archive")
    if not archive:
        # A reference can be used only with matching retained state on this backend.
        actual = dict(client.wire.get_checkpoint(resource["id"]))
        if actual["sha256"] != sha or actual["step"] != parent["step"] or actual["base_model"] != parent["settings"]["model"]:
            raise ValueError("Backend checkpoint differs from the published state")
        return str(resource["id"])
    if archive["step"] != parent["step"] or archive["model"] != parent["settings"]["model"] or archive["sha256"] != sha:
        raise ValueError("Inconsistent checkpoint metadata")
    cache = Path(os.getenv("GRAD_CACHE_DIR", str(Path.home() / ".grad/cache"))) / "sha256"
    if not cache.is_absolute() or cache.is_symlink():
        raise ValueError("Expected an absolute local cache directory")
    target = cache / sha
    if not target.exists():
        mirror = Path(os.getenv("GRAD_ARTIFACT_DIR", ""))
        if not mirror.is_absolute():
            raise ValueError(f"Missing {size} bytes for sha256:{sha}. Configure GRAD_ARTIFACT_DIR or transfer the authorized state.")
        data = _read(mirror / "sha256" / sha, size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Checkpoint verification failed")
        cache.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, target)
    data = _read(target, size)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Cached checkpoint verification failed")
    result = client.wire.import_checkpoint_state({
        **archive, "data": base64.b64encode(data).decode(), "parent_id": parent["parent_id"],
        "parent_checkpoint": parent["checkpoint_id"],
    })
    return str(result["checkpoint_id"])
