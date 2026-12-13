"""Versioned provider objects stored alongside the mapped dataset record."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

RAW_VERSION = 1
MAPPER_VERSION = 1
# An export object that carries only some of the API object's fields.
FIELDS_LIMITED = "fields_limited_by_export"


class OmittedBytes(str):
    """A size marker, distinct from a literal string with the same spelling."""

    position: tuple[int, int] | None = None


def _binary_paths(value: Any) -> Iterable[list[str | int]]:
    if isinstance(value, OmittedBytes):
        yield []
    elif isinstance(value, (dict, list)):
        for key, child in (value.items() if isinstance(value, dict) else enumerate(value)):
            for path in _binary_paths(child):
                yield [key, *path]


def _restore_payload(obj: dict[str, Any]) -> dict[str, Any]:
    # Both the SQLite spool and a later replay cross a JSON boundary.
    payload = obj["payload"]
    if obj.get("binary_paths"):
        payload = deepcopy(payload)
        positions = obj.get("binary_positions", {})
        for i, path in enumerate(obj["binary_paths"]):
            parent = payload
            for key in path[:-1]:
                parent = parent[key]
            marker = OmittedBytes(parent[path[-1]])
            position = positions.get(str(i))
            if isinstance(position, list) and len(position) == 2 and all(type(n) is int and n >= 0 for n in position):
                marker.position = tuple(position)
            parent[path[-1]] = marker
    return payload


def _object_hash(provider: str, payload: dict[str, Any]) -> str:
    if provider == "langfuse" and (paths := list(_binary_paths(payload))):
        return content_hash([payload, sorted(paths, key=json.dumps)])
    return content_hash(payload)


def content_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def finite(value: Any) -> Any:
    """``value`` with NaN and infinities as null (Parquet exports carry them; JSON can't)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return value


def revision_key(revision: str | None) -> tuple[int, int, str]:
    if not revision:
        return (0, 0, "")
    if revision.isdigit():
        sequence = revision.lstrip("0") or "0"
        return (2, len(sequence), sequence)
    return (1, 0, revision)


@dataclass(frozen=True)
class ProviderObject:
    provider: str
    project: str
    trace_id: str
    kind: str
    id: str
    revision: str | None
    hash: str
    payload: dict[str, Any] = field(repr=False)
    omissions: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        *,
        provider: str,
        project: str,
        trace_id: str,
        kind: str,
        object_id: str | None,
        revision: str | None,
        payload: dict[str, Any],
        omissions: tuple[str, ...] = (),
    ) -> ProviderObject:
        payload = finite(payload)
        digest = _object_hash(provider, payload)
        return cls(provider, project, trace_id, kind, object_id or f"unidentified:{digest}", revision, digest, payload, omissions)

    @property
    def identity(self) -> tuple[str, str, str, str, str]:
        return (self.provider, self.project, self.trace_id, self.kind, self.id)

    @property
    def order(self) -> tuple[tuple[int, int, str], str]:
        # Equal/unknown provider revisions have no reliable time order.
        return (revision_key(self.revision), self.hash)

    def to_wire(self) -> dict[str, Any]:
        obj = {
            "kind": self.kind,
            "id": self.id,
            "revision": self.revision,
            "hash": self.hash,
            "payload": self.payload,
            "omissions": list(self.omissions),
        }
        if self.provider == "langfuse" and (paths := list(_binary_paths(self.payload))):
            obj["binary_paths"] = paths
            positions = {}
            for i, path in enumerate(paths):
                marker = self.payload
                for key in path:
                    marker = marker[key]
                if marker.position is not None:
                    positions[str(i)] = list(marker.position)
            if positions:
                obj["binary_positions"] = positions
        return obj


def merge_objects(existing: Iterable[ProviderObject], incoming: Iterable[ProviderObject]) -> list[ProviderObject]:
    merged = {obj.identity: obj for obj in existing}
    for obj in incoming:
        previous = merged.get(obj.identity)
        if previous is not None and obj.order[0] == previous.order[0] and FIELDS_LIMITED in obj.omissions:
            # A field-limited export of the same revision adds to the stored object, under
            # the stored key where the export spells it in snake case (total_cost: totalCost).
            payload = dict(previous.payload)
            for key, value in obj.payload.items():
                if value is not None:
                    camel = _camel(key)
                    payload[camel if camel in payload and key not in payload else key] = value
            merged[obj.identity] = replace(previous, hash=_object_hash(previous.provider, payload), payload=payload)
        # On an equal revision the incoming (later fetched) object wins: providers don't
        # always bump the revision when an object changes (a run that finished).
        elif previous is None or obj.order[0] >= previous.order[0]:
            merged[obj.identity] = obj
    return sorted(merged.values(), key=lambda obj: obj.identity)


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def raw_record(objects: list[ProviderObject]) -> dict[str, Any]:
    first = objects[0]
    if any(obj.identity[:3] != first.identity[:3] for obj in objects):
        raise ValueError("a raw record must contain objects from one provider project and trace")
    return {
        "version": RAW_VERSION,
        "mapper_version": MAPPER_VERSION,
        "provider": first.provider,
        "project": first.project,
        "trace_id": first.trace_id,
        "objects": [obj.to_wire() for obj in objects],
    }


def read_objects(raw: Any) -> list[ProviderObject]:
    if not isinstance(raw, dict) or raw.get("version") != RAW_VERSION:
        return []
    return [
        ProviderObject(
            raw["provider"], raw["project"], raw["trace_id"], obj["kind"], obj["id"], obj.get("revision"),
            obj["hash"], _restore_payload(obj), tuple(obj.get("omissions", ())),
        )
        for obj in raw["objects"]
    ]
