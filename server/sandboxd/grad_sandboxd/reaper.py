"""TTL lease tracker, persistent lease store, capacity enforcer, and background reaper for grad-sandboxd."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import (
    CapacityExceededError,
    SandboxHandle,
    SandboxNotFoundError,
    SandboxResponse,
    SandboxSpec,
    format_rfc3339,
    utc_now,
)

logger = logging.getLogger(__name__)

DestroyCallback = Callable[[SandboxHandle], Awaitable[None]]


def _parse_rfc3339(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class SandboxLease:
    handle: SandboxHandle
    created_at: datetime
    expires_at: datetime
    rollout_id: str | None = None
    owner_id: str | None = None

    def to_response(self) -> SandboxResponse:
        return SandboxResponse(
            id=self.handle.sandbox_id,
            driver=self.handle.driver,
            status=self.handle.status,
            created_at=format_rfc3339(self.created_at),
            expires_at=format_rfc3339(self.expires_at),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "sandbox_id": self.handle.sandbox_id,
            "driver": self.handle.driver,
            "status": self.handle.status,
            "spec": self.handle.spec.model_dump(mode="json"),
            "metadata": dict(self.handle.metadata),
            "created_at": format_rfc3339(self.created_at),
            "expires_at": format_rfc3339(self.expires_at),
            "rollout_id": self.rollout_id,
            "owner_id": self.owner_id,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> SandboxLease:
        spec = SandboxSpec.model_validate(raw.get("spec") or {})
        handle = SandboxHandle(
            sandbox_id=str(raw["sandbox_id"]),
            driver=str(raw["driver"]),
            spec=spec,
            status=str(raw.get("status", "running")),
            metadata=dict(raw.get("metadata") or {}),
        )
        return cls(
            handle=handle,
            created_at=_parse_rfc3339(str(raw["created_at"])),
            expires_at=_parse_rfc3339(str(raw["expires_at"])),
            rollout_id=raw.get("rollout_id"),
            owner_id=raw.get("owner_id"),
        )


class LeaseManager:
    """Tracks active sandbox leases, persists state to disk, enforces capacity, and reaps expired leases."""

    def __init__(
        self,
        *,
        max_sandboxes: int = 64,
        reap_interval_s: float = 5.0,
        destroy_callback: DestroyCallback | None = None,
        clock: Callable[[], datetime] = utc_now,
        state_dir: Path | None = None,
    ) -> None:
        self.max_sandboxes = max_sandboxes
        self.reap_interval_s = reap_interval_s
        self._destroy_callback = destroy_callback
        self._clock = clock
        self._state_dir = state_dir
        self._leases: dict[str, SandboxLease] = {}
        self._reserved: int = 0
        self._lock = asyncio.Lock()
        self._reaper_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def state_file(self) -> Path | None:
        if self._state_dir is None:
            return None
        return self._state_dir / "leases.json"

    def _persist_locked(self) -> None:
        path = self.state_file
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "leases": [lease.to_record() for lease in self._leases.values()],
            }
            tmp_path = path.with_suffix(f".json.tmp.{os.getpid()}")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception:
            logger.exception("Failed to persist sandbox lease state to %s", path)

    def load_persisted_leases(self) -> list[SandboxLease]:
        """Read any lease records persisted on disk by a previous daemon run."""
        path = self.state_file
        if path is None or not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to parse persisted lease state at %s", path)
            return []

        items = raw.get("leases") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return []

        loaded: list[SandboxLease] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            try:
                loaded.append(SandboxLease.from_record(entry))
            except Exception:
                logger.warning("Skipping corrupt persisted lease record: %r", entry)
        return loaded

    async def reap_persisted_leases(self) -> list[str]:
        """Destroy any leases persisted on disk from a prior daemon process and clear stale state."""
        stale = self.load_persisted_leases()
        reaped: list[str] = []
        for lease in stale:
            sid = lease.handle.sandbox_id
            reaped.append(sid)
            if self._destroy_callback is not None:
                try:
                    await self._destroy_callback(lease.handle)
                except Exception:
                    logger.exception(
                        "Error destroying persisted orphaned sandbox %s on startup", sid
                    )

        async with self._lock:
            self._persist_locked()

        if reaped:
            logger.info("Reaped %d persisted orphaned lease(s) on startup: %s", len(reaped), reaped)
        return reaped

    def set_destroy_callback(self, callback: DestroyCallback) -> None:
        self._destroy_callback = callback

    @property
    def active_count(self) -> int:
        return len(self._leases)

    async def reserve_slot(self) -> None:
        async with self._lock:
            if len(self._leases) + self._reserved >= self.max_sandboxes:
                raise CapacityExceededError(self.max_sandboxes)
            self._reserved += 1

    async def release_reservation(self) -> None:
        async with self._lock:
            if self._reserved > 0:
                self._reserved -= 1

    async def commit_lease(
        self,
        handle: SandboxHandle,
        *,
        ttl_s: float,
        rollout_id: str | None = None,
        owner_id: str | None = None,
        consume_reservation: bool = True,
    ) -> SandboxLease:
        now = self._clock()
        lease = SandboxLease(
            handle=handle,
            created_at=now,
            expires_at=now + timedelta(seconds=ttl_s),
            rollout_id=rollout_id,
            owner_id=owner_id,
        )
        async with self._lock:
            if consume_reservation and self._reserved > 0:
                self._reserved -= 1
            elif not consume_reservation and len(self._leases) + self._reserved >= self.max_sandboxes:
                raise CapacityExceededError(self.max_sandboxes)
            self._leases[handle.sandbox_id] = lease
            self._persist_locked()
        return lease

    async def get(self, sandbox_id: str, *, owner_id: str | None = None) -> SandboxLease:
        async with self._lock:
            lease = self._leases.get(sandbox_id)
            if lease is None or (lease.owner_id is not None and owner_id != lease.owner_id):
                raise SandboxNotFoundError(sandbox_id)
            return lease

    async def list_leases(self, *, owner_id: str | None = None) -> list[SandboxLease]:
        async with self._lock:
            if owner_id is not None:
                return [l for l in self._leases.values() if l.owner_id == owner_id]
            return [l for l in self._leases.values() if l.owner_id is None]

    async def heartbeat(
        self, sandbox_id: str, ttl_s: float, *, owner_id: str | None = None
    ) -> SandboxLease:
        async with self._lock:
            lease = self._leases.get(sandbox_id)
            if lease is None or (lease.owner_id is not None and owner_id != lease.owner_id):
                raise SandboxNotFoundError(sandbox_id)
            lease.expires_at = self._clock() + timedelta(seconds=ttl_s)
            self._persist_locked()
            return lease

    async def remove(
        self, sandbox_id: str, *, owner_id: str | None = None
    ) -> SandboxLease | None:
        async with self._lock:
            lease = self._leases.get(sandbox_id)
            if lease is None:
                return None
            if lease.owner_id is not None and owner_id != lease.owner_id:
                raise SandboxNotFoundError(sandbox_id)
            removed = self._leases.pop(sandbox_id, None)
            self._persist_locked()
            return removed

    async def reap_expired_once(self) -> list[str]:
        """Find and destroy all leases whose ``expires_at`` has passed."""
        now = self._clock()
        expired: list[SandboxLease] = []
        async with self._lock:
            for sid, lease in list(self._leases.items()):
                if lease.expires_at <= now:
                    expired.append(self._leases.pop(sid))
            if expired:
                self._persist_locked()

        reaped_ids: list[str] = []
        for lease in expired:
            sid = lease.handle.sandbox_id
            reaped_ids.append(sid)
            if self._destroy_callback is not None:
                try:
                    await self._destroy_callback(lease.handle)
                except Exception:
                    logger.exception("Error destroying expired sandbox %s", sid)
        return reaped_ids

    def start(self) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        self._closed = False
        self._reaper_task = asyncio.create_task(self._reap_loop(), name="grad-sandboxd-reaper")

    async def _reap_loop(self) -> None:
        while not self._closed:
            try:
                await asyncio.sleep(self.reap_interval_s)
                if self._closed:
                    break
                reaped = await self.reap_expired_once()
                if reaped:
                    logger.info("Reaped %d expired sandbox(es): %s", len(reaped), reaped)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Unexpected error in sandbox reaper loop")

    async def close(self, *, destroy_all: bool = True, timeout_s: float = 30.0) -> None:
        self._closed = True
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            try:
                await self._reaper_task
            except asyncio.CancelledError:
                pass
            self._reaper_task = None

        if not destroy_all:
            return

        async with self._lock:
            remaining = list(self._leases.values())
            self._leases.clear()
            self._persist_locked()

        if remaining and self._destroy_callback is not None:
            async def _safe_destroy(handle: SandboxHandle) -> None:
                try:
                    await self._destroy_callback(handle)
                except Exception:
                    logger.exception(
                        "Error cleaning up sandbox %s on shutdown", handle.sandbox_id
                    )

            try:
                await asyncio.wait_for(
                    asyncio.gather(*(_safe_destroy(lease.handle) for lease in remaining)),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for %d sandboxes to clean up", len(remaining))
