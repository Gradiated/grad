"""TTL lease tracker, capacity enforcer, and background reaper for grad-sandboxd."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from .models import (
    CapacityExceededError,
    SandboxHandle,
    SandboxNotFoundError,
    SandboxResponse,
    format_rfc3339,
    utc_now,
)

logger = logging.getLogger(__name__)

DestroyCallback = Callable[[SandboxHandle], Awaitable[None]]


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


class LeaseManager:
    """Tracks active sandbox leases, enforces max capacity, and reaps expired leases."""

    def __init__(
        self,
        *,
        max_sandboxes: int = 64,
        reap_interval_s: float = 5.0,
        destroy_callback: DestroyCallback | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.max_sandboxes = max_sandboxes
        self.reap_interval_s = reap_interval_s
        self._destroy_callback = destroy_callback
        self._clock = clock
        self._leases: dict[str, SandboxLease] = {}
        self._reserved: int = 0
        self._lock = asyncio.Lock()
        self._reaper_task: asyncio.Task[None] | None = None
        self._closed = False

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
            return self._leases.pop(sandbox_id, None)

    async def reap_expired_once(self) -> list[str]:
        """Find and destroy all leases whose ``expires_at`` has passed."""
        now = self._clock()
        expired: list[SandboxLease] = []
        async with self._lock:
            for sid, lease in list(self._leases.items()):
                if lease.expires_at <= now:
                    expired.append(self._leases.pop(sid))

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
