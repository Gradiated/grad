"""SandboxDriver ABC and AutoDriverRouter for grad-sandboxd."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import time
from typing import TYPE_CHECKING

from ..models import (
    DriverUnavailableError,
    ExecRequest,
    ExecResponse,
    SandboxHandle,
    SandboxSpec,
    SnapshotInfo,
)

if TYPE_CHECKING:
    from ..proxy import ProxyManager, ProxyRoute


class SandboxDriver(ABC):
    """Abstract runtime backend for isolated sandboxes."""

    name: str = "base"
    supports_snapshots: bool = False

    @abstractmethod
    async def is_available(self) -> bool:
        """Return True if this driver can provision sandboxes on the current host."""

    @abstractmethod
    async def create(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        """Create and start a sandbox matching ``spec``."""

    @abstractmethod
    async def exec(self, handle: SandboxHandle, req: ExecRequest) -> ExecResponse:
        """Execute a command inside the sandbox."""

    @abstractmethod
    async def read_file(self, handle: SandboxHandle, path: str) -> bytes:
        """Read raw bytes from ``path`` inside the sandbox."""

    @abstractmethod
    async def write_file(self, handle: SandboxHandle, path: str, data: bytes) -> None:
        """Write raw bytes to ``path`` inside the sandbox (creating parents if needed)."""

    @abstractmethod
    async def upload_archive(
        self, handle: SandboxHandle, dest: str, tar_gz_bytes: bytes
    ) -> None:
        """Extract validated tar.gz bytes into ``dest`` inside the sandbox."""

    @abstractmethod
    async def download_archive(self, handle: SandboxHandle, src: str) -> bytes:
        """Pack ``src`` inside the sandbox and return tar.gz bytes."""

    @abstractmethod
    async def snapshot(
        self, handle: SandboxHandle, snapshot_id: str, name: str | None = None
    ) -> SnapshotInfo:
        """Create a point-in-time snapshot of the sandbox."""

    @abstractmethod
    async def destroy(self, handle: SandboxHandle) -> None:
        """Idempotently stop and remove all resources owned by the sandbox."""

    async def attach_proxy(
        self,
        handle: SandboxHandle,
        route: ProxyRoute,
        proxy_manager: ProxyManager,
    ) -> str:
        """Expose an authenticated HTTP proxy URL reachable from inside the sandbox."""
        return await proxy_manager.tcp_sandbox_url(route)

    async def status(self, handle: SandboxHandle) -> str:
        """Return current lifecycle status of the sandbox."""
        return handle.status

    def owns_snapshot(self, snapshot_id: str) -> bool:
        """Return True if this driver holds the named snapshot."""
        return False

    async def reap_orphans(self, *, active_ids: set[str] | None = None) -> list[str]:
        """Reap any orphaned driver resources left behind by a prior daemon process."""
        return []


class AutoDriverRouter:
    """Routes sandbox creation requests to the best available driver."""

    DEFAULT_PRIORITY: tuple[str, ...] = ("firecracker", "kubernetes", "docker")

    def __init__(
        self,
        drivers: list[SandboxDriver],
        *,
        default_driver: str = "auto",
        availability_cache_ttl_s: float = 30.0,
    ) -> None:
        self._drivers: dict[str, SandboxDriver] = {d.name: d for d in drivers}
        self._configured_default = default_driver
        self._availability_cache_ttl_s = availability_cache_ttl_s
        self._avail_cache: dict[str, bool] | None = None
        self._avail_cache_expires_at: float = 0.0
        self._avail_lock = asyncio.Lock()

    def get(self, name: str) -> SandboxDriver:
        driver = self._drivers.get(name)
        if driver is None:
            raise DriverUnavailableError(f"Unknown sandbox driver: {name!r}")
        return driver

    async def _probe_all(self) -> dict[str, bool]:
        drivers = list(self._drivers.values())
        if not drivers:
            return {}

        async def _check(driver: SandboxDriver) -> bool:
            try:
                return bool(await driver.is_available())
            except Exception:
                return False

        results = await asyncio.gather(*(_check(driver) for driver in drivers))
        return {driver.name: ok for driver, ok in zip(drivers, results, strict=True)}

    async def available_drivers(self, *, refresh: bool = False) -> list[SandboxDriver]:
        now = time.monotonic()
        if (
            not refresh
            and self._avail_cache is not None
            and now < self._avail_cache_expires_at
        ):
            return [
                driver
                for name, driver in self._drivers.items()
                if self._avail_cache.get(name, False)
            ]

        async with self._avail_lock:
            now = time.monotonic()
            if (
                not refresh
                and self._avail_cache is not None
                and now < self._avail_cache_expires_at
            ):
                return [
                    driver
                    for name, driver in self._drivers.items()
                    if self._avail_cache.get(name, False)
                ]
            probed = await self._probe_all()
            self._avail_cache = probed
            self._avail_cache_expires_at = time.monotonic() + self._availability_cache_ttl_s
            return [
                driver
                for name, driver in self._drivers.items()
                if probed.get(name, False)
            ]

    async def default_driver_name(self, *, refresh: bool = False) -> str:
        avail_names = {d.name for d in await self.available_drivers(refresh=refresh)}
        if self._configured_default != "auto" and self._configured_default in avail_names:
            return self._configured_default
        for name in self.DEFAULT_PRIORITY:
            if name in avail_names:
                return name
        for name in self._drivers:
            if name in avail_names:
                return name
        return self._configured_default

    async def snapshots_supported(self, *, refresh: bool = False) -> bool:
        for driver in await self.available_drivers(refresh=refresh):
            if driver.supports_snapshots:
                return True
        return False

    async def select(self, requested_driver: str, spec: SandboxSpec) -> SandboxDriver:
        if requested_driver and requested_driver != "auto":
            driver = self._drivers.get(requested_driver)
            if driver is None:
                raise DriverUnavailableError(f"Unknown sandbox driver: {requested_driver!r}")
            if not await driver.is_available():
                raise DriverUnavailableError(
                    f"Requested sandbox driver {requested_driver!r} is not available on this host"
                )
            return driver

        # If restoring from a snapshot, route directly to the driver that owns it.
        if spec.snapshot_id:
            for driver in self._drivers.values():
                if driver.owns_snapshot(spec.snapshot_id) and await driver.is_available():
                    return driver

        # Explicit configured default takes precedence when compatible.
        if self._configured_default != "auto":
            driver = self._drivers.get(self._configured_default)
            if driver is not None and await driver.is_available():
                if not (driver.name == "firecracker" and spec.gpu > 0):
                    return driver

        # Capability-based auto selection: Firecracker -> Kubernetes -> Docker -> any other.
        ordered_names = list(self.DEFAULT_PRIORITY) + [
            n for n in self._drivers if n not in self.DEFAULT_PRIORITY
        ]
        for name in ordered_names:
            driver = self._drivers.get(name)
            if driver is None:
                continue
            if name == "firecracker" and spec.gpu > 0:
                continue
            if await driver.is_available():
                return driver

        raise DriverUnavailableError(
            "No sandbox driver is available on this host (checked firecracker, kubernetes, docker)"
        )

    async def reap_orphans(self, *, active_ids: set[str] | None = None) -> list[str]:
        """Reap orphaned containers/networks/VMs across all registered drivers."""
        reaped: list[str] = []
        for driver in self._drivers.values():
            try:
                reaped.extend(await driver.reap_orphans(active_ids=active_ids))
            except Exception:
                pass
        return reaped
