"""SandboxDriver ABC and AutoDriverRouter for grad-sandboxd."""

from __future__ import annotations

from abc import ABC, abstractmethod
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


class AutoDriverRouter:
    """Routes sandbox creation requests to the best available driver."""

    DEFAULT_PRIORITY: tuple[str, ...] = ("firecracker", "kubernetes", "docker")

    def __init__(
        self,
        drivers: list[SandboxDriver],
        *,
        default_driver: str = "auto",
    ) -> None:
        self._drivers: dict[str, SandboxDriver] = {d.name: d for d in drivers}
        self._configured_default = default_driver

    def get(self, name: str) -> SandboxDriver:
        driver = self._drivers.get(name)
        if driver is None:
            raise DriverUnavailableError(f"Unknown sandbox driver: {name!r}")
        return driver

    async def available_drivers(self) -> list[SandboxDriver]:
        available: list[SandboxDriver] = []
        for driver in self._drivers.values():
            if await driver.is_available():
                available.append(driver)
        return available

    async def default_driver_name(self) -> str:
        if self._configured_default != "auto":
            driver = self._drivers.get(self._configured_default)
            if driver is not None and await driver.is_available():
                return driver.name
        for name in self.DEFAULT_PRIORITY:
            driver = self._drivers.get(name)
            if driver is not None and await driver.is_available():
                return driver.name
        for driver in self._drivers.values():
            if await driver.is_available():
                return driver.name
        return self._configured_default

    async def snapshots_supported(self) -> bool:
        for driver in await self.available_drivers():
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
