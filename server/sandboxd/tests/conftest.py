"""Shared pytest fixtures and helpers for grad-sandboxd tests."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any

from grad_sandboxd.archive import create_tar_gz_from_dir, safe_extract_tar_gz
from grad_sandboxd.drivers import SandboxDriver
from grad_sandboxd.models import (
    ExecRequest,
    ExecResponse,
    FileNotFoundSandboxError,
    SandboxHandle,
    SandboxSpec,
    SnapshotInfo,
    SnapshotNotFoundError,
)


def make_tar_gz(entries: dict[str, bytes | tuple[str, str]]) -> bytes:
    """Create a tar.gz archive from {path: bytes | ('symlink'|'hardlink', target)}."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, spec in entries.items():
            info = tarfile.TarInfo(name=name)
            if isinstance(spec, bytes):
                info.type = tarfile.REGTYPE
                info.size = len(spec)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(spec))
            else:
                kind, target = spec
                info.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
                info.linkname = target
                tf.addfile(info)
    return buf.getvalue()


class FakeSandboxDriver(SandboxDriver):
    """In-memory filesystem + command driver for contract and API tests."""

    def __init__(
        self,
        name: str = "docker",
        *,
        available: bool = True,
        supports_snapshots: bool = True,
        fail_create: Exception | None = None,
        root_dir: Path | None = None,
    ) -> None:
        self.name = name
        self._available = available
        self.supports_snapshots = supports_snapshots
        self.fail_create = fail_create
        self.root_dir = root_dir
        self.created: list[str] = []
        self.destroyed: list[str] = []
        self.files: dict[str, dict[str, bytes]] = {}
        self.snapshots: dict[str, dict[str, bytes]] = {}
        self.exec_calls: list[tuple[str, ExecRequest]] = []

    async def is_available(self) -> bool:
        return self._available

    def owns_snapshot(self, snapshot_id: str) -> bool:
        return snapshot_id in self.snapshots

    async def create(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        if self.fail_create is not None:
            raise self.fail_create
        if spec.snapshot_id:
            if spec.snapshot_id not in self.snapshots:
                raise SnapshotNotFoundError(spec.snapshot_id)
            self.files[sandbox_id] = dict(self.snapshots[spec.snapshot_id])
        else:
            self.files[sandbox_id] = {}
        self.created.append(sandbox_id)
        return SandboxHandle(
            sandbox_id=sandbox_id,
            driver=self.name,
            spec=spec,
            status="running",
            metadata={"image": spec.image},
        )

    async def exec(self, handle: SandboxHandle, req: ExecRequest) -> ExecResponse:
        self.exec_calls.append((handle.sandbox_id, req))
        argv = req.argv()
        return ExecResponse(
            exit_code=0,
            stdout=f"argv={argv} cwd={req.cwd} env={req.env} stdin={req.stdin}",
            stderr="",
            duration_s=0.01,
            timed_out=False,
        )

    async def read_file(self, handle: SandboxHandle, path: str) -> bytes:
        store = self.files.get(handle.sandbox_id, {})
        if path not in store:
            raise FileNotFoundSandboxError(path)
        return store[path]

    async def write_file(self, handle: SandboxHandle, path: str, data: bytes) -> None:
        self.files.setdefault(handle.sandbox_id, {})[path] = data

    async def upload_archive(
        self, handle: SandboxHandle, dest: str, tar_gz_bytes: bytes
    ) -> None:
        assert self.root_dir is not None
        target = self.root_dir / handle.sandbox_id / dest.lstrip("/")
        safe_extract_tar_gz(tar_gz_bytes, target)
        for p in target.rglob("*"):
            if p.is_file():
                rel = "/" + str(p.relative_to(self.root_dir / handle.sandbox_id))
                self.files.setdefault(handle.sandbox_id, {})[rel] = p.read_bytes()

    async def download_archive(self, handle: SandboxHandle, src: str) -> bytes:
        assert self.root_dir is not None
        target = self.root_dir / handle.sandbox_id / src.lstrip("/")
        if not target.exists():
            raise FileNotFoundSandboxError(src)
        return create_tar_gz_from_dir(target)

    async def snapshot(
        self, handle: SandboxHandle, snapshot_id: str, name: str | None = None
    ) -> SnapshotInfo:
        self.snapshots[snapshot_id] = dict(self.files.get(handle.sandbox_id, {}))
        return SnapshotInfo(snapshot_id=snapshot_id, driver=self.name, name=name)

    async def destroy(self, handle: SandboxHandle) -> None:
        self.destroyed.append(handle.sandbox_id)
        self.files.pop(handle.sandbox_id, None)
        handle.status = "stopped"
