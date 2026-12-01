"""Firecracker Unix Domain Socket REST API client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from ..models import SandboxError

DEFAULT_BOOT_ARGS = "console=ttyS0 reboot=k panic=1 pci=off init=/sbin/grad-init"


class FirecrackerAPIClient:
    """Async HTTP client for Firecracker's Unix Domain Socket REST API."""

    def __init__(self, api_socket: Path, *, timeout_s: float = 30.0) -> None:
        self.api_socket = api_socket
        self._transport = httpx.AsyncHTTPTransport(uds=str(api_socket))
        self._client = httpx.AsyncClient(
            transport=self._transport,
            base_url="http://localhost",
            timeout=httpx.Timeout(timeout_s),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        resp = await self._client.request(method, path, json=payload)
        if resp.status_code >= 400:
            detail = resp.text.strip()
            raise SandboxError(
                "firecracker_api_error",
                f"Firecracker {method} {path} returned {resp.status_code}: {detail}",
                500,
            )
        if resp.content:
            try:
                return resp.json()
            except ValueError:
                return None
        return None

    async def put_boot_source(
        self,
        kernel_image_path: str,
        boot_args: str = DEFAULT_BOOT_ARGS,
        initrd_path: str | None = None,
    ) -> None:
        body: dict[str, Any] = {
            "kernel_image_path": kernel_image_path,
            "boot_args": boot_args,
        }
        if initrd_path:
            body["initrd_path"] = initrd_path
        await self._request("PUT", "/boot-source", body)

    async def put_drive(
        self,
        drive_id: str,
        path_on_host: str,
        *,
        is_root_device: bool = True,
        is_read_only: bool = False,
    ) -> None:
        await self._request(
            "PUT",
            f"/drives/{drive_id}",
            {
                "drive_id": drive_id,
                "path_on_host": path_on_host,
                "is_root_device": is_root_device,
                "is_read_only": is_read_only,
            },
        )

    async def put_machine_config(
        self,
        *,
        vcpu_count: int,
        mem_size_mib: int,
        smt: bool = False,
    ) -> None:
        await self._request(
            "PUT",
            "/machine-config",
            {
                "vcpu_count": vcpu_count,
                "mem_size_mib": mem_size_mib,
                "smt": smt,
            },
        )

    async def put_vsock(
        self,
        *,
        guest_cid: int,
        uds_path: str,
        vsock_id: str = "vsock0",
    ) -> None:
        await self._request(
            "PUT",
            "/vsock",
            {
                "vsock_id": vsock_id,
                "guest_cid": guest_cid,
                "uds_path": uds_path,
            },
        )

    async def start_instance(self) -> None:
        await self._request("PUT", "/actions", {"action_type": "InstanceStart"})

    async def pause_vm(self) -> None:
        await self._request("PATCH", "/vm", {"state": "Paused"})

    async def resume_vm(self) -> None:
        await self._request("PATCH", "/vm", {"state": "Resumed"})

    async def create_snapshot(
        self,
        *,
        snapshot_path: str,
        mem_file_path: str,
        snapshot_type: str = "Full",
    ) -> None:
        await self._request(
            "PUT",
            "/snapshot/create",
            {
                "snapshot_type": snapshot_type,
                "snapshot_path": snapshot_path,
                "mem_file_path": mem_file_path,
            },
        )

    async def load_snapshot(
        self,
        *,
        snapshot_path: str,
        mem_file_path: str,
        resume_vm: bool = True,
        enable_diff_snapshots: bool = False,
    ) -> None:
        await self._request(
            "PUT",
            "/snapshot/load",
            {
                "snapshot_path": snapshot_path,
                "mem_backend": {
                    "backend_path": mem_file_path,
                    "backend_type": "File",
                },
                "enable_diff_snapshots": enable_diff_snapshots,
                "resume_vm": resume_vm,
            },
        )
