"""AWS Firecracker MicroVM sandbox driver for grad-sandboxd.

Supports:
- Real Firecracker REST API over Unix Domain Socket (httpx.AsyncHTTPTransport(uds=...))
- Optional Firecracker jailer support (chroot + uid/gid drop + cgroup)
- OCI image -> ext4 rootfs builder with Copy-on-Write per-VM clones
- Fast microVM pause -> snapshot -> resume and ~150ms snapshot fork restores
- VM-wrapped Docker Compose stacks (e.g. PostHog-class multi-service environments)
- Zero-NIC AF_VSOCK guest agent RPC + host-side SSRF-guarded HTTP proxy tunneling
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import posixpath
import shutil
import struct
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import yaml

from ..archive import validate_tar_gz
from ..models import (
    ExecRequest,
    ExecResponse,
    FileNotFoundSandboxError,
    InvalidArchiveError,
    SandboxError,
    SandboxHandle,
    SandboxSpec,
    SandboxTimeoutError,
    SnapshotInfo,
    SnapshotNotFoundError,
    validate_abs_path,
)
from . import SandboxDriver
from .docker import CommandRunner, default_command_runner
from .rootfs_builder import RootfsBuilder

if TYPE_CHECKING:
    from ..proxy import ProxyManager, ProxyRoute

logger = logging.getLogger(__name__)

DEFAULT_GUEST_VSOCK_PORT = 5252
DEFAULT_PROXY_VSOCK_PORT = 5253
DEFAULT_BOOT_ARGS = "console=ttyS0 reboot=k panic=1 pci=off init=/sbin/grad-init"
MAX_RPC_FRAME_BYTES = 128 * 1024 * 1024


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


class GuestAgentClient:
    """Async RPC client talking to guest_agent over Firecracker's vsock UDS mux."""

    def __init__(
        self,
        uds_path: Path,
        *,
        vsock_port: int = DEFAULT_GUEST_VSOCK_PORT,
        use_firecracker_connect: bool = True,
    ) -> None:
        self.uds_path = uds_path
        self.vsock_port = vsock_port
        self.use_firecracker_connect = use_firecracker_connect
        self._req_counter = 0

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self._req_counter += 1
        req_id = f"req-{self._req_counter}"

        async def _exchange() -> dict[str, Any]:
            reader, writer = await asyncio.open_unix_connection(str(self.uds_path))
            try:
                if self.use_firecracker_connect:
                    writer.write(f"CONNECT {self.vsock_port}\n".encode("ascii"))
                    await writer.drain()
                    ack = await reader.readline()
                    if not ack.startswith(b"OK "):
                        raise SandboxError(
                            "vsock_connect_failed",
                            f"Firecracker vsock handshake failed: {ack!r}",
                            500,
                        )

                frame_body = json.dumps(
                    {"id": req_id, "method": method, "params": params or {}},
                    separators=(",", ":"),
                ).encode("utf-8")
                writer.write(struct.pack("!I", len(frame_body)) + frame_body)
                await writer.drain()

                header = await reader.readexactly(4)
                (resp_len,) = struct.unpack("!I", header)
                if resp_len > MAX_RPC_FRAME_BYTES:
                    raise SandboxError(
                        "guest_frame_too_large",
                        f"Guest response length {resp_len} exceeds limit",
                        500,
                    )
                raw = await reader.readexactly(resp_len)
                return json.loads(raw.decode("utf-8"))
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

        try:
            resp = await asyncio.wait_for(_exchange(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise SandboxTimeoutError(
                f"Guest agent RPC {method!r} timed out after {timeout_s}s"
            ) from exc

        if not resp.get("ok"):
            err = resp.get("error") or {}
            code = str(err.get("code", "guest_error"))
            msg = str(err.get("message", "Guest agent returned error"))
            if code == "file_not_found":
                raise FileNotFoundSandboxError(str((params or {}).get("path") or (params or {}).get("src") or ""))
            if code == "bad_request":
                raise SandboxError("bad_request", msg, 400)
            raise SandboxError(code, msg, 500)

        return dict(resp.get("result") or {})

    async def wait_ready(self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.05) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self.uds_path.exists():
                try:
                    res = await self.call("ping", timeout_s=2.0)
                    if res.get("ok"):
                        return
                except Exception as exc:
                    last_err = exc
            await asyncio.sleep(poll_interval_s)
        raise SandboxTimeoutError(
            f"Timed out waiting for Firecracker guest agent on {self.uds_path}: {last_err}"
        )


@dataclass
class LaunchedVM:
    api_socket: Path
    vsock_uds: Path
    process: asyncio.subprocess.Process | None = None
    terminate_callback: Callable[[], Awaitable[None]] | None = None
    guest_proxy_host_uds: bool = False  # True in non-KVM test mode so guest uses AF_UNIX for proxy


VMLauncher = Callable[[str, Path, Path, Path], Awaitable[LaunchedVM]]


@dataclass
class FirecrackerConfig:
    firecracker_bin: str = "firecracker"
    jailer_bin: str | None = None
    jailer_uid: int = 10001
    jailer_gid: int = 10001
    jailer_chroot_base: Path = Path("/srv/jailer")
    kernel_path: Path | None = None
    compose_rootfs_path: Path | None = None
    cache_dir: Path = Path("/var/cache/grad-sandboxd/firecracker")
    runtime_dir: Path = Path("/tmp/grad-fc")
    boot_args: str = DEFAULT_BOOT_ARGS
    kvm_device: Path = Path("/dev/kvm")
    max_vcpus: int = 16
    max_memory_mb: int = 32768
    boot_timeout_s: float = 30.0
    compose_boot_timeout_s: float = 180.0

    @classmethod
    def from_env(cls) -> FirecrackerConfig:
        kernel = os.environ.get("GRAD_FIRECRACKER_KERNEL")
        compose_rootfs = os.environ.get("GRAD_FIRECRACKER_COMPOSE_ROOTFS")
        jailer = os.environ.get("GRAD_FIRECRACKER_JAILER_BIN") or None
        return cls(
            firecracker_bin=os.environ.get("GRAD_FIRECRACKER_BIN", "firecracker"),
            jailer_bin=jailer,
            jailer_uid=int(os.environ.get("GRAD_FIRECRACKER_JAILER_UID", "10001")),
            jailer_gid=int(os.environ.get("GRAD_FIRECRACKER_JAILER_GID", "10001")),
            jailer_chroot_base=Path(
                os.environ.get("GRAD_FIRECRACKER_JAILER_CHROOT", "/srv/jailer")
            ),
            kernel_path=Path(kernel) if kernel else None,
            compose_rootfs_path=Path(compose_rootfs) if compose_rootfs else None,
            cache_dir=Path(
                os.environ.get(
                    "GRAD_FIRECRACKER_CACHE_DIR", "/var/cache/grad-sandboxd/firecracker"
                )
            ),
            runtime_dir=Path(
                os.environ.get(
                    "GRAD_FIRECRACKER_RUNTIME_DIR",
                    "/tmp/grad-fc",
                )
            ),
            boot_args=os.environ.get("GRAD_FIRECRACKER_BOOT_ARGS", DEFAULT_BOOT_ARGS),
        )


def build_jailer_argv(
    config: FirecrackerConfig,
    sandbox_id: str,
    api_socket: Path,
) -> list[str]:
    assert config.jailer_bin is not None
    fc_exec = shutil.which(config.firecracker_bin) or config.firecracker_bin
    return [
        config.jailer_bin,
        "--id",
        sandbox_id,
        "--exec-file",
        fc_exec,
        "--uid",
        str(config.jailer_uid),
        "--gid",
        str(config.jailer_gid),
        "--chroot-base-dir",
        str(config.jailer_chroot_base),
        "--cgroup-version",
        "2",
        "--",
        "--api-sock",
        str(api_socket),
    ]


class FirecrackerSandboxDriver(SandboxDriver):
    """Production AWS Firecracker microVM driver with snapshots and VM-wrapped Compose."""

    name = "firecracker"
    supports_snapshots = True

    def __init__(
        self,
        *,
        config: FirecrackerConfig | None = None,
        rootfs_builder: RootfsBuilder | None = None,
        launcher: VMLauncher | None = None,
        runner: CommandRunner = default_command_runner,
    ) -> None:
        self.config = config or FirecrackerConfig.from_env()
        self.runner = runner
        self.rootfs_builder = rootfs_builder or RootfsBuilder(
            cache_dir=self.config.cache_dir,
            runner=runner,
        )
        self._launcher = launcher
        self._next_cid = 3
        self._cid_lock = asyncio.Lock()
        self._vms: dict[str, LaunchedVM] = {}
        self._snapshots_dir = self.config.cache_dir / "snapshots"

    async def is_available(self) -> bool:
        if self._launcher is not None:
            return True
        if not self.config.kvm_device.exists():
            return False
        if shutil.which(self.config.firecracker_bin) is None:
            return False
        if self.config.kernel_path is None or not self.config.kernel_path.is_file():
            return False
        return True

    def owns_snapshot(self, snapshot_id: str) -> bool:
        return (self._snapshots_dir / snapshot_id / "metadata.json").is_file()

    async def _allocate_cid(self) -> int:
        async with self._cid_lock:
            cid = self._next_cid
            self._next_cid += 1
            return cid

    async def _default_launch_vm(
        self,
        sandbox_id: str,
        vm_dir: Path,
        api_socket: Path,
        vsock_uds: Path,
    ) -> LaunchedVM:
        if api_socket.exists():
            api_socket.unlink()
        if vsock_uds.exists():
            vsock_uds.unlink()

        if self.config.jailer_bin:
            cmd = build_jailer_argv(self.config, sandbox_id, api_socket)
        else:
            cmd = [self.config.firecracker_bin, "--api-sock", str(api_socket), "--id", sandbox_id]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        # Wait for Firecracker API Unix socket to appear
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if api_socket.exists():
                return LaunchedVM(api_socket=api_socket, vsock_uds=vsock_uds, process=proc)
            if proc.returncode is not None:
                err = (await proc.stderr.read()).decode("utf-8", errors="replace") if proc.stderr else ""
                raise SandboxError(
                    "firecracker_launch_failed",
                    f"Firecracker exited early (rc={proc.returncode}): {err.strip()}",
                    500,
                )
            await asyncio.sleep(0.02)

        proc.kill()
        raise SandboxTimeoutError(f"Timed out waiting for Firecracker API socket {api_socket}")

    async def _launch(self, sandbox_id: str, vm_dir: Path) -> LaunchedVM:
        api_socket = vm_dir / "fc.sock"
        vsock_uds = vm_dir / "vs.sock"
        if self._launcher is not None:
            return await self._launcher(sandbox_id, vm_dir, api_socket, vsock_uds)
        return await self._default_launch_vm(sandbox_id, vm_dir, api_socket, vsock_uds)

    async def _terminate_vm(self, vm: LaunchedVM) -> None:
        if vm.terminate_callback is not None:
            await vm.terminate_callback()
        if vm.process is not None and vm.process.returncode is None:
            vm.process.terminate()
            try:
                await asyncio.wait_for(vm.process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                vm.process.kill()
                await vm.process.wait()

    async def create(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        if spec.gpu > 0:
            raise SandboxError(
                "unsupported_spec",
                "Firecracker microVMs do not support GPU passthrough; use docker or kubernetes driver",
                422,
            )

        vm_dir = self.config.runtime_dir / sandbox_id
        vm_dir.mkdir(parents=True, exist_ok=True)
        launched: LaunchedVM | None = None

        try:
            if spec.snapshot_id:
                return await self._restore_from_snapshot(sandbox_id, spec, vm_dir)

            is_compose = bool(spec.compose_yaml)
            primary_service: str | None = None
            if is_compose:
                assert spec.compose_yaml is not None
                parsed = yaml.safe_load(spec.compose_yaml)
                if not isinstance(parsed, dict) or not isinstance(parsed.get("services"), dict) or not parsed["services"]:
                    raise SandboxError("invalid_spec", "compose_yaml must define at least one service", 400)
                services = [str(s) for s in parsed["services"].keys()]
                primary_service = spec.primary_service or services[0]
                if primary_service not in services:
                    raise SandboxError(
                        "invalid_spec",
                        f"primary_service {primary_service!r} not in compose services {services}",
                        400,
                    )
                if self.config.compose_rootfs_path is None or not self.config.compose_rootfs_path.is_file():
                    raise SandboxError(
                        "compose_rootfs_missing",
                        "GRAD_FIRECRACKER_COMPOSE_ROOTFS must point to a pre-baked Compose rootfs ext4 image",
                        422,
                    )
                base_rootfs = self.config.compose_rootfs_path
            elif spec.image:
                base_rootfs = await self.rootfs_builder.ensure_rootfs(spec.image, disk_mb=spec.disk_mb)
            else:
                raise SandboxError(
                    "invalid_spec",
                    "Firecracker driver requires spec.image, spec.compose_yaml, or spec.snapshot_id",
                    422,
                )

            vm_rootfs = vm_dir / "rootfs.ext4"
            await self.rootfs_builder.clone_rootfs(base_rootfs, vm_rootfs, disk_mb=spec.disk_mb)

            launched = await self._launch(sandbox_id, vm_dir)
            self._vms[sandbox_id] = launched

            vcpu_count = max(1, min(self.config.max_vcpus, math.ceil(spec.cpu)))
            mem_mib = max(128, min(self.config.max_memory_mb, spec.memory_mb))
            guest_cid = await self._allocate_cid()
            kernel_path = str(self.config.kernel_path or "/var/lib/firecracker/vmlinux")

            fc = FirecrackerAPIClient(launched.api_socket)
            try:
                await fc.put_boot_source(kernel_path, self.config.boot_args)
                await fc.put_drive("rootfs", str(vm_rootfs), is_root_device=True, is_read_only=False)
                await fc.put_machine_config(vcpu_count=vcpu_count, mem_size_mib=mem_mib, smt=False)
                await fc.put_vsock(guest_cid=guest_cid, uds_path=str(launched.vsock_uds))
                await fc.start_instance()
            finally:
                await fc.close()

            guest = GuestAgentClient(launched.vsock_uds)
            await guest.wait_ready(timeout_s=self.config.boot_timeout_s)

            # Ensure workdir exists in single-VM mode
            if not is_compose:
                await guest.call("exec", {"command": ["mkdir", "-p", spec.workdir], "timeout_s": 10.0})
            else:
                assert spec.compose_yaml is not None
                await self._bootstrap_compose_in_vm(guest, spec)

            return SandboxHandle(
                sandbox_id=sandbox_id,
                driver=self.name,
                spec=spec,
                status="running",
                metadata={
                    "vm_dir": str(vm_dir),
                    "api_socket": str(launched.api_socket),
                    "vsock_uds": str(launched.vsock_uds),
                    "rootfs_path": str(vm_rootfs),
                    "guest_cid": guest_cid,
                    "compose_mode": is_compose,
                    "compose_dir": "/opt/grad-compose",
                    "primary_service": primary_service,
                    "guest_proxy_host_uds": launched.guest_proxy_host_uds,
                },
            )
        except Exception:
            if launched is not None:
                await self._terminate_vm(launched)
                self._vms.pop(sandbox_id, None)
            shutil.rmtree(vm_dir, ignore_errors=True)
            raise

    async def _bootstrap_compose_in_vm(
        self, guest: GuestAgentClient, spec: SandboxSpec
    ) -> None:
        compose_dir = "/opt/grad-compose"
        if spec.compose_files_tar_b64:
            try:
                raw_files = base64.b64decode(spec.compose_files_tar_b64)
            except Exception as exc:
                raise InvalidArchiveError(f"Invalid base64 in compose_files_tar_b64: {exc}") from exc
            validate_tar_gz(raw_files)
            await guest.call(
                "tar_extract",
                {
                    "dest": compose_dir,
                    "tar_gz_b64": base64.b64encode(raw_files).decode("ascii"),
                },
                timeout_s=120.0,
            )

        assert spec.compose_yaml is not None
        await guest.call(
            "write_file",
            {
                "path": f"{compose_dir}/docker-compose.yml",
                "data_b64": base64.b64encode(spec.compose_yaml.encode("utf-8")).decode("ascii"),
            },
            timeout_s=30.0,
        )

        # Wait for in-VM Docker daemon, then bring up the compose stack
        res = await guest.call(
            "exec",
            {
                "command": [
                    "docker",
                    "compose",
                    "-f",
                    f"{compose_dir}/docker-compose.yml",
                    "up",
                    "-d",
                    "--wait",
                ],
                "cwd": compose_dir,
                "timeout_s": self.config.compose_boot_timeout_s,
            },
            timeout_s=self.config.compose_boot_timeout_s + 10.0,
        )
        if int(res.get("exit_code", 1)) != 0:
            raise SandboxError(
                "firecracker_compose_failed",
                f"In-VM docker compose up failed: {res.get('stderr', '')}",
                500,
            )

    async def _restore_from_snapshot(
        self, sandbox_id: str, spec: SandboxSpec, vm_dir: Path
    ) -> SandboxHandle:
        assert spec.snapshot_id is not None
        snap_dir = self._snapshots_dir / spec.snapshot_id
        meta_file = snap_dir / "metadata.json"
        if not meta_file.is_file():
            raise SnapshotNotFoundError(spec.snapshot_id)

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        snap_rootfs = Path(meta["rootfs_path"])
        snapshot_path = str(meta["snapshot_path"])
        mem_file_path = str(meta["mem_file_path"])

        vm_rootfs = vm_dir / "rootfs.ext4"
        await self.rootfs_builder.clone_rootfs(snap_rootfs, vm_rootfs)

        launched = await self._launch(sandbox_id, vm_dir)
        self._vms[sandbox_id] = launched

        try:
            fc = FirecrackerAPIClient(launched.api_socket)
            try:
                await fc.load_snapshot(
                    snapshot_path=snapshot_path,
                    mem_file_path=mem_file_path,
                    resume_vm=True,
                )
            finally:
                await fc.close()

            guest = GuestAgentClient(launched.vsock_uds)
            await guest.wait_ready(timeout_s=self.config.boot_timeout_s)
        except Exception:
            await self._terminate_vm(launched)
            self._vms.pop(sandbox_id, None)
            raise

        return SandboxHandle(
            sandbox_id=sandbox_id,
            driver=self.name,
            spec=spec,
            status="running",
            metadata={
                "vm_dir": str(vm_dir),
                "api_socket": str(launched.api_socket),
                "vsock_uds": str(launched.vsock_uds),
                "rootfs_path": str(vm_rootfs),
                "restored_from": spec.snapshot_id,
                "compose_mode": bool(meta.get("compose_mode", False)),
                "compose_dir": str(meta.get("compose_dir", "/opt/grad-compose")),
                "primary_service": meta.get("primary_service"),
                "guest_proxy_host_uds": launched.guest_proxy_host_uds,
            },
        )

    def _guest_client(self, handle: SandboxHandle) -> GuestAgentClient:
        return GuestAgentClient(Path(str(handle.metadata["vsock_uds"])))

    async def exec(self, handle: SandboxHandle, req: ExecRequest) -> ExecResponse:
        guest = self._guest_client(handle)
        cwd = req.cwd or handle.spec.workdir
        merged_env = {**handle.spec.env, **req.env}

        if handle.metadata.get("compose_mode"):
            compose_dir = str(handle.metadata["compose_dir"])
            primary = str(handle.metadata["primary_service"])
            cmd = [
                "docker",
                "compose",
                "-f",
                f"{compose_dir}/docker-compose.yml",
                "exec",
                "-T",
            ]
            if cwd:
                cmd.extend(["-w", cwd])
            for k, v in merged_env.items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.append(primary)
            cmd.extend(req.argv())
            params: dict[str, Any] = {
                "command": cmd,
                "cwd": compose_dir,
                "timeout_s": req.timeout_s,
                "stdin": req.stdin,
            }
        else:
            params = {
                "command": req.argv(),
                "cwd": cwd,
                "env": merged_env,
                "timeout_s": req.timeout_s,
                "stdin": req.stdin,
            }

        res = await guest.call("exec", params, timeout_s=req.timeout_s + 10.0)
        return ExecResponse(
            exit_code=int(res["exit_code"]),
            stdout=str(res["stdout"]),
            stderr=str(res["stderr"]),
            duration_s=float(res["duration_s"]),
            timed_out=bool(res["timed_out"]),
        )

    async def read_file(self, handle: SandboxHandle, path: str) -> bytes:
        path = validate_abs_path(path, "path")
        guest = self._guest_client(handle)
        if handle.metadata.get("compose_mode"):
            compose_dir = str(handle.metadata["compose_dir"])
            primary = str(handle.metadata["primary_service"])
            res = await guest.call(
                "exec",
                {
                    "command": [
                        "docker",
                        "compose",
                        "-f",
                        f"{compose_dir}/docker-compose.yml",
                        "exec",
                        "-T",
                        primary,
                        "sh",
                        "-c",
                        'test -f "$1" && base64 "$1"',
                        "--",
                        path,
                    ],
                    "cwd": compose_dir,
                    "timeout_s": 60.0,
                },
                timeout_s=70.0,
            )
            if int(res["exit_code"]) != 0:
                raise FileNotFoundSandboxError(path)
            return base64.b64decode(res["stdout"].strip())

        res = await guest.call("read_file", {"path": path}, timeout_s=60.0)
        return base64.b64decode(res["data_b64"])

    async def write_file(self, handle: SandboxHandle, path: str, data: bytes) -> None:
        path = validate_abs_path(path, "path")
        guest = self._guest_client(handle)
        if handle.metadata.get("compose_mode"):
            compose_dir = str(handle.metadata["compose_dir"])
            primary = str(handle.metadata["primary_service"])
            parent_dir = posixpath.dirname(path) or "/"
            res = await guest.call(
                "exec",
                {
                    "command": [
                        "docker",
                        "compose",
                        "-f",
                        f"{compose_dir}/docker-compose.yml",
                        "exec",
                        "-T",
                        primary,
                        "sh",
                        "-c",
                        'mkdir -p "$1" && base64 -d > "$2"',
                        "--",
                        parent_dir,
                        path,
                    ],
                    "cwd": compose_dir,
                    "stdin": base64.b64encode(data).decode("ascii"),
                    "timeout_s": 60.0,
                },
                timeout_s=70.0,
            )
            if int(res["exit_code"]) != 0:
                raise SandboxError(
                    "file_write_failed",
                    f"In-VM compose write_file failed: {res.get('stderr', '')}",
                    500,
                )
            return

        await guest.call(
            "write_file",
            {"path": path, "data_b64": base64.b64encode(data).decode("ascii")},
            timeout_s=60.0,
        )

    async def upload_archive(
        self, handle: SandboxHandle, dest: str, tar_gz_bytes: bytes
    ) -> None:
        dest = validate_abs_path(dest, "dest")
        validate_tar_gz(tar_gz_bytes)
        guest = self._guest_client(handle)
        if handle.metadata.get("compose_mode"):
            compose_dir = str(handle.metadata["compose_dir"])
            primary = str(handle.metadata["primary_service"])
            res = await guest.call(
                "exec",
                {
                    "command": [
                        "docker",
                        "compose",
                        "-f",
                        f"{compose_dir}/docker-compose.yml",
                        "exec",
                        "-T",
                        primary,
                        "sh",
                        "-c",
                        'mkdir -p "$1" && base64 -d | tar -xzf - -C "$1"',
                        "--",
                        dest,
                    ],
                    "cwd": compose_dir,
                    "stdin": base64.b64encode(tar_gz_bytes).decode("ascii"),
                    "timeout_s": 120.0,
                },
                timeout_s=130.0,
            )
            if int(res["exit_code"]) != 0:
                raise SandboxError(
                    "archive_upload_failed",
                    f"In-VM compose archive upload failed: {res.get('stderr', '')}",
                    500,
                )
            return

        await guest.call(
            "tar_extract",
            {"dest": dest, "tar_gz_b64": base64.b64encode(tar_gz_bytes).decode("ascii")},
            timeout_s=120.0,
        )

    async def download_archive(self, handle: SandboxHandle, src: str) -> bytes:
        src = validate_abs_path(src, "src")
        guest = self._guest_client(handle)
        if handle.metadata.get("compose_mode"):
            compose_dir = str(handle.metadata["compose_dir"])
            primary = str(handle.metadata["primary_service"])
            res = await guest.call(
                "exec",
                {
                    "command": [
                        "docker",
                        "compose",
                        "-f",
                        f"{compose_dir}/docker-compose.yml",
                        "exec",
                        "-T",
                        primary,
                        "sh",
                        "-c",
                        'if [ -d "$1" ]; then tar -czf - -C "$1" . | base64; elif [ -f "$1" ]; then tar -czf - -C "$(dirname "$1")" "$(basename "$1")" | base64; else exit 2; fi',
                        "--",
                        src,
                    ],
                    "cwd": compose_dir,
                    "timeout_s": 120.0,
                },
                timeout_s=130.0,
            )
            if int(res["exit_code"]) == 2:
                raise FileNotFoundSandboxError(src)
            if int(res["exit_code"]) != 0:
                raise SandboxError(
                    "archive_download_failed",
                    f"In-VM compose archive download failed: {res.get('stderr', '')}",
                    500,
                )
            return base64.b64decode(res["stdout"].strip())

        res = await guest.call("tar_archive", {"src": src}, timeout_s=120.0)
        return base64.b64decode(res["tar_gz_b64"])

    async def snapshot(
        self, handle: SandboxHandle, snapshot_id: str, name: str | None = None
    ) -> SnapshotInfo:
        snap_dir = self._snapshots_dir / snapshot_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = snap_dir / "vmstate.snap"
        mem_file_path = snap_dir / "memory.snap"
        snap_rootfs = snap_dir / "rootfs.ext4"

        fc = FirecrackerAPIClient(Path(str(handle.metadata["api_socket"])))
        paused = False
        try:
            await fc.pause_vm()
            paused = True
            await fc.create_snapshot(
                snapshot_path=str(snapshot_path),
                mem_file_path=str(mem_file_path),
                snapshot_type="Full",
            )
            await self.rootfs_builder.clone_rootfs(
                Path(str(handle.metadata["rootfs_path"])),
                snap_rootfs,
            )
            meta = {
                "snapshot_id": snapshot_id,
                "name": name,
                "source_sandbox_id": handle.sandbox_id,
                "snapshot_path": str(snapshot_path),
                "mem_file_path": str(mem_file_path),
                "rootfs_path": str(snap_rootfs),
                "compose_mode": bool(handle.metadata.get("compose_mode", False)),
                "compose_dir": str(handle.metadata.get("compose_dir", "/opt/grad-compose")),
                "primary_service": handle.metadata.get("primary_service"),
            }
            (snap_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        finally:
            if paused:
                try:
                    await fc.resume_vm()
                except Exception:
                    logger.exception("Failed to resume Firecracker VM %s after snapshot", handle.sandbox_id)
            await fc.close()

        return SnapshotInfo(
            snapshot_id=snapshot_id,
            driver=self.name,
            name=name,
            metadata={"snapshot_dir": str(snap_dir)},
        )

    async def attach_proxy(
        self,
        handle: SandboxHandle,
        route: ProxyRoute,
        proxy_manager: ProxyManager,
    ) -> str:
        """Bind a host-side Unix socket proxy to Firecracker's vsock port 5253 and open a guest loopback tunnel."""
        vsock_uds = Path(str(handle.metadata["vsock_uds"]))
        proxy_port = DEFAULT_PROXY_VSOCK_PORT
        host_proxy_uds = Path(f"{vsock_uds}_{proxy_port}")
        await proxy_manager.start_uds_listener(host_proxy_uds, route)

        guest = self._guest_client(handle)
        params: dict[str, Any] = {"vsock_port": proxy_port}
        if handle.metadata.get("guest_proxy_host_uds"):
            params["host_uds_path"] = str(host_proxy_uds)
        res = await guest.call("start_proxy_tunnel", params, timeout_s=15.0)
        return str(res["url"])

    async def destroy(self, handle: SandboxHandle) -> None:
        vm = self._vms.pop(handle.sandbox_id, None)
        if vm is not None:
            await self._terminate_vm(vm)
        vm_dir = handle.metadata.get("vm_dir")
        if vm_dir:
            shutil.rmtree(str(vm_dir), ignore_errors=True)
        handle.status = "stopped"
