"""Tests for AWS Firecracker microVM driver, mock Firecracker UDS API, guest agent, and RootfsBuilder."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest

from grad_sandboxd.app import DaemonConfig, create_app
from grad_sandboxd.drivers.docker import CommandResult
from grad_sandboxd.drivers.firecracker import (
    FirecrackerConfig,
    FirecrackerSandboxDriver,
    GuestAgentClient,
    LaunchedVM,
    build_jailer_argv,
)
from grad_sandboxd.drivers.rootfs_builder import RootfsBuilder
from grad_sandboxd.models import (
    ExecRequest,
    FileNotFoundSandboxError,
    SandboxError,
    SandboxSpec,
)
from grad_sandboxd.proxy import ProxyManager, SSRFPolicy
from guest_agent.agent import GuestAgentServer

from .conftest import make_tar_gz


@pytest.fixture
def short_tmp() -> Iterator[Path]:
    """Short /tmp directory so AF_UNIX socket paths stay well below Linux's 108-byte sun_path limit."""
    d = Path(tempfile.mkdtemp(dir="/tmp", prefix="gfc-"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


class MockFirecrackerAPIServer:
    """Real Unix-domain-socket HTTP server emulating Firecracker's REST API."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self.vm_state = "NotStarted"
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        self._server = await asyncio.start_unix_server(self._handle, path=str(self.socket_path))

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self.socket_path.unlink(missing_ok=True)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                try:
                    header_raw = await reader.readuntil(b"\r\n\r\n")
                except asyncio.IncompleteReadError:
                    break
                lines = header_raw.decode("latin-1").split("\r\n")
                method, path = lines[0].split(" ")[:2]
                headers: dict[str, str] = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                cl = int(headers.get("content-length", "0"))
                body = await reader.readexactly(cl) if cl else b""
                payload = json.loads(body.decode("utf-8")) if body else {}
                self.requests.append((method, path, payload))

                if method == "PUT" and path == "/actions" and payload.get("action_type") == "InstanceStart":
                    self.vm_state = "Running"
                elif method == "PATCH" and path == "/vm":
                    self.vm_state = str(payload.get("state", self.vm_state))
                elif method == "PUT" and path == "/snapshot/create":
                    Path(payload["snapshot_path"]).write_bytes(b"FC-VMSTATE-SNAPSHOT")
                    Path(payload["mem_file_path"]).write_bytes(b"FC-MEM-SNAPSHOT")
                elif method == "PUT" and path == "/snapshot/load":
                    assert Path(payload["snapshot_path"]).is_file()
                    assert Path(payload["mem_backend"]["backend_path"]).is_file()
                    self.vm_state = "Running" if payload.get("resume_vm") else "Paused"

                resp = (
                    "HTTP/1.1 204 No Content\r\n"
                    "Content-Length: 0\r\n"
                    "Connection: keep-alive\r\n\r\n"
                ).encode("latin-1")
                writer.write(resp)
                await writer.drain()
        finally:
            writer.close()


async def test_guest_agent_protocol_exec_files_tar_and_proxy_tunnel(short_tmp: Path) -> None:
    """Tests the real zero-dependency guest_agent over Unix socket with Firecracker CONNECT handshake."""
    tmp_path = short_tmp
    vsock_uds = tmp_path / "vsock.sock"
    agent = GuestAgentServer(
        unix_socket=str(vsock_uds),
        vsock_port=5252,
        expect_firecracker_connect=True,
    )
    agent.start_background()

    # Local upstream HTTP server to prove loopback -> UDS -> ProxyManager -> upstream works!
    upstream_hits: list[dict[str, str]] = []

    async def upstream_handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        raw = await reader.readuntil(b"\r\n\r\n")
        lines = raw.decode("latin-1").split("\r\n")
        hdrs = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
        upstream_hits.append({"line": lines[0], "auth": hdrs.get("authorization", "")})
        body = b'{"model":"grad-test","ok":true}'
        writer.write(
            (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            + body
        )
        await writer.drain()
        writer.close()

    upstream_srv = await asyncio.start_server(upstream_handler, "127.0.0.1", 0)
    up_port = upstream_srv.sockets[0].getsockname()[1]
    proxy_mgr = ProxyManager(policy=SSRFPolicy(allow_private_targets=True))

    try:
        client = GuestAgentClient(vsock_uds, vsock_port=5252, use_firecracker_connect=True)
        await client.wait_ready(timeout_s=5.0)

        # exec with env, cwd, stdin
        res = await client.call(
            "exec",
            {
                "command": "cat && echo $MY_KEY",
                "cwd": str(tmp_path),
                "env": {"MY_KEY": "from-vsock"},
                "stdin": "hello-",
                "timeout_s": 5.0,
            },
        )
        assert res["exit_code"] == 0
        assert res["timed_out"] is False
        assert "hello-from-vsock" in res["stdout"]

        # exec timeout kills subprocess cleanly
        res_to = await client.call(
            "exec",
            {"command": ["sleep", "10"], "timeout_s": 0.15},
            timeout_s=5.0,
        )
        assert res_to["timed_out"] is True
        assert res_to["exit_code"] == 124

        # write_file / read_file
        target_file = tmp_path / "dir" / "hello.bin"
        await client.call(
            "write_file",
            {
                "path": str(target_file),
                "data_b64": base64.b64encode(b"\x00abc\xff").decode("ascii"),
            },
        )
        rd = await client.call("read_file", {"path": str(target_file)})
        assert base64.b64decode(rd["data_b64"]) == b"\x00abc\xff"

        # missing file -> FileNotFoundSandboxError
        with pytest.raises(FileNotFoundSandboxError):
            await client.call("read_file", {"path": str(tmp_path / "does-not-exist")})

        # tar_extract + tar_archive
        extract_dir = tmp_path / "extracted"
        good_tar = make_tar_gz({"one.txt": b"1", "sub/two.txt": b"2"})
        ext_res = await client.call(
            "tar_extract",
            {"dest": str(extract_dir), "tar_gz_b64": base64.b64encode(good_tar).decode("ascii")},
        )
        assert ext_res["files"] == 2
        assert (extract_dir / "sub" / "two.txt").read_bytes() == b"2"

        # tar_extract rejects path traversal and escaping symlinks inside the guest too!
        evil_tar = make_tar_gz({"../escape.txt": b"bad"})
        with pytest.raises(SandboxError) as err1:
            await client.call(
                "tar_extract",
                {"dest": str(extract_dir), "tar_gz_b64": base64.b64encode(evil_tar).decode("ascii")},
            )
        assert err1.value.status_code == 400

        evil_sym = make_tar_gz({"s": ("symlink", "/etc/passwd")})
        with pytest.raises(SandboxError) as err2:
            await client.call(
                "tar_extract",
                {"dest": str(extract_dir), "tar_gz_b64": base64.b64encode(evil_sym).decode("ascii")},
            )
        assert err2.value.status_code == 400

        arc = await client.call("tar_archive", {"src": str(extract_dir)})
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(arc["tar_gz_b64"])), mode="r:gz") as tf:
            names = sorted(m.name for m in tf.getmembers() if m.isfile())
        assert names == ["one.txt", "sub/two.txt"]

        # End-to-end proxy tunnel: guest 127.0.0.1:<port> -> UDS -> ProxyManager -> upstream HTTP
        route = proxy_mgr.register_route("sbx_fc", f"http://127.0.0.1:{up_port}", token="vsock-tok")
        host_uds = tmp_path / "vsock.sock_5253"
        await proxy_mgr.start_uds_listener(host_uds, route)
        tunnel = await client.call(
            "start_proxy_tunnel",
            {"vsock_port": 5253, "host_uds_path": str(host_uds)},
        )
        tunnel_url = tunnel["url"]
        assert tunnel_url.startswith("http://127.0.0.1:")

        async with httpx.AsyncClient() as http:
            r = await http.get(f"{tunnel_url}/v1/models")
            assert r.status_code == 200
            assert r.json() == {"model": "grad-test", "ok": True}
        assert upstream_hits[-1]["line"].startswith("GET /v1/models")
        assert upstream_hits[-1]["auth"] == "Bearer vsock-tok"
    finally:
        agent.stop()
        await proxy_mgr.close()
        upstream_srv.close()
        await upstream_srv.wait_closed()


async def test_firecracker_driver_full_lifecycle_snapshot_fork_and_proxy(short_tmp: Path) -> None:
    """Full FirecrackerSandboxDriver lifecycle through FastAPI using real Unix sockets."""
    tmp_path = short_tmp
    cache_dir = tmp_path / "cache"
    runtime_dir = tmp_path / "runtime"
    kernel = tmp_path / "vmlinux"
    kernel.write_bytes(b"fake-vmlinux")

    # Pre-seed a cached base rootfs image for python:3.13-slim
    base_rootfs = tmp_path / "base.ext4"
    base_rootfs.write_bytes(b"EXT4-BASE-IMAGE")

    class StubRootfsBuilder(RootfsBuilder):
        async def ensure_rootfs(self, image: str, *, disk_mb: int = 2048) -> Path:
            return base_rootfs

    fc_servers: dict[str, MockFirecrackerAPIServer] = {}
    guest_agents: dict[str, GuestAgentServer] = {}

    async def mock_launcher(
        sandbox_id: str, vm_dir: Path, api_socket: Path, vsock_uds: Path
    ) -> LaunchedVM:
        fc_srv = MockFirecrackerAPIServer(api_socket)
        await fc_srv.start()
        fc_servers[sandbox_id] = fc_srv

        guest_srv = GuestAgentServer(
            unix_socket=str(vsock_uds),
            vsock_port=5252,
            expect_firecracker_connect=True,
        )
        guest_srv.start_background()
        guest_agents[sandbox_id] = guest_srv

        async def _teardown() -> None:
            guest_srv.stop()
            await fc_srv.stop()

        return LaunchedVM(
            api_socket=api_socket,
            vsock_uds=vsock_uds,
            terminate_callback=_teardown,
            guest_proxy_host_uds=True,
        )

    cfg = FirecrackerConfig(
        kernel_path=kernel,
        cache_dir=cache_dir,
        runtime_dir=runtime_dir,
        boot_timeout_s=5.0,
    )
    driver = FirecrackerSandboxDriver(
        config=cfg,
        rootfs_builder=StubRootfsBuilder(cache_dir=cache_dir),
        launcher=mock_launcher,
    )
    proxies = ProxyManager(policy=SSRFPolicy(allow_private_targets=True))
    app = create_app(
        config=DaemonConfig(default_driver="firecracker", max_sandboxes=8),
        drivers=[driver],
        proxy_manager=proxies,
    )

    # Local upstream for testing guest loopback proxy tunnel
    async def up_handler(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        await r.readuntil(b"\r\n\r\n")
        body = b'{"status":"proxied"}'
        w.write(
            f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )
        await w.drain()
        w.close()

    up_srv = await asyncio.start_server(up_handler, "127.0.0.1", 0)
    up_port = up_srv.sockets[0].getsockname()[1]

    workdir = str(tmp_path / "guest_workspace")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Create Firecracker microVM sandbox
            c = await client.post(
                "/v1/sandboxes",
                json={
                    "spec": {
                        "image": "python:3.13-slim",
                        "cpu": 2.0,
                        "memory_mb": 1024,
                        "network": "none",
                        "workdir": workdir,
                    },
                    "driver": "firecracker",
                },
            )
            assert c.status_code == 201, c.text
            sid = c.json()["id"]
            assert c.json()["driver"] == "firecracker"

            # Verify exact Firecracker REST API call sequence
            api_calls = [(m, p) for m, p, _ in fc_servers[sid].requests]
            assert api_calls == [
                ("PUT", "/boot-source"),
                ("PUT", "/drives/rootfs"),
                ("PUT", "/machine-config"),
                ("PUT", "/vsock"),
                ("PUT", "/actions"),
            ]
            machine_cfg = fc_servers[sid].requests[2][2]
            assert machine_cfg == {"vcpu_count": 2, "mem_size_mib": 1024, "smt": False}
            assert fc_servers[sid].vm_state == "Running"

            # 2. Exec + Files + Archive
            ex = await client.post(
                f"/v1/sandboxes/{sid}/exec",
                json={"command": ["echo", "inside-firecracker"]},
            )
            assert ex.status_code == 200
            assert ex.json()["stdout"].strip() == "inside-firecracker"

            test_file = f"{workdir}/notes.txt"
            put_r = await client.put(
                f"/v1/sandboxes/{sid}/files",
                params={"path": test_file},
                content=b"microvm-content",
            )
            assert put_r.status_code == 204
            get_r = await client.get(
                f"/v1/sandboxes/{sid}/files",
                params={"path": test_file},
            )
            assert get_r.content == b"microvm-content"

            # 3. Proxy over vsock tunnel
            prx = await client.post(
                f"/v1/sandboxes/{sid}/proxy",
                json={"target_url": f"http://127.0.0.1:{up_port}", "token": "fc-secret"},
            )
            assert prx.status_code == 200
            sandbox_url = prx.json()["sandbox_url"]
            assert sandbox_url.startswith("http://127.0.0.1:")
            async with httpx.AsyncClient() as direct:
                prx_resp = await direct.get(f"{sandbox_url}/v1/test")
                assert prx_resp.status_code == 200
                assert prx_resp.json() == {"status": "proxied"}

            # 4. Snapshot (Pause -> /snapshot/create -> CoW rootfs -> Resume)
            snap = await client.post(f"/v1/sandboxes/{sid}/snapshot", json={"name": "warm-vm"})
            assert snap.status_code == 201
            snap_id = snap.json()["snapshot_id"]
            assert driver.owns_snapshot(snap_id) is True

            snap_calls = [(m, p, body) for m, p, body in fc_servers[sid].requests[5:]]
            assert snap_calls[0] == ("PATCH", "/vm", {"state": "Paused"})
            assert snap_calls[1][0:2] == ("PUT", "/snapshot/create")
            assert snap_calls[2] == ("PATCH", "/vm", {"state": "Resumed"})
            assert fc_servers[sid].vm_state == "Resumed"

            # 5. Fast fork restore from snapshot_id (/snapshot/load with resume_vm=True)
            fork = await client.post(
                "/v1/sandboxes",
                json={"spec": {"snapshot_id": snap_id, "workdir": workdir}, "driver": "auto"},
            )
            assert fork.status_code == 201, fork.text
            fork_id = fork.json()["id"]
            assert fork.json()["driver"] == "firecracker"
            fork_calls = [(m, p, b) for m, p, b in fc_servers[fork_id].requests]
            assert len(fork_calls) == 1
            assert fork_calls[0][0:2] == ("PUT", "/snapshot/load")
            assert fork_calls[0][2]["resume_vm"] is True

            # 6. Destroy cleans up both VMs
            assert (await client.delete(f"/v1/sandboxes/{sid}")).status_code == 204
            assert (await client.delete(f"/v1/sandboxes/{fork_id}")).status_code == 204
            assert not (runtime_dir / sid).exists()
            assert not (runtime_dir / fork_id).exists()
    finally:
        await proxies.close()
        up_srv.close()
        await up_srv.wait_closed()


async def test_firecracker_vm_wrapped_compose_mode(short_tmp: Path) -> None:
    """Verify VM-wrapped Compose mode boots compose rootfs, uploads files, runs docker compose up & exec."""
    tmp_path = short_tmp
    compose_rootfs = tmp_path / "compose-rootfs.ext4"
    compose_rootfs.write_bytes(b"EXT4-COMPOSE-ROOTFS")
    kernel = tmp_path / "vmlinux"
    kernel.write_bytes(b"fake-vmlinux")

    recorded_rpc: list[tuple[str, dict[str, Any]]] = []

    class RecordingGuestServer(GuestAgentServer):
        def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
            recorded_rpc.append((method, params))
            if method == "ping":
                return {"ok": True, "pid": 1, "uptime_s": 0.1}
            if method == "write_file":
                return {"ok": True, "bytes": len(params.get("data_b64", ""))}
            if method == "tar_extract":
                return {"ok": True, "files": 1}
            if method == "exec":
                return {
                    "exit_code": 0,
                    "stdout": "compose-vm-ok\n",
                    "stderr": "",
                    "duration_s": 0.05,
                    "timed_out": False,
                }
            return super()._dispatch(method, params)

    fc_servers: dict[str, MockFirecrackerAPIServer] = {}

    async def mock_launcher(
        sandbox_id: str, vm_dir: Path, api_socket: Path, vsock_uds: Path
    ) -> LaunchedVM:
        fc_srv = MockFirecrackerAPIServer(api_socket)
        await fc_srv.start()
        fc_servers[sandbox_id] = fc_srv
        guest_srv = RecordingGuestServer(
            unix_socket=str(vsock_uds), vsock_port=5252, expect_firecracker_connect=True
        )
        guest_srv.start_background()

        async def _teardown() -> None:
            guest_srv.stop()
            await fc_srv.stop()

        return LaunchedVM(api_socket=api_socket, vsock_uds=vsock_uds, terminate_callback=_teardown)

    cfg = FirecrackerConfig(
        kernel_path=kernel,
        compose_rootfs_path=compose_rootfs,
        cache_dir=tmp_path / "cache",
        runtime_dir=tmp_path / "runtime",
        boot_timeout_s=5.0,
    )
    driver = FirecrackerSandboxDriver(config=cfg, launcher=mock_launcher)
    compose_yaml = """
services:
  postgres:
    image: postgres:17-alpine
  clickhouse:
    image: clickhouse/clickhouse-server:24
  posthog:
    image: posthog/posthog:latest
"""
    files_b64 = base64.b64encode(make_tar_gz({"seed.sql": b"SELECT 1;"})).decode("ascii")
    spec = SandboxSpec(
        compose_yaml=compose_yaml,
        compose_files_tar_b64=files_b64,
        primary_service="posthog",
        cpu=8.0,
        memory_mb=16384,
    )

    handle = await driver.create("sbx_posthog", spec)
    try:
        assert handle.metadata["compose_mode"] is True
        assert handle.metadata["primary_service"] == "posthog"

        # Check machine config scaled to 8 vCPU / 16384 MiB
        machine_cfg = fc_servers["sbx_posthog"].requests[2][2]
        assert machine_cfg == {"vcpu_count": 8, "mem_size_mib": 16384, "smt": False}

        # Check bootstrap RPCs: tar_extract, write_file(docker-compose.yml), exec(docker compose up)
        methods = [m for m, _ in recorded_rpc]
        assert "tar_extract" in methods
        assert "write_file" in methods
        compose_write = [p for m, p in recorded_rpc if m == "write_file"][0]
        assert compose_write["path"] == "/opt/grad-compose/docker-compose.yml"
        up_exec = [p for m, p in recorded_rpc if m == "exec"][0]
        assert up_exec["command"][:2] == ["docker", "compose"]
        assert "up" in up_exec["command"] and "--wait" in up_exec["command"]

        # Subsequent exec targets primary_service 'posthog'
        ex = await driver.exec(handle, ExecRequest(command=["pytest", "-q"]))
        assert ex.exit_code == 0
        assert ex.stdout == "compose-vm-ok\n"
        last_exec = [p for m, p in recorded_rpc if m == "exec"][-1]
        assert "exec" in last_exec["command"]
        assert "posthog" in last_exec["command"]
        assert last_exec["command"][-2:] == ["pytest", "-q"]

        # Warm Compose VM snapshot preserves compose_mode & primary_service across forks!
        snap = await driver.snapshot(handle, "snap_posthog_warm")
        fork = await driver.create("sbx_posthog_fork", SandboxSpec(snapshot_id=snap.snapshot_id))
        assert fork.metadata["compose_mode"] is True
        assert fork.metadata["primary_service"] == "posthog"
        await driver.destroy(fork)
    finally:
        await driver.destroy(handle)


async def test_rootfs_builder_caches_and_injects_guest_agent(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return CommandResult(0, b"sha256:deadbeef\n", b"")
        if cmd[:2] == ["docker", "create"]:
            return CommandResult(0, b"cid_export\n", b"")
        if cmd[0] == "mkfs.ext4":
            staging = Path(cmd[cmd.index("-d") + 1])
            assert (staging / "sbin" / "grad-guest-agent").is_file()
            assert (staging / "sbin" / "grad-init").is_file()
            return CommandResult(0, b"", b"")
        if cmd[0] == "cp":
            Path(cmd[-1]).write_bytes(Path(cmd[-2]).read_bytes())
            return CommandResult(0, b"", b"")
        return CommandResult(0, b"", b"")

    builder = RootfsBuilder(cache_dir=tmp_path / "cache", runner=fake_runner)
    img1 = await builder.ensure_rootfs("python:3.13-slim", disk_mb=512)
    assert img1.is_file()
    call_count_after_build = len(calls)

    # Second call hits cache without running docker export / mkfs.ext4 again
    img2 = await builder.ensure_rootfs("python:3.13-slim", disk_mb=512)
    assert img2 == img1
    assert len(calls) == call_count_after_build + 1  # only image inspect

    cloned = await builder.clone_rootfs(img1, tmp_path / "vm1" / "rootfs.ext4")
    assert cloned.is_file()
    assert any(c[:3] == ["cp", "--reflink=auto", "--sparse=always"] for c in calls)


def test_jailer_argv_and_rootfs_build_script_dry_run(tmp_path: Path) -> None:
    cfg = FirecrackerConfig(
        firecracker_bin="/usr/bin/firecracker",
        jailer_bin="/usr/bin/jailer",
        jailer_uid=10001,
        jailer_gid=10001,
        jailer_chroot_base=Path("/srv/jailer"),
    )
    argv = build_jailer_argv(cfg, "sbx_j1", Path("/run/fc.sock"))
    assert argv[0] == "/usr/bin/jailer"
    assert "--uid" in argv and "10001" in argv
    assert "--chroot-base-dir" in argv
    assert "--cgroup-version" in argv

    script = Path(__file__).resolve().parent.parent / "scripts" / "build-compose-vm-rootfs.sh"
    res = subprocess.run(
        ["bash", "-n", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    dry = subprocess.run(
        ["bash", str(script), "--output-dir", str(tmp_path), "--arch", "x86_64", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "Validated inputs" in dry.stdout
