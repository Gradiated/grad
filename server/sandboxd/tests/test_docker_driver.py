"""Unit and live integration tests for DockerSandboxDriver (single container & Compose)."""

from __future__ import annotations

import base64
import io
import os
import subprocess
import tarfile
from pathlib import Path

import httpx
import pytest

from grad_sandboxd.app import DaemonConfig, create_app
from grad_sandboxd.archive import single_file_tar
from grad_sandboxd.drivers.docker import (
    CommandResult,
    DockerSandboxDriver,
    validate_compose_yaml,
)
from grad_sandboxd.models import (
    ExecRequest,
    FileNotFoundSandboxError,
    SandboxError,
    SandboxSpec,
)

from .conftest import make_tar_gz


def _docker_available() -> bool:
    try:
        res = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


async def test_docker_driver_single_container_commands(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if cmd[:2] == ["docker", "info"]:
            return CommandResult(0, b"27.0.0\n", b"")
        if cmd[:2] == ["docker", "run"]:
            return CommandResult(0, b"cid_abc123\n", b"")
        if cmd[:2] == ["docker", "exec"]:
            return CommandResult(0, b"ok-out\n", b"", duration_s=0.02)
        if cmd[:2] == ["docker", "cp"] and "-L" in cmd:
            src_arg = cmd[3]
            if "missing" in src_arg:
                return CommandResult(1, b"", b"Could not find the file")
            return CommandResult(0, single_file_tar("hello.txt", b"hello-docker"), b"")
        if cmd[:2] == ["docker", "cp"] and cmd[2] == "-":
            return CommandResult(0, b"", b"")
        if cmd[:2] == ["docker", "commit"]:
            return CommandResult(0, b"sha256:snap\n", b"")
        return CommandResult(0, b"", b"")

    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)
    assert await driver.is_available() is True

    spec = SandboxSpec(
        image="alpine:3.20",
        cpu=1.5,
        memory_mb=512,
        gpu=1,
        network="none",
        env={"A": "1"},
        workdir="/work",
        labels={"team": "rl"},
    )
    handle = await driver.create("sbx_test1", spec)
    assert handle.metadata["container_id"] == "cid_abc123"

    run_cmd = calls[1]
    assert "--network" in run_cmd and run_cmd[run_cmd.index("--network") + 1] == "none"
    assert "--cpus" in run_cmd and run_cmd[run_cmd.index("--cpus") + 1] == "1.5"
    assert "--memory" in run_cmd and run_cmd[run_cmd.index("--memory") + 1] == "512m"
    assert "--gpus" in run_cmd and run_cmd[run_cmd.index("--gpus") + 1] == "count=1"
    assert "no-new-privileges:true" in run_cmd

    ex = await driver.exec(handle, ExecRequest(command=["echo", "hi"], env={"B": "2"}))
    assert ex.exit_code == 0
    assert ex.stdout == "ok-out\n"

    data = await driver.read_file(handle, "/work/hello.txt")
    assert data == b"hello-docker"

    with pytest.raises(FileNotFoundSandboxError):
        await driver.read_file(handle, "/work/missing.txt")

    await driver.write_file(handle, "/work/out.bin", b"\x00\xff")
    await driver.upload_archive(handle, "/work/dir", make_tar_gz({"x.txt": b"x"}))

    snap = await driver.snapshot(handle, "snap_001", name="warm")
    assert snap.snapshot_id == "snap_001"
    assert driver.owns_snapshot("snap_001") is True

    # Restore from snapshot uses committed image
    handle2 = await driver.create("sbx_test2", SandboxSpec(snapshot_id="snap_001"))
    assert handle2.metadata["image"] == "grad-sbx-snap-snap_001:latest"

    await driver.destroy(handle)
    assert any(c[:3] == ["docker", "rm", "-f"] for c in calls)


async def test_docker_driver_compose_stack_commands(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if "ps" in cmd and "-q" in cmd:
            return CommandResult(0, b"cid_primary_999\n", b"")
        if "exec" in cmd:
            return CommandResult(0, b"compose-exec-ok\n", b"")
        return CommandResult(0, b"", b"")

    compose_yaml = """
services:
  db:
    image: postgres:17-alpine
  web:
    image: alpine:3.20
    command: ["sleep", "3600"]
"""
    files_b64 = base64.b64encode(make_tar_gz({"init.sql": b"SELECT 1;"})).decode("ascii")

    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)
    spec = SandboxSpec(
        compose_yaml=compose_yaml,
        compose_files_tar_b64=files_b64,
        primary_service="web",
        network="none",
    )
    handle = await driver.create("sbx_comp1", spec)
    assert handle.metadata["mode"] == "compose"
    assert handle.metadata["primary_service"] == "web"
    assert handle.metadata["container_id"] == "cid_primary_999"

    project_dir = Path(handle.metadata["project_dir"])
    assert (project_dir / "init.sql").read_text() == "SELECT 1;"
    # network=none injects an internal: true override file
    override = project_dir / "docker-compose.grad-override.yml"
    assert override.is_file()
    assert "internal: true" in override.read_text()

    ex = await driver.exec(handle, ExecRequest(command="id"))
    assert ex.exit_code == 0
    assert ex.stdout == "compose-exec-ok\n"
    exec_call = [c for c in calls if "exec" in c][0]
    assert "web" in exec_call and "-T" in exec_call

    await driver.destroy(handle)
    assert any("down" in c and "-v" in c for c in calls)
    assert not project_dir.exists()


async def test_docker_driver_custom_dockerfile_path_and_network_modes(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return CommandResult(1, b"", b"No such image")
        if cmd[:2] == ["docker", "run"]:
            return CommandResult(0, b"cid_df_1\n", b"")
        return CommandResult(0, b"", b"")

    tar_b64 = base64.b64encode(
        make_tar_gz({"Dockerfile.custom": b"FROM alpine:3.20\n"})
    ).decode("ascii")
    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)

    spec = SandboxSpec(
        dockerfile_tar_b64=tar_b64,
        dockerfile_path="Dockerfile.custom",
        network="full",
    )
    handle = await driver.create("sbx_df1", spec)
    assert handle.metadata["container_id"] == "cid_df_1"
    assert str(handle.metadata["image"]).startswith("grad-sandbox-cache:")

    assert calls[0][:3] == ["docker", "image", "inspect"]
    build_cmd = calls[1]
    assert build_cmd[:2] == ["docker", "build"]
    assert "-f" in build_cmd
    assert build_cmd[build_cmd.index("-f") + 1].endswith("Dockerfile.custom")

    run_cmd = calls[2]
    assert run_cmd[run_cmd.index("--network") + 1] == "bridge"
    assert "--add-host" in run_cmd
    assert run_cmd[run_cmd.index("--add-host") + 1] == "host.docker.internal:host-gateway"

    # egress_allowlist must fail closed with 422 unsupported_network_mode
    spec_allow = SandboxSpec(
        image="alpine:3.20",
        network="egress_allowlist",
        egress_allowlist=["10.0.0.0/8"],
    )
    with pytest.raises(SandboxError) as exc_info:
        await driver.create("sbx_df2", spec_allow)
    assert exc_info.value.code == "unsupported_network_mode"
    assert exc_info.value.status_code == 422

    # Compose also fails closed on egress_allowlist
    spec_compose_allow = SandboxSpec(
        compose_yaml="services:\n  app:\n    image: alpine:3.20\n",
        network="egress_allowlist",
    )
    with pytest.raises(SandboxError) as comp_exc:
        await driver.create("sbx_df3", spec_compose_allow)
    assert comp_exc.value.code == "unsupported_network_mode"
    assert comp_exc.value.status_code == 422


@pytest.mark.parametrize(
    ("compose_yaml", "expected_field"),
    [
        ("services:\n  app:\n    image: alpine:3.20\n    privileged: true\n", "privileged"),
        ("services:\n  app:\n    image: alpine:3.20\n    network_mode: host\n", "network_mode"),
        ("services:\n  app:\n    image: alpine:3.20\n    network_mode: container:other\n", "network_mode"),
        ("services:\n  app:\n    image: alpine:3.20\n    pid: host\n", "pid"),
        ("services:\n  app:\n    image: alpine:3.20\n    ipc: host\n", "ipc"),
        ("services:\n  app:\n    image: alpine:3.20\n    uts: host\n", "uts"),
        ("services:\n  app:\n    image: alpine:3.20\n    userns_mode: host\n", "userns_mode"),
        ("services:\n  app:\n    image: alpine:3.20\n    cap_add: [SYS_ADMIN]\n", "cap_add"),
        ("services:\n  app:\n    image: alpine:3.20\n    devices: ['/dev/kvm:/dev/kvm']\n", "devices"),
        ("services:\n  app:\n    image: alpine:3.20\n    device_cgroup_rules: ['c 1:3 rmw']\n", "device_cgroup_rules"),
        ("services:\n  app:\n    image: alpine:3.20\n    security_opt: ['seccomp:unconfined']\n", "security_opt"),
        ("services:\n  app:\n    image: alpine:3.20\n    cgroup_parent: /custom.slice\n", "cgroup_parent"),
        ("services:\n  app:\n    image: alpine:3.20\n    sysctls:\n      net.ipv4.ip_forward: 1\n", "sysctls"),
        ("services:\n  app:\n    image: alpine:3.20\n    ports:\n      - '8080:80'\n", "ports"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - '/var/run/docker.sock:/var/run/docker.sock'\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - '~/.ssh:/root/.ssh'\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - '../outside:/mnt'\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - './sub/../../etc:/mnt'\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - type: bind\n        source: /etc\n        target: /mnt\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - type: bind\n        source: ../escape\n        target: /mnt\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - type: bind\n        source: ~/secrets\n        target: /mnt\n", "volumes"),
        ("services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - '${HOST_DIR}:/mnt'\n", "volumes"),
        (
            "services:\n  app:\n    image: alpine:3.20\n    volumes:\n      - sneaky:/mnt\n"
            "volumes:\n  sneaky:\n    driver_opts:\n      type: none\n      o: bind\n      device: /etc\n",
            "volumes",
        ),
    ],
)
async def test_docker_compose_sanitizer_rejects_unsafe_directives(
    tmp_path: Path, compose_yaml: str, expected_field: str
) -> None:
    async def fail_runner(*_args, **_kwargs) -> CommandResult:
        raise AssertionError("docker compose should never be invoked for unsafe specs")

    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fail_runner)
    with pytest.raises(SandboxError) as exc_info:
        await driver.create("sbx_unsafe", SandboxSpec(compose_yaml=compose_yaml))
    assert exc_info.value.code == "unsafe_compose_spec"
    assert exc_info.value.status_code == 422
    assert expected_field in exc_info.value.message


def test_docker_compose_sanitizer_allows_safe_volumes_and_rejects_symlink_escape(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "init.sql").write_text("SELECT 1;", encoding="utf-8")
    (project_dir / "data").mkdir()

    safe_yaml = """
services:
  db:
    image: postgres:17-alpine
    privileged: false
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./init.sql:/docker-entrypoint-initdb.d/init.sql:ro
      - /cache
      - type: volume
        source: pgdata
        target: /var/lib/extra
      - type: bind
        source: ./data
        target: /data
      - type: tmpfs
        target: /tmp
volumes:
  pgdata: {}
"""
    assert validate_compose_yaml(safe_yaml, project_dir=project_dir, allow_ports=False) == ["db"]

    outside = tmp_path / "outside_secret"
    outside.write_text("secret", encoding="utf-8")
    (project_dir / "escape_link").symlink_to(outside)
    symlink_yaml = """
services:
  app:
    image: alpine:3.20
    volumes:
      - ./escape_link:/mnt/secret
"""
    with pytest.raises(SandboxError) as exc_info:
        validate_compose_yaml(symlink_yaml, project_dir=project_dir, allow_ports=False)
    assert exc_info.value.code == "unsafe_compose_spec"
    assert exc_info.value.status_code == 422
    assert "volumes" in exc_info.value.message


async def test_docker_driver_content_addressed_build_cache_and_concurrency(tmp_path: Path) -> None:
    import asyncio
    import hashlib

    built_images: set[str] = set()
    build_count = 0
    rmi_calls: list[list[str]] = []
    build_started = asyncio.Event()
    allow_build_finish = asyncio.Event()

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        nonlocal build_count
        if cmd[:3] == ["docker", "image", "inspect"]:
            tag = cmd[3]
            return CommandResult(0, b"[]", b"") if tag in built_images else CommandResult(1, b"", b"missing")
        if cmd[:2] == ["docker", "build"]:
            build_count += 1
            tag = cmd[cmd.index("-t") + 1]
            build_started.set()
            await allow_build_finish.wait()
            built_images.add(tag)
            return CommandResult(0, b"", b"")
        if cmd[:2] == ["docker", "run"]:
            name = cmd[cmd.index("--name") + 1]
            return CommandResult(0, f"cid_{name}\n".encode(), b"")
        if cmd[:2] == ["docker", "rmi"]:
            rmi_calls.append(cmd)
            return CommandResult(0, b"", b"")
        return CommandResult(0, b"", b"")

    raw_tar = make_tar_gz({"Dockerfile": b"FROM alpine:3.20\n"})
    expected_tag = f"grad-sandbox-cache:{hashlib.sha256(raw_tar).hexdigest()[:16]}"
    tar_b64 = base64.b64encode(raw_tar).decode("ascii")

    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)
    spec = SandboxSpec(dockerfile_tar_b64=tar_b64)

    # Two concurrent creates with identical Dockerfile context serialize and build ONCE
    t1 = asyncio.create_task(driver.create("sbx_c1", spec))
    await asyncio.wait_for(build_started.wait(), timeout=2.0)
    t2 = asyncio.create_task(driver.create("sbx_c2", spec))
    await asyncio.sleep(0.02)
    allow_build_finish.set()

    h1, h2 = await asyncio.gather(t1, t2)
    assert build_count == 1
    assert h1.metadata["image"] == expected_tag
    assert h2.metadata["image"] == expected_tag

    # Destroying a container does NOT remove the shared cached image
    await driver.destroy(h1)
    assert rmi_calls == []

    # Subsequent rollout hits cache immediately
    h3 = await driver.create("sbx_c3", spec)
    assert build_count == 1
    assert h3.metadata["image"] == expected_tag


async def test_docker_driver_reap_orphans_cleans_containers_and_networks(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if cmd[:2] == ["docker", "info"]:
            return CommandResult(0, b"27.0.0\n", b"")
        if cmd[:2] == ["docker", "ps"]:
            stdout = (
                "cid_orphan1\tgrad-sandbox-sbx_old1\tgrad-sandboxd\tsbx_old1\n"
                "cid_active\tgrad-sandbox-sbx_live\tgrad-sandboxd\tsbx_live\n"
                "cid_unrelated\tnginx-prod\t\t\n"
                "cid_legacy\tgrad-sbx-sbx_old2\t\tsbx_old2\n"
            ).encode()
            return CommandResult(0, stdout, b"")
        if cmd[:3] == ["docker", "network", "ls"]:
            stdout = (
                "net_orphan\tgrad-sandbox-net1\n"
                "net_compose\tgrad_sbx_old3_default\n"
                "net_bridge\tbridge\n"
            ).encode()
            return CommandResult(0, stdout, b"")
        return CommandResult(0, b"", b"")

    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)
    reaped = await driver.reap_orphans(active_ids={"sbx_live"})
    assert reaped == ["cid_orphan1", "cid_legacy", "net_orphan", "net_compose"]
    assert ["docker", "rm", "-f", "cid_orphan1"] in calls
    assert ["docker", "rm", "-f", "cid_legacy"] in calls
    assert ["docker", "rm", "-f", "cid_active"] not in calls
    assert ["docker", "rm", "-f", "cid_unrelated"] not in calls
    assert ["docker", "network", "rm", "net_orphan"] in calls
    assert ["docker", "network", "rm", "net_compose"] in calls
    assert ["docker", "network", "rm", "net_bridge"] not in calls


async def test_docker_driver_non_root_mkdir_and_shm_size(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            return CommandResult(0, b"cid_nonroot\n", b"")
        if cmd[:2] == ["docker", "exec"] and "mkdir" in cmd and "/fail-dir" in cmd:
            return CommandResult(1, b"", b"permission denied")
        return CommandResult(0, b"", b"")

    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)
    spec = SandboxSpec(image="node:22-slim", shm_size_mb=512, network="none")
    handle = await driver.create("sbx_nr", spec)

    run_cmd = calls[0]
    assert "--shm-size" in run_cmd
    assert run_cmd[run_cmd.index("--shm-size") + 1] == "512m"

    await driver.upload_archive(handle, "/tests", make_tar_gz({"test.sh": b"#!/bin/sh\n"}))
    mkdir_calls = [c for c in calls if c[:2] == ["docker", "exec"] and "mkdir" in c]
    assert any("-u" in c and "0" in c and "/tests" in c for c in mkdir_calls)
    chmod_calls = [c for c in calls if c[:2] == ["docker", "exec"] and "chmod" in c]
    assert any("-u" in c and "0" in c and "a+rX" in c and "/tests" in c for c in chmod_calls)

    with pytest.raises(SandboxError) as exc_info:
        await driver.upload_archive(handle, "/fail-dir", make_tar_gz({"a.txt": b"x"}))
    assert exc_info.value.code == "archive_upload_failed"
    assert "permission denied" in exc_info.value.message

    with pytest.raises(SandboxError) as write_exc:
        await driver.write_file(handle, "/fail-dir/out.txt", b"hello")
    assert write_exc.value.code == "file_write_failed"
    assert "permission denied" in write_exc.value.message


async def test_docker_driver_compose_primary_preference_limits_and_workdir(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        calls.append(cmd)
        if "ps" in cmd and "-q" in cmd:
            return CommandResult(0, b"cid_app_1\n", b"")
        return CommandResult(0, b"", b"")

    compose_yaml = """
services:
  db:
    image: postgres:17-alpine
  app:
    image: python:3.12-slim
networks:
  backend: {}
"""
    driver = DockerSandboxDriver(work_dir=tmp_path, runner=fake_runner)
    spec = SandboxSpec(
        compose_yaml=compose_yaml,
        cpu=2.5,
        memory_mb=1024,
        shm_size_mb=256,
        network="none",
        workdir="/app/work",
    )
    handle = await driver.create("sbx_pref", spec)
    assert handle.metadata["primary_service"] == "app"

    override_text = (Path(handle.metadata["project_dir"]) / "docker-compose.grad-override.yml").read_text()
    assert "cpus: 2.5" in override_text
    assert "mem_limit: 1024m" in override_text
    assert "pids_limit: 512" in override_text
    assert "shm_size: 256m" in override_text
    assert "backend:" in override_text
    assert "internal: true" in override_text

    mkdir_calls = [c for c in calls if "mkdir" in c and "/app/work" in c]
    assert len(mkdir_calls) == 1
    assert "-u" in mkdir_calls[0] and "0" in mkdir_calls[0]
    await driver.destroy(handle)


async def test_docker_driver_attach_proxy_network_none_uses_exec_bridge_and_cleans_up(
    tmp_path: Path,
) -> None:
    from grad_sandboxd.proxy import ProxyManager, SSRFPolicy

    closed = False

    class _FakeBridge:
        container_port = 43210

        async def close(self) -> None:
            nonlocal closed
            closed = True

    async def fake_bridge_factory(**kwargs):
        assert kwargs["container_id"] == "cid_none_1"
        assert kwargs["target_host"] == "127.0.0.1"
        assert isinstance(kwargs["target_port"], int)
        return _FakeBridge()

    async def fake_runner(cmd, stdin_bytes, timeout_s, cwd):
        if cmd[:2] == ["docker", "run"]:
            return CommandResult(0, b"cid_none_1\n", b"")
        return CommandResult(0, b"", b"")

    driver = DockerSandboxDriver(
        work_dir=tmp_path,
        runner=fake_runner,
        exec_bridge_factory=fake_bridge_factory,
    )
    pm = ProxyManager(policy=SSRFPolicy(allow_private_targets=True))
    try:
        handle = await driver.create("sbx_prx", SandboxSpec(image="node:22-slim", network="none"))
        route = pm.register_route(handle.sandbox_id, "http://127.0.0.1:9999")
        url = await driver.attach_proxy(handle, route, pm)
        assert url == f"http://127.0.0.1:43210/p/{route.route_secret}"
        await driver.destroy(handle)
        assert closed is True
    finally:
        await pm.close()


@pytest.mark.docker_live
@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
async def test_docker_live_single_container_and_snapshot_e2e(tmp_path: Path) -> None:
    """Real end-to-end test against the local Docker daemon through the FastAPI v1 API."""
    image = os.environ.get("GRAD_TEST_DOCKER_IMAGE", "alpine:3.20")
    driver = DockerSandboxDriver(work_dir=tmp_path)
    app = create_app(
        config=DaemonConfig(token="live-docker-tok", max_sandboxes=4),
        drivers=[driver],
    )
    headers = {"Authorization": "Bearer live-docker-tok"}
    created_ids: list[str] = []

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
        timeout=120.0,
    ) as client:
        try:
            r = await client.post(
                "/v1/sandboxes",
                headers=headers,
                json={
                    "spec": {
                        "image": image,
                        "cpu": 1.0,
                        "memory_mb": 256,
                        "network": "none",
                        "env": {"GRAD_TEST_VAR": "hello-live"},
                        "workdir": "/workspace",
                    },
                    "driver": "docker",
                    "ttl_s": 120,
                },
            )
            assert r.status_code == 201, r.text
            sid = r.json()["id"]
            created_ids.append(sid)

            # Exec verifies env and workdir
            ex = await client.post(
                f"/v1/sandboxes/{sid}/exec",
                headers=headers,
                json={"command": "pwd && echo $GRAD_TEST_VAR"},
            )
            assert ex.status_code == 200
            assert ex.json()["exit_code"] == 0
            assert "/workspace" in ex.json()["stdout"]
            assert "hello-live" in ex.json()["stdout"]

            # Verify network="none" isolates from external network (only loopback lo present)
            net_ex = await client.post(
                f"/v1/sandboxes/{sid}/exec",
                headers=headers,
                json={"command": "ls /sys/class/net"},
            )
            assert net_ex.json()["stdout"].strip() == "lo"

            # Binary file round-trip
            raw_bytes = b"\x00\x01\x02grad-sandboxd-live\xff"
            w = await client.put(
                f"/v1/sandboxes/{sid}/files",
                headers=headers,
                params={"path": "/workspace/nested/test.bin"},
                content=raw_bytes,
            )
            assert w.status_code == 204
            rd = await client.get(
                f"/v1/sandboxes/{sid}/files",
                headers=headers,
                params={"path": "/workspace/nested/test.bin"},
            )
            assert rd.status_code == 200
            assert rd.content == raw_bytes

            # Archive upload + download round-trip
            tar_bytes = make_tar_gz({"one.txt": b"111", "dir/two.txt": b"222"})
            up = await client.post(
                f"/v1/sandboxes/{sid}/archive/upload",
                headers=headers,
                params={"dest": "/workspace/bundle"},
                content=tar_bytes,
            )
            assert up.status_code == 204

            dl = await client.get(
                f"/v1/sandboxes/{sid}/archive/download",
                headers=headers,
                params={"src": "/workspace/bundle"},
            )
            assert dl.status_code == 200
            with tarfile.open(fileobj=io.BytesIO(dl.content), mode="r:gz") as tf:
                extracted = {
                    m.name: tf.extractfile(m).read()
                    for m in tf.getmembers()
                    if m.isfile()
                }
            assert extracted == {"one.txt": b"111", "dir/two.txt": b"222"}

            # Snapshot and restore into a second sandbox
            snap = await client.post(
                f"/v1/sandboxes/{sid}/snapshot",
                headers=headers,
                json={"name": "live-snap"},
            )
            assert snap.status_code == 201
            snap_id = snap.json()["snapshot_id"]

            r2 = await client.post(
                "/v1/sandboxes",
                headers=headers,
                json={"spec": {"snapshot_id": snap_id, "network": "none"}, "driver": "docker"},
            )
            assert r2.status_code == 201, r2.text
            sid2 = r2.json()["id"]
            created_ids.append(sid2)

            rd2 = await client.get(
                f"/v1/sandboxes/{sid2}/files",
                headers=headers,
                params={"path": "/workspace/nested/test.bin"},
            )
            assert rd2.status_code == 200
            assert rd2.content == raw_bytes
        finally:
            for sid in created_ids:
                await client.delete(f"/v1/sandboxes/{sid}", headers=headers)
            for snap_meta in driver._snapshots.values():
                subprocess.run(
                    ["docker", "rmi", "-f", snap_meta["image"]],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )


@pytest.mark.docker_live
@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
async def test_docker_live_compose_multi_service_e2e(tmp_path: Path) -> None:
    """Real multi-service Docker Compose sandbox with inter-service comms on internal network."""
    image = os.environ.get("GRAD_TEST_DOCKER_IMAGE", "alpine:3.20")
    compose_yaml = f"""
services:
  backend:
    image: {image}
    command: ["sh", "-c", "while true; do printf 'HTTP/1.1 200 OK\\r\\nContent-Length: 4\\r\\n\\r\\npong' | nc -l -p 8080; done"]
  app:
    image: {image}
    command: ["sh", "-c", "mkdir -p /workspace && sleep 3600"]
"""
    driver = DockerSandboxDriver(work_dir=tmp_path)
    app = create_app(config=DaemonConfig(max_sandboxes=4), drivers=[driver])
    sid: str | None = None

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
        timeout=120.0,
    ) as client:
        try:
            r = await client.post(
                "/v1/sandboxes",
                json={
                    "spec": {
                        "compose_yaml": compose_yaml,
                        "primary_service": "app",
                        "network": "none",
                        "workdir": "/workspace",
                    },
                    "driver": "docker",
                    "ttl_s": 120,
                },
            )
            assert r.status_code == 201, r.text
            sid = r.json()["id"]

            # Primary service 'app' can reach sibling 'backend' over internal Compose DNS
            ex = await client.post(
                f"/v1/sandboxes/{sid}/exec",
                json={"command": "wget -q -O - http://backend:8080/", "timeout_s": 15},
            )
            assert ex.status_code == 200
            assert ex.json()["exit_code"] == 0
            assert ex.json()["stdout"].strip() == "pong"
        finally:
            if sid:
                await client.delete(f"/v1/sandboxes/{sid}")
