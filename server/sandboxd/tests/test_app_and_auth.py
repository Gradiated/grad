"""API v1 wire contract, auth, routing, archive safety, and capacity tests."""

from __future__ import annotations

import asyncio
import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from grad_sandboxd.app import DaemonConfig, create_app
from grad_sandboxd.drivers import AutoDriverRouter
from grad_sandboxd.models import SandboxError, SandboxSpec
from grad_sandboxd.proxy import ProxyManager, SSRFPolicy

from .conftest import FakeSandboxDriver, make_tar_gz


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def test_health_unauthenticated_and_v1_requires_bearer_token(tmp_path: Path) -> None:
    driver = FakeSandboxDriver("docker", root_dir=tmp_path)
    app = create_app(
        config=DaemonConfig(token="sandbox-unit-test-token", max_sandboxes=4),
        drivers=[driver],
    )
    async with _make_client(app) as client:
        # /health must remain unauthenticated for k8s probes
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"ok": True, "drivers": ["docker"], "active_sandboxes": 0}

        # /v1/* without Authorization fails with 401 canonical error
        r1 = await client.get("/v1/capabilities")
        assert r1.status_code == 401
        assert r1.json()["error"]["code"] == "unauthorized"

        # Wrong token fails
        r2 = await client.get(
            "/v1/capabilities",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert r2.status_code == 401
        assert r2.json()["error"]["code"] == "unauthorized"

        # Non-bearer scheme fails
        r3 = await client.get(
            "/v1/capabilities",
            headers={"Authorization": "Basic dXNlcjpwYXNz"},
        )
        assert r3.status_code == 401

        # Valid bearer token succeeds
        ok = await client.get(
            "/v1/capabilities",
            headers={"Authorization": "Bearer sandbox-unit-test-token"},
        )
        assert ok.status_code == 200
        assert ok.json() == {
            "drivers": ["docker"],
            "default_driver": "docker",
            "snapshots": True,
            "max_sandboxes": 4,
        }


async def test_full_v1_sandbox_lifecycle_contract(tmp_path: Path) -> None:
    driver = FakeSandboxDriver("docker", root_dir=tmp_path)
    proxies = ProxyManager(policy=SSRFPolicy(allow_private_targets=True))
    app = create_app(
        config=DaemonConfig(token="test-tok", max_sandboxes=8),
        drivers=[driver],
        proxy_manager=proxies,
    )
    headers = {"Authorization": "Bearer test-tok"}

    try:
        async with _make_client(app) as client:
            # Create sandbox
            create_resp = await client.post(
                "/v1/sandboxes",
                headers=headers,
                json={
                    "spec": {
                        "image": "python:3.13-slim",
                        "cpu": 2.0,
                        "memory_mb": 1024,
                        "network": "none",
                        "workdir": "/workspace",
                    },
                    "driver": "auto",
                    "ttl_s": 600,
                    "rollout_id": "rollout_123",
                },
            )
            assert create_resp.status_code == 201
            sbx = create_resp.json()
            sid = sbx["id"]
            assert sid.startswith("sbx_")
            assert sbx["driver"] == "docker"
            assert sbx["status"] == "running"
            assert sbx["created_at"].endswith("Z")
            assert sbx["expires_at"].endswith("Z")

            # List & Get
            list_resp = await client.get("/v1/sandboxes", headers=headers)
            assert list_resp.status_code == 200
            assert len(list_resp.json()["sandboxes"]) == 1

            get_resp = await client.get(f"/v1/sandboxes/{sid}", headers=headers)
            assert get_resp.status_code == 200
            assert get_resp.json()["id"] == sid

            # Heartbeat
            hb_resp = await client.post(
                f"/v1/sandboxes/{sid}/heartbeat",
                headers=headers,
                json={"ttl_s": 3600},
            )
            assert hb_resp.status_code == 200
            assert hb_resp.json()["id"] == sid
            assert hb_resp.json()["expires_at"] != sbx["expires_at"]

            # Exec (list argv & string command)
            ex1 = await client.post(
                f"/v1/sandboxes/{sid}/exec",
                headers=headers,
                json={"command": ["echo", "hello"], "cwd": "/workspace", "env": {"FOO": "bar"}},
            )
            assert ex1.status_code == 200
            body1 = ex1.json()
            assert body1["exit_code"] == 0
            assert body1["timed_out"] is False
            assert "['echo', 'hello']" in body1["stdout"]

            ex2 = await client.post(
                f"/v1/sandboxes/{sid}/exec",
                headers=headers,
                json={"command": "echo hi", "stdin": "input-data"},
            )
            assert ex2.status_code == 200
            assert "['sh', '-c', 'echo hi']" in ex2.json()["stdout"]
            assert "stdin=input-data" in ex2.json()["stdout"]

            # File write & read (binary round-trip)
            payload = b"\x00\x01hello binary\xff\n"
            put_f = await client.put(
                f"/v1/sandboxes/{sid}/files",
                headers=headers,
                params={"path": "/workspace/data.bin"},
                content=payload,
            )
            assert put_f.status_code == 204

            get_f = await client.get(
                f"/v1/sandboxes/{sid}/files",
                headers=headers,
                params={"path": "/workspace/data.bin"},
            )
            assert get_f.status_code == 200
            assert get_f.headers["content-type"] == "application/octet-stream"
            assert get_f.content == payload

            # Missing file -> 404
            missing_f = await client.get(
                f"/v1/sandboxes/{sid}/files",
                headers=headers,
                params={"path": "/workspace/does-not-exist"},
            )
            assert missing_f.status_code == 404
            assert missing_f.json()["error"]["code"] == "file_not_found"

            # Non-absolute path -> 400
            rel_f = await client.get(
                f"/v1/sandboxes/{sid}/files",
                headers=headers,
                params={"path": "relative/path.txt"},
            )
            assert rel_f.status_code == 400
            assert rel_f.json()["error"]["code"] == "invalid_path"

            # Archive upload & download
            archive_bytes = make_tar_gz({"a.txt": b"alpha", "sub/b.txt": b"beta"})
            up = await client.post(
                f"/v1/sandboxes/{sid}/archive/upload",
                headers=headers,
                params={"dest": "/workspace/proj"},
                content=archive_bytes,
            )
            assert up.status_code == 204

            dl = await client.get(
                f"/v1/sandboxes/{sid}/archive/download",
                headers=headers,
                params={"src": "/workspace/proj"},
            )
            assert dl.status_code == 200
            with tarfile.open(fileobj=io.BytesIO(dl.content), mode="r:gz") as tf:
                names = sorted(m.name for m in tf.getmembers() if m.isfile())
            assert names == ["a.txt", "sub/b.txt"]

            # Snapshot -> 201
            snap = await client.post(
                f"/v1/sandboxes/{sid}/snapshot",
                headers=headers,
                json={"name": "checkpoint-1"},
            )
            assert snap.status_code == 201
            snap_id = snap.json()["snapshot_id"]
            assert snap_id.startswith("snap_")
            assert snap.json()["driver"] == "docker"

            # Proxy creation
            prx = await client.post(
                f"/v1/sandboxes/{sid}/proxy",
                headers=headers,
                json={"target_url": "http://127.0.0.1:9999", "token": "snap-proxy-tok"},
            )
            assert prx.status_code == 200
            assert prx.json()["sandbox_url"].startswith("http://")

            # Metadata IP blocked even when allow_private_targets=True
            prx_ssrf = await client.post(
                f"/v1/sandboxes/{sid}/proxy",
                headers=headers,
                json={"target_url": "http://169.254.169.254/latest/meta-data/"},
            )
            assert prx_ssrf.status_code == 400
            assert prx_ssrf.json()["error"]["code"] == "ssrf_blocked"

            # Delete is idempotent
            del1 = await client.delete(f"/v1/sandboxes/{sid}", headers=headers)
            assert del1.status_code == 204
            del2 = await client.delete(f"/v1/sandboxes/{sid}", headers=headers)
            assert del2.status_code == 204

            # Subsequent get returns 404
            gone = await client.get(f"/v1/sandboxes/{sid}", headers=headers)
            assert gone.status_code == 404
            assert gone.json()["error"]["code"] == "sandbox_not_found"
    finally:
        await proxies.close()


@pytest.mark.parametrize(
    "bad_archive",
    [
        make_tar_gz({"../escape.txt": b"evil"}),
        make_tar_gz({"sub/../../escape.txt": b"evil"}),
        make_tar_gz({"/etc/passwd": b"evil"}),
        make_tar_gz({"link": ("symlink", "../../etc/passwd")}),
        make_tar_gz({"link": ("symlink", "/etc/passwd")}),
        make_tar_gz({"hlink": ("hardlink", "../outside")}),
        make_tar_gz({"dirlink": ("symlink", "sub"), "dirlink/payload.txt": b"via-symlink"}),
        b"not-a-valid-tar-gz",
    ],
)
async def test_archive_upload_rejects_traversal_and_symlink_escapes(
    tmp_path: Path, bad_archive: bytes
) -> None:
    driver = FakeSandboxDriver("docker", root_dir=tmp_path)
    app = create_app(config=DaemonConfig(token=None), drivers=[driver])
    async with _make_client(app) as client:
        c = await client.post("/v1/sandboxes", json={"spec": {"image": "alpine:3"}})
        sid = c.json()["id"]

        resp = await client.post(
            f"/v1/sandboxes/{sid}/archive/upload",
            params={"dest": "/workspace"},
            content=bad_archive,
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_archive"


async def test_capacity_limit_429_and_release_on_failure(tmp_path: Path) -> None:
    driver = FakeSandboxDriver("docker", root_dir=tmp_path)
    app = create_app(config=DaemonConfig(max_sandboxes=2), drivers=[driver])
    async with _make_client(app) as client:
        r1 = await client.post("/v1/sandboxes", json={"spec": {"image": "alpine:3"}})
        r2 = await client.post("/v1/sandboxes", json={"spec": {"image": "alpine:3"}})
        assert r1.status_code == 201
        assert r2.status_code == 201

        r3 = await client.post("/v1/sandboxes", json={"spec": {"image": "alpine:3"}})
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "capacity_exceeded"

        # Delete one frees capacity
        await client.delete(f"/v1/sandboxes/{r1.json()['id']}")
        # Simulate create failure -> reservation must be released
        driver.fail_create = SandboxError("boom", "create failed", 500)
        r4 = await client.post("/v1/sandboxes", json={"spec": {"image": "alpine:3"}})
        assert r4.status_code == 500
        driver.fail_create = None

        r5 = await client.post("/v1/sandboxes", json={"spec": {"image": "alpine:3"}})
        assert r5.status_code == 201


async def test_validation_error_format() -> None:
    driver = FakeSandboxDriver("docker")
    app = create_app(config=DaemonConfig(), drivers=[driver])
    async with _make_client(app) as client:
        # Spec with no image/compose/dockerfile/snapshot -> 422
        r = await client.post("/v1/sandboxes", json={"spec": {}})
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "validation_error"


async def test_auto_driver_router_selection() -> None:
    fc = FakeSandboxDriver("firecracker", available=True)
    k8s = FakeSandboxDriver("kubernetes", available=True)
    dkr = FakeSandboxDriver("docker", available=True)
    router = AutoDriverRouter([dkr, k8s, fc], default_driver="auto")

    # CPU spec selects firecracker first
    d1 = await router.select("auto", SandboxSpec(image="alpine:3", gpu=0))
    assert d1.name == "firecracker"

    # GPU spec skips firecracker -> kubernetes
    d2 = await router.select("auto", SandboxSpec(image="nvidia/cuda", gpu=1))
    assert d2.name == "kubernetes"

    # Snapshot owned by docker routes directly to docker
    dkr.snapshots["snap_abc"] = {}
    d3 = await router.select("auto", SandboxSpec(snapshot_id="snap_abc"))
    assert d3.name == "docker"

    # Explicit driver selection
    d4 = await router.select("docker", SandboxSpec(image="alpine:3"))
    assert d4.name == "docker"

    # Unavailable requested driver raises 422
    fc._available = False
    with pytest.raises(SandboxError) as exc_info:
        await router.select("firecracker", SandboxSpec(image="alpine:3"))
    assert exc_info.value.status_code == 422


def test_sandbox_spec_network_normalization_dockerfile_path_and_float_timeout() -> None:
    assert SandboxSpec(image="alpine:3", network="none").network == "none"
    assert SandboxSpec(image="alpine:3", network="egress_allowlist").network == "egress_allowlist"
    assert SandboxSpec(image="alpine:3", network="full").network == "full"
    assert SandboxSpec(image="alpine:3", network="allowlist").network == "egress_allowlist"
    assert SandboxSpec(image="alpine:3", network="bridge").network == "full"

    spec = SandboxSpec(
        image="alpine:3",
        dockerfile_path="docker/Dockerfile.custom",
        timeout_s=120.5,
    )
    assert spec.dockerfile_path == "docker/Dockerfile.custom"
    assert spec.timeout_s == 120.5

    for bad_path in ("", "   ", "/etc/passwd", "../Dockerfile", "sub/../../Dockerfile", "a\x00b"):
        with pytest.raises(ValidationError):
            SandboxSpec(image="alpine:3", dockerfile_path=bad_path)

    with pytest.raises(ValidationError):
        SandboxSpec(image="alpine:3", network="host")  # type: ignore[arg-type]


async def test_router_probes_concurrently_and_caches_availability() -> None:
    class _SlowProbeDriver(FakeSandboxDriver):
        def __init__(self, name: str, delay_s: float) -> None:
            super().__init__(name, available=True)
            self.delay_s = delay_s
            self.probe_calls = 0

        async def is_available(self) -> bool:
            self.probe_calls += 1
            await asyncio.sleep(self.delay_s)
            return self._available

    d1 = _SlowProbeDriver("firecracker", 0.12)
    d2 = _SlowProbeDriver("kubernetes", 0.12)
    d3 = _SlowProbeDriver("docker", 0.12)
    router = AutoDriverRouter([d1, d2, d3], availability_cache_ttl_s=30.0)

    t0 = time.monotonic()
    avail1 = await router.available_drivers()
    elapsed_cold = time.monotonic() - t0
    assert [d.name for d in avail1] == ["firecracker", "kubernetes", "docker"]
    # Concurrent probing takes ~0.12s, well under sequential 0.36s
    assert elapsed_cold < 0.28
    assert (d1.probe_calls, d2.probe_calls, d3.probe_calls) == (1, 1, 1)

    # Cached call does not re-probe and returns immediately
    t1 = time.monotonic()
    avail2 = await router.available_drivers()
    elapsed_cached = time.monotonic() - t1
    assert [d.name for d in avail2] == ["firecracker", "kubernetes", "docker"]
    assert elapsed_cached < 0.05
    assert (d1.probe_calls, d2.probe_calls, d3.probe_calls) == (1, 1, 1)

    # Explicit refresh=True re-probes and picks up updated driver availability
    d2._available = False
    avail3 = await router.available_drivers(refresh=True)
    assert [d.name for d in avail3] == ["firecracker", "docker"]
    assert (d1.probe_calls, d2.probe_calls, d3.probe_calls) == (2, 2, 2)


def test_daemon_config_env_vars_and_driver_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GRAD_SANDBOX_LISTEN",
        "GRAD_SANDBOX_HOST",
        "GRAD_SANDBOX_PORT",
        "GRAD_SANDBOX_DRIVERS",
        "GRAD_SANDBOX_DRIVER",
        "GRAD_SANDBOX_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    # GRAD_SANDBOX_LISTEN sets host & port, GRAD_SANDBOX_DRIVERS filters registered drivers
    monkeypatch.setenv("GRAD_SANDBOX_LISTEN", "127.0.0.1:18790")
    monkeypatch.setenv("GRAD_SANDBOX_DRIVERS", "firecracker, docker")
    monkeypatch.setenv("GRAD_SANDBOX_DRIVER", "docker")
    cfg = DaemonConfig.from_env()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 18790
    assert cfg.enabled_drivers == ("firecracker", "docker")
    assert cfg.default_driver == "docker"

    app = create_app(config=cfg)
    assert list(app.state.router._drivers.keys()) == ["firecracker", "docker"]

    # Explicit GRAD_SANDBOX_HOST / GRAD_SANDBOX_PORT override GRAD_SANDBOX_LISTEN
    monkeypatch.setenv("GRAD_SANDBOX_HOST", "0.0.0.0")
    monkeypatch.setenv("GRAD_SANDBOX_PORT", "9999")
    cfg2 = DaemonConfig.from_env()
    assert cfg2.host == "0.0.0.0"
    assert cfg2.port == 9999

    # IPv6 bracketed listen address
    monkeypatch.delenv("GRAD_SANDBOX_HOST", raising=False)
    monkeypatch.delenv("GRAD_SANDBOX_PORT", raising=False)
    monkeypatch.setenv("GRAD_SANDBOX_LISTEN", "[::1]:8795")
    cfg3 = DaemonConfig.from_env()
    assert cfg3.host == "::1"
    assert cfg3.port == 8795

    # Unknown driver in GRAD_SANDBOX_DRIVERS fails fast
    with pytest.raises(ValueError, match="Unknown driver"):
        create_app(config=DaemonConfig(enabled_drivers=("docker", "bogus")))


def test_python_m_grad_sandboxd_entrypoint_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "grad_sandboxd", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "grad-sandboxd" in proc.stdout


async def test_multi_tenant_workspace_lease_scoping(tmp_path: Path) -> None:
    driver = FakeSandboxDriver("docker", root_dir=tmp_path)
    proxies = ProxyManager(policy=SSRFPolicy(allow_private_targets=True))
    app = create_app(
        config=DaemonConfig(token="mt-tok", max_sandboxes=8),
        drivers=[driver],
        proxy_manager=proxies,
    )
    ws_a = {"Authorization": "Bearer mt-tok", "X-Grad-Workspace": "ws_alpha"}
    ws_b = {"Authorization": "Bearer mt-tok", "X-Grad-Workspace": "ws_beta"}
    unscoped = {"Authorization": "Bearer mt-tok"}

    try:
        async with _make_client(app) as client:
            ra = await client.post("/v1/sandboxes", headers=ws_a, json={"spec": {"image": "alpine:3"}})
            rb = await client.post("/v1/sandboxes", headers=ws_b, json={"spec": {"image": "alpine:3"}})
            ru = await client.post("/v1/sandboxes", headers=unscoped, json={"spec": {"image": "alpine:3"}})
            assert ra.status_code == 201
            assert rb.status_code == 201
            assert ru.status_code == 201
            sid_a = ra.json()["id"]
            sid_b = rb.json()["id"]
            sid_u = ru.json()["id"]

            # List filters strictly to caller's owner_id
            list_a = await client.get("/v1/sandboxes", headers=ws_a)
            assert [s["id"] for s in list_a.json()["sandboxes"]] == [sid_a]
            list_b = await client.get("/v1/sandboxes", headers=ws_b)
            assert [s["id"] for s in list_b.json()["sandboxes"]] == [sid_b]
            list_u = await client.get("/v1/sandboxes", headers=unscoped)
            assert [s["id"] for s in list_u.json()["sandboxes"]] == [sid_u]

            # Cross-tenant & unscoped access to ws_a's sandbox returns 404 on every endpoint
            for bad_headers in (ws_b, unscoped):
                assert (await client.get(f"/v1/sandboxes/{sid_a}", headers=bad_headers)).status_code == 404
                assert (
                    await client.post(f"/v1/sandboxes/{sid_a}/heartbeat", headers=bad_headers, json={"ttl_s": 60})
                ).status_code == 404
                assert (
                    await client.post(f"/v1/sandboxes/{sid_a}/exec", headers=bad_headers, json={"command": "id"})
                ).status_code == 404
                assert (
                    await client.get(f"/v1/sandboxes/{sid_a}/files", headers=bad_headers, params={"path": "/a"})
                ).status_code == 404
                assert (
                    await client.put(
                        f"/v1/sandboxes/{sid_a}/files",
                        headers=bad_headers,
                        params={"path": "/a"},
                        content=b"x",
                    )
                ).status_code == 404
                assert (
                    await client.post(
                        f"/v1/sandboxes/{sid_a}/archive/upload",
                        headers=bad_headers,
                        params={"dest": "/workspace"},
                        content=make_tar_gz({"a.txt": b"a"}),
                    )
                ).status_code == 404
                assert (
                    await client.get(
                        f"/v1/sandboxes/{sid_a}/archive/download",
                        headers=bad_headers,
                        params={"src": "/workspace"},
                    )
                ).status_code == 404
                assert (
                    await client.post(f"/v1/sandboxes/{sid_a}/snapshot", headers=bad_headers, json={})
                ).status_code == 404
                assert (
                    await client.post(
                        f"/v1/sandboxes/{sid_a}/proxy",
                        headers=bad_headers,
                        json={"target_url": "http://127.0.0.1:9999"},
                    )
                ).status_code == 404
                # DELETE from another workspace returns 404 and does NOT destroy ws_a's sandbox
                assert (await client.delete(f"/v1/sandboxes/{sid_a}", headers=bad_headers)).status_code == 404

            # ws_a still owns and can use & delete its sandbox
            assert (await client.get(f"/v1/sandboxes/{sid_a}", headers=ws_a)).status_code == 200
            assert (await client.delete(f"/v1/sandboxes/{sid_a}", headers=ws_a)).status_code == 204
            assert (await client.delete(f"/v1/sandboxes/{sid_b}", headers=ws_b)).status_code == 204
            assert (await client.delete(f"/v1/sandboxes/{sid_u}", headers=unscoped)).status_code == 204
    finally:
        await proxies.close()


async def test_create_sandbox_disconnect_cancels_and_cleans_up_without_leak(tmp_path: Path) -> None:
    from grad_sandboxd.models import SandboxHandle

    started = asyncio.Event()
    cancelled = asyncio.Event()
    destroyed: list[str] = []

    class SlowDriver(FakeSandboxDriver):
        async def create(self, sandbox_id: str, spec):  # type: ignore[override]
            started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return SandboxHandle(sandbox_id=sandbox_id, driver=self.name, spec=spec)

        async def destroy(self, handle: SandboxHandle) -> None:
            destroyed.append(handle.sandbox_id)

    driver = SlowDriver("docker", root_dir=tmp_path)
    app = create_app(
        config=DaemonConfig(token="tok", max_sandboxes=1),
        drivers=[driver],
    )

    body = b'{"spec":{"image":"alpine:3.20"}}'
    sent_body = False
    disconnect_event = asyncio.Event()
    responses: list[dict] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        responses.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/sandboxes",
        "raw_path": b"/v1/sandboxes",
        "query_string": b"",
        "headers": [
            (b"authorization", b"Bearer tok"),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    req_task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    disconnect_event.set()
    await asyncio.wait_for(req_task, timeout=3.0)

    assert cancelled.is_set()
    assert app.state.leases.active_count == 0
    # Reservation slot was released (max_sandboxes=1 can now accept a new request)
    assert app.state.leases._reserved == 0
    assert any(m.get("type") == "http.response.start" and m.get("status") == 499 for m in responses)
