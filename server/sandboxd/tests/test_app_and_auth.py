"""API v1 wire contract, auth, routing, archive safety, and capacity tests."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import httpx
import pytest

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
