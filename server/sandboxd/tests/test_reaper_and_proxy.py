"""Tests for TTL lease reaper, clean shutdown, SSRF guard, and live HTTP proxy."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from grad_sandboxd.models import SSRFBlockedError, SandboxHandle, SandboxSpec
from grad_sandboxd.proxy import ProxyManager, SSRFPolicy
from grad_sandboxd.reaper import LeaseManager


async def test_reaper_expires_leases_and_cleans_up_on_shutdown() -> None:
    now = [datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)]
    destroyed: list[str] = []

    async def on_destroy(handle: SandboxHandle) -> None:
        destroyed.append(handle.sandbox_id)

    mgr = LeaseManager(
        max_sandboxes=4,
        reap_interval_s=0.05,
        destroy_callback=on_destroy,
        clock=lambda: now[0],
    )
    spec = SandboxSpec(image="alpine:3")

    await mgr.commit_lease(
        SandboxHandle(sandbox_id="sbx_short", driver="docker", spec=spec),
        ttl_s=10,
        consume_reservation=False,
    )
    await mgr.commit_lease(
        SandboxHandle(sandbox_id="sbx_long", driver="docker", spec=spec),
        ttl_s=300,
        consume_reservation=False,
    )

    assert mgr.active_count == 2
    assert await mgr.reap_expired_once() == []

    # Advance clock past short lease
    now[0] = now[0] + timedelta(seconds=15)
    reaped = await mgr.reap_expired_once()
    assert reaped == ["sbx_short"]
    assert destroyed == ["sbx_short"]
    assert mgr.active_count == 1

    # Heartbeat extends long lease
    await mgr.heartbeat("sbx_long", 600)
    now[0] = now[0] + timedelta(seconds=400)
    assert await mgr.reap_expired_once() == []

    # Clean shutdown destroys remaining sandboxes
    await mgr.close(destroy_all=True)
    assert destroyed == ["sbx_short", "sbx_long"]
    assert mgr.active_count == 0


async def test_reaper_background_loop() -> None:
    destroyed: list[str] = []
    done = asyncio.Event()

    async def on_destroy(handle: SandboxHandle) -> None:
        destroyed.append(handle.sandbox_id)
        done.set()

    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    mgr = LeaseManager(
        max_sandboxes=2,
        reap_interval_s=0.02,
        destroy_callback=on_destroy,
        clock=lambda: now[0],
    )
    await mgr.commit_lease(
        SandboxHandle(sandbox_id="sbx_bg", driver="docker", spec=SandboxSpec(image="alpine:3")),
        ttl_s=1,
        consume_reservation=False,
    )
    mgr.start()
    try:
        now[0] = now[0] + timedelta(seconds=5)
        await asyncio.wait_for(done.wait(), timeout=2.0)
        assert destroyed == ["sbx_bg"]
    finally:
        await mgr.close(destroy_all=True)


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.170.23/v1/credentials",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://0.0.0.0:8080/",
        "http://224.0.0.1/",
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/",
        "http://user:pass@example.com/",
    ],
)
def test_ssrf_always_blocks_metadata_and_bad_schemes(url: str) -> None:
    strict = SSRFPolicy(allow_private_targets=False, resolver=lambda _h: ["93.184.216.34"])
    relaxed = SSRFPolicy(allow_private_targets=True, resolver=lambda _h: ["93.184.216.34"])
    with pytest.raises(SSRFBlockedError):
        strict.validate_url(url)
    with pytest.raises(SSRFBlockedError):
        relaxed.validate_url(url)


def test_ssrf_blocks_private_by_default_and_honors_allowlists() -> None:
    strict = SSRFPolicy(allow_private_targets=False, resolver=lambda _h: ["10.0.1.5"])
    for url in [
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
        "http://10.0.0.5:8000",
        "http://172.16.0.10:8000",
        "http://192.168.1.5:8000",
        "http://100.64.0.5:8000",
        "http://internal.svc.local:8000",
    ]:
        with pytest.raises(SSRFBlockedError):
            strict.validate_url(url)

    # Public IP passes strict policy
    public_policy = SSRFPolicy(allow_private_targets=False, resolver=lambda _h: ["93.184.216.34"])
    assert public_policy.validate_url("https://api.example.com/v1") == "https://api.example.com/v1"

    # Explicit CIDR allowlist permits matching private IP only
    import ipaddress

    cidr_policy = SSRFPolicy(
        allow_private_targets=False,
        allow_cidrs=(ipaddress.ip_network("10.20.0.0/16"),),
    )
    assert cidr_policy.validate_url("http://10.20.1.5:8000") == "http://10.20.1.5:8000"
    with pytest.raises(SSRFBlockedError):
        cidr_policy.validate_url("http://10.30.1.5:8000")


async def test_proxy_manager_forwards_with_token_no_redirects_and_revokes() -> None:
    received: list[dict[str, str]] = []

    async def upstream_handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        raw = await reader.readuntil(b"\r\n\r\n")
        lines = raw.decode("latin-1").split("\r\n")
        req_line = lines[0]
        hdrs = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
        cl = int(hdrs.get("content-length", "0"))
        body = await reader.readexactly(cl) if cl else b""
        received.append({"req_line": req_line, "auth": hdrs.get("authorization", ""), "body": body.decode()})

        if "/redirect" in req_line:
            resp = (
                "HTTP/1.1 302 Found\r\n"
                "Location: http://169.254.169.254/latest/meta-data/\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
        else:
            payload = b'{"ok":true}'
            resp = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode() + payload
        writer.write(resp)
        await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(upstream_handler, "127.0.0.1", 0)
    up_port = upstream.sockets[0].getsockname()[1]

    mgr = ProxyManager(policy=SSRFPolicy(allow_private_targets=True), bind_host="127.0.0.1", bind_port=0)
    try:
        route = mgr.register_route(
            sandbox_id="sbx_1",
            target_url=f"http://127.0.0.1:{up_port}",
            token="injected-upstream-token",
        )
        sandbox_url = await mgr.tcp_sandbox_url(route)

        async with httpx.AsyncClient(follow_redirects=False) as client:
            # Valid request forwards path, body, and injects Bearer token
            r = await client.post(f"{sandbox_url}/v1/chat/completions", content=b'{"prompt":"hi"}')
            assert r.status_code == 200
            assert r.json() == {"ok": True}
            assert received[-1]["req_line"].startswith("POST /v1/chat/completions")
            assert received[-1]["auth"] == "Bearer injected-upstream-token"
            assert received[-1]["body"] == '{"prompt":"hi"}'

            # 302 redirect is NOT followed server-side (prevents SSRF redirect bypass)
            r_redir = await client.get(f"{sandbox_url}/redirect")
            assert r_redir.status_code == 302

            # Wrong secret token -> 401
            bad_url = sandbox_url.rsplit("/", 1)[0] + "/wrong-secret/v1/chat"
            r_bad = await client.get(bad_url)
            assert r_bad.status_code == 401

            # Revoke sandbox -> route stops working
            await mgr.revoke_sandbox("sbx_1")
            r_revoked = await client.get(f"{sandbox_url}/v1/chat/completions")
            assert r_revoked.status_code == 401
    finally:
        await mgr.close()
        upstream.close()
        await upstream.wait_closed()
