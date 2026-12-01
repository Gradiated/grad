"""Per-sandbox authenticated HTTP reverse-proxy and SSRF guard.

Allows network="none" sandboxes to reach ONLY explicitly registered target URLs
(e.g. a SnapshotProxy or inference server) via either:
- A host TCP listener scoped by unguessable per-route tokens (Docker / Kubernetes), or
- A per-sandbox Unix domain socket listener paired with Firecracker AF_VSOCK tunneling.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import os
import posixpath
import secrets
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx

from .models import SSRFBlockedError

logger = logging.getLogger(__name__)

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Always blocked regardless of allowlists (cloud metadata, link-local, multicast, unspecified).
ALWAYS_BLOCKED_NETWORKS: tuple[IPNetwork, ...] = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("ff00::/8"),
)

ALWAYS_BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "metadata.azure.internal",
    }
)

PRIVATE_NETWORKS: tuple[IPNetwork, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def _default_resolve_host(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


@dataclass(frozen=True)
class ValidatedTarget:
    """SSRF-validated upstream target pinned to a single resolved IP address."""

    url: str
    scheme: str
    hostname: str
    port: int | None
    pinned_ip: str
    base_path: str

    @property
    def host_header(self) -> str:
        host = f"[{self.hostname}]" if ":" in self.hostname else self.hostname
        if self.port is not None:
            return f"{host}:{self.port}"
        return host

    def build_pinned_url(self, path_and_query: str) -> str:
        ip_host = f"[{self.pinned_ip}]" if ":" in self.pinned_ip else self.pinned_ip
        netloc = f"{ip_host}:{self.port}" if self.port is not None else ip_host
        return f"{self.scheme}://{netloc}{path_and_query}"


def _resolve_forward_path(base_path: str, forward_path: str) -> str:
    """Normalize ``forward_path`` under ``base_path``, rejecting traversal escaping ``base_path``."""
    if "\x00" in forward_path or "\\" in forward_path:
        raise ValueError("Proxy request path contains disallowed characters")
    if (
        forward_path.startswith("http://")
        or forward_path.startswith("https://")
        or forward_path.startswith("//")
    ):
        raise ValueError("Absolute proxy URIs not allowed")

    raw_path, has_query, raw_query = forward_path.partition("?")
    clean_base = base_path.rstrip("/")
    if clean_base and not clean_base.startswith("/"):
        clean_base = "/" + clean_base

    if not raw_path:
        joined = clean_base or "/"
        return f"{joined}?{raw_query}" if has_query else joined

    trailing_slash = raw_path.endswith("/")
    resolved_segments: list[str] = []
    for raw_seg in raw_path.split("/"):
        decoded_once = unquote(raw_seg)
        decoded_twice = unquote(decoded_once)
        if "\x00" in decoded_once or "\\" in decoded_once or "\\" in decoded_twice:
            raise ValueError("Proxy request path contains disallowed characters")
        if raw_seg in ("", ".") or decoded_once == ".":
            continue
        if raw_seg == ".." or decoded_once == ".." or decoded_twice == "..":
            if not resolved_segments:
                raise ValueError("Path traversal escapes proxy target base path")
            resolved_segments.pop()
            continue
        if "/" in decoded_once or "/" in decoded_twice:
            # Guard against encoded slash + dot-dot smuggling such as %2e%2e%2f
            sub_parts = decoded_twice.split("/")
            if any(part == ".." for part in sub_parts):
                raise ValueError("Path traversal escapes proxy target base path")
        resolved_segments.append(raw_seg)

    if resolved_segments:
        rel_joined = "/".join(resolved_segments)
        joined = f"{clean_base}/{rel_joined}" if clean_base else f"/{rel_joined}"
        if trailing_slash:
            joined += "/"
    else:
        if clean_base:
            joined = f"{clean_base}/" if trailing_slash else clean_base
        else:
            joined = "/"

    # Final containment check on normalized POSIX path
    norm_base = posixpath.normpath(clean_base or "/")
    norm_joined = posixpath.normpath(unquote(joined))
    if norm_base != "/" and norm_joined != norm_base and not norm_joined.startswith(norm_base + "/"):
        raise ValueError("Path traversal escapes proxy target base path")

    return f"{joined}?{raw_query}" if has_query else joined


@dataclass(frozen=True)
class SSRFPolicy:
    """Configurable SSRF policy for proxy target URLs."""

    allow_private_targets: bool = False
    allow_cidrs: tuple[IPNetwork, ...] = ()
    allow_hosts: frozenset[str] = frozenset()
    resolver: Callable[[str], list[str]] = _default_resolve_host

    @classmethod
    def from_env(cls) -> SSRFPolicy:
        allow_private = os.environ.get("GRAD_SANDBOX_PROXY_ALLOW_PRIVATE", "").lower() in (
            "1",
            "true",
            "yes",
        )
        raw_cidrs = os.environ.get("GRAD_SANDBOX_PROXY_ALLOW_CIDRS", "")
        cidrs: list[IPNetwork] = []
        for entry in raw_cidrs.split(","):
            entry = entry.strip()
            if entry:
                cidrs.append(ipaddress.ip_network(entry, strict=False))
        raw_hosts = os.environ.get("GRAD_SANDBOX_PROXY_ALLOW_HOSTS", "")
        hosts = frozenset(h.strip().lower().rstrip(".") for h in raw_hosts.split(",") if h.strip())
        return cls(
            allow_private_targets=allow_private,
            allow_cidrs=tuple(cidrs),
            allow_hosts=hosts,
        )

    def _unwrap_ip(self, raw: str) -> IPAddress:
        addr = ipaddress.ip_address(raw.split("%", 1)[0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped
        return addr

    def validate_url(self, target_url: str) -> ValidatedTarget:
        parsed = urlsplit(target_url)
        if parsed.scheme not in ("http", "https"):
            raise SSRFBlockedError(f"Unsupported proxy target scheme: {parsed.scheme!r}")
        if not parsed.hostname:
            raise SSRFBlockedError("Proxy target URL must include a hostname")
        if parsed.username or parsed.password:
            raise SSRFBlockedError("Proxy target URL must not embed credentials")

        hostname = parsed.hostname.lower().rstrip(".")
        if hostname in ALWAYS_BLOCKED_HOSTS:
            raise SSRFBlockedError(f"Proxy target host {hostname!r} is blocked (metadata endpoint)")

        # Check IP literal or resolve via DNS
        resolved_ips: list[IPAddress] = []
        try:
            resolved_ips.append(self._unwrap_ip(hostname))
        except ValueError:
            try:
                raw_ips = self.resolver(hostname)
            except OSError as exc:
                raise SSRFBlockedError(
                    f"Could not resolve proxy target host {hostname!r}: {exc}"
                ) from exc
            if not raw_ips:
                raise SSRFBlockedError(f"No IP addresses resolved for proxy target {hostname!r}")
            for raw in raw_ips:
                resolved_ips.append(self._unwrap_ip(raw))

        host_explicitly_allowed = hostname in self.allow_hosts

        for ip in resolved_ips:
            # Always block metadata / link-local / multicast / unspecified even if allowlisted.
            for net in ALWAYS_BLOCKED_NETWORKS:
                if ip in net:
                    raise SSRFBlockedError(
                        f"Proxy target {hostname!r} resolves to blocked address {ip} ({net})"
                    )

            is_private = any(ip in net for net in PRIVATE_NETWORKS)
            if is_private:
                in_allow_cidr = any(ip in net for net in self.allow_cidrs)
                if not (self.allow_private_targets or in_allow_cidr or host_explicitly_allowed):
                    raise SSRFBlockedError(
                        f"Proxy target {hostname!r} resolves to private/loopback address {ip}"
                    )

        return ValidatedTarget(
            url=target_url,
            scheme=parsed.scheme,
            hostname=hostname,
            port=parsed.port,
            pinned_ip=str(resolved_ips[0]),
            base_path=parsed.path.rstrip("/"),
        )


@dataclass
class ProxyRoute:
    route_id: str
    sandbox_id: str
    target_url: str
    token: str | None
    route_secret: str
    uds_servers: list[asyncio.AbstractServer] = field(default_factory=list)
    uds_paths: list[Path] = field(default_factory=list)


class ProxyManager:
    """Manages per-sandbox SSRF-guarded HTTP forwarders (TCP and Unix domain socket)."""

    def __init__(
        self,
        *,
        policy: SSRFPolicy | None = None,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        advertise_host: str | None = None,
        timeout_s: float = 60.0,
        max_body_bytes: int = 64 * 1024 * 1024,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.policy = policy or SSRFPolicy.from_env()
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.advertise_host = advertise_host or bind_host
        self.timeout_s = timeout_s
        self.max_body_bytes = max_body_bytes
        self._owns_client = http_client is None
        self._http_client = http_client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_s),
        )
        self._routes: dict[str, ProxyRoute] = {}
        self._sandbox_routes: dict[str, set[str]] = {}
        self._tcp_server: asyncio.AbstractServer | None = None
        self._actual_port: int | None = None
        self._lock = asyncio.Lock()

    @property
    def tcp_port(self) -> int | None:
        return self._actual_port

    async def ensure_tcp_server(self) -> int:
        async with self._lock:
            if self._tcp_server is not None and self._actual_port is not None:
                return self._actual_port
            server = await asyncio.start_server(
                self._handle_tcp_connection,
                host=self.bind_host,
                port=self.bind_port,
            )
            sock = server.sockets[0]
            self._actual_port = int(sock.getsockname()[1])
            self._tcp_server = server
            logger.info("Sandbox HTTP proxy listening on %s:%d", self.bind_host, self._actual_port)
            return self._actual_port

    def register_route(
        self,
        sandbox_id: str,
        target_url: str,
        token: str | None = None,
    ) -> ProxyRoute:
        validated = self.policy.validate_url(target_url)
        route_id = f"prx_{secrets.token_hex(8)}"
        route_secret = secrets.token_urlsafe(24)
        route = ProxyRoute(
            route_id=route_id,
            sandbox_id=sandbox_id,
            target_url=validated.url.rstrip("/"),
            token=token,
            route_secret=route_secret,
        )
        self._routes[route_secret] = route
        self._sandbox_routes.setdefault(sandbox_id, set()).add(route_secret)
        return route

    async def tcp_sandbox_url(self, route: ProxyRoute, host_override: str | None = None) -> str:
        port = await self.ensure_tcp_server()
        host = host_override or self.advertise_host
        return f"http://{host}:{port}/p/{route.route_secret}"

    async def start_uds_listener(self, uds_path: Path, route: ProxyRoute) -> Path:
        """Start a Unix socket HTTP forwarder dedicated to ``route`` (used by Firecracker vsock)."""
        uds_path.parent.mkdir(parents=True, exist_ok=True)
        if uds_path.exists():
            uds_path.unlink()

        async def _on_conn(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await self._handle_stream(reader, writer, bound_route=route)

        server = await asyncio.start_unix_server(_on_conn, path=str(uds_path))
        route.uds_servers.append(server)
        route.uds_paths.append(uds_path)
        return uds_path

    async def revoke_sandbox(self, sandbox_id: str) -> None:
        secrets_for_sbx = self._sandbox_routes.pop(sandbox_id, set())
        for secret in secrets_for_sbx:
            route = self._routes.pop(secret, None)
            if route is None:
                continue
            for srv in route.uds_servers:
                srv.close()
            for uds_path in route.uds_paths:
                try:
                    if uds_path.exists():
                        uds_path.unlink()
                except OSError:
                    pass

    async def close(self) -> None:
        for sandbox_id in list(self._sandbox_routes.keys()):
            await self.revoke_sandbox(sandbox_id)
        if self._tcp_server is not None:
            self._tcp_server.close()
            await self._tcp_server.wait_closed()
            self._tcp_server = None
            self._actual_port = None
        if self._owns_client:
            await self._http_client.aclose()

    def _lookup_route_by_secret(self, candidate: str) -> ProxyRoute | None:
        for secret, route in self._routes.items():
            if hmac.compare_digest(secret, candidate):
                return route
        return None

    async def _handle_tcp_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await self._handle_stream(reader, writer, bound_route=None)

    async def _read_http_request(
        self, reader: asyncio.StreamReader
    ) -> tuple[str, str, dict[str, str], bytes] | None:
        header_block = await asyncio.wait_for(
            reader.readuntil(b"\r\n\r\n"),
            timeout=self.timeout_s,
        )
        lines = header_block.decode("latin-1").split("\r\n")
        if not lines or not lines[0]:
            return None
        parts = lines[0].split(" ")
        if len(parts) < 2:
            return None
        method, raw_target = parts[0].upper(), parts[1]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            headers[key.strip().lower()] = val.strip()

        body = b""
        if "transfer-encoding" in headers and "chunked" in headers["transfer-encoding"].lower():
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = await asyncio.wait_for(reader.readline(), timeout=self.timeout_s)
                chunk_size = int(size_line.strip().split(b";", 1)[0], 16)
                if chunk_size == 0:
                    await asyncio.wait_for(reader.readline(), timeout=self.timeout_s)
                    break
                total += chunk_size
                if total > self.max_body_bytes:
                    raise ValueError("Request body exceeds proxy limit")
                chunk = await asyncio.wait_for(
                    reader.readexactly(chunk_size), timeout=self.timeout_s
                )
                chunks.append(chunk)
                await asyncio.wait_for(reader.readexactly(2), timeout=self.timeout_s)
            body = b"".join(chunks)
        elif "content-length" in headers:
            content_length = int(headers["content-length"])
            if content_length > self.max_body_bytes:
                raise ValueError("Request body exceeds proxy limit")
            if content_length > 0:
                body = await asyncio.wait_for(
                    reader.readexactly(content_length), timeout=self.timeout_s
                )

        return method, raw_target, headers, body

    async def _write_http_response(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        resp_lines = [f"HTTP/1.1 {status_code} {reason}"]
        resp_headers = {
            k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS
        }
        resp_headers["Content-Length"] = str(len(body))
        resp_headers["Connection"] = "close"
        for k, v in resp_headers.items():
            resp_lines.append(f"{k}: {v}")
        raw = ("\r\n".join(resp_lines) + "\r\n\r\n").encode("latin-1") + body
        writer.write(raw)
        await writer.drain()

    async def _handle_stream(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        bound_route: ProxyRoute | None,
    ) -> None:
        headers_sent = False
        try:
            req = await self._read_http_request(reader)
            if req is None:
                await self._write_http_response(
                    writer, 400, "Bad Request", {"Content-Type": "application/json"},
                    b'{"error":{"code":"bad_request","message":"Malformed HTTP request"}}',
                )
                return

            method, raw_target, headers, body = req

            if bound_route is not None:
                route = bound_route
                forward_path = raw_target
            else:
                # Expect /p/<route_secret>[/rest...]
                if not raw_target.startswith("/p/"):
                    await self._write_http_response(
                        writer, 401, "Unauthorized", {"Content-Type": "application/json"},
                        b'{"error":{"code":"unauthorized","message":"Invalid proxy path"}}',
                    )
                    return
                remainder = raw_target[3:]
                if "/" in remainder:
                    secret_candidate, rest = remainder.split("/", 1)
                    forward_path = "/" + rest
                elif "?" in remainder:
                    secret_candidate, query = remainder.split("?", 1)
                    forward_path = "/?" + query
                else:
                    secret_candidate = remainder
                    forward_path = ""

                route = self._lookup_route_by_secret(secret_candidate)
                if route is None:
                    await self._write_http_response(
                        writer, 401, "Unauthorized", {"Content-Type": "application/json"},
                        b'{"error":{"code":"unauthorized","message":"Unknown proxy route"}}',
                    )
                    return

            # Re-validate target on each request and pin the resolved IP to prevent DNS rebinding.
            try:
                validated = self.policy.validate_url(route.target_url)
            except SSRFBlockedError as exc:
                payload = json.dumps(
                    {"error": {"code": "ssrf_blocked", "message": exc.message}}
                ).encode("utf-8")
                await self._write_http_response(
                    writer, 403, "Forbidden", {"Content-Type": "application/json"}, payload
                )
                return

            try:
                path_and_query = _resolve_forward_path(validated.base_path, forward_path)
            except ValueError as exc:
                payload = json.dumps(
                    {"error": {"code": "bad_request", "message": str(exc)}}
                ).encode("utf-8")
                await self._write_http_response(
                    writer, 400, "Bad Request", {"Content-Type": "application/json"}, payload
                )
                return

            upstream_url = validated.build_pinned_url(path_and_query)

            forward_headers = {
                k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS
            }
            forward_headers["host"] = validated.host_header
            if route.token:
                forward_headers["authorization"] = f"Bearer {route.token}"

            extensions = (
                {"sni_hostname": validated.hostname}
                if validated.scheme == "https"
                else None
            )

            async with self._http_client.stream(
                method=method,
                url=upstream_url,
                headers=forward_headers,
                content=body if body else None,
                extensions=extensions,
            ) as upstream_resp:
                status_code = upstream_resp.status_code
                reason = upstream_resp.reason_phrase or "OK"
                no_body = (
                    method == "HEAD"
                    or status_code in (204, 304)
                    or 100 <= status_code < 200
                )

                raw_cl = upstream_resp.headers.get("content-length")
                has_te = "transfer-encoding" in upstream_resp.headers
                parsed_cl: int | None = None
                if raw_cl is not None and not has_te:
                    try:
                        val = int(raw_cl.strip())
                        if val >= 0:
                            parsed_cl = val
                    except ValueError:
                        parsed_cl = None

                if parsed_cl is not None and parsed_cl > self.max_body_bytes:
                    payload = json.dumps(
                        {
                            "error": {
                                "code": "proxy_error",
                                "message": "Upstream response exceeds proxy body limit",
                            }
                        }
                    ).encode("utf-8")
                    await self._write_http_response(
                        writer, 502, "Bad Gateway", {"Content-Type": "application/json"}, payload
                    )
                    return

                resp_lines = [f"HTTP/1.1 {status_code} {reason}"]
                for k, v in upstream_resp.headers.multi_items():
                    if k.lower() in HOP_BY_HOP_HEADERS:
                        continue
                    resp_lines.append(f"{k}: {v}")

                use_chunked = (not no_body) and (parsed_cl is None)
                if parsed_cl is not None:
                    resp_lines.append(f"Content-Length: {parsed_cl}")
                elif use_chunked:
                    resp_lines.append("Transfer-Encoding: chunked")
                resp_lines.append("Connection: close")

                writer.write(("\r\n".join(resp_lines) + "\r\n\r\n").encode("latin-1"))
                headers_sent = True
                await writer.drain()

                if no_body:
                    return

                total_bytes = 0
                exceeded = False
                if upstream_resp.is_stream_consumed:
                    raw_body = upstream_resp.content
                    if len(raw_body) > self.max_body_bytes:
                        exceeded = True
                    elif raw_body:
                        if use_chunked:
                            writer.write(
                                f"{len(raw_body):x}\r\n".encode("ascii") + raw_body + b"\r\n"
                            )
                        else:
                            writer.write(raw_body)
                        await writer.drain()
                else:
                    async for chunk in upstream_resp.aiter_raw():
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > self.max_body_bytes:
                            exceeded = True
                            break
                        if use_chunked:
                            writer.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        else:
                            writer.write(chunk)
                        await writer.drain()

                if use_chunked and not exceeded:
                    writer.write(b"0\r\n\r\n")
                    await writer.drain()
        except asyncio.IncompleteReadError:
            pass
        except asyncio.TimeoutError:
            if not headers_sent:
                try:
                    await self._write_http_response(
                        writer, 504, "Gateway Timeout", {"Content-Type": "application/json"},
                        b'{"error":{"code":"timeout","message":"Proxy upstream timed out"}}',
                    )
                except OSError:
                    pass
        except Exception as exc:
            logger.warning("Sandbox proxy error: %s", exc)
            if not headers_sent:
                try:
                    await self._write_http_response(
                        writer, 502, "Bad Gateway", {"Content-Type": "application/json"},
                        b'{"error":{"code":"proxy_error","message":"Upstream request failed"}}',
                    )
                except OSError:
                    pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass
