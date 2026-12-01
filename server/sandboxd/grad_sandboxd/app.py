"""FastAPI ASGI application and CLI entrypoint for grad-sandboxd v1."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import secrets
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .archive import validate_tar_gz
from .drivers import AutoDriverRouter, SandboxDriver
from .drivers.docker import DockerSandboxDriver
from .drivers.firecracker import FirecrackerSandboxDriver
from .drivers.kubernetes import KubernetesSandboxDriver
from .models import (
    CapabilitiesResponse,
    CreateSandboxRequest,
    ExecRequest,
    ExecResponse,
    HealthResponse,
    HeartbeatRequest,
    HeartbeatResponse,
    ListSandboxesResponse,
    ProxyRequest,
    ProxyResponse,
    SandboxConflictError,
    SandboxError,
    SandboxHandle,
    SandboxResponse,
    SnapshotRequest,
    SnapshotResponse,
    UnauthorizedError,
    format_rfc3339,
    validate_abs_path,
)
from .proxy import ProxyManager, SSRFPolicy
from .reaper import LeaseManager

logger = logging.getLogger(__name__)


_BUILTIN_DRIVER_FACTORIES: dict[str, Callable[[], SandboxDriver]] = {
    "firecracker": FirecrackerSandboxDriver,
    "kubernetes": KubernetesSandboxDriver,
    "docker": DockerSandboxDriver,
}


def _parse_listen_addr(raw: str) -> tuple[str | None, int | None]:
    addr = raw.strip()
    if not addr:
        return None, None
    if addr.startswith("["):
        end = addr.find("]")
        if end == -1:
            raise ValueError(f"Invalid GRAD_SANDBOX_LISTEN address: {raw!r}")
        host = addr[1:end].strip() or None
        rest = addr[end + 1 :].strip()
        if not rest:
            return host, None
        if not rest.startswith(":"):
            raise ValueError(f"Invalid GRAD_SANDBOX_LISTEN address: {raw!r}")
        return host, int(rest[1:])
    if addr.count(":") == 1:
        host_part, port_part = addr.split(":", 1)
        host = host_part.strip() or None
        port = int(port_part.strip()) if port_part.strip() else None
        return host, port
    return addr, None


def _parse_enabled_drivers(raw: str | None) -> tuple[str, ...] | None:
    if not raw or not raw.strip():
        return None
    parsed = tuple(
        dict.fromkeys(name.strip().lower() for name in raw.split(",") if name.strip())
    )
    return parsed or None


def _default_state_dir() -> Path:
    explicit = os.environ.get("GRAD_SANDBOX_STATE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    base = os.environ.get("TMPDIR", "").strip() or tempfile.gettempdir()
    return Path(base) / "grad-sandboxd-state"


@dataclass
class DaemonConfig:
    host: str = "0.0.0.0"
    port: int = 8790
    token: str | None = None
    default_driver: str = "auto"
    enabled_drivers: tuple[str, ...] | None = None
    max_sandboxes: int = 64
    reap_interval_s: float = 5.0
    proxy_bind_host: str = "127.0.0.1"
    proxy_bind_port: int = 0
    proxy_advertise_host: str | None = None
    state_dir: Path | None = None

    @classmethod
    def from_env(cls) -> DaemonConfig:
        raw_token = os.environ.get("GRAD_SANDBOX_TOKEN", "")
        host = "0.0.0.0"
        port = 8790

        raw_listen = os.environ.get("GRAD_SANDBOX_LISTEN", "")
        listen_host, listen_port = _parse_listen_addr(raw_listen)
        if listen_host is not None:
            host = listen_host
        if listen_port is not None:
            port = listen_port

        explicit_host = os.environ.get("GRAD_SANDBOX_HOST")
        if explicit_host:
            host = explicit_host
        explicit_port = os.environ.get("GRAD_SANDBOX_PORT")
        if explicit_port:
            port = int(explicit_port)

        return cls(
            host=host,
            port=port,
            token=raw_token if raw_token else None,
            default_driver=os.environ.get("GRAD_SANDBOX_DRIVER", "auto"),
            enabled_drivers=_parse_enabled_drivers(os.environ.get("GRAD_SANDBOX_DRIVERS")),
            max_sandboxes=int(os.environ.get("GRAD_SANDBOX_MAX_SANDBOXES", "64")),
            reap_interval_s=float(os.environ.get("GRAD_SANDBOX_REAP_INTERVAL_S", "5.0")),
            proxy_bind_host=os.environ.get("GRAD_SANDBOX_PROXY_BIND_HOST", "127.0.0.1"),
            proxy_bind_port=int(os.environ.get("GRAD_SANDBOX_PROXY_BIND_PORT", "0")),
            proxy_advertise_host=os.environ.get("GRAD_SANDBOX_PROXY_ADVERTISE_HOST") or None,
            state_dir=_default_state_dir(),
        )


def _instantiate_drivers(enabled_drivers: tuple[str, ...] | None) -> list[SandboxDriver]:
    names = (
        enabled_drivers
        if enabled_drivers is not None
        else tuple(_BUILTIN_DRIVER_FACTORIES.keys())
    )
    instantiated: list[SandboxDriver] = []
    for name in names:
        factory = _BUILTIN_DRIVER_FACTORIES.get(name)
        if factory is None:
            known = ", ".join(sorted(_BUILTIN_DRIVER_FACTORIES))
            raise ValueError(
                f"Unknown driver {name!r} in GRAD_SANDBOX_DRIVERS (expected one of: {known})"
            )
        instantiated.append(factory())
    return instantiated


def _error_json(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def create_app(
    *,
    config: DaemonConfig | None = None,
    drivers: list[SandboxDriver] | None = None,
    lease_manager: LeaseManager | None = None,
    proxy_manager: ProxyManager | None = None,
) -> FastAPI:
    cfg = config or DaemonConfig.from_env()
    driver_list = (
        drivers
        if drivers is not None
        else _instantiate_drivers(cfg.enabled_drivers)
    )
    router = AutoDriverRouter(driver_list, default_driver=cfg.default_driver)
    proxies = proxy_manager or ProxyManager(
        policy=SSRFPolicy.from_env(),
        bind_host=cfg.proxy_bind_host,
        bind_port=cfg.proxy_bind_port,
        advertise_host=cfg.proxy_advertise_host,
    )
    leases = lease_manager or LeaseManager(
        max_sandboxes=cfg.max_sandboxes,
        reap_interval_s=cfg.reap_interval_s,
        state_dir=cfg.state_dir,
    )

    async def _destroy_handle(handle: SandboxHandle) -> None:
        await proxies.revoke_sandbox(handle.sandbox_id)
        driver = router.get(handle.driver)
        await driver.destroy(handle)

    leases.set_destroy_callback(_destroy_handle)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await leases.reap_persisted_leases()
        await router.reap_orphans(active_ids=set())
        leases.start()
        try:
            yield
        finally:
            await leases.close(destroy_all=True)
            await proxies.close()

    app = FastAPI(
        title="grad-sandboxd",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.router = router
    app.state.leases = leases
    app.state.proxies = proxies

    @app.exception_handler(SandboxError)
    async def _handle_sandbox_error(_req: Request, exc: SandboxError) -> JSONResponse:
        return _error_json(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _req: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = first.get("msg", "Request validation failed")
        detail = f"{loc}: {msg}" if loc else str(msg)
        return _error_json(422, "validation_error", detail)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _req: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code_map = {
            400: "bad_request",
            401: "unauthorized",
            404: "not_found",
            405: "method_not_allowed",
            409: "conflict",
            422: "validation_error",
            429: "capacity_exceeded",
            504: "timeout",
        }
        code = code_map.get(exc.status_code, "http_error")
        return _error_json(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_req: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception in grad-sandboxd: %s", exc)
        return _error_json(500, "internal_error", "Internal sandbox daemon error")

    async def require_auth(request: Request) -> None:
        if not cfg.token:
            return
        auth = request.headers.get("authorization")
        if not auth:
            raise UnauthorizedError()
        parts = auth.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise UnauthorizedError()
        if not hmac.compare_digest(parts[1], cfg.token):
            raise UnauthorizedError()

    def get_owner_id(request: Request) -> str | None:
        raw = request.headers.get("x-grad-workspace")
        if raw is None:
            return None
        cleaned = raw.strip()
        return cleaned or None

    def _ensure_running(handle: SandboxHandle) -> None:
        if handle.status != "running":
            raise SandboxConflictError(
                f"Sandbox {handle.sandbox_id!r} is in status {handle.status!r}, expected 'running'"
            )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        avail = await router.available_drivers()
        return HealthResponse(
            ok=True,
            drivers=[d.name for d in avail],
            active_sandboxes=leases.active_count,
        )

    @app.get(
        "/v1/capabilities",
        response_model=CapabilitiesResponse,
        dependencies=[Depends(require_auth)],
    )
    async def capabilities() -> CapabilitiesResponse:
        avail = await router.available_drivers()
        return CapabilitiesResponse(
            drivers=[d.name for d in avail],
            default_driver=await router.default_driver_name(),
            snapshots=await router.snapshots_supported(),
            max_sandboxes=leases.max_sandboxes,
        )

    @app.post(
        "/v1/sandboxes",
        response_model=SandboxResponse,
        status_code=201,
        dependencies=[Depends(require_auth)],
    )
    async def create_sandbox(
        request: Request,
        body: CreateSandboxRequest,
        owner_id: str | None = Depends(get_owner_id),
    ) -> SandboxResponse:
        driver = await router.select(body.driver, body.spec)
        await leases.reserve_slot()
        sandbox_id = f"sbx_{secrets.token_hex(8)}"
        handle: SandboxHandle | None = None
        committed = False

        async def _watch_disconnect() -> None:
            while True:
                await asyncio.sleep(0.25)
                try:
                    if await request.is_disconnected():
                        return
                except Exception:
                    return

        create_task = asyncio.create_task(driver.create(sandbox_id, body.spec))
        disconnect_task = asyncio.create_task(_watch_disconnect())
        try:
            done, _pending = await asyncio.wait(
                {create_task, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done and not create_task.done():
                create_task.cancel()
                try:
                    handle = await create_task
                except asyncio.CancelledError:
                    handle = None
                except Exception:
                    handle = None
                raise SandboxError(
                    "client_disconnected",
                    "Client disconnected while creating sandbox",
                    499,
                )

            handle = await create_task
            if await request.is_disconnected():
                raise SandboxError(
                    "client_disconnected",
                    "Client disconnected while creating sandbox",
                    499,
                )

            lease = await leases.commit_lease(
                handle,
                ttl_s=body.ttl_s,
                rollout_id=body.rollout_id,
                owner_id=owner_id,
                consume_reservation=True,
            )
            committed = True
            return lease.to_response()
        except BaseException:
            if not create_task.done():
                create_task.cancel()
                try:
                    maybe_handle = await create_task
                    if handle is None:
                        handle = maybe_handle
                except BaseException:
                    pass
            if handle is not None and not committed:
                try:
                    await asyncio.shield(_destroy_handle(handle))
                except Exception:
                    logger.warning(
                        "Failed to clean up sandbox %s after cancelled/failed create",
                        sandbox_id,
                        exc_info=True,
                    )
            if not committed:
                await leases.release_reservation()
            raise
        finally:
            if not disconnect_task.done():
                disconnect_task.cancel()
                try:
                    await disconnect_task
                except asyncio.CancelledError:
                    pass

    @app.get(
        "/v1/sandboxes",
        response_model=ListSandboxesResponse,
        dependencies=[Depends(require_auth)],
    )
    async def list_sandboxes(
        owner_id: str | None = Depends(get_owner_id),
    ) -> ListSandboxesResponse:
        active = await leases.list_leases(owner_id=owner_id)
        return ListSandboxesResponse(sandboxes=[lease.to_response() for lease in active])

    @app.get(
        "/v1/sandboxes/{sandbox_id}",
        response_model=SandboxResponse,
        dependencies=[Depends(require_auth)],
    )
    async def get_sandbox(
        sandbox_id: str,
        owner_id: str | None = Depends(get_owner_id),
    ) -> SandboxResponse:
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        return lease.to_response()

    @app.post(
        "/v1/sandboxes/{sandbox_id}/heartbeat",
        response_model=HeartbeatResponse,
        dependencies=[Depends(require_auth)],
    )
    async def heartbeat(
        sandbox_id: str,
        body: HeartbeatRequest | None = None,
        owner_id: str | None = Depends(get_owner_id),
    ) -> HeartbeatResponse:
        req = body or HeartbeatRequest()
        lease = await leases.heartbeat(sandbox_id, req.ttl_s, owner_id=owner_id)
        return HeartbeatResponse(
            id=lease.handle.sandbox_id,
            expires_at=format_rfc3339(lease.expires_at),
        )

    @app.post(
        "/v1/sandboxes/{sandbox_id}/exec",
        response_model=ExecResponse,
        dependencies=[Depends(require_auth)],
    )
    async def exec_in_sandbox(
        sandbox_id: str,
        body: ExecRequest,
        owner_id: str | None = Depends(get_owner_id),
    ) -> ExecResponse:
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        driver = router.get(lease.handle.driver)
        return await driver.exec(lease.handle, body)

    @app.get(
        "/v1/sandboxes/{sandbox_id}/files",
        dependencies=[Depends(require_auth)],
    )
    async def read_file(
        sandbox_id: str,
        path: str = Query(..., description="Absolute path inside the sandbox"),
        owner_id: str | None = Depends(get_owner_id),
    ) -> Response:
        validated = validate_abs_path(path, "path")
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        driver = router.get(lease.handle.driver)
        content = await driver.read_file(lease.handle, validated)
        return Response(content=content, media_type="application/octet-stream")

    @app.put(
        "/v1/sandboxes/{sandbox_id}/files",
        status_code=204,
        dependencies=[Depends(require_auth)],
    )
    async def write_file(
        sandbox_id: str,
        request: Request,
        path: str = Query(..., description="Absolute path inside the sandbox"),
        owner_id: str | None = Depends(get_owner_id),
    ) -> Response:
        validated = validate_abs_path(path, "path")
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        data = await request.body()
        driver = router.get(lease.handle.driver)
        await driver.write_file(lease.handle, validated, data)
        return Response(status_code=204)

    @app.post(
        "/v1/sandboxes/{sandbox_id}/archive/upload",
        status_code=204,
        dependencies=[Depends(require_auth)],
    )
    async def upload_archive(
        sandbox_id: str,
        request: Request,
        dest: str = Query(..., description="Absolute destination directory inside the sandbox"),
        owner_id: str | None = Depends(get_owner_id),
    ) -> Response:
        validated = validate_abs_path(dest, "dest")
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        raw = await request.body()
        # Always validate archive safety at API boundary before handing to any driver.
        validate_tar_gz(raw)
        driver = router.get(lease.handle.driver)
        await driver.upload_archive(lease.handle, validated, raw)
        return Response(status_code=204)

    @app.get(
        "/v1/sandboxes/{sandbox_id}/archive/download",
        dependencies=[Depends(require_auth)],
    )
    async def download_archive(
        sandbox_id: str,
        src: str = Query(..., description="Absolute source path inside the sandbox"),
        owner_id: str | None = Depends(get_owner_id),
    ) -> Response:
        validated = validate_abs_path(src, "src")
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        driver = router.get(lease.handle.driver)
        data = await driver.download_archive(lease.handle, validated)
        return Response(content=data, media_type="application/gzip")

    @app.post(
        "/v1/sandboxes/{sandbox_id}/snapshot",
        response_model=SnapshotResponse,
        status_code=201,
        dependencies=[Depends(require_auth)],
    )
    async def snapshot_sandbox(
        sandbox_id: str,
        body: SnapshotRequest | None = None,
        owner_id: str | None = Depends(get_owner_id),
    ) -> SnapshotResponse:
        req = body or SnapshotRequest()
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        driver = router.get(lease.handle.driver)
        snapshot_id = f"snap_{secrets.token_hex(8)}"
        info = await driver.snapshot(lease.handle, snapshot_id, req.name)
        return SnapshotResponse(snapshot_id=info.snapshot_id, driver=info.driver)

    @app.post(
        "/v1/sandboxes/{sandbox_id}/proxy",
        response_model=ProxyResponse,
        dependencies=[Depends(require_auth)],
    )
    async def create_proxy(
        sandbox_id: str,
        body: ProxyRequest,
        owner_id: str | None = Depends(get_owner_id),
    ) -> ProxyResponse:
        lease = await leases.get(sandbox_id, owner_id=owner_id)
        _ensure_running(lease.handle)
        route = proxies.register_route(
            sandbox_id=sandbox_id,
            target_url=body.target_url,
            token=body.token,
        )
        driver = router.get(lease.handle.driver)
        sandbox_url = await driver.attach_proxy(lease.handle, route, proxies)
        return ProxyResponse(sandbox_url=sandbox_url)

    @app.delete(
        "/v1/sandboxes/{sandbox_id}",
        status_code=204,
        dependencies=[Depends(require_auth)],
    )
    async def delete_sandbox(
        sandbox_id: str,
        owner_id: str | None = Depends(get_owner_id),
    ) -> Response:
        lease = await leases.remove(sandbox_id, owner_id=owner_id)
        if lease is not None:
            await _destroy_handle(lease.handle)
        return Response(status_code=204)

    return app


def main(argv: list[str] | None = None) -> None:
    cfg = DaemonConfig.from_env()
    parser = argparse.ArgumentParser(
        prog="grad-sandboxd",
        description="Gradiated remote sandbox daemon (Docker/Compose, Kubernetes/Kata, AWS Firecracker)",
    )
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    parser.add_argument("--driver", default=cfg.default_driver)
    parser.add_argument("--drivers", default=None)
    parser.add_argument("--max-sandboxes", type=int, default=cfg.max_sandboxes)
    parser.add_argument("--log-level", default=os.environ.get("GRAD_SANDBOX_LOG_LEVEL", "info"))
    args = parser.parse_args(argv)

    cfg.host = args.host
    cfg.port = args.port
    cfg.default_driver = args.driver
    if args.drivers is not None:
        cfg.enabled_drivers = _parse_enabled_drivers(args.drivers)
    cfg.max_sandboxes = args.max_sandboxes

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app = create_app(config=cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
