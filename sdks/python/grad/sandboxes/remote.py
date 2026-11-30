"""HTTP client provider for remote ``grad-sandboxd`` daemons (canonical v1 contract)."""

from __future__ import annotations

import math
import os
import random
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from .base import (
    ExecResult,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    SandboxTimeoutError,
    pack_directory_tar_gz,
    unpack_tar_gz_safe,
    validate_remote_path,
)

__all__ = ["RemoteSandbox", "RemoteSandboxProvider"]

_TRANSIENT_STATUSES = frozenset({502, 503, 504})


def _extract_error(response: httpx.Response) -> tuple[str, str]:
    code = f"http_{response.status_code}"
    detail = ""
    try:
        body = response.json()
        if isinstance(body, Mapping):
            err = body.get("error")
            if isinstance(err, Mapping):
                code = str(err.get("code") or code)
                detail = str(err.get("message") or err.get("detail") or "")
            else:
                code = str(body.get("code") or code)
                detail = str(body.get("detail") or body.get("message") or body.get("title") or "")
    except ValueError:
        pass
    if not detail:
        snippet = " ".join(response.text.split())[:300]
        detail = snippet or f"HTTP {response.status_code}"
    return code, detail


class RemoteSandbox(Sandbox):
    """A live sandbox hosted by ``grad-sandboxd``."""

    provider_name = "remote"

    def __init__(
        self,
        *,
        provider: RemoteSandboxProvider,
        sandbox_id: str,
        spec: SandboxSpec,
        driver: str | None = None,
        status: str = "running",
        expires_at: str | None = None,
        ttl_s: float | None = None,
        heartbeat_interval_s: float = 30.0,
    ) -> None:
        self._provider = provider
        self.id = sandbox_id
        self.spec = spec
        self.driver = driver
        self.status = status
        self.expires_at = expires_at
        self._ttl_s = ttl_s
        self._stop_heartbeat = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._close_lock = threading.Lock()
        self._closed = False

        if heartbeat_interval_s > 0:
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                args=(heartbeat_interval_s,),
                name=f"grad-sbx-hb-{sandbox_id[:12]}",
                daemon=True,
            )
            self._heartbeat_thread.start()

    def _heartbeat_loop(self, interval_s: float) -> None:
        while not self._stop_heartbeat.wait(interval_s):
            if self._closed:
                return
            try:
                self.heartbeat()
            except SandboxError:
                pass

    def _check_open(self) -> None:
        if self._closed:
            raise SandboxError(f"Sandbox {self.id} is already closed.", code="sandbox_closed")

    def heartbeat(self, *, ttl_s: float | None = None) -> dict[str, Any]:
        """Extend the remote sandbox lease."""
        self._check_open()
        effective_ttl = ttl_s if ttl_s is not None else self._ttl_s
        body: dict[str, Any] = {}
        if effective_ttl is not None:
            body["ttl_s"] = effective_ttl
        data = self._provider._request_json(
            "POST",
            f"/v1/sandboxes/{self.id}/heartbeat",
            json_body=body,
            idempotent=True,
        )
        if isinstance(data.get("expires_at"), str):
            self.expires_at = data["expires_at"]
        return data

    def exec(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 60.0,
        stdin: str | bytes | None = None,
    ) -> ExecResult:
        self._check_open()
        payload: dict[str, Any] = {
            "command": command if isinstance(command, str) else [str(part) for part in command],
            "timeout_s": timeout_s,
        }
        if cwd is not None:
            payload["cwd"] = cwd
        if env is not None:
            payload["env"] = {str(k): str(v) for k, v in env.items()}
        if stdin is not None:
            payload["stdin"] = stdin if isinstance(stdin, str) else stdin.decode("utf-8", errors="replace")

        req_timeout = max(self._provider.timeout_s, float(timeout_s) + 30.0)
        data = self._provider._request_json(
            "POST",
            f"/v1/sandboxes/{self.id}/exec",
            json_body=payload,
            idempotent=False,
            timeout_s=req_timeout,
        )
        return ExecResult(
            exit_code=int(data.get("exit_code", -1)),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            duration_s=float(data.get("duration_s", 0.0)),
            timed_out=bool(data.get("timed_out", False)),
        )

    def read_file(self, path: str) -> bytes:
        self._check_open()
        clean = validate_remote_path(path)
        resp = self._provider._request(
            "GET",
            f"/v1/sandboxes/{self.id}/files",
            params={"path": clean},
            idempotent=True,
        )
        return resp.content

    def write_file(self, path: str, data: bytes | str) -> None:
        self._check_open()
        clean = validate_remote_path(path)
        content = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self._provider._request(
            "PUT",
            f"/v1/sandboxes/{self.id}/files",
            params={"path": clean},
            content=content,
            headers={"Content-Type": "application/octet-stream"},
            idempotent=True,
        )

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        self._check_open()
        clean = validate_remote_path(remote_dir)
        archive = pack_directory_tar_gz(local_dir)
        self._provider._request(
            "POST",
            f"/v1/sandboxes/{self.id}/archive/upload",
            params={"dest": clean},
            content=archive,
            headers={"Content-Type": "application/gzip"},
            idempotent=False,
        )

    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        self._check_open()
        clean = validate_remote_path(remote_dir)
        resp = self._provider._request(
            "GET",
            f"/v1/sandboxes/{self.id}/archive/download",
            params={"src": clean},
            idempotent=True,
        )
        unpack_tar_gz_safe(resp.content, local_dir)

    def snapshot(self, name: str | None = None) -> str:
        self._check_open()
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        data = self._provider._request_json(
            "POST",
            f"/v1/sandboxes/{self.id}/snapshot",
            json_body=body,
            idempotent=False,
        )
        snapshot_id = data.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise SandboxError(f"Remote snapshot response missing snapshot_id: {data!r}", code="invalid_response")
        return snapshot_id

    def expose_proxy(self, target_url: str, *, token: str | None = None) -> str:
        self._check_open()
        body: dict[str, Any] = {"target_url": target_url}
        if token is not None:
            body["token"] = token
        data = self._provider._request_json(
            "POST",
            f"/v1/sandboxes/{self.id}/proxy",
            json_body=body,
            idempotent=False,
        )
        sandbox_url = data.get("sandbox_url")
        if not isinstance(sandbox_url, str) or not sandbox_url:
            raise SandboxError(f"Remote proxy response missing sandbox_url: {data!r}", code="invalid_response")
        return sandbox_url

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._stop_heartbeat.set()
        if self._heartbeat_thread is not None and self._heartbeat_thread is not threading.current_thread():
            self._heartbeat_thread.join(timeout=2.0)
        try:
            self._provider._request(
                "DELETE",
                f"/v1/sandboxes/{self.id}",
                idempotent=True,
                allow_404=True,
            )
        except SandboxError:
            pass


class RemoteSandboxProvider(SandboxProvider):
    """Provisions sandboxes on a remote ``grad-sandboxd`` server over HTTP."""

    name = "remote"
    supports_compose = True
    supports_snapshots = True

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        driver: str | None = None,
        timeout_s: float = 120.0,
        heartbeat_interval_s: float = 30.0,
        default_ttl_s: float = 600.0,
        max_retries: int = 3,
        retry_backoff_s: float = 0.25,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get("GRAD_SANDBOX_URL")
        if not raw_url or not raw_url.strip():
            raise SandboxError(
                "RemoteSandboxProvider requires base_url= or the GRAD_SANDBOX_URL environment variable.",
                code="invalid_config",
            )
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}.")
        if isinstance(heartbeat_interval_s, bool) or not isinstance(heartbeat_interval_s, (int, float)) or not math.isfinite(heartbeat_interval_s) or heartbeat_interval_s < 0:
            raise ValueError(f"heartbeat_interval_s must be non-negative, got {heartbeat_interval_s!r}.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}.")

        self.base_url = raw_url.strip().rstrip("/")
        resolved_token = (
            token
            if token is not None
            else (os.environ.get("GRAD_SANDBOX_TOKEN") or os.environ.get("GRADIATED_API_KEY"))
        )
        self.token = resolved_token.strip() if resolved_token and resolved_token.strip() else None
        self.driver = driver
        self.timeout_s = float(timeout_s)
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.default_ttl_s = float(default_ttl_s)
        self.max_retries = max_retries
        self.retry_backoff_s = float(retry_backoff_s)

        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout_s,
            transport=transport,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = False,
        timeout_s: float | None = None,
        allow_404: bool = False,
    ) -> httpx.Response:
        attempts = (self.max_retries + 1) if idempotent else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                resp = self._client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    content=content,
                    headers=headers,
                    timeout=timeout_s if timeout_s is not None else self.timeout_s,
                )
            except httpx.TimeoutException as exc:
                last_exc = exc
                if not last:
                    self._sleep_backoff(attempt)
                    continue
                raise SandboxTimeoutError(f"{method} {self.base_url}{path} timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                if not last:
                    self._sleep_backoff(attempt)
                    continue
                raise SandboxError(
                    f"{method} {self.base_url}{path} connection failed: {type(exc).__name__}: {exc}",
                    code="connection_error",
                ) from exc

            if allow_404 and resp.status_code == 404:
                return resp

            if resp.status_code < 400:
                return resp

            if not last and resp.status_code in _TRANSIENT_STATUSES:
                self._sleep_backoff(attempt)
                continue

            code, detail = _extract_error(resp)
            req_id = resp.headers.get("x-request-id")
            if resp.status_code == 504 or "timeout" in code.lower():
                raise SandboxTimeoutError(
                    f"[{resp.status_code} {code}] {detail} ({method} {path})",
                    status=resp.status_code,
                    code=code,
                    request_id=req_id,
                )
            raise SandboxError(
                f"[{resp.status_code} {code}] {detail} ({method} {path})",
                status=resp.status_code,
                code=code,
                request_id=req_id,
            )

        raise SandboxError(f"{method} {self.base_url}{path} failed: {last_exc}", code="connection_error")

    def _sleep_backoff(self, attempt: int) -> None:
        if self.retry_backoff_s <= 0:
            return
        delay = min(8.0, self.retry_backoff_s * (2**attempt)) * (0.5 + random.random() * 0.5)
        time.sleep(delay)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
        idempotent: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        resp = self._request(
            method,
            path,
            params=params,
            json_body=json_body,
            idempotent=idempotent,
            timeout_s=timeout_s,
        )
        try:
            parsed = resp.json()
        except ValueError as exc:
            raise SandboxError(
                f"{method} {path} returned non-JSON response ({resp.status_code}).",
                status=resp.status_code,
                code="invalid_response",
            ) from exc
        if not isinstance(parsed, dict):
            raise SandboxError(
                f"{method} {path} returned JSON {type(parsed).__name__}, expected object.",
                status=resp.status_code,
                code="invalid_response",
            )
        return parsed

    def health(self) -> dict[str, Any]:
        """Check daemon health (``GET /health``)."""
        return self._request_json("GET", "/health", idempotent=True)

    def capabilities(self) -> dict[str, Any]:
        """Query daemon drivers and limits (``GET /v1/capabilities``)."""
        return self._request_json("GET", "/v1/capabilities", idempotent=True)

    def create(
        self,
        spec: SandboxSpec,
        *,
        rollout_id: str | None = None,
        ttl_s: float | None = None,
    ) -> RemoteSandbox:
        effective_ttl = self.default_ttl_s if ttl_s is None else ttl_s
        body: dict[str, Any] = {
            "spec": spec.to_wire(),
            "ttl_s": effective_ttl,
        }
        if self.driver is not None:
            body["driver"] = self.driver
        if rollout_id is not None:
            body["rollout_id"] = rollout_id

        data = self._request_json("POST", "/v1/sandboxes", json_body=body, idempotent=False)
        sandbox_id = data.get("id")
        if not isinstance(sandbox_id, str) or not sandbox_id:
            raise SandboxError(f"POST /v1/sandboxes response missing id: {data!r}", code="invalid_response")
        return RemoteSandbox(
            provider=self,
            sandbox_id=sandbox_id,
            spec=spec,
            driver=str(data["driver"]) if data.get("driver") is not None else self.driver,
            status=str(data.get("status") or "running"),
            expires_at=str(data["expires_at"]) if data.get("expires_at") is not None else None,
            ttl_s=effective_ttl,
            heartbeat_interval_s=self.heartbeat_interval_s,
        )

    def close(self) -> None:
        self._client.close()
