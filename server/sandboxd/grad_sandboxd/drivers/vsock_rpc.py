"""Firecracker AF_VSOCK guest agent RPC framing and client."""

from __future__ import annotations

import asyncio
import json
import struct
import time
from pathlib import Path
from typing import Any

from ..models import FileNotFoundSandboxError, SandboxError, SandboxTimeoutError

DEFAULT_GUEST_VSOCK_PORT = 5252
DEFAULT_PROXY_VSOCK_PORT = 5253
MAX_RPC_FRAME_BYTES = 128 * 1024 * 1024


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
                raise FileNotFoundSandboxError(
                    str((params or {}).get("path") or (params or {}).get("src") or "")
                )
            if code == "bad_request":
                raise SandboxError("bad_request", msg, 400)
            raise SandboxError(code, msg, 500)

        return dict(resp.get("result") or {})

    async def wait_ready(
        self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.05
    ) -> None:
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
