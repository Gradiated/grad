#!/usr/bin/env python3
"""Zero-dependency POSIX/Python guest agent for grad-sandboxd Firecracker microVMs.

Listens on AF_VSOCK (port 5252 by default) or AF_UNIX (for local testing/harness).
Implements a length-prefixed JSON RPC protocol supporting:
  - ping
  - exec (command, cwd, env, timeout_s, stdin)
  - read_file (path)
  - write_file (path, data_b64, mode)
  - tar_extract (dest, tar_gz_b64) with strict path-traversal & symlink-escape checks
  - tar_archive (src)
  - start_proxy_tunnel (vsock_port, host_uds_path) -> local loopback HTTP -> vsock/UDS bridge
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import posixpath
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_VSOCK_PORT = 5252
VMADDR_CID_ANY = 0xFFFFFFFF
VMADDR_CID_HOST = 2
MAX_FRAME_BYTES = 128 * 1024 * 1024  # 128 MiB


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Connection closed before full frame received")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"Frame size {len(raw)} exceeds limit {MAX_FRAME_BYTES}")
    header = struct.pack("!I", len(raw))
    sock.sendall(header + raw)


def recv_frame(sock: socket.socket) -> dict[str, Any]:
    header = recv_exact(sock, 4)
    (length,) = struct.unpack("!I", header)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"Incoming frame size {length} exceeds limit {MAX_FRAME_BYTES}")
    raw = recv_exact(sock, length)
    return json.loads(raw.decode("utf-8"))


def _validate_abs_path(path: Any) -> str:
    if not isinstance(path, str) or not path.startswith("/") or "\x00" in path:
        raise ValueError("path must be a non-empty absolute path without NUL bytes")
    return path


def _normalize_tar_member(name: str) -> str:
    if "\x00" in name or "\\" in name:
        raise ValueError(f"Invalid archive member path: {name!r}")
    if name.startswith("/"):
        raise ValueError(f"Absolute archive member path not allowed: {name!r}")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal in archive member: {name!r}")
    return "/".join(parts)


def _check_tar_link(member_rel: str, linkname: str, *, is_hardlink: bool) -> None:
    if "\x00" in linkname or "\\" in linkname or linkname.startswith("/"):
        raise ValueError(f"Unsafe link target in archive: {linkname!r}")
    if is_hardlink:
        resolved = posixpath.normpath(linkname)
    else:
        parent = posixpath.dirname(member_rel)
        joined = posixpath.join(parent, linkname) if parent else linkname
        resolved = posixpath.normpath(joined)
    if resolved == ".." or resolved.startswith("../") or resolved.startswith("/"):
        raise ValueError(f"Link {member_rel!r} -> {linkname!r} escapes destination")


def _safe_extract_tar_gz(dest: str, tar_gz_bytes: bytes) -> int:
    dest_root = Path(dest).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    count = 0
    symlink_paths: set[str] = set()

    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:*") as tf:
        members = tf.getmembers()
        for member in members:
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(f"Special device/FIFO entry not allowed: {member.name!r}")
            norm_name = _normalize_tar_member(member.name)
            if not norm_name:
                continue

            parent = posixpath.dirname(norm_name)
            while parent:
                if parent in symlink_paths:
                    raise ValueError(f"Archive member {norm_name!r} traverses through symlink {parent!r}")
                parent = posixpath.dirname(parent)

            if member.issym():
                _check_tar_link(norm_name, member.linkname, is_hardlink=False)
                symlink_paths.add(norm_name)
            elif member.islnk():
                _check_tar_link(norm_name, member.linkname, is_hardlink=True)
            elif not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported tar entry type: {member.name!r}")

            target = (dest_root / norm_name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Target {norm_name!r} escapes destination")

            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"Could not read file {member.name!r}")
                with open(target, "wb") as out:
                    out.write(src.read())
                os.chmod(target, member.mode & 0o7777 or 0o644)
                count += 1
            elif member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(member.linkname, target)
                count += 1
            elif member.islnk():
                link_target = (dest_root / member.linkname).resolve()
                if link_target != dest_root and dest_root not in link_target.parents:
                    raise ValueError(f"Hardlink target {member.linkname!r} escapes destination")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.link(link_target, target)
                count += 1
    return count


def _relay_stream(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _ProxyTunnel:
    """Loopback TCP listener inside guest that forwards connections over AF_VSOCK or AF_UNIX."""

    def __init__(self, vsock_port: int, host_uds_path: str | None = None) -> None:
        self.vsock_port = vsock_port
        self.host_uds_path = host_uds_path
        self._stop_event = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self._sock.settimeout(0.5)
        self.port: int = int(self._sock.getsockname()[1])
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _open_upstream(self) -> socket.socket:
        if self.host_uds_path:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.connect(self.host_uds_path)
            return upstream
        af_vsock = getattr(socket, "AF_VSOCK", 40)
        upstream = socket.socket(af_vsock, socket.SOCK_STREAM)
        upstream.connect((VMADDR_CID_HOST, self.vsock_port))
        return upstream

    def _handle_client(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            upstream = self._open_upstream()
            t1 = threading.Thread(target=_relay_stream, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=_relay_stream, args=(upstream, client), daemon=True)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        except OSError:
            pass
        finally:
            for s in (client, upstream):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def _serve(self) -> None:
        while not self._stop_event.is_set():
            try:
                client, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(client,), daemon=True).start()

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass


class GuestAgentServer:
    """Multi-threaded RPC server for Firecracker guest environments."""

    def __init__(
        self,
        *,
        unix_socket: str | None = None,
        vsock_port: int = DEFAULT_VSOCK_PORT,
        expect_firecracker_connect: bool = False,
    ) -> None:
        self.unix_socket = unix_socket
        self.vsock_port = vsock_port
        self.expect_firecracker_connect = expect_firecracker_connect
        self._started_at = time.monotonic()
        self._stop_event = threading.Event()
        self._tunnels: list[_ProxyTunnel] = []
        self._tunnels_lock = threading.Lock()
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def bind(self) -> None:
        if self.unix_socket:
            sock_path = Path(self.unix_socket)
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
        else:
            af_vsock = getattr(socket, "AF_VSOCK", 40)
            srv = socket.socket(af_vsock, socket.SOCK_STREAM)
            srv.bind((VMADDR_CID_ANY, self.vsock_port))
        srv.listen(64)
        srv.settimeout(0.25)
        self._server_sock = srv

    def start_background(self) -> None:
        if self._server_sock is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        if self._server_sock is None:
            self.bind()
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_connection, args=(conn,), daemon=True).start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        with self._tunnels_lock:
            for tunnel in self._tunnels:
                tunnel.close()
            self._tunnels.clear()
        if self.unix_socket:
            try:
                p = Path(self.unix_socket)
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _consume_firecracker_connect(self, conn: socket.socket) -> bool:
        buf = bytearray()
        while len(buf) < 64:
            ch = conn.recv(1)
            if not ch:
                return False
            buf.extend(ch)
            if ch == b"\n":
                break
        line = buf.decode("ascii", errors="replace").strip()
        if not line.startswith("CONNECT "):
            return False
        conn.sendall(f"OK {self.vsock_port}\n".encode("ascii"))
        return True

    def _handle_connection(self, conn: socket.socket) -> None:
        try:
            if self.expect_firecracker_connect:
                if not self._consume_firecracker_connect(conn):
                    return
            while not self._stop_event.is_set():
                try:
                    req = recv_frame(conn)
                except EOFError:
                    break
                req_id = req.get("id")
                method = req.get("method")
                params = req.get("params") or {}
                try:
                    result = self._dispatch(str(method), params)
                    send_frame(conn, {"id": req_id, "ok": True, "result": result})
                except FileNotFoundError as exc:
                    send_frame(
                        conn,
                        {
                            "id": req_id,
                            "ok": False,
                            "error": {"code": "file_not_found", "message": str(exc)},
                        },
                    )
                except ValueError as exc:
                    send_frame(
                        conn,
                        {
                            "id": req_id,
                            "ok": False,
                            "error": {"code": "bad_request", "message": str(exc)},
                        },
                    )
                except Exception as exc:
                    send_frame(
                        conn,
                        {
                            "id": req_id,
                            "ok": False,
                            "error": {"code": "guest_error", "message": str(exc)},
                        },
                    )
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "ping":
            return {
                "ok": True,
                "pid": os.getpid(),
                "uptime_s": round(time.monotonic() - self._started_at, 3),
            }
        if method == "exec":
            return self._handle_exec(params)
        if method == "read_file":
            path = _validate_abs_path(params.get("path"))
            p = Path(path)
            if not p.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            return {"data_b64": base64.b64encode(p.read_bytes()).decode("ascii")}
        if method == "write_file":
            path = _validate_abs_path(params.get("path"))
            data_b64 = params.get("data_b64", "")
            raw = base64.b64decode(data_b64)
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
            mode = params.get("mode")
            if isinstance(mode, int):
                os.chmod(p, mode & 0o7777)
            return {"ok": True, "bytes": len(raw)}
        if method == "tar_extract":
            dest = _validate_abs_path(params.get("dest"))
            raw = base64.b64decode(params.get("tar_gz_b64", ""))
            count = _safe_extract_tar_gz(dest, raw)
            return {"ok": True, "files": count}
        if method == "tar_archive":
            src = _validate_abs_path(params.get("src"))
            src_path = Path(src)
            if not src_path.exists():
                raise FileNotFoundError(f"Source path not found: {src}")
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                if src_path.is_file():
                    tf.add(src_path, arcname=src_path.name)
                else:
                    for item in sorted(src_path.iterdir()):
                        tf.add(item, arcname=item.name)
            return {"tar_gz_b64": base64.b64encode(buf.getvalue()).decode("ascii")}
        if method == "start_proxy_tunnel":
            vsock_port = int(params.get("vsock_port", 5253))
            host_uds_path = params.get("host_uds_path")
            tunnel = _ProxyTunnel(vsock_port=vsock_port, host_uds_path=host_uds_path)
            with self._tunnels_lock:
                self._tunnels.append(tunnel)
            return {"port": tunnel.port, "url": f"http://127.0.0.1:{tunnel.port}"}
        raise ValueError(f"Unknown RPC method: {method!r}")

    def _handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        command = params.get("command")
        if isinstance(command, str):
            argv = ["sh", "-c", command]
        elif isinstance(command, list) and command:
            argv = [str(x) for x in command]
        else:
            raise ValueError("exec requires non-empty command string or list")

        cwd = params.get("cwd")
        if cwd is not None:
            cwd = _validate_abs_path(cwd)
        timeout_s = float(params.get("timeout_s", 60.0))
        extra_env = params.get("env") or {}
        stdin_str = params.get("stdin")

        env = os.environ.copy()
        for k, v in extra_env.items():
            env[str(k)] = str(v)

        start = time.monotonic()
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE if stdin_str is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = proc.communicate(
                input=stdin_str.encode("utf-8") if stdin_str is not None else None,
                timeout=timeout_s,
            )
            exit_code = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            stdout_b, stderr_b = proc.communicate()
            exit_code = 124

        duration_s = round(time.monotonic() - start, 4)
        return {
            "exit_code": exit_code,
            "stdout": stdout_b.decode("utf-8", errors="replace"),
            "stderr": stderr_b.decode("utf-8", errors="replace"),
            "duration_s": duration_s,
            "timed_out": timed_out,
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="grad-sandboxd Firecracker guest agent")
    parser.add_argument("--unix-socket", default=os.environ.get("GRAD_GUEST_UNIX_SOCKET"))
    parser.add_argument(
        "--vsock-port",
        type=int,
        default=int(os.environ.get("GRAD_GUEST_VSOCK_PORT", str(DEFAULT_VSOCK_PORT))),
    )
    parser.add_argument(
        "--expect-connect",
        action="store_true",
        help="Expect Firecracker 'CONNECT <port>\\n' handshake on Unix socket",
    )
    args = parser.parse_args(argv)

    server = GuestAgentServer(
        unix_socket=args.unix_socket,
        vsock_port=args.vsock_port,
        expect_firecracker_connect=args.expect_connect,
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        server.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    server.bind()
    server.serve_forever()


if __name__ == "__main__":
    main()
