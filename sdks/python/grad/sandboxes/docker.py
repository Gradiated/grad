"""Local Docker & Docker Compose sandbox provider (zero third-party Python dependencies)."""

from __future__ import annotations

import hashlib
import io
import os
import posixpath
import re
import shutil
import socket
import struct
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.parse
import uuid
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import (
    ExecResult,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    pack_directory_tar,
    resolve_dockerfile_context,
    unpack_tar_safe,
    validate_remote_path,
)

__all__ = ["DockerProvider", "DockerSandbox"]

_BRIDGE_FRAME_HEADER = struct.Struct("!IBI")  # conn_id (u32), kind (u8), length (u32)
_FRAME_OPEN = 1
_FRAME_DATA = 2
_FRAME_CLOSE = 3

# Runs inside the container over `docker exec -i` so even `--network=none` containers can reach
# ONLY the single host loopback proxy URL exposed via `sandbox.expose_proxy(...)`.
_CONTAINER_BRIDGE_SCRIPT = r"""
import socket, struct, sys, threading

HDR = struct.Struct("!IBI")
OPEN, DATA, CLOSE = 1, 2, 3
out_lock = threading.Lock()
conns = {}
conns_lock = threading.Lock()
next_id = 1
stdin_buf = sys.stdin.buffer
stdout_buf = sys.stdout.buffer

def send_frame(cid, kind, payload=b""):
    with out_lock:
        try:
            stdout_buf.write(HDR.pack(cid, kind, len(payload)))
            if payload:
                stdout_buf.write(payload)
            stdout_buf.flush()
        except Exception:
            pass

def read_exact(n):
    chunks = []
    rem = n
    while rem > 0:
        chunk = stdin_buf.read(rem)
        if not chunk:
            return None
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)

def handle_client(cid, sock):
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            send_frame(cid, DATA, data)
    except Exception:
        pass
    finally:
        with conns_lock:
            conns.pop(cid, None)
        try:
            sock.close()
        except Exception:
            pass
        send_frame(cid, CLOSE)

def host_reader():
    while True:
        hdr = read_exact(HDR.size)
        if hdr is None:
            break
        cid, kind, length = HDR.unpack(hdr)
        payload = read_exact(length) if length else b""
        if payload is None:
            break
        with conns_lock:
            sock = conns.get(cid)
        if kind == DATA and sock is not None:
            try:
                sock.sendall(payload)
            except Exception:
                with conns_lock:
                    conns.pop(cid, None)
                try:
                    sock.close()
                except Exception:
                    pass
                send_frame(cid, CLOSE)
        elif kind == CLOSE and sock is not None:
            with conns_lock:
                conns.pop(cid, None)
            try:
                sock.close()
            except Exception:
                pass
    with conns_lock:
        for sock in list(conns.values()):
            try:
                sock.close()
            except Exception:
                pass
        conns.clear()

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
srv.listen(64)
port = srv.getsockname()[1]
sys.stderr.write(f"READY {port}\n")
sys.stderr.flush()

threading.Thread(target=host_reader, daemon=True).start()
try:
    while True:
        client, _ = srv.accept()
        with conns_lock:
            cid = next_id
            next_id += 1
            conns[cid] = client
        send_frame(cid, OPEN)
        threading.Thread(target=handle_client, args=(cid, client), daemon=True).start()
except Exception:
    pass
finally:
    try:
        srv.close()
    except Exception:
        pass
"""

_HAS_TOP_LEVEL_NETWORKS_RE = re.compile(r"""^(['"]?)networks\1\s*:""", re.MULTILINE)


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    lower = host.lower().strip("[]")
    return lower in ("localhost", "127.0.0.1", "::1") or lower.startswith("127.")


def _hash_build_context(context_dir: Path, dockerfile_rel: str) -> str:
    """Compute a deterministic content hash for a Docker build context."""
    hasher = hashlib.sha256()
    hasher.update(dockerfile_rel.encode("utf-8"))
    hasher.update(b"\x00")
    root = context_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root)
        for name in filenames:
            entry = cur / name
            rel = (rel_dir / name).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            if entry.is_symlink():
                hasher.update(b"L")
                hasher.update(os.readlink(entry).encode("utf-8"))
                hasher.update(b"\x00")
                continue
            if not entry.is_file():
                continue
            st = entry.stat()
            hasher.update(f"F:{st.st_mode & 0o777:o}:{st.st_size}:".encode("ascii"))
            with entry.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    hasher.update(chunk)
            hasher.update(b"\x00")
    return hasher.hexdigest()


class _ExecProxyBridge:
    """Host side of the multiplexed stdio-to-TCP proxy tunnel over ``docker exec -i``."""

    def __init__(
        self,
        docker_bin: str,
        container_id: str,
        target_host: str,
        target_port: int,
        target_path: str,
    ) -> None:
        self._target_host = target_host
        self._target_port = target_port
        self._conns: dict[int, socket.socket] = {}
        self._conns_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._closed = False

        self._proc = subprocess.Popen(
            [docker_bin, "exec", "-i", container_id, "python3", "-u", "-c", _CONTAINER_BRIDGE_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None

        ready_line = self._read_ready_line(timeout_s=10.0)
        if not ready_line or not ready_line.startswith("READY "):
            self.close()
            raise SandboxError(
                f"Failed to start sandbox proxy bridge inside container {container_id}: {ready_line!r}",
                code="proxy_bridge_failed",
            )
        self.container_port = int(ready_line.split()[1])
        self.sandbox_url = f"http://127.0.0.1:{self.container_port}{target_path}"

        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"grad-sbx-proxy-{container_id[:8]}",
            daemon=True,
        )
        self._reader_thread.start()

    def _read_ready_line(self, *, timeout_s: float) -> str:
        assert self._proc.stderr is not None
        result: list[str] = []

        def _read() -> None:
            assert self._proc.stderr is not None
            raw = self._proc.stderr.readline()
            result.append(raw.decode("utf-8", errors="replace").strip())

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        return result[0] if result else ""

    def _send_frame(self, cid: int, kind: int, payload: bytes = b"") -> None:
        if self._closed or self._proc.stdin is None:
            return
        with self._write_lock:
            try:
                self._proc.stdin.write(_BRIDGE_FRAME_HEADER.pack(cid, kind, len(payload)))
                if payload:
                    self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError:
                pass

    def _read_exact(self, n: int) -> bytes | None:
        assert self._proc.stdout is not None
        chunks: list[bytes] = []
        rem = n
        while rem > 0:
            chunk = self._proc.stdout.read(rem)
            if not chunk:
                return None
            chunks.append(chunk)
            rem -= len(chunk)
        return b"".join(chunks)

    def _pipe_target_to_container(self, cid: int, sock: socket.socket) -> None:
        try:
            while not self._closed:
                data = sock.recv(65536)
                if not data:
                    break
                self._send_frame(cid, _FRAME_DATA, data)
        except OSError:
            pass
        finally:
            with self._conns_lock:
                self._conns.pop(cid, None)
            try:
                sock.close()
            except OSError:
                pass
            self._send_frame(cid, _FRAME_CLOSE)

    def _read_loop(self) -> None:
        try:
            while not self._closed:
                hdr = self._read_exact(_BRIDGE_FRAME_HEADER.size)
                if hdr is None:
                    break
                cid, kind, length = _BRIDGE_FRAME_HEADER.unpack(hdr)
                payload = self._read_exact(length) if length else b""
                if payload is None:
                    break
                if kind == _FRAME_OPEN:
                    try:
                        sock = socket.create_connection((self._target_host, self._target_port), timeout=15.0)
                        sock.settimeout(None)
                    except OSError:
                        self._send_frame(cid, _FRAME_CLOSE)
                        continue
                    with self._conns_lock:
                        self._conns[cid] = sock
                    threading.Thread(
                        target=self._pipe_target_to_container,
                        args=(cid, sock),
                        daemon=True,
                    ).start()
                elif kind == _FRAME_DATA:
                    with self._conns_lock:
                        sock_opt = self._conns.get(cid)
                    if sock_opt is not None:
                        try:
                            sock_opt.sendall(payload)
                        except OSError:
                            with self._conns_lock:
                                self._conns.pop(cid, None)
                            try:
                                sock_opt.close()
                            except OSError:
                                pass
                            self._send_frame(cid, _FRAME_CLOSE)
                elif kind == _FRAME_CLOSE:
                    with self._conns_lock:
                        sock_opt = self._conns.pop(cid, None)
                    if sock_opt is not None:
                        try:
                            sock_opt.close()
                        except OSError:
                            pass
        finally:
            self._close_sockets()

    def _close_sockets(self) -> None:
        with self._conns_lock:
            sockets = list(self._conns.values())
            self._conns.clear()
        for sock in sockets:
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_sockets()
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=1.5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._proc.kill()
                self._proc.wait(timeout=1.5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        reader = getattr(self, "_reader_thread", None)
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.5)
        for stream in (self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass


class DockerSandbox(Sandbox):
    """A live local Docker container or Docker Compose stack."""

    provider_name = "docker"

    def __init__(
        self,
        *,
        sandbox_id: str,
        container_id: str,
        spec: SandboxSpec,
        docker_bin: str = "docker",
        compose_project: str | None = None,
        compose_files: Sequence[str] = (),
        temp_dir: Path | None = None,
    ) -> None:
        self.id = sandbox_id
        self.container_id = container_id
        self.spec = spec
        self._docker_bin = docker_bin
        self._compose_project = compose_project
        self._compose_files = list(compose_files)
        self._temp_dir = temp_dir
        self._bridges: list[_ExecProxyBridge] = []
        self._close_lock = threading.Lock()
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise SandboxError(f"Sandbox {self.id} is already closed.", code="sandbox_closed")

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
        cmd: list[str] = [self._docker_bin, "exec"]
        if stdin is not None:
            cmd.append("-i")
        effective_cwd = cwd if cwd is not None else self.spec.workdir
        if effective_cwd:
            cmd.extend(["-w", effective_cwd])
        if env:
            for k, v in env.items():
                cmd.extend(["-e", f"{k}={v}"])
        cmd.append(self.container_id)
        if isinstance(command, str):
            cmd.extend(["/bin/sh", "-c", command])
        else:
            args = [str(part) for part in command]
            if not args:
                raise SandboxError("Command sequence must not be empty.", code="invalid_command")
            cmd.extend(args)

        stdin_bytes: bytes | None = None
        if stdin is not None:
            stdin_bytes = stdin.encode("utf-8") if isinstance(stdin, str) else bytes(stdin)

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_bytes,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
            duration = time.monotonic() - start
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout.decode("utf-8", errors="replace"),
                stderr=proc.stderr.decode("utf-8", errors="replace"),
                duration_s=duration,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            stdout_raw = exc.stdout if isinstance(exc.stdout, bytes) else (exc.stdout.encode("utf-8") if isinstance(exc.stdout, str) else b"")
            stderr_raw = exc.stderr if isinstance(exc.stderr, bytes) else (exc.stderr.encode("utf-8") if isinstance(exc.stderr, str) else b"")
            return ExecResult(
                exit_code=-1,
                stdout=stdout_raw.decode("utf-8", errors="replace"),
                stderr=stderr_raw.decode("utf-8", errors="replace"),
                duration_s=duration,
                timed_out=True,
            )
        except OSError as exc:
            raise SandboxError(f"Failed to execute docker exec: {exc}", code="docker_error") from exc

    def _resolve_container_path(self, path: str) -> str:
        clean = validate_remote_path(path)
        if clean.startswith("/"):
            return posixpath.normpath(clean)
        return posixpath.normpath(posixpath.join(self.spec.workdir, clean))

    def read_file(self, path: str) -> bytes:
        self._check_open()
        remote = self._resolve_container_path(path)
        proc = subprocess.run(
            [self._docker_bin, "cp", "-L", f"{self.container_id}:{remote}", "-"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            code = "file_not_found" if ("No such" in err or "Could not find" in err) else "read_file_failed"
            raise SandboxError(f"Failed to read {remote} from sandbox {self.id}: {err}", code=code)
        try:
            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tar:
                for member in tar.getmembers():
                    if member.isfile():
                        extracted = tar.extractfile(member)
                        return b"" if extracted is None else extracted.read()
        except tarfile.TarError as exc:
            raise SandboxError(f"Failed to decode file archive for {remote}: {exc}", code="read_file_failed") from exc
        raise SandboxError(f"Path {remote} in sandbox {self.id} is not a regular file.", code="read_file_failed")

    def write_file(self, path: str, data: bytes | str) -> None:
        self._check_open()
        remote = self._resolve_container_path(path)
        payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        parent = posixpath.dirname(remote) or "/"
        name = posixpath.basename(remote)
        if not name or name in (".", ".."):
            raise SandboxError(f"Invalid target file path: {path!r}.", code="invalid_path")

        if parent != "/":
            mk = self.exec(["mkdir", "-p", parent], cwd="/", timeout_s=30.0)
            if not mk.ok:
                raise SandboxError(f"Failed to create parent directory {parent}: {mk.stderr}", code="write_file_failed")

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))

        proc = subprocess.run(
            [self._docker_bin, "cp", "-", f"{self.container_id}:{parent}"],
            input=buf.getvalue(),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to write {remote} in sandbox {self.id}: {err}", code="write_file_failed")

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        self._check_open()
        remote = self._resolve_container_path(remote_dir)
        tar_bytes = pack_directory_tar(local_dir)
        mk = self.exec(["mkdir", "-p", remote], cwd="/", timeout_s=30.0)
        if not mk.ok:
            raise SandboxError(f"Failed to create remote directory {remote}: {mk.stderr}", code="upload_failed")
        proc = subprocess.run(
            [self._docker_bin, "cp", "-", f"{self.container_id}:{remote}"],
            input=tar_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to upload directory to {remote}: {err}", code="upload_failed")

    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        self._check_open()
        remote = self._resolve_container_path(remote_dir)
        proc = subprocess.run(
            [self._docker_bin, "cp", "-L", f"{self.container_id}:{remote}/.", "-"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to download directory {remote}: {err}", code="download_failed")
        unpack_tar_safe(proc.stdout, local_dir)

    def snapshot(self, name: str | None = None) -> str:
        self._check_open()
        tag = name or f"grad-sbx-snap:{uuid.uuid4().hex[:12]}"
        proc = subprocess.run(
            [self._docker_bin, "commit", self.container_id, tag],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to snapshot sandbox {self.id}: {err}", code="snapshot_failed")
        return tag

    def expose_proxy(self, target_url: str, *, token: str | None = None) -> str:
        """Expose a host HTTP proxy URL to processes inside the container.

        For loopback targets or ``network="none"`` containers, starts a multiplexed
        TCP-over-``docker exec -i`` bridge so the container can reach ONLY ``target_url``
        on its own ``127.0.0.1`` loopback without any external network access.
        """
        del token  # Auth token is forwarded by callers via HTTP headers / env vars.
        self._check_open()
        parsed = urllib.parse.urlsplit(target_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise SandboxError(f"expose_proxy requires an http(s) URL, got {target_url!r}.", code="invalid_proxy_url")

        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path.rstrip("/")

        # Non-loopback URL when full egress is allowed can be used directly.
        if self.spec.network == "full" and not _is_loopback_host(host):
            return target_url.rstrip("/")

        try:
            bridge = _ExecProxyBridge(
                self._docker_bin,
                self.container_id,
                target_host=host,
                target_port=port,
                target_path=path,
            )
            self._bridges.append(bridge)
            return bridge.sandbox_url
        except SandboxError:
            if self.spec.network != "none" and _is_loopback_host(host):
                return f"{parsed.scheme}://host.docker.internal:{port}{path}"
            raise

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        for bridge in self._bridges:
            bridge.close()
        self._bridges.clear()

        try:
            if self._compose_project is not None:
                cmd = [self._docker_bin, "compose", "-p", self._compose_project]
                for cf in self._compose_files:
                    cmd.extend(["-f", cf])
                cmd.extend(["down", "-v", "--remove-orphans"])
                subprocess.run(cmd, capture_output=True, check=False, timeout=60.0)
            else:
                subprocess.run(
                    [self._docker_bin, "rm", "-f", self.container_id],
                    capture_output=True,
                    check=False,
                    timeout=30.0,
                )
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if self._temp_dir is not None:
                shutil.rmtree(self._temp_dir, ignore_errors=True)
                self._temp_dir = None


class DockerProvider(SandboxProvider):
    """Provisions isolated sandboxes using the local ``docker`` and ``docker compose`` CLI."""

    name = "docker"
    supports_compose = True
    supports_snapshots = True

    def __init__(self, *, docker_bin: str = "docker", pids_limit: int = 512) -> None:
        self.docker_bin = docker_bin
        self.pids_limit = pids_limit
        self._build_locks_guard = threading.Lock()
        self._build_locks: dict[str, threading.Lock] = {}
        self._built_tags: set[str] = set()

    def _tag_lock(self, tag: str) -> threading.Lock:
        with self._build_locks_guard:
            lock = self._build_locks.get(tag)
            if lock is None:
                lock = threading.Lock()
                self._build_locks[tag] = lock
            return lock

    def _ensure_built_image(self, dockerfile: str | Path) -> str:
        context_dir, dockerfile_rel = resolve_dockerfile_context(dockerfile)
        digest = _hash_build_context(context_dir, dockerfile_rel)
        tag = f"grad-sbx:{digest[:16]}"

        lock = self._tag_lock(tag)
        with lock:
            if tag in self._built_tags:
                return tag
            inspect_proc = subprocess.run(
                [self.docker_bin, "image", "inspect", tag],
                capture_output=True,
                check=False,
            )
            if inspect_proc.returncode == 0:
                self._built_tags.add(tag)
                return tag

            dockerfile_abs = str(context_dir / dockerfile_rel)
            build_proc = subprocess.run(
                [self.docker_bin, "build", "-t", tag, "-f", dockerfile_abs, str(context_dir)],
                capture_output=True,
                check=False,
            )
            if build_proc.returncode != 0:
                err = build_proc.stderr.decode("utf-8", errors="replace").strip()
                out = build_proc.stdout.decode("utf-8", errors="replace").strip()
                detail = err or out or "unknown docker build error"
                raise SandboxError(f"docker build failed for {dockerfile}: {detail}", code="docker_build_failed")
            self._built_tags.add(tag)
            return tag

    def create(
        self,
        spec: SandboxSpec,
        *,
        rollout_id: str | None = None,
        ttl_s: float | None = None,
    ) -> DockerSandbox:
        del ttl_s  # Local containers live until close() or reap_orphans().
        spec.validate_source()
        if spec.is_compose:
            return self._create_compose(spec, rollout_id=rollout_id)
        return self._create_single(spec, rollout_id=rollout_id)

    def _create_single(self, spec: SandboxSpec, *, rollout_id: str | None) -> DockerSandbox:
        if spec.snapshot_id is not None:
            image = spec.snapshot_id
        elif spec.dockerfile is not None:
            image = self._ensure_built_image(spec.dockerfile)
        elif spec.image is not None:
            image = spec.image
        else:
            raise SandboxError("DockerProvider requires image, dockerfile, or snapshot_id.", code="invalid_spec")

        short_id = uuid.uuid4().hex[:12]
        sandbox_id = f"sbx_{short_id}"
        container_name = f"grad-sbx-{short_id}"
        now_ts = str(int(time.time()))

        cmd: list[str] = [
            self.docker_bin,
            "run",
            "-d",
            "--name",
            container_name,
            "--label",
            "grad.sandbox=1",
            "--label",
            f"grad.sandbox.id={sandbox_id}",
            "--label",
            f"grad.created_at={now_ts}",
            "--cpus",
            f"{spec.cpu:g}",
            "--memory",
            f"{spec.memory_mb}m",
            "--pids-limit",
            str(self.pids_limit),
            "--workdir",
            spec.workdir,
        ]
        if rollout_id:
            cmd.extend(["--label", f"grad.rollout_id={rollout_id}"])
        for k, v in spec.labels.items():
            cmd.extend(["--label", f"{k}={v}"])

        if spec.network == "none":
            cmd.extend(["--network", "none"])
        else:
            cmd.extend(["--add-host", "host.docker.internal:host-gateway"])

        if spec.gpu > 0:
            cmd.extend(["--gpus", "all"])

        for k, v in spec.env.items():
            cmd.extend(["-e", f"{k}={v}"])

        cmd.extend(["--entrypoint", "", image, "/bin/sh", "-c", "tail -f /dev/null"])

        try:
            proc = subprocess.run(cmd, capture_output=True, check=False)
        except OSError as exc:
            raise SandboxError(f"Failed to invoke {self.docker_bin}: {exc}", code="docker_unavailable") from exc

        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"docker run failed for image {image!r}: {err}", code="docker_run_failed")

        container_id = proc.stdout.decode("utf-8", errors="replace").strip() or container_name
        return DockerSandbox(
            sandbox_id=sandbox_id,
            container_id=container_id,
            spec=spec,
            docker_bin=self.docker_bin,
        )

    def _create_compose(self, spec: SandboxSpec, *, rollout_id: str | None) -> DockerSandbox:
        del rollout_id
        short_id = uuid.uuid4().hex[:12]
        sandbox_id = f"sbx_{short_id}"
        project = f"grad-sbx-{short_id}"
        temp_dir: Path | None = None
        compose_files: list[str] = []

        if spec.compose_yaml is not None:
            temp_dir = Path(tempfile.mkdtemp(prefix=f"{project}-"))
            compose_path = temp_dir / "docker-compose.yaml"
            compose_path.write_text(spec.compose_yaml, encoding="utf-8")
            compose_text = spec.compose_yaml
            compose_files.append(str(compose_path))
        else:
            assert spec.compose_file is not None
            compose_path = Path(spec.compose_file).expanduser().resolve()
            if not compose_path.is_file():
                raise SandboxError(f"Compose file does not exist: {compose_path}", code="invalid_spec")
            compose_text = compose_path.read_text(encoding="utf-8")
            compose_files.append(str(compose_path))

        primary = spec.primary_service or spec.resolved_primary_service()
        if not primary:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise SandboxError(
                "Could not detect primary_service from Compose YAML; pass primary_service= explicitly.",
                code="invalid_spec",
            )

        if spec.network == "none":
            if _HAS_TOP_LEVEL_NETWORKS_RE.search(compose_text):
                warnings.warn(
                    "Compose file defines custom networks; network='none' cannot override custom Compose networks.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                if temp_dir is None:
                    temp_dir = Path(tempfile.mkdtemp(prefix=f"{project}-"))
                override_path = temp_dir / "grad-network-override.yaml"
                override_path.write_text("networks:\n  default:\n    internal: true\n", encoding="utf-8")
                compose_files.append(str(override_path))

        up_cmd = [self.docker_bin, "compose", "-p", project]
        for cf in compose_files:
            up_cmd.extend(["-f", cf])
        wait_timeout = max(10, int(min(spec.timeout_s, 300.0)))
        up_cmd.extend(["up", "-d", "--wait", "--wait-timeout", str(wait_timeout)])

        compose_env = os.environ.copy()
        compose_env.update(spec.env)

        try:
            up_proc = subprocess.run(up_cmd, capture_output=True, env=compose_env, check=False)
            if up_proc.returncode != 0:
                err = up_proc.stderr.decode("utf-8", errors="replace").strip()
                out = up_proc.stdout.decode("utf-8", errors="replace").strip()
                self._teardown_compose(project, compose_files, temp_dir)
                raise SandboxError(
                    f"docker compose up failed for project {project}: {err or out}",
                    code="docker_compose_failed",
                )

            ps_cmd = [self.docker_bin, "compose", "-p", project]
            for cf in compose_files:
                ps_cmd.extend(["-f", cf])
            ps_cmd.extend(["ps", "-q", primary])
            ps_proc = subprocess.run(ps_cmd, capture_output=True, check=False)
            container_ids = [line.strip() for line in ps_proc.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]
            if ps_proc.returncode != 0 or not container_ids:
                err = ps_proc.stderr.decode("utf-8", errors="replace").strip()
                self._teardown_compose(project, compose_files, temp_dir)
                raise SandboxError(
                    f"Could not find running container for Compose primary_service {primary!r}: {err}",
                    code="docker_compose_failed",
                )

            return DockerSandbox(
                sandbox_id=sandbox_id,
                container_id=container_ids[0],
                spec=spec,
                docker_bin=self.docker_bin,
                compose_project=project,
                compose_files=compose_files,
                temp_dir=temp_dir,
            )
        except SandboxError:
            raise
        except OSError as exc:
            self._teardown_compose(project, compose_files, temp_dir)
            raise SandboxError(f"Failed to invoke docker compose: {exc}", code="docker_unavailable") from exc

    def _teardown_compose(self, project: str, compose_files: Sequence[str], temp_dir: Path | None) -> None:
        cmd = [self.docker_bin, "compose", "-p", project]
        for cf in compose_files:
            cmd.extend(["-f", cf])
        cmd.extend(["down", "-v", "--remove-orphans"])
        try:
            subprocess.run(cmd, capture_output=True, check=False, timeout=60.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)

    def reap_orphans(self, *, max_age_s: float = 3600.0, now: float | None = None) -> list[str]:
        """Remove leaked ``grad.sandbox=1`` containers and ``grad-sbx-*`` Compose stacks older than ``max_age_s``."""
        current = time.time() if now is None else now
        removed: list[str] = []

        # 1. Single-container sandboxes labelled grad.sandbox=1
        ps = subprocess.run(
            [
                self.docker_bin,
                "ps",
                "-a",
                "--filter",
                "label=grad.sandbox=1",
                "--format",
                "{{.ID}}\t{{.Label \"grad.created_at\"}}",
            ],
            capture_output=True,
            check=False,
        )
        if ps.returncode == 0:
            for line in ps.stdout.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t", 1)
                cid = parts[0].strip()
                created_raw = parts[1].strip() if len(parts) > 1 else ""
                try:
                    created_ts = float(created_raw)
                except ValueError:
                    created_ts = 0.0
                if current - created_ts >= max_age_s:
                    rm = subprocess.run([self.docker_bin, "rm", "-f", cid], capture_output=True, check=False)
                    if rm.returncode == 0:
                        removed.append(cid)

        # 2. Compose projects created by DockerProvider (grad-sbx-*)
        comp_ps = subprocess.run(
            [
                self.docker_bin,
                "ps",
                "-a",
                "--filter",
                "label=com.docker.compose.project",
                "--format",
                "{{.ID}}\t{{.Label \"com.docker.compose.project\"}}\t{{.CreatedAt}}",
            ],
            capture_output=True,
            check=False,
        )
        if comp_ps.returncode == 0:
            stale_projects: set[str] = set()
            for line in comp_ps.stdout.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                cid, proj = parts[0].strip(), parts[1].strip()
                if not proj.startswith("grad-sbx-"):
                    continue
                insp = subprocess.run(
                    [self.docker_bin, "inspect", "--format", "{{.State.StartedAt}}", cid],
                    capture_output=True,
                    check=False,
                )
                age_ok = max_age_s <= 0
                if not age_ok and insp.returncode == 0:
                    ts_str = insp.stdout.decode("utf-8", errors="replace").strip()
                    age_ok = _iso_age_exceeds(ts_str, max_age_s, current)
                if age_ok:
                    stale_projects.add(proj)
            for proj in sorted(stale_projects):
                down = subprocess.run(
                    [self.docker_bin, "compose", "-p", proj, "down", "-v", "--remove-orphans"],
                    capture_output=True,
                    check=False,
                )
                if down.returncode == 0:
                    removed.append(proj)

        return removed


def _iso_age_exceeds(timestamp: str, max_age_s: float, now: float) -> bool:
    if not timestamp or timestamp.startswith("0001-"):
        return True
    from datetime import datetime

    normalized = re.sub(r"\.\d+Z$", "+00:00", timestamp.replace("Z", "+00:00"))
    try:
        dt = datetime.fromisoformat(normalized)
        return (now - dt.timestamp()) >= max_age_s
    except ValueError:
        return False
