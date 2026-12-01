"""Docker single-container and Docker Compose multi-service sandbox driver."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import logging
import os
import posixpath
import re
import shutil
import struct
import tarfile
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

from ..archive import safe_extract_tar_gz, single_file_tar, validate_tar_gz
from ..models import (
    ExecRequest,
    ExecResponse,
    FileNotFoundSandboxError,
    InvalidArchiveError,
    InvalidPathError,
    SandboxError,
    SandboxHandle,
    SandboxSpec,
    SnapshotInfo,
    SnapshotNotFoundError,
    validate_abs_path,
)
from . import SandboxDriver

if TYPE_CHECKING:
    from ..proxy import ProxyManager, ProxyRoute

logger = logging.getLogger(__name__)


@dataclass
class CommandResult:
    returncode: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    duration_s: float = 0.0


CommandRunner = Callable[
    [list[str], bytes | None, float | None, str | None],
    Awaitable[CommandResult],
]


async def default_command_runner(
    cmd: list[str],
    stdin_bytes: bytes | None = None,
    timeout_s: float | None = None,
    cwd: str | None = None,
) -> CommandResult:
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    timed_out = False
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout_s,
        )
        rc = int(proc.returncode or 0)
    except asyncio.TimeoutError:
        timed_out = True
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        stdout_b, stderr_b = await proc.communicate()
        rc = 124
    except asyncio.CancelledError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await proc.wait()
        except Exception:
            pass
        raise

    return CommandResult(
        returncode=rc,
        stdout=stdout_b,
        stderr=stderr_b,
        timed_out=timed_out,
        duration_s=round(time.monotonic() - start, 4),
    )


def _sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in value).lower()


_DISALLOWED_COMPOSE_SCALAR_DIRECTIVES: tuple[str, ...] = (
    "network_mode",
    "pid",
    "ipc",
    "uts",
    "userns_mode",
    "cgroup_parent",
)
_DISALLOWED_COMPOSE_COLLECTION_DIRECTIVES: tuple[str, ...] = (
    "cap_add",
    "devices",
    "device_cgroup_rules",
    "security_opt",
    "sysctls",
)
_NAMED_VOLUME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_named_volume(source: str) -> bool:
    return bool(
        _NAMED_VOLUME_RE.match(source)
        and ".." not in source
        and "/" not in source
        and "\\" not in source
    )


def _validate_relative_bind_source(
    svc_name: str, source: str, project_dir: Path | None
) -> None:
    if (
        not source
        or "\x00" in source
        or source.startswith("/")
        or source.startswith("~")
        or source.startswith("\\")
        or "\\" in source
        or "$" in source
        or _WINDOWS_DRIVE_RE.match(source)
    ):
        raise SandboxError(
            "unsafe_compose_spec",
            f"Compose service {svc_name!r} uses disallowed host bind mount {source!r} in 'volumes'",
            422,
        )
    parts = PurePosixPath(source).parts
    if not parts or any(part == ".." for part in parts):
        raise SandboxError(
            "unsafe_compose_spec",
            f"Compose service {svc_name!r} uses path-escaping bind mount {source!r} in 'volumes'",
            422,
        )
    if project_dir is not None:
        root = project_dir.resolve()
        candidate = (root / source).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise SandboxError(
                "unsafe_compose_spec",
                f"Compose service {svc_name!r} bind mount {source!r} in 'volumes' escapes project directory",
                422,
            ) from exc


def _validate_compose_volumes(
    svc_name: str, volumes: Any, project_dir: Path | None
) -> None:
    if not isinstance(volumes, list):
        raise SandboxError(
            "unsafe_compose_spec",
            f"Compose service {svc_name!r} has invalid 'volumes' specification",
            422,
        )
    for entry in volumes:
        if isinstance(entry, str):
            raw = entry.strip()
            if _WINDOWS_DRIVE_RE.match(raw):
                raise SandboxError(
                    "unsafe_compose_spec",
                    f"Compose service {svc_name!r} uses disallowed host bind mount {raw!r} in 'volumes'",
                    422,
                )
            if ":" not in raw:
                continue
            source = raw.split(":", 1)[0].strip()
            if not source:
                raise SandboxError(
                    "unsafe_compose_spec",
                    f"Compose service {svc_name!r} has empty source in 'volumes' entry {raw!r}",
                    422,
                )
            if _is_named_volume(source):
                if project_dir is not None and (project_dir / source).is_symlink():
                    _validate_relative_bind_source(svc_name, source, project_dir)
                continue
            _validate_relative_bind_source(svc_name, source, project_dir)
        elif isinstance(entry, dict):
            vol_type = str(entry.get("type") or "volume").strip().lower()
            source_val = entry.get("source")
            if vol_type == "tmpfs":
                continue
            if vol_type == "volume":
                if source_val is not None:
                    src_str = str(source_val).strip()
                    if not _is_named_volume(src_str):
                        raise SandboxError(
                            "unsafe_compose_spec",
                            f"Compose service {svc_name!r} uses invalid named volume {src_str!r} in 'volumes'",
                            422,
                        )
                continue
            if vol_type == "bind":
                if not isinstance(source_val, str) or not source_val.strip():
                    raise SandboxError(
                        "unsafe_compose_spec",
                        f"Compose service {svc_name!r} uses 'type: bind' in 'volumes' without a safe relative source",
                        422,
                    )
                _validate_relative_bind_source(svc_name, source_val.strip(), project_dir)
                continue
            raise SandboxError(
                "unsafe_compose_spec",
                f"Compose service {svc_name!r} uses disallowed volume type {vol_type!r} in 'volumes'",
                422,
            )
        else:
            raise SandboxError(
                "unsafe_compose_spec",
                f"Compose service {svc_name!r} has unsupported entry in 'volumes'",
                422,
            )


def validate_compose_yaml(
    compose_yaml: str,
    *,
    project_dir: Path | None = None,
    allow_ports: bool = False,
) -> list[str]:
    """Parse and strictly sanitize a Docker Compose YAML document.

    Rejects host-escape directives, host port publishing (when ``allow_ports=False``),
    and host-path bind mounts outside ``project_dir`` with HTTP 422 ``unsafe_compose_spec``.
    """
    try:
        parsed = yaml.safe_load(compose_yaml)
    except yaml.YAMLError as exc:
        raise SandboxError("invalid_spec", f"Invalid compose_yaml: {exc}", 400) from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("services"), dict):
        raise SandboxError("invalid_spec", "compose_yaml must define a 'services' mapping", 400)
    raw_services = parsed["services"]
    if not raw_services:
        raise SandboxError("invalid_spec", "compose_yaml must define at least one service", 400)

    top_volumes = parsed.get("volumes")
    if isinstance(top_volumes, dict):
        for vol_name, vol_cfg in top_volumes.items():
            if not isinstance(vol_cfg, dict):
                continue
            driver_opts = vol_cfg.get("driver_opts")
            if isinstance(driver_opts, dict):
                opt_o = str(driver_opts.get("o") or "").lower()
                if "device" in driver_opts or "bind" in opt_o:
                    raise SandboxError(
                        "unsafe_compose_spec",
                        f"Top-level volume {vol_name!r} uses disallowed bind 'driver_opts' in 'volumes'",
                        422,
                    )

    services: list[str] = []
    for raw_name, svc_cfg in raw_services.items():
        svc_name = str(raw_name)
        services.append(svc_name)
        if svc_cfg is None:
            continue
        if not isinstance(svc_cfg, dict):
            raise SandboxError(
                "invalid_spec",
                f"Compose service {svc_name!r} must be a mapping",
                400,
            )

        if "privileged" in svc_cfg:
            priv_val = svc_cfg["privileged"]
            is_safe_false = priv_val is False or priv_val is None or (
                isinstance(priv_val, str) and priv_val.strip().lower() in ("false", "no", "0")
            )
            if not is_safe_false:
                raise SandboxError(
                    "unsafe_compose_spec",
                    f"Compose service {svc_name!r} uses disallowed directive 'privileged'",
                    422,
                )

        for directive in _DISALLOWED_COMPOSE_SCALAR_DIRECTIVES:
            if directive in svc_cfg and svc_cfg[directive] is not None:
                raise SandboxError(
                    "unsafe_compose_spec",
                    f"Compose service {svc_name!r} uses disallowed directive '{directive}'",
                    422,
                )

        for directive in _DISALLOWED_COMPOSE_COLLECTION_DIRECTIVES:
            if directive in svc_cfg and svc_cfg[directive]:
                raise SandboxError(
                    "unsafe_compose_spec",
                    f"Compose service {svc_name!r} uses disallowed directive '{directive}'",
                    422,
                )

        if not allow_ports and "ports" in svc_cfg and svc_cfg["ports"]:
            raise SandboxError(
                "unsafe_compose_spec",
                f"Compose service {svc_name!r} uses disallowed directive 'ports' (host port publishing is not permitted)",
                422,
            )

        if "volumes" in svc_cfg and svc_cfg["volumes"] is not None:
            _validate_compose_volumes(svc_name, svc_cfg["volumes"], project_dir)

    return services


_PREFERRED_PRIMARY_SERVICES: tuple[str, ...] = ("main", "client", "app")
_BRIDGE_FRAME_HEADER = struct.Struct("!IBI")
_FRAME_OPEN = 1
_FRAME_DATA = 2
_FRAME_CLOSE = 3

_PY_BRIDGE_SCRIPT = r"""
import socket, struct, sys, threading
HDR = struct.Struct("!IBI")
OPEN, DATA, CLOSE = 1, 2, 3
out_lock, conns_lock, conns, next_id = threading.Lock(), threading.Lock(), {}, 1
stdin_buf, stdout_buf = sys.stdin.buffer, sys.stdout.buffer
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
    chunks, rem = [], n
    while rem > 0:
        c = stdin_buf.read(rem)
        if not c:
            return None
        chunks.append(c)
        rem -= len(c)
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
sys.stderr.write(f"READY {srv.getsockname()[1]}\n")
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

_NODE_BRIDGE_SCRIPT = r"""
const net = require("net");
const OPEN = 1, DATA = 2, CLOSE = 3;
const conns = new Map();
let nextId = 1;
function sendFrame(cid, kind, payload) {
  const buf = payload ? Buffer.from(payload) : Buffer.alloc(0);
  const hdr = Buffer.alloc(9);
  hdr.writeUInt32BE(cid, 0);
  hdr.writeUInt8(kind, 4);
  hdr.writeUInt32BE(buf.length, 5);
  try {
    process.stdout.write(hdr);
    if (buf.length > 0) process.stdout.write(buf);
  } catch (_) {}
}
let pending = Buffer.alloc(0);
process.stdin.on("data", (chunk) => {
  pending = Buffer.concat([pending, chunk]);
  while (pending.length >= 9) {
    const cid = pending.readUInt32BE(0);
    const kind = pending.readUInt8(4);
    const len = pending.readUInt32BE(5);
    if (pending.length < 9 + len) break;
    const payload = pending.subarray(9, 9 + len);
    pending = pending.subarray(9 + len);
    const sock = conns.get(cid);
    if (kind === DATA && sock) {
      try { sock.write(payload); } catch (_) { conns.delete(cid); sock.destroy(); sendFrame(cid, CLOSE); }
    } else if (kind === CLOSE && sock) {
      conns.delete(cid);
      sock.end();
    }
  }
});
process.stdin.on("end", () => {
  for (const sock of conns.values()) sock.destroy();
  conns.clear();
  process.exit(0);
});
const srv = net.createServer((client) => {
  const cid = nextId++;
  conns.set(cid, client);
  sendFrame(cid, OPEN);
  client.on("data", (data) => sendFrame(cid, DATA, data));
  client.on("error", () => {});
  client.on("close", () => {
    if (conns.delete(cid)) sendFrame(cid, CLOSE);
  });
});
srv.listen(0, "127.0.0.1", () => {
  process.stderr.write(`READY ${srv.address().port}\n`);
});
"""

_PERL_BRIDGE_SCRIPT = r"""
use strict;
use warnings;
use IO::Socket::INET;
use IO::Select;
binmode(STDIN);
binmode(STDOUT);
select(STDOUT); $| = 1;
select(STDERR); $| = 1;
my $srv = IO::Socket::INET->new(LocalAddr => '127.0.0.1', LocalPort => 0, Proto => 'tcp', Listen => 64, ReuseAddr => 1) or die $!;
print STDERR "READY " . $srv->sockport() . "\n";
my $sel = IO::Select->new($srv, \*STDIN);
my %conns;
my %fd_to_cid;
my $next_id = 1;
my $inbuf = '';
sub send_frame {
    my ($cid, $kind, $payload) = @_;
    $payload = '' unless defined $payload;
    print STDOUT pack('NCN', $cid, $kind, length($payload)) . $payload;
}
while (1) {
    my @ready = $sel->can_read();
    for my $fh (@ready) {
        if ($fh == $srv) {
            my $c = $srv->accept() or next;
            $c->blocking(0);
            my $cid = $next_id++;
            $conns{$cid} = $c;
            $fd_to_cid{fileno($c)} = $cid;
            $sel->add($c);
            send_frame($cid, 1, '');
        } elsif ($fh == \*STDIN) {
            my $chunk = '';
            my $n = sysread(STDIN, $chunk, 65536);
            if (!defined($n) || $n == 0) {
                exit 0;
            }
            $inbuf .= $chunk;
            while (length($inbuf) >= 9) {
                my ($cid, $kind, $len) = unpack('NCN', substr($inbuf, 0, 9));
                last if length($inbuf) < 9 + $len;
                my $payload = substr($inbuf, 9, $len);
                substr($inbuf, 0, 9 + $len, '');
                my $c = $conns{$cid};
                next unless $c;
                if ($kind == 2) {
                    my $off = 0;
                    while ($off < length($payload)) {
                        my $w = syswrite($c, $payload, length($payload) - $off, $off);
                        if (!defined($w)) {
                            $sel->remove($c);
                            delete $fd_to_cid{fileno($c)};
                            delete $conns{$cid};
                            close($c);
                            send_frame($cid, 3, '');
                            last;
                        }
                        $off += $w;
                    }
                } elsif ($kind == 3) {
                    $sel->remove($c);
                    delete $fd_to_cid{fileno($c)};
                    delete $conns{$cid};
                    close($c);
                }
            }
        } else {
            my $cid = $fd_to_cid{fileno($fh)};
            next unless defined $cid;
            my $data = '';
            my $n = sysread($fh, $data, 65536);
            if (!defined($n) || $n == 0) {
                $sel->remove($fh);
                delete $fd_to_cid{fileno($fh)};
                delete $conns{$cid};
                close($fh);
                send_frame($cid, 3, '');
            } else {
                send_frame($cid, 2, $data);
            }
        }
    }
}
"""

_RUNTIME_PROBE_CMD = (
    'for b in python3 python node perl; do '
    'command -v "$b" >/dev/null 2>&1 && { echo "$b"; exit 0; }; '
    'done; exit 1'
)


def _bridge_exec_argv(docker_bin: str, container_id: str, runtime: str) -> list[str]:
    if runtime in ("python3", "python"):
        return [docker_bin, "exec", "-i", container_id, runtime, "-u", "-c", _PY_BRIDGE_SCRIPT]
    if runtime == "node":
        return [docker_bin, "exec", "-i", container_id, "node", "-e", _NODE_BRIDGE_SCRIPT]
    if runtime == "perl":
        return [docker_bin, "exec", "-i", container_id, "perl", "-e", _PERL_BRIDGE_SCRIPT]
    raise SandboxError("proxy_bridge_failed", f"Unsupported bridge runtime {runtime!r}", 500)


class _AsyncExecProxyBridge:
    """Async multiplexed stdio-to-TCP proxy tunnel over ``docker exec -i`` for network=none containers."""

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        container_port: int,
        target_host: str,
        target_port: int,
    ) -> None:
        self._proc = proc
        self.container_port = container_port
        self._target_host = target_host
        self._target_port = target_port
        self._conns: dict[int, asyncio.StreamWriter] = {}
        self._write_lock = asyncio.Lock()
        self._closed = False
        self._reader_task = asyncio.create_task(self._read_loop())
        self._pipe_tasks: set[asyncio.Task[None]] = set()

    @classmethod
    async def start(
        cls,
        *,
        docker_bin: str,
        container_id: str,
        target_host: str,
        target_port: int,
        runner: CommandRunner,
    ) -> _AsyncExecProxyBridge:
        probe = await runner(
            [docker_bin, "exec", container_id, "sh", "-c", _RUNTIME_PROBE_CMD],
            None,
            10.0,
            None,
        )
        runtime = probe.stdout.decode("utf-8", errors="replace").strip().splitlines()[0].strip() if probe.stdout.strip() else ""
        if probe.returncode != 0 or not runtime:
            err = probe.stderr.decode("utf-8", errors="replace").strip()
            detail = f" (stderr: {err})" if err else ""
            raise SandboxError(
                "proxy_bridge_failed",
                f"No supported proxy bridge runtime (python3, python, node, perl) found inside container {container_id}{detail}",
                500,
            )

        argv = _bridge_exec_argv(docker_bin, container_id, runtime)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        stderr_lines: list[str] = []
        container_port: int | None = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                raw_line = await asyncio.wait_for(proc.stderr.readline(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if not raw_line:
                break
            text = raw_line.decode("utf-8", errors="replace").strip()
            if text.startswith("READY "):
                parts = text.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    container_port = int(parts[1])
                    break
            if text:
                stderr_lines.append(text)

        if container_port is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                rest_err = await asyncio.wait_for(proc.stderr.read(), timeout=1.0)
                if rest_err:
                    stderr_lines.append(rest_err.decode("utf-8", errors="replace").strip())
            except Exception:
                pass
            try:
                await proc.wait()
            except Exception:
                pass
            detail = "; ".join(line for line in stderr_lines if line) or "bridge exited without READY"
            raise SandboxError(
                "proxy_bridge_failed",
                f"Failed to start proxy bridge ({runtime}) inside container {container_id}: {detail}",
                500,
            )

        return cls(proc, container_port, target_host, target_port)

    async def _send_frame(self, cid: int, kind: int, payload: bytes = b"") -> None:
        if self._closed or self._proc.stdin is None:
            return
        async with self._write_lock:
            if self._closed or self._proc.stdin is None:
                return
            try:
                self._proc.stdin.write(_BRIDGE_FRAME_HEADER.pack(cid, kind, len(payload)))
                if payload:
                    self._proc.stdin.write(payload)
                await self._proc.stdin.drain()
            except Exception:
                pass

    async def _pipe_target_to_container(
        self, cid: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while not self._closed:
                data = await reader.read(65536)
                if not data:
                    break
                await self._send_frame(cid, _FRAME_DATA, data)
        except Exception:
            pass
        finally:
            self._conns.pop(cid, None)
            try:
                writer.close()
            except Exception:
                pass
            await self._send_frame(cid, _FRAME_CLOSE)

    async def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        try:
            while not self._closed:
                try:
                    hdr = await self._proc.stdout.readexactly(_BRIDGE_FRAME_HEADER.size)
                except asyncio.IncompleteReadError:
                    break
                cid, kind, length = _BRIDGE_FRAME_HEADER.unpack(hdr)
                if length:
                    try:
                        payload = await self._proc.stdout.readexactly(length)
                    except asyncio.IncompleteReadError:
                        break
                else:
                    payload = b""

                if kind == _FRAME_OPEN:
                    try:
                        r, w = await asyncio.wait_for(
                            asyncio.open_connection(self._target_host, self._target_port),
                            timeout=15.0,
                        )
                    except Exception:
                        await self._send_frame(cid, _FRAME_CLOSE)
                        continue
                    self._conns[cid] = w
                    task = asyncio.create_task(self._pipe_target_to_container(cid, r, w))
                    self._pipe_tasks.add(task)
                    task.add_done_callback(self._pipe_tasks.discard)
                elif kind == _FRAME_DATA:
                    writer = self._conns.get(cid)
                    if writer is not None:
                        try:
                            writer.write(payload)
                            await writer.drain()
                        except Exception:
                            self._conns.pop(cid, None)
                            try:
                                writer.close()
                            except Exception:
                                pass
                            await self._send_frame(cid, _FRAME_CLOSE)
                elif kind == _FRAME_CLOSE:
                    writer = self._conns.pop(cid, None)
                    if writer is not None:
                        try:
                            writer.close()
                        except Exception:
                            pass
        except asyncio.CancelledError:
            pass
        finally:
            for writer in list(self._conns.values()):
                try:
                    writer.close()
                except Exception:
                    pass
            self._conns.clear()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for writer in list(self._conns.values()):
            try:
                writer.close()
            except Exception:
                pass
        self._conns.clear()
        for task in list(self._pipe_tasks):
            task.cancel()
        self._reader_task.cancel()
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        try:
            self._proc.terminate()
            await asyncio.wait_for(self._proc.wait(), timeout=1.5)
        except (ProcessLookupError, asyncio.TimeoutError):
            try:
                self._proc.kill()
                await asyncio.wait_for(self._proc.wait(), timeout=1.5)
            except Exception:
                pass


def _parse_compose_services(compose_yaml: str) -> list[str]:
    return validate_compose_yaml(compose_yaml, allow_ports=False)


def _select_primary_service(services: list[str], explicit: str | None) -> str:
    if explicit:
        if explicit not in services:
            raise SandboxError(
                "invalid_spec",
                f"primary_service {explicit!r} not found in compose services {services}",
                400,
            )
        return explicit
    for preferred in _PREFERRED_PRIMARY_SERVICES:
        if preferred in services:
            return preferred
    return services[0]


def _build_compose_override(
    compose_yaml: str,
    spec: SandboxSpec,
    *,
    pids_limit: int = 512,
) -> str:
    """Create a Compose override enforcing network isolation, host-gateway, and resource limits."""
    parsed = yaml.safe_load(compose_yaml) or {}
    override: dict[str, Any] = {}

    raw_services = parsed.get("services")
    if isinstance(raw_services, dict):
        svc_overrides: dict[str, Any] = {}
        for svc_name in raw_services:
            cfg: dict[str, Any] = {
                "cpus": float(spec.cpu),
                "mem_limit": f"{spec.memory_mb}m",
                "pids_limit": pids_limit,
            }
            if spec.shm_size_mb is not None:
                cfg["shm_size"] = f"{spec.shm_size_mb}m"
            if spec.network != "none":
                cfg["extra_hosts"] = ["host.docker.internal:host-gateway"]
            svc_overrides[str(svc_name)] = cfg
        if svc_overrides:
            override["services"] = svc_overrides

    if spec.network == "none":
        networks: dict[str, Any] = {"default": {"internal": True}}
        raw_nets = parsed.get("networks")
        if isinstance(raw_nets, dict):
            for net_name in raw_nets:
                networks[str(net_name)] = {"internal": True}
        override["networks"] = networks

    return yaml.safe_dump(override, sort_keys=False)


def _build_internal_network_override(compose_yaml: str) -> str:
    """Create a Compose override that marks networks as internal: true for network='none'."""
    parsed = yaml.safe_load(compose_yaml) or {}
    networks: dict[str, Any] = {"default": {"internal": True}}
    raw_nets = parsed.get("networks")
    if isinstance(raw_nets, dict):
        for net_name in raw_nets:
            networks[str(net_name)] = {"internal": True}
    return yaml.safe_dump({"networks": networks}, sort_keys=False)


class DockerSandboxDriver(SandboxDriver):
    """Runs isolated sandboxes via Docker Engine (single container or Compose stack)."""

    name = "docker"
    supports_snapshots = True

    def __init__(
        self,
        *,
        docker_bin: str = "docker",
        work_dir: Path | None = None,
        runner: CommandRunner = default_command_runner,
        proxy_advertise_host: str | None = None,
        exec_bridge_factory: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self.docker_bin = docker_bin
        self.work_dir = work_dir or Path(
            os.environ.get("GRAD_SANDBOX_DOCKER_WORKDIR", tempfile.gettempdir())
        ) / "grad-sandboxd-docker"
        self.runner = runner
        self.proxy_advertise_host = proxy_advertise_host or os.environ.get(
            "GRAD_SANDBOX_DOCKER_PROXY_HOST", "host.docker.internal"
        )
        self._exec_bridge_factory = exec_bridge_factory
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._build_locks: dict[str, asyncio.Lock] = {}
        self._proxy_bridges: dict[str, list[Any]] = {}

    async def is_available(self) -> bool:
        if self.runner is default_command_runner and shutil.which(self.docker_bin) is None:
            return False
        res = await self.runner([self.docker_bin, "info", "--format", "{{.ServerVersion}}"], None, 5.0, None)
        return res.returncode == 0

    def owns_snapshot(self, snapshot_id: str) -> bool:
        return snapshot_id in self._snapshots

    async def create(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        if spec.network == "egress_allowlist":
            raise SandboxError(
                "unsupported_network_mode",
                "Docker driver does not enforce egress_allowlist; use network='none' with POST /v1/sandboxes/{id}/proxy, or use the kubernetes/firecracker driver.",
                422,
            )
        if spec.compose_yaml:
            return await self._create_compose(sandbox_id, spec)
        return await self._create_single(sandbox_id, spec)

    async def _create_single(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        built_image: str | None = None
        cached_image: bool = False
        image: str

        if spec.snapshot_id:
            snap_meta = self._snapshots.get(spec.snapshot_id)
            if snap_meta is None:
                raise SnapshotNotFoundError(spec.snapshot_id)
            image = str(snap_meta["image"])
        elif spec.dockerfile_tar_b64:
            image = await self._ensure_dockerfile_image(
                sandbox_id,
                spec.dockerfile_tar_b64,
                dockerfile_path=spec.dockerfile_path,
            )
            built_image = image
            cached_image = True
        elif spec.image:
            image = spec.image
        else:
            raise SandboxError("invalid_spec", "No image, dockerfile, compose, or snapshot provided", 422)

        container_name = f"grad-sandbox-{_sanitize_name(sandbox_id)}"
        cmd = [
            self.docker_bin,
            "run",
            "-d",
            "--init",
            "--name",
            container_name,
            "--label",
            "app.kubernetes.io/managed-by=grad-sandboxd",
            "--label",
            f"grad.sandbox.id={sandbox_id}",
            "--cpus",
            f"{spec.cpu:g}",
            "--memory",
            f"{spec.memory_mb}m",
            "--pids-limit",
            "512",
            "--security-opt",
            "no-new-privileges:true",
        ]

        if spec.shm_size_mb is not None:
            cmd.extend(["--shm-size", f"{spec.shm_size_mb}m"])

        for k, v in spec.labels.items():
            cmd.extend(["--label", f"grad.user.{_sanitize_name(k)}={v}"])

        if spec.network == "none":
            cmd.extend(["--network", "none"])
        elif spec.network in ("full", "bridge"):
            cmd.extend(["--network", "bridge"])
            cmd.extend(["--add-host", "host.docker.internal:host-gateway"])
        else:
            raise SandboxError(
                "unsupported_network_mode",
                "Docker driver does not enforce egress_allowlist; use network='none' with POST /v1/sandboxes/{id}/proxy, or use the kubernetes/firecracker driver.",
                422,
            )

        if spec.gpu > 0:
            cmd.extend(["--gpus", f"count={spec.gpu}"])

        for k, v in spec.env.items():
            cmd.extend(["-e", f"{k}={v}"])

        cmd.extend(["-w", spec.workdir])
        cmd.extend(["--entrypoint", "sh"])
        cmd.append(image)
        cmd.extend(
            [
                "-c",
                '(mkdir -p "$1" 2>/dev/null || true) && trap "exit 0" TERM INT; while :; do sleep 3600 & wait $!; done',
                "--",
                spec.workdir,
            ]
        )

        try:
            res = await self.runner(cmd, None, 120.0, None)
        except BaseException:
            try:
                await asyncio.shield(
                    self.runner([self.docker_bin, "rm", "-f", container_name], None, 15.0, None)
                )
            except Exception:
                pass
            if built_image and not cached_image:
                try:
                    await asyncio.shield(
                        self.runner([self.docker_bin, "rmi", "-f", built_image], None, 30.0, None)
                    )
                except Exception:
                    pass
            raise

        if res.returncode != 0:
            if built_image and not cached_image:
                await self.runner([self.docker_bin, "rmi", "-f", built_image], None, 30.0, None)
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("docker_create_failed", f"docker run failed: {err}", 500)

        container_id = res.stdout.decode("utf-8", errors="replace").strip() or container_name
        return SandboxHandle(
            sandbox_id=sandbox_id,
            driver=self.name,
            spec=spec,
            status="running",
            metadata={
                "mode": "single",
                "container_id": container_id,
                "container_name": container_name,
                "built_image": built_image,
                "cached_image": cached_image,
                "image": image,
            },
        )

    @staticmethod
    def dockerfile_cache_tag(
        raw_tar_gz: bytes, *, dockerfile_path: str | None = None
    ) -> tuple[str, str]:
        """Compute content-addressed cache key and tag ``grad-sandbox-cache:<sha256[:16]>``."""
        hasher = hashlib.sha256(raw_tar_gz)
        if dockerfile_path and dockerfile_path != "Dockerfile":
            hasher.update(b"\x00")
            hasher.update(dockerfile_path.encode("utf-8"))
        digest = hasher.hexdigest()[:16]
        return digest, f"grad-sandbox-cache:{digest}"

    async def _ensure_dockerfile_image(
        self,
        sandbox_id: str,
        dockerfile_tar_b64: str,
        *,
        dockerfile_path: str | None = None,
    ) -> str:
        try:
            raw = base64.b64decode(dockerfile_tar_b64)
        except Exception as exc:
            raise InvalidArchiveError(f"Invalid base64 in dockerfile_tar_b64: {exc}") from exc

        content_hash, image_tag = self.dockerfile_cache_tag(
            raw, dockerfile_path=dockerfile_path
        )
        lock = self._build_locks.setdefault(content_hash, asyncio.Lock())
        async with lock:
            inspect_res = await self.runner(
                [self.docker_bin, "image", "inspect", image_tag],
                None,
                15.0,
                None,
            )
            if inspect_res.returncode == 0:
                return image_tag
            await self._build_dockerfile_image(
                sandbox_id,
                raw,
                image_tag,
                dockerfile_path=dockerfile_path,
            )
            return image_tag

    async def _build_dockerfile_image(
        self,
        sandbox_id: str,
        raw: bytes,
        image_tag: str,
        *,
        dockerfile_path: str | None = None,
    ) -> None:
        build_dir = self.work_dir / "builds" / _sanitize_name(sandbox_id)
        try:
            safe_extract_tar_gz(raw, build_dir)
            cmd = [self.docker_bin, "build"]
            if dockerfile_path:
                build_root = build_dir.resolve()
                df_target = (build_root / dockerfile_path).resolve()
                try:
                    df_target.relative_to(build_root)
                except ValueError as exc:
                    raise InvalidPathError(
                        f"dockerfile_path {dockerfile_path!r} escapes build context"
                    ) from exc
                cmd.extend(["-f", str(df_target)])
            cmd.extend(["-t", image_tag, str(build_dir)])
            res = await self.runner(cmd, None, 300.0, None)
            if res.returncode != 0:
                err = res.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError("docker_build_failed", f"docker build failed: {err}", 400)
        finally:
            shutil.rmtree(build_dir, ignore_errors=True)

    async def _create_compose(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        assert spec.compose_yaml is not None
        services = _parse_compose_services(spec.compose_yaml)
        primary = _select_primary_service(services, spec.primary_service)

        project_name = f"grad_sbx_{_sanitize_name(sandbox_id)}"
        project_dir = self.work_dir / "compose" / _sanitize_name(sandbox_id)
        project_dir.mkdir(parents=True, exist_ok=True)

        try:
            if spec.compose_files_tar_b64:
                try:
                    raw_files = base64.b64decode(spec.compose_files_tar_b64)
                except Exception as exc:
                    raise InvalidArchiveError(
                        f"Invalid base64 in compose_files_tar_b64: {exc}"
                    ) from exc
                safe_extract_tar_gz(raw_files, project_dir)

            validate_compose_yaml(
                spec.compose_yaml,
                project_dir=project_dir,
                allow_ports=False,
            )

            compose_file = project_dir / "docker-compose.yml"
            compose_file.write_text(spec.compose_yaml, encoding="utf-8")

            compose_files = ["-f", str(compose_file)]
            override_file = project_dir / "docker-compose.grad-override.yml"
            override_file.write_text(
                _build_compose_override(spec.compose_yaml, spec),
                encoding="utf-8",
            )
            compose_files.extend(["-f", str(override_file)])

            up_cmd = [
                self.docker_bin,
                "compose",
                "-p",
                project_name,
                *compose_files,
                "up",
                "-d",
                "--wait",
            ]
            res = await self.runner(up_cmd, None, float(min(spec.timeout_s, 300)), str(project_dir))
            if res.returncode != 0:
                err = res.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError("compose_up_failed", f"docker compose up failed: {err}", 500)

            ps_res = await self.runner(
                [self.docker_bin, "compose", "-p", project_name, *compose_files, "ps", "-q", primary],
                None,
                15.0,
                str(project_dir),
            )
            primary_cid = ps_res.stdout.decode("utf-8", errors="replace").strip().splitlines()[0] if ps_res.stdout.strip() else ""
            if not primary_cid:
                raise SandboxError(
                    "compose_primary_missing",
                    f"Could not resolve container ID for primary service {primary!r}",
                    500,
                )

            if spec.workdir:
                mk_res = await self.runner(
                    [
                        self.docker_bin,
                        "compose",
                        "-p",
                        project_name,
                        *compose_files,
                        "exec",
                        "-T",
                        "-u",
                        "0",
                        primary,
                        "mkdir",
                        "-p",
                        spec.workdir,
                    ],
                    None,
                    15.0,
                    str(project_dir),
                )
                if mk_res.returncode != 0:
                    err = mk_res.stderr.decode("utf-8", errors="replace").strip()
                    raise SandboxError(
                        "compose_workdir_failed",
                        f"Failed to create workdir {spec.workdir!r} in Compose primary service {primary!r}: {err}",
                        500,
                    )

            return SandboxHandle(
                sandbox_id=sandbox_id,
                driver=self.name,
                spec=spec,
                status="running",
                metadata={
                    "mode": "compose",
                    "project_name": project_name,
                    "project_dir": str(project_dir),
                    "compose_files": compose_files,
                    "primary_service": primary,
                    "container_id": primary_cid,
                },
            )
        except BaseException:
            try:
                await asyncio.shield(
                    self.runner(
                        [
                            self.docker_bin,
                            "compose",
                            "-p",
                            project_name,
                            "down",
                            "-v",
                            "--remove-orphans",
                            "--rmi",
                            "local",
                        ],
                        None,
                        30.0,
                        str(project_dir),
                    )
                )
            except Exception:
                pass
            shutil.rmtree(project_dir, ignore_errors=True)
            raise

    async def exec(self, handle: SandboxHandle, req: ExecRequest) -> ExecResponse:
        mode = handle.metadata.get("mode", "single")
        cwd = req.cwd or handle.spec.workdir
        merged_env = {**handle.spec.env, **req.env}

        if mode == "compose":
            project_name = str(handle.metadata["project_name"])
            compose_files = list(handle.metadata["compose_files"])
            primary = str(handle.metadata["primary_service"])
            cmd = [
                self.docker_bin,
                "compose",
                "-p",
                project_name,
                *compose_files,
                "exec",
                "-T",
            ]
            if cwd:
                cmd.extend(["-w", cwd])
            for k, v in merged_env.items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.append(primary)
            cmd.extend(req.argv())
            cwd_host: str | None = str(handle.metadata["project_dir"])
        else:
            cid = str(handle.metadata["container_id"])
            cmd = [self.docker_bin, "exec"]
            if req.stdin is not None:
                cmd.append("-i")
            if cwd:
                cmd.extend(["-w", cwd])
            for k, v in merged_env.items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.append(cid)
            cmd.extend(req.argv())
            cwd_host = None

        stdin_bytes = req.stdin.encode("utf-8") if req.stdin is not None else None
        res = await self.runner(cmd, stdin_bytes, req.timeout_s, cwd_host)
        return ExecResponse(
            exit_code=res.returncode,
            stdout=res.stdout.decode("utf-8", errors="replace"),
            stderr=res.stderr.decode("utf-8", errors="replace"),
            duration_s=res.duration_s,
            timed_out=res.timed_out,
        )

    async def read_file(self, handle: SandboxHandle, path: str) -> bytes:
        path = validate_abs_path(path, "path")
        cid = str(handle.metadata["container_id"])
        res = await self.runner([self.docker_bin, "cp", "-L", f"{cid}:{path}", "-"], None, 60.0, None)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").lower()
            if "no such" in err or "could not find" in err or "not found" in err:
                raise FileNotFoundSandboxError(path)
            raise SandboxError("file_read_failed", f"docker cp read failed: {err.strip()}", 500)

        try:
            with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            return extracted.read()
        except tarfile.TarError as exc:
            raise SandboxError("file_read_failed", f"Invalid tar from docker cp: {exc}", 500) from exc

        raise FileNotFoundSandboxError(path)

    async def write_file(self, handle: SandboxHandle, path: str, data: bytes) -> None:
        path = validate_abs_path(path, "path")
        cid = str(handle.metadata["container_id"])
        parent_dir = posixpath.dirname(path) or "/"
        filename = posixpath.basename(path)
        if not filename:
            raise SandboxError("invalid_path", "path must reference a file, not a directory", 400)

        if parent_dir != "/":
            mk_res = await self.runner(
                [self.docker_bin, "exec", "-u", "0", cid, "mkdir", "-p", parent_dir],
                None,
                15.0,
                None,
            )
            if mk_res.returncode != 0:
                err = mk_res.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError(
                    "file_write_failed",
                    f"Failed to create parent directory {parent_dir!r} in sandbox: {err}",
                    500,
                )

        tar_payload = single_file_tar(filename, data)
        res = await self.runner(
            [self.docker_bin, "cp", "-", f"{cid}:{parent_dir}"],
            tar_payload,
            60.0,
            None,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("file_write_failed", f"docker cp write failed: {err}", 500)

        if parent_dir.startswith("/logs/verifier") or parent_dir == "/logs":
            await self.runner(
                [self.docker_bin, "exec", "-u", "0", cid, "chmod", "-R", "a+rwX", parent_dir],
                None,
                15.0,
                None,
            )

    async def upload_archive(
        self, handle: SandboxHandle, dest: str, tar_gz_bytes: bytes
    ) -> None:
        dest = validate_abs_path(dest, "dest")
        safe_tar = validate_tar_gz(tar_gz_bytes)
        cid = str(handle.metadata["container_id"])

        mk_res = await self.runner(
            [self.docker_bin, "exec", "-u", "0", cid, "mkdir", "-p", dest],
            None,
            15.0,
            None,
        )
        if mk_res.returncode != 0:
            err = mk_res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(
                "archive_upload_failed",
                f"Failed to create destination directory {dest!r} in sandbox: {err}",
                500,
            )

        res = await self.runner(
            [self.docker_bin, "cp", "-", f"{cid}:{dest}"],
            safe_tar,
            120.0,
            None,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("archive_upload_failed", f"docker cp upload failed: {err}", 500)

        perm_mode = "a+rwX" if (dest == "/logs/verifier" or dest.startswith("/logs/verifier/")) else "a+rX"
        await self.runner(
            [self.docker_bin, "exec", "-u", "0", cid, "chmod", "-R", perm_mode, dest],
            None,
            15.0,
            None,
        )

    async def download_archive(self, handle: SandboxHandle, src: str) -> bytes:
        src = validate_abs_path(src, "src")
        cid = str(handle.metadata["container_id"])

        res = await self.runner(
            [self.docker_bin, "cp", "-L", f"{cid}:{src}", "-"],
            None,
            120.0,
            None,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").lower()
            if "no such" in err or "could not find" in err or "not found" in err:
                raise FileNotFoundSandboxError(src)
            raise SandboxError("archive_download_failed", f"docker cp download failed: {err.strip()}", 500)

        # Normalize tar stream: strip leading directory wrapper matching basename(src)
        base = posixpath.basename(src.rstrip("/"))
        out_buf = io.BytesIO()
        try:
            with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:*") as src_tf:
                members = src_tf.getmembers()
                strip_prefix = (
                    bool(base)
                    and len(members) >= 1
                    and members[0].isdir()
                    and members[0].name.rstrip("/") == base
                )
                with tarfile.open(fileobj=out_buf, mode="w:gz") as dst_tf:
                    for member in members:
                        name = member.name
                        if strip_prefix:
                            if name.rstrip("/") == base:
                                continue
                            prefix = base + "/"
                            if name.startswith(prefix):
                                name = name[len(prefix) :]
                        if not name:
                            continue
                        new_info = tarfile.TarInfo(name=name)
                        new_info.type = member.type
                        new_info.size = member.size if member.isfile() else 0
                        new_info.mode = member.mode
                        new_info.mtime = member.mtime
                        if member.issym() or member.islnk():
                            new_info.linkname = member.linkname
                        if member.isfile():
                            fobj = src_tf.extractfile(member)
                            if fobj is not None:
                                dst_tf.addfile(new_info, fobj)
                        else:
                            dst_tf.addfile(new_info)
        except tarfile.TarError:
            return gzip.compress(res.stdout)

        return out_buf.getvalue()

    async def snapshot(
        self, handle: SandboxHandle, snapshot_id: str, name: str | None = None
    ) -> SnapshotInfo:
        cid = str(handle.metadata["container_id"])
        repo_tag = f"grad-sbx-snap-{_sanitize_name(snapshot_id)}:latest"
        cmd = [self.docker_bin, "commit"]
        if name:
            cmd.extend(["-m", f"grad-sandboxd snapshot {name}"])
        cmd.extend([cid, repo_tag])

        res = await self.runner(cmd, None, 120.0, None)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("snapshot_failed", f"docker commit failed: {err}", 500)

        self._snapshots[snapshot_id] = {
            "image": repo_tag,
            "source_sandbox_id": handle.sandbox_id,
            "name": name,
        }
        return SnapshotInfo(
            snapshot_id=snapshot_id,
            driver=self.name,
            name=name,
            metadata={"image": repo_tag},
        )

    async def attach_proxy(
        self,
        handle: SandboxHandle,
        route: ProxyRoute,
        proxy_manager: ProxyManager,
    ) -> str:
        if handle.spec.network == "none":
            port = await proxy_manager.ensure_tcp_server()
            target_host = (
                "127.0.0.1"
                if proxy_manager.bind_host in ("0.0.0.0", "::", "")
                else proxy_manager.bind_host
            )
            cid = str(handle.metadata["container_id"])
            if self._exec_bridge_factory is not None:
                bridge = await self._exec_bridge_factory(
                    docker_bin=self.docker_bin,
                    container_id=cid,
                    target_host=target_host,
                    target_port=port,
                    runner=self.runner,
                )
            else:
                bridge = await _AsyncExecProxyBridge.start(
                    docker_bin=self.docker_bin,
                    container_id=cid,
                    target_host=target_host,
                    target_port=port,
                    runner=self.runner,
                )
            self._proxy_bridges.setdefault(handle.sandbox_id, []).append(bridge)
            return f"http://127.0.0.1:{bridge.container_port}/p/{route.route_secret}"

        return await proxy_manager.tcp_sandbox_url(route, host_override=self.proxy_advertise_host)

    async def destroy(self, handle: SandboxHandle) -> None:
        bridges = self._proxy_bridges.pop(handle.sandbox_id, [])
        for bridge in bridges:
            try:
                await bridge.close()
            except Exception:
                pass
        mode = handle.metadata.get("mode", "single")
        if mode == "compose":
            project_name = str(handle.metadata.get("project_name", ""))
            project_dir = handle.metadata.get("project_dir")
            compose_files = list(handle.metadata.get("compose_files", []))
            if project_name:
                await self.runner(
                    [
                        self.docker_bin,
                        "compose",
                        "-p",
                        project_name,
                        *compose_files,
                        "down",
                        "-v",
                        "--remove-orphans",
                        "--rmi",
                        "local",
                    ],
                    None,
                    60.0,
                    str(project_dir) if project_dir else None,
                )
            if project_dir:
                shutil.rmtree(project_dir, ignore_errors=True)
        else:
            cid = str(handle.metadata.get("container_id", ""))
            if cid:
                await self.runner([self.docker_bin, "rm", "-f", cid], None, 30.0, None)
            built_image = handle.metadata.get("built_image")
            cached_image = bool(handle.metadata.get("cached_image"))
            if built_image and not cached_image and not str(built_image).startswith("grad-sandbox-cache:"):
                await self.runner([self.docker_bin, "rmi", "-f", str(built_image)], None, 30.0, None)
        handle.status = "stopped"

    async def reap_orphans(self, *, active_ids: set[str] | None = None) -> list[str]:
        """Remove orphaned grad-sandbox-* containers and networks left by a prior daemon run."""
        if not await self.is_available():
            return []

        keep = active_ids or set()
        reaped: list[str] = []
        orphan_prefixes = ("grad-sandbox-", "grad-sbx-", "grad_sbx_")

        ps_res = await self.runner(
            [
                self.docker_bin,
                "ps",
                "-a",
                "--format",
                '{{.ID}}\t{{.Names}}\t{{.Label "app.kubernetes.io/managed-by"}}\t{{.Label "grad.sandbox.id"}}',
            ],
            None,
            15.0,
            None,
        )
        if ps_res.returncode == 0:
            for raw_line in ps_res.stdout.decode("utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                cid = parts[0].strip() if len(parts) > 0 else ""
                cname = parts[1].strip() if len(parts) > 1 else ""
                managed_by = parts[2].strip() if len(parts) > 2 else ""
                sbx_id = parts[3].strip() if len(parts) > 3 else ""
                if not cid:
                    continue
                if sbx_id and sbx_id in keep:
                    continue
                if managed_by == "grad-sandboxd" or cname.startswith(orphan_prefixes):
                    rm_res = await self.runner(
                        [self.docker_bin, "rm", "-f", cid], None, 30.0, None
                    )
                    if rm_res.returncode == 0:
                        reaped.append(cid)

        net_res = await self.runner(
            [self.docker_bin, "network", "ls", "--format", "{{.ID}}\t{{.Name}}"],
            None,
            15.0,
            None,
        )
        if net_res.returncode == 0:
            for raw_line in net_res.stdout.decode("utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                nid = parts[0].strip() if len(parts) > 0 else ""
                nname = parts[1].strip() if len(parts) > 1 else ""
                if not nid or not nname:
                    continue
                if nname.startswith(orphan_prefixes):
                    rm_net = await self.runner(
                        [self.docker_bin, "network", "rm", nid], None, 15.0, None
                    )
                    if rm_net.returncode == 0:
                        reaped.append(nid)

        if reaped:
            logger.info("Reaped %d orphaned Docker resource(s) on startup", len(reaped))
        return reaped
