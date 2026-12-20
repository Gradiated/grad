"""Local Docker & Docker Compose sandbox provider (zero third-party Python dependencies)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import uuid
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .base import (
    DEFAULT_IGNORE_DIRS,
    DockerIgnore,
    ExecResult,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    is_sensitive_file,
    pack_directory_tar,
    resolve_dockerfile_context,
    unpack_tar_safe,
    validate_remote_path,
)

__all__ = ["DockerProvider", "DockerSandbox", "validate_compose_yaml"]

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
my (%conns, %fd_to_cid);
my $next_id = 1;
my $inbuf = '';
sub send_frame {
    my ($cid, $kind, $payload) = @_;
    $payload = '' unless defined $payload;
    print STDOUT pack('NCN', $cid, $kind, length($payload)) . $payload;
}
while (1) {
    for my $fh ($sel->can_read()) {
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
            exit 0 if !defined($n) || $n == 0;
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
                            $sel->remove($c); delete $fd_to_cid{fileno($c)}; delete $conns{$cid}; close($c);
                            send_frame($cid, 3, '');
                            last;
                        }
                        $off += $w;
                    }
                } elsif ($kind == 3) {
                    $sel->remove($c); delete $fd_to_cid{fileno($c)}; delete $conns{$cid}; close($c);
                }
            }
        } else {
            my $cid = $fd_to_cid{fileno($fh)};
            next unless defined $cid;
            my $data = '';
            my $n = sysread($fh, $data, 65536);
            if (!defined($n) || $n == 0) {
                $sel->remove($fh); delete $fd_to_cid{fileno($fh)}; delete $conns{$cid}; close($fh);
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


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_yaml_key_value(text: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                nxt = text[idx + 1 : idx + 2]
                if nxt == "" or nxt.isspace():
                    key = _unquote_yaml_scalar(text[:idx].strip())
                    return key, text[idx + 1 :].strip()
    return None


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    depth = 0
    for ch in inner:
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == "," and depth == 0:
                part = "".join(buf).strip()
                if part:
                    items.append(part)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _unquote_yaml_scalar(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    return raw


def _parse_yaml_value(raw: str) -> Any:
    s = raw.strip()
    # Compose's merge tags can prefix flow values as well as block lists.
    # Inspect literal replacement mounts before resolving the complete model.
    if s.startswith(("!override ", "!reset ")):
        s = s.split(None, 1)[1]
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s.startswith("[") and s.endswith("]"):
        return [_parse_yaml_value(item) for item in _split_flow_items(s[1:-1])]
    if s.startswith("{") and s.endswith("}"):
        mapping: dict[str, Any] = {}
        for item in _split_flow_items(s[1:-1]):
            kv = _split_yaml_key_value(item)
            if kv is not None:
                mapping[kv[0]] = _parse_yaml_value(kv[1])
        return mapping
    return _unquote_yaml_scalar(s)


def _parse_yaml_block(lines: list[tuple[int, str]], idx: int, base_indent: int) -> tuple[Any, int]:
    if idx >= len(lines):
        return None, idx
    cur_indent, cur_text = lines[idx]
    if cur_text == "-" or cur_text.startswith("- "):
        seq: list[Any] = []
        seq_indent = cur_indent
        while idx < len(lines):
            ind, txt = lines[idx]
            if ind < seq_indent or (ind == seq_indent and not (txt == "-" or txt.startswith("- "))):
                break
            rest = txt[1:].strip()
            idx += 1
            if not rest:
                if idx < len(lines) and lines[idx][0] > seq_indent:
                    val, idx = _parse_yaml_block(lines, idx, lines[idx][0])
                    seq.append(val)
                else:
                    seq.append(None)
                continue
            kv = _split_yaml_key_value(rest)
            if kv is not None and not rest.startswith(("{", "[", "'", '"')):
                item_map: dict[str, Any] = {}
                key, val_str = kv
                if val_str:
                    item_map[key] = _parse_yaml_value(val_str)
                elif idx < len(lines) and lines[idx][0] > seq_indent + 1:
                    item_map[key], idx = _parse_yaml_block(lines, idx, lines[idx][0])
                else:
                    item_map[key] = None
                while idx < len(lines) and lines[idx][0] > seq_indent:
                    sub_ind, sub_txt = lines[idx]
                    sub_kv = _split_yaml_key_value(sub_txt)
                    if sub_kv is None:
                        idx += 1
                        continue
                    idx += 1
                    sk, sv = sub_kv
                    if sv:
                        item_map[sk] = _parse_yaml_value(sv)
                    elif idx < len(lines) and lines[idx][0] > sub_ind:
                        item_map[sk], idx = _parse_yaml_block(lines, idx, lines[idx][0])
                    else:
                        item_map[sk] = None
                seq.append(item_map)
            else:
                seq.append(_parse_yaml_value(rest))
        return seq, idx

    mapping: dict[str, Any] = {}
    map_indent = base_indent
    while idx < len(lines):
        ind, txt = lines[idx]
        if ind < map_indent:
            break
        if ind > map_indent:
            idx += 1
            continue
        kv = _split_yaml_key_value(txt)
        if kv is None:
            idx += 1
            continue
        key, val_str = kv
        idx += 1
        if val_str in ("!override", "!reset"):
            val_str = ""
        if val_str in ("|", ">", "|-", ">-", "|+", ">+"):
            block_lines: list[str] = []
            while idx < len(lines) and lines[idx][0] > map_indent:
                block_lines.append(lines[idx][1])
                idx += 1
            mapping[key] = "\n".join(block_lines)
        elif val_str:
            mapping[key] = _parse_yaml_value(val_str)
        elif idx < len(lines) and (
            lines[idx][0] > map_indent
            or (lines[idx][0] == map_indent and (lines[idx][1] == "-" or lines[idx][1].startswith("- ")))
        ):
            val, idx = _parse_yaml_block(lines, idx, lines[idx][0])
            mapping[key] = val
        else:
            mapping[key] = None
    return mapping, idx


def _parse_compose_document(compose_yaml: str) -> dict[str, Any]:
    stripped = compose_yaml.strip()
    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except ValueError as exc:
            raise SandboxError(f"Invalid compose_yaml: {exc}", status=400, code="invalid_spec") from exc
        if not isinstance(doc, dict):
            raise SandboxError("compose_yaml must define a mapping.", status=400, code="invalid_spec")
        return doc

    lines: list[tuple[int, str]] = []
    for raw_line in compose_yaml.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        expanded = cleaned.replace("\t", "  ")
        indent = len(expanded) - len(expanded.lstrip(" "))
        lines.append((indent, expanded.strip()))
    if not lines:
        raise SandboxError("compose_yaml must define a 'services' mapping.", status=400, code="invalid_spec")
    parsed, _ = _parse_yaml_block(lines, 0, lines[0][0])
    if not isinstance(parsed, dict):
        raise SandboxError("compose_yaml must define a 'services' mapping.", status=400, code="invalid_spec")
    return parsed


def _is_named_volume(source: str) -> bool:
    return bool(
        _NAMED_VOLUME_RE.match(source)
        and ".." not in source
        and "/" not in source
        and "\\" not in source
    )


def _validate_relative_bind_source(svc_name: str, source: str, project_dir: Path | None) -> None:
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
            f"Compose service {svc_name!r} uses disallowed host bind mount {source!r} in 'volumes'.",
            status=422,
            code="unsafe_compose_spec",
        )
    parts = PurePosixPath(source).parts
    # "." is the project itself, including normalized binds from subprojects.
    if any(part == ".." for part in parts):
        raise SandboxError(
            f"Compose service {svc_name!r} uses path-escaping bind mount {source!r} in 'volumes'.",
            status=422,
            code="unsafe_compose_spec",
        )
    if project_dir is not None:
        root = project_dir.resolve()
        candidate = (root / source).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise SandboxError(
                f"Compose service {svc_name!r} bind mount {source!r} in 'volumes' escapes project directory.",
                status=422,
                code="unsafe_compose_spec",
            ) from exc


def _validate_compose_volumes(svc_name: str, volumes: Any, project_dir: Path | None) -> None:
    if not isinstance(volumes, list):
        raise SandboxError(
            f"Compose service {svc_name!r} has invalid 'volumes' specification.",
            status=422,
            code="unsafe_compose_spec",
        )
    for entry in volumes:
        if isinstance(entry, str):
            raw = entry.strip()
            if _WINDOWS_DRIVE_RE.match(raw):
                raise SandboxError(
                    f"Compose service {svc_name!r} uses disallowed host bind mount {raw!r} in 'volumes'.",
                    status=422,
                    code="unsafe_compose_spec",
                )
            if ":" not in raw:
                continue
            source = raw.split(":", 1)[0].strip()
            if not source:
                raise SandboxError(
                    f"Compose service {svc_name!r} has empty source in 'volumes' entry {raw!r}.",
                    status=422,
                    code="unsafe_compose_spec",
                )
            if _is_named_volume(source):
                if project_dir is not None and (project_dir / source).is_symlink():
                    _validate_relative_bind_source(svc_name, source, project_dir)
                continue
            _validate_relative_bind_source(svc_name, source, project_dir)
        elif isinstance(entry, Mapping):
            vol_type = str(entry.get("type") or "volume").strip().lower()
            source_val = entry.get("source")
            if vol_type == "tmpfs":
                continue
            if vol_type == "volume":
                if source_val is not None:
                    src_str = str(source_val).strip()
                    if not _is_named_volume(src_str):
                        raise SandboxError(
                            f"Compose service {svc_name!r} uses invalid named volume {src_str!r} in 'volumes'.",
                            status=422,
                            code="unsafe_compose_spec",
                        )
                continue
            if vol_type == "bind":
                if not isinstance(source_val, str) or not source_val.strip():
                    raise SandboxError(
                        f"Compose service {svc_name!r} uses 'type: bind' in 'volumes' without a safe relative source.",
                        status=422,
                        code="unsafe_compose_spec",
                    )
                _validate_relative_bind_source(svc_name, source_val.strip(), project_dir)
                continue
            raise SandboxError(
                f"Compose service {svc_name!r} uses disallowed volume type {vol_type!r} in 'volumes'.",
                status=422,
                code="unsafe_compose_spec",
            )
        else:
            raise SandboxError(
                f"Compose service {svc_name!r} has unsupported entry in 'volumes'.",
                status=422,
                code="unsafe_compose_spec",
            )


def validate_compose_yaml(
    compose_yaml: str,
    *,
    project_dir: Path | None = None,
    allow_ports: bool = True,
) -> list[str]:
    """Sanitize a Compose YAML document before invoking ``docker compose``.

    Rejects host-escape directives and host-path bind mounts outside ``project_dir``
    with ``SandboxError(..., status=422, code="unsafe_compose_spec")``.
    """
    return _validate_compose_document(_parse_compose_document(compose_yaml), project_dir, allow_ports)


def _validate_compose_document(parsed: Mapping[str, Any], project_dir: Path | None, allow_ports: bool) -> list[str]:
    raw_services = parsed.get("services")
    if not isinstance(raw_services, Mapping) or not raw_services:
        raise SandboxError("compose_yaml must define a non-empty 'services' mapping.", status=400, code="invalid_spec")

    top_volumes = parsed.get("volumes")
    if isinstance(top_volumes, Mapping):
        for vol_name, vol_cfg in top_volumes.items():
            if not isinstance(vol_cfg, Mapping):
                continue
            driver_opts = vol_cfg.get("driver_opts")
            if isinstance(driver_opts, Mapping):
                opt_o = str(driver_opts.get("o") or "").lower()
                if "device" in driver_opts or "bind" in opt_o:
                    raise SandboxError(
                        f"Top-level volume {vol_name!r} uses disallowed bind 'driver_opts' in 'volumes'.",
                        status=422,
                        code="unsafe_compose_spec",
                    )

    services: list[str] = []
    for raw_name, svc_cfg in raw_services.items():
        svc_name = str(raw_name)
        services.append(svc_name)
        if svc_cfg is None:
            continue
        if not isinstance(svc_cfg, Mapping):
            raise SandboxError(f"Compose service {svc_name!r} must be a mapping.", status=400, code="invalid_spec")

        if "privileged" in svc_cfg:
            priv_val = svc_cfg["privileged"]
            is_safe_false = priv_val is False or priv_val is None or (
                isinstance(priv_val, str) and priv_val.strip().lower() in ("false", "no", "0")
            )
            if not is_safe_false:
                raise SandboxError(
                    f"Compose service {svc_name!r} uses disallowed directive 'privileged'.",
                    status=422,
                    code="unsafe_compose_spec",
                )

        for directive in _DISALLOWED_COMPOSE_SCALAR_DIRECTIVES:
            if directive in svc_cfg and svc_cfg[directive] is not None:
                raise SandboxError(
                    f"Compose service {svc_name!r} uses disallowed directive '{directive}'.",
                    status=422,
                    code="unsafe_compose_spec",
                )

        for directive in _DISALLOWED_COMPOSE_COLLECTION_DIRECTIVES:
            if directive in svc_cfg and svc_cfg[directive]:
                raise SandboxError(
                    f"Compose service {svc_name!r} uses disallowed directive '{directive}'.",
                    status=422,
                    code="unsafe_compose_spec",
                )

        if not allow_ports and "ports" in svc_cfg and svc_cfg["ports"]:
            raise SandboxError(
                f"Compose service {svc_name!r} uses disallowed directive 'ports'.",
                status=422,
                code="unsafe_compose_spec",
            )

        if "volumes" in svc_cfg and svc_cfg["volumes"] is not None:
            _validate_compose_volumes(svc_name, svc_cfg["volumes"], project_dir)

    return services


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    lower = host.lower().strip("[]")
    return lower in ("localhost", "127.0.0.1", "::1") or lower.startswith("127.")


def _hash_build_context(context_dir: Path, dockerfile_rel: str) -> str:
    """Compute a deterministic content hash for a Docker build context (respecting .dockerignore)."""
    hasher = hashlib.sha256()
    hasher.update(dockerfile_rel.encode("utf-8"))
    hasher.update(b"\x00")
    root = context_dir.resolve()
    dockerignore = DockerIgnore.from_file(root / ".dockerignore")
    has_negations = dockerignore.has_negations()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in DEFAULT_IGNORE_DIRS:
                continue
            rel_sub = (rel_dir / d).as_posix()
            if not has_negations and dockerignore.is_ignored(rel_sub, is_dir=True):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        filenames.sort()
        for name in filenames:
            if is_sensitive_file(name):
                continue
            entry = cur / name
            rel = (rel_dir / name).as_posix()
            if dockerignore.is_ignored(rel, is_dir=False):
                continue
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


def _detect_bridge_runtime(docker_bin: str, container_id: str) -> str:
    """Detect an available bridge runtime inside ``container_id`` (python3, python, node, perl)."""
    proc = subprocess.run(
        [docker_bin, "exec", container_id, "sh", "-c", _RUNTIME_PROBE_CMD],
        capture_output=True,
        timeout=10.0,
        check=False,
    )
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    runtime = out.splitlines()[0].strip() if out else ""
    if proc.returncode != 0 or not runtime:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        detail = f" (stderr: {err})" if err else ""
        raise SandboxError(
            f"No supported proxy bridge runtime (python3, python, node, perl) found in container {container_id}{detail}",
            code="proxy_bridge_failed",
        )
    return runtime


def _bridge_command(docker_bin: str, container_id: str, runtime: str) -> list[str]:
    if runtime in ("python3", "python"):
        return [docker_bin, "exec", "-i", container_id, runtime, "-u", "-c", _CONTAINER_BRIDGE_SCRIPT]
    if runtime == "node":
        return [docker_bin, "exec", "-i", container_id, "node", "-e", _NODE_BRIDGE_SCRIPT]
    if runtime == "perl":
        return [docker_bin, "exec", "-i", container_id, "perl", "-e", _PERL_BRIDGE_SCRIPT]
    raise SandboxError(f"Unsupported proxy bridge runtime {runtime!r}.", code="proxy_bridge_failed")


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

        runtime = _detect_bridge_runtime(docker_bin, container_id)
        self._proc = subprocess.Popen(
            _bridge_command(docker_bin, container_id, runtime),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None

        ready_port, stderr_detail = self._read_ready_port(timeout_s=10.0)
        if ready_port is None:
            self.close()
            detail = stderr_detail or "bridge exited without READY"
            raise SandboxError(
                f"Failed to start sandbox proxy bridge ({runtime}) inside container {container_id}: {detail}",
                code="proxy_bridge_failed",
            )
        self.container_port = ready_port
        self.sandbox_url = f"http://127.0.0.1:{self.container_port}{target_path}"

        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"grad-sbx-proxy-{container_id[:8]}",
            daemon=True,
        )
        self._reader_thread.start()

    def _read_ready_port(self, *, timeout_s: float) -> tuple[int | None, str]:
        assert self._proc.stderr is not None
        port_box: list[int] = []
        err_lines: list[str] = []

        def _read() -> None:
            assert self._proc.stderr is not None
            while True:
                raw = self._proc.stderr.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("READY "):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        port_box.append(int(parts[1]))
                        return
                if line:
                    err_lines.append(line)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        if port_box:
            return port_box[0], ""
        return None, "; ".join(err_lines)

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
        compose_env: Mapping[str, str] | None = None,
        temp_dir: Path | None = None,
    ) -> None:
        self.id = sandbox_id
        self.container_id = container_id
        self.spec = spec
        self._docker_bin = docker_bin
        self._compose_project = compose_project
        self._compose_files = list(compose_files)
        self._compose_env = compose_env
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
        effective_cwd = self._resolve_container_path(cwd) if cwd is not None else self.spec.workdir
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

    _resolve_path = _resolve_container_path

    def _exec_as_root(self, args: Sequence[str], *, timeout_s: float = 30.0) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [self._docker_bin, "exec", "-u", "0", self.container_id, *args],
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )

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
            mk = self._exec_as_root(["mkdir", "-p", parent], timeout_s=30.0)
            if mk.returncode != 0:
                err = mk.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError(f"Failed to create parent directory {parent}: {err}", code="write_file_failed")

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

        if parent == "/logs/verifier" or parent.startswith("/logs/verifier/"):
            self._exec_as_root(["chmod", "-R", "a+rwX", parent], timeout_s=15.0)

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        self._check_open()
        remote = self._resolve_container_path(remote_dir)
        tar_bytes = pack_directory_tar(local_dir)
        mk = self._exec_as_root(["mkdir", "-p", remote], timeout_s=30.0)
        if mk.returncode != 0:
            err = mk.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to create remote directory {remote}: {err}", code="upload_failed")
        proc = subprocess.run(
            [self._docker_bin, "cp", "-", f"{self.container_id}:{remote}"],
            input=tar_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to upload directory to {remote}: {err}", code="upload_failed")
        perm_mode = "a+rwX" if (remote == "/logs/verifier" or remote.startswith("/logs/verifier/")) else "a+rX"
        self._exec_as_root(["chmod", "-R", perm_mode, remote], timeout_s=15.0)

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
                cmd.extend(["down", "-v", "--remove-orphans", "--rmi", "local"])
                subprocess.run(cmd, capture_output=True, env=self._compose_env, check=False, timeout=60.0)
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


# Match COMPOSE_HOST_KEYS in the CLI. Reserve client controls by name so
# project settings like DOCKER_IMAGE_TAG and GIT_SHA remain available.
_COMPOSE_HOST_KEYS = frozenset((
    "PATH", "PATHEXT", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "SHELL", "IFS", "ENV", "BASH_ENV", "COMSPEC", "SYSTEMROOT", "WINDIR",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMW6432", "APPDATA", "LOCALAPPDATA", "TMP", "TEMP", "TMPDIR",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "FTP_PROXY", "SSL_CERT_DIR", "SSL_CERT_FILE", "CURL_CA_BUNDLE",
    "GODEBUG", "GOFLAGS", "GOMAXPROCS", "GOMEMLIMIT", "GOTRACEBACK", "GOROOT", "GOCACHE", "GOENV", "GOPATH", "GOTOOLCHAIN",
    "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_API_VERSION", "DOCKER_CERT_PATH", "DOCKER_TLS", "DOCKER_TLS_VERIFY",
    "DOCKER_AUTH_CONFIG", "DOCKER_CONTENT_TRUST", "DOCKER_CONTENT_TRUST_SERVER", "DOCKER_CUSTOM_HEADERS", "DOCKER_BUILDKIT",
    "DOCKER_DEFAULT_PLATFORM", "DOCKER_CLI_PLUGIN_EXTRA_DIRS", "DOCKER_CLI_HINTS", "DOCKER_CLI_EXPERIMENTAL",
    "COMPOSE_FILE", "COMPOSE_PROJECT_NAME", "COMPOSE_PROFILES", "COMPOSE_PATH_SEPARATOR", "COMPOSE_ENV_FILES",
    "COMPOSE_DISABLE_ENV_FILE", "COMPOSE_CONVERT_WINDOWS_PATHS", "COMPOSE_IGNORE_ORPHANS", "COMPOSE_REMOVE_ORPHANS",
    "COMPOSE_PARALLEL_LIMIT", "COMPOSE_ANSI", "COMPOSE_STATUS_STDOUT", "COMPOSE_PROGRESS", "COMPOSE_MENU",
    "COMPOSE_EXPERIMENTAL", "COMPOSE_BAKE", "COMPOSE_PROVIDER", "COMPOSE_DOCKER_CLI_BUILD",
    "BUILDKIT_HOST", "BUILDKIT_PROGRESS", "BUILDKIT_COLORS", "BUILDX_BUILDER", "BUILDX_CONFIG", "BUILDX_BAKE_FILE",
    "BUILDX_BAKE_FILE_SEPARATOR", "BUILDX_BAKE_GIT_AUTH_HEADER", "BUILDX_BAKE_GIT_AUTH_TOKEN", "BUILDX_BAKE_GIT_SSH",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "XDG_DATA_DIRS", "XDG_CONFIG_DIRS",
    "SSH_AUTH_SOCK", "SSH_AGENT_PID", "SSH_ASKPASS", "SSH_ASKPASS_REQUIRE", "GIT_SSH", "GIT_SSH_COMMAND", "GIT_ASKPASS",
    "GIT_EXEC_PATH", "GIT_CONFIG", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS",
    "GIT_DIR", "GIT_WORK_TREE", "GIT_PROXY_COMMAND", "GIT_SSL_CAINFO", "GIT_SSL_NO_VERIFY", "GIT_ALLOW_PROTOCOL",
    "GCONV_PATH", "LOCPATH", "NLSPATH", "TZDIR", "BROWSER", "PAGER", "EDITOR", "RUBYOPT", "PERL5OPT", "PYTHONHOME", "PYTHONPATH", "NODE_OPTIONS",
))


def _compose_task_variable(name: str) -> bool:
    if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
        return False
    key = name.upper()
    return key not in _COMPOSE_HOST_KEYS and not key.startswith(("LD_", "DYLD_", "GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))


class DockerProvider(SandboxProvider):
    """Provisions isolated sandboxes using the local ``docker`` and ``docker compose`` CLI."""

    name = "docker"
    supports_compose = True
    supports_compose_imports = True
    filters_compose_env = True
    supports_snapshots = True

    def __init__(
        self,
        *,
        docker_bin: str = "docker",
        pids_limit: int = 512,
        stream_build_progress: bool = False,
    ) -> None:
        self.docker_bin = docker_bin
        self.pids_limit = pids_limit
        self.stream_build_progress = stream_build_progress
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
            build_cmd = [self.docker_bin, "build", "-t", tag, "-f", dockerfile_abs, str(context_dir)]
            stream = self.stream_build_progress or os.environ.get("GRAD_STREAM_BUILD_PROGRESS") == "1"
            if stream:
                build_proc = subprocess.run(
                    build_cmd,
                    stdout=sys.stderr,
                    stderr=sys.stderr,
                    check=False,
                )
                if build_proc.returncode != 0:
                    raise SandboxError(
                        f"docker build failed for {dockerfile} (exit {build_proc.returncode})",
                        code="docker_build_failed",
                    )
            else:
                build_proc = subprocess.run(
                    build_cmd,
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
        if spec.shm_size_mb is not None:
            cmd.extend(["--shm-size", f"{spec.shm_size_mb}m"])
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

    def _resolve_compose_project(
        self, project: str, manifest: Path, env: Mapping[str, str]
    ) -> dict[str, Any]:
        # Inspect the effective services before creating containers. Do not write
        # the rendered document or echo it in errors: it may contain private values.
        cmd = [
            self.docker_bin, "compose", "-p", project, "-f", str(manifest),
            "config", "--format", "json", "--no-env-resolution",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, env=env, timeout=60, check=False)
            if result.returncode and b"--no-env-resolution" in result.stderr and b"unknown flag" in result.stderr:
                # Earlier Compose v2 can render JSON without this optimization.
                # Still validate the resolved services, including YAML merges.
                result = subprocess.run(cmd[:-1], capture_output=True, env=env, timeout=60, check=False)
            if result.returncode:
                raise SandboxError("Could not resolve Compose services. Check 'docker compose config' locally.", code="invalid_spec")
            doc = json.loads(result.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise SandboxError("Could not read the resolved Compose project.", code="docker_compose_failed") from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("services"), dict):
            raise SandboxError("Expected resolved Compose services.", code="invalid_spec")
        # Compose normalizes local binds to absolute paths. Restore project-relative
        # paths for the same checks we apply to the root file, without widening it.
        root = manifest.parent.resolve()
        for service in doc["services"].values():
            for volume in service.get("volumes") or []:
                if volume.get("type") == "bind":
                    source = Path(volume["source"]).resolve()
                    if not source.is_relative_to(root):
                        raise SandboxError("Imported Compose bind leaves the project.", status=422, code="unsafe_compose_spec")
                    volume["source"] = str(source.relative_to(root))
        return doc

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
            project_dir = temp_dir
            compose_files.append(str(compose_path))
        else:
            assert spec.compose_file is not None
            compose_path = Path(spec.compose_file).expanduser().resolve()
            if not compose_path.is_file():
                raise SandboxError(f"Compose file does not exist: {compose_path}", code="invalid_spec")
            compose_text = compose_path.read_text(encoding="utf-8")
            project_dir = compose_path.parent
            compose_files.append(str(compose_path))

        # Compose interpolates the manifest again on ps and down, including rollback.
        compose_env = os.environ.copy()
        try:
            ignored = [key for key in spec.env if not _compose_task_variable(key)]
            if ignored:
                warnings.warn(
                    f"Ignoring reserved or invalid Compose keys {ignored!r}. Rename them to use them as project variables.",
                    stacklevel=2,
                )
            compose_env.update((key, value) for key, value in spec.env.items() if key not in ignored)
            # Check literal host paths first. Compose resolves YAML merges,
            # includes and extensions before we validate and limit every service.
            validate_compose_yaml(compose_text, project_dir=project_dir)
            parsed_compose = self._resolve_compose_project(project, compose_path, compose_env)
            services = _validate_compose_document(parsed_compose, project_dir, True)
        except Exception:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise

        primary = spec.primary_service or spec.resolved_primary_service()
        if not primary:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise SandboxError(
                "Could not detect primary_service from Compose YAML; pass primary_service= explicitly.",
                code="invalid_spec",
            )

        if temp_dir is None:
            temp_dir = Path(tempfile.mkdtemp(prefix=f"{project}-"))
        override_lines: list[str] = ["services:"]
        for svc_name in services:
            override_lines.append(f"  {json.dumps(svc_name)}:")
            override_lines.append(f"    cpus: {spec.cpu:g}")
            override_lines.append(f"    mem_limit: {spec.memory_mb}m")
            override_lines.append(f"    pids_limit: {self.pids_limit}")
            if spec.shm_size_mb is not None:
                override_lines.append(f"    shm_size: {spec.shm_size_mb}m")
            if spec.network != "none":
                override_lines.append("    extra_hosts:")
                override_lines.append('      - "host.docker.internal:host-gateway"')

        if spec.network == "none":
            override_lines.append("networks:")
            override_lines.append("  default:")
            override_lines.append("    internal: true")
            raw_nets = parsed_compose.get("networks")
            if isinstance(raw_nets, Mapping):
                for net_name in raw_nets:
                    net_str = str(net_name)
                    if net_str != "default":
                        override_lines.append(f"  {json.dumps(net_str)}:")
                        override_lines.append("    internal: true")

        override_path = temp_dir / "grad-override.yaml"
        override_path.write_text("\n".join(override_lines) + "\n", encoding="utf-8")
        compose_files.append(str(override_path))

        up_cmd = [self.docker_bin, "compose", "-p", project]
        for cf in compose_files:
            up_cmd.extend(["-f", cf])
        wait_timeout = max(10, int(min(spec.timeout_s, 300.0)))
        up_cmd.extend(["up", "-d", "--wait", "--wait-timeout", str(wait_timeout)])

        try:
            up_proc = subprocess.run(up_cmd, capture_output=True, env=compose_env, check=False)
            if up_proc.returncode != 0:
                err = up_proc.stderr.decode("utf-8", errors="replace").strip()
                out = up_proc.stdout.decode("utf-8", errors="replace").strip()
                self._teardown_compose(project, compose_files, temp_dir, compose_env)
                raise SandboxError(
                    f"docker compose up failed for project {project}: {err or out}",
                    code="docker_compose_failed",
                )

            ps_cmd = [self.docker_bin, "compose", "-p", project]
            for cf in compose_files:
                ps_cmd.extend(["-f", cf])
            ps_cmd.extend(["ps", "-q", primary])
            ps_proc = subprocess.run(ps_cmd, capture_output=True, env=compose_env, check=False)
            container_ids = [line.strip() for line in ps_proc.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]
            if ps_proc.returncode != 0 or not container_ids:
                err = ps_proc.stderr.decode("utf-8", errors="replace").strip()
                self._teardown_compose(project, compose_files, temp_dir, compose_env)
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
                compose_env=compose_env,
                temp_dir=temp_dir,
            )
        except SandboxError:
            raise
        except OSError as exc:
            self._teardown_compose(project, compose_files, temp_dir, compose_env)
            raise SandboxError(f"Failed to invoke docker compose: {exc}", code="docker_unavailable") from exc

    def _teardown_compose(
        self, project: str, compose_files: Sequence[str], temp_dir: Path | None, compose_env: Mapping[str, str]
    ) -> None:
        cmd = [self.docker_bin, "compose", "-p", project]
        for cf in compose_files:
            cmd.extend(["-f", cf])
        cmd.extend(["down", "-v", "--remove-orphans", "--rmi", "local"])
        try:
            subprocess.run(cmd, capture_output=True, env=compose_env, check=False, timeout=60.0)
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
                    [self.docker_bin, "compose", "-p", proj, "down", "-v", "--remove-orphans", "--rmi", "local"],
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
