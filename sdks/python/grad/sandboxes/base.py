"""Core sandbox abstractions for isolated RL rollouts and agent evaluations."""

from __future__ import annotations

import base64
import gzip
import io
import math
import os
import posixpath
import re
import tarfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .._errors import GradError

__all__ = [
    "DEFAULT_IGNORE_DIRS",
    "DockerIgnore",
    "ExecResult",
    "MAX_CONTEXT_BYTES",
    "Sandbox",
    "SandboxError",
    "SandboxProvider",
    "SandboxSpec",
    "SandboxTimeoutError",
    "detect_compose_primary_service",
    "is_sensitive_file",
    "pack_directory_tar",
    "pack_directory_tar_gz",
    "resolve_dockerfile_context",
    "unpack_tar_safe",
    "unpack_tar_gz_safe",
    "validate_remote_path",
]

MAX_CONTEXT_BYTES = 64 * 1024 * 1024
"""Maximum compressed build/compose context size (64 MiB)."""

_MAX_EXTRACT_BYTES = 512 * 1024 * 1024
_PREFERRED_PRIMARY_SERVICES = ("main", "client", "app")
_NETWORK_MODES = ("none", "egress_allowlist", "full")
_SERVICE_KEY_RE = re.compile(r"""^([ \t]+)(['"]?)([A-Za-z0-9._-]+)\2\s*:""")

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".aws",
        ".ssh",
    }
)


def is_sensitive_file(name: str) -> bool:
    """Return True for credential/secret files excluded by default from archives."""
    lower = name.lower()
    if lower == ".env" or (lower.startswith(".env.") and lower != ".env.example"):
        return True
    if lower.endswith((".pem", ".key")):
        return True
    if lower.startswith(("id_rsa", "id_ed25519")):
        return True
    return False


def _compile_dockerignore_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a single normalized .dockerignore pattern (POSIX relative path) to a regex."""
    parts: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    parts.append("(?:.+/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "[":
            end = i + 1
            negate = pattern.startswith("!", end)
            end += int(negate)
            members = []
            while end < n and pattern[end] != "]":
                if os.name == "posix" and pattern[end] == "\\" and end + 1 < n:
                    end += 1
                    members.append(re.escape(pattern[end]))
                else:
                    member = pattern[end]
                    members.append(member if member == "-" or (member == "^" and not members and not negate) else re.escape(member))
                end += 1
            if end == n:
                parts.append(re.escape(ch))
                i += 1
            else:
                parts.append("[" + ("^" if negate else "") + "".join(members) + "]")
                i = end + 1
        else:
            parts.append(re.escape(ch))
            i += 1
    body = "".join(parts)
    # A pattern matches either the exact path or anything beneath it as a directory prefix.
    return re.compile(f"^{body}(?:/.*)?$")


class DockerIgnore:
    """Matcher implementing Docker's ``.dockerignore`` rules (comments, globs, ``**``, ``!`` negation)."""

    def __init__(self, rules: Sequence[tuple[bool, re.Pattern[str], bool]]) -> None:
        self._rules = list(rules)

    @classmethod
    def from_file(cls, path: Path) -> DockerIgnore:
        if not path.is_file():
            return cls(())
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return cls(())
        return cls.from_text(text)

    @classmethod
    def from_text(cls, text: str) -> DockerIgnore:
        rules: list[tuple[bool, re.Pattern[str], bool]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            negated = False
            if line.startswith("!"):
                negated = True
                line = line[1:].strip()
                if not line:
                    continue
            dir_only = line.endswith("/")
            cleaned = posixpath.normpath(line.lstrip("/").rstrip("/"))
            if cleaned in ("", "."):
                continue
            rules.append((negated, _compile_dockerignore_pattern(cleaned), dir_only))
        return cls(rules)

    def has_negations(self) -> bool:
        return any(neg for neg, _, _ in self._rules)

    def is_ignored(self, rel_posix_path: str, *, is_dir: bool = False) -> bool:
        norm = rel_posix_path.strip("/")
        if not norm or norm == ".":
            return False
        ignored = False
        for negated, regex, dir_only in self._rules:
            if dir_only and not is_dir:
                # Still match files inside the ignored directory via (?:/.*)? if parent path matched.
                if "/" not in norm:
                    continue
            if regex.match(norm):
                ignored = not negated
        return ignored


class SandboxError(GradError):
    """A sandbox lifecycle, execution, or file-transfer failure."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str = "sandbox_error",
        request_id: str | None = None,
    ) -> None:
        super().__init__(message, status=status, code=code, request_id=request_id)


class SandboxTimeoutError(SandboxError, TimeoutError):
    """A sandbox operation exceeded its timeout."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str = "sandbox_timeout",
        request_id: str | None = None,
    ) -> None:
        super().__init__(message, status=status, code=code, request_id=request_id)


def validate_remote_path(path: str) -> str:
    """Validate a path inside a sandbox (non-empty, no NUL bytes)."""
    if not isinstance(path, str) or not path.strip():
        raise SandboxError("Sandbox path must be a non-empty string.", code="invalid_path")
    if "\x00" in path:
        raise SandboxError(f"Sandbox path contains NUL byte: {path!r}.", code="invalid_path")
    return path


def detect_compose_primary_service(compose_yaml: str) -> str | None:
    """Detect the primary service in a Compose YAML document without external YAML parsers.

    Prefers ``main``, ``client``, ``app`` in that order, falling back to the first service.
    """
    services: list[str] = []
    in_services = False
    service_indent: int | None = None

    for raw_line in compose_yaml.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if not in_services:
            if indent == 0 and re.match(r"""^(['"]?)services\1\s*:""", stripped):
                in_services = True
            continue

        if indent == 0:
            break

        if service_indent is None:
            service_indent = indent

        if indent == service_indent:
            match = _SERVICE_KEY_RE.match(raw_line)
            if match:
                services.append(match.group(3))

    if not services:
        return None
    for preferred in _PREFERRED_PRIMARY_SERVICES:
        if preferred in services:
            return preferred
    return services[0]


def resolve_dockerfile_context(dockerfile: str | Path) -> tuple[Path, str]:
    """Return ``(context_dir, relative_dockerfile_name)`` for a Dockerfile file or directory."""
    raw_path = Path(dockerfile).expanduser()
    if not raw_path.exists():
        raise SandboxError(f"Dockerfile path does not exist: {raw_path}", code="invalid_spec")
    resolved = raw_path.resolve()
    if resolved.is_dir():
        candidate = resolved / "Dockerfile"
        if not candidate.is_file():
            raise SandboxError(f"No Dockerfile found in directory: {resolved}", code="invalid_spec")
        return resolved, "Dockerfile"
    if not resolved.is_file():
        raise SandboxError(f"Dockerfile path is not a file or directory: {resolved}", code="invalid_spec")
    return resolved.parent, resolved.name


def _add_directory_to_tar(
    tar: tarfile.TarFile,
    root: Path,
    *,
    max_uncompressed_bytes: int,
    respect_ignores: bool = True,
) -> None:
    root_resolved = root.resolve()
    if not root_resolved.is_dir():
        raise SandboxError(f"Context directory does not exist: {root}", code="invalid_context")

    dockerignore = (
        DockerIgnore.from_file(root_resolved / ".dockerignore")
        if respect_ignores
        else DockerIgnore(())
    )
    has_negations = dockerignore.has_negations()

    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(root_resolved)

        kept_dirs: list[str] = []
        for name in dirnames:
            if respect_ignores and name in DEFAULT_IGNORE_DIRS:
                continue
            entry = current_dir / name
            rel_sub = (rel_dir / name).as_posix()
            if entry.is_symlink():
                target = entry.resolve()
                if not _is_within(target, root_resolved):
                    raise SandboxError(
                        f"Symlink {entry.relative_to(root_resolved)} escapes context directory {root_resolved}.",
                        code="unsafe_context",
                    )
            if respect_ignores and not has_negations and dockerignore.is_ignored(rel_sub, is_dir=True):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in filenames:
            if respect_ignores and is_sensitive_file(name):
                continue
            entry = current_dir / name
            rel_path = (rel_dir / name).as_posix()
            if respect_ignores and dockerignore.is_ignored(rel_path, is_dir=False):
                continue
            if entry.is_symlink():
                link_target = os.readlink(entry)
                if os.path.isabs(link_target):
                    resolved_target = Path(link_target).resolve()
                else:
                    resolved_target = (entry.parent / link_target).resolve()
                if not _is_within(resolved_target, root_resolved):
                    raise SandboxError(
                        f"Symlink {rel_path!r} -> {link_target!r} escapes context directory.",
                        code="unsafe_context",
                    )
                info = tarfile.TarInfo(name=rel_path)
                info.type = tarfile.SYMTYPE
                info.linkname = link_target
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tar.addfile(info)
                continue

            if not entry.is_file():
                continue

            st = entry.stat()
            total_bytes += st.st_size
            if total_bytes > max_uncompressed_bytes:
                raise SandboxError(
                    f"Context directory {root} exceeds maximum uncompressed size of {max_uncompressed_bytes} bytes.",
                    code="context_too_large",
                )
            info = tar.gettarinfo(str(entry), arcname=rel_path)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with entry.open("rb") as fh:
                tar.addfile(info, fh)


def _is_within(target: Path, root: Path) -> bool:
    try:
        target.relative_to(root)
        return True
    except ValueError:
        return False


def pack_directory_tar(
    root: str | Path,
    *,
    max_bytes: int = MAX_CONTEXT_BYTES,
    respect_ignores: bool = True,
) -> bytes:
    """Pack a local directory into a deterministic uncompressed tar archive with safety checks."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        _add_directory_to_tar(
            tar,
            Path(root),
            max_uncompressed_bytes=max_bytes,
            respect_ignores=respect_ignores,
        )
    return buf.getvalue()


def pack_directory_tar_gz(
    root: str | Path,
    *,
    max_bytes: int = MAX_CONTEXT_BYTES,
    respect_ignores: bool = True,
) -> bytes:
    """Pack a local directory into a deterministic gzipped tar archive with safety checks.

    Honors ``.dockerignore`` and default exclusions (``.git``, ``node_modules``, ``.venv``,
    ``__pycache__``, ``.env``, ``*.pem``, ``*.key``, etc.) and caps the **compressed** archive
    size at ``max_bytes`` (default 64 MiB).
    """
    buf = io.BytesIO()
    uncompressed_cap = max(_MAX_EXTRACT_BYTES, max_bytes)
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            _add_directory_to_tar(
                tar,
                Path(root),
                max_uncompressed_bytes=uncompressed_cap,
                respect_ignores=respect_ignores,
            )
    data = buf.getvalue()
    if len(data) > max_bytes:
        raise SandboxError(
            f"Compressed context archive ({len(data)} bytes) exceeds maximum size of {max_bytes} bytes.",
            code="context_too_large",
        )
    return data


def _extract_tar_stream(tar: tarfile.TarFile, dest_dir: Path, *, max_bytes: int, strip_leading: str | None = None) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    total_bytes = 0

    for member in tar.getmembers():
        raw_name = member.name.lstrip("/")
        if member.name.startswith("/"):
            raise SandboxError(f"Archive member has absolute path: {member.name!r}.", code="unsafe_archive")
        parts = Path(raw_name).parts
        if any(part == ".." for part in parts):
            raise SandboxError(f"Archive member escapes destination: {member.name!r}.", code="unsafe_archive")

        if strip_leading is not None and parts and parts[0] == strip_leading:
            parts = parts[1:]

        if not parts or parts == (".",):
            continue

        rel_path = Path(*parts)
        target_path = (dest_resolved / rel_path).resolve()
        if not _is_within(target_path, dest_resolved):
            raise SandboxError(f"Archive member escapes destination: {member.name!r}.", code="unsafe_archive")

        if member.isdir():
            target_path.mkdir(parents=True, exist_ok=True)
            continue

        if member.issym():
            link_target = member.linkname
            if os.path.isabs(link_target):
                raise SandboxError(f"Archive symlink uses absolute target: {link_target!r}.", code="unsafe_archive")
            resolved_link = (target_path.parent / link_target).resolve()
            if not _is_within(resolved_link, dest_resolved):
                raise SandboxError(
                    f"Archive symlink {member.name!r} -> {link_target!r} escapes destination.",
                    code="unsafe_archive",
                )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists() or target_path.is_symlink():
                target_path.unlink()
            os.symlink(link_target, target_path)
            continue

        if member.islnk():
            link_target = member.linkname
            if os.path.isabs(link_target) or ".." in Path(link_target).parts:
                raise SandboxError(f"Archive hardlink escapes destination: {link_target!r}.", code="unsafe_archive")
            resolved_link = (dest_resolved / link_target).resolve()
            if not _is_within(resolved_link, dest_resolved):
                raise SandboxError(f"Archive hardlink escapes destination: {link_target!r}.", code="unsafe_archive")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists() or target_path.is_symlink():
                target_path.unlink()
            os.link(resolved_link, target_path)
            continue

        if not member.isfile():
            raise SandboxError(f"Archive contains unsupported special file: {member.name!r}.", code="unsafe_archive")

        total_bytes += member.size
        if total_bytes > max_bytes:
            raise SandboxError(
                f"Extracted archive exceeds maximum size of {max_bytes} bytes.",
                code="archive_too_large",
            )

        target_path.parent.mkdir(parents=True, exist_ok=True)
        extracted = tar.extractfile(member)
        if extracted is None:
            continue
        with extracted, target_path.open("wb") as out:
            while True:
                chunk = extracted.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        try:
            os.chmod(target_path, member.mode & 0o777)
        except OSError:
            pass


def unpack_tar_safe(
    data: bytes,
    dest_dir: str | Path,
    *,
    max_bytes: int = _MAX_EXTRACT_BYTES,
    strip_leading: str | None = None,
) -> None:
    """Safely extract an uncompressed tar archive into ``dest_dir``."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            _extract_tar_stream(tar, Path(dest_dir), max_bytes=max_bytes, strip_leading=strip_leading)
    except SandboxError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise SandboxError(f"Failed to extract tar archive: {exc}", code="invalid_archive") from exc


def unpack_tar_gz_safe(
    data: bytes,
    dest_dir: str | Path,
    *,
    max_bytes: int = _MAX_EXTRACT_BYTES,
    strip_leading: str | None = None,
) -> None:
    """Safely extract a gzipped tar archive into ``dest_dir``."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            _extract_tar_stream(tar, Path(dest_dir), max_bytes=max_bytes, strip_leading=strip_leading)
    except SandboxError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise SandboxError(f"Failed to extract tar.gz archive: {exc}", code="invalid_archive") from exc


@dataclass
class SandboxSpec:
    """Declarative specification for a single-container, Compose, or snapshot-backed sandbox."""

    image: str | None = None
    dockerfile: str | Path | None = None
    compose_file: str | Path | None = None
    compose_yaml: str | None = None
    primary_service: str | None = None
    snapshot_id: str | None = None
    cpu: float = 2.0
    memory_mb: int = 2048
    disk_mb: int = 10240
    shm_size_mb: int | None = None
    gpu: int = 0
    network: Literal["none", "egress_allowlist", "full"] = "none"
    egress_allowlist: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    workdir: str = "/workspace"
    timeout_s: float = 1800.0
    labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.compose_file is not None and self.compose_yaml is not None:
            raise ValueError("Specify either compose_file or compose_yaml, not both.")
        if isinstance(self.cpu, bool) or not isinstance(self.cpu, (int, float)) or not math.isfinite(self.cpu) or self.cpu <= 0:
            raise ValueError(f"cpu must be a positive finite number, got {self.cpu!r}.")
        self.cpu = float(self.cpu)
        if isinstance(self.memory_mb, bool) or not isinstance(self.memory_mb, int) or self.memory_mb <= 0:
            raise ValueError(f"memory_mb must be a positive integer, got {self.memory_mb!r}.")
        if isinstance(self.disk_mb, bool) or not isinstance(self.disk_mb, int) or self.disk_mb <= 0:
            raise ValueError(f"disk_mb must be a positive integer, got {self.disk_mb!r}.")
        if self.shm_size_mb is not None and (
            isinstance(self.shm_size_mb, bool) or not isinstance(self.shm_size_mb, int) or self.shm_size_mb <= 0
        ):
            raise ValueError(f"shm_size_mb must be a positive integer when set, got {self.shm_size_mb!r}.")
        if isinstance(self.gpu, bool) or not isinstance(self.gpu, int) or self.gpu < 0:
            raise ValueError(f"gpu must be a non-negative integer, got {self.gpu!r}.")
        if self.network not in _NETWORK_MODES:
            raise ValueError(f"network must be one of {_NETWORK_MODES}, got {self.network!r}.")
        if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive finite number, got {self.timeout_s!r}.")
        self.timeout_s = float(self.timeout_s)
        if not isinstance(self.workdir, str) or not self.workdir.strip() or "\x00" in self.workdir:
            raise ValueError(f"workdir must be a non-empty path without NUL bytes, got {self.workdir!r}.")
        if not isinstance(self.egress_allowlist, tuple):
            self.egress_allowlist = tuple(str(h) for h in self.egress_allowlist)

    @property
    def is_compose(self) -> bool:
        """True when this spec launches a multi-service Docker Compose stack."""
        return self.compose_file is not None or self.compose_yaml is not None

    def resolved_primary_service(self) -> str | None:
        """The Compose service where commands exec, auto-detected when omitted."""
        if self.primary_service:
            return self.primary_service
        if self.compose_yaml is not None:
            return detect_compose_primary_service(self.compose_yaml)
        if self.compose_file is not None:
            path = Path(self.compose_file).expanduser()
            if path.is_file():
                return detect_compose_primary_service(path.read_text(encoding="utf-8"))
        return None

    def validate_source(self) -> None:
        """Ensure at least one container/VM source is configured."""
        if (
            self.image is None
            and self.dockerfile is None
            and self.compose_file is None
            and self.compose_yaml is None
            and self.snapshot_id is None
        ):
            raise SandboxError(
                "SandboxSpec requires one of image, dockerfile, compose_file, compose_yaml, or snapshot_id.",
                code="invalid_spec",
            )

    def to_wire(self, *, max_context_bytes: int = MAX_CONTEXT_BYTES) -> dict[str, Any]:
        """Serialize this spec to a JSON-compatible dictionary.

        Packs Dockerfile or Compose build contexts as base64 gzipped tarballs, rejecting
        path-traversal symlinks and contexts over ``max_context_bytes`` (default 64 MiB).
        """
        self.validate_source()
        payload: dict[str, Any] = {
            "cpu": self.cpu,
            "memory_mb": self.memory_mb,
            "disk_mb": self.disk_mb,
            "gpu": self.gpu,
            "network": self.network,
            "egress_allowlist": list(self.egress_allowlist),
            "env": dict(self.env),
            "workdir": self.workdir,
            "timeout_s": self.timeout_s,
            "labels": dict(self.labels),
        }
        if self.shm_size_mb is not None:
            payload["shm_size_mb"] = self.shm_size_mb
        if self.image is not None:
            payload["image"] = self.image
        if self.snapshot_id is not None:
            payload["snapshot_id"] = self.snapshot_id

        if self.dockerfile is not None:
            context_dir, dockerfile_rel = resolve_dockerfile_context(self.dockerfile)
            tar_gz = pack_directory_tar_gz(context_dir, max_bytes=max_context_bytes)
            payload["dockerfile_tar_b64"] = base64.b64encode(tar_gz).decode("ascii")
            if dockerfile_rel != "Dockerfile":
                payload["dockerfile_path"] = dockerfile_rel

        if self.compose_file is not None:
            compose_path = Path(self.compose_file).expanduser()
            if not compose_path.is_file():
                raise SandboxError(f"Compose file does not exist: {compose_path}", code="invalid_spec")
            resolved = compose_path.resolve()
            compose_text = resolved.read_text(encoding="utf-8")
            tar_gz = pack_directory_tar_gz(resolved.parent, max_bytes=max_context_bytes)
            payload["compose_yaml"] = compose_text
            payload["compose_files_tar_b64"] = base64.b64encode(tar_gz).decode("ascii")
            primary = self.primary_service or detect_compose_primary_service(compose_text)
            if primary:
                payload["primary_service"] = primary
        elif self.compose_yaml is not None:
            payload["compose_yaml"] = self.compose_yaml
            primary = self.primary_service or detect_compose_primary_service(self.compose_yaml)
            if primary:
                payload["primary_service"] = primary
        elif self.primary_service is not None:
            payload["primary_service"] = self.primary_service

        return payload


@dataclass(frozen=True)
class ExecResult:
    """Outcome of executing one command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        """True when the command exited 0 and did not time out."""
        return self.exit_code == 0 and not self.timed_out

    @property
    def output(self) -> str:
        """Combined stdout and stderr."""
        if self.stdout and self.stderr:
            sep = "" if self.stdout.endswith("\n") else "\n"
            return f"{self.stdout}{sep}{self.stderr}"
        return self.stdout or self.stderr


class Sandbox(ABC):
    """One live isolated sandbox handle (local container or Compose stack)."""

    id: str
    provider_name: str
    spec: SandboxSpec

    @abstractmethod
    def exec(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 60.0,
        stdin: str | bytes | None = None,
    ) -> ExecResult:
        """Run a command inside the sandbox."""

    @abstractmethod
    def read_file(self, path: str) -> bytes:
        """Read a file's raw bytes from the sandbox."""

    def read_text(self, path: str, *, encoding: str = "utf-8", errors: str = "replace") -> str:
        """Read a file from the sandbox as decoded text."""
        return self.read_file(path).decode(encoding, errors=errors)

    @abstractmethod
    def write_file(self, path: str, data: bytes | str) -> None:
        """Write raw bytes or UTF-8 text to a file in the sandbox (creating parent dirs)."""

    @abstractmethod
    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        """Upload a local directory into ``remote_dir`` inside the sandbox."""

    @abstractmethod
    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        """Download ``remote_dir`` from the sandbox into ``local_dir``."""

    def snapshot(self, name: str | None = None) -> str:
        """Create a reusable snapshot of this sandbox's state and return its snapshot id."""
        raise NotImplementedError(f"{self.provider_name} does not support sandbox snapshots.")

    def expose_proxy(self, target_url: str, *, token: str | None = None) -> str:
        """Expose a host/inference proxy URL so processes inside the sandbox can reach it."""
        raise NotImplementedError(f"{self.provider_name} does not support expose_proxy().")

    @abstractmethod
    def close(self) -> None:
        """Destroy the sandbox and release all resources (idempotent)."""

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class SandboxProvider(ABC):
    """Factory that provisions :class:`Sandbox` instances for a :class:`SandboxSpec`."""

    name: str
    supports_compose: bool = False
    supports_snapshots: bool = False

    @abstractmethod
    def create(
        self,
        spec: SandboxSpec,
        *,
        rollout_id: str | None = None,
        ttl_s: float | None = None,
    ) -> Sandbox:
        """Provision a new live sandbox."""

    def close(self) -> None:
        """Release any provider-level resources (HTTP pools, background threads)."""
        return None

    def __enter__(self) -> SandboxProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
