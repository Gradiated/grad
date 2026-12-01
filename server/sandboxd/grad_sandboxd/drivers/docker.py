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


def _parse_compose_services(compose_yaml: str) -> list[str]:
    return validate_compose_yaml(compose_yaml, allow_ports=False)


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
    ) -> None:
        self.docker_bin = docker_bin
        self.work_dir = work_dir or Path(
            os.environ.get("GRAD_SANDBOX_DOCKER_WORKDIR", tempfile.gettempdir())
        ) / "grad-sandboxd-docker"
        self.runner = runner
        self.proxy_advertise_host = proxy_advertise_host or os.environ.get(
            "GRAD_SANDBOX_DOCKER_PROXY_HOST", "host.docker.internal"
        )
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._build_locks: dict[str, asyncio.Lock] = {}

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

        for k, v in spec.labels.items():
            cmd.extend(["--label", f"grad.user.{_sanitize_name(k)}={v}"])

        if spec.network == "none":
            cmd.extend(["--network", "none"])
        elif spec.network in ("full", "bridge"):
            cmd.extend(["--network", "bridge"])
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
                'mkdir -p "$1" && trap "exit 0" TERM INT; while :; do sleep 3600 & wait $!; done',
                "--",
                spec.workdir,
            ]
        )

        res = await self.runner(cmd, None, 120.0, None)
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
        primary = spec.primary_service or services[0]
        if primary not in services:
            raise SandboxError(
                "invalid_spec",
                f"primary_service {primary!r} not found in compose services {services}",
                400,
            )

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
            if spec.network == "none":
                override_file = project_dir / "docker-compose.grad-override.yml"
                override_file.write_text(
                    _build_internal_network_override(spec.compose_yaml),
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
        except Exception:
            await self.runner(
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
        res = await self.runner([self.docker_bin, "cp", f"{cid}:{path}", "-"], None, 60.0, None)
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

        # Ensure parent directory exists
        await self.runner(
            [self.docker_bin, "exec", cid, "mkdir", "-p", parent_dir],
            None,
            15.0,
            None,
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

    async def upload_archive(
        self, handle: SandboxHandle, dest: str, tar_gz_bytes: bytes
    ) -> None:
        dest = validate_abs_path(dest, "dest")
        safe_tar = validate_tar_gz(tar_gz_bytes)
        cid = str(handle.metadata["container_id"])

        await self.runner(
            [self.docker_bin, "exec", cid, "mkdir", "-p", dest],
            None,
            15.0,
            None,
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

    async def download_archive(self, handle: SandboxHandle, src: str) -> bytes:
        src = validate_abs_path(src, "src")
        cid = str(handle.metadata["container_id"])

        res = await self.runner(
            [self.docker_bin, "cp", f"{cid}:{src}", "-"],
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
        return await proxy_manager.tcp_sandbox_url(route, host_override=self.proxy_advertise_host)

    async def destroy(self, handle: SandboxHandle) -> None:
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
