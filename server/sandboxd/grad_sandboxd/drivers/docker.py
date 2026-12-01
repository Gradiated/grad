"""Docker single-container and Docker Compose multi-service sandbox driver."""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import logging
import os
import posixpath
import shutil
import tarfile
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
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


def _parse_compose_services(compose_yaml: str) -> list[str]:
    try:
        parsed = yaml.safe_load(compose_yaml)
    except yaml.YAMLError as exc:
        raise SandboxError("invalid_spec", f"Invalid compose_yaml: {exc}", 400) from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("services"), dict):
        raise SandboxError("invalid_spec", "compose_yaml must define a 'services' mapping", 400)
    services = list(parsed["services"].keys())
    if not services:
        raise SandboxError("invalid_spec", "compose_yaml must define at least one service", 400)
    return [str(s) for s in services]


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

    async def is_available(self) -> bool:
        if self.runner is default_command_runner and shutil.which(self.docker_bin) is None:
            return False
        res = await self.runner([self.docker_bin, "info", "--format", "{{.ServerVersion}}"], None, 5.0, None)
        return res.returncode == 0

    def owns_snapshot(self, snapshot_id: str) -> bool:
        return snapshot_id in self._snapshots

    async def create(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        if spec.compose_yaml:
            return await self._create_compose(sandbox_id, spec)
        return await self._create_single(sandbox_id, spec)

    async def _create_single(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        built_image: str | None = None
        image: str

        if spec.snapshot_id:
            snap_meta = self._snapshots.get(spec.snapshot_id)
            if snap_meta is None:
                raise SnapshotNotFoundError(spec.snapshot_id)
            image = str(snap_meta["image"])
        elif spec.dockerfile_tar_b64:
            built_image = f"grad-sbx-build-{_sanitize_name(sandbox_id)}:latest"
            await self._build_dockerfile_image(
                sandbox_id,
                spec.dockerfile_tar_b64,
                built_image,
                dockerfile_path=spec.dockerfile_path,
            )
            image = built_image
        elif spec.image:
            image = spec.image
        else:
            raise SandboxError("invalid_spec", "No image, dockerfile, compose, or snapshot provided", 422)

        container_name = f"grad-sbx-{_sanitize_name(sandbox_id)}"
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
            # egress_allowlist mode uses isolated bridge network with egress metadata
            cmd.extend(["--network", "bridge"])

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
            if built_image:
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
                "image": image,
            },
        )

    async def _build_dockerfile_image(
        self,
        sandbox_id: str,
        dockerfile_tar_b64: str,
        image_tag: str,
        *,
        dockerfile_path: str | None = None,
    ) -> None:
        try:
            raw = base64.b64decode(dockerfile_tar_b64)
        except Exception as exc:
            raise InvalidArchiveError(f"Invalid base64 in dockerfile_tar_b64: {exc}") from exc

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
            if built_image:
                await self.runner([self.docker_bin, "rmi", "-f", str(built_image)], None, 30.0, None)
        handle.status = "stopped"
