"""OCI Image -> Ext4 Rootfs Builder and Copy-on-Write Cache for Firecracker microVMs."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import stat
import tempfile
from pathlib import Path

from ..models import SandboxError
from .docker import CommandRunner, default_command_runner

logger = logging.getLogger(__name__)

GUEST_INIT_SCRIPT = """#!/bin/sh
set -eu
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

mount -t proc proc /proc 2>/dev/null || true
mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /run /tmp /workspace
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true
mount -t tmpfs tmpfs /run 2>/dev/null || true

if command -v ip >/dev/null 2>&1; then
    ip link set lo up 2>/dev/null || true
    ip addr add 127.0.0.1/8 dev lo 2>/dev/null || true
elif command -v ifconfig >/dev/null 2>&1; then
    ifconfig lo 127.0.0.1 up 2>/dev/null || true
fi

hostname grad-sandbox 2>/dev/null || true

exec python3 /sbin/grad-guest-agent --vsock-port "${GRAD_GUEST_VSOCK_PORT:-5252}"
"""


class RootfsBuilder:
    """Builds and caches ext4 rootfs images from OCI images for Firecracker."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        guest_agent_src: Path | None = None,
        export_backend: str = "docker",
        docker_bin: str = "docker",
        mkfs_bin: str = "mkfs.ext4",
        runner: CommandRunner = default_command_runner,
    ) -> None:
        default_cache = Path(
            os.environ.get("GRAD_FIRECRACKER_CACHE_DIR", "/var/cache/grad-sandboxd/firecracker")
        )
        self.cache_dir = cache_dir or default_cache
        self.guest_agent_src = guest_agent_src or (
            Path(__file__).resolve().parent.parent.parent / "guest_agent" / "agent.py"
        )
        self.export_backend = export_backend
        self.docker_bin = docker_bin
        self.mkfs_bin = mkfs_bin
        self.runner = runner

    async def resolve_cache_key(self, image: str) -> str:
        """Resolve an OCI image reference to a deterministic content cache key."""
        if self.export_backend == "docker":
            res = await self.runner(
                [self.docker_bin, "image", "inspect", "--format", "{{.Id}}", image],
                None,
                15.0,
                None,
            )
            if res.returncode == 0 and res.stdout.strip():
                digest = res.stdout.decode("utf-8", errors="replace").strip()
                return hashlib.sha256(f"{image}@{digest}".encode("utf-8")).hexdigest()[:32]
        return hashlib.sha256(image.encode("utf-8")).hexdigest()[:32]

    async def ensure_rootfs(self, image: str, *, disk_mb: int = 2048) -> Path:
        """Return a cached ext4 rootfs image for ``image``, building it if absent."""
        rootfs_cache_dir = self.cache_dir / "rootfs"
        rootfs_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = await self.resolve_cache_key(image)
        cached_path = rootfs_cache_dir / f"{cache_key}.ext4"
        if cached_path.is_file():
            return cached_path

        staging_dir = Path(tempfile.mkdtemp(prefix=f"grad-rootfs-{cache_key}-"))
        tmp_img = rootfs_cache_dir / f".{cache_key}.{os.getpid()}.ext4.tmp"
        try:
            await self._export_oci_image(image, staging_dir)
            self._inject_guest_runtime(staging_dir)

            size_mb = max(disk_mb, 512)
            # Allocate sparse file and populate ext4 filesystem directly with mkfs.ext4 -d
            with open(tmp_img, "wb") as f:
                f.truncate(size_mb * 1024 * 1024)

            mkfs_res = await self.runner(
                [self.mkfs_bin, "-d", str(staging_dir), "-F", "-L", "grad-rootfs", str(tmp_img)],
                None,
                300.0,
                None,
            )
            if mkfs_res.returncode != 0:
                err = mkfs_res.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError("rootfs_build_failed", f"mkfs.ext4 failed: {err}", 500)

            os.replace(tmp_img, cached_path)
            return cached_path
        except Exception:
            if tmp_img.exists():
                tmp_img.unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    async def _export_oci_image(self, image: str, staging_dir: Path) -> None:
        if self.export_backend == "skopeo":
            oci_dir = staging_dir.parent / f"{staging_dir.name}-oci"
            try:
                copy_res = await self.runner(
                    ["skopeo", "copy", f"docker://{image}", f"oci:{oci_dir}:latest"],
                    None,
                    300.0,
                    None,
                )
                if copy_res.returncode != 0:
                    err = copy_res.stderr.decode("utf-8", errors="replace").strip()
                    raise SandboxError("rootfs_export_failed", f"skopeo copy failed: {err}", 500)
                unpack_res = await self.runner(
                    ["umoci", "unpack", "--rootless", "--image", f"{oci_dir}:latest", str(staging_dir)],
                    None,
                    300.0,
                    None,
                )
                if unpack_res.returncode != 0:
                    err = unpack_res.stderr.decode("utf-8", errors="replace").strip()
                    raise SandboxError("rootfs_export_failed", f"umoci unpack failed: {err}", 500)
                # umoci unpack places rootfs under <staging_dir>/rootfs
                nested = staging_dir / "rootfs"
                if nested.is_dir():
                    for child in list(nested.iterdir()):
                        shutil.move(str(child), str(staging_dir / child.name))
                    nested.rmdir()
            finally:
                shutil.rmtree(oci_dir, ignore_errors=True)
            return

        # Default backend: docker create + docker export -> tar extract
        create_res = await self.runner([self.docker_bin, "create", image, "true"], None, 120.0, None)
        if create_res.returncode != 0:
            err = create_res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("rootfs_export_failed", f"docker create failed for {image!r}: {err}", 500)

        cid = create_res.stdout.decode("utf-8", errors="replace").strip()
        export_tar = staging_dir.parent / f"{staging_dir.name}.tar"
        try:
            exp_res = await self.runner(
                [self.docker_bin, "export", "-o", str(export_tar), cid],
                None,
                300.0,
                None,
            )
            if exp_res.returncode != 0:
                err = exp_res.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError("rootfs_export_failed", f"docker export failed: {err}", 500)

            untar_res = await self.runner(
                ["tar", "-xf", str(export_tar), "-C", str(staging_dir)],
                None,
                300.0,
                None,
            )
            if untar_res.returncode != 0:
                err = untar_res.stderr.decode("utf-8", errors="replace").strip()
                raise SandboxError("rootfs_export_failed", f"tar extract failed: {err}", 500)
        finally:
            export_tar.unlink(missing_ok=True)
            await self.runner([self.docker_bin, "rm", "-f", cid], None, 30.0, None)

    def _inject_guest_runtime(self, staging_dir: Path) -> None:
        sbin_dir = staging_dir / "sbin"
        sbin_dir.mkdir(parents=True, exist_ok=True)

        agent_dest = sbin_dir / "grad-guest-agent"
        if self.guest_agent_src.is_file():
            shutil.copy2(self.guest_agent_src, agent_dest)
            agent_dest.chmod(agent_dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        init_dest = sbin_dir / "grad-init"
        init_dest.write_text(GUEST_INIT_SCRIPT, encoding="utf-8")
        init_dest.chmod(0o755)

        (staging_dir / "workspace").mkdir(parents=True, exist_ok=True)

    async def clone_rootfs(
        self,
        base_rootfs: Path,
        dest_rootfs: Path,
        *,
        disk_mb: int | None = None,
    ) -> Path:
        """Create an isolated per-VM Copy-on-Write / sparse clone of ``base_rootfs``."""
        dest_rootfs.parent.mkdir(parents=True, exist_ok=True)
        cp_res = await self.runner(
            ["cp", "--reflink=auto", "--sparse=always", str(base_rootfs), str(dest_rootfs)],
            None,
            120.0,
            None,
        )
        if cp_res.returncode != 0:
            # Fallback to Python copy if cp flags differ (e.g. non-GNU coreutils)
            shutil.copyfile(base_rootfs, dest_rootfs)

        if disk_mb is not None and dest_rootfs.exists():
            target_bytes = disk_mb * 1024 * 1024
            current_bytes = dest_rootfs.stat().st_size
            if target_bytes > current_bytes:
                with open(dest_rootfs, "r+b") as f:
                    f.truncate(target_bytes)
                if shutil.which("resize2fs") is not None:
                    await self.runner(["resize2fs", "-f", str(dest_rootfs)], None, 60.0, None)

        return dest_rootfs
