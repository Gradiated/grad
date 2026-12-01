"""Unit and optional real-Docker integration tests for ``grad.sandboxes``."""

from __future__ import annotations

import base64
import concurrent.futures
import http.server
import io
import json
import os
import subprocess
import tarfile
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import _fakes  # noqa: F401  (puts the SDK on sys.path)
import httpx

from grad.sandboxes import (
    DockerProvider,
    DockerSandbox,
    ExecResult,
    ModalProvider,
    RemoteSandboxProvider,
    RouterProvider,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    SandboxTimeoutError,
    detect_compose_primary_service,
)
from grad.sandboxes.base import unpack_tar_gz_safe, unpack_tar_safe
from grad.sandboxes.docker import validate_compose_yaml


def _docker_available() -> bool:
    try:
        proc = subprocess.run(["docker", "info"], capture_output=True, timeout=5.0, check=False)
        return proc.returncode == 0
    except OSError:
        return False


def _make_single_file_tar(name: str, content: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=name)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class _StubSandbox(Sandbox):
    def __init__(self, provider_name: str, spec: SandboxSpec) -> None:
        self.id = f"{provider_name}_1"
        self.provider_name = provider_name
        self.spec = spec

    def exec(self, command: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(0, "", "", 0.0)

    def read_file(self, path: str) -> bytes:
        return b""

    def write_file(self, path: str, data: bytes | str) -> None:
        return None

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        return None

    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        return None

    def close(self) -> None:
        return None


class _StubProvider(SandboxProvider):
    def __init__(self, name: str, *, compose: bool = False, snapshots: bool = False) -> None:
        self.name = name
        self.supports_compose = compose
        self.supports_snapshots = snapshots
        self.created: list[SandboxSpec] = []
        self.closed_count = 0

    def create(self, spec: SandboxSpec, *, rollout_id: str | None = None, ttl_s: float | None = None) -> Sandbox:
        self.created.append(spec)
        return _StubSandbox(self.name, spec)

    def close(self) -> None:
        self.closed_count += 1


class SandboxBaseTests(unittest.TestCase):
    def test_sandbox_spec_validation_and_compose_detection(self) -> None:
        spec = SandboxSpec(image="python:3.12-slim")
        self.assertFalse(spec.is_compose)
        self.assertEqual(spec.network, "none")
        self.assertEqual(spec.cpu, 2.0)
        self.assertEqual(spec.memory_mb, 2048)

        with self.assertRaises(ValueError):
            SandboxSpec(compose_file="a.yaml", compose_yaml="services:\n  app:\n    image: alpine\n")
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", cpu=0)
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", memory_mb=-1)
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", disk_mb=0)
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", gpu=-1)
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", timeout_s=0)
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", workdir="")
        with self.assertRaises(ValueError):
            SandboxSpec(image="alpine", network="bad")  # type: ignore[arg-type]

        empty = SandboxSpec()
        with self.assertRaises(SandboxError):
            empty.to_wire()

        yaml_pref = """
# comment
services:
  db:
    image: postgres:17-alpine
  app:
    image: python:3.12-slim
  main:
    image: python:3.12-slim
volumes:
  data: {}
"""
        self.assertEqual(detect_compose_primary_service(yaml_pref), "main")

        yaml_client = """
services:
  redis:
    image: redis:7
  client:
    image: python:3.12-slim
"""
        self.assertEqual(detect_compose_primary_service(yaml_client), "client")

        yaml_first = """
services:
  worker:
    image: python:3.12-slim
  db:
    image: postgres:17-alpine
"""
        self.assertEqual(detect_compose_primary_service(yaml_first), "worker")
        self.assertIsNone(detect_compose_primary_service("version: '3'\n"))

        compose_spec = SandboxSpec(compose_yaml=yaml_client)
        self.assertTrue(compose_spec.is_compose)
        self.assertEqual(compose_spec.resolved_primary_service(), "client")
        wire = compose_spec.to_wire()
        self.assertEqual(wire["primary_service"], "client")
        self.assertIn("compose_yaml", wire)

    def test_sandbox_spec_to_wire_packs_dockerfile_and_compose_and_rejects_bad_contexts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ctx = tmp_path / "ctx"
            ctx.mkdir()
            (ctx / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
            (ctx / "hello.txt").write_text("hi", encoding="utf-8")
            os.symlink("hello.txt", ctx / "safe_link.txt")

            spec = SandboxSpec(dockerfile=ctx, env={"FOO": "bar"}, labels={"team": "rl"})
            wire = spec.to_wire()
            self.assertNotIn("dockerfile_path", wire)
            self.assertNotIn("dockerfile", wire)
            self.assertNotIn("context_tar_gz_b64", wire)
            self.assertEqual(wire["env"], {"FOO": "bar"})
            self.assertEqual(wire["labels"], {"team": "rl"})

            raw_tar = base64.b64decode(wire["dockerfile_tar_b64"])
            with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tar:
                names = sorted(m.name for m in tar.getmembers())
            self.assertEqual(names, ["Dockerfile", "hello.txt", "safe_link.txt"])

            # Non-default Dockerfile filename emits optional dockerfile_path
            custom_df = ctx / "Dockerfile.custom"
            custom_df.write_text("FROM alpine:3.20\n", encoding="utf-8")
            custom_wire = SandboxSpec(dockerfile=custom_df).to_wire()
            self.assertEqual(custom_wire["dockerfile_path"], "Dockerfile.custom")
            self.assertIn("dockerfile_tar_b64", custom_wire)

            # Compose file wire serialization
            comp_dir = tmp_path / "comp"
            comp_dir.mkdir()
            comp_file = comp_dir / "docker-compose.yaml"
            comp_file.write_text("services:\n  app:\n    image: python:3.12-slim\n", encoding="utf-8")
            comp_wire = SandboxSpec(compose_file=comp_file).to_wire()
            self.assertEqual(comp_wire["primary_service"], "app")
            self.assertNotIn("compose_file", comp_wire)
            self.assertNotIn("context_tar_gz_b64", comp_wire)
            self.assertIn("compose_yaml", comp_wire)
            self.assertIn("compose_files_tar_b64", comp_wire)

            # Missing compose file, snapshot_id, and explicit primary_service branches
            with self.assertRaises(SandboxError):
                SandboxSpec(compose_file=tmp_path / "missing-compose.yaml").to_wire()
            snap_wire = SandboxSpec(snapshot_id="snap_123", primary_service="app").to_wire()
            self.assertEqual(snap_wire["snapshot_id"], "snap_123")
            self.assertEqual(snap_wire["primary_service"], "app")

            # Oversize rejection
            with self.assertRaises(SandboxError) as cm:
                spec.to_wire(max_context_bytes=5)
            self.assertEqual(cm.exception.code, "context_too_large")

            # Symlink path traversal rejection
            outside = tmp_path / "secret.txt"
            outside.write_text("top-secret", encoding="utf-8")
            os.symlink(str(outside), ctx / "escape_link")
            with self.assertRaises(SandboxError) as cm2:
                spec.to_wire()
            self.assertEqual(cm2.exception.code, "unsafe_context")

    def test_unpack_tar_safe_rejects_traversal_symlinks_and_hardlinks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            # Relative traversal
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                info = tarfile.TarInfo(name="../evil.txt")
                info.size = 4
                tar.addfile(info, io.BytesIO(b"nope"))
            with self.assertRaises(SandboxError) as cm:
                unpack_tar_gz_safe(buf.getvalue(), tmp_path / "out1")
            self.assertEqual(cm.exception.code, "unsafe_archive")

            # Absolute path
            buf_abs = io.BytesIO()
            with tarfile.open(fileobj=buf_abs, mode="w") as tar:
                info = tarfile.TarInfo(name="/etc/passwd")
                info.size = 4
                tar.addfile(info, io.BytesIO(b"nope"))
            with self.assertRaises(SandboxError) as cm2:
                unpack_tar_safe(buf_abs.getvalue(), tmp_path / "out2")
            self.assertEqual(cm2.exception.code, "unsafe_archive")

            # Escaping symlink
            buf_sym = io.BytesIO()
            with tarfile.open(fileobj=buf_sym, mode="w") as tar:
                info = tarfile.TarInfo(name="bad_sym")
                info.type = tarfile.SYMTYPE
                info.linkname = "../../etc/passwd"
                tar.addfile(info)
            with self.assertRaises(SandboxError) as cm3:
                unpack_tar_safe(buf_sym.getvalue(), tmp_path / "out3")
            self.assertEqual(cm3.exception.code, "unsafe_archive")

            # Escaping hardlink
            buf_lnk = io.BytesIO()
            with tarfile.open(fileobj=buf_lnk, mode="w") as tar:
                info = tarfile.TarInfo(name="bad_lnk")
                info.type = tarfile.LNKTYPE
                info.linkname = "../outside"
                tar.addfile(info)
            with self.assertRaises(SandboxError) as cm4:
                unpack_tar_safe(buf_lnk.getvalue(), tmp_path / "out4")
            self.assertEqual(cm4.exception.code, "unsafe_archive")

            # Valid nested dir + safe relative symlink + hardlink + corrupt archive rejection
            buf_ok = io.BytesIO()
            with tarfile.open(fileobj=buf_ok, mode="w:gz") as tar:
                dinfo = tarfile.TarInfo(name="sub")
                dinfo.type = tarfile.DIRTYPE
                tar.addfile(dinfo)
                finfo = tarfile.TarInfo(name="sub/a.txt")
                finfo.size = 2
                tar.addfile(finfo, io.BytesIO(b"ok"))
                sinfo = tarfile.TarInfo(name="sub/link.txt")
                sinfo.type = tarfile.SYMTYPE
                sinfo.linkname = "a.txt"
                tar.addfile(sinfo)
            out_ok = tmp_path / "out_ok"
            unpack_tar_gz_safe(buf_ok.getvalue(), out_ok)
            self.assertEqual((out_ok / "sub" / "a.txt").read_bytes(), b"ok")
            self.assertEqual((out_ok / "sub" / "link.txt").read_bytes(), b"ok")

            with self.assertRaises(SandboxError):
                unpack_tar_gz_safe(b"not-a-tarball", tmp_path / "out_bad")
            with self.assertRaises(SandboxError):
                unpack_tar_safe(b"not-a-tarball", tmp_path / "out_bad2")

    def test_validate_remote_path_and_dockerfile_context_errors(self) -> None:
        from grad.sandboxes.base import resolve_dockerfile_context, validate_remote_path

        self.assertEqual(validate_remote_path("/workspace/a"), "/workspace/a")
        with self.assertRaises(SandboxError):
            validate_remote_path("")
        with self.assertRaises(SandboxError):
            validate_remote_path("/tmp/\x00bad")

        with tempfile.TemporaryDirectory() as td:
            empty_dir = Path(td) / "empty"
            empty_dir.mkdir()
            with self.assertRaises(SandboxError):
                resolve_dockerfile_context(Path(td) / "missing")
            with self.assertRaises(SandboxError):
                resolve_dockerfile_context(empty_dir)
            df = empty_dir / "Dockerfile.custom"
            df.write_text("FROM alpine\n", encoding="utf-8")
            ctx, rel = resolve_dockerfile_context(df)
            self.assertEqual(ctx, empty_dir.resolve())
            self.assertEqual(rel, "Dockerfile.custom")

    def test_exec_result_and_base_sandbox_defaults(self) -> None:
        ok = ExecResult(exit_code=0, stdout="hello\n", stderr="", duration_s=0.1)
        self.assertTrue(ok.ok)
        self.assertEqual(ok.output, "hello\n")

        both = ExecResult(exit_code=1, stdout="out", stderr="err", duration_s=0.2)
        self.assertFalse(both.ok)
        self.assertEqual(both.output, "out\nerr")

        timed = ExecResult(exit_code=0, stdout="", stderr="", duration_s=1.0, timed_out=True)
        self.assertFalse(timed.ok)

        stub = _StubSandbox("stub", SandboxSpec(image="alpine"))
        with self.assertRaises(NotImplementedError):
            stub.snapshot()
        with self.assertRaises(NotImplementedError):
            stub.expose_proxy("http://127.0.0.1:8080")
        with stub as entered:
            self.assertIs(entered, stub)

    def test_router_provider_by_capability(self) -> None:
        single = _StubProvider("remote", snapshots=True)
        compose = _StubProvider("docker", compose=True, snapshots=True)
        gpu = _StubProvider("modal")
        snap = _StubProvider("snap-provider", snapshots=True)

        router = RouterProvider.by_capability(single=single, compose=compose, gpu=gpu, snapshot=snap)
        self.assertTrue(router.supports_compose)
        self.assertTrue(router.supports_snapshots)

        self.assertEqual(router.create(SandboxSpec(image="python:3.12-slim")).provider_name, "remote")
        self.assertEqual(router.create(SandboxSpec(compose_yaml="services:\n  main:\n    image: alpine\n")).provider_name, "docker")
        self.assertEqual(router.create(SandboxSpec(image="pytorch/pytorch", gpu=1)).provider_name, "modal")
        self.assertEqual(router.create(SandboxSpec(snapshot_id="snap_1")).provider_name, "snap-provider")

        with RouterProvider([(lambda s: s.gpu > 0, single)], default=single) as r2:
            self.assertIs(r2.resolve(SandboxSpec(image="alpine")), single)
        self.assertEqual(single.closed_count, 1)


class DockerProviderUnitTests(unittest.TestCase):
    def test_single_lifecycle_and_concurrent_build_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctx = Path(td) / "env"
            ctx.mkdir()
            (ctx / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")

            build_calls = 0
            build_lock = threading.Lock()
            built_tags: set[str] = set()
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
                nonlocal build_calls
                recorded_cmds.append(list(cmd))
                if cmd[1:3] == ["image", "inspect"]:
                    rc = 0 if cmd[3] in built_tags else 1
                    return subprocess.CompletedProcess(cmd, rc, b"", b"")
                if cmd[1] == "build":
                    time.sleep(0.05)
                    with build_lock:
                        build_calls += 1
                        tag = cmd[cmd.index("-t") + 1]
                        built_tags.add(tag)
                    return subprocess.CompletedProcess(cmd, 0, b"built\n", b"")
                if cmd[1] == "run":
                    return subprocess.CompletedProcess(cmd, 0, b"cid_123456\n", b"")
                if cmd[1] == "exec":
                    return subprocess.CompletedProcess(cmd, 0, b"hello\n", b"")
                if cmd[1] == "cp":
                    if cmd[2] == "-L":
                        return subprocess.CompletedProcess(cmd, 0, _make_single_file_tar("f.txt", b"payload"), b"")
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if cmd[1] == "commit":
                    return subprocess.CompletedProcess(cmd, 0, b"sha256:abc\n", b"")
                if cmd[1] == "rm":
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            provider = DockerProvider()
            spec = SandboxSpec(dockerfile=ctx, cpu=1.5, memory_mb=512, env={"A": "1"}, labels={"k": "v"})

            with mock.patch("grad.sandboxes.docker.subprocess.run", side_effect=fake_run):
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    sandboxes = list(pool.map(lambda i: provider.create(spec, rollout_id=f"ro_{i}"), range(16)))
                self.assertEqual(build_calls, 1)

                sb = sandboxes[0]
                res = sb.exec("echo hello", env={"X": "1"}, stdin="in")
                self.assertTrue(res.ok)
                self.assertEqual(res.stdout, "hello\n")
                self.assertEqual(sb.read_file("/workspace/f.txt"), b"payload")
                sb.write_file("/workspace/sub/out.txt", "abc")
                up = Path(td) / "up"
                up.mkdir()
                (up / "a.txt").write_text("x", encoding="utf-8")
                sb.upload_dir(up, "/workspace/up")
                down = Path(td) / "down"
                sb.download_dir("/workspace/up", down)
                self.assertEqual((down / "f.txt").read_bytes(), b"payload")
                self.assertEqual(sb.snapshot("my-snap:1"), "my-snap:1")
                for s in sandboxes:
                    s.close()

            run_cmds = [c for c in recorded_cmds if c[1] == "run"]
            self.assertEqual(len(run_cmds), 16)
            self.assertIn("none", run_cmds[0])
            self.assertIn("1.5", run_cmds[0])
            self.assertIn("512m", run_cmds[0])
            self.assertIn("grad.sandbox=1", run_cmds[0])

    def test_compose_and_reap_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            compose_file = Path(td) / "docker-compose.yaml"
            compose_file.write_text(
                "services:\n  db:\n    image: postgres:17\n  app:\n    image: python:3.12-slim\n",
                encoding="utf-8",
            )

            cmds: list[list[str]] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
                cmds.append(list(cmd))
                if cmd[1] == "compose" and "up" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if cmd[1] == "compose" and "ps" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, b"compose_app_cid\n", b"")
                if cmd[1] == "compose" and "down" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if cmd[1] == "ps" and "label=grad.sandbox=1" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, b"old_cid\t1700000000\nfresh_cid\t1799999990\n", b"")
                if cmd[1] == "ps" and "label=com.docker.compose.project" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, b"c_cid\tgrad-sbx-stale\t2020-01-01\n", b"")
                if cmd[1] == "inspect":
                    return subprocess.CompletedProcess(cmd, 0, b"2020-01-01T00:00:00Z\n", b"")
                if cmd[1] == "rm":
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            provider = DockerProvider()
            with mock.patch("grad.sandboxes.docker.subprocess.run", side_effect=fake_run):
                with provider.create(SandboxSpec(compose_file=compose_file, network="none")) as sb:
                    self.assertIsInstance(sb, DockerSandbox)
                    self.assertEqual(sb.container_id, "compose_app_cid")
                removed = provider.reap_orphans(max_age_s=100.0, now=1_800_000_000.0)

            up_cmd = next(c for c in cmds if c[1] == "compose" and "up" in c)
            self.assertEqual(up_cmd.count("-f"), 2)
            down_cmds = [c for c in cmds if c[1] == "compose" and "down" in c]
            self.assertTrue(any("-v" in c and "--remove-orphans" in c for c in down_cmds))
            self.assertEqual(removed, ["old_cid", "grad-sbx-stale"])

    def test_exec_timeout_and_closed_guard(self) -> None:
        sb = DockerSandbox(sandbox_id="sbx_t", container_id="cid_t", spec=SandboxSpec(image="alpine", network="full"))
        with mock.patch(
            "grad.sandboxes.docker.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["docker", "exec"], timeout=0.1, output=b"partial", stderr=b"err"),
        ):
            res = sb.exec("sleep 10", timeout_s=0.1)
        self.assertTrue(res.timed_out)
        self.assertFalse(res.ok)
        self.assertEqual(res.stdout, "partial")
        self.assertEqual(res.stderr, "err")

        # Full network + non-loopback target passes through directly
        self.assertEqual(sb.expose_proxy("https://api.example.com/v1"), "https://api.example.com/v1")

        with mock.patch("grad.sandboxes.docker.subprocess.run", return_value=subprocess.CompletedProcess([], 0, b"", b"")):
            sb.close()
        with self.assertRaises(SandboxError) as cm:
            sb.exec("echo hi")
        self.assertEqual(cm.exception.code, "sandbox_closed")

    def test_docker_error_branches_and_compose_warnings(self) -> None:
        from grad.sandboxes.docker import _iso_age_exceeds

        self.assertTrue(_iso_age_exceeds("", 10.0, 100.0))
        self.assertFalse(_iso_age_exceeds("not-a-date", 10.0, 100.0))

        provider = DockerProvider()
        with tempfile.TemporaryDirectory() as td:
            df = Path(td) / "Dockerfile"
            df.write_text("FROM alpine\n", encoding="utf-8")

            # Build failure
            with mock.patch(
                "grad.sandboxes.docker.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess([], 1, b"", b""),
                    subprocess.CompletedProcess([], 1, b"", b"build boom"),
                ],
            ):
                with self.assertRaises(SandboxError) as cm:
                    provider.create(SandboxSpec(dockerfile=df))
                self.assertEqual(cm.exception.code, "docker_build_failed")

            # Run failure
            with mock.patch(
                "grad.sandboxes.docker.subprocess.run",
                return_value=subprocess.CompletedProcess([], 1, b"", b"run boom"),
            ):
                with self.assertRaises(SandboxError) as cm2:
                    provider.create(SandboxSpec(image="alpine", gpu=1))
                self.assertEqual(cm2.exception.code, "docker_run_failed")

            # Inline compose with custom networks marks custom network internal: true + up failure rollback uses --rmi local
            custom_yaml = "services:\n  main:\n    image: alpine\nnetworks:\n  custom: {}\n"
            override_captured: list[str] = []
            teardown_cmds: list[list[str]] = []

            def _compose_side_effect(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
                if "up" in cmd:
                    # Capture generated override file before teardown deletes temp_dir
                    for idx, tok in enumerate(cmd):
                        if tok == "-f" and idx + 1 < len(cmd) and cmd[idx + 1].endswith("grad-override.yaml"):
                            override_captured.append(Path(cmd[idx + 1]).read_text(encoding="utf-8"))
                    return subprocess.CompletedProcess(cmd, 1, b"", b"compose boom")
                teardown_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            with mock.patch("grad.sandboxes.docker.subprocess.run", side_effect=_compose_side_effect):
                with self.assertRaises(SandboxError) as cm3:
                    provider.create(
                        SandboxSpec(compose_yaml=custom_yaml, network="none", cpu=2.0, memory_mb=1024, shm_size_mb=256)
                    )
                self.assertEqual(cm3.exception.code, "docker_compose_failed")
            self.assertEqual(len(override_captured), 1)
            self.assertIn('"custom":', override_captured[0])
            self.assertIn("internal: true", override_captured[0])
            self.assertIn("cpus: 2", override_captured[0])
            self.assertIn("mem_limit: 1024m", override_captured[0])
            self.assertIn("shm_size: 256m", override_captured[0])
            self.assertTrue(any("--rmi" in c and "local" in c for c in teardown_cmds))

            # Compose ps empty triggers teardown
            with mock.patch(
                "grad.sandboxes.docker.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, b"", b""),
                    subprocess.CompletedProcess([], 0, b"", b""),
                    subprocess.CompletedProcess([], 0, b"", b""),
                ],
            ):
                with self.assertRaises(SandboxError):
                    provider.create(SandboxSpec(compose_yaml="services:\n  main:\n    image: alpine\n", network="full"))

        sb = DockerSandbox(sandbox_id="sbx_e", container_id="cid_e", spec=SandboxSpec(image="alpine", network="full"))
        with self.assertRaises(SandboxError):
            sb.exec([])
        with self.assertRaises(SandboxError):
            sb.expose_proxy("ftp://bad")
        with mock.patch("grad.sandboxes.docker._ExecProxyBridge", side_effect=SandboxError("no py3")):
            self.assertEqual(sb.expose_proxy("http://127.0.0.1:9000/v1"), "http://host.docker.internal:9000/v1")
        with mock.patch(
            "grad.sandboxes.docker.subprocess.run",
            return_value=subprocess.CompletedProcess([], 1, b"", b"No such file"),
        ):
            with self.assertRaises(SandboxError) as rcm:
                sb.read_file("missing.txt")
            self.assertEqual(rcm.exception.code, "file_not_found")
            with self.assertRaises(SandboxError):
                sb.snapshot()
            with self.assertRaises(SandboxError):
                sb.download_dir("/nope", Path(tempfile.gettempdir()))

    def test_compose_sanitizer_blocks_all_host_escape_vectors_and_allows_safe_specs(self) -> None:
        provider = DockerProvider()
        blocked_cases = [
            ("services:\n  app:\n    image: alpine\n    privileged: true\n", "privileged"),
            ("services:\n  app:\n    image: alpine\n    network_mode: host\n", "network_mode"),
            ("services:\n  app:\n    image: alpine\n    network_mode: container:other\n", "network_mode"),
            ("services:\n  app:\n    image: alpine\n    pid: host\n", "pid"),
            ("services:\n  app:\n    image: alpine\n    ipc: host\n", "ipc"),
            ("services:\n  app:\n    image: alpine\n    uts: host\n", "uts"),
            ("services:\n  app:\n    image: alpine\n    userns_mode: host\n", "userns_mode"),
            ("services:\n  app:\n    image: alpine\n    cap_add: [SYS_ADMIN]\n", "cap_add"),
            ("services:\n  app:\n    image: alpine\n    devices:\n      - /dev/kvm:/dev/kvm\n", "devices"),
            ("services:\n  app:\n    image: alpine\n    device_cgroup_rules: ['c 1:3 rmw']\n", "device_cgroup_rules"),
            ("services:\n  app:\n    image: alpine\n    security_opt:\n      - seccomp:unconfined\n", "security_opt"),
            ("services:\n  app:\n    image: alpine\n    cgroup_parent: /custom.slice\n", "cgroup_parent"),
            ("services:\n  app:\n    image: alpine\n    sysctls:\n      net.ipv4.ip_forward: 1\n", "sysctls"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - /var/run/docker.sock:/var/run/docker.sock\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - ~/.ssh:/root/.ssh\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - ../outside:/mnt\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - ./sub/../../etc:/mnt\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - type: bind\n        source: /etc\n        target: /mnt\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - type: bind\n        source: ../escape\n        target: /mnt\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - {type: bind, source: /root, target: /mnt}\n", "volumes"),
            ("services:\n  app:\n    image: alpine\n    volumes:\n      - '${HOST_DIR}:/mnt'\n", "volumes"),
            (
                "services:\n  app:\n    image: alpine\n    volumes:\n      - sneaky:/mnt\n"
                "volumes:\n  sneaky:\n    driver_opts:\n      type: none\n      o: bind\n      device: /etc\n",
                "volumes",
            ),
            ('{"services": {"app": {"image": "alpine", "privileged": true}}}', "privileged"),
        ]
        for compose_yaml, field in blocked_cases:
            with self.subTest(field=field, yaml=compose_yaml[:60]):
                with mock.patch("grad.sandboxes.docker.subprocess.run") as run_mock:
                    with self.assertRaises(SandboxError) as cm:
                        provider.create(SandboxSpec(compose_yaml=compose_yaml))
                    self.assertEqual(cm.exception.code, "unsafe_compose_spec")
                    self.assertEqual(cm.exception.status, 422)
                    self.assertIn(field, str(cm.exception))
                    run_mock.assert_not_called()

        # allow_ports=False rejects ports
        with self.assertRaises(SandboxError) as port_cm:
            validate_compose_yaml("services:\n  app:\n    image: alpine\n    ports:\n      - '8080:80'\n", allow_ports=False)
        self.assertEqual(port_cm.exception.code, "unsafe_compose_spec")
        self.assertEqual(port_cm.exception.status, 422)
        self.assertIn("ports", str(port_cm.exception))

        # Safe Compose YAML with named volumes, relative bind inside project_dir, tmpfs, comments, and privileged: false
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            proj.mkdir()
            (proj / "init.sql").write_text("SELECT 1;\n", encoding="utf-8")
            (proj / "data").mkdir()
            safe_yaml = """
# Comment line
services:
  db:
    image: postgres:17-alpine  # inline comment
    privileged: false
    command: |
      echo hello
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./init.sql:/docker-entrypoint-initdb.d/init.sql:ro
      - /cache
      - type: volume
        source: pgdata
        target: /extra
      - type: bind
        source: ./data
        target: /data
      - type: tmpfs
        target: /tmp
volumes:
  pgdata: {}
"""
            self.assertEqual(validate_compose_yaml(safe_yaml, project_dir=proj), ["db"])

            # Symlink inside project_dir pointing outside is rejected
            outside = Path(td) / "outside.txt"
            outside.write_text("secret", encoding="utf-8")
            (proj / "badlink").symlink_to(outside)
            with self.assertRaises(SandboxError) as sym_cm:
                validate_compose_yaml(
                    "services:\n  app:\n    image: alpine\n    volumes:\n      - ./badlink:/mnt/secret\n",
                    project_dir=proj,
                )
            self.assertEqual(sym_cm.exception.code, "unsafe_compose_spec")
            self.assertIn("volumes", str(sym_cm.exception))

        # Additional parser & sanitizer edge cases
        for bad_doc in (
            "",
            "{invalid json",
            '["not", "a", "dict"]',
            "- a\n- b\n",
            "version: '3'\n",
            "services:\n  app: not-a-mapping\n",
        ):
            with self.assertRaises(SandboxError) as bad_cm:
                validate_compose_yaml(bad_doc)
            self.assertEqual(bad_cm.exception.code, "invalid_spec")

        for bad_vol_yaml in (
            "services:\n  app:\n    image: alpine\n    volumes: not-a-list\n",
            "services:\n  app:\n    image: alpine\n    volumes:\n      - 'C:\\\\win:/mnt'\n",
            "services:\n  app:\n    image: alpine\n    volumes:\n      - ':/mnt'\n",
            "services:\n  app:\n    image: alpine\n    volumes:\n      - type: volume\n        source: /abs/vol\n        target: /mnt\n",
            "services:\n  app:\n    image: alpine\n    volumes:\n      - type: bind\n        target: /mnt\n",
            "services:\n  app:\n    image: alpine\n    volumes:\n      - type: npipe\n        source: //./pipe/docker\n        target: /mnt\n",
            "services:\n  app:\n    image: alpine\n    volumes:\n      - null\n",
        ):
            with self.assertRaises(SandboxError) as v_cm:
                validate_compose_yaml(bad_vol_yaml)
            self.assertEqual(v_cm.exception.code, "unsafe_compose_spec")
            self.assertEqual(v_cm.exception.status, 422)

        # Empty service mapping, quoted hash in value, flow nesting, null values
        parsed_svcs = validate_compose_yaml(
            'services:\n  empty_svc:\n  app:\n    image: "alpine:3.20 # not a comment"\n'
            "    environment:\n      MSG: 'hello # world'\n      EMPTY:\n"
            "    command: [sh, -c, \"echo 'a,b'\"]\n"
            "volumes:\n  cache:\n"
        )
        self.assertEqual(parsed_svcs, ["empty_svc", "app"])


class RemoteSandboxProviderTests(unittest.TestCase):
    def test_full_contract_heartbeat_and_retries(self) -> None:
        calls: list[tuple[str, str]] = []
        flaky_read_attempts = 0
        heartbeat_count = 0
        files: dict[str, bytes] = {}
        uploaded_tar: bytes | None = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal flaky_read_attempts, heartbeat_count, uploaded_tar
            calls.append((request.method, request.url.path))
            self.assertEqual(request.headers.get("authorization"), "Bearer tok_secret")

            if request.method == "GET" and request.url.path == "/health":
                return httpx.Response(200, json={"ok": True})
            if request.method == "GET" and request.url.path == "/v1/capabilities":
                return httpx.Response(200, json={"drivers": ["docker", "firecracker"], "supports_compose": True})
            if request.method == "POST" and request.url.path == "/v1/sandboxes":
                body = json.loads(request.content.decode("utf-8"))
                self.assertEqual(body["rollout_id"], "ro_1")
                self.assertEqual(body["driver"], "docker")
                self.assertEqual(body["spec"]["image"], "python:3.12-slim")
                return httpx.Response(201, json={"id": "rsbx_1", "driver": "docker", "status": "running", "expires_at": "2030-01-01T00:00:00Z"})
            if request.method == "POST" and request.url.path == "/v1/sandboxes/rsbx_1/heartbeat":
                heartbeat_count += 1
                return httpx.Response(200, json={"expires_at": "2030-01-01T00:10:00Z"})
            if request.method == "POST" and request.url.path == "/v1/sandboxes/rsbx_1/exec":
                body = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    200,
                    json={"exit_code": 0, "stdout": f"ran:{body['command']}", "stderr": "", "duration_s": 0.02, "timed_out": False},
                )
            if request.method == "PUT" and request.url.path == "/v1/sandboxes/rsbx_1/files":
                files[request.url.params["path"]] = request.content
                return httpx.Response(204)
            if request.method == "GET" and request.url.path == "/v1/sandboxes/rsbx_1/files":
                flaky_read_attempts += 1
                if flaky_read_attempts == 1:
                    return httpx.Response(503, json={"code": "unavailable", "detail": "try again"})
                return httpx.Response(200, content=files[request.url.params["path"]])
            if request.method == "POST" and request.url.path == "/v1/sandboxes/rsbx_1/archive/upload":
                uploaded_tar = request.content
                return httpx.Response(204)
            if request.method == "GET" and request.url.path == "/v1/sandboxes/rsbx_1/archive/download":
                assert uploaded_tar is not None
                return httpx.Response(200, content=uploaded_tar)
            if request.method == "POST" and request.url.path == "/v1/sandboxes/rsbx_1/snapshot":
                return httpx.Response(200, json={"snapshot_id": "snap_99", "driver": "docker"})
            if request.method == "POST" and request.url.path == "/v1/sandboxes/rsbx_1/proxy":
                return httpx.Response(200, json={"sandbox_url": "http://127.0.0.1:19999"})
            if request.method == "DELETE" and request.url.path == "/v1/sandboxes/rsbx_1":
                return httpx.Response(204)
            return httpx.Response(404, json={"code": "not_found", "detail": "not found"})

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            provider = RemoteSandboxProvider(
                "https://sandbox.example.test",
                token="tok_secret",
                driver="docker",
                heartbeat_interval_s=0.05,
                retry_backoff_s=0.0,
                transport=httpx.MockTransport(handler),
            )
            self.assertEqual(provider.health(), {"ok": True})
            self.assertTrue(provider.capabilities()["supports_compose"])

            with provider.create(SandboxSpec(image="python:3.12-slim"), rollout_id="ro_1") as sb:
                time.sleep(0.12)
                res = sb.exec("echo hi", cwd="/workspace", env={"K": "V"}, stdin="hi")
                self.assertTrue(res.ok)
                self.assertEqual(res.stdout, "ran:echo hi")

                sb.write_file("/workspace/a.txt", "hello remote")
                self.assertEqual(sb.read_text("/workspace/a.txt"), "hello remote")
                self.assertEqual(flaky_read_attempts, 2)

                src_dir = tmp_path / "up"
                src_dir.mkdir()
                (src_dir / "x.txt").write_text("nested", encoding="utf-8")
                sb.upload_dir(src_dir, "/workspace/up")

                dst_dir = tmp_path / "down"
                sb.download_dir("/workspace/up", dst_dir)
                self.assertEqual((dst_dir / "x.txt").read_text(encoding="utf-8"), "nested")

                self.assertEqual(sb.snapshot("v1"), "snap_99")
                self.assertEqual(sb.expose_proxy("http://127.0.0.1:8080", token="t"), "http://127.0.0.1:19999")

            self.assertGreaterEqual(heartbeat_count, 1)
            self.assertIn(("DELETE", "/v1/sandboxes/rsbx_1"), calls)
            provider.close()

    def test_error_mapping_and_missing_url(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SandboxError):
                RemoteSandboxProvider()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/sandboxes":
                return httpx.Response(201, json={"id": "rsbx_err"})
            if request.url.path == "/v1/sandboxes/rsbx_err/exec":
                return httpx.Response(504, json={"code": "exec_timeout", "detail": "timed out"})
            if request.method == "DELETE":
                return httpx.Response(404)
            return httpx.Response(400, json={"error": {"code": "bad_request", "message": "oops"}})

        provider = RemoteSandboxProvider(
            "https://sandbox.example.test",
            heartbeat_interval_s=0.0,
            max_retries=0,
            transport=httpx.MockTransport(handler),
        )
        with provider.create(SandboxSpec(image="alpine")) as sb:
            with self.assertRaises(SandboxTimeoutError):
                sb.exec("sleep 99")
            with self.assertRaises(SandboxError) as cm:
                sb.read_file("/bad")
            self.assertEqual(cm.exception.code, "bad_request")
        with self.assertRaises(SandboxError) as ccm:
            sb.exec("echo after close")
        self.assertEqual(ccm.exception.code, "sandbox_closed")
        provider.close()

        # Config validation + timeout / transport retries + invalid JSON handling
        with self.assertRaises(ValueError):
            RemoteSandboxProvider("http://127.0.0.1:8000", timeout_s=0)
        with self.assertRaises(ValueError):
            RemoteSandboxProvider("http://127.0.0.1:8000", heartbeat_interval_s=-1)
        with self.assertRaises(ValueError):
            RemoteSandboxProvider("http://127.0.0.1:8000", max_retries=-1)

        def flaky_transport(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                raise httpx.ReadTimeout("slow")
            if request.url.path == "/v1/capabilities":
                return httpx.Response(200, text="<html>not json</html>")
            return httpx.Response(200, json=[1, 2, 3])

        p2 = RemoteSandboxProvider(
            "http://127.0.0.1:8000",
            max_retries=1,
            retry_backoff_s=0.0,
            transport=httpx.MockTransport(flaky_transport),
        )
        with self.assertRaises(SandboxTimeoutError):
            p2.health()
        with self.assertRaises(SandboxError):
            p2.capabilities()
        with self.assertRaises(SandboxError):
            p2.create(SandboxSpec(image="alpine"))
        p2.close()


class ModalProviderTests(unittest.TestCase):
    def test_missing_dependency_and_compose_rejection(self) -> None:
        provider = ModalProvider()
        with self.assertRaises(SandboxError) as cm:
            provider.create(SandboxSpec(compose_yaml="services:\n  main:\n    image: alpine\n"))
        self.assertEqual(cm.exception.code, "unsupported_compose")
        self.assertIn("RouterProvider", str(cm.exception))

        with mock.patch("grad.sandboxes.modal.importlib.import_module", side_effect=ImportError("no modal")):
            with self.assertRaises(ImportError) as icm:
                provider.create(SandboxSpec(image="python:3.12-slim"))
        self.assertIn("grad-sdk[modal]", str(icm.exception))

    def test_modal_provider_with_fake_modal_module(self) -> None:
        created_args: list[dict[str, Any]] = []
        fs: dict[str, bytes] = {}
        terminated = False

        class _FakeProc:
            def __init__(self, cmd: str) -> None:
                self.returncode = 0
                self.stdout = io.StringIO(f"ran:{cmd}")
                self.stderr = io.StringIO("")
                self.stdin = io.BytesIO()

            def wait(self, timeout: float | None = None) -> int:
                return 0

        class _FakeFile:
            def __init__(self, path: str, mode: str) -> None:
                self._path = path
                self._mode = mode
                self._buf = io.BytesIO(fs.get(path, b""))

            def __enter__(self) -> _FakeFile:
                return self

            def __exit__(self, *_: object) -> None:
                if "w" in self._mode:
                    fs[self._path] = self._buf.getvalue()

            def read(self) -> bytes:
                return self._buf.read()

            def write(self, data: bytes) -> int:
                return self._buf.write(data)

        class _FakeModalSandbox:
            object_id = "sb_modal_42"

            @classmethod
            def create(cls, **kwargs: Any) -> _FakeModalSandbox:
                created_args.append(kwargs)
                return cls()

            def exec(self, *args: Any, **kwargs: Any) -> _FakeProc:
                cmd = str(args[-1])
                if "tar -xzf" in cmd:
                    tar_path = cmd.split("tar -xzf ")[1].split(" -C ")[0].strip("'")
                    dest = cmd.split(" -C ")[1].strip("'")
                    with tarfile.open(fileobj=io.BytesIO(fs[tar_path]), mode="r:gz") as tar:
                        for m in tar.getmembers():
                            if m.isfile():
                                ef = tar.extractfile(m)
                                if ef is not None:
                                    fs[f"{dest}/{m.name}"] = ef.read()
                elif "tar -czf" in cmd:
                    tar_path = cmd.split("tar -czf ")[1].split(" -C ")[0].strip("'")
                    src = cmd.split(" -C ")[1].rsplit(" ", 1)[0].strip("'")
                    buf = io.BytesIO()
                    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                        for k, v in fs.items():
                            if k.startswith(src + "/"):
                                info = tarfile.TarInfo(name=k[len(src) + 1 :])
                                info.size = len(v)
                                tar.addfile(info, io.BytesIO(v))
                    fs[tar_path] = buf.getvalue()
                return _FakeProc(cmd)

            def open(self, path: str, mode: str) -> _FakeFile:
                return _FakeFile(path, mode)

            def terminate(self) -> None:
                nonlocal terminated
                terminated = True

        fake_modal = types.SimpleNamespace(
            Image=types.SimpleNamespace(
                from_registry=lambda img: ("registry", img),
                from_dockerfile=lambda path, context_dir=None: ("dockerfile", path, context_dir),
            ),
            App=types.SimpleNamespace(lookup=lambda name, create_if_missing=True: f"app:{name}"),
            Sandbox=_FakeModalSandbox,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            provider = ModalProvider(app_name="test-app", modal_module=fake_modal)
            spec = SandboxSpec(image="python:3.12-slim", cpu=4.0, memory_mb=4096, gpu=2, network="none", env={"K": "V"})
            with provider.create(spec) as sb:
                self.assertEqual(sb.id, "sb_modal_42")
                self.assertEqual(created_args[0]["image"], ("registry", "python:3.12-slim"))
                self.assertEqual(created_args[0]["cpu"], 4.0)
                self.assertEqual(created_args[0]["memory"], 4096)
                self.assertEqual(created_args[0]["gpu"], "any:2")
                self.assertTrue(created_args[0]["block_network"])
                self.assertEqual(created_args[0]["env"], {"K": "V"})

                res = sb.exec("echo ok", env={"X": "1"}, stdin="hi")
                self.assertTrue(res.ok)
                self.assertIn("echo ok", res.stdout)

                sb.write_file("/workspace/hello.txt", "world")
                self.assertEqual(sb.read_text("/workspace/hello.txt"), "world")

                up = tmp_path / "up"
                up.mkdir()
                (up / "a.txt").write_text("from-up", encoding="utf-8")
                sb.upload_dir(up, "/workspace/dir")

                down = tmp_path / "down"
                sb.download_dir("/workspace/dir", down)
                self.assertEqual((down / "a.txt").read_text(encoding="utf-8"), "from-up")

            self.assertTrue(terminated)

            # Dockerfile path mapping
            df = tmp_path / "Dockerfile"
            df.write_text("FROM alpine\n", encoding="utf-8")
            with provider.create(SandboxSpec(dockerfile=df)):
                self.assertEqual(created_args[-1]["image"][0], "dockerfile")

            # Snapshot-only rejected
            with self.assertRaises(SandboxError):
                provider.create(SandboxSpec(snapshot_id="snap_1"))

            # Base64 fallback read/write & TimeoutError when Modal handle has no open()
            class _NoOpenHandle:
                object_id = "sb_no_open"

                def exec(self, *args: Any, **kwargs: Any) -> Any:
                    cmd = str(args[-1])
                    if "sleep" in cmd:
                        raise TimeoutError("boom")
                    if "base64 -w0" in cmd:
                        return types.SimpleNamespace(returncode=0, stdout=io.StringIO("aGk="), stderr=io.StringIO(""), wait=lambda: 0)
                    return types.SimpleNamespace(returncode=0, stdout=io.StringIO(""), stderr=io.StringIO(""), wait=lambda: 0)

                def terminate(self) -> None:
                    return None

            from grad.sandboxes.modal import ModalSandbox

            sb_no_open = ModalSandbox(sandbox_id="m2", handle=_NoOpenHandle(), spec=SandboxSpec(image="alpine"))
            self.assertEqual(sb_no_open.read_file("a.txt"), b"hi")
            sb_no_open.write_file("b.txt", "data")
            self.assertTrue(sb_no_open.exec(["sleep", "9"]).timed_out)
            with self.assertRaises(SandboxError):
                sb_no_open.exec([])
            sb_no_open.close()
            with self.assertRaises(SandboxError):
                sb_no_open.exec("echo hi")


class Batch3SandboxUnitTests(unittest.TestCase):
    def test_dockerignore_and_compressed_64mib_cap(self) -> None:
        from grad.sandboxes.base import DockerIgnore, MAX_CONTEXT_BYTES, pack_directory_tar_gz

        self.assertEqual(MAX_CONTEXT_BYTES, 64 * 1024 * 1024)
        ig = DockerIgnore.from_text("# comment\n*.log\nbuild/\n!important.log\n**/*.tmp\n")
        self.assertTrue(ig.is_ignored("debug.log"))
        self.assertFalse(ig.is_ignored("important.log"))
        self.assertTrue(ig.is_ignored("build/out.js"))
        self.assertTrue(ig.is_ignored("a/b/c.tmp"))
        self.assertFalse(ig.is_ignored("src/main.py"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".dockerignore").write_text("*.log\nignored_dir/\n!keep.log\n", encoding="utf-8")
            (root / "app.py").write_text("print('hi')\n", encoding="utf-8")
            (root / "debug.log").write_text("noise", encoding="utf-8")
            (root / "keep.log").write_text("keep", encoding="utf-8")
            (root / ".env").write_text("SECRET=1", encoding="utf-8")
            (root / ".env.example").write_text("SECRET=", encoding="utf-8")
            (root / "cert.pem").write_text("KEY", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "pkg.js").write_text("x", encoding="utf-8")
            (root / "ignored_dir").mkdir()
            (root / "ignored_dir" / "a.txt").write_text("skip", encoding="utf-8")
            (root / "zeros.txt").write_bytes(b"A" * 100_000)

            archive = pack_directory_tar_gz(root, max_bytes=16_384)
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("app.py", names)
            self.assertIn("keep.log", names)
            self.assertIn(".env.example", names)
            self.assertIn("zeros.txt", names)
            self.assertNotIn("debug.log", names)
            self.assertNotIn(".env", names)
            self.assertNotIn("cert.pem", names)
            self.assertFalse(any(n.startswith(".git") or n.startswith("node_modules") or n.startswith("ignored_dir") for n in names))

    def test_remote_sandbox_relative_paths_and_build_timeout(self) -> None:
        seen_params: list[tuple[str, str, dict[str, str]]] = []
        seen_timeouts: list[tuple[str, float]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_params.append((request.method, request.url.path, dict(request.url.params)))
            if request.method == "POST" and request.url.path == "/v1/sandboxes":
                return httpx.Response(201, json={"id": "sbx_rel", "driver": "docker", "status": "running"})
            if request.method == "GET" and request.url.path.endswith("/files"):
                return httpx.Response(200, content=b"hello")
            if request.method == "PUT" and request.url.path.endswith("/files"):
                return httpx.Response(204)
            if request.method == "POST" and request.url.path.endswith("/archive/upload"):
                return httpx.Response(204)
            if request.method == "GET" and request.url.path.endswith("/archive/download"):
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                    info = tarfile.TarInfo("f.txt")
                    info.size = 2
                    tf.addfile(info, io.BytesIO(b"ok"))
                return httpx.Response(200, content=buf.getvalue())
            if request.method == "POST" and request.url.path.endswith("/exec"):
                body = json.loads(request.content.decode("utf-8"))
                seen_params.append(("EXEC_BODY", body.get("cwd") or "", {"cmd": str(body.get("command"))}))
                return httpx.Response(200, json={"exit_code": 0, "stdout": "/app/src/a.py\n", "stderr": "", "duration_s": 0.01, "timed_out": False})
            if request.method == "DELETE":
                return httpx.Response(204)
            raise AssertionError(f"Unexpected {request.method} {request.url}")

        provider = RemoteSandboxProvider(
            base_url="http://sandboxd.test",
            token="tok",
            timeout_s=60.0,
            build_timeout_s=420.0,
            heartbeat_interval_s=0.0,
            transport=httpx.MockTransport(handler),
        )
        self.assertEqual(provider.build_timeout_s, 420.0)

        orig_request = provider._client.request

        def spy_request(method: str, url: str, **kwargs: Any) -> httpx.Response:
            if kwargs.get("timeout") is not None:
                seen_timeouts.append((url, float(kwargs["timeout"])))
            return orig_request(method, url, **kwargs)

        with mock.patch.object(provider._client, "request", side_effect=spy_request):
            spec = SandboxSpec(image="alpine:3.20", workdir="/app", shm_size_mb=256)
            self.assertEqual(spec.to_wire()["shm_size_mb"], 256)
            with provider.create(spec) as sb:
                self.assertEqual(sb.read_file("src/main.py"), b"hello")
                sb.write_file("src/out.py", "x = 1")
                with tempfile.TemporaryDirectory() as td:
                    up = Path(td) / "up"
                    up.mkdir()
                    (up / "a.txt").write_text("a", encoding="utf-8")
                    sb.upload_dir(up, "sub/dir")
                    sb.download_dir("sub/dir", Path(td) / "down")
                sb.exec("pwd", cwd="src")
                sb.list_files("src")
                sb.grep("hello", "src")

        provider.close()
        self.assertIn(("/v1/sandboxes", 420.0), seen_timeouts)
        self.assertIn(("GET", "/v1/sandboxes/sbx_rel/files", {"path": "/app/src/main.py"}), seen_params)
        self.assertIn(("PUT", "/v1/sandboxes/sbx_rel/files", {"path": "/app/src/out.py"}), seen_params)
        self.assertIn(("POST", "/v1/sandboxes/sbx_rel/archive/upload", {"dest": "/app/sub/dir"}), seen_params)
        self.assertIn(("GET", "/v1/sandboxes/sbx_rel/archive/download", {"src": "/app/sub/dir"}), seen_params)
        self.assertTrue(any(m == "EXEC_BODY" and p == "/app/src" for m, p, _ in seen_params))
        self.assertTrue(any(m == "EXEC_BODY" and "/app/src" in d["cmd"] and "--exclude-dir=node_modules" in d["cmd"] for m, _, d in seen_params))

    def test_exec_proxy_bridge_runtime_detection_and_stderr(self) -> None:
        from grad.sandboxes.docker import _bridge_command, _detect_bridge_runtime

        with mock.patch(
            "grad.sandboxes.docker.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, b"node\n", b""),
        ):
            rt = _detect_bridge_runtime("docker", "cid_node")
        self.assertEqual(rt, "node")
        argv = _bridge_command("docker", "cid_node", "node")
        self.assertEqual(argv[:5], ["docker", "exec", "-i", "cid_node", "node"])

        with mock.patch(
            "grad.sandboxes.docker.subprocess.run",
            return_value=subprocess.CompletedProcess([], 1, b"", b"sh: not found"),
        ):
            with self.assertRaises(SandboxError) as cm:
                _detect_bridge_runtime("docker", "cid_empty")
            self.assertEqual(cm.exception.code, "proxy_bridge_failed")
            self.assertIn("sh: not found", str(cm.exception))


@unittest.skipUnless(_docker_available(), "Docker daemon not available")
class DockerProviderIntegrationTests(unittest.TestCase):
    def test_real_container_and_airgapped_proxy_bridge(self) -> None:
        class _EchoHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_GET(self) -> None:
                body = json.dumps({"path": self.path, "ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EchoHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        provider = DockerProvider()
        snap_tag: str | None = None
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                spec = SandboxSpec(image="python:3.12-slim", network="none", cpu=1.0, memory_mb=512)
                with provider.create(spec, rollout_id="ro_real_test") as sb:
                    res = sb.exec("python3 -c 'print(2 + 2)'")
                    self.assertTrue(res.ok)
                    self.assertEqual(res.stdout.strip(), "4")

                    sb.write_file("/workspace/note.txt", "hello docker")
                    self.assertEqual(sb.read_text("/workspace/note.txt"), "hello docker")

                    local_up = tmp_path / "upload"
                    local_up.mkdir()
                    (local_up / "nested.txt").write_text("from-host", encoding="utf-8")
                    sb.upload_dir(local_up, "/workspace/copied")
                    self.assertEqual(sb.read_text("/workspace/copied/nested.txt"), "from-host")

                    local_down = tmp_path / "download"
                    sb.download_dir("/workspace/copied", local_down)
                    self.assertEqual((local_down / "nested.txt").read_text(encoding="utf-8"), "from-host")

                    # Verify expose_proxy works inside --network=none
                    sbx_url = sb.expose_proxy(f"http://127.0.0.1:{port}/v1")
                    bridge_check = sb.exec(
                        f"python3 -c \"import urllib.request; print(urllib.request.urlopen('{sbx_url}/ping').read().decode())\""
                    )
                    self.assertTrue(bridge_check.ok, bridge_check.stderr)
                    self.assertEqual(json.loads(bridge_check.stdout.strip()), {"path": "/v1/ping", "ok": True})

                    snap_tag = sb.snapshot()

                assert snap_tag is not None
                with provider.create(SandboxSpec(snapshot_id=snap_tag, network="none")) as sb2:
                    self.assertEqual(sb2.read_text("/workspace/note.txt"), "hello docker")
        finally:
            srv.shutdown()
            srv.server_close()
            if snap_tag is not None:
                subprocess.run(["docker", "rmi", "-f", snap_tag], capture_output=True, check=False)


if __name__ == "__main__":
    unittest.main()
