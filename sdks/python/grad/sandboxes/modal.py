"""Optional Modal sandbox provider (``pip install "grad-sdk[modal]"``)."""

from __future__ import annotations

import base64
import importlib
import inspect
import posixpath
import shlex
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import (
    ExecResult,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    pack_directory_tar_gz,
    resolve_dockerfile_context,
    unpack_tar_gz_safe,
    validate_remote_path,
)

__all__ = ["ModalProvider", "ModalSandbox"]


def _import_modal() -> Any:
    try:
        return importlib.import_module("modal")
    except ImportError as exc:
        raise ImportError(
            'ModalProvider requires the optional modal package. Install it with: pip install "grad-sdk[modal]"'
        ) from exc


def _read_stream(stream: Any) -> str:
    if stream is None:
        return ""
    read_fn = getattr(stream, "read", None)
    if callable(read_fn):
        raw = read_fn()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)
    return str(stream)


class ModalSandbox(Sandbox):
    """A live Modal ``Sandbox`` wrapped behind the :class:`Sandbox` interface."""

    provider_name = "modal"

    def __init__(self, *, sandbox_id: str, handle: Any, spec: SandboxSpec) -> None:
        self.id = sandbox_id
        self._handle = handle
        self.spec = spec
        self._close_lock = threading.Lock()
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise SandboxError(f"Sandbox {self.id} is already closed.", code="sandbox_closed")

    def _resolve_path(self, path: str) -> str:
        clean = validate_remote_path(path)
        if clean.startswith("/"):
            return posixpath.normpath(clean)
        return posixpath.normpath(posixpath.join(self.spec.workdir, clean))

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
        effective_cwd = cwd if cwd is not None else self.spec.workdir
        if isinstance(command, str):
            shell_cmd = command
        else:
            args = [str(part) for part in command]
            if not args:
                raise SandboxError("Command sequence must not be empty.", code="invalid_command")
            shell_cmd = " ".join(shlex.quote(a) for a in args)

        prefixes: list[str] = []
        if effective_cwd:
            prefixes.append(f"cd {shlex.quote(effective_cwd)}")
        if env:
            exports = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
            prefixes.append(f"export {exports}")
        full_cmd = " && ".join([*prefixes, shell_cmd]) if prefixes else shell_cmd

        start = time.monotonic()
        exec_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(self._handle.exec)
            if "timeout" in sig.parameters:
                exec_kwargs["timeout"] = int(max(1, round(timeout_s)))
        except (TypeError, ValueError):
            pass

        try:
            proc = self._handle.exec("/bin/sh", "-c", full_cmd, **exec_kwargs)
            if stdin is not None:
                stdin_stream = getattr(proc, "stdin", None)
                if stdin_stream is not None:
                    data = stdin.encode("utf-8") if isinstance(stdin, str) else bytes(stdin)
                    write_fn = getattr(stdin_stream, "write", None)
                    if callable(write_fn):
                        try:
                            write_fn(data)
                        except TypeError:
                            write_fn(data.decode("utf-8", errors="replace"))
                    write_eof = getattr(stdin_stream, "write_eof", None)
                    if callable(write_eof):
                        write_eof()
                    drain = getattr(stdin_stream, "drain", None)
                    if callable(drain):
                        drain()

            wait_fn = getattr(proc, "wait", None)
            timed_out = False
            if callable(wait_fn):
                try:
                    wait_sig = inspect.signature(wait_fn)
                    if "timeout" in wait_sig.parameters:
                        wait_fn(timeout=timeout_s)
                    else:
                        wait_fn()
                except TimeoutError:
                    timed_out = True
            duration = time.monotonic() - start
            stdout = _read_stream(getattr(proc, "stdout", None))
            stderr = _read_stream(getattr(proc, "stderr", None))
            rc = getattr(proc, "returncode", 0)
            exit_code = -1 if timed_out else (int(rc) if rc is not None else 0)
            return ExecResult(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                duration_s=duration,
                timed_out=timed_out,
            )
        except TimeoutError:
            return ExecResult(
                exit_code=-1,
                stdout="",
                stderr="Command timed out.",
                duration_s=time.monotonic() - start,
                timed_out=True,
            )
        except Exception as exc:
            raise SandboxError(f"Modal exec failed in sandbox {self.id}: {exc}", code="modal_exec_failed") from exc

    def read_file(self, path: str) -> bytes:
        self._check_open()
        remote = self._resolve_path(path)
        open_fn = getattr(self._handle, "open", None)
        if callable(open_fn):
            try:
                with open_fn(remote, "rb") as fh:
                    raw = fh.read()
                    return raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
            except FileNotFoundError as exc:
                raise SandboxError(f"File not found in Modal sandbox: {remote}", code="file_not_found") from exc
            except Exception as exc:
                raise SandboxError(f"Failed to read {remote} from Modal sandbox: {exc}", code="read_file_failed") from exc

        res = self.exec(f"base64 -w0 {shlex.quote(remote)} 2>/dev/null || base64 {shlex.quote(remote)}", cwd="/")
        if not res.ok:
            raise SandboxError(f"Failed to read {remote} from Modal sandbox: {res.stderr}", code="read_file_failed")
        return base64.b64decode(res.stdout.strip())

    def write_file(self, path: str, data: bytes | str) -> None:
        self._check_open()
        remote = self._resolve_path(path)
        payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        parent = posixpath.dirname(remote) or "/"
        if parent != "/":
            mk = self.exec(["mkdir", "-p", parent], cwd="/", timeout_s=30.0)
            if not mk.ok:
                raise SandboxError(f"Failed to create directory {parent}: {mk.stderr}", code="write_file_failed")

        open_fn = getattr(self._handle, "open", None)
        if callable(open_fn):
            try:
                with open_fn(remote, "wb") as fh:
                    fh.write(payload)
                return
            except Exception as exc:
                raise SandboxError(f"Failed to write {remote} in Modal sandbox: {exc}", code="write_file_failed") from exc

        encoded = base64.b64encode(payload).decode("ascii")
        res = self.exec(f"base64 -d > {shlex.quote(remote)}", cwd="/", stdin=encoded)
        if not res.ok:
            raise SandboxError(f"Failed to write {remote} in Modal sandbox: {res.stderr}", code="write_file_failed")

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        self._check_open()
        remote = self._resolve_path(remote_dir)
        archive = pack_directory_tar_gz(local_dir)
        tmp_archive = f"/tmp/grad-upload-{uuid.uuid4().hex[:10]}.tar.gz"
        self.write_file(tmp_archive, archive)
        try:
            res = self.exec(
                f"mkdir -p {shlex.quote(remote)} && tar -xzf {shlex.quote(tmp_archive)} -C {shlex.quote(remote)}",
                cwd="/",
                timeout_s=120.0,
            )
            if not res.ok:
                raise SandboxError(f"Failed to extract archive to {remote}: {res.stderr}", code="upload_failed")
        finally:
            self.exec(["rm", "-f", tmp_archive], cwd="/", timeout_s=15.0)

    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        self._check_open()
        remote = self._resolve_path(remote_dir)
        tmp_archive = f"/tmp/grad-download-{uuid.uuid4().hex[:10]}.tar.gz"
        try:
            res = self.exec(
                f"tar -czf {shlex.quote(tmp_archive)} -C {shlex.quote(remote)} .",
                cwd="/",
                timeout_s=120.0,
            )
            if not res.ok:
                raise SandboxError(f"Failed to archive {remote}: {res.stderr}", code="download_failed")
            archive = self.read_file(tmp_archive)
        finally:
            self.exec(["rm", "-f", tmp_archive], cwd="/", timeout_s=15.0)
        unpack_tar_gz_safe(archive, local_dir)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        terminate = getattr(self._handle, "terminate", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:
                pass


class ModalProvider(SandboxProvider):
    """Provisions single-container cloud sandboxes via Modal (``modal.Sandbox``)."""

    name = "modal"
    supports_compose = False
    supports_snapshots = False

    def __init__(
        self,
        *,
        app_name: str = "grad-sandboxes",
        app: Any = None,
        modal_module: Any = None,
    ) -> None:
        self.app_name = app_name
        self._app = app
        self._modal = modal_module

    def _get_modal(self) -> Any:
        if self._modal is None:
            self._modal = _import_modal()
        return self._modal

    def _get_app(self, modal_mod: Any) -> Any:
        if self._app is not None:
            return self._app
        app_cls = getattr(modal_mod, "App", None)
        lookup = getattr(app_cls, "lookup", None)
        if callable(lookup):
            self._app = lookup(self.app_name, create_if_missing=True)
            return self._app
        return None

    def _build_image(self, modal_mod: Any, spec: SandboxSpec) -> Any:
        image_cls = modal_mod.Image
        if spec.dockerfile is not None:
            context_dir, dockerfile_rel = resolve_dockerfile_context(spec.dockerfile)
            dockerfile_path = str(context_dir / dockerfile_rel)
            from_df = image_cls.from_dockerfile
            try:
                sig = inspect.signature(from_df)
                if "context_dir" in sig.parameters:
                    return from_df(dockerfile_path, context_dir=str(context_dir))
            except (TypeError, ValueError):
                pass
            return from_df(dockerfile_path)
        if spec.image is not None:
            return image_cls.from_registry(spec.image)
        raise SandboxError("ModalProvider requires spec.image or spec.dockerfile.", code="invalid_spec")

    def create(
        self,
        spec: SandboxSpec,
        *,
        rollout_id: str | None = None,
        ttl_s: float | None = None,
    ) -> ModalSandbox:
        del rollout_id
        spec.validate_source()
        if spec.is_compose:
            raise SandboxError(
                "ModalProvider does not support multi-container Docker Compose specs. "
                "Use RouterProvider.by_capability(single=ModalProvider(), compose=DockerProvider()) "
                "or RemoteSandboxProvider for Compose stacks.",
                code="unsupported_compose",
            )
        if spec.snapshot_id is not None and spec.image is None and spec.dockerfile is None:
            raise SandboxError(
                "ModalProvider does not support resuming from snapshot_id without image/dockerfile.",
                code="unsupported_snapshot",
            )

        modal_mod = self._get_modal()
        img = self._build_image(modal_mod, spec)
        app = self._get_app(modal_mod)

        create_kwargs: dict[str, Any] = {
            "image": img,
            "cpu": spec.cpu,
            "memory": spec.memory_mb,
            "block_network": spec.network == "none",
            "timeout": int(max(1, round(ttl_s if ttl_s is not None else spec.timeout_s))),
            "workdir": spec.workdir,
        }
        if app is not None:
            create_kwargs["app"] = app
        if spec.gpu > 0:
            create_kwargs["gpu"] = "any" if spec.gpu == 1 else f"any:{spec.gpu}"
        if spec.env:
            create_kwargs["env"] = dict(spec.env)

        try:
            handle = modal_mod.Sandbox.create(**create_kwargs)
        except Exception as exc:
            raise SandboxError(f"modal.Sandbox.create failed: {exc}", code="modal_create_failed") from exc

        sb_id = str(getattr(handle, "object_id", None) or f"modal_{uuid.uuid4().hex[:12]}")
        return ModalSandbox(sandbox_id=sb_id, handle=handle, spec=spec)
