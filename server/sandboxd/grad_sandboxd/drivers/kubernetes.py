"""Kubernetes Pod / Kata / gVisor RuntimeClass sandbox driver.

Supports:
- Single-container Pods with configurable RuntimeClass (e.g. kata-fc, gvisor)
- Multi-container sidecar Pods translated from Compose YAML specs
- Default-deny NetworkPolicy labels and optional per-sandbox NetworkPolicy creation
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
import logging
import math
import os
import posixpath
import shutil
import tarfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import httpx
import yaml

from ..archive import validate_tar_gz
from ..models import (
    ExecRequest,
    ExecResponse,
    FileNotFoundSandboxError,
    SandboxError,
    SandboxHandle,
    SandboxSpec,
    SandboxTimeoutError,
    SnapshotInfo,
    validate_abs_path,
)
from . import SandboxDriver
from .docker import CommandRunner, default_command_runner

if TYPE_CHECKING:
    from ..proxy import ProxyManager, ProxyRoute

logger = logging.getLogger(__name__)

IN_CLUSTER_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
IN_CLUSTER_CA_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
IN_CLUSTER_NS_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")


def _k8s_name(prefix: str, value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in value.lower()).strip("-")
    return f"{prefix}-{cleaned}"[:63].rstrip("-")


def _parse_compose_env(raw_env: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    if isinstance(raw_env, dict):
        for k, v in raw_env.items():
            if v is not None:
                result[str(k)] = str(v)
    elif isinstance(raw_env, list):
        for item in raw_env:
            s = str(item)
            if "=" in s:
                k, v = s.split("=", 1)
                result[k] = v
    return result


def _parse_compose_cmd(raw_cmd: Any) -> list[str] | None:
    if raw_cmd is None:
        return None
    if isinstance(raw_cmd, list):
        return [str(x) for x in raw_cmd]
    if isinstance(raw_cmd, str):
        return ["sh", "-c", raw_cmd]
    return None


def build_pod_manifest(
    sandbox_id: str,
    spec: SandboxSpec,
    *,
    namespace: str,
    runtime_class_name: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Build a hardened Kubernetes Pod manifest and return ``(manifest, primary_container)``."""
    pod_name = _k8s_name("grad-sbx", sandbox_id)

    labels: dict[str, str] = {
        "app.kubernetes.io/managed-by": "grad-sandboxd",
        "app.kubernetes.io/component": "sandbox",
        "grad.sandbox/id": sandbox_id,
        "grad.sandbox/network": spec.network,
        "grad.sandbox/deny-egress": "true" if spec.network == "none" else "false",
    }
    for k, v in spec.labels.items():
        safe_k = _k8s_name("grad-user", k)[:63]
        labels[f"grad.sandbox.user/{safe_k}"] = str(v)[:63]

    containers: list[dict[str, Any]] = []
    primary_container = "sandbox"

    if spec.compose_yaml:
        parsed = yaml.safe_load(spec.compose_yaml)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("services"), dict) or not parsed["services"]:
            raise SandboxError("invalid_spec", "compose_yaml must define at least one service", 400)
        services: dict[str, Any] = parsed["services"]
        service_names = [str(s) for s in services.keys()]
        primary_service = spec.primary_service or service_names[0]
        if primary_service not in services:
            raise SandboxError(
                "invalid_spec",
                f"primary_service {primary_service!r} not in compose services {service_names}",
                400,
            )
        primary_container = _k8s_name("svc", primary_service)
        num_services = max(1, len(service_names))
        per_cpu_m = max(100, int((spec.cpu * 1000) / num_services))
        per_mem_mi = max(64, int(spec.memory_mb / num_services))
        per_disk_mi = max(256, int(spec.disk_mb / num_services))

        for svc_name, svc_cfg in services.items():
            cfg = svc_cfg or {}
            image = cfg.get("image")
            if not image:
                raise SandboxError(
                    "invalid_spec",
                    f"Kubernetes multi-container Pod requires an 'image' for service {svc_name!r}",
                    400,
                )
            cname = _k8s_name("svc", str(svc_name))
            svc_env = {**_parse_compose_env(cfg.get("environment")), **(spec.env if str(svc_name) == primary_service else {})}
            c: dict[str, Any] = {
                "name": cname,
                "image": str(image),
                "env": [{"name": k, "value": v} for k, v in svc_env.items()],
                "resources": {
                    "requests": {"cpu": f"{max(50, per_cpu_m // 2)}m", "memory": f"{max(64, per_mem_mi // 2)}Mi"},
                    "limits": {
                        "cpu": f"{per_cpu_m}m",
                        "memory": f"{per_mem_mi}Mi",
                        "ephemeral-storage": f"{per_disk_mi}Mi",
                    },
                },
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                    "seccompProfile": {"type": "RuntimeDefault"},
                },
            }
            if cfg.get("working_dir"):
                c["workingDir"] = str(cfg["working_dir"])
            elif str(svc_name) == primary_service:
                c["workingDir"] = spec.workdir
            entrypoint = _parse_compose_cmd(cfg.get("entrypoint"))
            command = _parse_compose_cmd(cfg.get("command"))
            if entrypoint:
                c["command"] = entrypoint
            if command:
                c["args"] = command
            elif str(svc_name) == primary_service and not entrypoint:
                c["command"] = [
                    "sh",
                    "-c",
                    'mkdir -p "$1" && trap "exit 0" TERM INT; while :; do sleep 3600 & wait $!; done',
                    "--",
                    spec.workdir,
                ]
            containers.append(c)
    else:
        if not spec.image:
            raise SandboxError(
                "invalid_spec",
                "Kubernetes driver requires spec.image or spec.compose_yaml",
                422,
            )
        cpu_millis = max(100, int(spec.cpu * 1000))
        limits: dict[str, str] = {
            "cpu": f"{cpu_millis}m",
            "memory": f"{spec.memory_mb}Mi",
            "ephemeral-storage": f"{spec.disk_mb}Mi",
        }
        requests: dict[str, str] = {
            "cpu": f"{max(100, cpu_millis // 2)}m",
            "memory": f"{max(64, spec.memory_mb // 2)}Mi",
        }
        if spec.gpu > 0:
            limits["nvidia.com/gpu"] = str(spec.gpu)
            requests["nvidia.com/gpu"] = str(spec.gpu)

        containers.append(
            {
                "name": primary_container,
                "image": spec.image,
                "workingDir": spec.workdir,
                "command": [
                    "sh",
                    "-c",
                    'mkdir -p "$1" && trap "exit 0" TERM INT; while :; do sleep 3600 & wait $!; done',
                    "--",
                    spec.workdir,
                ],
                "env": [{"name": k, "value": v} for k, v in spec.env.items()],
                "resources": {"requests": requests, "limits": limits},
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                    "seccompProfile": {"type": "RuntimeDefault"},
                },
            }
        )

    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "enableServiceLinks": False,
        "activeDeadlineSeconds": max(1, int(math.ceil(spec.timeout_s))),
        "containers": containers,
    }
    if runtime_class_name:
        pod_spec["runtimeClassName"] = runtime_class_name

    manifest: dict[str, Any] = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": namespace,
            "labels": labels,
        },
        "spec": pod_spec,
    }
    return manifest, primary_container


def build_network_policy_manifest(
    sandbox_id: str,
    spec: SandboxSpec,
    *,
    namespace: str,
    proxy_port: int | None = None,
) -> dict[str, Any]:
    """Build a default-deny egress NetworkPolicy matching the sandbox Pod."""
    egress_rules: list[dict[str, Any]] = []

    if spec.network in ("egress_allowlist", "allowlist"):
        # Allow DNS and explicit allowlist CIDRs when allowlist mode is requested
        egress_rules.append(
            {
                "ports": [
                    {"protocol": "UDP", "port": 53},
                    {"protocol": "TCP", "port": 53},
                ]
            }
        )
        for cidr in spec.egress_allowlist:
            if "/" in cidr:
                egress_rules.append({"to": [{"ipBlock": {"cidr": cidr}}]})
    elif spec.network in ("full", "bridge"):
        egress_rules.append(
            {
                "to": [
                    {
                        "ipBlock": {
                            "cidr": "0.0.0.0/0",
                            "except": [
                                "169.254.0.0/16",
                                "10.0.0.0/8",
                                "172.16.0.0/12",
                                "192.168.0.0/16",
                                "100.64.0.0/10",
                            ],
                        }
                    }
                ]
            }
        )

    if proxy_port is not None:
        egress_rules.append(
            {
                "to": [{"podSelector": {"matchLabels": {"app.kubernetes.io/component": "sandboxd"}}}],
                "ports": [{"protocol": "TCP", "port": proxy_port}],
            }
        )

    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {
            "name": _k8s_name("grad-sbx-np", sandbox_id),
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/managed-by": "grad-sandboxd",
                "grad.sandbox/id": sandbox_id,
            },
        },
        "spec": {
            "podSelector": {"matchLabels": {"grad.sandbox/id": sandbox_id}},
            "policyTypes": ["Ingress", "Egress"],
            "ingress": [],
            "egress": egress_rules,
        },
    }


class KubernetesClient(Protocol):
    async def is_available(self) -> bool: ...
    async def create_pod(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]: ...
    async def get_pod(self, namespace: str, name: str) -> dict[str, Any] | None: ...
    async def delete_pod(self, namespace: str, name: str) -> None: ...
    async def create_network_policy(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]: ...
    async def delete_network_policy(self, namespace: str, name: str) -> None: ...
    async def exec_pod(
        self,
        namespace: str,
        pod_name: str,
        container: str,
        argv: list[str],
        *,
        stdin_bytes: bytes | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[int, bytes, bytes, bool, float]: ...


class KubectlKubernetesClient:
    """Kubernetes client using in-cluster REST API (when available) or kubectl CLI."""

    def __init__(
        self,
        *,
        kubectl_bin: str = "kubectl",
        runner: CommandRunner = default_command_runner,
        api_server: str | None = None,
        bearer_token: str | None = None,
        ca_cert: str | None = None,
    ) -> None:
        self.kubectl_bin = kubectl_bin
        self.runner = runner
        self.api_server = api_server
        self.bearer_token = bearer_token
        self.ca_cert = ca_cert

        if self.api_server is None and IN_CLUSTER_TOKEN_PATH.is_file():
            host = os.environ.get("KUBERNETES_SERVICE_HOST")
            port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
            if host:
                self.api_server = f"https://{host}:{port}"
                self.bearer_token = IN_CLUSTER_TOKEN_PATH.read_text(encoding="utf-8").strip()
                if IN_CLUSTER_CA_PATH.is_file():
                    self.ca_cert = str(IN_CLUSTER_CA_PATH)

    def _http_client(self, *, timeout: float = 30.0) -> httpx.AsyncClient:
        assert self.api_server is not None
        headers = {"Accept": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        verify: str | bool = self.ca_cert if self.ca_cert else True
        return httpx.AsyncClient(
            base_url=self.api_server, headers=headers, verify=verify, timeout=timeout
        )

    @staticmethod
    def _has_kubeconfig() -> bool:
        raw_env = os.environ.get("KUBECONFIG", "").strip()
        if raw_env:
            return any(
                Path(entry).expanduser().is_file()
                for entry in raw_env.split(os.pathsep)
                if entry.strip()
            )
        return (Path.home() / ".kube" / "config").is_file()

    async def is_available(self) -> bool:
        if self.api_server:
            try:
                async with self._http_client(timeout=1.5) as client:
                    resp = await client.get("/healthz")
                    return resp.status_code == 200
            except Exception:
                return False
        if self.runner is default_command_runner:
            if shutil.which(self.kubectl_bin) is None:
                return False
            if not self._has_kubeconfig():
                return False
        res = await self.runner([self.kubectl_bin, "cluster-info"], None, 1.5, None)
        return res.returncode == 0

    async def create_pod(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        if self.api_server:
            async with self._http_client() as client:
                resp = await client.post(f"/api/v1/namespaces/{namespace}/pods", json=manifest)
                if resp.status_code >= 400:
                    raise SandboxError("k8s_create_failed", f"K8s Pod create failed: {resp.text}", 500)
                return resp.json()
        res = await self.runner(
            [self.kubectl_bin, "apply", "-n", namespace, "-f", "-", "-o", "json"],
            json.dumps(manifest).encode("utf-8"),
            30.0,
            None,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("k8s_create_failed", f"kubectl apply Pod failed: {err}", 500)
        return json.loads(res.stdout.decode("utf-8") or "{}")

    async def get_pod(self, namespace: str, name: str) -> dict[str, Any] | None:
        if self.api_server:
            async with self._http_client() as client:
                resp = await client.get(f"/api/v1/namespaces/{namespace}/pods/{name}")
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp.json()
        res = await self.runner(
            [self.kubectl_bin, "get", "pod", name, "-n", namespace, "-o", "json"],
            None,
            15.0,
            None,
        )
        if res.returncode != 0:
            return None
        return json.loads(res.stdout.decode("utf-8") or "{}")

    async def delete_pod(self, namespace: str, name: str) -> None:
        if self.api_server:
            async with self._http_client() as client:
                await client.delete(f"/api/v1/namespaces/{namespace}/pods/{name}")
            return
        await self.runner(
            [self.kubectl_bin, "delete", "pod", name, "-n", namespace, "--ignore-not-found=true", "--wait=false"],
            None,
            20.0,
            None,
        )

    async def create_network_policy(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        if self.api_server:
            async with self._http_client() as client:
                resp = await client.post(
                    f"/apis/networking.k8s.io/v1/namespaces/{namespace}/networkpolicies",
                    json=manifest,
                )
                if resp.status_code >= 400:
                    raise SandboxError("k8s_netpol_failed", f"K8s NetworkPolicy create failed: {resp.text}", 500)
                return resp.json()
        res = await self.runner(
            [self.kubectl_bin, "apply", "-n", namespace, "-f", "-", "-o", "json"],
            json.dumps(manifest).encode("utf-8"),
            30.0,
            None,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError("k8s_netpol_failed", f"kubectl apply NetworkPolicy failed: {err}", 500)
        return json.loads(res.stdout.decode("utf-8") or "{}")

    async def delete_network_policy(self, namespace: str, name: str) -> None:
        if self.api_server:
            async with self._http_client() as client:
                await client.delete(
                    f"/apis/networking.k8s.io/v1/namespaces/{namespace}/networkpolicies/{name}"
                )
            return
        await self.runner(
            [self.kubectl_bin, "delete", "networkpolicy", name, "-n", namespace, "--ignore-not-found=true"],
            None,
            20.0,
            None,
        )

    async def exec_pod(
        self,
        namespace: str,
        pod_name: str,
        container: str,
        argv: list[str],
        *,
        stdin_bytes: bytes | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[int, bytes, bytes, bool, float]:
        cmd = [self.kubectl_bin, "exec", "-n", namespace, pod_name, "-c", container]
        if stdin_bytes is not None:
            cmd.append("-i")
        cmd.append("--")
        cmd.extend(argv)
        res = await self.runner(cmd, stdin_bytes, timeout_s, None)
        return res.returncode, res.stdout, res.stderr, res.timed_out, res.duration_s


class KubernetesSandboxDriver(SandboxDriver):
    """Kubernetes Pod driver supporting Kata / gVisor RuntimeClass and sidecar Compose stacks."""

    name = "kubernetes"
    supports_snapshots = False

    def __init__(
        self,
        *,
        client: KubernetesClient | None = None,
        namespace: str | None = None,
        runtime_class_name: str | None = None,
        create_network_policy: bool = True,
        ready_timeout_s: float = 120.0,
        poll_interval_s: float = 0.5,
        proxy_service_host: str | None = None,
    ) -> None:
        self.client: KubernetesClient = client or KubectlKubernetesClient()
        default_ns = "default"
        if IN_CLUSTER_NS_PATH.is_file():
            default_ns = IN_CLUSTER_NS_PATH.read_text(encoding="utf-8").strip() or "default"
        self.namespace = namespace or os.environ.get("GRAD_K8S_NAMESPACE") or default_ns
        self.runtime_class_name = (
            runtime_class_name
            if runtime_class_name is not None
            else (os.environ.get("GRAD_K8S_RUNTIME_CLASS") or None)
        )
        self.create_network_policy = create_network_policy
        self.ready_timeout_s = ready_timeout_s
        self.poll_interval_s = poll_interval_s
        self.proxy_service_host = proxy_service_host or os.environ.get(
            "GRAD_K8S_PROXY_HOST", "grad-sandboxd"
        )

    async def is_available(self) -> bool:
        return await self.client.is_available()

    async def create(self, sandbox_id: str, spec: SandboxSpec) -> SandboxHandle:
        manifest, primary_container = build_pod_manifest(
            sandbox_id,
            spec,
            namespace=self.namespace,
            runtime_class_name=self.runtime_class_name,
        )
        pod_name = manifest["metadata"]["name"]
        netpol_name: str | None = None

        try:
            if self.create_network_policy:
                np_manifest = build_network_policy_manifest(
                    sandbox_id,
                    spec,
                    namespace=self.namespace,
                )
                netpol_name = np_manifest["metadata"]["name"]
                await self.client.create_network_policy(self.namespace, np_manifest)

            await self.client.create_pod(self.namespace, manifest)
            await self._wait_for_running(pod_name)
        except Exception:
            await self.client.delete_pod(self.namespace, pod_name)
            if netpol_name:
                await self.client.delete_network_policy(self.namespace, netpol_name)
            raise

        return SandboxHandle(
            sandbox_id=sandbox_id,
            driver=self.name,
            spec=spec,
            status="running",
            metadata={
                "namespace": self.namespace,
                "pod_name": pod_name,
                "primary_container": primary_container,
                "network_policy_name": netpol_name,
                "runtime_class_name": self.runtime_class_name,
            },
        )

    async def _wait_for_running(self, pod_name: str) -> None:
        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            pod = await self.client.get_pod(self.namespace, pod_name)
            if pod is not None:
                phase = pod.get("status", {}).get("phase")
                if phase == "Running":
                    return
                if phase in ("Failed", "Succeeded"):
                    raise SandboxError(
                        "k8s_pod_failed",
                        f"Sandbox Pod {pod_name} entered terminal phase {phase}",
                        500,
                    )
            await asyncio.sleep(self.poll_interval_s)
        raise SandboxTimeoutError(
            f"Timed out waiting for Kubernetes Pod {pod_name} to enter Running state"
        )

    async def exec(self, handle: SandboxHandle, req: ExecRequest) -> ExecResponse:
        ns = str(handle.metadata["namespace"])
        pod_name = str(handle.metadata["pod_name"])
        container = str(handle.metadata["primary_container"])
        cwd = req.cwd or handle.spec.workdir
        merged_env = {**handle.spec.env, **req.env}

        argv = req.argv()
        # Wrap with env and cd safely via sh -c with positional arguments (no injection!)
        wrapper_parts: list[str] = []
        wrapper_argv: list[str] = ["sh", "-c"]
        script = 'cd "$1" && shift && exec "$@"'
        if merged_env:
            env_prefix = ["env", *(f"{k}={v}" for k, v in merged_env.items())]
            wrapper_parts = [cwd, *env_prefix, *argv]
        else:
            wrapper_parts = [cwd, *argv]
        full_argv = [*wrapper_argv, script, "--", *wrapper_parts]

        stdin_bytes = req.stdin.encode("utf-8") if req.stdin is not None else None
        rc, stdout_b, stderr_b, timed_out, duration_s = await self.client.exec_pod(
            ns,
            pod_name,
            container,
            full_argv,
            stdin_bytes=stdin_bytes,
            timeout_s=req.timeout_s,
        )
        return ExecResponse(
            exit_code=rc,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            duration_s=duration_s,
            timed_out=timed_out,
        )

    async def read_file(self, handle: SandboxHandle, path: str) -> bytes:
        path = validate_abs_path(path, "path")
        ns = str(handle.metadata["namespace"])
        pod_name = str(handle.metadata["pod_name"])
        container = str(handle.metadata["primary_container"])

        rc, stdout_b, stderr_b, _, _ = await self.client.exec_pod(
            ns,
            pod_name,
            container,
            ["sh", "-c", 'test -f "$1" && cat "$1"', "--", path],
            timeout_s=60.0,
        )
        if rc != 0:
            raise FileNotFoundSandboxError(path)
        return stdout_b

    async def write_file(self, handle: SandboxHandle, path: str, data: bytes) -> None:
        path = validate_abs_path(path, "path")
        parent_dir = posixpath.dirname(path) or "/"
        ns = str(handle.metadata["namespace"])
        pod_name = str(handle.metadata["pod_name"])
        container = str(handle.metadata["primary_container"])

        rc, _, stderr_b, _, _ = await self.client.exec_pod(
            ns,
            pod_name,
            container,
            ["sh", "-c", 'mkdir -p "$1" && cat > "$2"', "--", parent_dir, path],
            stdin_bytes=data,
            timeout_s=60.0,
        )
        if rc != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise SandboxError("file_write_failed", f"Kubernetes write_file failed: {err}", 500)

    async def upload_archive(
        self, handle: SandboxHandle, dest: str, tar_gz_bytes: bytes
    ) -> None:
        dest = validate_abs_path(dest, "dest")
        safe_tar = validate_tar_gz(tar_gz_bytes)
        ns = str(handle.metadata["namespace"])
        pod_name = str(handle.metadata["pod_name"])
        container = str(handle.metadata["primary_container"])

        rc, _, stderr_b, _, _ = await self.client.exec_pod(
            ns,
            pod_name,
            container,
            ["sh", "-c", 'mkdir -p "$1" && tar -xf - -C "$1"', "--", dest],
            stdin_bytes=safe_tar,
            timeout_s=120.0,
        )
        if rc != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise SandboxError("archive_upload_failed", f"Kubernetes upload_archive failed: {err}", 500)

    async def download_archive(self, handle: SandboxHandle, src: str) -> bytes:
        src = validate_abs_path(src, "src")
        ns = str(handle.metadata["namespace"])
        pod_name = str(handle.metadata["pod_name"])
        container = str(handle.metadata["primary_container"])

        rc, stdout_b, stderr_b, _, _ = await self.client.exec_pod(
            ns,
            pod_name,
            container,
            [
                "sh",
                "-c",
                'if [ -d "$1" ]; then tar -czf - -C "$1" .; elif [ -f "$1" ]; then tar -czf - -C "$(dirname "$1")" "$(basename "$1")"; else exit 2; fi',
                "--",
                src,
            ],
            timeout_s=120.0,
        )
        if rc == 2:
            raise FileNotFoundSandboxError(src)
        if rc != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise SandboxError("archive_download_failed", f"Kubernetes download_archive failed: {err}", 500)
        return stdout_b

    async def snapshot(
        self, handle: SandboxHandle, snapshot_id: str, name: str | None = None
    ) -> SnapshotInfo:
        raise SandboxError(
            "snapshots_unsupported",
            "Kubernetes Pod driver does not support live container snapshots; use firecracker or docker",
            422,
        )

    async def attach_proxy(
        self,
        handle: SandboxHandle,
        route: ProxyRoute,
        proxy_manager: ProxyManager,
    ) -> str:
        return await proxy_manager.tcp_sandbox_url(route, host_override=self.proxy_service_host)

    async def destroy(self, handle: SandboxHandle) -> None:
        ns = str(handle.metadata.get("namespace", self.namespace))
        pod_name = handle.metadata.get("pod_name")
        netpol_name = handle.metadata.get("network_policy_name")
        if pod_name:
            await self.client.delete_pod(ns, str(pod_name))
        if netpol_name:
            await self.client.delete_network_policy(ns, str(netpol_name))
        handle.status = "stopped"
