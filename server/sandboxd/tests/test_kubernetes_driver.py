"""Unit tests for KubernetesSandboxDriver (Kata/gVisor RuntimeClass, sidecar Compose Pods, NetworkPolicy)."""

from __future__ import annotations

from typing import Any

import pytest

from grad_sandboxd.drivers.kubernetes import (
    KubernetesSandboxDriver,
    build_network_policy_manifest,
    build_pod_manifest,
)
from grad_sandboxd.models import (
    ExecRequest,
    FileNotFoundSandboxError,
    SandboxError,
    SandboxSpec,
)

from .conftest import make_tar_gz


class FakeK8sClient:
    def __init__(self, *, phase: str = "Running", available: bool = True) -> None:
        self._phase = phase
        self._available = available
        self.pods: dict[tuple[str, str], dict[str, Any]] = {}
        self.netpols: dict[tuple[str, str], dict[str, Any]] = {}
        self.deleted_pods: list[tuple[str, str]] = []
        self.deleted_netpols: list[tuple[str, str]] = []
        self.exec_calls: list[dict[str, Any]] = []
        self.files: dict[str, bytes] = {}

    async def is_available(self) -> bool:
        return self._available

    async def create_pod(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        name = manifest["metadata"]["name"]
        stored = {**manifest, "status": {"phase": self._phase}}
        self.pods[(namespace, name)] = stored
        return stored

    async def get_pod(self, namespace: str, name: str) -> dict[str, Any] | None:
        return self.pods.get((namespace, name))

    async def delete_pod(self, namespace: str, name: str) -> None:
        self.deleted_pods.append((namespace, name))
        self.pods.pop((namespace, name), None)

    async def create_network_policy(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        name = manifest["metadata"]["name"]
        self.netpols[(namespace, name)] = manifest
        return manifest

    async def delete_network_policy(self, namespace: str, name: str) -> None:
        self.deleted_netpols.append((namespace, name))
        self.netpols.pop((namespace, name), None)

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
        self.exec_calls.append(
            {
                "namespace": namespace,
                "pod_name": pod_name,
                "container": container,
                "argv": argv,
                "stdin_bytes": stdin_bytes,
                "timeout_s": timeout_s,
            }
        )
        script = argv[2] if len(argv) > 2 else ""
        if 'cat > "$2"' in script:
            self.files[argv[-1]] = stdin_bytes or b""
            return 0, b"", b"", False, 0.01
        if 'test -f "$1" && cat "$1"' in script:
            path = argv[-1]
            if path not in self.files:
                return 1, b"", b"not found", False, 0.01
            return 0, self.files[path], b"", False, 0.01
        if "tar -xf -" in script:
            return 0, b"", b"", False, 0.02
        if "tar -czf -" in script:
            return 0, make_tar_gz({"a.txt": b"from-k8s"}), b"", False, 0.02
        return 0, b"k8s-stdout\n", b"", False, 0.03


def test_build_pod_manifest_kata_runtimeclass_and_gpu() -> None:
    spec = SandboxSpec(
        image="python:3.13-slim",
        cpu=4.0,
        memory_mb=4096,
        disk_mb=20480,
        gpu=1,
        network="none",
        env={"FOO": "bar"},
        workdir="/workspace",
        timeout_s=900,
    )
    pod, primary = build_pod_manifest(
        "sbx_k8s1",
        spec,
        namespace="grad-sandboxes",
        runtime_class_name="kata-fc",
    )
    assert primary == "sandbox"
    assert pod["metadata"]["namespace"] == "grad-sandboxes"
    assert pod["metadata"]["labels"]["grad.sandbox/deny-egress"] == "true"
    assert pod["spec"]["runtimeClassName"] == "kata-fc"
    assert pod["spec"]["automountServiceAccountToken"] is False
    assert pod["spec"]["enableServiceLinks"] is False
    assert pod["spec"]["activeDeadlineSeconds"] == 900
    c = pod["spec"]["containers"][0]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert c["resources"]["limits"]["cpu"] == "4000m"
    assert c["resources"]["limits"]["memory"] == "4096Mi"
    assert c["securityContext"]["allowPrivilegeEscalation"] is False


def test_build_pod_manifest_compose_sidecars() -> None:
    compose = """
services:
  postgres:
    image: postgres:17-alpine
    environment:
      POSTGRES_PASSWORD: dev
  redis:
    image: redis:7-alpine
  app:
    image: python:3.13-slim
    working_dir: /app
"""
    spec = SandboxSpec(compose_yaml=compose, primary_service="app", cpu=6.0, memory_mb=3072)
    pod, primary = build_pod_manifest("sbx_sidecar", spec, namespace="default", runtime_class_name="gvisor")
    assert primary == "svc-app"
    assert pod["spec"]["runtimeClassName"] == "gvisor"
    names = [c["name"] for c in pod["spec"]["containers"]]
    assert names == ["svc-postgres", "svc-redis", "svc-app"]


def test_build_network_policy_default_deny_and_allowlist() -> None:
    np_none = build_network_policy_manifest(
        "sbx_1",
        SandboxSpec(image="alpine:3", network="none"),
        namespace="sandboxes",
    )
    assert np_none["spec"]["policyTypes"] == ["Ingress", "Egress"]
    assert np_none["spec"]["egress"] == []
    assert np_none["spec"]["ingress"] == []

    np_allow = build_network_policy_manifest(
        "sbx_2",
        SandboxSpec(image="alpine:3", network="allowlist", egress_allowlist=["10.20.0.0/16"]),
        namespace="sandboxes",
        proxy_port=8791,
    )
    assert len(np_allow["spec"]["egress"]) == 3  # DNS + CIDR + proxy port


async def test_kubernetes_driver_full_lifecycle() -> None:
    fake = FakeK8sClient(phase="Running")
    driver = KubernetesSandboxDriver(
        client=fake,
        namespace="grad-sbx",
        runtime_class_name="kata-fc",
        create_network_policy=True,
        poll_interval_s=0.01,
    )
    assert await driver.is_available() is True

    handle = await driver.create("sbx_k1", SandboxSpec(image="python:3.13-slim", network="none"))
    assert len(fake.pods) == 1
    assert len(fake.netpols) == 1
    assert handle.metadata["runtime_class_name"] == "kata-fc"

    ex = await driver.exec(handle, ExecRequest(command=["python3", "-c", "print(1)"], env={"X": "1"}))
    assert ex.exit_code == 0
    assert ex.stdout == "k8s-stdout\n"

    await driver.write_file(handle, "/workspace/f.txt", b"k8s-bytes")
    assert await driver.read_file(handle, "/workspace/f.txt") == b"k8s-bytes"

    with pytest.raises(FileNotFoundSandboxError):
        await driver.read_file(handle, "/workspace/nope")

    await driver.upload_archive(handle, "/workspace", make_tar_gz({"x.txt": b"ok"}))
    dl = await driver.download_archive(handle, "/workspace")
    assert len(dl) > 0

    with pytest.raises(SandboxError) as snap_err:
        await driver.snapshot(handle, "snap_k1")
    assert snap_err.value.status_code == 422

    await driver.destroy(handle)
    assert len(fake.deleted_pods) == 1
    assert len(fake.deleted_netpols) == 1


async def test_kubernetes_driver_cleans_up_on_failed_pod() -> None:
    fake = FakeK8sClient(phase="Failed")
    driver = KubernetesSandboxDriver(client=fake, namespace="grad-sbx", poll_interval_s=0.01)
    with pytest.raises(SandboxError) as exc_info:
        await driver.create("sbx_fail", SandboxSpec(image="bad:image"))
    assert exc_info.value.code == "k8s_pod_failed"
    assert len(fake.deleted_pods) == 1
    assert len(fake.deleted_netpols) == 1
