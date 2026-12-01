"""Unit tests for KubernetesSandboxDriver (Kata/gVisor RuntimeClass, sidecar Compose Pods, NetworkPolicy)."""

from __future__ import annotations

from typing import Any

import pytest

from grad_sandboxd.drivers.docker import CommandResult
from grad_sandboxd.drivers.kubernetes import (
    KubectlKubernetesClient,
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
    assert c["resources"]["limits"]["ephemeral-storage"] == "20480Mi"
    assert c["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    assert c["command"] == [
        "sh",
        "-c",
        'mkdir -p "$1" && trap "exit 0" TERM INT; while :; do sleep 3600 & wait $!; done',
        "--",
        "/workspace",
    ]
    assert "args" not in c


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
    spec = SandboxSpec(
        compose_yaml=compose,
        primary_service="app",
        cpu=6.0,
        memory_mb=3072,
        disk_mb=3072,
        workdir='/workspace"; id; echo "',
    )
    pod, primary = build_pod_manifest("sbx_sidecar", spec, namespace="default", runtime_class_name="gvisor")
    assert primary == "svc-app"
    assert pod["spec"]["runtimeClassName"] == "gvisor"
    names = [c["name"] for c in pod["spec"]["containers"]]
    assert names == ["svc-postgres", "svc-redis", "svc-app"]
    for c in pod["spec"]["containers"]:
        assert c["securityContext"] == {
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
            "seccompProfile": {"type": "RuntimeDefault"},
        }
        assert c["resources"]["limits"]["ephemeral-storage"] == "1024Mi"
    app_container = pod["spec"]["containers"][2]
    assert app_container["command"] == [
        "sh",
        "-c",
        'mkdir -p "$1" && trap "exit 0" TERM INT; while :; do sleep 3600 & wait $!; done',
        "--",
        '/workspace"; id; echo "',
    ]
    assert "args" not in app_container

    # Min ephemeral-storage floor of 256Mi when disk_mb / num_services < 256
    small_spec = SandboxSpec(compose_yaml=compose, primary_service="app", disk_mb=512)
    small_pod, _ = build_pod_manifest("sbx_small", small_spec, namespace="default")
    for c in small_pod["spec"]["containers"]:
        assert c["resources"]["limits"]["ephemeral-storage"] == "256Mi"


def test_build_pod_manifest_workdir_shell_injection_safe() -> None:
    evil_workdir = '/workspace"; touch /tmp/pwned; #'
    pod, _ = build_pod_manifest(
        "sbx_inject",
        SandboxSpec(image="alpine:3", workdir=evil_workdir),
        namespace="default",
    )
    c = pod["spec"]["containers"][0]
    assert c["command"][:2] == ["sh", "-c"]
    assert evil_workdir not in c["command"][2]
    assert c["command"][3:] == ["--", evil_workdir]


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

    np_canonical_allow = build_network_policy_manifest(
        "sbx_3",
        SandboxSpec(image="alpine:3", network="egress_allowlist", egress_allowlist=["10.20.0.0/16"]),
        namespace="sandboxes",
    )
    assert len(np_canonical_allow["spec"]["egress"]) == 2  # DNS + CIDR

    np_full = build_network_policy_manifest(
        "sbx_4",
        SandboxSpec(image="alpine:3", network="full"),
        namespace="sandboxes",
    )
    assert len(np_full["spec"]["egress"]) == 1
    ip_block = np_full["spec"]["egress"][0]["to"][0]["ipBlock"]
    assert ip_block["cidr"] == "0.0.0.0/0"
    assert set(ip_block["except"]) == {
        "169.254.0.0/16",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
    }

    np_bridge = build_network_policy_manifest(
        "sbx_5",
        SandboxSpec(image="alpine:3", network="bridge"),
        namespace="sandboxes",
    )
    assert np_bridge["spec"]["egress"] == np_full["spec"]["egress"]


def test_build_pod_manifest_float_timeout_rounds_to_int_deadline() -> None:
    pod, _ = build_pod_manifest(
        "sbx_flt",
        SandboxSpec(image="alpine:3", timeout_s=900.4),
        namespace="default",
    )
    assert pod["spec"]["activeDeadlineSeconds"] == 901
    assert isinstance(pod["spec"]["activeDeadlineSeconds"], int)


async def test_kubectl_client_probe_skips_without_kubeconfig_and_uses_short_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default runner skips immediately when KUBECONFIG points to missing file
    monkeypatch.setenv("KUBECONFIG", "/nonexistent/kubeconfig-does-not-exist")
    default_client = KubectlKubernetesClient()
    assert await default_client.is_available() is False

    # Custom runner receives 1.5s probe timeout
    seen_timeouts: list[float | None] = []

    async def fake_runner(
        cmd: list[str],
        stdin_bytes: bytes | None,
        timeout_s: float | None,
        cwd: str | None,
    ) -> CommandResult:
        seen_timeouts.append(timeout_s)
        return CommandResult(0, b"Kubernetes control plane is running\n", b"")

    client = KubectlKubernetesClient(runner=fake_runner)
    assert await client.is_available() is True
    assert seen_timeouts == [1.5]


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
