"""client.deploy(...): the same Cloud API and semantics as `grad deploy`."""

from __future__ import annotations

import json
import unittest
from typing import Any

import _fakes  # noqa: F401  (puts the SDK on sys.path)
import httpx

from grad import Deployment, DeployError, Grad, ModelVersion, Qualification

WS = "0193a1b2-0000-7000-8000-000000000001"
VERSION = "0198ae50-0000-7d4d-a8be-9f9b44b8c774"


def artifact(fmt: str = "decision_bundle") -> dict[str, Any]:
    return {
        "id": "ticket-triage@2026-12-03-1",
        "name": "ticket-triage",
        "version": "2026-12-03-1",
        "format": fmt,
        "base_model": "gradiated/linden-1",
        "manifest": {},
    }


def run(run_id: str, status: str, artifact_id: str | None) -> dict[str, Any]:
    return {"id": run_id, "name": "ticket-triage", "status": status, "artifact_id": artifact_id}


def version(outcome: str, production: bool = False) -> dict[str, Any]:
    return {
        "id": VERSION,
        "name": "2026-12-03-1",
        "model": "ticket-triage",
        "base_model_id": "gradiated/linden-1",
        "status": "available",
        "is_production": production,
        "created_at": "2026-12-03T10:01:00.000Z",
        "adapter": {"format": "decision_bundle"},
        "qualification": {"outcome": outcome, **({"detail": "head is not finite"} if outcome == "rejected" else {})},
    }


class FakeCloud:
    """Publish answers ``pending`` ``pending`` times, and promote 503 ``busy`` times, before they succeed."""

    def __init__(self, *, cloud: bool = True, pending: int = 0, busy: int = 0, outcome: str = "passed", promote: int = 200, fmt: str = "decision_bundle") -> None:
        self.cloud, self.pending, self.busy, self.outcome, self.promote, self.fmt = cloud, pending, busy, outcome, promote, fmt
        self.seen: list[httpx.Request] = []
        self.publishes = 0
        self.promotes = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        method, path = request.method, request.url.raw_path.decode()
        if path == "/v1/whoami":
            return httpx.Response(200, json={"workspace_id": WS, "auth_kind": "api_key", "deployment_mode": "cloud" if self.cloud else "self-hosted"})
        if path == "/api/v1/credentials/current":
            return httpx.Response(200, json={"workspace_id": WS, "workspace_name": "Acme", "organization_name": "Acme Inc", "organization_slug": "acme"})
        if path.replace("%40", "@") in ("/v1/artifacts/ticket-triage@latest", "/v1/artifacts/ticket-triage@2026-12-03-1"):
            return httpx.Response(200, json=artifact(self.fmt))
        if path == "/v1/runs/run_1":
            return httpx.Response(200, json=run("run_1", "completed", "ticket-triage@2026-12-03-1"))
        if path == "/v1/runs/run_2":
            return httpx.Response(200, json=run("run_2", "running", None))
        if path == "/v1/runs/ticket-triage":
            return httpx.Response(404, json={"code": "run_not_found", "title": "Not found", "detail": "Run not found."})
        if method == "POST" and path in (f"/api/v1/workspaces/{WS}/models/ticket-triage/versions", f"/api/v1/workspaces/{WS}/models/triage/versions"):
            n = self.publishes
            self.publishes += 1
            return httpx.Response(201 if n == 0 else 200, json=version("pending" if n < self.pending else self.outcome))
        if method == "PUT" and path.endswith("/production"):
            self.promotes += 1
            if self.promotes <= self.busy:
                return httpx.Response(503, json={"code": "qualification_unavailable", "title": "Unavailable", "detail": "No serving capacity could test the version."})
            if self.promote != 200:
                return httpx.Response(self.promote, json={"code": "qualification_failed", "title": "Rejected", "detail": "runtime refused it"})
            return httpx.Response(200, json={"id": "t", "name": "ticket-triage", "production_version_id": VERSION})
        return httpx.Response(404, json={"code": "not_found", "title": "Not found", "detail": "no route"})

    def bodies(self, method: str) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.seen if r.method == method and r.url.path.startswith("/api/v1/workspaces")]


def client(fake: FakeCloud) -> Grad:
    grad = Grad(api_key="grad_test", base_url="https://api.test", _http_transport=httpx.MockTransport(fake), _env={}, max_retries=0)
    grad._transport.clock.sleep = lambda s: None  # type: ignore[method-assign]
    return grad


class DeployTests(unittest.TestCase):
    def test_publishes_promotes_and_returns_the_deployment(self) -> None:
        fake = FakeCloud()
        dep = client(fake).deploy("ticket-triage@latest")
        self.assertIsInstance(dep, Deployment)
        self.assertEqual((dep.model, dep.version, dep.status, dep.created), ("ticket-triage", "2026-12-03-1", "serving", True))
        self.assertEqual((dep.artifact, dep.kind, dep.served_as, dep.ref, dep.id), ("ticket-triage@2026-12-03-1", "decision", "acme/ticket-triage", "ticket-triage@2026-12-03-1", VERSION))
        self.assertEqual(dep.info.task, dep.model)
        self.assertTrue(dep.info.is_production)
        self.assertEqual(dep.info.qualification, Qualification("passed"))
        self.assertEqual(fake.bodies("POST"), [{"artifact": "ticket-triage@2026-12-03-1"}])
        self.assertEqual(fake.bodies("PUT"), [{"version_id": VERSION}])

    def test_model_version_and_no_promote(self) -> None:
        fake = FakeCloud(fmt="router_bundle")
        dep = client(fake).deploy("ticket-triage@2026-12-03-1", model="triage", version="v1", promote=False)
        self.assertEqual(fake.bodies("POST"), [{"artifact": "ticket-triage@2026-12-03-1", "name": "v1"}])
        self.assertEqual(fake.bodies("PUT"), [])
        self.assertEqual((dep.model, dep.status, dep.kind), ("triage", "available", "router"))
        self.assertEqual(dep.served_as, "acme/triage/2026-12-03-1")
        self.assertFalse(dep.info.is_production)

    def test_runs_and_names_resolve_to_their_artifact(self) -> None:
        fake = FakeCloud()
        grad = client(fake)
        self.assertEqual(grad.deploy("run_1").artifact, "ticket-triage@2026-12-03-1")
        self.assertEqual(grad.deploy("ticket-triage").artifact, "ticket-triage@2026-12-03-1")
        self.assertEqual(grad.deploy(grad.runs.get("run_1")).artifact, "ticket-triage@2026-12-03-1")
        self.assertEqual(grad.deploy(grad.artifacts.get("ticket-triage@latest")).artifact, "ticket-triage@2026-12-03-1")
        with self.assertRaises(DeployError) as caught:
            grad.deploy("run_2")
        self.assertEqual(caught.exception.code, "run_has_no_artifact")
        with self.assertRaises(TypeError):
            grad.deploy(42)

    def test_without_wait_a_pending_version_is_reported(self) -> None:
        fake = FakeCloud(pending=5, busy=5)
        dep = client(fake).deploy("ticket-triage@latest", wait=False)
        self.assertEqual((dep.status, fake.publishes, fake.promotes), ("pending", 1, 1))
        self.assertEqual(dep.served_as, "acme/ticket-triage/2026-12-03-1")

    def test_wait_polls_until_serving_tested_it(self) -> None:
        fake = FakeCloud(pending=2, busy=1)
        dep = client(fake).deploy("ticket-triage@latest", poll_interval=0.01)
        self.assertEqual((dep.status, fake.publishes, fake.promotes), ("serving", 3, 2))
        self.assertTrue(dep.created is False)  # the last publish returned the existing version

    def test_wait_times_out(self) -> None:
        fake = FakeCloud(pending=100)
        with self.assertRaises(DeployError) as caught:
            client(fake).deploy("ticket-triage@latest", wait=True, timeout=0, poll_interval=0.01)
        self.assertEqual(caught.exception.code, "deploy_timeout")
        fake = FakeCloud(busy=100)
        with self.assertRaises(DeployError) as caught:
            client(fake).deploy("ticket-triage@latest", wait=True, timeout=0, poll_interval=0.01)
        self.assertEqual(caught.exception.code, "deploy_timeout")

    def test_rejections_raise(self) -> None:
        with self.assertRaises(DeployError) as caught:
            client(FakeCloud(outcome="rejected")).deploy("ticket-triage@latest")
        self.assertEqual((caught.exception.code, caught.exception.detail), ("deploy_rejected", "head is not finite"))
        self.assertIsInstance(caught.exception.version, ModelVersion)
        self.assertEqual(client(FakeCloud(fmt="peft_lora")).deploy("ticket-triage@latest").kind, "chat")
        with self.assertRaises(DeployError) as caught:
            client(FakeCloud(promote=409)).deploy("ticket-triage@latest")
        self.assertEqual(caught.exception.code, "deploy_rejected")
        self.assertIn("runtime refused it", str(caught.exception))

    def test_other_errors_propagate(self) -> None:
        from grad import PermissionDeniedError

        with self.assertRaises(PermissionDeniedError):
            client(FakeCloud(promote=403)).deploy("ticket-triage@latest")

    def test_self_hosted_servers_cannot_deploy(self) -> None:
        fake = FakeCloud(cloud=False)
        with self.assertRaises(DeployError) as caught:
            client(fake).deploy("ticket-triage@latest")
        self.assertEqual(caught.exception.code, "deploy_unavailable")
        self.assertEqual([r.url.path for r in fake.seen], ["/v1/whoami"])

    def test_model_version_from_api_tolerates_missing_fields(self) -> None:
        v = ModelVersion.from_api({"id": "v", "name": "n", "adapter": None, "qualification": {"outcome": "pending", "detail": 3}})
        self.assertEqual((v.adapter, v.qualification), ({}, Qualification("pending", None)))


if __name__ == "__main__":
    unittest.main()
