"""Checks for tests/helm/smoke.sh against an installed grad chart (stdlib only).

1. The API is ready behind its Service and the migrations Job ran once.
2. A reference-backend `train` worker claims and completes a run, the `import`
   worker never claims it, and force-deleting both API pods mid-run (one at a
   time) neither fails the run nor costs it an attempt.
3. The installed policy selects CoreDNS for worker DNS. The import worker
   resolves both fixture names, reaches S3 and cannot connect to Postgres.
4. Worker auth (workers.auth=kubernetes): each pool's projected service-account
   token claims only its pool's kinds; tokens for another audience or an
   unmapped service account are refused.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def kubectl(*args: str, ns: str, timeout: float | None = None) -> str:
    return subprocess.run(["kubectl", "-n", ns, *args], check=True, capture_output=True, text=True, timeout=timeout).stdout


class Api:
    """HTTP over `kubectl port-forward svc/...`, reconnecting when its pod dies."""

    def __init__(self, ns: str, service: str, key: str) -> None:
        self.ns, self.service, self.key = ns, service, key
        self.proc: subprocess.Popen[bytes] | None = None
        self.port = 0

    def _forward(self) -> None:
        self.close()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.proc = subprocess.Popen(
            ["kubectl", "-n", self.ns, "port-forward", f"svc/{self.service}", f"{self.port}:8787"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.5)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait()
            self.proc = None

    def status(self, path: str, body: object, token: str) -> tuple[int, object]:
        """POST with another bearer token: (HTTP status, problem code or job)."""
        if self.proc is None or self.proc.poll() is not None:
            self._forward()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method="POST", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read()).get("job")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}").get("code")

    def call(self, method: str, path: str, body: object | None = None, *, timeout: float = 120) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            if self.proc is None or self.proc.poll() is not None:
                self._forward()
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}{path}",
                method=method,
                data=None if body is None else json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return json.loads(resp.read() or b"{}")
            except urllib.error.HTTPError as exc:
                if exc.code < 500:
                    raise SystemExit(f"{method} {path}: HTTP {exc.code} {exc.read().decode()[:500]}")
                err: Exception = exc
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                err = exc
            if time.monotonic() > deadline:
                raise SystemExit(f"{method} {path}: {err}")
            self._forward()


def check(cond: bool, what: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL: {what}")
    print(f"ok: {what}")


# Claims from inside a worker pod with its projected token, the way grad_trainer does.
CLAIM_PROBE = """import json, os, sys, urllib.error, urllib.request
token = open(os.environ["GRAD_WORKER_TOKEN_FILE"]).read().strip()
req = urllib.request.Request(os.environ["GRAD_SERVER_URL"] + "/v1/trainer-jobs/claim", method="POST",
    data=json.dumps({"worker_id": "smoke-probe", "kinds": [sys.argv[1]]}).encode(),
    headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=10) as r: print(r.status, json.loads(r.read())["job"])
except urllib.error.HTTPError as e: print(e.code, json.loads(e.read()).get("code"))
"""


def worker_auth_checks(api: Api, ns: str, release: str, full: str) -> None:
    """Before any job is queued, so a probe that may claim gets nothing."""
    probe = lambda pool, kind: kubectl(  # noqa: E731
        "exec", f"deploy/{full}-worker-{pool}", "--", "python", "-c", CLAIM_PROBE, kind, ns=ns).strip()
    check(probe("train", "train") == "200 None", "the train pool's service-account token claims train jobs")
    check(probe("train", "import") == "403 job_kind_forbidden", "...but not import jobs")
    check(probe("import", "import") == "200 None", "the import pool's service-account token claims import jobs")
    check(probe("import", "train") == "403 job_kind_forbidden", "...but not train jobs")

    claim = {"worker_id": "smoke-probe", "kinds": ["train"]}
    token = lambda *args: kubectl("create", "token", *args, ns=ns).strip()  # noqa: E731
    check(api.status("/v1/trainer-jobs/claim", claim, token(f"{release}-train-worker", "--audience", "grad"))[0] == 200,
          "a fresh grad-audience token of the train account is accepted")
    check(api.status("/v1/trainer-jobs/claim", claim, token(f"{release}-train-worker")) == (401, "unauthorized"),
          "a token for the API server's audience is refused")
    check(api.status("/v1/trainer-jobs/claim", claim, token("default", "--audience", "grad")) == (401, "unauthorized"),
          "an unmapped service account is refused")


def check_worker_dns(policy: dict) -> None:
    resolver = {
        "namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": "kube-system"}},
        "podSelector": {"matchLabels": {"k8s-app": "kube-dns"}},
    }
    protocols = set()
    for rule in policy["spec"]["egress"]:
        if not rule.get("ports"):
            raise SystemExit("FAIL: unexpected all-port worker egress in the kind fixture")
        for port in rule["ports"]:
            start = port.get("port")
            # A named port can resolve to 53 on a destination pod. Keep this fixture numeric.
            if not isinstance(start, int):
                raise SystemExit("FAIL: expected explicit numeric worker ports in the kind fixture")
            end = port.get("endPort", start)
            if start <= 53 <= end:
                if rule.get("to") != [resolver] or start != end:
                    raise SystemExit("FAIL: expected worker DNS only to CoreDNS on port 53")
                protocols.add(port.get("protocol", "TCP"))
    check(protocols == {"TCP", "UDP"}, "installed worker policy selects CoreDNS for TCP and UDP port 53")


# A refused connection could mean Postgres is down. Only a connect timeout
# counts as the expected drop in this kind cluster.
EGRESS_PROBE = """import socket, sys
try:
    socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=3).close()
except socket.gaierror:
    print("DNS lookup failed")
except socket.timeout:
    print("timeout")
except OSError as exc:
    print(type(exc).__name__, exc.errno)
else:
    print("open")
"""


def check_worker_egress(ns: str, full: str) -> None:
    for host, port, expected in (("seaweedfs", "8333", "open"), ("postgres", "5432", "timeout")):
        try:
            result = kubectl("exec", f"deploy/{full}-worker-import", "-c", "grad-trainer", "--",
                             "python", "-c", EGRESS_PROBE, host, port, ns=ns, timeout=20).strip()
        except subprocess.TimeoutExpired:
            raise SystemExit(f"FAIL: worker probe to {host}:{port} exceeded 20s including DNS and kubectl exec") from None
        check(result == expected, f"worker to {host}:{port} expected {expected}, got {result}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--namespace", required=True)
    p.add_argument("--release", required=True)
    p.add_argument("--admin-key", required=True)
    a = p.parse_args()
    ns, full = a.namespace, f"{a.release}-grad"

    api = Api(ns, f"{full}-api", a.admin_key)
    try:
        check(api.call("GET", "/health/ready").get("status") == "ready", "API ready behind its Service")

        expected = len(list((ROOT / "server/api/migrations").glob("[0-9][0-9][0-9][0-9]_*.sql")))
        rows = kubectl("exec", "deploy/postgres", "--", "psql", "-U", "grad", "-d", "grad", "-tAc",
                       "SELECT count(*) FROM grad_schema_migrations", ns=ns).strip()
        check(rows == str(expected), f"migrations Job applied all {expected} migrations")
        env = json.loads(kubectl("get", "deploy", f"{full}-api", "-o",
                                 "jsonpath={.spec.template.spec.containers[0].env}", ns=ns))
        check({"name": "MIGRATE_ON_BOOT", "value": "false"} in env, "API replicas do not migrate at boot")

        policy = json.loads(kubectl("get", "networkpolicy", f"{full}-workers", "-o", "json", ns=ns))
        check_worker_dns(policy)
        worker_auth_checks(api, ns, a.release, full)

        records = [
            {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
            for i in range(200)
        ]
        api.call("POST", "/v1/datasets/kind-smoke/records", {"records": records})
        run = api.call("POST", "/v1/runs", {
            "dataset": "kind-smoke", "name": "kind-smoke",
            "recipe": {"kind": "sft", "model": "qwen/qwen3.5-0.8b", "batch_size": 1, "epochs": 3},
        })
        rid = run["id"]

        deadline = time.monotonic() + 180
        while (run := api.call("GET", f"/v1/runs/{rid}"))["status"] == "queued" or not run.get("current_step"):
            if time.monotonic() > deadline or run["status"] not in ("queued", "running"):
                raise SystemExit(f"FAIL: run did not start: {run['status']} {run.get('error')}")
            time.sleep(0.5)
        check(run["status"] == "running", f"train worker claimed {rid} (step {run['current_step']})")

        pods = kubectl("get", "pods", "-l", "app.kubernetes.io/component=api", "-o", "name", ns=ns).split()
        check(len(pods) == 2, "two API replicas")
        for pod in pods:
            kubectl("delete", pod, "--grace-period=0", "--force", "--wait=false", ns=ns)
            step = api.call("GET", f"/v1/runs/{rid}")["current_step"]
            print(f"  killed {pod} at step {step}")
            subprocess.run(["kubectl", "-n", ns, "rollout", "status", f"deploy/{full}-api", "--timeout=180s"],
                           check=True, stdout=subprocess.DEVNULL)

        deadline = time.monotonic() + 600
        while (run := api.call("GET", f"/v1/runs/{rid}"))["status"] in ("queued", "running"):
            if time.monotonic() > deadline:
                raise SystemExit("FAIL: run did not finish within 10 minutes")
            time.sleep(1)
        check(run["status"] == "completed", f"run completed after both API pods were killed ({run.get('error')})")
        check(run["attempt"] == 1, "on its first attempt (the lease survived)")
        check(bool(run["artifact_id"]), f"artifact {run['artifact_id']} exported to S3")

        train_logs = kubectl("logs", f"deploy/{full}-worker-train", ns=ns)
        import_logs = kubectl("logs", f"deploy/{full}-worker-import", "-c", "grad-trainer", ns=ns)
        check(rid in train_logs and "(train,trainer)" in train_logs, "the train worker (kinds: train, trainer) ran it")
        check(rid not in import_logs and "(import,dataset)" in import_logs, "the import worker (kinds: import, dataset) never claimed it")
        check("rejected the worker token" not in train_logs + import_logs, "no worker token was rejected")
        restarts = kubectl("get", "pods", "-l", "app.kubernetes.io/component=worker", "-o",
                           "jsonpath={.items[*].status.containerStatuses[*].restartCount}", ns=ns).split()
        check(set(restarts) == {"0"}, f"worker pods never restarted ({restarts})")

        check_worker_egress(ns, full)
    finally:
        api.close()


if __name__ == "__main__":
    sys.exit(main())
