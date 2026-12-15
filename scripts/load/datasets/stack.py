"""A grad stack for dataset scale runs: Postgres, S3, grad-server and N import workers.

Unlike grad-test-stack it can point at a real S3 bucket (``s3_bucket``; credentials
from the AWS default chain) and keeps every process's PID so the harness can sample RSS and IO
per role. Workers claim only ``import`` jobs (dataset jobs ride that kind), so a run created to
measure a training read stays queued for the harness to claim.

Postgres and SeaweedFS run as ``gradds-pg-<pid>`` / ``gradds-s3-<pid>`` containers and are
removed on ``close()``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# GRAD_REPO: the grad checkout to run (default: the one holding this script).
REPO = Path(os.environ.get("GRAD_REPO") or Path(__file__).resolve().parents[3])
TARGET = REPO / os.environ.get("CARGO_TARGET_DIR", "target")
TRAINER_DIR = REPO / "server" / "trainer"
PG_IMAGE = "postgres:17-alpine@sha256:f9cf3e1f0066f0eb0c48707d864f0ac5941e9ff454a072077d97a4d278d07d73"
S3_IMAGE = "chrislusf/seaweedfs:4.47@sha256:ce9e796f1fe6f06968f4c04bdaf8f678dad9c8acdfef3d244133d71bfa6bf882"
API_KEY = "grad_ds_scale_admin_key"
TRAINER_KEY = "grad_ds_scale_trainer_key"
# The test models grad-test-stack registers: run planning and run creation need a known base.
TINY_MODELS = [{
    "id": "test/tiny-qwen3", "hf_repo": None, "family": "llm", "adapters": ["lora", "prefix_kv"], "default_for": [],
    "price_per_million_tokens_usd": 1, "max_context_tokens": 2048, "chars_per_token": 1.5,
    "template_revision": "qwen3@3", "calibrated_lrs": {"sft": 1e-3},
}]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _docker(*args: str, check: bool = True) -> str:
    out = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=300)
    if check and out.returncode:
        raise RuntimeError(f"docker {' '.join(args[:2])} failed: {out.stderr.strip()[-500:]}")
    return out.stdout.strip()


def _wait(url: str, deadline_s: float, proc: subprocess.Popen[bytes] | None = None) -> None:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"process exited with {proc.returncode} before {url} was ready")
        try:
            with urllib.request.urlopen(url, timeout=2) as res:
                if res.status < 500:
                    return
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(0.3)
    raise RuntimeError(f"{url} not ready after {deadline_s}s")


class Stack:
    def __init__(self, *, workers: int = 2, s3_bucket: str | None = None, s3_region: str | None = None,
                 s3_memory: str = "4g", workspace: str = "ws_dsscale", python: str | None = None,
                 log_dir: Path | None = None, server_env: dict[str, str] | None = None,
                 worker_env: dict[str, str] | None = None, data_dir: Path | None = None,
                 worker_limits: dict[str, str] | None = None) -> None:
        self.tag = f"{os.getpid()}"
        self.log_dir = log_dir or Path(tempfile.mkdtemp(prefix="gradds-logs-"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if data_dir:
            data_dir.mkdir(parents=True, exist_ok=True)
        self.scratch = Path(tempfile.mkdtemp(prefix="gradds-", dir=str(data_dir) if data_dir else None))
        self.procs: dict[str, list[subprocess.Popen[bytes]]] = {"api": [], "worker": []}
        self.containers: dict[str, str] = {}
        self.python = python or os.environ.get("GRAD_TRAINER_PYTHON") or "python3"
        self.workspace = workspace
        # {"cpus": "2", "memory": "2g", "image": ...}: each worker in its own container with
        # these limits (host network; python:<venv version>-slim with this checkout and the
        # venv's site-packages mounted at the same paths),
        # so code that sizes itself from its cgroup sees what a Kubernetes pod would.
        self.worker_limits = worker_limits
        self.worker_containers: list[str] = []
        try:
            self._start(workers, s3_bucket, s3_region, s3_memory, server_env or {}, worker_env or {}, data_dir)
        except BaseException:
            self.close()
            raise

    # -- startup -------------------------------------------------------------------------------
    def _start(self, workers: int, s3_bucket: str | None, s3_region: str | None, s3_memory: str,
               server_env: dict[str, str], worker_env: dict[str, str], data_dir: Path | None) -> None:
        password = secrets.token_hex(12)
        pg = f"gradds-pg-{self.tag}"
        _docker("rm", "-f", pg, check=False)
        _docker("run", "-d", "--rm", "--name", pg, "-e", f"POSTGRES_PASSWORD={password}", "-p", "127.0.0.1::5432",
                "--shm-size", "1g", PG_IMAGE, "-c", "max_connections=300")
        self.containers["pg"] = pg
        pg_port = _docker("port", pg, "5432/tcp").splitlines()[0].rsplit(":", 1)[1]
        self.database_url = f"postgres://postgres:{password}@127.0.0.1:{pg_port}/postgres"
        for _ in range(120):
            if subprocess.run(["docker", "exec", pg, "pg_isready", "-U", "postgres"], capture_output=True).returncode == 0:
                break
            time.sleep(0.5)
        time.sleep(1.0)

        env: dict[str, str] = dict(os.environ)
        if s3_bucket:
            self.s3 = {"bucket": s3_bucket, "endpoint": None, "region": s3_region or "us-east-1", "local": False}
            env.update({"S3_BUCKET": s3_bucket, "S3_REGION": self.s3["region"]})
            env.pop("S3_ENDPOINT", None)
        else:
            s3 = f"gradds-s3-{self.tag}"
            key, secret = f"gradds{secrets.token_hex(4)}", secrets.token_hex(16)
            config = self.scratch / "s3.json"
            config.write_text(json.dumps({"identities": [{"name": "grad", "credentials": [{"accessKey": key, "secretKey": secret}],
                                                          "actions": ["Admin", "Read", "Write", "List", "Tagging"]}]}))
            config.chmod(0o644)
            volume = []
            if data_dir:
                s3_data = data_dir / f"s3-{self.tag}"
                s3_data.mkdir(parents=True, exist_ok=True)
                volume = ["-v", f"{s3_data}:/data"]
            _docker("rm", "-f", s3, check=False)
            _docker("run", "-d", "--rm", "--name", s3, "--memory", s3_memory, "-p", "127.0.0.1::8333",
                    "-v", f"{config}:/etc/seaweedfs/s3.json:ro", *volume, S3_IMAGE, "mini", "-dir=/data",
                    "-s3.config=/etc/seaweedfs/s3.json", "-bucket=grad-scale", "-webdav=false", "-admin.ui=false",
                    "-s3.port.iceberg=0", "-s3.port.lance=0", "-master.telemetry=false")
            self.containers["s3"] = s3
            port = _docker("port", s3, "8333/tcp").splitlines()[0].rsplit(":", 1)[1]
            endpoint = f"http://127.0.0.1:{port}"
            self.s3 = {"bucket": "grad-scale", "endpoint": endpoint, "region": "us-east-1", "local": True}
            env.update({"S3_BUCKET": "grad-scale", "S3_ENDPOINT": endpoint, "S3_REGION": "us-east-1",
                        "AWS_ACCESS_KEY_ID": key, "AWS_SECRET_ACCESS_KEY": secret})
            _wait(f"{endpoint}/healthz", 120)
            # The bucket exists once `weed mini` answers for it.
            for _ in range(120):
                try:
                    urllib.request.urlopen(f"{endpoint}/grad-scale", timeout=2)
                except urllib.error.HTTPError as exc:
                    if exc.code in (403, 200):
                        break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.5)

        port = _free_port()
        self.base_url = f"http://127.0.0.1:{port}"
        self.env = {
            **env,
            "HOST": "127.0.0.1", "PORT": str(port),
            "DATABASE_URL": self.database_url,
            "AUTH_MODE": "api_key",
            "ADMIN_API_KEY_HASH": hashlib.sha256(API_KEY.encode()).hexdigest(),
            "TRAINER_API_KEY": TRAINER_KEY,
            "GRAD_WORKER_AUTH": "static",
            "DEFAULT_WORKSPACE_ID": self.workspace,
            "GRAD_EXTRA_MODELS_JSON": json.dumps(TINY_MODELS),
            "GRAD_SECRETS_KEY": base64.b64encode(secrets.token_bytes(32)).decode(),
            "MAINTENANCE_INTERVAL_MS": "1000",
            "GRAD_DEV_MODELS": "1",
            **server_env,
        }
        api_log = open(self.log_dir / "grad-server.log", "ab")
        binary = os.environ.get("GRAD_TEST_NATIVE_SERVER", str(TARGET / "debug/grad-server"))
        api = subprocess.Popen([binary], cwd=REPO, env=self.env,
                               stdout=api_log, stderr=subprocess.STDOUT)
        self.procs["api"].append(api)
        _wait(f"{self.base_url}/health/ready", 120, api)

        for k in range(workers):
            self.add_worker(k, worker_env)

    def add_worker(self, k: int, worker_env: dict[str, str] | None = None) -> None:
        workdir = self.scratch / f"worker-{k}"
        workdir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"worker-{k}.log", "ab")
        env = {
            **{k2: v for k2, v in os.environ.items() if not k2.startswith(("AWS_", "S3_"))},
            "PYTHONPATH": str(TRAINER_DIR),
            "GRAD_SERVER_URL": self.base_url,
            "TRAINER_API_KEY": TRAINER_KEY,
            "GRAD_WORKER_ID": f"ds-scale-worker-{k}",
            "GRAD_WORKER_KINDS": "import",
            "GRAD_POLL_INTERVAL_S": "0.5",
            "GRAD_WORKDIR": str(workdir),
            "GRAD_TRAINER_BACKEND": "reference",
            "GRAD_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
            "TMPDIR": str(workdir),
            **(worker_env or {}),
        }
        if not self.worker_limits:
            self.procs["worker"].append(subprocess.Popen([self.python, "-m", "grad_trainer.worker"], cwd=TRAINER_DIR, env=env,
                                                         stdout=log, stderr=subprocess.STDOUT))
            return
        lim = self.worker_limits
        name = f"gradds-w{k}-{self.tag}"
        env_file = self.scratch / f"worker-{k}.env"
        env_file.write_text("".join(f"{key}={val}\n" for key, val in {**env, "HOME": str(workdir)}.items()
                                    if "\n" not in val and key not in ("PATH", "PYTHONPATH")))
        # The official python image of the venv's version, with the venv's site-packages and this
        # checkout mounted (same CPython ABI, so its wheels load).
        probe = subprocess.run([self.python, "-c", "import site, sys; print(site.getsitepackages()[0]); "
                                "print(f'{sys.version_info[0]}.{sys.version_info[1]}')"], capture_output=True, text=True, check=True)
        site_dir, version = probe.stdout.split()
        image = lim.get("image") or f"python:{version}-slim"
        env_file.write_text(env_file.read_text() + f"PYTHONPATH={TRAINER_DIR}:{site_dir}\n")
        mounts = {str(REPO), str(self.scratch), site_dir}
        _docker("rm", "-f", name, check=False)
        _docker("run", "-d", "--name", name, "--network", "host", "--restart", "on-failure",
                "--cpus", lim.get("cpus", "2"), "--memory", lim.get("memory", "2g"), "--memory-swap", lim.get("memory", "2g"),
                "--user", f"{os.getuid()}:{os.getgid()}", "--env-file", str(env_file), "-w", str(TRAINER_DIR),
                *[arg for m in sorted(mounts) for arg in ("-v", f"{m}:{m}")],
                image, "python", "-m", "grad_trainer.worker")
        self.worker_containers.append(name)
        log.close()

    def worker_report(self) -> list[dict[str, Any]]:
        """Per worker container: OOM kills (its cgroup's memory.events, child processes
        included), restarts, state and peak memory (memory.peak where the kernel has it)."""
        out = []
        for name in self.worker_containers:
            info = _docker("inspect", "-f", "{{.Id}} {{.RestartCount}} {{.State.Status}} {{.State.OOMKilled}} {{.State.ExitCode}}",
                           name, check=False).split()
            if len(info) < 5:
                out.append({"name": name, "error": "gone"})
                continue
            cid, restarts, status, oom_flag, code = info
            rec: dict[str, Any] = {"name": name, "restarts": int(restarts), "status": status, "oom_killed_flag": oom_flag == "true",
                                   "exit_code": int(code)}
            for base in (f"/sys/fs/cgroup/system.slice/docker-{cid}.scope", f"/sys/fs/cgroup/docker/{cid}"):
                events = Path(base, "memory.events")
                if events.exists():
                    fields = dict(line.split() for line in events.read_text().splitlines())
                    rec["oom_kills"] = int(fields.get("oom_kill", 0))
                    rec["oom_events"] = int(fields.get("oom", 0))
                    peak = Path(base, "memory.peak")
                    if peak.exists():
                        rec["memory_peak_mb"] = round(int(peak.read_text()) / 1048576, 1)
                    break
            out.append(rec)
        return out

    # -- introspection -------------------------------------------------------------------------
    def pids(self) -> dict[str, list[int]]:
        """Root PIDs per role (the harness adds their descendants)."""
        out = {role: [p.pid for p in procs if p.poll() is None] for role, procs in self.procs.items()}
        for role, name in self.containers.items():
            pid = _docker("inspect", "-f", "{{.State.Pid}}", name, check=False)
            if pid.isdigit() and int(pid) > 0:
                out[role] = [int(pid)]
        for name in self.worker_containers:
            pid = _docker("inspect", "-f", "{{.State.Pid}}", name, check=False)
            if pid.isdigit() and int(pid) > 0:
                out.setdefault("worker", []).append(int(pid))
        return out

    def psql(self, sql: str) -> list[list[str]]:
        """Rows of a query in the stack's Postgres (tab-separated psql output)."""
        out = subprocess.run(["docker", "exec", self.containers["pg"], "psql", "-U", "postgres", "-At", "-F", "\t", "-c", sql],
                             capture_output=True, text=True, timeout=600)
        if out.returncode:
            raise RuntimeError(out.stderr.strip()[-400:])
        return [line.split("\t") for line in out.stdout.splitlines() if line]

    def info(self) -> dict[str, Any]:
        return {"base_url": self.base_url, "api_key": API_KEY, "trainer_key": TRAINER_KEY, "workspace": self.workspace,
                "s3": {k: v for k, v in self.s3.items()}, "pids": self.pids(), "log_dir": str(self.log_dir)}

    # -- teardown ------------------------------------------------------------------------------
    def close(self) -> None:
        for procs in self.procs.values():
            for p in procs:
                if p.poll() is None:
                    p.terminate()
        for procs in self.procs.values():
            for p in procs:
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
        for k, name in enumerate(self.worker_containers):  # keep the containers' logs
            with open(self.log_dir / f"worker-{k}.log", "ab") as log:
                subprocess.run(["docker", "logs", name], stdout=log, stderr=subprocess.STDOUT, timeout=120, check=False)
        for name in [*self.worker_containers, *self.containers.values()]:
            _docker("rm", "-f", name, check=False)
        shutil.rmtree(self.scratch, ignore_errors=True)
