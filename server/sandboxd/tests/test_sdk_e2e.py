"""Cross-package live E2E integration tests: Python SDK <-> real grad-sandboxd <-> Docker."""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PY_SDK_DIR = _REPO_ROOT / "sdks" / "python"
if _PY_SDK_DIR.is_dir() and str(_PY_SDK_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_SDK_DIR))

from grad.harbor import HarborEnvironment, init_harbor_task  # noqa: E402
from grad.records import Task, Trajectory  # noqa: E402
from grad.sandbox_env import SandboxEnvironment  # noqa: E402
from grad.sandboxes import RemoteSandboxProvider, SandboxSpec  # noqa: E402


def _docker_available() -> bool:
    try:
        proc = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


pytestmark = [
    pytest.mark.docker_live,
    pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available"),
]


@pytest.fixture(scope="module")
def live_sandboxd(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str]]:
    """Start a real `python -m grad_sandboxd` process bound to an ephemeral loopback port."""
    work_dir = tmp_path_factory.mktemp("sandboxd-live")
    port = _free_loopback_port()
    token = f"sbx_e2e_{secrets.token_hex(12)}"
    base_url = f"http://127.0.0.1:{port}"

    env = dict(os.environ)
    env["GRAD_SANDBOX_LISTEN"] = f"127.0.0.1:{port}"
    env["GRAD_SANDBOX_DRIVERS"] = "docker"
    env["GRAD_SANDBOX_TOKEN"] = token
    env["GRAD_SANDBOX_DOCKER_WORKDIR"] = str(work_dir)
    # Remove explicit host/port if present in parent env so GRAD_SANDBOX_LISTEN controls binding
    env.pop("GRAD_SANDBOX_HOST", None)
    env.pop("GRAD_SANDBOX_PORT", None)

    sandboxd_root = _REPO_ROOT / "server" / "sandboxd"
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{sandboxd_root}{os.pathsep}{existing_py}" if existing_py else str(sandboxd_root)
    )

    proc = subprocess.Popen(
        [sys.executable, "-m", "grad_sandboxd"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    deadline = time.monotonic() + 20.0
    ready = False
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(
                f"grad-sandboxd exited early (rc={proc.returncode}): "
                f"stdout={out.decode(errors='replace')} stderr={err.decode(errors='replace')}"
            )
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200 and resp.json().get("ok") is True:
                ready = True
                break
        except Exception as exc:
            last_err = exc
        time.sleep(0.1)

    if not ready:
        proc.terminate()
        out, err = proc.communicate(timeout=5)
        raise RuntimeError(
            f"Timed out waiting for grad-sandboxd at {base_url} (last_err={last_err}): "
            f"stdout={out.decode(errors='replace')} stderr={err.decode(errors='replace')}"
        )

    try:
        yield base_url, token
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_health_responds_fast_under_500ms(live_sandboxd: tuple[str, str]) -> None:
    base_url, token = live_sandboxd
    with RemoteSandboxProvider(base_url, token=token, heartbeat_interval_s=0.0) as provider:
        t0 = time.monotonic()
        health = provider.health()
        elapsed_s = time.monotonic() - t0
        assert elapsed_s < 0.5, f"GET /health took {elapsed_s:.3f}s (expected < 0.5s)"
        assert health["ok"] is True
        assert health["drivers"] == ["docker"]

        caps = provider.capabilities()
        assert caps["drivers"] == ["docker"]
        assert caps["default_driver"] == "docker"
        assert caps["snapshots"] is True


def test_harbor_single_container_oracle_e2e(
    live_sandboxd: tuple[str, str], tmp_path: Path
) -> None:
    base_url, token = live_sandboxd
    task_dir = init_harbor_task(tmp_path, "e2e-single-oracle", compose=False)

    with RemoteSandboxProvider(
        base_url, token=token, timeout_s=180.0, heartbeat_interval_s=0.0
    ) as provider:
        env = HarborEnvironment.from_source(task_dir, provider=provider)
        results = env.verify_oracle()
        assert len(results) == 1
        res = results[0]
        assert res.error is None, f"Oracle failed with error: {res.error}"
        assert res.passed is True, (
            f"Oracle did not pass: solve_rc={res.solve_exit_code} "
            f"ver_rc={res.verifier_exit_code} solve={res.solve_output!r} ver={res.verifier_output!r}"
        )
        assert res.reward == pytest.approx(1.0)


def test_harbor_compose_multi_container_oracle_e2e(
    live_sandboxd: tuple[str, str], tmp_path: Path
) -> None:
    base_url, token = live_sandboxd
    task_dir = init_harbor_task(tmp_path, "e2e-compose-oracle", compose=True)

    with RemoteSandboxProvider(
        base_url, token=token, timeout_s=180.0, heartbeat_interval_s=0.0
    ) as provider:
        env = HarborEnvironment.from_source(task_dir, provider=provider)
        results = env.verify_oracle()
        assert len(results) == 1
        res = results[0]
        assert res.error is None, f"Compose oracle failed with error: {res.error}"
        assert res.passed is True, (
            f"Compose oracle did not pass: solve_rc={res.solve_exit_code} "
            f"ver_rc={res.verifier_exit_code} solve={res.solve_output!r} ver={res.verifier_output!r}"
        )
        assert res.reward == pytest.approx(1.0)


def test_sandbox_env_file_exec_and_snapshot_roundtrip_e2e(
    live_sandboxd: tuple[str, str],
) -> None:
    base_url, token = live_sandboxd
    snap_id: str | None = None

    with RemoteSandboxProvider(
        base_url, token=token, timeout_s=120.0, heartbeat_interval_s=0.0
    ) as provider:
        env = SandboxEnvironment(
            image="python:3.12-slim",
            provider=provider,
            setup_files={"/workspace/seed.txt": "hello-from-setup"},
            verify_cmd=(
                'python3 -c "assert open(\'/workspace/result.txt\').read().strip() '
                '== \'hello-from-setup:solved\'"'
            ),
        )
        task = Task(prompt="Verify remote sandbox roundtrip", id="e2e-roundtrip")
        sb = env.setup(task, "rollout_e2e_rt")
        try:
            assert sb.read_text("/workspace/seed.txt") == "hello-from-setup"

            # Binary and UTF-8 write/read + exec
            binary_payload = b"\x00\x01grad-e2e-binary\xff"
            sb.write_file("/workspace/nested/data.bin", binary_payload)
            assert sb.read_file("/workspace/nested/data.bin") == binary_payload

            exec_res = sb.exec(
                "python3 -c \"s = open('/workspace/seed.txt').read().strip(); "
                "open('/workspace/result.txt', 'w').write(s + ':solved\\n'); print('ok')\""
            )
            assert exec_res.ok, exec_res.output
            assert exec_res.stdout.strip() == "ok"

            scores = env.evaluate(sb, Trajectory(messages=[], task_id=task.id))
            assert scores["reward"] == pytest.approx(1.0)

            snap_id = sb.snapshot("e2e-checkpoint")
            assert snap_id.startswith("snap_")
        finally:
            env.teardown(sb)

        # Restore into a fresh sandbox from the snapshot and verify state persisted
        assert snap_id is not None
        try:
            with provider.create(SandboxSpec(snapshot_id=snap_id, network="none")) as restored:
                assert restored.read_text("/workspace/result.txt").strip() == "hello-from-setup:solved"
                assert restored.read_file("/workspace/nested/data.bin") == binary_payload
        finally:
            sanitized = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in snap_id
            ).lower()
            subprocess.run(
                ["docker", "rmi", "-f", f"grad-sbx-snap-{sanitized}:latest"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
