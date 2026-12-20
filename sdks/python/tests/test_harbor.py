"""Unit and optional real-Docker integration tests for Harbor adapter, SWE-bench importer, and ``grad envs`` CLI."""

from __future__ import annotations

import contextlib
import io
import json
import posixpath
import subprocess
import tempfile
import types
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import _fakes  # noqa: F401  (puts the SDK on sys.path)

from grad import (
    HarborEnvironment,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    Trajectory,
    init_harbor_task,
    load_harbor,
    swebench_to_harbor,
)
from grad.cli import main as cli_main
from grad.policies import TurnRequest, TurnResult
from grad.sandboxes import DockerProvider, ExecResult


def _docker_available() -> bool:
    """Whether a Docker daemon answers. It runs at import (a skipUnless): a slow or hung
    daemon (a busy CI runner) reads as unavailable instead of failing the whole module."""
    try:
        proc = subprocess.run(["docker", "info"], capture_output=True, timeout=15.0, check=False)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class _FakeHarborSandbox(Sandbox):
    provider_name = "fake"

    def __init__(self, sandbox_id: str, spec: SandboxSpec, *, exec_fn: Any = None) -> None:
        self.id = sandbox_id
        self.spec = spec
        self.files: dict[str, bytes] = {}
        self.uploaded_dirs: list[tuple[Path, str]] = []
        self.commands: list[str] = []
        self.closed = False
        self._exec_fn = exec_fn

    def _norm(self, path: str) -> str:
        return posixpath.normpath(path if path.startswith("/") else posixpath.join(self.spec.workdir, path))

    def exec(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 60.0,
        stdin: str | bytes | None = None,
    ) -> ExecResult:
        cmd_str = command if isinstance(command, str) else " ".join(command)
        self.commands.append(cmd_str)
        if self._exec_fn is not None:
            return self._exec_fn(self, cmd_str, env=env)
        return ExecResult(0, "", "", 0.01)

    def read_file(self, path: str) -> bytes:
        key = self._norm(path)
        if key not in self.files:
            raise SandboxError(f"Missing {key}", code="file_not_found")
        return self.files[key]

    def write_file(self, path: str, data: bytes | str) -> None:
        self.files[self._norm(path)] = data.encode("utf-8") if isinstance(data, str) else bytes(data)

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        base = Path(local_dir)
        self.uploaded_dirs.append((base, remote_dir))
        for p in sorted(base.rglob("*")):
            if p.is_file():
                rel = p.relative_to(base).as_posix()
                self.write_file(posixpath.join(remote_dir, rel), p.read_bytes())

    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        return None

    def expose_proxy(self, target_url: str, *, token: str | None = None) -> str:
        return target_url

    def close(self) -> None:
        self.closed = True


class _FakeHarborProvider(SandboxProvider):
    name = "fake"
    supports_compose = True

    def __init__(self, exec_fn: Any = None) -> None:
        self.exec_fn = exec_fn
        self.sandboxes: list[_FakeHarborSandbox] = []

    def create(self, spec: SandboxSpec, *, rollout_id: str | None = None, ttl_s: float | None = None) -> _FakeHarborSandbox:
        sb = _FakeHarborSandbox(f"fake_{len(self.sandboxes) + 1}", spec, exec_fn=self.exec_fn)
        self.sandboxes.append(sb)
        return sb


class HarborUnitTests(unittest.TestCase):
    def test_init_and_load_harbor_single_multi_and_compose(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            t1_dir = init_harbor_task(tmp_path / "suite", "fix-add")
            t2_dir = init_harbor_task(tmp_path / "suite", "fix-compose", compose=True)

            manifest = t2_dir / "task.toml"
            manifest.write_bytes(b"\xef\xbb\xbf" + manifest.read_bytes())
            # Directory discovery must work even with a stale sibling export,
            # both for a single task and for an editable suite.
            (t1_dir / "dataset.toml").write_text("stale export")
            (tmp_path / "suite" / "dataset.toml").write_text("stale export")
            single = load_harbor(t1_dir)
            self.assertEqual(len(single), 1)
            ht = single[0]
            self.assertEqual(ht.name, "fix-add")
            self.assertEqual(ht.spec.dockerfile, t1_dir / "environment" / "Dockerfile")
            self.assertFalse(ht.spec.is_compose)
            self.assertEqual(ht.solution_script, t1_dir / "solution" / "solve.sh")
            self.assertEqual(ht.tests_dir, t1_dir / "tests")
            task = ht.to_task()
            self.assertEqual(task.id, "fix-add")
            self.assertEqual(task.metadata["harbor_task"], "fix-add")
            self.assertIn("add(a, b)", task.prompt or "")

            multi = load_harbor(tmp_path / "suite")
            self.assertEqual([t.name for t in multi], ["fix-add", "fix-compose"])
            compose_task = multi[1]
            self.assertTrue(compose_task.spec.is_compose)
            self.assertEqual(compose_task.spec.compose_file, t2_dir / "environment" / "docker-compose.yaml")
            self.assertEqual(compose_task.spec.resolved_primary_service(), "main")

    def test_load_harbor_github_source_and_path_traversal_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            def fake_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
                dest = Path(cmd[-1])
                (dest / ".git").mkdir(parents=True, exist_ok=True)
                init_harbor_task(dest / "tasks", "bench-1")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            with mock.patch("grad.harbor.subprocess.run", side_effect=fake_git) as m_run:
                tasks = load_harbor("github:acme/bench@main:tasks", cache_dir=tmp_path / "cache")
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].name, "bench-1")
            clone_cmd = m_run.call_args[0][0]
            self.assertIn("https://github.com/acme/bench.git", clone_cmd)
            self.assertIn("--branch", clone_cmd)
            self.assertIn("main", clone_cmd)

            with self.assertRaises(SandboxError) as cm:
                load_harbor("github:acme/bench@main:../../etc", cache_dir=tmp_path / "cache")
            self.assertEqual(cm.exception.code, "unsafe_harbor_path")

    def test_harbor_env_strict_holdback_and_reward_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            task_dir = init_harbor_task(Path(td), "score-modes")

            # 1. Strict reward.json takes priority; metrics/metadata/counters never flattened or clamped
            def exec_json(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /tests/test.sh":
                    sb.write_file(
                        "/logs/verifier/reward.json",
                        json.dumps(
                            {
                                "reward": 0.75,
                                "scores": {"accuracy": 1.0, "style": 0.5, "bad_count": 4},
                                "metrics": {"tests_passed": 4, "tests_failed": 1, "tests_total": 5},
                                "metadata": {"duration_s": 1.0},
                                "tests_failed": 1,
                                "tests_passed": 4,
                            }
                        ),
                    )
                    sb.write_file("/logs/verifier/reward.txt", "0.0\n")
                    return ExecResult(1, "", "", 0.01)
                return ExecResult(0, "", "", 0.01)

            prov1 = _FakeHarborProvider(exec_fn=exec_json)
            env1 = HarborEnvironment.from_source(task_dir, provider=prov1)
            sb1 = env1.setup(env1.tasks[0], "ro_1")
            self.assertFalse(any(k.startswith("/tests") or k.startswith("/solution") for k in sb1.files))
            scores1 = env1.evaluate(sb1, Trajectory(task_id="score-modes"))
            self.assertTrue(any(k.startswith("/tests/") for k in sb1.files))
            self.assertEqual(scores1, {"accuracy": 1.0, "style": 0.5, "reward": 0.75})
            env1.teardown(sb1)
            self.assertTrue(sb1.closed)

            # 2. reward.txt fallback
            def exec_txt(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /tests/test.sh":
                    sb.write_file("/logs/verifier/reward.txt", "0.75\n")
                    return ExecResult(1, "", "", 0.01)
                return ExecResult(0, "", "", 0.01)

            prov2 = _FakeHarborProvider(exec_fn=exec_txt)
            env2 = HarborEnvironment.from_source(task_dir, provider=prov2)
            sb2 = env2.setup(env2.tasks[0], "ro_2")
            self.assertEqual(env2.evaluate(sb2, Trajectory(task_id="score-modes")), {"reward": 0.75})
            env2.teardown(sb2)

            # 3. exit code fallback
            def exec_exit(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /tests/test.sh":
                    return ExecResult(0, "ok", "", 0.01)
                return ExecResult(0, "", "", 0.01)

            prov3 = _FakeHarborProvider(exec_fn=exec_exit)
            env3 = HarborEnvironment.from_source(task_dir, provider=prov3)
            sb3 = env3.setup(env3.tasks[0], "ro_3")
            self.assertEqual(env3.evaluate(sb3, Trajectory(task_id="score-modes")), {"reward": 1.0})
            env3.teardown(sb3)

    def test_harbor_env_verify_oracle_and_harness_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            task_dir = init_harbor_task(Path(td), "oracle-demo")

            def exec_oracle(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /solution/solve.sh":
                    assert "/solution/solve.sh" in sb.files
                    sb.write_file("/workspace/solved", "yes")
                    return ExecResult(0, "solved", "", 0.01)
                if cmd == "bash /tests/test.sh":
                    val = "1" if "/workspace/solved" in sb.files else "0"
                    sb.write_file("/logs/verifier/reward.txt", val + "\n")
                    return ExecResult(0 if val == "1" else 1, "checked", "", 0.01)
                return ExecResult(0, "", "", 0.01)

            prov = _FakeHarborProvider(exec_fn=exec_oracle)
            env = HarborEnvironment.from_source(task_dir, provider=prov)
            results = env.verify_oracle()
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].passed)
            self.assertEqual(results[0].reward, 1.0)
            self.assertTrue(prov.sandboxes[0].closed)

            # Missing solve.sh handled cleanly
            (task_dir / "solution" / "solve.sh").unlink()
            env_nosol = HarborEnvironment.from_source(task_dir, provider=_FakeHarborProvider())
            res_nosol = env_nosol.verify_oracle()
            self.assertFalse(res_nosol[0].passed)
            self.assertIn("Missing oracle script", res_nosol[0].error or "")

            class _DummyPolicy:
                label = "dummy"

                def turn(self, request: TurnRequest) -> TurnResult:
                    return TurnResult(message={"role": "assistant", "content": "ok"}, text="ok")

            def exec_harness(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "my-cli":
                    sb.write_file("/workspace/solved", "yes")
                    return ExecResult(0, "cli done", "", 0.01)
                return exec_oracle(sb, cmd, **kwargs)

            prov_h = _FakeHarborProvider(exec_fn=exec_harness)
            env_h = HarborEnvironment.from_source(task_dir, provider=prov_h, harness_cmd="my-cli")
            groups = env_h.rollout_groups(_DummyPolicy(), group_size=1)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0][0].reward, 1.0)

    def test_swebench_to_harbor_conversion(self) -> None:
        records = [
            {
                "instance_id": "django__django-11099",
                "repo": "django/django",
                "base_commit": "abc123",
                "problem_statement": "UsernameValidator allows trailing newline.",
                "test_patch": "diff --git a/tests/t.py b/tests/t.py\n+assert True\n",
                "patch": "diff --git a/django/val.py b/django/val.py\n+fix\n",
                "FAIL_TO_PASS": json.dumps(["tests/auth_tests/test_validators.py::test_trailing_newline"]),
                "PASS_TO_PASS": ["tests/auth_tests/test_validators.py::test_valid"],
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            swe_dir = Path(td) / "swe"
            dirs = swebench_to_harbor(records, swe_dir)
            self.assertEqual(len(dirs), 1)
            loaded = load_harbor(swe_dir)
            self.assertEqual(len(loaded), 1)
            ht = loaded[0]
            self.assertEqual(ht.name, "django__django-11099")
            self.assertEqual(ht.spec.image, "swebench/sweb.eval.x86_64.django__django-11099")
            self.assertEqual(ht.spec.workdir, "/testbed")
            assert ht.solution_script is not None
            self.assertTrue(ht.solution_script.is_file())
            self.assertTrue((ht.tests_dir / "test.patch").is_file())
            spec_json = json.loads((ht.tests_dir / "eval_spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec_json["FAIL_TO_PASS"], ["tests/auth_tests/test_validators.py::test_trailing_newline"])
            self.assertEqual(spec_json["PASS_TO_PASS"], ["tests/auth_tests/test_validators.py::test_valid"])

    def test_cli_envs_init_verify_and_import_harbor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            # 1. envs init (JSON + human modes)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["envs", "init", "my-task", "--dir", str(tmp_path), "--json"])
            self.assertEqual(rc, 0)
            out_init = json.loads(buf.getvalue())
            self.assertTrue(out_init["ok"])
            task_dir = Path(out_init["path"])
            self.assertTrue((task_dir / "task.toml").is_file())

            buf_text = io.StringIO()
            with contextlib.redirect_stdout(buf_text):
                rc_t = cli_main(["envs", "init", "my-compose", "--dir", str(tmp_path), "--compose"])
            self.assertEqual(rc_t, 0)
            self.assertIn("Compose", buf_text.getvalue())

            # 2. envs verify (structure only)
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli_main(["envs", "verify", str(task_dir), "--json"])
            self.assertEqual(rc2, 0)
            out_ver = json.loads(buf2.getvalue())
            self.assertTrue(out_ver["ok"])
            self.assertEqual(out_ver["tasks"][0]["name"], "my-task")

            # 2b. envs verify --oracle with mocked provider
            def exec_ok(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /tests/test.sh":
                    sb.write_file("/logs/verifier/reward.txt", "1\n")
                return ExecResult(0, "ok", "", 0.01)

            buf2b = io.StringIO()
            with mock.patch("grad.cli_envs._select_provider", return_value=_FakeHarborProvider(exec_fn=exec_ok)):
                with contextlib.redirect_stdout(buf2b):
                    rc2b = cli_main(["envs", "verify", str(task_dir), "--oracle", "--json"])
            self.assertEqual(rc2b, 0)
            self.assertTrue(json.loads(buf2b.getvalue())["ok"])

            # 3. envs import-harbor (with --push mocked)
            pushed: list[tuple[str, list[dict[str, Any]]]] = []

            class _FakeDatasets:
                def push(self, name: str, records: list[dict[str, Any]]) -> Any:
                    pushed.append((name, records))
                    return types.SimpleNamespace(name=name, version=1)

            fake_client = types.SimpleNamespace(datasets=_FakeDatasets())
            buf3 = io.StringIO()
            with mock.patch("grad.client.Grad", return_value=fake_client):
                with contextlib.redirect_stdout(buf3):
                    rc3 = cli_main(["envs", "import-harbor", str(task_dir), "--dataset", "my-harbor-ds", "--push", "--json"])
            self.assertEqual(rc3, 0)
            out_imp = json.loads(buf3.getvalue())
            self.assertTrue(out_imp["ok"])
            self.assertEqual(out_imp["count"], 1)
            self.assertEqual(out_imp["pushed"], {"name": "my-harbor-ds", "version": 1, "count": 1})
            self.assertEqual(pushed[0][0], "my-harbor-ds")
            self.assertEqual(pushed[0][1][0]["metadata"]["harbor_task"], "my-task")

            # 4. Human-readable output & failing oracle + CLI error paths
            buf_v_human = io.StringIO()
            with contextlib.redirect_stdout(buf_v_human):
                self.assertEqual(cli_main(["envs", "verify", str(task_dir)]), 0)
            self.assertIn("Validated 1 Harbor task", buf_v_human.getvalue())

            def exec_fail(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /tests/test.sh":
                    sb.write_file("/logs/verifier/reward.txt", "0\n")
                    return ExecResult(1, "assertion failed\n", "", 0.01)
                return ExecResult(0, "", "", 0.01)

            buf_v_fail = io.StringIO()
            buf_v_err = io.StringIO()
            with mock.patch("grad.cli_envs._select_provider", return_value=_FakeHarborProvider(exec_fn=exec_fail)):
                with contextlib.redirect_stdout(buf_v_fail), contextlib.redirect_stderr(buf_v_err):
                    self.assertEqual(cli_main(["envs", "verify", str(task_dir), "--oracle"]), 1)
            self.assertIn("[FAIL]", buf_v_fail.getvalue())
            self.assertIn("assertion failed", buf_v_err.getvalue())

            buf_imp_human = io.StringIO()
            with contextlib.redirect_stdout(buf_imp_human):
                self.assertEqual(cli_main(["envs", "import-harbor", str(task_dir)]), 0)
            self.assertIn("HarborEnvironment.from_source", buf_imp_human.getvalue())

            # Unknown task / bad init slug -> exit 2
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli_main(["envs", "init", "../bad", "--dir", str(tmp_path)]), 2)
                self.assertEqual(cli_main(["envs", "verify", str(task_dir), "--task", "nope"]), 2)

    def test_harbor_edge_cases_and_validation(self) -> None:
        from grad.harbor import _parse_memory_mb

        self.assertEqual(_parse_memory_mb("2G"), 2048)
        self.assertEqual(_parse_memory_mb("512M"), 512)
        self.assertEqual(_parse_memory_mb("2048K"), 2)
        self.assertEqual(_parse_memory_mb(1024), 1024)
        self.assertEqual(_parse_memory_mb("weird", default=999), 999)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            with self.assertRaises(FileNotFoundError):
                load_harbor(tmp_path / "missing")
            empty = tmp_path / "empty"
            empty.mkdir()
            with self.assertRaises(SandboxError):
                load_harbor(empty)
            with self.assertRaises(SandboxError):
                load_harbor(empty, subdir="../escape")
            with self.assertRaises(SandboxError):
                load_harbor("github:not-valid-slug")
            with self.assertRaises(ValueError):
                HarborEnvironment([])
            with self.assertRaises(ValueError):
                swebench_to_harbor([{"instance_id": "bad/id", "problem_statement": "x"}], tmp_path / "s")
            with self.assertRaises(ValueError):
                swebench_to_harbor([{"instance_id": "ok-1", "problem_statement": ""}], tmp_path / "s")

            tdir = init_harbor_task(tmp_path, "edge-1")
            env = HarborEnvironment.from_source(tdir, provider=_FakeHarborProvider())
            with self.assertRaises(ValueError):
                env.run_rollout(object(), env.tasks[0])
            with self.assertRaises(SandboxError):
                env.verify_oracle(task_name="does-not-exist")

    def test_harbor_network_egress_shm_and_baseline_check(self) -> None:
        from grad.cli_envs import envs_cmd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = init_harbor_task(root, "net-task")
            (tdir / "task.toml").write_text(
                """version = "1.0"
[metadata]
name = "net-task"
[environment]
cpus = 2
memory_mb = 2048
shm_size_mb = 512
network = "egress_allowlist"
egress_allowlist = ["pypi.org", "registry.npmjs.org"]
workdir = "/workspace"
""",
                encoding="utf-8",
            )
            loaded = load_harbor(tdir)
            self.assertEqual(loaded[0].spec.network, "egress_allowlist")
            self.assertEqual(loaded[0].spec.egress_allowlist, ("pypi.org", "registry.npmjs.org"))
            self.assertEqual(loaded[0].spec.shm_size_mb, 512)

            # check_baseline catches a broken verifier that always returns 1.0
            def always_pass(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /tests/test.sh":
                    sb.write_file("/logs/verifier/reward.json", '{"reward": 1.0}')
                return ExecResult(0, "always pass", "", 0.01)

            env_bad = HarborEnvironment(loaded, provider=_FakeHarborProvider(exec_fn=always_pass))
            bad_res = env_bad.verify_oracle(check_baseline=True)[0]
            self.assertFalse(bad_res.passed)
            self.assertEqual(bad_res.baseline_reward, 1.0)
            self.assertFalse(bad_res.baseline_passed)
            self.assertIn("Baseline check failed", bad_res.error or "")

            # check_baseline passes when baseline=0.0 and oracle=1.0
            def good_task(sb: _FakeHarborSandbox, cmd: str, **kwargs: Any) -> ExecResult:
                if cmd == "bash /solution/solve.sh":
                    sb.write_file("/workspace/solved", "1")
                    return ExecResult(0, "patched", "", 0.01)
                if cmd == "bash /tests/test.sh":
                    solved = "/workspace/solved" in sb.files
                    sb.write_file("/logs/verifier/reward.json", '{"reward": 1.0}' if solved else '{"reward": 0.0}')
                    return ExecResult(0 if solved else 1, "ok" if solved else "fail", "", 0.01)
                return ExecResult(0, "", "", 0.01)

            env_good = HarborEnvironment(loaded, provider=_FakeHarborProvider(exec_fn=good_task))
            good_res = env_good.verify_oracle(check_baseline=True)[0]
            self.assertTrue(good_res.passed)
            self.assertEqual(good_res.baseline_reward, 0.0)
            self.assertTrue(good_res.baseline_passed)
            self.assertEqual(good_res.reward, 1.0)

            # .git/ warning emitted in cli_envs verify --json
            (tdir / "environment" / ".git").mkdir()
            out_buf = io.StringIO()
            with mock.patch("sys.stdout", out_buf):
                rc = envs_cmd(["verify", str(tdir), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out_buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue(any(".git" in w for w in payload["warnings"]))


class DockerProbeTests(unittest.TestCase):
    def test_a_hung_or_missing_docker_reads_as_unavailable(self) -> None:
        from unittest import mock

        for error in (subprocess.TimeoutExpired(["docker", "info"], 15.0), FileNotFoundError("docker"), PermissionError("docker")):
            with mock.patch.object(subprocess, "run", side_effect=error):
                self.assertFalse(_docker_available())
        with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(["docker", "info"], 1)):
            self.assertFalse(_docker_available())


@unittest.skipUnless(_docker_available(), "Docker daemon not available")
class HarborDockerIntegrationTests(unittest.TestCase):
    def test_real_docker_init_and_verify_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            task_dir = init_harbor_task(Path(td), "real-oracle-single")
            env = HarborEnvironment.from_source(task_dir, provider=DockerProvider())
            results = env.verify_oracle()
            self.assertEqual(len(results), 1)
            res = results[0]
            self.assertTrue(res.passed, f"Oracle failed: {res}")
            self.assertEqual(res.reward, 1.0)
            self.assertEqual(res.solve_exit_code, 0)
            self.assertEqual(res.verifier_exit_code, 0)

    def test_real_docker_compose_init_and_verify_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            task_dir = init_harbor_task(Path(td), "real-oracle-compose", compose=True)
            env = HarborEnvironment.from_source(task_dir, provider=DockerProvider())
            results = env.verify_oracle()
            self.assertEqual(len(results), 1)
            res = results[0]
            self.assertTrue(res.passed, f"Compose oracle failed: {res}")
            self.assertEqual(res.reward, 1.0)
            self.assertEqual(res.solve_exit_code, 0)
            self.assertEqual(res.verifier_exit_code, 0)


if __name__ == "__main__":
    unittest.main()
