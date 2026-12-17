"""Unit and optional real-Docker integration tests for ``SandboxEnvironment`` and ``HarnessEnvironment``."""

from __future__ import annotations

import json
import os
import posixpath
import subprocess
import tempfile
import types
import unittest
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import _fakes  # noqa: F401  (puts the SDK on sys.path)

from grad import (
    Action,
    HarnessEnvironment,
    Rubric,
    Sandbox,
    SandboxEnvironment,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    Scorer,
    StatefulScorer,
    Task,
    ToolCall,
    Trajectory,
)
from grad.policies import TurnRequest, TurnResult
from grad.sandbox_env import default_sandbox_provider
from grad.sandboxes import DockerProvider, ExecResult
from grad.trainers import Sample, SampledPrompt, SampleResult


def _docker_available() -> bool:
    try:
        proc = subprocess.run(["docker", "info"], capture_output=True, timeout=5.0, check=False)
        return proc.returncode == 0
    except OSError:
        return False


class _MemorySandbox(Sandbox):
    provider_name = "memory"

    def __init__(self, sandbox_id: str, spec: SandboxSpec) -> None:
        self.id = sandbox_id
        self.spec = spec
        self.files: dict[str, bytes] = {}
        self.commands: list[tuple[str | list[str], dict[str, str] | None]] = []
        self.closed = False
        self.exposed_urls: list[str] = []
        self.exec_handler: Any = None

    def _norm(self, path: str) -> str:
        if path.startswith("/"):
            return posixpath.normpath(path)
        return posixpath.normpath(posixpath.join(self.spec.workdir, path))

    def exec(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 60.0,
        stdin: str | bytes | None = None,
    ) -> ExecResult:
        cmd_val: str | list[str] = command if isinstance(command, str) else list(command)
        self.commands.append((cmd_val, dict(env) if env is not None else None))
        if self.exec_handler is not None:
            return self.exec_handler(self, cmd_val, env=env, timeout_s=timeout_s)
        if isinstance(cmd_val, str) and cmd_val.startswith("find "):
            listing = "\n".join(sorted(self.files.keys()))
            return ExecResult(0, listing + "\n" if listing else "", "", 0.01)
        if isinstance(cmd_val, str) and cmd_val.startswith("grep "):
            hits = [f"{k}:1:{v.decode('utf-8', errors='replace')}" for k, v in sorted(self.files.items())]
            return ExecResult(0, "\n".join(hits), "", 0.01)
        return ExecResult(0, f"ok:{cmd_val}", "", 0.01)

    def read_file(self, path: str) -> bytes:
        key = self._norm(path)
        if key not in self.files:
            raise SandboxError(f"Not found: {key}", code="file_not_found")
        return self.files[key]

    def write_file(self, path: str, data: bytes | str) -> None:
        key = self._norm(path)
        self.files[key] = data.encode("utf-8") if isinstance(data, str) else bytes(data)

    def upload_dir(self, local_dir: str | Path, remote_dir: str) -> None:
        base = Path(local_dir)
        for p in sorted(base.rglob("*")):
            if p.is_file():
                rel = p.relative_to(base).as_posix()
                self.write_file(posixpath.join(remote_dir, rel), p.read_bytes())

    def download_dir(self, remote_dir: str, local_dir: str | Path) -> None:
        dest = Path(local_dir)
        dest.mkdir(parents=True, exist_ok=True)
        prefix = self._norm(remote_dir).rstrip("/") + "/"
        for k, v in self.files.items():
            if k.startswith(prefix):
                rel = k[len(prefix) :]
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(v)

    def expose_proxy(self, target_url: str, *, token: str | None = None) -> str:
        self.exposed_urls.append(target_url)
        return target_url

    def close(self) -> None:
        self.closed = True


class _MemoryProvider(SandboxProvider):
    name = "memory"
    supports_compose = True
    supports_snapshots = False

    def __init__(self, exec_handler: Any = None) -> None:
        self.created: list[_MemorySandbox] = []
        self.exec_handler = exec_handler

    def create(self, spec: SandboxSpec, *, rollout_id: str | None = None, ttl_s: float | None = None) -> _MemorySandbox:
        sb = _MemorySandbox(f"mem_{len(self.created) + 1}", spec)
        sb.exec_handler = self.exec_handler
        self.created.append(sb)
        return sb


class _ScriptedPolicy:
    def __init__(self, responses: Sequence[dict[str, Any]], label: str = "scripted") -> None:
        self.label = label
        self._responses = list(responses)
        self._idx = 0
        self.requests: list[TurnRequest] = []

    def turn(self, request: TurnRequest) -> TurnResult:
        self.requests.append(request)
        msg = dict(self._responses[min(self._idx, len(self._responses) - 1)])
        self._idx += 1
        return TurnResult(
            message=msg,
            finish_reason="stop",
            text=str(msg.get("content") or ""),
            usage={"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.001},
        )


class SandboxEnvironmentTests(unittest.TestCase):
    def test_default_sandbox_provider_returns_docker_provider(self) -> None:
        prov = default_sandbox_provider()
        self.assertIsInstance(prov, DockerProvider)
        prov.close()

    def test_coding_tools_verify_holdback_and_rubric(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            secret_test = Path(td) / "hidden_test.py"
            secret_test.write_text("assert True\n", encoding="utf-8")

            def exec_handler(sb: _MemorySandbox, cmd: Any, **kwargs: Any) -> ExecResult:
                if cmd == "run-verify":
                    assert "/tests/hidden_test.py" in sb.files
                    assert sb.read_text("/workspace/app.py") == "def add(a, b):\n    return a + b\n"
                    return ExecResult(0, json.dumps({"tests": 1.0, "style": 0.8}), "", 0.02)
                if isinstance(cmd, str) and cmd.startswith("find "):
                    return ExecResult(0, "/workspace/app.py\n", "", 0.01)
                if isinstance(cmd, str) and cmd.startswith("grep "):
                    return ExecResult(0, "/workspace/app.py:1:def add", "", 0.01)
                return ExecResult(0, "ran", "", 0.01)

            provider = _MemoryProvider(exec_handler=exec_handler)
            env = SandboxEnvironment(
                image="python:3.12-slim",
                provider=provider,
                tools="coding",
                setup_files={"/workspace/app.py": "def add(a, b):\n    return a - b\n"},
                verify_files={"/tests/hidden_test.py": secret_test},
                verify_cmd="run-verify",
                tasks=[Task(prompt="Fix add()", id="t1")],
            )

            schemas = env.tools()
            assert schemas is not None
            tool_names = [s["function"]["name"] for s in schemas]
            self.assertEqual(tool_names, ["bash", "read_file", "write_file", "edit_file", "list_files", "grep"])
            for s in schemas:
                self.assertNotIn("sandbox", s["function"]["parameters"]["properties"])

            # Bash-only mode
            bash_env = SandboxEnvironment(image="alpine", provider=provider, tools="bash")
            self.assertEqual([s["function"]["name"] for s in (bash_env.tools() or [])], ["bash"])

            sb = env.setup(Task(prompt="Fix add()"), "ro_1")
            self.assertIn("/workspace/app.py", sb.files)
            self.assertNotIn("/tests/hidden_test.py", sb.files)

            obs_read = env.step(sb, Action(tool_calls=[ToolCall("read_file", {"path": "/workspace/app.py"}, id="c1")]))
            self.assertFalse(obs_read.done)
            self.assertIn("1: def add", obs_read.text)
            self.assertIn("2:     return a - b", obs_read.text)

            obs_slice = env.step(
                sb,
                Action(tool_calls=[ToolCall("read_file", {"path": "/workspace/app.py", "offset": 2, "limit": 1}, id="c1b")]),
            )
            self.assertEqual(obs_slice.text, "2:     return a - b")

            # Reading held-back file returns error tool message (never crashes rollout)
            obs_missing = env.step(sb, Action(tool_calls=[ToolCall("read_file", {"path": "/tests/hidden_test.py"}, id="c2")]))
            self.assertIn("error", obs_missing.text)
            self.assertNotIn("/tests/hidden_test.py", sb.files)

            # Unknown tool + write_file + list_files + grep + edit_file
            obs_misc = env.step(
                sb,
                Action(
                    tool_calls=[
                        ToolCall("nope", {}, id="c3"),
                        ToolCall("write_file", {"path": "/workspace/tmp.txt", "content": "hi"}, id="c4"),
                        ToolCall("list_files", {"path": "/workspace"}, id="c5"),
                        ToolCall("grep", {"pattern": "add", "path": "/workspace"}, id="c6"),
                        ToolCall("bash", {"command": "echo hi"}, id="c7"),
                    ]
                ),
            )
            self.assertIn("unknown tool", obs_misc.text)
            self.assertIn("Wrote 2 bytes", obs_misc.text)
            self.assertIn("/workspace/app.py", obs_misc.text)

            obs_edit = env.step(
                sb,
                Action(
                    tool_calls=[
                        ToolCall("edit_file", {"path": "/workspace/app.py", "old_string": "a - b", "new_string": "a + b"}, id="c8")
                    ]
                ),
            )
            self.assertIn("Updated /workspace/app.py", obs_edit.text)

            # Malformed action ends rollout
            self.assertTrue(env.step(sb, Action(text="raw", parsed=False)).done)

            scores = env.evaluate(sb, Trajectory())
            self.assertIn("/tests/hidden_test.py", sb.files)
            self.assertEqual(scores["tests"], 1.0)
            self.assertEqual(scores["style"], 0.8)
            self.assertAlmostEqual(scores["reward"], 0.9)

            env.teardown(sb)
            self.assertTrue(sb.closed)

    def test_custom_sync_and_async_tools_and_rollout_groups(self) -> None:
        provider = _MemoryProvider()

        def write_note(sandbox: Sandbox, name: str, text: str) -> str:
            """Write a note."""
            sandbox.write_file(f"/workspace/{name}", text)
            return "written"

        async def read_note(state: Sandbox, name: str) -> str:
            """Read a note asynchronously."""
            return state.read_text(f"/workspace/{name}")

        rubric = Rubric(
            [
                StatefulScorer("file_ok", fn=lambda _traj, sb: 1.0 if sb.read_text("/workspace/ans.txt") == "42" else 0.0),
                Scorer("said_done", fn=lambda traj: 1.0 if "done" in traj.text.lower() else 0.0),
            ]
        )

        env = SandboxEnvironment(
            image="python:3.12-slim",
            provider=provider,
            tools=[write_note, read_note],
            rubric=rubric,
            tasks=[Task(prompt="Write 42 to ans.txt", id="task_1")],
        )

        schemas = env.tools()
        assert schemas is not None
        self.assertNotIn("sandbox", schemas[0]["function"]["parameters"]["properties"])
        self.assertNotIn("state", schemas[1]["function"]["parameters"]["properties"])

        policy = _ScriptedPolicy(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "write_note", "arguments": json.dumps({"name": "ans.txt", "text": "42"})},
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "read_note", "arguments": json.dumps({"name": "ans.txt"})},
                        }
                    ],
                },
                {"role": "assistant", "content": "Done!"},
            ]
        )

        groups = env.rollout_groups(policy, group_size=1)
        self.assertEqual(len(groups), 1)
        traj = groups[0][0]
        self.assertEqual(traj.finish_reason, "done")
        self.assertEqual(traj.reward, 1.0)
        self.assertEqual(traj.scores, {"file_ok": 1.0, "said_done": 1.0})
        self.assertTrue(all(sb.closed for sb in provider.created))

    def test_validation_truncation_setup_cmd_and_verify_parsing(self) -> None:
        from grad.sandbox_env import _parse_verify_output, _truncate

        self.assertIn("characters omitted", _truncate("x" * 1000, 300))
        self.assertEqual(_parse_verify_output(ExecResult(0, "logs\n{\"score\": 0.5}\n", "", 0.01)), {"score": 0.5})
        self.assertEqual(_parse_verify_output(ExecResult(0, "0.25\n", "", 0.01)), {"reward": 0.25})
        self.assertEqual(_parse_verify_output(ExecResult(0, "42\n", "", 0.01)), {"reward": 1.0})
        self.assertEqual(_parse_verify_output(ExecResult(1, "failed\n", "", 0.01)), {"reward": 0.0})

        with self.assertRaises(ValueError):
            SandboxEnvironment(spec=SandboxSpec(image="a"), image="b")
        with self.assertRaises(ValueError):
            SandboxEnvironment(image="a", max_output_chars=10)
        with self.assertRaises(ValueError):
            SandboxEnvironment(image="a", tools="unknown")  # type: ignore[arg-type]

        def dup(sandbox: Sandbox) -> str:
            return "1"

        with self.assertRaises(ValueError):
            SandboxEnvironment(image="a", tools=[dup, dup])

        # setup_cmd failure cleans up sandbox
        prov_fail = _MemoryProvider(exec_handler=lambda sb, cmd, **kw: ExecResult(1, "", "bad setup", 0.01))
        env_fail = SandboxEnvironment(image="a", provider=prov_fail, setup_cmd="false")
        with self.assertRaises(SandboxError) as cm:
            env_fail.setup(Task(prompt="x"), "ro_fail")
        self.assertEqual(cm.exception.code, "setup_failed")
        self.assertTrue(prov_fail.created[0].closed)

        # Tool error cases: edit_file empty/not-found/ambiguous, grep no match, bash timeout/stderr
        def tool_exec(sb: _MemorySandbox, cmd: Any, **kw: Any) -> ExecResult:
            if isinstance(cmd, str) and cmd.startswith("grep "):
                return ExecResult(1, "", "", 0.01)
            if isinstance(cmd, str) and cmd == "timeout_cmd":
                return ExecResult(-1, "part", "err", 1.0, timed_out=True)
            if isinstance(cmd, str) and cmd == "fail_cmd":
                return ExecResult(2, "", "boom", 0.1)
            return ExecResult(1, "", "list err", 0.01)

        prov_tools = _MemoryProvider(exec_handler=tool_exec)
        env_t = SandboxEnvironment(image="a", provider=prov_tools, setup_files={"/workspace/dup.txt": "aa\naa\n"})
        sb = env_t.setup(Task(prompt="x"), "ro_t")
        obs = env_t.step(
            sb,
            Action(
                tool_calls=[
                    ToolCall("edit_file", {"path": "/workspace/dup.txt", "old_string": "", "new_string": "b"}, id="e1"),
                    ToolCall("edit_file", {"path": "/workspace/dup.txt", "old_string": "zzz", "new_string": "b"}, id="e2"),
                    ToolCall("edit_file", {"path": "/workspace/dup.txt", "old_string": "aa", "new_string": "b"}, id="e3"),
                    ToolCall("grep", {"pattern": "nope"}, id="e4"),
                    ToolCall("bash", {"command": "timeout_cmd"}, id="e5"),
                    ToolCall("bash", {"command": "fail_cmd"}, id="e6"),
                    ToolCall("list_files", {"path": "/bad"}, id="e7"),
                ]
            ),
        )
        assert obs.messages is not None
        self.assertIn("non-empty", obs.messages[0]["content"])
        self.assertIn("not found", obs.messages[1]["content"])
        self.assertIn("matched 2 times", obs.messages[2]["content"])
        self.assertIn("No matches found", obs.messages[3]["content"])
        self.assertIn("timed out", obs.messages[4]["content"])
        self.assertIn("exit_code=2", obs.messages[5]["content"])
        self.assertIn("list err", obs.messages[6]["content"])
        with self.assertRaises(NotImplementedError):
            env_t.evaluate(sb, Trajectory())
        env_t.teardown(sb)

    def test_strict_reward_json_and_search_default_exclusions(self) -> None:
        from grad.sandbox_env import parse_reward_json

        # Strict reward.json: metrics/metadata/counters never flattened or clamped
        self.assertEqual(
            parse_reward_json({"reward": 0.8, "tests_passed": 4, "tests_failed": 1, "tests_total": 5}),
            {"reward": 0.8},
        )
        self.assertEqual(
            parse_reward_json(
                {
                    "reward": 0.6,
                    "scores": {"unit": 1.0, "lint": 0.2, "overflow": 5},
                    "metrics": {"tests_passed": 4, "tests_failed": 1},
                    "metadata": {"runner": "pytest", "ok": 1},
                }
            ),
            {"unit": 1.0, "lint": 0.2, "reward": 0.6},
        )
        self.assertEqual(parse_reward_json({"scores": {"a": 1.0, "b": 0.5}}), {"a": 1.0, "b": 0.5, "reward": 0.75})
        self.assertIsNone(parse_reward_json({"tests_passed": 4, "tests_failed": 1}))
        self.assertEqual(parse_reward_json(0.5), {"reward": 0.5})
        self.assertIsNone(parse_reward_json(4))

        # list_files and grep default exclusions
        seen_cmds: list[str] = []

        def cap_exec(sb: _MemorySandbox, cmd: Any, **kw: Any) -> ExecResult:
            seen_cmds.append(str(cmd))
            return ExecResult(0, "ok\n", "", 0.01)

        prov = _MemoryProvider(exec_handler=cap_exec)
        env = SandboxEnvironment(image="a", provider=prov)
        sb = env.setup(Task(prompt="x"), "ro_excl")
        env.step(
            sb,
            Action(
                tool_calls=[
                    ToolCall("list_files", {"path": "src"}, id="lf1"),
                    ToolCall("grep", {"pattern": "TODO", "path": "src"}, id="gr1"),
                ]
            ),
        )
        env.teardown(sb)
        self.assertEqual(len(seen_cmds), 2)
        for excluded in ("node_modules", ".git", "dist", "build", ".next", "coverage", ".venv", "__pycache__"):
            self.assertIn(excluded, seen_cmds[0])
            self.assertIn(f"--exclude-dir={excluded}", seen_cmds[1])
        self.assertIn("/workspace/src", seen_cmds[0])
        self.assertIn("/workspace/src", seen_cmds[1])


class HarnessEnvironmentTests(unittest.TestCase):
    def test_policy_proxy_openai_and_anthropic(self) -> None:
        def exec_agent(sb: _MemorySandbox, cmd: Any, env: Mapping[str, str] | None = None, **kwargs: Any) -> ExecResult:
            if cmd == "verify":
                return ExecResult(0, "1.0\n", "", 0.01)
            assert env is not None
            self.assertEqual(env["GRAD_PROMPT"], "Solve the puzzle")
            if env["GRAD_API_FORMAT"] == "openai":
                url = f"{env['OPENAI_BASE_URL']}/chat/completions"
                req = urllib.request.Request(
                    url,
                    data=json.dumps(
                        {"model": env["GRAD_MODEL"], "messages": [{"role": "user", "content": env["GRAD_PROMPT"]}]}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {env['OPENAI_API_KEY']}"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                answer = data["choices"][0]["message"]["content"]
                sb.write_file("/workspace/result.txt", answer)
                return ExecResult(0, answer, "", 0.05)

            url = f"{env['ANTHROPIC_BASE_URL']}/v1/messages"
            req = urllib.request.Request(
                url,
                data=json.dumps(
                    {
                        "model": env["GRAD_MODEL"],
                        "max_tokens": 64,
                        "system": "Be brief",
                        "messages": [{"role": "user", "content": [{"type": "text", "text": env["GRAD_PROMPT"]}]}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-api-key": env["ANTHROPIC_API_KEY"]},
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            answer = data["content"][0]["text"]
            sb.write_file("/workspace/result.txt", answer)
            return ExecResult(0, answer, "", 0.05)

        for fmt in ("openai", "anthropic"):
            provider = _MemoryProvider(exec_handler=exec_agent)
            env = HarnessEnvironment(
                agent_cmd="run-agent",
                image="python:3.12-slim",
                provider=provider,
                api_format=fmt,  # type: ignore[arg-type]
                verify_cmd="verify",
                tasks=[Task(prompt="Solve the puzzle", id="p1")],
            )
            policy = _ScriptedPolicy([{"role": "assistant", "content": f"solved-{fmt}"}])
            groups = env.rollout_groups(policy, group_size=2)
            self.assertEqual(len(groups), 1)
            self.assertEqual(len(groups[0]), 2)
            for traj in groups[0]:
                self.assertEqual(traj.finish_reason, "done")
                self.assertEqual(traj.reward, 1.0)
                self.assertEqual(traj.turns, 1)
                self.assertEqual(traj.text, f"solved-{fmt}")
            self.assertTrue(all(sb.closed for sb in provider.created))

    def test_policy_proxy_matches_native_effort_precedence(self) -> None:
        from grad.sandbox_env import _PolicyProxy

        policy = _ScriptedPolicy([{"role": "assistant", "content": "ok"}])
        with _PolicyProxy(policy, reasoning_effort="medium") as proxy:
            for path, options, expected in [
                ("chat/completions", {}, "medium"),
                ("chat/completions", {"reasoning_effort": "high"}, "xhigh"),
                ("messages", {"reasoning_effort": "minimal"}, "low"),
                ("messages", {"output_config": {"effort": "max"}, "reasoning_effort": "low"}, "xhigh"),
            ]:
                request = urllib.request.Request(
                    f"{proxy.base_url}/v1/{path}",
                    data=json.dumps({"messages": [{"role": "user", "content": "hi"}], **options}).encode(),
                )
                with urllib.request.urlopen(request, timeout=5.0) as response:
                    self.assertEqual(response.status, 200)
                self.assertEqual(policy.requests[-1].reasoning_effort, expected)
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(f"{proxy.base_url}/v1/messages", data=b'{"output_config":{"effort":42}}', timeout=5.0)
            self.assertEqual(error.exception.code, 400)
            self.assertEqual(len(policy.requests), 4)

    def test_captures_exact_tokens_from_snapshot_proxy(self) -> None:
        from test_trainer_endpoint import FakeEndpointSnapshot

        snap = FakeEndpointSnapshot(
            model="qwen/qwen3-8b",
            seq=7,
            trainer_id="trn_fake",
            replies=[
                SampleResult(
                    results=[
                        SampledPrompt(
                            prompt_tokens=[1, 2, 3],
                            samples=[
                                Sample(
                                    text="42",
                                    tokens=[101, 102],
                                    logprobs=[-0.1, -0.2],
                                    finish_reason="stop",
                                    parsed=True,
                                    message={"role": "assistant", "content": "42"},
                                )
                            ],
                        )
                    ]
                )
            ],
        )

        def exec_agent(sb: _MemorySandbox, cmd: Any, env: Mapping[str, str] | None = None, **kwargs: Any) -> ExecResult:
            if cmd == "check":
                return ExecResult(0, "1.0", "", 0.01)
            assert env is not None
            req = urllib.request.Request(
                f"{env['OPENAI_BASE_URL']}/chat/completions",
                data=json.dumps(
                    {"model": env["GRAD_MODEL"], "messages": [{"role": "user", "content": env["GRAD_PROMPT"]}]}
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {env['OPENAI_API_KEY']}",
                    "X-Grad-Session": env["GRAD_SESSION_ID"],
                },
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["choices"][0]["message"]["content"], "42")
            return ExecResult(0, "done", "", 0.02)

        provider = _MemoryProvider(exec_handler=exec_agent)
        env = HarnessEnvironment(agent_cmd="agent", image="python:3.12-slim", provider=provider, verify_cmd="check")
        traj = env.run_rollout(snap, Task(prompt="What is 6*7?", id="math1"))
        self.assertEqual(traj.finish_reason, "done")
        self.assertEqual(traj.reward, 1.0)
        self.assertEqual(len(traj.segments), 1)
        self.assertEqual(traj.segments[0].tokens, [1, 2, 3, 101, 102])
        self.assertEqual(traj.segments[0].sampling_logprobs, [0.0, 0.0, 0.0, -0.1, -0.2])
        self.assertEqual(traj.segments[0].weights, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertTrue(provider.created[0].closed)

    def test_timeout_marks_trajectory_timeout(self) -> None:
        def exec_timeout(sb: _MemorySandbox, cmd: Any, **kwargs: Any) -> ExecResult:
            return ExecResult(-1, "", "timed out", 1.0, timed_out=True)

        provider = _MemoryProvider(exec_handler=exec_timeout)
        env = HarnessEnvironment(agent_cmd="hang", image="alpine", provider=provider, verify_cmd="true")
        traj = env.run_rollout(_ScriptedPolicy([{"role": "assistant", "content": "hi"}]), Task(prompt="go"))
        self.assertEqual(traj.finish_reason, "timeout")
        self.assertIsNone(traj.reward)
        self.assertTrue(traj.failed)
        self.assertTrue(provider.created[0].closed)

    def test_harness_proxy_edge_cases_and_validation(self) -> None:
        import urllib.error

        from grad import Judge
        from grad.sandbox_env import _PolicyProxy

        with self.assertRaises(ValueError):
            HarnessEnvironment("echo", image="alpine", api_format="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HarnessEnvironment("echo", image="alpine", agent_timeout_s=0)

        env_judge = HarnessEnvironment(
            lambda t: f"echo {t.id}",
            image="alpine",
            provider=_MemoryProvider(),
            rubric=Rubric([Judge(model="qwen/qwen3-8b")]),
            tasks=[Task(prompt="hi", id="t1")],
        )
        with self.assertRaises(ValueError):
            list(env_judge.iter_rollout_groups(_ScriptedPolicy([{"role": "assistant", "content": "ok"}]), group_size=1))

        # 0-turn agent (never calls proxy) + callable agent_cmd
        prov = _MemoryProvider(exec_handler=lambda sb, cmd, **kw: ExecResult(0, "1.0" if cmd == "v" else "agent out", "", 0.01))
        env0 = HarnessEnvironment(lambda t: f"run-{t.id}", image="alpine", provider=prov, verify_cmd="v")
        traj0 = env0.run_rollout(_ScriptedPolicy([{"role": "assistant", "content": "ok"}]), Task(prompt="hi", id="z"))
        self.assertEqual(traj0.turns, 0)
        self.assertEqual(traj0.reward, 1.0)

        # _PolicyProxy HTTP error paths: 401, /v1/models, 404, 400 invalid JSON, 502 policy error
        class _BoomPolicy:
            label = "boom"

            def turn(self, req: TurnRequest) -> TurnResult:
                raise RuntimeError("upstream down")

        with _PolicyProxy(_BoomPolicy(), auth_token="secret") as px:
            with self.assertRaises(urllib.error.HTTPError) as e401:
                urllib.request.urlopen(f"{px.base_url}/v1/models", timeout=5.0)
            self.assertEqual(e401.exception.code, 401)

            req_models = urllib.request.Request(f"{px.base_url}/v1/models", headers={"Authorization": "Bearer secret"})
            with urllib.request.urlopen(req_models, timeout=5.0) as resp:
                self.assertEqual(json.loads(resp.read().decode())["object"], "list")

            req_404 = urllib.request.Request(f"{px.base_url}/nope", headers={"Authorization": "Bearer secret"})
            with self.assertRaises(urllib.error.HTTPError) as e404:
                urllib.request.urlopen(req_404, timeout=5.0)
            self.assertEqual(e404.exception.code, 404)

            req_400 = urllib.request.Request(
                f"{px.base_url}/v1/chat/completions",
                data=b"not-json",
                headers={"Authorization": "Bearer secret"},
            )
            with self.assertRaises(urllib.error.HTTPError) as e400:
                urllib.request.urlopen(req_400, timeout=5.0)
            self.assertEqual(e400.exception.code, 400)

            req_502 = urllib.request.Request(
                f"{px.base_url}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Authorization": "Bearer secret"},
            )
            with self.assertRaises(urllib.error.HTTPError) as e502:
                urllib.request.urlopen(req_502, timeout=5.0)
            self.assertEqual(e502.exception.code, 502)


@unittest.skipUnless(_docker_available(), "Docker daemon not available")
class SandboxEnvironmentDockerIntegrationTests(unittest.TestCase):
    def test_real_docker_multiturn_rollout(self) -> None:
        env = SandboxEnvironment(
            image="python:3.12-slim",
            network="none",
            tools="coding",
            setup_files={"/workspace/calc.py": "def mul(a, b):\n    return a + b\n"},
            verify_files={
                "/tests/check.py": "import sys; sys.path.insert(0, '/workspace'); from calc import mul; assert mul(3, 4) == 12\n"
            },
            verify_cmd="python3 /tests/check.py",
            tasks=[Task(prompt="Fix mul() in /workspace/calc.py", id="mul_fix")],
        )

        policy = _ScriptedPolicy(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/workspace/calc.py"}'}}
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "t2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({"path": "/workspace/calc.py", "old_string": "return a + b", "new_string": "return a * b"}),
                            },
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "t3",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "python3 -c \'import calc; print(calc.mul(3, 4))\'"}'},
                        }
                    ],
                },
                {"role": "assistant", "content": "Fixed mul() in /workspace/calc.py."},
            ]
        )

        groups = env.rollout_groups(policy, group_size=1)
        traj = groups[0][0]
        self.assertEqual(traj.finish_reason, "done")
        self.assertEqual(traj.turns, 4)
        self.assertEqual(traj.reward, 1.0)
        self.assertEqual(traj.scores, {"reward": 1.0})

    def test_harness_env_real_docker_airgapped_agent(self) -> None:
        agent_py = (
            "python3 - <<'PY'\n"
            "import json, os, urllib.request\n"
            "req = urllib.request.Request(\n"
            "    os.environ['OPENAI_BASE_URL'] + '/chat/completions',\n"
            "    data=json.dumps({'model': os.environ['GRAD_MODEL'], 'messages': [{'role': 'user', 'content': os.environ['GRAD_PROMPT']}]}).encode(),\n"
            "    headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']},\n"
            ")\n"
            "data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())\n"
            "with open('/workspace/answer.txt', 'w') as fh:\n"
            "    fh.write(data['choices'][0]['message']['content'])\n"
            "PY\n"
        )
        env = HarnessEnvironment(
            agent_cmd=agent_py,
            image="python:3.12-slim",
            network="none",
            verify_cmd="grep -qx '42' /workspace/answer.txt",
            tasks=[Task(prompt="Reply with 42", id="h1")],
        )
        policy = _ScriptedPolicy([{"role": "assistant", "content": "42"}])
        traj = env.run_rollout(policy, env.tasks[0])
        self.assertEqual(traj.finish_reason, "done", traj.error)
        self.assertEqual(traj.reward, 1.0)
        self.assertEqual(traj.turns, 1)
        self.assertEqual(traj.text, "42")


if __name__ == "__main__":
    unittest.main()
