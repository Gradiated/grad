"""First-class Harbor environment adapter, oracle verifier, and benchmark importers.

Supports:
* Loading single Harbor task directories, multi-task benchmark directories, and remote
  Git / GitHub repos (``github:owner/repo[@ref][:subdir]``).
* Running both multi-turn tool-loop rollouts (:class:`HarborEnvironment`) and external agent
  harnesses (``harness_cmd=...``) with strict test holdback until :meth:`evaluate`.
* Oracle verification (``verify_oracle()``) running ``solution/solve.sh`` + ``tests/test.sh``.
* Scaffolding new Harbor tasks (:func:`init_harbor_task`) and converting SWE-bench records
  (:func:`swebench_to_harbor`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .compaction import ContextCompactor
from .records import Task, Trajectory
from .sandbox_env import (
    HarnessEnvironment,
    SandboxEnvironment,
    parse_reward_json,
)
from .sandboxes.base import ExecResult, Sandbox, SandboxError, SandboxProvider, SandboxSpec

__all__ = [
    "HarborEnvironment",
    "HarborTask",
    "OracleResult",
    "init_harbor_task",
    "load_harbor",
    "swebench_to_harbor",
]

_COMPOSE_FILENAMES = (
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
)
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WORKDIR_RE = re.compile(r"^\s*WORKDIR\s+([^\s#]+)", re.IGNORECASE | re.MULTILINE)
_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgKMG]i?[bB]?)?\s*$")
_GITHUB_SPEC_RE = re.compile(r"^github:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:@([^:]+))?(?::(.+))?$")


def _parse_memory_mb(raw: Any, default: int = 2048) -> int:
    if raw is None:
        return default
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(1, int(raw))
    if isinstance(raw, str):
        match = _MEM_RE.match(raw)
        if match:
            val = float(match.group(1))
            unit = (match.group(2) or "m").lower()
            if unit.startswith("g"):
                return max(1, int(round(val * 1024)))
            if unit.startswith("k"):
                return max(1, int(round(val / 1024)))
            return max(1, int(round(val)))
    return default


def _detect_dockerfile_workdir(dockerfile_path: Path) -> str | None:
    try:
        content = dockerfile_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = _WORKDIR_RE.findall(content)
    if not matches:
        return None
    last = matches[-1].strip().strip('"').strip("'")
    return last if last.startswith("/") else None


def _is_git_source(source: str) -> bool:
    return (
        source.startswith("github:")
        or source.startswith("https://")
        or source.startswith("http://")
        or source.startswith("git@")
        or source.startswith("ssh://")
    )


def _parse_git_source(source: str, *, ref: str | None, subdir: str | None) -> tuple[str, str | None, str | None]:
    if source.startswith("github:"):
        match = _GITHUB_SPEC_RE.match(source)
        if not match:
            raise SandboxError(
                f"Invalid github: source {source!r}; expected github:owner/repo[@ref][:subdir].",
                code="invalid_harbor_source",
            )
        repo_slug, parsed_ref, parsed_subdir = match.groups()
        repo_url = f"https://github.com/{repo_slug}.git"
        return repo_url, ref or parsed_ref, subdir or parsed_subdir
    return source, ref, subdir


def _clone_or_reuse_git_source(
    source: str,
    *,
    cache_dir: Path | None,
    ref: str | None,
    subdir: str | None,
) -> Path:
    repo_url, resolved_ref, resolved_subdir = _parse_git_source(source, ref=ref, subdir=subdir)
    base_cache = (cache_dir or (Path.home() / ".cache" / "grad" / "harbor")).expanduser().resolve()
    base_cache.mkdir(parents=True, exist_ok=True)

    cache_key = hashlib.sha256(f"{repo_url}@{resolved_ref or ''}".encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo_url.rsplit("/", 1)[-1].removesuffix(".git")).strip("-") or "repo"
    checkout_dir = base_cache / f"{slug}-{cache_key}"

    if not (checkout_dir / ".git").exists():
        cmd = ["git", "clone", "--depth", "1"]
        if resolved_ref:
            cmd.extend(["--branch", resolved_ref])
        cmd.extend([repo_url, str(checkout_dir)])
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to clone Harbor repository {repo_url!r}: {err}", code="harbor_clone_failed")

    target = checkout_dir
    if resolved_subdir:
        rel = Path(resolved_subdir)
        if rel.is_absolute() or ".." in rel.parts:
            raise SandboxError(
                f"Harbor subdir {resolved_subdir!r} escapes cloned repository.",
                code="unsafe_harbor_path",
            )
        target = (checkout_dir / rel).resolve()
        try:
            target.relative_to(checkout_dir.resolve())
        except ValueError as exc:
            raise SandboxError(
                f"Harbor subdir {resolved_subdir!r} escapes cloned repository.",
                code="unsafe_harbor_path",
            ) from exc
    return target


@dataclass(frozen=True)
class HarborTask:
    """One parsed Harbor benchmark or custom task directory."""

    name: str
    path: Path
    instruction: str
    metadata: dict[str, Any] = field(default_factory=dict)
    agent_timeout_s: float = 600.0
    verifier_timeout_s: float = 300.0
    spec: SandboxSpec = field(default_factory=lambda: SandboxSpec(image="python:3.12-slim"))
    tests_dir: Path = field(default_factory=lambda: Path("tests"))
    solution_script: Path | None = None

    def to_task(self) -> Task:
        """Convert to a :class:`grad.Task` carrying Harbor task metadata."""
        return Task(
            prompt=self.instruction,
            id=self.name,
            metadata={
                **self.metadata,
                "harbor_task": self.name,
                "harbor_path": str(self.path),
            },
        )


def _parse_harbor_task_dir(task_dir: Path) -> HarborTask:
    resolved = task_dir.resolve()
    toml_path = resolved / "task.toml"
    inst_path = resolved / "instruction.md"
    if not toml_path.is_file():
        raise SandboxError(f"Missing task.toml in Harbor task directory: {resolved}", code="invalid_harbor_task")
    if not inst_path.is_file():
        raise SandboxError(f"Missing instruction.md in Harbor task directory: {resolved}", code="invalid_harbor_task")

    try:
        config = tomllib.loads(toml_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise SandboxError(f"Failed to parse {toml_path}: {exc}", code="invalid_harbor_task") from exc

    meta_raw = config.get("metadata")
    metadata = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
    agent_raw = config.get("agent")
    agent_cfg: Mapping[str, Any] = agent_raw if isinstance(agent_raw, Mapping) else {}
    verifier_raw = config.get("verifier")
    verifier_cfg: Mapping[str, Any] = verifier_raw if isinstance(verifier_raw, Mapping) else {}
    env_raw = config.get("environment")
    env_cfg: Mapping[str, Any] = env_raw if isinstance(env_raw, Mapping) else {}

    agent_timeout = float(agent_cfg.get("timeout_sec", agent_cfg.get("timeout_s", 600.0)))
    verifier_timeout = float(verifier_cfg.get("timeout_sec", verifier_cfg.get("timeout_s", 300.0)))

    cpus = float(env_cfg.get("cpus", env_cfg.get("cpu", 2.0)))
    memory_mb = _parse_memory_mb(env_cfg.get("memory_mb", env_cfg.get("memory")), default=2048)
    disk_mb = _parse_memory_mb(env_cfg.get("storage_mb", env_cfg.get("disk_mb")), default=10240)
    raw_shm = env_cfg.get("shm_size_mb", env_cfg.get("shm_size"))
    shm_size_mb: int | None = _parse_memory_mb(raw_shm, default=64) if raw_shm is not None else None
    gpu = int(env_cfg.get("gpus", env_cfg.get("gpu", 0)))
    allow_internet = bool(env_cfg.get("allow_internet", False))
    raw_network = env_cfg.get("network")
    network_aliases = {"allowlist": "egress_allowlist", "bridge": "full"}
    if isinstance(raw_network, str) and raw_network.strip():
        normalized_net = network_aliases.get(raw_network.strip().lower(), raw_network.strip().lower())
        if normalized_net not in ("none", "egress_allowlist", "full"):
            raise SandboxError(
                f"Invalid environment.network {raw_network!r} in {toml_path}; expected 'none', 'egress_allowlist', or 'full'.",
                code="invalid_harbor_task",
            )
        network: Literal["none", "egress_allowlist", "full"] = normalized_net  # type: ignore[assignment]
    else:
        network = "full" if allow_internet else "none"
    raw_allowlist = env_cfg.get("egress_allowlist")
    if isinstance(raw_allowlist, (list, tuple)):
        egress_allowlist = tuple(str(item).strip() for item in raw_allowlist if str(item).strip())
    else:
        egress_allowlist = ()
    docker_image = env_cfg.get("docker_image") or env_cfg.get("image")
    primary_service = env_cfg.get("primary_service")
    raw_env_vars = env_cfg.get("env")
    env_vars = {str(k): str(v) for k, v in raw_env_vars.items()} if isinstance(raw_env_vars, Mapping) else {}

    env_dir = resolved / "environment"
    compose_file: Path | None = None
    dockerfile: Path | None = None
    if env_dir.is_dir():
        for candidate_name in _COMPOSE_FILENAMES:
            candidate = env_dir / candidate_name
            if candidate.is_file():
                compose_file = candidate
                break
        if compose_file is None and (env_dir / "Dockerfile").is_file():
            dockerfile = env_dir / "Dockerfile"

    spec_image: str | None = str(docker_image).strip() if isinstance(docker_image, str) and docker_image.strip() else None
    spec_dockerfile: Path | None = None if (spec_image or compose_file) else dockerfile

    workdir = str(env_cfg.get("workdir") or "").strip()
    if not workdir:
        if dockerfile is not None:
            workdir = _detect_dockerfile_workdir(dockerfile) or "/workspace"
        else:
            workdir = "/workspace"

    spec = SandboxSpec(
        image=spec_image,
        dockerfile=spec_dockerfile,
        compose_file=compose_file,
        primary_service=str(primary_service) if isinstance(primary_service, str) and primary_service else None,
        cpu=cpus,
        memory_mb=memory_mb,
        disk_mb=disk_mb,
        shm_size_mb=shm_size_mb,
        gpu=gpu,
        network=network,
        egress_allowlist=egress_allowlist,
        env=env_vars,
        workdir=workdir,
        timeout_s=max(agent_timeout + verifier_timeout, 60.0),
    )
    spec.validate_source()

    tests_dir = resolved / "tests"
    solution_candidate = resolved / "solution" / "solve.sh"
    solution_script = solution_candidate if solution_candidate.is_file() else None
    name = str(metadata.get("name") or resolved.name)
    instruction = inst_path.read_text(encoding="utf-8")

    return HarborTask(
        name=name,
        path=resolved,
        instruction=instruction,
        metadata=metadata,
        agent_timeout_s=agent_timeout,
        verifier_timeout_s=verifier_timeout,
        spec=spec,
        tests_dir=tests_dir,
        solution_script=solution_script,
    )


def _discover_harbor_dirs(root: Path, *, max_depth: int = 3) -> list[Path]:
    if (root / "task.toml").is_file() and (root / "instruction.md").is_file():
        return [root]

    found: list[Path] = []

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            children = sorted(p for p in cur.iterdir() if p.is_dir() and not p.name.startswith("."))
        except OSError:
            return
        for child in children:
            if (child / "task.toml").is_file() and (child / "instruction.md").is_file():
                found.append(child)
            elif depth < max_depth:
                _walk(child, depth + 1)

    _walk(root, 1)
    return found


def _manifest_dirs(manifest: Path) -> list[Path]:
    """Resolve a local Harbor export, never a remote registry or an unlisted task."""
    from importlib import import_module

    try:
        schema = import_module("harbor.models.dataset.manifest")
        packager = import_module("harbor.publisher.packager").Packager
    except ImportError as exc:
        raise SandboxError("Install harbor==0.30.0 to verify dataset.toml digests.", code="invalid_harbor_source") from exc

    root = manifest.parent
    if (root / "task.toml").exists():
        raise SandboxError("Choose a single task or a dataset.toml suite.", code="invalid_harbor_source")
    result: list[Path] = []
    for ref in schema.DatasetManifest.from_toml_file(manifest).tasks:
        name = ref.name.rsplit("/", 1)[-1]
        if not name or name in (".", "..") or Path(name).name != name:
            raise SandboxError("Invalid Harbor task name.", code="invalid_harbor_source")
        candidates = [p for p in (root / name, root / "tasks" / name) if p.is_dir()]
        if len(candidates) != 1 or not candidates[0].resolve().is_relative_to(root) or candidates[0] in result:
            raise SandboxError(f"Expected one local task directory for {ref.name}.", code="invalid_harbor_source")
        folder = candidates[0]
        task = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8-sig"))
        digest, _ = packager.compute_content_hash(folder)
        if task.get("task", {}).get("name") != ref.name or ref.digest != f"sha256:{digest}":
            raise SandboxError(f"Name or digest mismatch for {ref.name}.", code="invalid_harbor_source")
        result.append(folder)
    return result


def load_harbor(
    source: str | Path,
    *,
    cache_dir: Path | None = None,
    ref: str | None = None,
    subdir: str | None = None,
) -> list[HarborTask]:
    """Load one or more :class:`HarborTask` definitions from a local path or Git/GitHub URL.

    Auto-detects single task directories (``task.toml`` + ``instruction.md``), multi-task
    dataset directories, and remote repositories (``https://...``, ``git@...``,
    ``github:owner/repo[@ref][:subdir]``). Pass a local ``dataset.toml`` file
    explicitly to select and verify its pinned tasks instead of discovering directories.
    """
    source_str = str(source)
    if _is_git_source(source_str):
        root = _clone_or_reuse_git_source(source_str, cache_dir=cache_dir, ref=ref, subdir=subdir)
    else:
        root = Path(source).expanduser().resolve()
        if subdir:
            rel = Path(subdir)
            if rel.is_absolute() or ".." in rel.parts:
                raise SandboxError(f"Harbor subdir {subdir!r} escapes {root}.", code="unsafe_harbor_path")
            root = (root / rel).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Harbor source does not exist: {root}")
    if root.name == "dataset.toml" and root.is_file():
        task_dirs = _manifest_dirs(root)
    elif root.is_dir():
        task_dirs = _discover_harbor_dirs(root)
    else:
        raise SandboxError(f"Harbor source must be a directory: {root}", code="invalid_harbor_source")

    if not task_dirs:
        raise SandboxError(
            f"No Harbor tasks (directories containing task.toml and instruction.md) found under {root}.",
            code="no_harbor_tasks",
        )
    return [_parse_harbor_task_dir(d) for d in task_dirs]


@dataclass(frozen=True)
class OracleResult:
    """Result of verifying one Harbor task's ``solution/solve.sh`` against ``tests/test.sh``."""

    task_name: str
    passed: bool
    reward: float
    scores: dict[str, float]
    solve_exit_code: int
    solve_output: str
    verifier_exit_code: int
    verifier_output: str
    duration_s: float
    error: str | None = None
    baseline_reward: float | None = None
    baseline_passed: bool | None = None


class HarborEnvironment(SandboxEnvironment):
    """Run Harbor benchmarks and custom Harbor tasks in isolated sandboxes.

    Strictly holds back ``tests/`` and ``solution/`` during :meth:`setup` and :meth:`step`.
    During :meth:`evaluate`, uploads ``tests/`` to ``/tests``, runs ``bash /tests/test.sh``,
    and parses ``/logs/verifier/reward.json``, ``/logs/verifier/reward.txt``, or exit status.
    """

    def __init__(
        self,
        harbor_tasks: Sequence[HarborTask],
        *,
        provider: SandboxProvider | None = None,
        tools: Literal["coding", "bash"] | Sequence[Callable[..., Any]] = "coding",
        max_turns: int = 30,
        harness_cmd: str | Callable[[Task], str] | None = None,
        api_format: Literal["openai", "anthropic"] = "openai",
        agent_env: Mapping[str, str] | None = None,
        rubric: Any = None,
        system_prompt: str | None = None,
        max_output_chars: int = 16_000,
        compaction: ContextCompactor | None = None,
        version: str | None = None,
    ) -> None:
        if not harbor_tasks:
            raise ValueError("HarborEnvironment requires at least one HarborTask.")

        self.harbor_tasks: dict[str, HarborTask] = {}
        ordered_tasks: list[Task] = []
        for ht in harbor_tasks:
            if ht.name in self.harbor_tasks:
                raise ValueError(f"Duplicate Harbor task name: {ht.name!r}.")
            self.harbor_tasks[ht.name] = ht
            ordered_tasks.append(ht.to_task())

        self._harness_cmd = harness_cmd
        self._api_format = api_format
        self._agent_env = dict(agent_env or {})
        self._active_lock = threading.Lock()
        self._active_tasks: dict[str, HarborTask] = {}
        self._last_verifier_results: dict[str, ExecResult] = {}

        super().__init__(
            spec=self._spec_for_harbor_task,
            provider=provider,
            tools=tools,
            rubric=rubric,
            tasks=ordered_tasks,
            max_turns=max_turns,
            system_prompt=system_prompt,
            max_output_chars=max_output_chars,
            compaction=compaction,
            version=version,
            _default_reward_rubric=True,
        )

    @classmethod
    def from_source(
        cls,
        source: str | Path,
        *,
        provider: SandboxProvider | None = None,
        tools: Literal["coding", "bash"] | Sequence[Callable[..., Any]] = "coding",
        max_turns: int = 30,
        harness_cmd: str | Callable[[Task], str] | None = None,
        api_format: Literal["openai", "anthropic"] = "openai",
        agent_env: Mapping[str, str] | None = None,
        rubric: Any = None,
        system_prompt: str | None = None,
        max_output_chars: int = 16_000,
        compaction: ContextCompactor | None = None,
        version: str | None = None,
        cache_dir: Path | None = None,
        ref: str | None = None,
        subdir: str | None = None,
    ) -> HarborEnvironment:
        """Load Harbor tasks from a directory or Git/GitHub URL and build a :class:`HarborEnvironment`."""
        loaded = load_harbor(source, cache_dir=cache_dir, ref=ref, subdir=subdir)
        return cls(
            loaded,
            provider=provider,
            tools=tools,
            max_turns=max_turns,
            harness_cmd=harness_cmd,
            api_format=api_format,
            agent_env=agent_env,
            rubric=rubric,
            system_prompt=system_prompt,
            max_output_chars=max_output_chars,
            compaction=compaction,
            version=version,
        )

    def _resolve_harbor_task(self, task: Task) -> HarborTask:
        name = task.metadata.get("harbor_task") or task.id
        if isinstance(name, str) and name in self.harbor_tasks:
            return self.harbor_tasks[name]
        if len(self.harbor_tasks) == 1:
            return next(iter(self.harbor_tasks.values()))
        raise SandboxError(
            f"Unknown Harbor task {name!r}; available: {sorted(self.harbor_tasks)}.",
            code="unknown_harbor_task",
        )

    def _spec_for_harbor_task(self, task: Task) -> SandboxSpec:
        return self._resolve_harbor_task(task).spec

    def setup(self, task: Task, rollout_id: str) -> Sandbox:
        ht = self._resolve_harbor_task(task)
        sandbox = super().setup(task, rollout_id)
        with self._active_lock:
            self._active_tasks[sandbox.id] = ht
        return sandbox

    def _read_harbor_scores(self, sandbox: Sandbox, verifier_res: ExecResult) -> dict[str, float]:
        try:
            raw_json = sandbox.read_text("/logs/verifier/reward.json").strip()
            if raw_json:
                parsed = json.loads(raw_json)
                strict = parse_reward_json(parsed)
                if strict:
                    return strict
        except (SandboxError, ValueError):
            pass

        try:
            raw_txt = sandbox.read_text("/logs/verifier/reward.txt").strip()
            if raw_txt:
                first_token = raw_txt.splitlines()[0].strip()
                val = float(first_token)
                if math.isfinite(val) and 0.0 <= val <= 1.0:
                    return {"reward": val}
        except (SandboxError, ValueError):
            pass

        return {"reward": 1.0 if verifier_res.ok else 0.0}

    def evaluate(self, handle: Sandbox, trajectory: Trajectory) -> dict[str, float]:
        with self._active_lock:
            ht = self._active_tasks.get(handle.id)
        if ht is None:
            meta_name = trajectory.metadata.get("harbor_task") or trajectory.task_id
            if isinstance(meta_name, str) and meta_name in self.harbor_tasks:
                ht = self.harbor_tasks[meta_name]
            elif len(self.harbor_tasks) == 1:
                ht = next(iter(self.harbor_tasks.values()))
            else:
                raise SandboxError(f"No Harbor task bound to sandbox {handle.id}.", code="unknown_harbor_task")

        if ht.tests_dir.is_dir():
            handle.upload_dir(ht.tests_dir, "/tests")
        try:
            handle.write_file("/logs/verifier/.keep", b"")
        except SandboxError:
            handle.exec("mkdir -p /logs/verifier", cwd="/", timeout_s=30.0)
        verifier_res = handle.exec("bash /tests/test.sh", cwd=ht.spec.workdir, timeout_s=ht.verifier_timeout_s)
        with self._active_lock:
            self._last_verifier_results[handle.id] = verifier_res

        scores = self._read_harbor_scores(handle, verifier_res)
        if self.rubric is not None and not self._synthesized_rubric:
            scores.update(self.rubric.score_local(trajectory, handle, skip_judges=True))
        if self._synthesized_rubric and "reward" not in scores:
            scores["reward"] = sum(scores.values()) / len(scores)
        return scores

    def teardown(self, handle: Sandbox) -> None:
        with self._active_lock:
            self._active_tasks.pop(handle.id, None)
            self._last_verifier_results.pop(handle.id, None)
        super().teardown(handle)

    def _build_harness_runner(self) -> HarnessEnvironment:
        assert self._harness_cmd is not None
        parent = self

        class _HarborHarness(HarnessEnvironment):
            def setup(self, task: Task, rollout_id: str) -> Sandbox:
                return parent.setup(task, rollout_id)

            def evaluate(self, handle: Sandbox, trajectory: Trajectory) -> dict[str, float]:
                return parent.evaluate(handle, trajectory)

            def teardown(self, handle: Sandbox) -> None:
                parent.teardown(handle)

        max_agent_timeout = max(ht.agent_timeout_s for ht in self.harbor_tasks.values())
        return _HarborHarness(
            self._harness_cmd,
            spec=self._spec_for_harbor_task,
            api_format=self._api_format,
            agent_timeout_s=max_agent_timeout,
            agent_env=self._agent_env,
            provider=self.provider,
            rubric=None if self._synthesized_rubric else self.rubric,
            tasks=self.tasks,
            system_prompt=self.system_prompt,
            max_output_chars=self.max_output_chars,
            compaction=self.compaction,
            version=self.version,
            _default_reward_rubric=self._synthesized_rubric,
        )

    def run_rollout(self, policy: Any, task: Task, **options: Any) -> Trajectory:
        """Run one rollout via ``harness_cmd`` (requires ``harness_cmd=`` on this environment)."""
        if self._harness_cmd is None:
            raise ValueError("HarborEnvironment.run_rollout() requires harness_cmd=; use rollout_groups() for tool-loop rollouts.")
        return self._build_harness_runner().run_rollout(policy, task, **options)

    def iter_rollout_groups(
        self,
        policy: Any,
        tasks: Any = None,
        *,
        group_size: int = 8,
        max_turns: int | None = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_concurrency: int = 32,
        timeout_s: float = 600.0,
        seed: int | None = None,
        thinking: Any = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: Any = None,
    ) -> Iterator[list[Trajectory]]:
        if self._harness_cmd is not None:
            runner = self._build_harness_runner()
            yield from runner.iter_rollout_groups(
                policy,
                tasks=self.tasks if tasks is None else tasks,
                group_size=group_size,
                max_turns=max_turns,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                max_concurrency=max_concurrency,
                timeout_s=timeout_s,
                seed=seed,
                thinking=thinking,
                preserve_thinking=preserve_thinking,
                **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}),
            )
            return
        yield from super().iter_rollout_groups(
            policy,
            tasks=tasks,
            group_size=group_size,
            max_turns=max_turns,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_concurrency=max_concurrency,
            timeout_s=timeout_s,
            seed=seed,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            reasoning_effort=reasoning_effort,
        )

    def verify_oracle(
        self,
        task_name: str | None = None,
        *,
        check_baseline: bool = False,
    ) -> list[OracleResult]:
        """Verify Harbor tasks by running ``solution/solve.sh`` inside a fresh sandbox and grading with ``tests/test.sh``.

        When ``check_baseline=True``, first runs ``tests/test.sh`` on a fresh unpatched sandbox
        and requires ``reward == 0.0`` so broken verifiers that always return ``1.0`` fail immediately.
        """
        if task_name is not None:
            if task_name not in self.harbor_tasks:
                raise SandboxError(
                    f"Unknown Harbor task {task_name!r}; available: {sorted(self.harbor_tasks)}.",
                    code="unknown_harbor_task",
                )
            selected = [self.harbor_tasks[task_name]]
        else:
            selected = list(self.harbor_tasks.values())

        results: list[OracleResult] = []
        for ht in selected:
            start = time.monotonic()
            if ht.solution_script is None or not ht.solution_script.is_file():
                results.append(
                    OracleResult(
                        task_name=ht.name,
                        passed=False,
                        reward=0.0,
                        scores={},
                        solve_exit_code=-1,
                        solve_output="",
                        verifier_exit_code=-1,
                        verifier_output="",
                        duration_s=time.monotonic() - start,
                        error=f"Missing oracle script: {ht.path / 'solution' / 'solve.sh'}",
                    )
                )
                continue

            baseline_reward: float | None = None
            baseline_passed: bool | None = None
            if check_baseline:
                base_sb: Sandbox | None = None
                try:
                    task = ht.to_task()
                    base_sb = self.setup(task, f"baseline_{ht.name}")
                    dummy_traj = Trajectory(messages=task.prompt_messages(), task_id=ht.name, metadata=dict(task.metadata))
                    base_scores = self.evaluate(base_sb, dummy_traj)
                    with self._active_lock:
                        base_ver = self._last_verifier_results.get(base_sb.id)
                    baseline_reward = float(
                        base_scores.get("reward", sum(base_scores.values()) / len(base_scores) if base_scores else 0.0)
                    )
                    baseline_passed = baseline_reward == 0.0
                    if not baseline_passed:
                        results.append(
                            OracleResult(
                                task_name=ht.name,
                                passed=False,
                                reward=0.0,
                                scores=dict(base_scores),
                                solve_exit_code=-1,
                                solve_output="",
                                verifier_exit_code=base_ver.exit_code if base_ver is not None else -1,
                                verifier_output=base_ver.output if base_ver is not None else "",
                                duration_s=time.monotonic() - start,
                                error=(
                                    f"Baseline check failed: verifier returned reward={baseline_reward:.3f} "
                                    "(expected 0.0) before running solution/solve.sh"
                                ),
                                baseline_reward=baseline_reward,
                                baseline_passed=False,
                            )
                        )
                        continue
                except Exception as exc:
                    results.append(
                        OracleResult(
                            task_name=ht.name,
                            passed=False,
                            reward=0.0,
                            scores={},
                            solve_exit_code=-1,
                            solve_output="",
                            verifier_exit_code=-1,
                            verifier_output="",
                            duration_s=time.monotonic() - start,
                            error=f"Baseline check error ({type(exc).__name__}): {exc}",
                            baseline_reward=None,
                            baseline_passed=False,
                        )
                    )
                    continue
                finally:
                    if base_sb is not None:
                        self.teardown(base_sb)

            sandbox: Sandbox | None = None
            try:
                task = ht.to_task()
                sandbox = self.setup(task, f"oracle_{ht.name}")
                # Upload solution ONLY during oracle verification.
                sandbox.upload_dir(ht.solution_script.parent, "/solution")
                solve_res = sandbox.exec("bash /solution/solve.sh", cwd=ht.spec.workdir, timeout_s=ht.agent_timeout_s)
                dummy_traj = Trajectory(messages=task.prompt_messages(), task_id=ht.name, metadata=dict(task.metadata))
                scores = self.evaluate(sandbox, dummy_traj)
                with self._active_lock:
                    ver_res = self._last_verifier_results.get(sandbox.id)
                reward = float(scores.get("reward", sum(scores.values()) / len(scores) if scores else 0.0))
                passed = solve_res.ok and reward >= 1.0
                results.append(
                    OracleResult(
                        task_name=ht.name,
                        passed=passed,
                        reward=reward,
                        scores=dict(scores),
                        solve_exit_code=solve_res.exit_code,
                        solve_output=solve_res.output,
                        verifier_exit_code=ver_res.exit_code if ver_res is not None else -1,
                        verifier_output=ver_res.output if ver_res is not None else "",
                        duration_s=time.monotonic() - start,
                        baseline_reward=baseline_reward,
                        baseline_passed=baseline_passed,
                    )
                )
            except Exception as exc:
                results.append(
                    OracleResult(
                        task_name=ht.name,
                        passed=False,
                        reward=0.0,
                        scores={},
                        solve_exit_code=-1,
                        solve_output="",
                        verifier_exit_code=-1,
                        verifier_output="",
                        duration_s=time.monotonic() - start,
                        error=f"{type(exc).__name__}: {exc}",
                        baseline_reward=baseline_reward,
                        baseline_passed=baseline_passed,
                    )
                )
            finally:
                if sandbox is not None:
                    self.teardown(sandbox)
        return results


def _parse_test_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except ValueError:
            pass
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [str(raw)]


def _toml_str(value: str) -> str:
    return json.dumps(value)


def swebench_to_harbor(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
) -> list[Path]:
    """Convert SWE-bench / SWE-bench Verified records into standard Harbor task directories.

    Writes ``task.toml``, ``instruction.md``, ``tests/test.patch``, ``tests/eval_spec.json``,
    ``tests/test.sh``, and (when ``patch`` is present) ``solution/solve.sh`` + ``solution/gold.patch``.
    """
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for idx, rec in enumerate(records):
        instance_id = str(rec.get("instance_id") or "").strip()
        if not instance_id or not _SLUG_RE.match(instance_id):
            raise ValueError(f"SWE-bench record {idx} has invalid instance_id: {instance_id!r}.")
        problem = str(rec.get("problem_statement") or "").strip()
        if not problem:
            raise ValueError(f"SWE-bench record {instance_id!r} is missing problem_statement.")

        test_patch = str(rec.get("test_patch") or "")
        fail_to_pass = _parse_test_list(rec.get("FAIL_TO_PASS"))
        pass_to_pass = _parse_test_list(rec.get("PASS_TO_PASS"))
        repo = str(rec.get("repo") or "")
        base_commit = str(rec.get("base_commit") or "")
        image = str(rec.get("docker_image") or f"swebench/sweb.eval.x86_64.{instance_id.lower()}")

        task_dir = out_root / instance_id
        (task_dir / "tests").mkdir(parents=True, exist_ok=True)

        toml_lines = [
            'version = "1.0"',
            "",
            "[metadata]",
            f"name = {_toml_str(instance_id)}",
            'source = "swebench"',
            f"instance_id = {_toml_str(instance_id)}",
        ]
        if repo:
            toml_lines.append(f"repo = {_toml_str(repo)}")
        if base_commit:
            toml_lines.append(f"base_commit = {_toml_str(base_commit)}")
        toml_lines.extend(
            [
                "",
                "[agent]",
                "timeout_sec = 900.0",
                "",
                "[verifier]",
                "timeout_sec = 600.0",
                "",
                "[environment]",
                "cpus = 4",
                "memory_mb = 4096",
                "storage_mb = 20480",
                f"docker_image = {_toml_str(image)}",
                'workdir = "/testbed"',
                "",
            ]
        )
        (task_dir / "task.toml").write_text("\n".join(toml_lines), encoding="utf-8")

        hints = str(rec.get("hints_text") or "").strip()
        instruction_text = problem if not hints else f"{problem}\n\n## Hints\n\n{hints}\n"
        (task_dir / "instruction.md").write_text(instruction_text, encoding="utf-8")

        (task_dir / "tests" / "test.patch").write_text(test_patch, encoding="utf-8")
        (task_dir / "tests" / "eval_spec.json").write_text(
            json.dumps(
                {
                    "instance_id": instance_id,
                    "repo": repo,
                    "base_commit": base_commit,
                    "FAIL_TO_PASS": fail_to_pass,
                    "PASS_TO_PASS": pass_to_pass,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        test_script = """#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier
cd /testbed

if [ -s /tests/test.patch ]; then
    git apply /tests/test.patch || git apply --reject /tests/test.patch || {
        echo "0" > /logs/verifier/reward.txt
        exit 1
    }
fi

python3 - <<'PY'
import json, subprocess, sys

spec = json.load(open("/tests/eval_spec.json", encoding="utf-8"))
targets = list(spec.get("FAIL_TO_PASS") or []) + list(spec.get("PASS_TO_PASS") or [])
cmd = ["pytest", "-q", *targets] if targets else ["pytest", "-q"]
proc = subprocess.run(cmd)
score = "1" if proc.returncode == 0 else "0"
with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
    fh.write(score + "\\n")
sys.exit(proc.returncode)
PY
"""
        test_sh = task_dir / "tests" / "test.sh"
        test_sh.write_text(test_script, encoding="utf-8")
        os.chmod(test_sh, 0o755)

        gold_patch = str(rec.get("patch") or "")
        if gold_patch.strip():
            sol_dir = task_dir / "solution"
            sol_dir.mkdir(parents=True, exist_ok=True)
            (sol_dir / "gold.patch").write_text(gold_patch, encoding="utf-8")
            solve_sh = sol_dir / "solve.sh"
            solve_sh.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\ncd /testbed\ngit apply /solution/gold.patch\n",
                encoding="utf-8",
            )
            os.chmod(solve_sh, 0o755)

        created.append(task_dir)

    return created


def init_harbor_task(dest_dir: str | Path, name: str, *, compose: bool = False) -> Path:
    """Scaffold a working Harbor task directory that passes ``verify --oracle`` out of the box."""
    if not _SLUG_RE.match(name):
        raise ValueError(f"Task name must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}, got {name!r}.")

    task_dir = Path(dest_dir).expanduser().resolve() / name
    env_dir = task_dir / "environment"
    tests_dir = task_dir / "tests"
    sol_dir = task_dir / "solution"
    env_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)
    sol_dir.mkdir(parents=True, exist_ok=True)

    task_toml = f"""version = "1.0"

[metadata]
name = {_toml_str(name)}
difficulty = "easy"
tags = ["python", "quickstart"]

[agent]
timeout_sec = 300.0

[verifier]
timeout_sec = 120.0

[environment]
cpus = 2
memory_mb = 1024
storage_mb = 4096
allow_internet = false
workdir = "/workspace"
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction = f"""# {name}

Fix the bug in `/workspace/app.py` so that `add(a, b)` returns the sum `a + b`
instead of subtracting `b` from `a`.

Run your own quick checks before finishing.
"""
    (task_dir / "instruction.md").write_text(instruction, encoding="utf-8")

    dockerfile = """FROM python:3.12-slim
WORKDIR /workspace
RUN cat <<'PY' > /workspace/app.py
def add(a: int, b: int) -> int:
    return a - b
PY
"""
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    if compose:
        compose_yaml = """services:
  main:
    build:
      context: .
      dockerfile: Dockerfile
    working_dir: /workspace
    command: ["tail", "-f", "/dev/null"]
  helper:
    image: python:3.12-slim
    command: ["tail", "-f", "/dev/null"]
"""
        (env_dir / "docker-compose.yaml").write_text(compose_yaml, encoding="utf-8")

    test_sh = tests_dir / "test.sh"
    test_sh.write_text(
        """#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier

if python3 -c "import sys; sys.path.insert(0, '/workspace'); from app import add; assert add(2, 3) == 5 and add(-1, 4) == 3"; then
    printf '{"reward": 1.0}\\n' > /logs/verifier/reward.json
    echo "PASS: app.add behaves correctly"
    exit 0
else
    printf '{"reward": 0.0}\\n' > /logs/verifier/reward.json
    echo "FAIL: app.add assertion failed"
    exit 1
fi
""",
        encoding="utf-8",
    )
    os.chmod(test_sh, 0o755)

    solve_sh = sol_dir / "solve.sh"
    solve_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cat <<'PY' > /workspace/app.py
def add(a: int, b: int) -> int:
    return a + b
PY
""",
        encoding="utf-8",
    )
    os.chmod(solve_sh, 0o755)

    return task_dir
