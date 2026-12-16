"""Environments: multi-turn tasks that run in your process, for RL rollouts and agent evals.

An :class:`Environment` hands out one *handle* per rollout, so parallel rollouts never
share mutable state::

    class TicketEnv(Environment[Store]):
        def setup(self, task: Task, rollout_id: str) -> Store: ...
        def step(self, handle: Store, action: Action) -> Observation: ...
        def evaluate(self, handle: Store, trajectory: Trajectory) -> float | dict[str, float]: ...
        def teardown(self, handle: Store) -> None: ...

Every method may be a plain function or an ``async def``: async ones run on one shared
event-loop thread. ``env.rollout_groups(policy, tasks, group_size=8)`` runs the rollouts
(``grad._rollouts``) and ``client.evals.create(env=env, ...)`` evaluates policies on them.
Nothing here runs on grad's servers: the environment, its tools and its scorers are your
code on your machine or in your CI.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from . import _aio
from .compaction import ContextCompactor
from .mcp import MCPClient, MCPError, MCPTool
from .records import Task, Trajectory
from .rubrics import Rubric, Scorer, coerce_rubric

__all__ = [
    "Action",
    "ContextCompactor",
    "Environment",
    "Observation",
    "ToolCall",
    "ToolsEnvironment",
    "environments",
]

H = TypeVar("H")


@dataclass(frozen=True)
class ToolCall:
    """One tool call the model made (``arguments`` already JSON-decoded)."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


@dataclass(frozen=True)
class Action:
    """The model's turn: its text and any tool calls.

    ``parsed`` is False when the reply could not be parsed (a malformed tool call): ``text``
    is then the raw reply and ``tool_calls`` is empty, so a :class:`ToolsEnvironment` ends the
    rollout and the rubric scores what the model wrote. The turn is trained on: a malformed
    call is the policy's mistake.
    """

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: dict[str, Any] = field(default_factory=dict)
    parsed: bool = True

    @classmethod
    def from_message(cls, message: Mapping[str, Any], *, parsed: bool = True) -> Action:
        """Parse an OpenAI-format assistant message."""
        calls = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function") or {}
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {"_raw": args}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=dict(args) if isinstance(args, Mapping) else {"_raw": args}, id=raw.get("id")))
        content = message.get("content")
        return cls(text=content if isinstance(content, str) else "", tool_calls=calls if parsed else [], message=dict(message), parsed=parsed)


@dataclass
class Observation:
    """What the environment returns after a step.

    ``text`` is shown to the model as the next (untrained) user turn; set ``messages`` to
    control the exact turns (e.g. ``tool`` results with ``tool_call_id``). ``done`` ends
    the rollout. ``reward`` (in [0, 1]) is summed over the steps into the score
    ``step_reward``, which the reward combines like any other score.
    """

    text: str = ""
    done: bool = False
    reward: float | None = None
    info: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] | None = None

    def turn_messages(self) -> list[dict[str, Any]]:
        """The messages this observation adds to the conversation."""
        if self.messages is not None:
            return [dict(m) for m in self.messages]
        return [{"role": "user", "content": self.text, "train": False}] if self.text else []


class Environment(Generic[H]):
    """Base class for environments. Override ``setup``/``step``/``evaluate``/``teardown``
    (plain or ``async def``).

    The default is a single-turn environment: the model answers once and the answer is
    scored by ``rubric`` (``Scorer``/``StatefulScorer``/validators, run in this process;
    a ``Judge`` only in evals). One instance serves many rollouts concurrently, so keep
    per-rollout state in the handle ``setup`` returns. ``tasks`` are the default tasks for
    rollouts and evals. ``version`` goes into :meth:`fingerprint`: bump it when the
    environment's behaviour changes, so evals before and after are not paired as comparable.
    """

    max_turns: int = 1
    system_prompt: str | None = None
    version: str | None = None
    compaction: ContextCompactor | None = None

    def __init__(
        self,
        rubric: Any = None,
        *,
        tasks: Any = None,
        max_turns: int | None = None,
        system_prompt: str | None = None,
        version: str | None = None,
        compaction: ContextCompactor | None = None,
    ) -> None:
        self.rubric: Rubric | None = None if rubric is None else coerce_rubric(rubric)
        self.tasks = tasks
        if max_turns is not None:
            if isinstance(max_turns, bool) or max_turns < 1:
                raise ValueError("max_turns must be at least 1.")
            self.max_turns = max_turns
        if system_prompt is not None:
            self.system_prompt = system_prompt
        if version is not None:
            self.version = version
        if compaction is not None:
            if not isinstance(compaction, ContextCompactor):
                raise TypeError(f"compaction must be a ContextCompactor or None, got {type(compaction).__name__}.")
            self.compaction = compaction

    def tools(self) -> list[dict[str, Any]] | None:
        """OpenAI tool definitions offered to the model (``None`` for none)."""
        return None

    def setup(self, task: Task, rollout_id: str) -> H:
        """Prepare one rollout and return its handle (default: no state)."""
        return None  # type: ignore[return-value]

    def step(self, handle: H, action: Action) -> Observation:
        """React to the model's turn. Default: the first answer ends the rollout."""
        return Observation(done=True)

    def evaluate(self, handle: H, trajectory: Trajectory) -> float | Mapping[str, float]:
        """Score the finished rollout: named scores in [0, 1] (combined by the rubric's weights), or one float."""
        if self.rubric is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no rubric and does not override evaluate(); "
                "pass rubric=Rubric([...]) or implement evaluate(handle, trajectory)."
            )
        return self.rubric.score_local(trajectory, handle, skip_judges=True)

    def teardown(self, handle: H) -> None:
        """Release the rollout's resources (always called, even after errors and timeouts)."""
        return None

    def check_requirements(self) -> None:
        """Raise :class:`grad.ScorerError` when the rubric's declared requirements are not installed."""
        if self.rubric is not None:
            for item in self.rubric.items:
                check = getattr(item, "check_requirements", None)
                if callable(check):
                    check()

    def fingerprint(self) -> str:
        """A hash of what makes two evals of this environment comparable: the tool schemas,
        the system prompt, ``max_turns``, the rubric's items and weights and ``version``."""
        rubric = None if self.rubric is None else [(i.name, i.weight, type(i).__name__) for i in self.rubric.items]
        payload: dict[str, Any] = {
            "tools": self.tools(),
            "system": self.system_prompt,
            "max_turns": self.max_turns,
            "rubric": rubric,
            "version": self.version,
        }
        if self.compaction is not None:
            payload["compaction"] = self.compaction.config_summary()
        blob = json.dumps(payload, sort_keys=True, default=str)
        return "sha256:" + hashlib.sha256(blob.encode()).hexdigest()[:32]

    def rollout_groups(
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
    ) -> list[list[Trajectory]]:
        """Run ``group_size`` rollouts of every task with ``policy`` and return the groups in task
        order. See :meth:`iter_rollout_groups` for the options."""
        groups = list(
            self.iter_rollout_groups(
                policy,
                tasks,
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
        )
        return sorted(groups, key=lambda g: g[0].task_index or 0)

    def sample_varied_groups(
        self,
        policy: Any,
        tasks: Any = None,
        *,
        target_groups: int,
        group_size: int = 8,
        min_std: float = 1e-6,
        batch_size: int | None = None,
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
    ) -> list[list[Trajectory]]:
        """DAPO-style dynamic sampling: keep rolling out task chunks until ``target_groups``
        non-zero-variance groups (at least 2 non-failed rollouts with reward ``std >= min_std``)
        have been collected, or ``tasks`` are exhausted.

        Takes one snapshot when ``policy`` is a :class:`grad.Trainer` or
        :class:`grad.SamplingClient` and reuses it across chunks.
        """
        from ._rollouts import _policy_scope, iter_rollout_groups, tasks_of

        if isinstance(target_groups, bool) or not isinstance(target_groups, int) or target_groups < 1:
            raise ValueError(f"target_groups must be a positive integer, got {target_groups!r}.")
        if isinstance(min_std, bool) or not isinstance(min_std, (int, float)) or not math.isfinite(min_std) or min_std < 0:
            raise ValueError(f"min_std must be a finite non-negative number, got {min_std!r}.")
        if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
            raise ValueError(f"batch_size must be a positive integer or None, got {batch_size!r}.")

        task_list = tasks_of(self.tasks if tasks is None else tasks)
        collected: list[list[Trajectory]] = []
        cursor = 0
        with _policy_scope(policy) as scoped:
            while len(collected) < target_groups and cursor < len(task_list):
                need = target_groups - len(collected)
                take = batch_size if batch_size is not None else need
                chunk = task_list[cursor : cursor + take]
                chunk_seed = None if seed is None else seed + cursor * group_size
                cursor += len(chunk)
                it = iter_rollout_groups(
                    self,
                    scoped,
                    chunk,
                    group_size=group_size,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    max_concurrency=max_concurrency,
                    timeout_s=timeout_s,
                    seed=chunk_seed,
                    thinking=thinking,
                    preserve_thinking=preserve_thinking,
                    reasoning_effort=reasoning_effort,
                )
                try:
                    for group in it:
                        ok = [t for t in group if not t.failed]
                        if len(ok) < 2:
                            continue
                        rewards = [float(0.0 if t.reward is None else t.reward) for t in ok]
                        mean = sum(rewards) / len(rewards)
                        std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
                        if std >= float(min_std):
                            collected.append(group)
                            if len(collected) >= target_groups:
                                break
                finally:
                    close = getattr(it, "close", None)
                    if callable(close):
                        close()
        return collected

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
        """Run the rollouts and yield each task's group as soon as all its rollouts finished,
        so training can start on the first groups while the rest still run.

        ``policy`` is a :class:`grad.Trainer` (snapshot now, sample, release at the end), a
        snapshot or any policy (``policies.OpenAI``). ``tasks`` default to the environment's.
        ``max_concurrency`` bounds live rollouts (setup to teardown) and their threads;
        ``timeout_s`` bounds the time a rollout spends inside environment calls (waiting for
        the policy does not count). A rollout over it ends ``timeout`` and, like an environment
        error, is dropped from training and reported in ``timeout_rate``.
        """
        from ._rollouts import iter_rollout_groups

        yield from iter_rollout_groups(
            self,
            policy,
            self.tasks if tasks is None else tasks,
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


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if annotation in (inspect.Parameter.empty, Any):
        return {}
    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if origin in (list, Sequence) or annotation is list:
        args = typing.get_args(annotation)
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin in (dict, Mapping) or annotation is dict:
        return {"type": "object"}
    if origin is typing.Literal:
        return {"enum": list(typing.get_args(annotation))}
    members = [a for a in typing.get_args(annotation) if a is not type(None)]
    if len(members) == 1:
        return _json_type(members[0])
    return {}


def tool_schema(fn: Callable[..., Any], *, skip: Sequence[str] = ()) -> dict[str, Any]:
    """An OpenAI ``function`` tool definition from a typed Python function and its docstring
    (or an :class:`grad.MCPTool`, whose JSON Schema is preserved directly; parameters named in
    ``skip`` are left out for Python functions)."""
    to_openai = getattr(fn, "to_openai_schema", None)
    if callable(to_openai):
        return dict(to_openai())
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:
        hints = {}
    props: dict[str, Any] = {}
    required = []
    for name, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or name in skip:
            continue
        props[name] = _json_type(hints.get(name, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(name)
    doc = inspect.getdoc(fn) or ""
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": doc.split("\n\n")[0],
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


class ToolsEnvironment(Environment[Any]):
    """Multi-turn tool use: the model calls your Python functions until it answers in text.

    Each function's signature and docstring become its JSON schema. Tools may be ``async def``.
    A tool's exception is returned to the model as an error result, so it can retry (a flaky
    tool is part of the task). A reply that could not be parsed ends the rollout.

    ``setup(task)`` makes per-rollout state (a sandbox directory, a fake database); a tool with
    a parameter named ``state`` receives it (it is not in the schema), and ``teardown(state)``
    releases it. ``requirements`` are checked before the first rollout.
    """

    def __init__(
        self,
        tools: Sequence[Callable[..., Any]] = (),
        *,
        mcp: MCPClient | Sequence[MCPClient] | None = None,
        compaction: ContextCompactor | None = None,
        setup: Callable[[Task], Any] | None = None,
        teardown: Callable[[Any], Any] | None = None,
        tasks: Any = None,
        rubric: Any = None,
        max_turns: int | None = None,
        system_prompt: str | None = None,
        requirements: Sequence[str] | None = None,
        version: str | None = None,
    ) -> None:
        mcp_clients: list[MCPClient] = []
        if mcp is not None:
            if isinstance(mcp, MCPClient):
                mcp_clients = [mcp]
            elif isinstance(mcp, Sequence) and not isinstance(mcp, (str, bytes)):
                for item in mcp:
                    if not isinstance(item, MCPClient):
                        raise TypeError(f"mcp entries must be MCPClient instances, got {type(item).__name__}.")
                    mcp_clients.append(item)
            else:
                raise TypeError(f"mcp must be an MCPClient or sequence of MCPClient instances, got {type(mcp).__name__}.")

        mcp_tools: list[MCPTool] = []
        for client in mcp_clients:
            mcp_tools.extend(client.as_tools())

        all_tools: list[Callable[..., Any]] = [*tools, *mcp_tools]
        super().__init__(
            rubric,
            tasks=tasks,
            max_turns=max_turns if max_turns is not None else (10 if all_tools else 1),
            system_prompt=system_prompt,
            version=version,
            compaction=compaction,
        )
        self.mcp_clients: list[MCPClient] = mcp_clients
        self.functions: dict[str, Callable[..., Any]] = {}
        for fn in all_tools:
            name = fn.__name__
            if name in self.functions:
                hint = " Pass prefix= to MCP.stdio/MCP.http to disambiguate." if mcp_clients else ""
                raise ValueError(f"Tool function names must be unique (duplicate: {name!r}).{hint}")
            self.functions[name] = fn
        self.requirements = [str(r) for r in (requirements or [])]
        self._setup = setup
        self._teardown = teardown
        self._stateful = {
            name
            for name, fn in self.functions.items()
            if not isinstance(fn, MCPTool) and "state" in inspect.signature(fn).parameters
        }
        if self._stateful and setup is None:
            raise ValueError(f"Tools {sorted(self._stateful)} take state=, so pass setup= (a function of the task that returns the state).")
        self._schemas = [tool_schema(fn, skip=("state",)) for fn in all_tools]

    def close(self) -> None:
        """Close all attached MCP clients cleanly (idempotent)."""
        for client in self.mcp_clients:
            with contextlib.suppress(Exception):
                client.close()

    def __enter__(self) -> ToolsEnvironment:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def check_requirements(self) -> None:
        """Raise when a declared requirement (the tools' or the rubric's) is not installed."""
        Scorer("tools", fn=lambda _t: 0.0, requirements=self.requirements).check_requirements()
        super().check_requirements()

    def tools(self) -> list[dict[str, Any]] | None:
        """The tool definitions."""
        return list(self._schemas) or None

    def setup(self, task: Task, rollout_id: str) -> Any:
        """The rollout's state: ``setup(task)``, or ``None``."""
        return None if self._setup is None else _aio.resolve(self._setup(task))

    def teardown(self, handle: Any) -> None:
        """``teardown(state)``."""
        if self._teardown is not None:
            _aio.resolve(self._teardown(handle))

    def step(self, handle: Any, action: Action) -> Observation:
        """Run each requested tool; the rollout ends on a turn without tool calls."""
        if not action.tool_calls:
            return Observation(done=True)
        messages = []
        for call in action.tool_calls:
            fn = self.functions.get(call.name)
            if fn is None:
                content = json.dumps({"error": f"unknown tool {call.name!r}; available: {sorted(self.functions)}"})
            else:
                try:
                    kwargs = dict(call.arguments)
                    if call.name in self._stateful:
                        kwargs["state"] = handle
                    result = _aio.resolve(fn(**kwargs))
                    content = result if isinstance(result, str) else json.dumps(result, default=str)
                except MCPError:
                    # MCP transport / process / timeout failure is an infrastructure fault:
                    # propagate so _Runner marks the rollout as error and excludes it from RL.
                    raise
                except Exception as exc:  # the model sees the failure and can retry
                    content = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            msg: dict[str, Any] = {"role": "tool", "content": content, "train": False}
            if call.id:
                msg["tool_call_id"] = call.id
            messages.append(msg)
        return Observation(text="\n".join(m["content"] for m in messages), done=False, messages=messages)


class environments:
    """Environment constructors (``environments.Tools``)."""

    Tools = ToolsEnvironment
