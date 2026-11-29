"""Pinned ``verifiers`` v1 (``verifiers>=0.4.0,<0.5.0``) environment adapter for ``grad``.

Prime removed the ``verifiers`` v0 API in ``0.4.0`` in favour of ``import verifiers.v1 as vf``.
:func:`from_verifiers` wraps any ``verifiers.v1`` environment (``Env``, ``SingleTurnEnv``,
``MultiTurnEnv``, ``ToolEnv`` — sync or ``async def``) as a native :class:`grad.Environment`
so it runs directly with ``env.rollout_groups(...)``, ``grad.with_advantages(...)``,
``losses.PPO``, and ``client.evals.create(env=...)``.

``verifiers`` is an optional extra (``pip install 'grad-sdk[verifiers]'``); importing this
module requires no extra dependencies.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .. import _aio
from ..environments import Action, Environment, Observation, tool_schema
from ..records import Task, Trajectory
from ..rubrics import Rubric, StatefulScorer

__all__ = ["VerifiersEnvironment", "from_verifiers"]

_MIN_VERSION = (0, 4, 0)
_MAX_VERSION = (0, 5, 0)
_VER_RE = re.compile(
    r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?(?:[._-]?(a|alpha|b|beta|rc|dev)\d*)?",
    re.IGNORECASE,
)
_NAME_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_INSTALL_HINT = "pip install 'grad-sdk[verifiers]' (verifiers>=0.4.0,<0.5.0)"


def _parse_version(raw: str) -> tuple[int, int, int, bool] | None:
    """Parse ``major.minor[.patch]`` and whether a PEP 440 pre/dev-release tag is present."""
    match = _VER_RE.match(raw)
    if not match:
        return None
    major, minor, patch, pre = match.groups()
    return int(major), int(minor), int(patch or 0), pre is not None


def _require_verifiers_v1() -> Any:
    """Import ``verifiers.v1`` and verify ``verifiers`` is in ``>=0.4.0,<0.5.0``."""
    try:
        vf_pkg = importlib.import_module("verifiers")
    except ImportError as exc:
        raise ImportError(
            f"verifiers>=0.4.0,<0.5.0 is required for grad.integrations.verifiers. Install with: {_INSTALL_HINT}"
        ) from exc

    raw_version = getattr(vf_pkg, "__version__", None)
    if not isinstance(raw_version, str) or not raw_version.strip():
        try:
            raw_version = importlib.metadata.version("verifiers")
        except importlib.metadata.PackageNotFoundError:
            raw_version = None

    if raw_version is not None:
        parsed = _parse_version(raw_version)
        if parsed is None:
            raise RuntimeError(
                f"Unparseable verifiers version {raw_version!r}: grad pins verifiers>=0.4.0,<0.5.0 (verifiers.v1 API)."
            )
        release = (parsed[0], parsed[1], parsed[2])
        is_prerelease = parsed[3]
        if release < _MIN_VERSION or (release == _MIN_VERSION and is_prerelease):
            raise RuntimeError(
                f"Unsupported verifiers=={raw_version}: the v0 API was removed in verifiers>=0.4.0 "
                f"(verifiers.v1). Upgrade with: {_INSTALL_HINT}"
            )
        if release >= _MAX_VERSION:
            raise RuntimeError(
                f"Unsupported verifiers=={raw_version}: grad pins verifiers>=0.4.0,<0.5.0 (verifiers.v1 API)."
            )

    try:
        return importlib.import_module("verifiers.v1")
    except ImportError as exc:
        raise RuntimeError(
            f"verifiers.v1 module not found (detected legacy verifiers v0 API). Install with: {_INSTALL_HINT}"
        ) from exc


def _sanitize_name(raw: str, fallback: str) -> str:
    cleaned = _NAME_CLEAN_RE.sub("_", raw.strip()).strip("_")
    return (cleaned or fallback)[:80]


def _coerce_score(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value)


def _invoke_kw(fn: Callable[..., Any], available: Mapping[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        kwargs = dict(available)
    else:
        kwargs = {name: available[name] for name in params if name in available}
    return _aio.resolve(fn(**kwargs))


def _invoke_env_method(fn: Callable[..., Any], *, messages: list[dict[str, Any]], state: dict[str, Any]) -> Any:
    sig = inspect.signature(fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_pos = [p for p in positional if p.default is inspect.Parameter.empty]
    if len(positional) == 1 or (len(required_pos) == 1 and "messages" not in sig.parameters and "state" not in sig.parameters):
        arg = state if positional[0].name == "state" else messages
        return _aio.resolve(fn(arg))
    if len(positional) == 2 or (len(required_pos) == 2 and not ({"messages", "state"} <= set(sig.parameters))):
        if positional[0].name == "state" and positional[1].name == "messages":
            return _aio.resolve(fn(state, messages))
        return _aio.resolve(fn(messages, state))
    return _invoke_kw(fn, {"messages": messages, "state": state})


def _extract_tools(vf_env: Any) -> list[dict[str, Any]] | None:
    oai_tools = getattr(vf_env, "oai_tools", None)
    if isinstance(oai_tools, Sequence) and not isinstance(oai_tools, (str, bytes)) and oai_tools:
        return [dict(t) for t in oai_tools if isinstance(t, Mapping)]
    raw_tools = getattr(vf_env, "tools", None)
    if callable(raw_tools):
        raw_tools = raw_tools()
    if raw_tools is None:
        return None
    items: Iterable[Any]
    if isinstance(raw_tools, Mapping):
        items = raw_tools.values()
    elif isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes)):
        items = raw_tools
    else:
        return None
    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif callable(item):
            out.append(tool_schema(item, skip=("state",)))
    return out or None


def _tasks_from_dataset(dataset: Any) -> list[Task] | None:
    if dataset is None:
        return None
    tasks: list[Task] = []
    for idx, row in enumerate(dataset):
        if isinstance(row, Task):
            tasks.append(row)
            continue
        if not isinstance(row, Mapping):
            continue
        raw_prompt = row.get("prompt", row.get("question"))
        raw_messages = row.get("messages")
        messages: list[dict[str, Any]] | None = None
        prompt: str | None = None
        if isinstance(raw_messages, list):
            messages = [dict(m) for m in raw_messages if isinstance(m, Mapping)]
        elif isinstance(raw_prompt, list):
            messages = [dict(m) for m in raw_prompt if isinstance(m, Mapping)]
        elif isinstance(raw_prompt, str):
            prompt = raw_prompt
        info = row.get("info")
        meta = dict(info) if isinstance(info, Mapping) else {}
        if row.get("task") is not None and "task" not in meta:
            meta["task"] = row["task"]
        task_id = row.get("id", row.get("example_id"))
        tasks.append(
            Task(
                prompt=prompt,
                messages=messages,
                expected_output=row.get("answer", row.get("expected_output")),
                metadata=meta,
                id=str(task_id) if task_id is not None else f"vf_{idx}",
            )
        )
    return tasks or None


def _normalize_env_messages(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [{"role": "user", "content": raw, "train": False}] if raw else []
    if isinstance(raw, Mapping):
        msg = dict(raw)
        msg.setdefault("role", "user")
        msg["train"] = False
        return [msg]
    if isinstance(raw, Sequence):
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, Mapping):
                msg = dict(item)
                msg.setdefault("role", "user")
                msg["train"] = False
                out.append(msg)
            elif isinstance(item, str) and item:
                out.append({"role": "user", "content": item, "train": False})
        return out
    return [{"role": "user", "content": str(raw), "train": False}]


def _extract_rubric_funcs(vf_rubric: Any) -> list[tuple[str, str, Callable[..., Any], float]]:
    if vf_rubric is None:
        return []
    funcs = getattr(vf_rubric, "funcs", None)
    if funcs is None:
        funcs = getattr(vf_rubric, "reward_funcs", None)
    if not isinstance(funcs, Sequence) or not funcs:
        return []
    weights = getattr(vf_rubric, "weights", None)
    if weights is None:
        weights = getattr(vf_rubric, "reward_weights", None)
    weight_list = [1.0] * len(funcs) if weights is None else list(weights)
    if len(weight_list) < len(funcs):
        weight_list.extend([1.0] * (len(funcs) - len(weight_list)))
    out: list[tuple[str, str, Callable[..., Any], float]] = []
    seen: set[str] = set()
    for idx, (fn, weight) in enumerate(zip(funcs, weight_list)):
        if not callable(fn):
            continue
        w = float(weight)
        if w <= 0.0:
            continue
        raw_name = str(getattr(fn, "__name__", f"metric_{idx}") or f"metric_{idx}")
        base = _sanitize_name(raw_name, f"metric_{idx}")
        name = base
        suffix = 2
        while name in seen:
            name = f"{base[:72]}_{suffix}"
            suffix += 1
        seen.add(name)
        out.append((name, raw_name, fn, w))
    return out


@dataclass
class _VerifiersHandle:
    state: dict[str, Any]
    task: Task
    completion: list[dict[str, Any]] = field(default_factory=list)


class VerifiersEnvironment(Environment[_VerifiersHandle]):
    """Native :class:`grad.Environment` wrapping a ``verifiers.v1`` environment."""

    def __init__(
        self,
        vf_env: Any,
        *,
        name: str | None = None,
        max_turns: int | None = None,
        tasks: Any = None,
        system_prompt: str | None = None,
        version: str | None = None,
    ) -> None:
        _require_verifiers_v1()
        self.vf_env = vf_env
        self.name = name or str(getattr(vf_env, "name", None) or type(vf_env).__name__)
        self._tool_schemas = _extract_tools(vf_env)

        inferred_turns = getattr(vf_env, "max_turns", None)
        if max_turns is not None:
            resolved_turns = max_turns
        elif isinstance(inferred_turns, int) and not isinstance(inferred_turns, bool) and inferred_turns >= 1:
            resolved_turns = inferred_turns
        elif callable(getattr(vf_env, "env_response", None)) or self._tool_schemas:
            resolved_turns = 10
        else:
            resolved_turns = 1

        resolved_system = system_prompt if system_prompt is not None else getattr(vf_env, "system_prompt", None)
        resolved_tasks = tasks if tasks is not None else _tasks_from_dataset(getattr(vf_env, "dataset", None))
        resolved_version = version if version is not None else getattr(vf_env, "version", None)

        vf_rubric = getattr(vf_env, "rubric", None)
        self._vf_rubric = vf_rubric
        self._vf_funcs = _extract_rubric_funcs(vf_rubric)
        if self._vf_funcs:
            rubric = Rubric(
                [StatefulScorer(item_name, fn=lambda _t, _h: 0.0, weight=w) for item_name, _, _, w in self._vf_funcs]
            )
        else:
            rubric = Rubric([StatefulScorer("reward", fn=lambda _t, _h: 0.0, weight=1.0)])

        super().__init__(
            rubric=rubric,
            tasks=resolved_tasks,
            max_turns=resolved_turns,
            system_prompt=resolved_system,
            version=str(resolved_version) if resolved_version is not None else None,
        )

    def tools(self) -> list[dict[str, Any]] | None:
        return list(self._tool_schemas) if self._tool_schemas else None

    def setup(self, task: Task, rollout_id: str) -> _VerifiersHandle:
        info = dict(task.metadata)
        if task.seed and "seed" not in info:
            info["seed"] = dict(task.seed)
        state: dict[str, Any] = {
            "prompt": task.prompt_messages(),
            "completion": [],
            "answer": task.expected_output if task.expected_output is not None else "",
            "info": info,
            "task": task.id or self.name,
            "rollout_id": rollout_id,
            "turn": 0,
        }
        setup_state = getattr(self.vf_env, "setup_state", None)
        if callable(setup_state):
            updated = _aio.resolve(setup_state(state))
            if isinstance(updated, Mapping):
                state = dict(updated)
        return _VerifiersHandle(state=state, task=task, completion=[])

    def step(self, handle: _VerifiersHandle, action: Action) -> Observation:
        assistant_msg = dict(action.message) if action.message else {"role": "assistant", "content": action.text}
        assistant_msg.setdefault("role", "assistant")
        handle.completion.append(assistant_msg)
        handle.state["completion"] = list(handle.completion)
        handle.state["turn"] = int(handle.state.get("turn", 0)) + 1

        prompt_msgs = handle.state.get("prompt")
        base_msgs = list(prompt_msgs) if isinstance(prompt_msgs, list) else handle.task.prompt_messages()
        full_messages = base_msgs + list(handle.completion)

        is_completed = getattr(self.vf_env, "is_completed", None)
        if callable(is_completed):
            if bool(_invoke_env_method(is_completed, messages=full_messages, state=handle.state)):
                return Observation(done=True)

        env_response = getattr(self.vf_env, "env_response", None)
        if not callable(env_response):
            return Observation(done=True)

        raw_resp = _invoke_env_method(env_response, messages=full_messages, state=handle.state)
        if isinstance(raw_resp, tuple) and len(raw_resp) == 2:
            raw_msgs, new_state = raw_resp
            if isinstance(new_state, Mapping):
                handle.state = dict(new_state)
        else:
            raw_msgs = raw_resp

        new_messages = _normalize_env_messages(raw_msgs)
        if new_messages:
            handle.completion.extend(new_messages)
            handle.state["completion"] = list(handle.completion)

        if not new_messages or bool(handle.state.get("done") or handle.state.get("completed") or handle.state.get("stop_condition")):
            return Observation(done=True)

        if callable(is_completed):
            updated_full = base_msgs + list(handle.completion)
            if bool(_invoke_env_method(is_completed, messages=updated_full, state=handle.state)):
                return Observation(done=True)

        return Observation(done=False, messages=new_messages)

    def _match_func_scores(self, coerced: Mapping[str, float]) -> dict[str, float]:
        matched: dict[str, float] = {}
        for item_name, raw_name, _, _ in self._vf_funcs:
            if item_name in coerced:
                matched[item_name] = coerced[item_name]
            elif raw_name in coerced:
                matched[item_name] = coerced[raw_name]
        return matched

    def _align_scores(self, scores: Mapping[str, Any]) -> dict[str, float]:
        """Map a verifier score dict onto the synthesized ``grad.Rubric`` item names."""
        coerced = {str(k): _coerce_score(v) for k, v in scores.items()}
        if self._vf_funcs:
            matched = self._match_func_scores(coerced)
            if matched:
                return matched
            if "reward" in coerced:
                return {item_name: coerced["reward"] for item_name, _, _, _ in self._vf_funcs}
            if coerced:
                mean_val = sum(coerced.values()) / len(coerced)
                return {item_name: mean_val for item_name, _, _, _ in self._vf_funcs}
            return {item_name: 0.0 for item_name, _, _, _ in self._vf_funcs}
        if "reward" in coerced:
            return coerced
        if coerced:
            return {**coerced, "reward": sum(coerced.values()) / len(coerced)}
        return {"reward": 0.0}

    def _broadcast_scalar(self, value: Any) -> dict[str, float]:
        score = _coerce_score(value)
        if self._vf_funcs:
            return {item_name: score for item_name, _, _, _ in self._vf_funcs}
        return {"reward": score}

    def evaluate(self, handle: _VerifiersHandle, trajectory: Trajectory) -> float | Mapping[str, float]:
        prompt_msgs = handle.state.get("prompt")
        prompt = list(prompt_msgs) if isinstance(prompt_msgs, list) else handle.task.prompt_messages()
        completion = list(handle.completion) if handle.completion else list(trajectory.output.turns)
        handle.state["completion"] = completion

        available: dict[str, Any] = {
            "prompt": prompt,
            "completion": completion,
            "answer": handle.state.get("answer", handle.task.expected_output if handle.task.expected_output is not None else ""),
            "state": handle.state,
            "info": handle.state.get("info", {}),
            "task": handle.state.get("task", handle.task.id or self.name),
            "parser": getattr(self.vf_env, "parser", None) or getattr(self._vf_rubric, "parser", None),
        }

        score_rollout = getattr(self._vf_rubric, "score_rollout", None) if self._vf_rubric is not None else None
        if callable(score_rollout):
            result = _invoke_kw(score_rollout, available)
            if isinstance(result, Mapping):
                return self._align_scores(result)
            metrics = getattr(result, "metrics", None)
            if self._vf_funcs and isinstance(metrics, Mapping) and metrics:
                coerced = {str(k): _coerce_score(v) for k, v in metrics.items()}
                matched = self._match_func_scores(coerced)
                if matched:
                    return matched
            reward = getattr(result, "reward", None)
            if reward is not None:
                return self._broadcast_scalar(reward)
            if isinstance(result, (bool, int, float)):
                return self._broadcast_scalar(result)

        if self._vf_funcs:
            scores: dict[str, float] = {}
            for item_name, _, fn, _ in self._vf_funcs:
                scores[item_name] = _coerce_score(_invoke_kw(fn, available))
            return scores

        env_eval = getattr(self.vf_env, "evaluate", None)
        if callable(env_eval):
            raw = _invoke_kw(env_eval, available)
            if isinstance(raw, Mapping):
                return self._align_scores(raw)
            return self._broadcast_scalar(raw)

        raise NotImplementedError(
            f"verifiers environment {self.name!r} exposes neither rubric.score_rollout, rubric.funcs/reward_funcs, nor evaluate()."
        )

    def teardown(self, handle: _VerifiersHandle) -> None:
        for attr in ("teardown_state", "cleanup_state", "close_state"):
            fn = getattr(self.vf_env, attr, None)
            if callable(fn):
                _aio.resolve(fn(handle.state))
                return


def from_verifiers(
    vf_env: Any,
    *,
    name: str | None = None,
    max_turns: int | None = None,
    tasks: Any = None,
    system_prompt: str | None = None,
    version: str | None = None,
) -> VerifiersEnvironment:
    """Wrap a ``verifiers.v1`` environment as a native :class:`grad.Environment`.

    Requires ``verifiers>=0.4.0,<0.5.0`` (the v1 API); raises ``ImportError`` if uninstalled
    or ``RuntimeError`` if legacy ``verifiers`` v0 (``<0.4.0``) is detected.
    """
    return VerifiersEnvironment(
        vf_env,
        name=name,
        max_turns=max_turns,
        tasks=tasks,
        system_prompt=system_prompt,
        version=version,
    )
