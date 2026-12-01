"""``verifiers`` v1 (``verifiers>=0.4.0``) environment adapter for ``grad``.

Prime removed the ``verifiers`` v0 API in ``0.4.0`` in favour of ``import verifiers.v1 as vf``.
:func:`from_verifiers` wraps any ``verifiers.v1`` environment (``Env``, ``SingleTurnEnv``,
``MultiTurnEnv``, ``ToolEnv`` — sync or ``async def``, including group-level ``score_group`` /
group-scoped rubric functions) as a native :class:`grad.Environment` so it runs directly with
``env.rollout_groups(...)``, ``grad.with_advantages(...)``, ``losses.PPO``, and
``client.evals.create(env=...)``.

For custom ``verifiers.v1`` environments that override ``rollout()`` / ``a_rollout()`` and drive
their own multi-turn/tool/sandbox loop against an OpenAI-compatible client,
:func:`run_verifiers_via_proxy` (and :meth:`VerifiersEnvironment.run_via_proxy`) runs them
against a server-side :class:`grad.TrainerEndpoint`, capturing exact token-aligned RL trajectories
and attaching both per-rollout and group-level rubric scores.

``verifiers`` is an optional extra (``pip install 'grad-sdk[verifiers]'``); importing this
module requires no extra dependencies.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import importlib
import importlib.metadata
import inspect
import json
import re
import threading
import uuid
import warnings
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import httpx

from .. import _aio
from ..environments import Action, Environment, Observation, tool_schema
from ..records import Task, Trajectory
from ..rubrics import GroupScorer, Rubric, RubricItem, StatefulScorer, combine
from ..trainers import TrainerEndpoint

__all__ = [
    "VerifiersEnvironment",
    "VerifiersProxyRunner",
    "from_verifiers",
    "run_verifiers_via_proxy",
]

_MIN_VERSION = (0, 4, 0)
_MAX_TESTED_VERSION = (0, 5, 0)
_VER_RE = re.compile(
    r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?(?:[._-]?(a|alpha|b|beta|rc|dev)\d*)?",
    re.IGNORECASE,
)
_NAME_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_INSTALL_HINT = "pip install 'grad-sdk[verifiers]' (verifiers>=0.4.0)"
_EXPECTED_V1_SYMBOLS = frozenset(
    {
        "Env",
        "Environment",
        "MultiTurnEnv",
        "Parser",
        "Rubric",
        "SingleTurnEnv",
        "ToolEnv",
        "load_environment",
    }
)
_GROUP_PARAM_NAMES = frozenset(
    {
        "answers",
        "completions",
        "infos",
        "prompts",
        "rollouts",
        "states",
        "tasks",
        "trajectories",
    }
)
_MAX_CACHED_STATES = 4096


def _parse_version(raw: str) -> tuple[int, int, int, bool] | None:
    """Parse ``major.minor[.patch]`` and whether a PEP 440 pre/dev-release tag is present."""
    match = _VER_RE.match(raw)
    if not match:
        return None
    major, minor, patch, pre = match.groups()
    return int(major), int(minor), int(patch or 0), pre is not None


def _require_verifiers_v1() -> Any:
    """Import ``verifiers.v1`` with a hard reject on legacy ``<0.4.0`` and a structural check on ``>=0.5.0``."""
    try:
        vf_pkg = importlib.import_module("verifiers")
    except ImportError as exc:
        raise ImportError(
            f"verifiers>=0.4.0 is required for grad.integrations.verifiers. Install with: {_INSTALL_HINT}"
        ) from exc

    raw_version = getattr(vf_pkg, "__version__", None)
    if not isinstance(raw_version, str) or not raw_version.strip():
        try:
            raw_version = importlib.metadata.version("verifiers")
        except importlib.metadata.PackageNotFoundError:
            raw_version = None

    is_newer = False
    if raw_version is not None:
        parsed = _parse_version(raw_version)
        if parsed is None:
            raise RuntimeError(
                f"Unparseable verifiers version {raw_version!r}: grad requires verifiers>=0.4.0 (verifiers.v1 API)."
            )
        release = (parsed[0], parsed[1], parsed[2])
        is_prerelease = parsed[3]
        if release < _MIN_VERSION or (release == _MIN_VERSION and is_prerelease):
            raise RuntimeError(
                f"Unsupported verifiers=={raw_version}: the v0 API was removed in verifiers>=0.4.0 "
                f"(verifiers.v1). Upgrade with: {_INSTALL_HINT}"
            )
        is_newer = release >= _MAX_TESTED_VERSION

    try:
        vf_v1 = importlib.import_module("verifiers.v1")
    except ImportError as exc:
        if is_newer and raw_version is not None:
            raise RuntimeError(
                f"verifiers.v1 module not found in verifiers=={raw_version}. Install a compatible version with: {_INSTALL_HINT}"
            ) from exc
        raise RuntimeError(
            f"verifiers.v1 module not found (detected legacy verifiers v0 API). Install with: {_INSTALL_HINT}"
        ) from exc

    public_attrs = {name for name in vars(vf_v1) if not name.startswith("_")}
    if public_attrs and not (public_attrs & _EXPECTED_V1_SYMBOLS):
        raise RuntimeError(
            f"verifiers.v1 in verifiers=={raw_version or 'unknown'} does not expose the expected verifiers.v1 "
            f"interface (expected one of {sorted(_EXPECTED_V1_SYMBOLS)}). Install a compatible version with: {_INSTALL_HINT}"
        )

    if is_newer and raw_version is not None:
        warnings.warn(
            f"verifiers=={raw_version} is newer than tested (<0.5.0); proceeding because verifiers.v1 is available.",
            UserWarning,
            stacklevel=3,
        )

    return vf_v1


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


def _invoke_group_fn(fn: Callable[..., Any], available: Mapping[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return _aio.resolve(fn(**dict(available)))
    matched = {name: available[name] for name in params if name in available}
    if matched:
        return _aio.resolve(fn(**matched))
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) == 1:
        return _aio.resolve(fn(available["states"]))
    return _aio.resolve(fn())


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


def _task_from_mapping(row: Mapping[str, Any], idx: int) -> Task:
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
    meta: dict[str, Any] = {}
    if isinstance(row.get("metadata"), Mapping):
        meta.update(row["metadata"])
    if isinstance(row.get("info"), Mapping):
        meta.update(row["info"])
    if row.get("task") is not None and "task" not in meta:
        meta["task"] = row["task"]
    task_id = row.get("id", row.get("example_id"))
    raw_seed = row.get("seed")
    raw_max_turns = row.get("max_turns")
    return Task(
        prompt=prompt,
        messages=messages,
        expected_output=row.get("answer", row.get("expected_output")),
        seed=dict(raw_seed) if isinstance(raw_seed, Mapping) else {},
        metadata=meta,
        max_turns=int(raw_max_turns) if isinstance(raw_max_turns, (int, float)) and not isinstance(raw_max_turns, bool) else None,
        id=str(task_id) if task_id is not None else f"vf_{idx}",
    )


def _tasks_from_dataset(dataset: Any) -> list[Task] | None:
    if dataset is None:
        return None
    records_fn = getattr(dataset, "records", None)
    iterable = records_fn() if callable(records_fn) else dataset
    if isinstance(iterable, (str, bytes)) or not isinstance(iterable, Iterable):
        return None
    tasks: list[Task] = []
    for idx, row in enumerate(iterable):
        if isinstance(row, Task):
            tasks.append(row)
        elif isinstance(row, Mapping):
            tasks.append(_task_from_mapping(row, idx))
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


def _is_group_func(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(name in _GROUP_PARAM_NAMES for name in sig.parameters)


def _has_custom_score_group(vf_rubric: Any, vf_v1: Any) -> bool:
    if vf_rubric is None or not callable(getattr(vf_rubric, "score_group", None)):
        return False
    base_cls = getattr(vf_v1, "Rubric", None)
    if not isinstance(base_cls, type):
        return True
    base_method = getattr(base_cls, "score_group", None)
    if base_method is None:
        return True
    if "score_group" in getattr(vf_rubric, "__dict__", {}):
        return True
    return getattr(type(vf_rubric), "score_group", None) is not base_method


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


def _split_trajectory_messages(traj: Trajectory, fallback_prompt: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    for idx, msg in enumerate(traj.messages):
        if msg.get("role") == "assistant":
            return [dict(m) for m in traj.messages[:idx]], [dict(m) for m in traj.messages[idx:]]
    return list(fallback_prompt), list(traj.output.turns)


def _as_len_seq(value: Any, n: int) -> Sequence[Any] | None:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) and len(value) == n:
        return value
    return None


def _lookup_metric(mapping: Mapping[str, Any], *keys: str | None) -> tuple[bool, Any]:
    for key in keys:
        if key and key in mapping:
            return True, mapping[key]
    return False, None


def _extract_element_score(elem: Any, item_name: str | None, raw_name: str | None) -> float | None:
    if elem is None:
        return None
    if isinstance(elem, (bool, int, float)):
        return _coerce_score(elem)
    if isinstance(elem, Mapping):
        found, val = _lookup_metric(elem, item_name, raw_name, "reward")
        if found:
            return _coerce_score(val)
        return sum(_coerce_score(v) for v in elem.values()) / len(elem) if elem else 0.0
    metrics = getattr(elem, "metrics", None)
    if isinstance(metrics, Mapping):
        found, val = _lookup_metric(metrics, item_name, raw_name)
        if found:
            return _coerce_score(val)
    reward = getattr(elem, "reward", None)
    if reward is not None:
        return _coerce_score(reward)
    raise ValueError(f"Unsupported group score element of type {type(elem).__name__}.")


def _coerce_group_scores(
    raw: Any,
    states: Sequence[Mapping[str, Any]],
    n: int,
    *,
    item_name: str | None,
    raw_name: str | None,
) -> list[float | None]:
    if raw is None:
        out_mut: list[float | None] = []
        for st in states:
            metrics = st.get("metrics")
            if isinstance(metrics, Mapping):
                found, val = _lookup_metric(metrics, item_name, raw_name)
                if found:
                    out_mut.append(_coerce_score(val))
                    continue
            reward = st.get("reward")
            out_mut.append(_coerce_score(reward) if reward is not None else 0.0)
        return out_mut

    if hasattr(raw, "tolist"):
        raw = raw.tolist()

    if isinstance(raw, Mapping):
        found, val = _lookup_metric(raw, item_name, raw_name, "reward")
        if found:
            seq = _as_len_seq(val, n)
            if seq is not None:
                return [_extract_element_score(v, item_name, raw_name) for v in seq]
        seq_values = [s for v in raw.values() if (s := _as_len_seq(v, n)) is not None]
        if seq_values:
            return [sum(_coerce_score(sv[i]) for sv in seq_values) / len(seq_values) for i in range(n)]
        raise ValueError(f"score_group returned mapping without length-{n} score sequences.")

    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if len(raw) != n:
            raise ValueError(f"Group scorer returned {len(raw)} scores for {n} trajectories.")
        return [_extract_element_score(v, item_name, raw_name) for v in raw]

    metrics_attr = getattr(raw, "metrics", None)
    if isinstance(metrics_attr, Mapping):
        found, val = _lookup_metric(metrics_attr, item_name, raw_name)
        if found and (seq := _as_len_seq(val, n)) is not None:
            return [_extract_element_score(v, item_name, raw_name) for v in seq]

    for attr in ("rewards", "scores"):
        if (seq := _as_len_seq(getattr(raw, attr, None), n)) is not None:
            return [_extract_element_score(v, item_name, raw_name) for v in seq]

    raise ValueError(f"Unsupported group scorer return type {type(raw).__name__}.")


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
        vf_v1 = _require_verifiers_v1()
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
        self._vf_rollout_funcs = [(n, rn, fn, w) for n, rn, fn, w in self._vf_funcs if not _is_group_func(fn)]
        self._vf_group_funcs = [(n, rn, fn, w) for n, rn, fn, w in self._vf_funcs if _is_group_func(fn)]
        self._state_lock = threading.Lock()
        self._group_states: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._group_eval_local = threading.local()

        has_score_rollout = vf_rubric is not None and callable(getattr(vf_rubric, "score_rollout", None))
        has_custom_score_group = _has_custom_score_group(vf_rubric, vf_v1)

        rubric_items: list[RubricItem] = []
        if self._vf_funcs:
            if has_custom_score_group and not has_score_rollout and not self._vf_group_funcs:
                for item_name, raw_name, _, w in self._vf_funcs:
                    rubric_items.append(
                        GroupScorer(
                            self._make_score_group_scorer(item_name, raw_name),
                            name=item_name,
                            weight=w,
                        )
                    )
                self._has_per_rollout_scoring = False
            else:
                for item_name, _, _, w in self._vf_rollout_funcs:
                    rubric_items.append(StatefulScorer(item_name, fn=lambda _t, _h: 0.0, weight=w))
                for item_name, raw_name, fn, w in self._vf_group_funcs:
                    rubric_items.append(
                        GroupScorer(
                            self._make_group_func_scorer(fn, item_name, raw_name),
                            name=item_name,
                            weight=w,
                        )
                    )
                if has_custom_score_group and not self._vf_group_funcs:
                    existing = {item.name for item in rubric_items}
                    group_name = "group_reward"
                    suffix = 2
                    while group_name in existing:
                        group_name = f"group_reward_{suffix}"
                        suffix += 1
                    rubric_items.append(
                        GroupScorer(
                            self._make_score_group_scorer(None, None),
                            name=group_name,
                            weight=1.0,
                        )
                    )
                self._has_per_rollout_scoring = bool(self._vf_rollout_funcs)
        elif has_custom_score_group:
            if has_score_rollout:
                rubric_items.append(StatefulScorer("reward", fn=lambda _t, _h: 0.0, weight=1.0))
                rubric_items.append(
                    GroupScorer(
                        self._make_score_group_scorer(None, None),
                        name="group_reward",
                        weight=1.0,
                    )
                )
                self._has_per_rollout_scoring = True
            else:
                rubric_items.append(
                    GroupScorer(
                        self._make_score_group_scorer(None, None),
                        name="reward",
                        weight=1.0,
                    )
                )
                self._has_per_rollout_scoring = False
        else:
            rubric_items.append(StatefulScorer("reward", fn=lambda _t, _h: 0.0, weight=1.0))
            self._has_per_rollout_scoring = True

        super().__init__(
            rubric=Rubric(rubric_items),
            tasks=resolved_tasks,
            max_turns=resolved_turns,
            system_prompt=resolved_system,
            version=str(resolved_version) if resolved_version is not None else None,
        )

    def group_scorer(self) -> GroupScorer | None:
        """Primary :class:`grad.GroupScorer` when the wrapped ``verifiers.v1`` rubric defines group scoring."""
        if self.rubric is not None and self.rubric.group_scorers:
            return self.rubric.group_scorers[0]
        return None

    def _remember_state(self, rollout_id: str | None, state: Mapping[str, Any]) -> None:
        if not rollout_id:
            return
        with self._state_lock:
            self._group_states[rollout_id] = dict(state)
            self._group_states.move_to_end(rollout_id)
            while len(self._group_states) > _MAX_CACHED_STATES:
                self._group_states.popitem(last=False)

    def _group_available(self, task: Any, trajectories: Sequence[Trajectory]) -> dict[str, Any]:
        prompts: list[list[dict[str, Any]]] = []
        completions: list[list[dict[str, Any]]] = []
        answers: list[Any] = []
        states: list[dict[str, Any]] = []
        infos: list[dict[str, Any]] = []
        tasks_list: list[str] = []

        task_prompt_fn = getattr(task, "prompt_messages", None)
        default_prompt: list[dict[str, Any]]
        if callable(task_prompt_fn):
            default_prompt = list(task_prompt_fn())
        elif isinstance(task, Mapping):
            raw_msgs = task.get("messages")
            raw_prompt = task.get("prompt")
            if isinstance(raw_msgs, list):
                default_prompt = [dict(m) for m in raw_msgs if isinstance(m, Mapping)]
            elif isinstance(raw_prompt, list):
                default_prompt = [dict(m) for m in raw_prompt if isinstance(m, Mapping)]
            elif isinstance(raw_prompt, str):
                default_prompt = [{"role": "user", "content": raw_prompt}]
            else:
                default_prompt = []
        else:
            default_prompt = []

        task_answer = task.get("expected_output") if isinstance(task, Mapping) else getattr(task, "expected_output", None)
        task_id = task.get("id") if isinstance(task, Mapping) else getattr(task, "id", None)

        with self._state_lock:
            cached = [self._group_states.get(t.rollout_id) if t.rollout_id else None for t in trajectories]

        for traj, cached_state in zip(trajectories, cached):
            if cached_state is not None:
                st = dict(cached_state)
                p = list(st["prompt"]) if isinstance(st.get("prompt"), list) else list(default_prompt)
                c = list(st["completion"]) if isinstance(st.get("completion"), list) else _split_trajectory_messages(traj, p)[1]
                st["prompt"] = p
                st["completion"] = c
                ans = st.get("answer", traj.expected_output if traj.expected_output is not None else (task_answer if task_answer is not None else ""))
                st.setdefault("answer", ans)
                info = dict(st["info"]) if isinstance(st.get("info"), Mapping) else dict(traj.metadata)
                st["info"] = info
                t_name = str(st.get("task") or traj.task_id or task_id or self.name)
                st["task"] = t_name
            else:
                p, c = _split_trajectory_messages(traj, default_prompt)
                ans = traj.expected_output if traj.expected_output is not None else (task_answer if task_answer is not None else "")
                info = dict(traj.metadata)
                t_name = str(traj.task_id or task_id or self.name)
                st = {
                    "prompt": p,
                    "completion": c,
                    "answer": ans,
                    "info": info,
                    "task": t_name,
                    "rollout_id": traj.rollout_id or "",
                    "turn": traj.turns,
                }
            prompts.append(p)
            completions.append(c)
            answers.append(ans)
            states.append(st)
            infos.append(info)
            tasks_list.append(t_name)

        return {
            "prompts": prompts,
            "completions": completions,
            "answers": answers,
            "states": states,
            "infos": infos,
            "tasks": tasks_list,
            "trajectories": list(trajectories),
            "rollouts": list(trajectories),
            "parser": getattr(self.vf_env, "parser", None) or getattr(self._vf_rubric, "parser", None),
        }

    def _make_group_func_scorer(
        self,
        fn: Callable[..., Any],
        item_name: str,
        raw_name: str,
    ) -> Callable[[Any, Sequence[Trajectory]], list[float | None]]:
        def _score(task: Any, trajectories: Sequence[Trajectory]) -> list[float | None]:
            available = self._group_available(task, trajectories)
            raw = _invoke_group_fn(fn, available)
            return _coerce_group_scores(raw, available["states"], len(trajectories), item_name=item_name, raw_name=raw_name)

        return _score

    def _make_score_group_scorer(
        self,
        item_name: str | None,
        raw_name: str | None,
    ) -> Callable[[Any, Sequence[Trajectory]], list[float | None]]:
        item_key = (item_name, raw_name)

        def _score(task: Any, trajectories: Sequence[Trajectory]) -> list[float | None]:
            trajs_tuple = tuple(trajectories)
            key = tuple(id(t) for t in trajs_tuple)
            entry = getattr(self._group_eval_local, "last", None)
            if entry is not None and entry[0] == key and item_key not in entry[4]:
                entry[4].add(item_key)
                raw, states = entry[2], entry[3]
            else:
                available = self._group_available(task, trajs_tuple)
                score_group_fn = getattr(self._vf_rubric, "score_group")
                raw = _invoke_group_fn(score_group_fn, available)
                states = available["states"]
                # Keep strong refs to trajs_tuple in thread-local storage so id(t) cannot be
                # recycled while cached, concurrent threads never clobber each other, and
                # re-scoring the same group for an already-seen item triggers a fresh evaluation.
                self._group_eval_local.last = (key, trajs_tuple, raw, states, {item_key})
            return _coerce_group_scores(raw, states, len(trajs_tuple), item_name=item_name, raw_name=raw_name)

        return _score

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
        for item_name, raw_name, _, _ in self._vf_rollout_funcs:
            if item_name in coerced:
                matched[item_name] = coerced[item_name]
            elif raw_name in coerced:
                matched[item_name] = coerced[raw_name]
        return matched

    def _align_scores(self, scores: Mapping[str, Any]) -> dict[str, float]:
        """Map a verifier score dict onto the synthesized ``grad.Rubric`` item names."""
        coerced = {str(k): _coerce_score(v) for k, v in scores.items()}
        if self._vf_rollout_funcs:
            matched = self._match_func_scores(coerced)
            if matched:
                return matched
            if "reward" in coerced:
                return {item_name: coerced["reward"] for item_name, _, _, _ in self._vf_rollout_funcs}
            if coerced:
                mean_val = sum(coerced.values()) / len(coerced)
                return {item_name: mean_val for item_name, _, _, _ in self._vf_rollout_funcs}
            return {item_name: 0.0 for item_name, _, _, _ in self._vf_rollout_funcs}
        if "reward" in coerced:
            return coerced
        if coerced:
            return {**coerced, "reward": sum(coerced.values()) / len(coerced)}
        return {"reward": 0.0}

    def _broadcast_scalar(self, value: Any) -> dict[str, float]:
        score = _coerce_score(value)
        if self._vf_rollout_funcs:
            return {item_name: score for item_name, _, _, _ in self._vf_rollout_funcs}
        return {"reward": score}

    def evaluate(self, handle: _VerifiersHandle, trajectory: Trajectory) -> float | Mapping[str, float]:
        prompt_msgs = handle.state.get("prompt")
        prompt = list(prompt_msgs) if isinstance(prompt_msgs, list) else handle.task.prompt_messages()
        completion = list(handle.completion) if handle.completion else list(trajectory.output.turns)
        handle.state["prompt"] = prompt
        handle.state["completion"] = completion
        self._remember_state(trajectory.rollout_id, handle.state)

        if not self._has_per_rollout_scoring:
            return {}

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
            if self._vf_rollout_funcs and isinstance(metrics, Mapping) and metrics:
                coerced = {str(k): _coerce_score(v) for k, v in metrics.items()}
                matched = self._match_func_scores(coerced)
                if matched:
                    return matched
            reward = getattr(result, "reward", None)
            if reward is not None:
                return self._broadcast_scalar(reward)
            if isinstance(result, (bool, int, float)):
                return self._broadcast_scalar(result)

        if self._vf_rollout_funcs:
            scores: dict[str, float] = {}
            for item_name, _, fn, _ in self._vf_rollout_funcs:
                scores[item_name] = _coerce_score(_invoke_kw(fn, available))
            return scores

        env_eval = getattr(self.vf_env, "evaluate", None)
        if callable(env_eval):
            raw = _invoke_kw(env_eval, available)
            if isinstance(raw, Mapping):
                return self._align_scores(raw)
            return self._broadcast_scalar(raw)

        raise NotImplementedError(
            f"verifiers environment {self.name!r} exposes neither rubric.score_rollout, rubric.score_group, "
            "rubric.funcs/reward_funcs, nor evaluate()."
        )

    def teardown(self, handle: _VerifiersHandle) -> None:
        for attr in ("teardown_state", "cleanup_state", "close_state"):
            fn = getattr(self.vf_env, attr, None)
            if callable(fn):
                _aio.resolve(fn(handle.state))
                return

    def run_via_proxy(
        self,
        snapshot: Any,
        tasks: Any = None,
        *,
        group_size: int = 1,
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        max_concurrency: int = 8,
        sampling_args: Mapping[str, Any] | None = None,
        client_factory: Callable[[str, str, dict[str, str]], Any] | None = None,
    ) -> list[list[Trajectory]]:
        """Run custom ``vf_env.rollout()`` / ``a_rollout()`` loops via a server-side :class:`grad.TrainerEndpoint`."""
        return run_verifiers_via_proxy(
            self,
            snapshot,
            tasks=self.tasks if tasks is None else tasks,
            group_size=group_size,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            max_concurrency=max_concurrency,
            sampling_args=sampling_args,
            client_factory=client_factory,
        )


# --------------------------------------------------------- lightweight OpenAI proxy shim


class _ProxyObj(dict[str, Any]):
    """Lightweight OpenAI response wrapper supporting attribute, dict, and ``model_dump()`` access."""

    _OPTIONAL_FIELDS = frozenset(
        {"content", "finish_reason", "function_call", "logprobs", "name", "reasoning_content", "refusal", "role", "tool_calls"}
    )

    def __getattr__(self, key: str) -> Any:
        if key.startswith("__"):
            raise AttributeError(key)
        if key in self:
            return self[key]
        if key in self._OPTIONAL_FIELDS:
            return None
        raise AttributeError(key)

    def model_dump(self, *, exclude_none: bool = False, **_: Any) -> dict[str, Any]:
        unwrapped = _unwrap_proxy_obj(self, exclude_none=exclude_none)
        assert isinstance(unwrapped, dict)
        return unwrapped

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


def _wrap_proxy_obj(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _ProxyObj({str(k): _wrap_proxy_obj(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap_proxy_obj(item) for item in value]
    return value


def _unwrap_proxy_obj(value: Any, *, exclude_none: bool = False) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _unwrap_proxy_obj(v, exclude_none=exclude_none)
            for k, v in value.items()
            if not (exclude_none and v is None)
        }
    if isinstance(value, list):
        return [_unwrap_proxy_obj(item, exclude_none=exclude_none) for item in value]
    return value


def _prepare_chat_payload(kwargs: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str], float | None]:
    payload: dict[str, Any] = {}
    extra_headers: dict[str, str] = {}
    timeout: float | None = None
    for k, v in kwargs.items():
        if k == "extra_headers" and isinstance(v, Mapping):
            extra_headers = {str(hk): str(hv) for hk, hv in v.items()}
        elif k == "extra_body" and isinstance(v, Mapping):
            payload.update(v)
        elif k == "timeout":
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                timeout = float(v)
        elif k == "extra_query":
            continue
        elif v is not None:
            payload[k] = v
    if "max_completion_tokens" in payload and "max_tokens" not in payload:
        payload["max_tokens"] = payload.pop("max_completion_tokens")
    return payload, extra_headers, timeout


def _parse_sse_chunk(line: str) -> _ProxyObj | None:
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return None
    wrapped = _wrap_proxy_obj(json.loads(data))
    return wrapped if isinstance(wrapped, _ProxyObj) else None


class _ProxyStream:
    """Sync SSE chunk iterator for ``_ProxyOpenAIClient`` when ``stream=True``."""

    def __init__(self, stream_ctx: Any) -> None:
        self._ctx = stream_ctx
        self._resp: httpx.Response | None = stream_ctx.__enter__()
        try:
            assert self._resp is not None
            self._resp.raise_for_status()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._resp is not None:
            self._resp = None
            with contextlib.suppress(Exception):
                self._ctx.__exit__(None, None, None)

    def __enter__(self) -> _ProxyStream:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[_ProxyObj]:
        resp = self._resp
        if resp is None:
            return
        try:
            for line in resp.iter_lines():
                chunk = _parse_sse_chunk(line)
                if chunk is not None:
                    yield chunk
        finally:
            self.close()


class _AsyncProxyStream:
    """Async SSE chunk iterator for ``_AsyncProxyOpenAIClient`` when ``stream=True``."""

    def __init__(self, stream_ctx: Any, resp: httpx.Response) -> None:
        self._ctx = stream_ctx
        self._resp: httpx.Response | None = resp

    async def close(self) -> None:
        if self._resp is not None:
            self._resp = None
            with contextlib.suppress(Exception):
                await self._ctx.__aexit__(None, None, None)

    async def __aenter__(self) -> _AsyncProxyStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def __aiter__(self) -> AsyncIterator[_ProxyObj]:
        resp = self._resp
        if resp is None:
            return
        try:
            async for line in resp.aiter_lines():
                chunk = _parse_sse_chunk(line)
                if chunk is not None:
                    yield chunk
        finally:
            await self.close()


class _ProxyCompletions:
    def __init__(self, http: httpx.Client, url: str) -> None:
        self._http = http
        self._url = url

    def create(self, **kwargs: Any) -> Any:
        payload, extra_headers, timeout = _prepare_chat_payload(kwargs)
        req_timeout: Any = timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT
        if payload.get("stream") is True:
            return _ProxyStream(self._http.stream("POST", self._url, json=payload, headers=extra_headers or None, timeout=req_timeout))
        resp = self._http.post(self._url, json=payload, headers=extra_headers or None, timeout=req_timeout)
        resp.raise_for_status()
        wrapped = _wrap_proxy_obj(resp.json())
        assert isinstance(wrapped, _ProxyObj)
        return wrapped


class _AsyncProxyCompletions:
    def __init__(self, http: httpx.AsyncClient, url: str) -> None:
        self._http = http
        self._url = url

    async def create(self, **kwargs: Any) -> Any:
        payload, extra_headers, timeout = _prepare_chat_payload(kwargs)
        req_timeout: Any = timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT
        if payload.get("stream") is True:
            ctx = self._http.stream("POST", self._url, json=payload, headers=extra_headers or None, timeout=req_timeout)
            resp = await ctx.__aenter__()
            try:
                resp.raise_for_status()
            except BaseException:
                with contextlib.suppress(Exception):
                    await ctx.__aexit__(None, None, None)
                raise
            return _AsyncProxyStream(ctx, resp)
        resp = await self._http.post(self._url, json=payload, headers=extra_headers or None, timeout=req_timeout)
        resp.raise_for_status()
        wrapped = _wrap_proxy_obj(resp.json())
        assert isinstance(wrapped, _ProxyObj)
        return wrapped


class _ProxyChatNamespace:
    def __init__(self, completions: Any) -> None:
        self.completions = completions


class _ProxyOpenAIClient:
    """Zero-extra-dependency sync OpenAI-compatible client backed by ``httpx.Client``."""

    def __init__(self, base_url: str, *, api_key: str, default_headers: Mapping[str, str], timeout_s: float = 930.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_headers = {"Authorization": f"Bearer {api_key}", **{str(k): str(v) for k, v in default_headers.items()}}
        self._http = httpx.Client(headers=self.default_headers, timeout=timeout_s)
        self.chat = _ProxyChatNamespace(_ProxyCompletions(self._http, f"{self.base_url}/chat/completions"))

    def close(self) -> None:
        self._http.close()


class _AsyncProxyOpenAIClient:
    """Zero-extra-dependency async OpenAI-compatible client backed by ``httpx.AsyncClient``."""

    def __init__(self, base_url: str, *, api_key: str, default_headers: Mapping[str, str], timeout_s: float = 930.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_headers = {"Authorization": f"Bearer {api_key}", **{str(k): str(v) for k, v in default_headers.items()}}
        self._http = httpx.AsyncClient(headers=self.default_headers, timeout=timeout_s)
        self.chat = _ProxyChatNamespace(_AsyncProxyCompletions(self._http, f"{self.base_url}/chat/completions"))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def close(self) -> None:
        await self.aclose()


def _make_proxy_client(
    base_url: str,
    api_key: str,
    headers: Mapping[str, str],
    *,
    is_async: bool,
    client_factory: Callable[[str, str, dict[str, str]], Any] | None = None,
) -> Any:
    header_dict = {str(k): str(v) for k, v in headers.items()}
    if client_factory is not None:
        return client_factory(base_url, api_key, header_dict)
    try:
        openai_mod = importlib.import_module("openai")
    except ImportError:
        openai_mod = None
    if openai_mod is not None:
        cls = getattr(openai_mod, "AsyncOpenAI" if is_async else "OpenAI", None)
        if callable(cls):
            return cls(base_url=base_url, api_key=api_key, default_headers=header_dict)
    if is_async:
        return _AsyncProxyOpenAIClient(base_url, api_key=api_key, default_headers=header_dict)
    return _ProxyOpenAIClient(base_url, api_key=api_key, default_headers=header_dict)


def _close_proxy_client(client: Any) -> None:
    for attr in ("aclose", "close"):
        fn = getattr(client, attr, None)
        if callable(fn):
            with contextlib.suppress(Exception):
                _aio.resolve(fn())
            return


def _is_async_callable(fn: Any) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    call = getattr(fn, "__call__", None)
    return inspect.iscoroutinefunction(call)


def _merge_rollout_result(raw_result: Any, state: dict[str, Any]) -> None:
    if isinstance(raw_result, tuple) and len(raw_result) == 2:
        ret_comp, ret_state = raw_result
        if isinstance(ret_state, Mapping):
            state.update(ret_state)
        if isinstance(ret_comp, list):
            state["completion"] = list(ret_comp)
    elif isinstance(raw_result, Mapping):
        state.update(raw_result)
    elif isinstance(raw_result, list):
        state["completion"] = list(raw_result)
    else:
        ret_state = getattr(raw_result, "state", None)
        if isinstance(ret_state, Mapping):
            state.update(ret_state)
        ret_comp = getattr(raw_result, "completion", None)
        if isinstance(ret_comp, list):
            state["completion"] = list(ret_comp)


class VerifiersProxyRunner:
    """Runs custom ``verifiers.v1`` ``rollout()`` / ``a_rollout()`` loops via a server-side :class:`grad.TrainerEndpoint`.

    Each rollout gets an isolated ``X-Grad-Session`` on the trainer endpoint so multi-turn
    extensions automatically use ``continue`` prompts and produce exact token-aligned
    :class:`grad.Trajectory` objects (with ``TokenSegment`` and ``sampling_logprobs``) scored
    by the environment's per-rollout and group-level rubrics.
    """

    def __init__(
        self,
        vf_env: Any,
        *,
        name: str | None = None,
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        max_concurrency: int = 8,
        sampling_args: Mapping[str, Any] | None = None,
        client_factory: Callable[[str, str, dict[str, str]], Any] | None = None,
    ) -> None:
        if isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, got {max_tokens!r}.")
        if isinstance(max_concurrency, bool) or max_concurrency < 1:
            raise ValueError(f"max_concurrency must be at least 1, got {max_concurrency!r}.")
        self._env = vf_env if isinstance(vf_env, VerifiersEnvironment) else VerifiersEnvironment(vf_env, name=name)
        self.vf_env = self._env.vf_env
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.thinking = thinking
        self.preserve_thinking = preserve_thinking
        self.max_concurrency = max_concurrency
        self.sampling_args = dict(sampling_args or {})
        self.client_factory = client_factory

    def _rollout_method(self) -> Callable[..., Any]:
        for attr in ("a_rollout", "rollout"):
            fn = getattr(self.vf_env, attr, None)
            if callable(fn):
                return cast(Callable[..., Any], fn)
        raise NotImplementedError(
            f"verifiers environment {self._env.name!r} exposes neither rollout() nor a_rollout()."
        )

    def _run_one(
        self,
        endpoint: TrainerEndpoint | Any,
        rollout_fn: Callable[..., Any],
        is_async: bool,
        model_id: str,
        api_key: str,
        sampling_args: Mapping[str, Any],
        task_index: int,
        task: Task,
        sample_index: int,
    ) -> Trajectory:
        rollout_id = f"vf_{uuid.uuid4().hex[:16]}"
        session_id = rollout_id
        headers: dict[str, str] = {"X-Grad-Session": session_id}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        prompt_msgs = task.prompt_messages()
        info = dict(task.metadata)
        if task.seed and "seed" not in info:
            info["seed"] = dict(task.seed)
        answer = task.expected_output if task.expected_output is not None else ""
        task_name = task.id or self._env.name
        state: dict[str, Any] = {
            "prompt": prompt_msgs,
            "completion": [],
            "answer": answer,
            "info": info,
            "task": task_name,
            "rollout_id": rollout_id,
            "example_id": task_index,
            "turn": 0,
        }
        rollout_input: dict[str, Any] = {
            "prompt": prompt_msgs,
            "answer": answer,
            "task": task_name,
            "info": info,
            "example_id": task_index,
        }

        openai_url = str(getattr(endpoint, "openai_base_url", None) or getattr(endpoint, "openai_url", ""))
        client = _make_proxy_client(
            openai_url,
            api_key,
            headers,
            is_async=is_async,
            client_factory=self.client_factory,
        )
        available: dict[str, Any] = {
            "client": client,
            "openai_client": client,
            "model": model_id,
            "base_url": openai_url,
            "openai_url": openai_url,
            "api_key": api_key,
            "prompt": prompt_msgs,
            "messages": prompt_msgs,
            "answer": answer,
            "task": task_name,
            "info": info,
            "state": state,
            "input": rollout_input,
            "example_id": task_index,
            "rollout_id": rollout_id,
            "sampling_args": dict(sampling_args),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "headers": dict(headers),
            "session_id": session_id,
        }
        reset_done = False
        try:
            raw_result = _invoke_kw(rollout_fn, available)
            _merge_rollout_result(raw_result, state)

            captured = endpoint.trajectories(session_id)
            endpoint.clear_sessions(session_id)
            reset_done = True
            if captured:
                traj = captured[-1]
            else:
                traj = Trajectory(
                    messages=prompt_msgs + list(state.get("completion") or []),
                    finish_reason="error",
                    error="verifiers rollout made no endpoint requests",
                )

            traj.task_id = task.id or f"vf_{task_index}"
            traj.task_index = task_index
            traj.sample_index = sample_index
            traj.rollout_id = rollout_id
            traj.expected_output = task.expected_output
            traj.metadata = {**traj.metadata, **info}

            if not state.get("completion"):
                _, inferred_comp = _split_trajectory_messages(traj, prompt_msgs)
                state["completion"] = inferred_comp
            self._env._remember_state(rollout_id, state)

            if not traj.failed:
                if self._env._has_per_rollout_scoring:
                    handle = _VerifiersHandle(state=state, task=task, completion=list(state["completion"]))
                    try:
                        raw_scores = self._env.evaluate(handle, traj)
                    except NotImplementedError:
                        if state.get("reward") is not None:
                            reward_val = _coerce_score(state["reward"])
                            traj.scores = {"reward": reward_val}
                            traj.reward = reward_val
                        else:
                            raise
                    else:
                        if isinstance(raw_scores, Mapping):
                            traj.scores = {str(k): _coerce_score(v) for k, v in raw_scores.items()}
                        else:
                            traj.scores = {"reward": _coerce_score(raw_scores)}
                        rubric_for_combine: Any = (
                            self._env.rubric
                            if self._env.rubric is not None
                            else [{"name": name, "weight": 1.0} for name in traj.scores]
                        )
                        traj.reward = combine(rubric_for_combine, traj.scores)
                else:
                    traj.scores = {}
                    traj.reward = 0.0
            return traj
        except Exception as exc:
            return Trajectory(
                messages=prompt_msgs,
                finish_reason="error",
                error=f"{type(exc).__name__}: {exc}",
                task_id=task.id or f"vf_{task_index}",
                task_index=task_index,
                sample_index=sample_index,
                rollout_id=rollout_id,
                expected_output=task.expected_output,
                metadata=info,
            )
        finally:
            if not reset_done:
                with contextlib.suppress(Exception):
                    endpoint.clear_sessions(session_id)
            _close_proxy_client(client)

    def run(
        self,
        snapshot: Any,
        tasks: Any = None,
        *,
        group_size: int = 1,
    ) -> list[list[Trajectory]]:
        """Execute ``group_size`` rollouts per task through ``snapshot``'s server-side endpoint and return grouped trajectories."""
        if isinstance(group_size, bool) or group_size < 1:
            raise ValueError(f"group_size must be at least 1, got {group_size!r}.")
        raw_tasks = self._env.tasks if tasks is None else tasks
        task_list = _tasks_from_dataset(raw_tasks)
        if not task_list:
            raise ValueError("Pass non-empty tasks= (Task objects or verifiers dataset rows), or set dataset on vf_env.")

        rollout_fn = self._rollout_method()
        is_async = _is_async_callable(rollout_fn)

        endpoint_fn = getattr(snapshot, "endpoint", None)
        if isinstance(snapshot, TrainerEndpoint):
            endpoint_ctx: Any = contextlib.nullcontext(snapshot)
        elif callable(endpoint_fn):
            endpoint_ctx = endpoint_fn(
                thinking=self.thinking,
                preserve_thinking=self.preserve_thinking,
            )
        else:
            raise TypeError(
                f"Expected a grad.Snapshot, grad.Trainer, grad.SamplingClient, or grad.TrainerEndpoint, got {type(snapshot).__name__}."
            )

        work = [(t_idx, s_idx) for t_idx in range(len(task_list)) for s_idx in range(group_size)]
        results: dict[tuple[int, int], Trajectory] = {}

        with endpoint_ctx as endpoint:
            trainer_obj = getattr(endpoint, "trainer", None) or getattr(snapshot, "trainer", snapshot)
            model_id = self.model or str(getattr(trainer_obj, "model", None) or getattr(snapshot, "model", None) or "grad")
            api_key = str(getattr(endpoint, "api_key", "") or "")
            sampling_args: dict[str, Any] = {
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                **self.sampling_args,
            }

            if self.max_concurrency > 1 and len(work) > 1:
                workers = min(self.max_concurrency, len(work))
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
                try:
                    fut_map = {
                        pool.submit(
                            self._run_one,
                            endpoint,
                            rollout_fn,
                            is_async,
                            model_id,
                            api_key,
                            sampling_args,
                            t_idx,
                            task_list[t_idx],
                            s_idx,
                        ): (t_idx, s_idx)
                        for t_idx, s_idx in work
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        results[fut_map[fut]] = fut.result()
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)
            else:
                for t_idx, s_idx in work:
                    results[(t_idx, s_idx)] = self._run_one(
                        endpoint,
                        rollout_fn,
                        is_async,
                        model_id,
                        api_key,
                        sampling_args,
                        t_idx,
                        task_list[t_idx],
                        s_idx,
                    )

        groups: list[list[Trajectory]] = []
        for t_idx, task in enumerate(task_list):
            group = [results[(t_idx, s_idx)] for s_idx in range(group_size)]
            if self._env.rubric is not None and self._env.rubric.group_scorers:
                self._env.rubric.score_group(group, task=task, where=f"task {task.id or t_idx}")
            groups.append(group)
        return groups


def run_verifiers_via_proxy(
    vf_env: Any,
    snapshot: Any,
    tasks: Any = None,
    *,
    group_size: int = 1,
    model: str | None = None,
    name: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 1.0,
    top_p: float = 1.0,
    thinking: Any = "auto",
    preserve_thinking: bool = False,
    max_concurrency: int = 8,
    sampling_args: Mapping[str, Any] | None = None,
    client_factory: Callable[[str, str, dict[str, str]], Any] | None = None,
) -> list[list[Trajectory]]:
    """Run a custom ``verifiers.v1`` ``rollout()`` / ``a_rollout()`` loop against a server-side :class:`grad.TrainerEndpoint`.

    Accepts a raw ``verifiers.v1`` environment or a :class:`VerifiersEnvironment`, plus a
    :class:`grad.Snapshot`, :class:`grad.Trainer`, or :class:`grad.SamplingClient`. Captures
    exact token-aligned :class:`grad.Trajectory` objects and scores them with both per-rollout
    and group-level rubrics so the returned groups work directly with :func:`grad.with_advantages`
    and ``trainer.forward_backward(...)``.
    """
    runner = VerifiersProxyRunner(
        vf_env,
        name=name,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        thinking=thinking,
        preserve_thinking=preserve_thinking,
        max_concurrency=max_concurrency,
        sampling_args=sampling_args,
        client_factory=client_factory,
    )
    return runner.run(snapshot, tasks=tasks, group_size=group_size)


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

    Requires ``verifiers>=0.4.0`` (the v1 API); raises ``ImportError`` if uninstalled or
    ``RuntimeError`` if legacy ``verifiers`` v0 (``<0.4.0``) or an incompatible ``verifiers.v1``
    is detected. Newer versions (``>=0.5.0``) with a compatible ``verifiers.v1`` emit a warning
    and proceed.
    """
    return VerifiersEnvironment(
        vf_env,
        name=name,
        max_turns=max_turns,
        tasks=tasks,
        system_prompt=system_prompt,
        version=version,
    )
