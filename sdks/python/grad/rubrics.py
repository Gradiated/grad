"""Rubrics: weighted combinations of ``Judge`` (LLM-as-judge), built-in ``validators`` and
Python ``Scorer`` functions.

Where each item runs:

* ``Judge`` runs on the server during evaluations (agent evals too, over the posted
  trajectories). Training rewards have no judge: ``rollout_groups`` refuses one.
* ``validators.*`` run on the server in single-turn evals and in your process for
  environment rollouts (the same code, so the same score).
* ``Scorer(name, fn=your_function)`` runs **in your Python process** (``runtime="local"``;
  there is no sandbox). A single-turn eval waits in ``awaiting_scores`` and ``ev.wait()``
  pulls the model outputs, calls your function and posts the scores.
* ``StatefulScorer(name, fn=f(traj, handle))`` scores an environment rollout against the
  environment's live state (its handle); it is only usable inside an ``Environment`` rubric.
* ``GroupScorer(fn, name=..., weight=1.0)`` scores a task's whole rollout group together
  (``fn(trajectories)`` or ``fn(task, trajectories)``, sync or ``async def``) once all
  rollouts for that task finish, in both training rollouts and agent evals.

A rubric's one number is :func:`combine`: the weighted mean of the item scores (a missing
score counts as 0), rounded to 4 decimals exactly as the server does. It is the training
reward of a rollout and the score an eval aggregates.
"""

from __future__ import annotations

import decimal
import functools
import importlib.metadata
import inspect
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

from . import _aio
from ._errors import NotAvailableInV0Error, ScorerError
from ._models import AttrDict
from .records import Trajectory
from .validators import Validator

__all__ = ["GroupScorer", "Judge", "Rubric", "Scorer", "StatefulScorer", "coerce_rubric", "combine", "model_ref"]

_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(?:(==|>=|<=|~=|!=|>|<)\s*([^\s;,]+))?")


def model_ref(model: Any) -> str:
    """A model id string from a str, an :class:`grad.Artifact` (``name@version``) or a :class:`grad.Model`."""
    if isinstance(model, str):
        return model
    ref = getattr(model, "ref", None) or getattr(model, "id", None)
    if isinstance(ref, str) and ref:
        return ref
    raise TypeError(f"Expected a model id string or an Artifact/Model object, got {type(model).__name__}.")


def _check_name(name: Any, what: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"{what} name must match [A-Za-z0-9_.:-]{{1,80}}, got {name!r}.")
    return name


def _check_weight(weight: Any, what: str) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"{what} weight must be a finite number > 0, got {weight!r}.")
    return float(weight)


def _check_requirements(kind: str, name: str, requirements: Sequence[str]) -> None:
    for req in requirements:
        match = _REQ_RE.match(req)
        if not match:
            raise ScorerError(f"{kind} '{name}': cannot parse requirement {req!r}.")
        dist, op, version = match.groups()
        try:
            installed = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            raise ScorerError(
                f"{kind} '{name}' requires {req!r}, which is not installed in this Python "
                f"environment. Python scorers run locally in v0: `pip install '{req}'`."
            ) from None
        if op == "==" and version is not None and installed != version:
            raise ScorerError(f"{kind} '{name}' requires {req!r} but {dist} {installed} is installed.")


def _as_score(value: Any, name: str, where: str) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ScorerError(f"Scorer '{name}' returned {value!r} for {where}; return a float in [0, 1] (or a bool).")
    if not 0.0 <= float(value) <= 1.0:
        raise ScorerError(f"Scorer '{name}' returned {value} for {where}; scores must be in [0, 1].")
    return float(value)


@dataclass(frozen=True)
class Judge:
    """An LLM-as-judge rubric item. ``model`` is required: there is no default that could change under you.

    ``model`` may be a catalog id or an :class:`grad.Artifact` (e.g. a trained reward model).
    The judge sees the conversation, the response and any reference answer, and replies
    with a score in [0, 1] following ``prompt``.
    """

    model: Any
    prompt: str | None = None
    name: str = "judge"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.model is None or (isinstance(self.model, str) and not self.model.strip()):
            raise ValueError("Judge requires an explicit model, e.g. Judge(model='qwen/qwen3-32b', prompt=...).")
        object.__setattr__(self, "model", model_ref(self.model).strip())
        if len(self.model) > 160:
            raise ValueError("Judge model ids are limited to 160 characters.")
        _check_name(self.name, "Judge")
        object.__setattr__(self, "weight", _check_weight(self.weight, f"Judge '{self.name}'"))
        if self.prompt is not None and len(self.prompt) > 8000:
            raise ValueError(f"Judge '{self.name}' prompt is {len(self.prompt)} characters; the limit is 8000.")

    def with_weight(self, weight: float) -> Judge:
        """A copy with another weight."""
        return Judge(model=self.model, prompt=self.prompt, name=self.name, weight=weight)

    def to_wire_item(self) -> dict[str, Any]:
        """The ``EvalRubricItem`` sent to the server."""
        item: dict[str, Any] = {"name": self.name, "kind": "judge", "model": self.model, "weight": self.weight}
        if self.prompt:
            item["prompt"] = self.prompt
        return item


class Scorer:
    """A named, weighted rubric check: a built-in validator or your own Python function.

    ``fn`` receives a :class:`grad.Trajectory` (``traj.text`` is the answer, ``traj.metadata``
    and ``traj.expected_output`` the record's fields) and returns a float in [0, 1] (a bool
    is read as 1.0/0.0). With a built-in validator (``fn=validators.JSON()``) the check runs
    on the server; with a function it runs locally (``runtime="local"``, the v0 default).

    ``requirements`` are checked against the packages installed locally before an eval
    starts; ``network`` is accepted for forward compatibility (local functions can always
    reach the network).
    """

    def __init__(
        self,
        name: str,
        fn: Callable[[Trajectory], float | bool] | Validator | None = None,
        *,
        weight: float = 1.0,
        requirements: Sequence[str] | None = None,
        network: bool = False,
        runtime: str | None = None,
    ) -> None:
        self.name = _check_name(name, "Scorer")
        if fn is None:
            raise ValueError(f"Scorer '{name}' needs fn= (a function of the trajectory, or a validators.* check).")
        if not callable(fn):
            raise TypeError(f"Scorer '{name}' fn must be callable, got {type(fn).__name__}.")
        self.fn = fn
        self.weight = _check_weight(weight, f"Scorer '{name}'")
        self.requirements = [str(r) for r in (requirements or [])]
        self.network = bool(network)
        if isinstance(fn, Validator):
            if runtime not in (None, "server"):
                raise ValueError(f"Scorer '{name}' wraps a built-in validator, which always runs on the server.")
            self.runtime = "server"
        else:
            if runtime not in (None, "local"):
                raise NotAvailableInV0Error(
                    f"Scorer(runtime={runtime!r})",
                    "there is no managed sandbox in v0; Python scorers run in your process.",
                    alternative='Leave runtime unset (or "local").',
                )
            self.runtime = "local"

    @property
    def is_local(self) -> bool:
        """True when the function runs in this process (not a built-in validator)."""
        return self.runtime == "local"

    def with_weight(self, weight: float) -> Scorer:
        """A copy with another weight."""
        return Scorer(
            self.name,
            self.fn,
            weight=weight,
            requirements=self.requirements,
            network=self.network,
            runtime=None if self.runtime == "server" else self.runtime,
        )

    def to_wire_item(self) -> dict[str, Any]:
        """The ``EvalRubricItem`` sent to the server."""
        if isinstance(self.fn, Validator):
            return self.fn.to_wire_item(self.name, self.weight)
        return {"name": self.name, "kind": "code", "runtime": "local", "weight": self.weight}

    def check_requirements(self) -> None:
        """Raise :class:`grad.ScorerError` when a declared requirement is not installed locally."""
        _check_requirements("Scorer", self.name, self.requirements)

    def score(self, traj: Trajectory | str, *, where: str = "a sample") -> float:
        """Run the check locally and return a score in [0, 1]."""
        if isinstance(traj, str):
            traj = Trajectory(messages=[{"role": "assistant", "content": traj}])
        try:
            value = self.fn(traj)
        except ScorerError:
            raise
        except Exception as exc:
            raise ScorerError(f"Scorer '{self.name}' raised {type(exc).__name__}: {exc} (on {where}).") from exc
        return _as_score(value, self.name, where)

    def __repr__(self) -> str:
        fn = self.fn if isinstance(self.fn, Validator) else getattr(self.fn, "__name__", "fn")
        return f"Scorer({self.name!r}, fn={fn}, weight={self.weight})"


class StatefulScorer:
    """Scores an environment rollout from its live state: ``fn(traj, handle) -> float``.

    Usable in an :class:`grad.Environment` rubric: it runs in your process during rollouts
    and agent evals (``client.evals.create(env=...)``), before the handle is torn down.
    """

    def __init__(
        self,
        name: str,
        fn: Callable[[Trajectory, Any], float | bool],
        *,
        weight: float = 1.0,
        requirements: Sequence[str] | None = None,
    ) -> None:
        self.name = _check_name(name, "StatefulScorer")
        if not callable(fn):
            raise TypeError(f"StatefulScorer '{name}' fn must be callable.")
        self.fn = fn
        self.weight = _check_weight(weight, f"StatefulScorer '{name}'")
        self.requirements = [str(r) for r in (requirements or [])]

    is_local = True

    def with_weight(self, weight: float) -> StatefulScorer:
        """A copy with another weight."""
        return StatefulScorer(self.name, self.fn, weight=weight, requirements=self.requirements)

    def to_wire_item(self) -> dict[str, Any]:
        """The ``EvalRubricItem`` of an agent eval: a local code item (the SDK posts its scores)."""
        return {"name": self.name, "kind": "code", "runtime": "local", "weight": self.weight}

    def check_requirements(self) -> None:
        """Raise :class:`grad.ScorerError` when a declared requirement is not installed locally."""
        _check_requirements("StatefulScorer", self.name, self.requirements)

    def score(self, traj: Trajectory, handle: Any, *, where: str = "a rollout") -> float:
        """Run the check against ``handle`` and return a score in [0, 1]."""
        try:
            value = self.fn(traj, handle)
        except ScorerError:
            raise
        except Exception as exc:
            raise ScorerError(f"StatefulScorer '{self.name}' raised {type(exc).__name__}: {exc} (on {where}).") from exc
        return _as_score(value, self.name, where)

    def __repr__(self) -> str:
        return f"StatefulScorer({self.name!r}, weight={self.weight})"


def _as_group_score(value: Any, name: str, index: int, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ScorerError(f"GroupScorer '{name}' returned {value!r} at index {index} for {where}; return finite floats (or None).")
    return float(value)


def _task_mapping(task: Any, record: Mapping[str, Any] | None = None) -> AttrDict:
    """Build a mapping with attribute access for 2-arg ``GroupScorer(task, trajectories)``."""
    if isinstance(task, Mapping) and record is None:
        return task if isinstance(task, AttrDict) else AttrDict(task)
    out: dict[str, Any] = dict(record) if record is not None else {}
    if isinstance(task, Mapping):
        out.update(task)
    elif task is not None:
        out.update(
            {
                "id": getattr(task, "id", None),
                "prompt": getattr(task, "prompt", None),
                "messages": getattr(task, "messages", None),
                "expected_output": getattr(task, "expected_output", None),
                "seed": dict(getattr(task, "seed", None) or {}),
                "metadata": dict(getattr(task, "metadata", None) or {}),
                "max_turns": getattr(task, "max_turns", None),
            }
        )
    return AttrDict(out)


def _infer_callable_name(fn: Callable[..., Any]) -> str:
    cur: Any = fn
    while isinstance(cur, functools.partial):
        cur = cur.func
    name = getattr(cur, "__name__", "")
    return name if isinstance(name, str) else ""


def _takes_task(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    req_kw = [
        p.name
        for p in sig.parameters.values()
        if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty
    ]
    if req_kw:
        raise ValueError(
            f"GroupScorer '{name}' fn has required keyword-only argument(s) {', '.join(req_kw)}; "
            "bind them with functools.partial or give them defaults."
        )
    pos = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    required = [p for p in pos if p.default is inspect.Parameter.empty]
    if len(required) > 2:
        raise ValueError(
            f"GroupScorer '{name}' fn takes {len(required)} required positional arguments; expected fn(trajectories) or fn(task, trajectories)."
        )
    if not pos and not has_varargs:
        raise ValueError(f"GroupScorer '{name}' fn takes no positional arguments; expected fn(trajectories) or fn(task, trajectories).")
    if len(required) == 2:
        return True
    if len(pos) >= 2 and pos[0].name == "task" and pos[1].name in ("trajectories", "trajs", "group"):
        return True
    return False


class GroupScorer:
    """Scores a task's whole rollout group together (diversity, relative ranking, consensus).

    ``fn`` takes either ``(trajectories,)`` or ``(task, trajectories)`` (sync ``def`` or
    ``async def``, detected from its signature) and returns one finite float (or ``None``,
    treated as 0 by :func:`combine`) per trajectory. In ``rollout_groups`` /
    ``iter_rollout_groups`` and agent evals (``client.evals.create(env=...)``), it runs once
    all rollouts for a task complete, receiving only non-error trajectories (skipped when all
    failed), merges each returned score under ``name`` into ``traj.scores`` and recomputes
    ``traj.reward = combine(rubric, traj.scores)``.
    """

    is_local = True

    @overload
    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        weight: float = 1.0,
        /,
        *,
        requirements: Sequence[str] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        name: str,
        /,
        *,
        fn: Callable[..., Any],
        weight: float = 1.0,
        requirements: Sequence[str] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        fn: Callable[..., Any],
        name: str | None = None,
        weight: float = 1.0,
        /,
        *,
        requirements: Sequence[str] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        fn: Callable[..., Any],
        /,
        *,
        name: str | None = None,
        weight: float = 1.0,
        requirements: Sequence[str] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        name: str | None = None,
        fn: Callable[..., Any],
        weight: float = 1.0,
        requirements: Sequence[str] | None = None,
    ) -> None: ...

    def __init__(
        self,
        name_or_fn: str | Callable[..., Any] | None = None,
        fn_or_name: Callable[..., Any] | str | None = None,
        weight: float = 1.0,
        *,
        name: str | None = None,
        fn: Callable[..., Any] | None = None,
        requirements: Sequence[str] | None = None,
    ) -> None:
        resolved_name: str | None = name
        resolved_fn: Any = fn
        if name_or_fn is not None:
            if isinstance(name_or_fn, str):
                if resolved_name is not None:
                    raise TypeError("GroupScorer got multiple values for argument 'name'.")
                resolved_name = name_or_fn
                if fn_or_name is not None:
                    if resolved_fn is not None:
                        raise TypeError("GroupScorer got multiple values for argument 'fn'.")
                    resolved_fn = fn_or_name
            elif callable(name_or_fn):
                if resolved_fn is not None:
                    raise TypeError("GroupScorer got multiple values for argument 'fn'.")
                resolved_fn = name_or_fn
                if fn_or_name is not None:
                    if not isinstance(fn_or_name, str):
                        raise TypeError(f"GroupScorer name must be a str, got {type(fn_or_name).__name__}.")
                    if resolved_name is not None:
                        raise TypeError("GroupScorer got multiple values for argument 'name'.")
                    resolved_name = fn_or_name
            else:
                raise TypeError(f"GroupScorer fn must be callable, got {type(name_or_fn).__name__}.")
        elif fn_or_name is not None:
            raise TypeError("GroupScorer cannot receive a second positional argument without a first.")

        if resolved_fn is None:
            label = f" '{resolved_name}'" if resolved_name else ""
            raise ValueError(f"GroupScorer{label} needs fn= (a callable taking (trajectories) or (task, trajectories)).")
        if not callable(resolved_fn):
            raise TypeError(f"GroupScorer fn must be callable, got {type(resolved_fn).__name__}.")
        if resolved_name is None:
            inferred = _infer_callable_name(resolved_fn)
            if not _NAME_RE.match(inferred):
                raise ValueError(f"GroupScorer could not infer a valid name from {resolved_fn!r}; pass name=... explicitly.")
            resolved_name = inferred
        self.name = _check_name(resolved_name, "GroupScorer")
        self.fn = resolved_fn
        self.weight = _check_weight(weight, f"GroupScorer '{self.name}'")
        self.requirements = [str(r) for r in (requirements or [])]
        self._takes_task = _takes_task(resolved_fn, self.name)

    def with_weight(self, weight: float) -> GroupScorer:
        """A copy with another weight."""
        return GroupScorer(self.name, fn=self.fn, weight=weight, requirements=self.requirements)

    def to_wire_item(self) -> dict[str, Any]:
        """The ``EvalRubricItem`` of an agent eval: a local code item (the SDK posts its scores)."""
        return {"name": self.name, "kind": "code", "runtime": "local", "weight": self.weight}

    def check_requirements(self) -> None:
        """Raise :class:`grad.ScorerError` when a declared requirement is not installed locally."""
        _check_requirements("GroupScorer", self.name, self.requirements)

    def score(
        self,
        trajectories: Sequence[Trajectory],
        *,
        task: Any = None,
        record: Mapping[str, Any] | None = None,
        where: str = "a rollout group",
    ) -> list[float | None]:
        """Run the group scorer on ``trajectories`` and return one score per trajectory."""
        trajs = list(trajectories)
        try:
            raw = self.fn(_task_mapping(task, record), trajs) if self._takes_task else self.fn(trajs)
            raw = _aio.resolve(raw)
        except ScorerError:
            raise
        except Exception as exc:
            raise ScorerError(f"GroupScorer '{self.name}' raised {type(exc).__name__}: {exc} (on {where}).") from exc
        if isinstance(raw, (str, bytes, bytearray, Mapping)):
            raise ScorerError(f"GroupScorer '{self.name}' returned {type(raw).__name__} for {where}; return a sequence of {len(trajs)} floats.")
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if not isinstance(raw, Sequence):
            raise ScorerError(f"GroupScorer '{self.name}' returned {type(raw).__name__} for {where}; return a sequence of {len(trajs)} floats.")
        if len(raw) != len(trajs):
            raise ScorerError(f"GroupScorer '{self.name}' returned {len(raw)} scores for {len(trajs)} trajectories (on {where}).")
        return [_as_group_score(val, self.name, i, where) for i, val in enumerate(raw)]

    def __repr__(self) -> str:
        fn = getattr(self.fn, "__name__", "fn")
        return f"GroupScorer({self.name!r}, fn={fn}, weight={self.weight})"


RubricItem = Judge | Scorer | StatefulScorer | GroupScorer


def _coerce_item(item: Any, index: int) -> RubricItem:
    if isinstance(item, (Judge, Scorer, StatefulScorer, GroupScorer)):
        return item
    if isinstance(item, tuple) and len(item) == 2:
        inner, weight = item
        return _coerce_item(inner, index).with_weight(weight)
    if isinstance(item, Validator):
        return Scorer(str(item.to_wire_item()["name"]), fn=item)
    if isinstance(item, Mapping):
        raise TypeError("Rubric items must be Judge/Scorer objects; pass wire dicts as rubric=[...] directly to evals.")
    if callable(item):
        name = getattr(item, "__name__", "") or f"scorer_{index}"
        if not _NAME_RE.match(name):
            name = f"scorer_{index}"
        return Scorer(name, fn=item)
    raise TypeError(f"Rubric item {index} must be a Judge, Scorer, validator or function; got {type(item).__name__}.")


class Rubric:
    """A weighted combination of checks; the overall score is the weighted mean.

    Items may be ``Judge``, ``Scorer``, ``StatefulScorer``, a ``validators.*`` check, a plain
    function (named after the function) or an ``(item, weight)`` tuple.
    """

    def __init__(self, items: Sequence[Any]) -> None:
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            items = [items]
        if not items:
            raise ValueError("Rubric needs at least one item.")
        if len(items) > 32:
            raise ValueError(f"Rubric has {len(items)} items; the limit is 32.")
        self.items: list[RubricItem] = [_coerce_item(item, i) for i, item in enumerate(items)]
        names = [item.name for item in self.items]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"Rubric item names must be unique; duplicated: {', '.join(dupes)}.")

    @property
    def entries(self) -> list[RubricItem]:
        """Alias of ``items``."""
        return self.items

    @property
    def local_scorers(self) -> dict[str, Scorer]:
        """The Python-function scorers that run in this process, by name."""
        return {item.name: item for item in self.items if isinstance(item, Scorer) and item.is_local}

    @property
    def judges(self) -> list[Judge]:
        """The ``Judge`` items."""
        return [item for item in self.items if isinstance(item, Judge)]

    @property
    def group_scorers(self) -> list[GroupScorer]:
        """The ``GroupScorer`` items."""
        return [item for item in self.items if isinstance(item, GroupScorer)]

    def to_wire_items(self) -> list[dict[str, Any]]:
        """``EvalRubricItem`` dicts for the server."""
        return [item.to_wire_item() for item in self.items]

    def check_requirements(self) -> None:
        """Verify every local scorer's (including stateful and group scorers') declared requirements are installed."""
        for item in self.items:
            check = getattr(item, "check_requirements", None)
            if callable(check):
                check()

    def dry_run(self, sample: Mapping[str, Any] | Trajectory) -> dict[str, float]:
        """Run each local scorer once on a sample record so a broken function fails before any spend."""
        traj = sample if isinstance(sample, Trajectory) else Trajectory.from_record(sample)
        self.check_requirements()
        return {name: s.score(traj, where="a sample record (dry run)") for name, s in self.local_scorers.items()}

    def score_local(self, traj: Trajectory, handle: Any = None, *, skip_judges: bool = False) -> dict[str, float]:
        """Score every per-trajectory non-judge item in this process (environment rollouts).
        ``GroupScorer`` items are skipped here (they run once a task's whole group finishes via
        :meth:`score_group`). A ``Judge`` raises unless ``skip_judges`` (agent evals, where the
        server runs it over the trajectory)."""
        out: dict[str, float] = {}
        for item in self.items:
            if isinstance(item, Judge):
                if skip_judges:
                    continue
                raise NotAvailableInV0Error(
                    f"Judge '{item.name}' in a training reward",
                    "judges run on the server, over the posted trajectories of an agent eval; a training "
                    "rollout's reward is computed in your process.",
                    alternative="Score rollouts with a Scorer, StatefulScorer, GroupScorer or validator; keep the Judge for evals.",
                )
            if isinstance(item, GroupScorer):
                continue
            if isinstance(item, StatefulScorer):
                out[item.name] = item.score(traj, handle)
            elif isinstance(item.fn, Validator):
                out[item.name] = _as_score(item.fn(traj), item.name, "a rollout")
            else:
                out[item.name] = item.score(traj, where="a rollout")
        return out

    def score_group(
        self,
        trajectories: Sequence[Trajectory],
        *,
        task: Any = None,
        record: Mapping[str, Any] | None = None,
        where: str = "a rollout group",
    ) -> None:
        """Run every :class:`GroupScorer` on the non-error trajectories in ``trajectories``,
        merge their scores into ``traj.scores``, and recompute ``traj.reward = combine(self, traj.scores)``.
        Error and timeout trajectories are excluded and left untouched; if none succeeded, every
        ``GroupScorer`` is skipped."""
        if not self.group_scorers:
            return
        ok = [t for t in trajectories if not t.failed]
        if not ok:
            return
        for scorer in self.group_scorers:
            values = scorer.score(ok, task=task, record=record, where=where)
            for traj, val in zip(ok, values):
                if val is None:
                    traj.scores.pop(scorer.name, None)
                else:
                    traj.scores[scorer.name] = val
        for traj in ok:
            traj.reward = combine(self, traj.scores)

    def overall(self, scores: Mapping[str, float]) -> float:
        """:func:`combine` of ``scores`` with this rubric."""
        return combine(self, scores)

    def __repr__(self) -> str:
        return f"Rubric({self.items!r})"


def coerce_rubric(rubric: Any) -> Rubric:
    """Accept a ``Rubric``, a single item, or a list of items."""
    if isinstance(rubric, Rubric):
        return rubric
    if isinstance(rubric, (list, tuple)) and not (len(rubric) == 2 and isinstance(rubric[1], (int, float)) and not isinstance(rubric[1], bool)):
        return Rubric(list(rubric))
    return Rubric([rubric])


_FOUR_PLACES = decimal.Decimal("0.0001")


def combine(rubric: Any, scores: Mapping[str, float | None]) -> float:
    """The one score of a rubric: the weighted mean of ``scores`` over its items, a missing or
    ``None`` score counting as 0, rounded to 4 decimals. It equals the server's ``combineScores``
    bit for bit (JavaScript's ``toFixed(4)``: the exact binary value rounded half away from zero),
    so a rollout's training reward is the number an eval of the same scores aggregates.

    ``rubric`` is a :class:`Rubric`, its items, or wire items (``{"name", "weight"}`` dicts).
    """
    items = rubric.items if isinstance(rubric, Rubric) else list(rubric)
    weighted = 0.0
    total = 0.0
    for item in items:
        if isinstance(item, Mapping):
            name = item["name"]
            weight = item.get("weight", 1.0)
        else:
            name, weight = item.name, item.weight
        raw = scores.get(name)
        weighted += float(0.0 if raw is None else raw) * float(weight)
        total += float(weight)
    if not total > 0:
        return 0.0
    return float(decimal.Decimal(weighted / total).quantize(_FOUR_PLACES, rounding=decimal.ROUND_HALF_UP))
