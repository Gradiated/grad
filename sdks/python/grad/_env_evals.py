"""Agent evals: an eval in mode ``env`` whose rollouts run on your machine.

    ev = client.evals.create(env=env, dataset="calc-200", models=[policies.OpenAI("base", base_url=URL),
                             policies.OpenAI("calc-agent@3", base_url=URL)], baseline="base", samples=3,
                             gate=grad.Gate(max_drop=0.02), idempotency_key=os.environ.get("GITHUB_RUN_ID"))
    ev.wait()        # runs models x tasks x samples rollouts, posts outputs, completes, waits for judges
    ev.gate.passed

The server stores the outputs and trajectories, runs the rubric's ``Judge`` items over the
trajectories, and aggregates with the same code as every eval (confidence intervals, pass@k,
paired difference against the baseline) and evaluates the gate. Every non-judge score is
computed here, on the trajectory, before the environment's handle is torn down.

A re-run with the same ``idempotency_key`` (CI: ``$GITHUB_RUN_ID``) gets the same eval back and
runs only the cells it has no output for, so a crashed or cancelled job resumes.
"""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import json
import math
import time
import uuid
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, time as datetime_time
from decimal import Decimal
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Literal

from . import _helpers as h
from ._errors import GradError
from ._generated.client import LIST_EVAL_OUTPUTS_LIMIT_MAX
from ._rollouts import run_rollouts, tasks_of
from .policies import OpenAI, check_policies, label_of
from .recipes import _reasoning_effort, _thinking
from .records import Task, Trajectory
from .rubrics import Rubric

if TYPE_CHECKING:
    from ._models import Eval
    from .client import Grad
    from .environments import Environment

__all__ = ["EXIT_ERROR_RATE", "EXIT_REGRESSION", "Gate", "GateResult", "create_env_eval", "resume_env_eval"]

#: ``grad eval`` exit codes: a gated model regressed; more rollouts failed than ``max_error_rate``.
EXIT_REGRESSION = 8
EXIT_ERROR_RATE = 9
#: Outputs per ``POST /v1/evals/{id}/outputs``, and the longest a finished rollout waits to be posted.
OUTPUTS_PER_REQUEST = 256
FLUSH_S = 5.0


@dataclass(frozen=True)
class Gate:
    """Fail the eval (exit 8 in ``grad eval``) when a model regresses against the baseline.

    ``rule="significant"`` (the default): regressed when the paired difference's 95% CI upper
    bound is below ``-max_drop`` (few false alarms; requires at least 30 paired tasks).
    ``rule="delta"``: regressed when the point estimate is below ``-max_drop`` (works on any
    non-empty paired set). ``max_error_rate`` (client side, exit 9): more failed rollouts
    (environment errors, timeouts, policy errors) than this share is an infrastructure failure,
    not a regression.
    """

    max_drop: float = 0.0
    rule: str = "significant"
    max_error_rate: float = 0.05

    def __post_init__(self) -> None:
        if isinstance(self.max_drop, bool) or not isinstance(self.max_drop, (int, float)) or not math.isfinite(self.max_drop) or not 0.0 <= self.max_drop <= 1.0:
            raise ValueError(f"Gate max_drop must be in [0, 1], got {self.max_drop!r}.")
        if self.rule not in ("significant", "delta"):
            raise ValueError(f"Gate rule is 'significant' or 'delta', got {self.rule!r}.")
        if (
            isinstance(self.max_error_rate, bool)
            or not isinstance(self.max_error_rate, (int, float))
            or not math.isfinite(self.max_error_rate)
            or not 0.0 <= self.max_error_rate <= 1.0
        ):
            raise ValueError(f"Gate max_error_rate must be in [0, 1], got {self.max_error_rate!r}.")

    def to_wire(self) -> dict[str, Any]:
        """The eval's ``gate`` field (``max_error_rate`` is checked here, not on the server)."""
        return {"max_drop": self.max_drop, "rule": self.rule}


@dataclass(frozen=True)
class GateResult:
    """A finished eval's gate: ``passed`` (``None`` when nothing was gated), the ``regressed``
    models, ``paired_tasks`` and ``min_detectable_drop`` (the paired CI's half-width), plus the
    client-side ``error_rates`` per model and ``errored`` (models over ``max_error_rate``)."""

    passed: bool | None
    regressed: list[str]
    errored: list[str]
    error_rates: dict[str, float]
    paired_tasks: int | None = None
    min_detectable_drop: float | None = None
    max_drop: float = 0.0
    rule: str = "significant"
    max_error_rate: float = 0.05

    @property
    def exit_code(self) -> int:
        """0, ``EXIT_ERROR_RATE`` (9; checked first: a broken environment is not a regression) or ``EXIT_REGRESSION`` (8)."""
        if self.errored:
            return EXIT_ERROR_RATE
        if self.regressed or self.passed is False:
            return EXIT_REGRESSION
        return 0

    @classmethod
    def of(cls, ev: Eval, gate: Gate | None) -> GateResult:
        wire = dict(ev.raw.get("gate") or {})
        samples = max(1, int(ev.samples or 1))
        rates: dict[str, float] = {}
        for s in ev.summary:
            raw_rate = s.raw.get("error_rate") if isinstance(s.raw, Mapping) else None
            rates[s.model] = float(raw_rate) if isinstance(raw_rate, (int, float)) else (s.errors / max(1, s.tasks * samples))
        limit = gate.max_error_rate if gate is not None else 1.0
        return cls(
            passed=wire.get("passed"),
            regressed=list(wire.get("regressed") or []),
            errored=sorted(m for m, r in rates.items() if r > limit),
            error_rates=rates,
            paired_tasks=wire.get("paired_tasks"),
            min_detectable_drop=wire.get("min_detectable_drop"),
            max_drop=float(wire.get("max_drop", gate.max_drop if gate else 0.0)),
            rule=str(wire.get("rule", gate.rule if gate else "significant")),
            max_error_rate=limit,
        )


def _check_unique_labels(labels: Sequence[str]) -> list[str]:
    out = list(labels)
    dupes = sorted({x for x in out if out.count(x) > 1})
    if dupes:
        raise ValueError(f"Policy labels must be unique in an eval; duplicated: {', '.join(dupes)} (pass label= to tell them apart).")
    return out


def _policies(models: Any) -> tuple[list[Any], list[Any]]:
    """The policies, and the snapshots taken here of trainers/samplers (a fixed step for the whole eval; released after it)."""
    from .trainers import SamplingClient, Trainer

    items = [models] if not isinstance(models, (list, tuple)) else list(models)
    if not items:
        raise ValueError("An agent eval needs at least one policy in models=[...].")
    out, owned = [], []
    for m in items:
        if isinstance(m, str):
            raise TypeError(
                f"models=[{m!r}]: an agent eval's models are policies, not names: policies.OpenAI({m!r}, base_url=...), "
                "a Trainer, a SamplingClient, or trainer.snapshot()."
            )
        if isinstance(m, (Trainer, SamplingClient)):
            m = m.snapshot()
            owned.append(m)
        out.append(m)
    check_policies(out)
    _check_unique_labels([label_of(p) for p in out])
    return out, owned


def _check_thinking_policy(
    policies: Sequence[Any], mode: str | None, preserve: bool | None, *, pinned: bool
) -> None:
    for policy in policies:
        if isinstance(policy, OpenAI):
            policy.validate_eval_settings(thinking=mode, preserve_thinking=preserve, pinned=pinned)


def _stored_thinking(ev: Eval) -> tuple[str, bool] | None:
    """Apply the server's thinking_settings rules to legacy and current responses."""
    config = ev.raw.get("env")
    if not isinstance(config, Mapping):
        return None
    mode = config.get("thinking")
    preserve = config.get("preserve_thinking")
    if mode not in (None, "auto", "on", "off"):
        return None
    if preserve is not None and not isinstance(preserve, bool):
        return None
    if mode is None and preserve is None:
        return None
    return mode or "auto", preserve or False


_SettingsSource = Literal["pinned", "legacy", "missing"]


def _eval_thinking(
    ev: Eval, mode: str | None, preserve: bool | None, *, resume: bool = False
) -> tuple[str | None, bool | None, _SettingsSource]:
    saved = _stored_thinking(ev)
    if saved is None:
        if ev.raw.get("env") is not None:
            if resume:
                return mode, preserve, "legacy"
            return mode or "auto", preserve or False, "legacy"
        if resume and mode is None and preserve is None:
            raise ValueError(
                f"Eval {ev.id} response omitted env. Pass the original thinking and preserve_thinking options to resume."
            )
        # A missing env cannot distinguish a hidden pin from an older server.
        # Validate the submitted options and check the refreshed view at wait().
        return mode or "auto", preserve or False, "missing"
    saved_mode, saved_preserve = saved
    if mode is not None and mode != saved_mode:
        raise ValueError(f"Eval {ev.id} was created with thinking={saved_mode!r}.")
    if preserve is not None and preserve != saved_preserve:
        raise ValueError(f"Eval {ev.id} was created with preserve_thinking={saved_preserve!r}.")
    return saved_mode, saved_preserve, "pinned"


def _eval_effort(ev: Eval, requested: str | None, policies: Sequence[Any]) -> str | None:
    # Creation can also return an existing eval when an idempotency key is reused.
    config = ev.raw.get("env")
    saved = _reasoning_effort(config.get("reasoning_effort")) if isinstance(config, Mapping) else None
    if requested is not None and requested != saved:
        raise ValueError(f"Eval {ev.id} was created with reasoning_effort={saved!r}.")
    if saved is not None:
        for policy in policies:
            if isinstance(policy, OpenAI):
                extra = policy.extra_body or {}
                effective = extra.get("reasoning_effort", saved if policy.forward_reasoning_effort else None)
                if effective != saved:
                    warnings.warn(
                        f"OpenAI policy {policy.label!r} will not use the eval's reasoning_effort={saved!r}. "
                        "Set forward_reasoning_effort=True on compatible endpoints and check extra_body overrides.",
                        stacklevel=3,
                    )
    return saved


def _labels(policies: Sequence[Any]) -> list[str]:
    from .trainers import Snapshot

    out = []
    for p in policies:
        if isinstance(p, Snapshot):
            p.step  # noqa: B018 - waits until the snapshot is applied, so its label has its step
        out.append(label_of(p))
    return _check_unique_labels(out)


def _check_run_params(max_turns: int | None, max_concurrency: int, timeout_s: float) -> None:
    if max_turns is not None and (isinstance(max_turns, bool) or max_turns < 1):
        raise ValueError(f"max_turns must be at least 1, got {max_turns!r}.")
    if isinstance(max_concurrency, bool) or max_concurrency < 1:
        raise ValueError(f"max_concurrency must be at least 1, got {max_concurrency!r}.")
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or not timeout_s > 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s!r}.")


def _eval_tasks(client: Grad, dataset: str, version: int | None, limit: int | None) -> list[tuple[Task, dict[str, Any]]]:
    """The eval's tasks and their records: every record of the pinned version in order
    (``task_id`` falls back to ``task_<i+1>``, as the eval planner's does)."""
    out: list[tuple[Task, dict[str, Any]]] = []
    rec_limit = limit if limit is not None and limit >= 0 else None
    for i, record in enumerate(client.datasets.records(dataset, version=version, limit=rec_limit)):
        if limit is not None and i >= limit:
            break
        task = Task.from_dict(record, id=None if record.get("id") is not None else f"task_{i + 1}")
        out.append((task, record))
    return out


def _rubric(env: Environment[Any]) -> Rubric:
    if env.rubric is None:
        raise ValueError(
            f"{type(env).__name__} has no rubric: an agent eval posts its items' scores and aggregates with their weights. "
            "Pass rubric=Rubric([...]) to the environment."
        )
    return env.rubric


def dry_run(env: Environment[Any], task: Task) -> None:
    """Fail before any spend: requirements, tools, rubric, and setup/teardown on one task."""
    from . import _aio

    env.check_requirements()
    env.tools()
    methods: Any = env  # setup/teardown may be async def
    handle = _aio.resolve(methods.setup(task, "ro_dryrun"))
    _aio.resolve(methods.teardown(handle))


def _task_text(value: Any) -> str:
    # Never derive a retry key from an arbitrary repr (addresses, set order).
    if isinstance(value, (PurePath, date, datetime_time, uuid.UUID)):
        return str(value)
    if isinstance(value, Decimal) and value.is_finite():
        return str(value)
    raise TypeError(f"Unsupported task value of type {type(value).__name__}")


def _task_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # The decoder sees keys after JSON conversion, including 1 becoming "1".
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate object keys after conversion to JSON strings")
    return dict(sorted(obj.items()))


def create_env_eval(
    client: Grad,
    *,
    env: Environment[Any],
    models: Any,
    dataset: Any = None,
    tasks: Iterable[Task] | None = None,
    name: str | None = None,
    baseline: Any = None,
    baseline_eval: Any = None,
    gate: Gate | None = None,
    samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_turns: int | None = None,
    limit: int | None = None,
    dataset_version: int | None = None,
    max_concurrency: int = 16,
    timeout_s: float = 600.0,
    seed: int | None = None,
    thinking: Any = None,
    preserve_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    idempotency_key: str | None = None,
) -> Eval:
    """``client.evals.create(env=...)``: dry-run the environment, then create (or, with the same
    ``idempotency_key``, get back) the eval. ``ev.wait()`` runs it."""
    from ._models import Eval

    policies, owned = _policies(models)
    try:
        _check_run_params(max_turns, max_concurrency, timeout_s)
        thinking_mode: str | None = _thinking(thinking) if thinking is not None else None
        effort = _reasoning_effort(reasoning_effort)
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(f"preserve_thinking must be a bool or None, got {preserve_thinking!r}.")
        _check_thinking_policy(policies, thinking_mode or "auto", preserve_thinking or False, pinned=True)
        if baseline is not None and baseline_eval is not None:
            raise ValueError("Pass either baseline= or baseline_eval=, not both.")
        rubric = _rubric(env)
        turns = int(env.max_turns if max_turns is None else max_turns)
        if dataset is not None and tasks is not None:
            raise ValueError("Choose either dataset or tasks")
        if dataset is None:
            if dataset_version is not None:
                raise ValueError("dataset_version needs a named dataset")
            if tasks is None and env.tasks is None:
                raise ValueError("Pass dataset= (a dataset name) or tasks=[Task, ...], or give the environment tasks=.")
            listed = tasks_of(tasks if tasks is not None else env.tasks)
            eval_name = h.check_slug(name or "agent-eval", "eval name")
            # Push appends. Isolate each selection, but keep explicit retries stable.
            key = idempotency_key or uuid.uuid4().hex
            fingerprint = hashlib.sha256(json.dumps([key, eval_name]).encode())
            records: list[dict[str, Any]] = []
            for position, task in enumerate(listed, 1):
                record = task.to_dict()
                if task.id:
                    record["id"] = task.id
                # Use the same key order on the wire and in the retry identity,
                # including nested fixture and grading metadata.
                try:
                    encoded = json.dumps(record, default=_task_text, allow_nan=False)
                    wire = json.loads(encoded, object_pairs_hook=_task_object)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Task {position} cannot be encoded for dataset upload: {exc}") from exc
                fingerprint.update(json.dumps(wire).encode())
                records.append(wire)
            digest = fingerprint.hexdigest()[:24]
            dataset = f"{eval_name[:33]}-tasks-{digest}"
            uploaded = client.datasets.push(dataset, records, idempotency_key=f"tasks-{digest}")
            dataset_version = uploaded.version
        dataset = h.dataset_name(dataset)
        first = next(iter(client.datasets.records(dataset, version=dataset_version, limit=1)), None)
        if first is None:
            raise ValueError(f"Dataset {dataset!r} has no records to evaluate.")
        dry_run(env, Task.from_dict(first))
        labels = _labels(policies)
        body: dict[str, Any] = {
            "models": labels,
            "dataset": dataset,
            "rubric": rubric.to_wire_items(),
            "env": {"name": type(env).__name__, "max_turns": turns, "fingerprint": env.fingerprint()},
        }
        body["env"]["thinking"] = thinking_mode or "auto"
        body["env"]["preserve_thinking"] = preserve_thinking or False
        if effort is not None:
            body["env"]["reasoning_effort"] = effort
        if name is not None:
            body["name"] = h.check_slug(name, "eval name")
        for key, value in (("dataset_version", dataset_version), ("samples", samples), ("temperature", temperature), ("max_tokens", max_tokens), ("limit", limit)):
            if value is not None:
                body[key] = value
        if baseline is not None:
            body["baseline"] = baseline if isinstance(baseline, str) else label_of(baseline)
            if body["baseline"] not in labels:
                raise ValueError(f"baseline {body['baseline']!r} is not one of the models ({', '.join(labels)}).")
        if baseline_eval is not None:
            body["baseline_eval"] = _baseline_eval(client, baseline_eval)
        if gate is not None:
            if baseline is None and baseline_eval is None:
                raise ValueError("A gate compares against a baseline: pass baseline= (one of the models) or baseline_eval=.")
            body["gate"] = gate.to_wire()
        ev = Eval.from_api(client.wire.create_eval(body, idempotency_key=idempotency_key), client)
        thinking_mode, preserve_thinking, source = _eval_thinking(ev, thinking_mode, preserve_thinking)
        _check_thinking_policy(policies, thinking_mode, preserve_thinking, pinned=source != "legacy")
        ev._gate = gate
        ev._env_run = _EnvEvalRun(
            client,
            env,
            policies,
            owned,
            gate,
            max_turns=turns,
            max_concurrency=max_concurrency,
            timeout_s=timeout_s,
            seed=seed,
            settings_source=source,
            resume=False,
            thinking=thinking_mode,
            preserve_thinking=preserve_thinking,
            reasoning_effort=_eval_effort(ev, effort, policies),
        )
        return ev
    except BaseException:
        for snap in owned:
            snap.release()
        raise


def resume_env_eval(
    client: Grad,
    eval_id: str,
    *,
    env: Environment[Any],
    models: Any,
    gate: Gate | None = None,
    max_turns: int | None = None,
    max_concurrency: int = 16,
    timeout_s: float = 600.0,
    seed: int | None = None,
    thinking: Any = None,
    preserve_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> Eval:
    """Attach an environment and policies to an existing agent eval so ``.wait()`` runs any missing cells."""
    policies, owned = _policies(models)
    try:
        _check_run_params(max_turns, max_concurrency, timeout_s)
        thinking_mode: str | None = _thinking(thinking) if thinking is not None else None
        effort = _reasoning_effort(reasoning_effort)
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(f"preserve_thinking must be a bool or None, got {preserve_thinking!r}.")
        ev = client.evals.get(eval_id)
        if ev.raw.get("mode") not in (None, "env"):
            raise ValueError(f"Eval {eval_id} is mode {ev.raw.get('mode')!r}, not an agent eval ('env').")
        raw_env = ev.raw.get("env")
        env_info: Mapping[str, Any] = raw_env if isinstance(raw_env, Mapping) else {}
        turns = int(max_turns if max_turns is not None else (env_info.get("max_turns") or env.max_turns))
        thinking_mode, preserve_thinking, source = _eval_thinking(ev, thinking_mode, preserve_thinking, resume=True)
        _check_thinking_policy(policies, thinking_mode, preserve_thinking, pinned=source != "legacy")
        ev._gate = gate
        ev._env_run = _EnvEvalRun(
            client,
            env,
            policies,
            owned,
            gate,
            max_turns=turns,
            max_concurrency=max_concurrency,
            timeout_s=timeout_s,
            seed=seed,
            settings_source=source,
            resume=True,
            thinking=thinking_mode,
            preserve_thinking=preserve_thinking,
            reasoning_effort=_eval_effort(ev, effort, policies),
        )
        return ev
    except BaseException:
        for snap in owned:
            snap.release()
        raise


def _baseline_eval(client: Grad, ref: Any) -> dict[str, Any]:
    """``{id, model}`` from ``("eval_…", "model")``, ``{"id", "model"}`` or ``"name:NAME@model"`` (the newest completed eval called NAME)."""
    if isinstance(ref, Mapping):
        eval_id, model = ref["id"], ref["model"]
    elif isinstance(ref, tuple) and len(ref) == 2:
        eval_id, model = ref
    elif isinstance(ref, str) and "@" in ref:
        eval_id, model = ref.split("@", 1)
    else:
        raise TypeError("baseline_eval= takes (eval_id, model), {'id': ..., 'model': ...} or 'eval_id@model' / 'name:NAME@model'.")
    eval_id = str(eval_id)
    if eval_id.startswith("name:"):
        wanted = eval_id[len("name:") :]
        match = next((e for e in client.evals.list(status="completed", search=wanted) if e.name == wanted), None)
        if match is None:
            raise GradError(f"No completed eval named {wanted!r} to use as the baseline.", code="baseline_not_found")
        eval_id = match.id
    return {"id": eval_id, "model": str(model)}


class _EnvEvalRun:
    """Drives one env eval: the missing cells' rollouts, their outputs, ``complete``."""

    def __init__(
        self,
        client: Grad,
        env: Environment[Any],
        policies: list[Any],
        owned: list[Any],
        gate: Gate | None,
        *,
        max_turns: int,
        max_concurrency: int,
        timeout_s: float,
        seed: int | None,
        settings_source: _SettingsSource,
        resume: bool,
        thinking: str | None = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.client = client
        self.env = env
        self.policies = policies
        self.owned = owned
        self.gate = gate
        self.max_turns = max_turns
        self.max_concurrency = max_concurrency
        self.timeout_s = timeout_s
        self.seed = seed
        self.settings_source = settings_source
        self.resume = resume
        self.confirm_settings = False
        self.thinking = thinking
        self.preserve_thinking = preserve_thinking
        self.reasoning_effort = reasoning_effort

    def done_cells(self, eval_id: str) -> set[tuple[str, int, int]]:
        from ._models import CursorTrail

        cells: set[tuple[str, int, int]] = set()
        trail = CursorTrail(f"evals.outputs({eval_id})")
        cursor: str | None = None
        while True:
            page = self.client.wire.list_eval_outputs(eval_id, fields="key", limit=LIST_EVAL_OUTPUTS_LIMIT_MAX, cursor=cursor)
            items = page.get("data") or []
            for o in items:
                cells.add((str(o["model"]), int(o["task_index"]), int(o["sample_index"])))
            cursor = trail.follow(page.get("next_cursor"), items)
            if not cursor:
                return cells

    def _load_existing_group_trajectories(
        self,
        eval_id: str,
        partial_groups: set[tuple[str, int]],
    ) -> dict[tuple[str, int], dict[int, Trajectory]]:
        """Reconstruct already-posted trajectories for partially completed ``(model, task_index)``
        groups on resume so :class:`GroupScorer` always scores the full ``samples`` group."""
        from ._models import CursorTrail

        out: dict[tuple[str, int], dict[int, Trajectory]] = {}
        models_needed = sorted({m for m, _ in partial_groups})
        for model in models_needed:
            trail = CursorTrail(f"evals.outputs({eval_id}, model={model})")
            cursor: str | None = None
            while True:
                page = self.client.wire.list_eval_outputs(eval_id, model=model, limit=LIST_EVAL_OUTPUTS_LIMIT_MAX, cursor=cursor)
                items = page.get("data") or []
                for row in items:
                    t_idx = int(row["task_index"])
                    if (model, t_idx) not in partial_groups:
                        continue
                    s_idx = int(row["sample_index"])
                    out.setdefault((model, t_idx), {})[s_idx] = _trajectory_from_output(row, self.client)
                cursor = trail.follow(page.get("next_cursor"), items)
                if not cursor:
                    break
        return out

    def run(self, ev: Eval, *, on_progress: Any = None) -> int:
        """Run every cell the eval has no output for, post the outputs, then ``complete``.
        Returns how many rollouts ran."""
        if ev.status != "awaiting_outputs":
            return 0
        source = ev.task_source or {}
        tasks = _eval_tasks(self.client, str(source.get("dataset")), source.get("version"), _limit(ev))
        labels = list(ev.models)
        mine = _labels(self.policies)
        if sorted(mine) != sorted(labels):
            raise ValueError(f"This eval's models are {labels}; the policies given are {mine}. Pass the same policies to resume it.")
        by_label = {label_of(p): p for p in self.policies}
        policies = [by_label[label] for label in labels]
        done = self.done_cells(ev.id)
        samples = max(1, int(ev.samples or 1))
        work_by_policy = [
            [(t, task, s) for t, (task, _) in enumerate(tasks) for s in range(samples) if (labels[k], t, s) not in done]
            for k in range(len(policies))
        ]
        total = sum(len(w) for w in work_by_policy)
        ran = 0
        buffer: list[dict[str, Any]] = []
        last = time.monotonic()
        rubric = self.env.rubric
        has_group_scorers = rubric is not None and bool(rubric.group_scorers)
        if total > 0:
            saved = _stored_thinking(ev)
            if saved is not None and saved != (self.thinking, self.preserve_thinking):
                raise ValueError(f"Eval {ev.id} settings changed. Resume it by ID before sampling.")
            # A refresh can omit settings already confirmed by create or resume.
            verified = self.settings_source == "pinned" or saved is not None
            if not verified and done and not self.resume:
                raise ValueError(
                    f"Eval {ev.id} already has outputs without saved thinking settings. "
                    "Resume it by ID with the original options."
                )
            # A visible legacy env never gets confirmations. A missing env
            # may hide a pin, so send the create or explicit resume options.
            self.confirm_settings = verified or (self.settings_source == "missing" and ev.raw.get("env") is None)
            if self.confirm_settings and self.settings_source == "legacy":
                _check_thinking_policy(policies, self.thinking, self.preserve_thinking, pinned=True)
            existing_partial: dict[tuple[str, int], dict[int, Trajectory]] = {}
            if has_group_scorers and done:
                partial_keys: set[tuple[str, int]] = set()
                for k, items in enumerate(work_by_policy):
                    missing_by_task: dict[int, int] = {}
                    for t_idx, _, _ in items:
                        missing_by_task[t_idx] = missing_by_task.get(t_idx, 0) + 1
                    for t_idx, missing_count in missing_by_task.items():
                        if missing_count < samples:
                            partial_keys.add((labels[k], t_idx))
                if partial_keys:
                    existing_partial = self._load_existing_group_trajectories(ev.id, partial_keys)
            rollouts = run_rollouts(
                self.env,
                policies,
                (),
                work_by_policy=work_by_policy,
                max_turns=self.max_turns,
                max_tokens=int(ev.max_tokens or 1024),
                temperature=float(ev.temperature if ev.temperature is not None else 0.7),
                top_p=1.0,
                max_concurrency=self.max_concurrency,
                timeout_s=self.timeout_s,
                seed=self.seed,
                thinking=self.thinking,
                preserve_thinking=self.preserve_thinking,
                reasoning_effort=self.reasoning_effort,
                metadata={"eval_id": ev.id, **({"workspace_id": ev.workspace_id} if ev.workspace_id else {})},
            )
            with contextlib.closing(rollouts):
                if has_group_scorers:
                    expected: dict[tuple[int, int], list[int]] = {}
                    for k, items in enumerate(work_by_policy):
                        for t_idx, _, s_idx in items:
                            expected.setdefault((k, t_idx), []).append(s_idx)
                    for s_list in expected.values():
                        s_list.sort()
                    pending: dict[tuple[int, int], dict[int, Trajectory]] = {}
                    for k, traj in rollouts:
                        t_idx = traj.task_index or 0
                        s_idx = traj.sample_index or 0
                        ran += 1
                        if on_progress is not None:
                            on_progress(ran, total)
                        bucket = pending.setdefault((k, t_idx), {})
                        bucket[s_idx] = traj
                        want = expected[(k, t_idx)]
                        if len(bucket) == len(want):
                            pending.pop((k, t_idx))
                            prior = existing_partial.get((labels[k], t_idx), {})
                            combined_map: dict[int, Trajectory] = {**prior, **bucket}
                            full_group = [combined_map[s] for s in sorted(combined_map)]
                            task, record = tasks[t_idx]
                            assert rubric is not None
                            rubric.score_group(
                                full_group,
                                task=task,
                                record=record,
                                where=f"eval {ev.id} model {labels[k]} task {task.id or t_idx}",
                            )
                            new_items = [bucket[s] for s in want]
                            if buffer and len(buffer) + len(new_items) > OUTPUTS_PER_REQUEST:
                                self.post(ev.id, buffer)
                                buffer, last = [], time.monotonic()
                            for item in new_items:
                                buffer.append(_output(labels[k], task, record, item))
                            if len(buffer) >= OUTPUTS_PER_REQUEST or time.monotonic() - last > FLUSH_S:
                                self.post(ev.id, buffer)
                                buffer, last = [], time.monotonic()
                else:
                    for k, traj in rollouts:
                        task, record = tasks[traj.task_index or 0]
                        buffer.append(_output(labels[k], task, record, traj))
                        ran += 1
                        if on_progress is not None:
                            on_progress(ran, total)
                        if len(buffer) >= OUTPUTS_PER_REQUEST or time.monotonic() - last > FLUSH_S:
                            self.post(ev.id, buffer)
                            buffer, last = [], time.monotonic()
        self.post(ev.id, buffer)
        self.client.wire.complete_eval(ev.id, {})
        return ran

    def release(self) -> None:
        """Release the snapshots this eval took of trainers."""
        for snap in self.owned:
            snap.release()

    def post(self, eval_id: str, outputs: builtins.list[dict[str, Any]]) -> None:
        # Explicit legacy resumes cannot certify the protocol of earlier cells.
        if self.confirm_settings:
            for row in outputs:
                row["thinking"] = self.thinking
                row["preserve_thinking"] = self.preserve_thinking
        for start in range(0, len(outputs), OUTPUTS_PER_REQUEST):
            self.client.wire.post_eval_outputs(eval_id, {"outputs": outputs[start : start + OUTPUTS_PER_REQUEST]})


def _limit(ev: Eval) -> int | None:
    progress = ev.raw.get("progress")
    if isinstance(progress, Mapping):
        total = progress.get("total_outputs")
        per_task = len(ev.models) * max(1, int(ev.samples or 1))
        if isinstance(total, int) and total > 0 and per_task > 0:
            return total // per_task
    value = ev.raw.get("limit")
    return int(value) if isinstance(value, int) else None


def _trajectory_from_output(row: Mapping[str, Any], client: Grad) -> Trajectory:
    """Reconstruct a :class:`Trajectory` from a stored eval output row (for partial-group resume)."""
    traj_raw = row.get("trajectory")
    if traj_raw is None and row.get("trajectory_url"):
        traj_raw = client._transport.request("GET", str(row["trajectory_url"]), auth=False)
    traj_obj = traj_raw if isinstance(traj_raw, Mapping) else {}
    raw_msgs = traj_obj.get("messages")
    if isinstance(raw_msgs, list):
        messages = [dict(m) for m in raw_msgs if isinstance(m, Mapping)]
    else:
        messages = [dict(m) for m in (row.get("input") or []) if isinstance(m, Mapping)]
        if row.get("output") is not None:
            messages.append({"role": "assistant", "content": str(row["output"])})
    raw_error = row.get("error") or traj_obj.get("error")
    finish_reason = str(traj_obj.get("finish_reason") or ("error" if raw_error else "done"))
    if raw_error and finish_reason not in ("error", "timeout"):
        finish_reason = "timeout" if str(raw_error).startswith("timeout:") else "error"
    record = row.get("record")
    meta = dict(record.get("metadata") or {}) if isinstance(record, Mapping) and isinstance(record.get("metadata"), Mapping) else {}
    return Trajectory(
        messages=messages,
        scores={str(k): float(v) for k, v in (row.get("scores") or {}).items()},
        metadata=meta,
        expected_output=row.get("expected_output"),
        finish_reason=finish_reason,
        error=str(raw_error) if raw_error else None,
        policy=dict(traj_obj["policy"]) if isinstance(traj_obj.get("policy"), Mapping) else {},
        usage=dict(row.get("usage") or {}),
        turns=int(traj_obj.get("turns") or 0),
        task_id=str(row["task_id"]) if row.get("task_id") is not None else None,
        task_index=int(row["task_index"]) if row.get("task_index") is not None else None,
        sample_index=int(row["sample_index"]) if row.get("sample_index") is not None else None,
    )


def _output(label: str, task: Task, record: dict[str, Any], traj: Trajectory) -> dict[str, Any]:
    failed = traj.failed
    trajectory: dict[str, Any] = {
        "messages": traj.messages,
        "turns": traj.turns,
        "finish_reason": traj.finish_reason or "done",
        "error": traj.error[:2000] if traj.error else None,
    }
    if traj.policy is not None:
        trajectory["policy"] = traj.policy
    return {
        "model": label,
        "task_index": traj.task_index or 0,
        "task_id": task.id or f"task_{(traj.task_index or 0) + 1}",
        "sample_index": traj.sample_index or 0,
        "record": record,
        "input": task.prompt_messages(),
        "output": None if failed else traj.text,
        "expected_output": task.expected_output,
        "scores": {} if failed else dict(traj.scores),
        "error": f"{traj.finish_reason}: {traj.error}"[:2000] if failed else None,
        "trajectory": trajectory,
        "usage": {
            "prompt_tokens": int(traj.usage.get("prompt_tokens", 0)),
            "completion_tokens": int(traj.usage.get("completion_tokens", 0)),
            "cost_usd": float(traj.usage.get("cost_usd", 0.0)),
        },
    }

