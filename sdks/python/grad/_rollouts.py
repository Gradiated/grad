"""The rollout runner: one rollout = setup -> turns -> evaluate -> teardown over a policy.

Each rollout runs on its own worker thread. The calling thread supervises: it starts rollouts
up to ``max_concurrency``, yields each task's group as soon as it is complete, and times out a
rollout whose *environment* time (setup, step, evaluate) passes ``timeout_s``. Waiting for the
policy never counts: sampling latency is the scheduler's, not the task's.

Outcomes (``Trajectory.finish_reason``):

* ``done`` (the environment ended it), ``max_turns``, ``length`` (the reply hit ``max_tokens``)
  and ``context_full`` (no room left in the context): the policy's own results, trained on.
* ``timeout`` (environment time over ``timeout_s``) and ``error`` (an environment method
  raised, ``setup`` twice, or a policy call failed): infrastructure failures, dropped from
  training, scored 0 in evals and counted in ``timeout_rate`` / ``error_rate``.

A timed-out rollout's thread cannot be killed: it is *abandoned* (an async call is cancelled),
its handle is torn down from a fresh thread, and it keeps its concurrency slot until the hung
call returns. When every slot is held by an abandoned thread, :class:`EnvironmentHung` is
raised. A fatal policy error (budget, trainer failed or closed) stops new rollouts, tears down
the live ones and is raised once. Teardown always runs, also on Ctrl-C (not on kill -9).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import dataclasses
import inspect
import math
import queue
import threading
import time
import uuid
import warnings
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from . import _aio
from ._errors import AuthenticationError, GradAPIError, GradError, PermissionDeniedError, ScorerError, TrainerOpError
from .environments import Action
from .media import extract_media
from .policies import TurnRequest, TurnResult, check_policies, info_of
from .recipes import _reasoning_effort, _thinking
from .records import TokenSegment, Task, Trajectory
from .rubrics import Rubric, _as_score, combine

__all__ = ["EnvironmentHung", "iter_rollout_groups", "rollout_metrics", "run_rollouts", "tasks_of"]

#: How long a teardown (after a timeout, an interrupt or a fatal error) may take before it is abandoned.
TEARDOWN_S = 30.0
#: How long shutdown waits for a live worker thread to enter teardown before running background teardown.
STOP_GRACE_S = 0.25
#: How long the supervisor sleeps at most between timeout checks.
TICK_S = 0.05
#: Op errors that end every rollout, not one: nothing more can be sampled.
FATAL_CODES = frozenset({"budget_exceeded", "trainer_failed", "trainer_closed", "trainer_lost", "billing_denied", "snapshot_released", "snapshot_not_found"})


class EnvironmentHung(GradError):
    """Every concurrency slot is held by a rollout whose environment call never returned."""


class _Abandoned(BaseException):
    """Raised inside a rollout thread whose rollout timed out (its result is already delivered)."""


class _Stopped(BaseException):
    """Raised inside a rollout thread when the runner stops (fatal error, interrupt, early exit)."""


class _Fatal(Exception):
    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


def _fatal(exc: BaseException) -> bool:
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return True
    if isinstance(exc, (TrainerOpError, GradAPIError)):
        return exc.code in FATAL_CODES
    return not isinstance(exc, GradError)  # a bug in a policy: fail fast


def tasks_of(tasks: Any) -> list[Task]:
    """Tasks from ``Task`` objects, dataset records (dicts) or a dataset's ``records()``."""
    if tasks is None:
        raise ValueError("Pass tasks= (Task objects, dataset records or a Dataset), or give the environment tasks=.")
    records = getattr(tasks, "records", None)
    items = list(records() if callable(records) else tasks)
    out = []
    for i, item in enumerate(items):
        if isinstance(item, Task):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(Task.from_dict(item))
        else:
            raise TypeError(f"Task {i} is a {type(item).__name__}; pass grad.Task(...) or a dataset record dict.")
    if not out:
        raise ValueError("No tasks to run.")
    return out


@dataclass
class _CoalescedGroup:
    """Shares one ``sample(..., num_samples=G)`` call across ``G`` identical single-turn rollouts."""

    policy: Any
    count: int
    base_seed: int | None
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: threading.Event = field(default_factory=threading.Event)
    started: bool = False
    results: list[TurnResult] | None = None
    error: BaseException | None = None

    def get(self, runner: _Runner, r: _Rollout, request: TurnRequest, slot: int) -> TurnResult:
        with self.lock:
            is_leader = not self.started
            if is_leader:
                self.started = True
        if is_leader:
            try:
                batch_req = dataclasses.replace(request, seed=self.base_seed)
                self.results = self.policy._sample_turn_batch(batch_req, num_samples=self.count)
            except BaseException as exc:
                self.error = exc
            finally:
                self.done.set()
        else:
            while not self.done.wait(timeout=TICK_S):
                runner.check_stop(r)
        if self.error is not None:
            raise self.error
        if self.results is not None and slot < len(self.results):
            return self.results[slot]
        return self.policy.turn(request)  # type: ignore[no-any-return]


def _call_compact(compactor: Any, messages: list[dict[str, Any]], tools: Any, segment_tokens: int | None) -> Any:
    kwargs: dict[str, Any] = {}
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(compactor.compact).parameters
    except (TypeError, ValueError):
        params = {}
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw or "tools" in params:
        kwargs["tools"] = tools
    if has_varkw or "segment_tokens" in params:
        kwargs["segment_tokens"] = segment_tokens
    return compactor.compact(messages, **kwargs)


@dataclass
class _Rollout:
    task_index: int
    sample_index: int
    task: Task
    seed: int | None
    traj: Trajectory
    coalesced: tuple[_CoalescedGroup, int] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    env_spent: float = 0.0
    env_since: float | None = None
    call: concurrent.futures.Future[Any] | None = None
    abandoned: bool = False
    abandoned_at: float | None = None
    delivered: bool = False
    handle: Any = None
    has_handle: bool = False
    torn_down: bool = False
    teardown_done: bool = False
    thread: threading.Thread | None = None

    def env_elapsed(self, now: float) -> float:
        with self.lock:
            return self.env_spent + (now - self.env_since if self.env_since is not None else 0.0)


class _Runner:
    def __init__(
        self,
        env: Any,
        policy: Any,
        *,
        max_turns: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        timeout_s: float,
        metadata: Mapping[str, str],
        thinking: str | None = None,
        preserve_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.env = env
        self.policy = policy
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout_s = timeout_s
        self.metadata = dict(metadata)
        self.thinking = thinking
        self.preserve_thinking = preserve_thinking
        self.reasoning_effort = reasoning_effort
        self.tools = env.tools()
        self.events: queue.Queue[tuple[str, _Rollout, Any]] = queue.Queue()
        self.stop = threading.Event()
        self.teardowns: list[threading.Thread] = []

    # -- environment calls (rollout thread)

    def env_call(self, r: _Rollout, fn: Any, *args: Any, setup: bool = False) -> Any:
        with r.lock:
            if r.abandoned:
                raise _Abandoned
            if self.stop.is_set():
                raise _Stopped
            r.env_since = time.monotonic()

        def on_submit(cf: concurrent.futures.Future[Any]) -> None:
            with r.lock:
                if r.abandoned:
                    cf.cancel()
                    raise _Abandoned
                if self.stop.is_set():
                    cf.cancel()
                    raise _Stopped
                r.call = cf

        def on_clear() -> None:
            with r.lock:
                r.call = None

        def on_cancelled() -> BaseException:
            with r.lock:
                return _Abandoned() if r.abandoned else _Stopped()

        try:
            with _aio.track_calls(on_submit, on_clear, on_cancelled):
                out = _aio.resolve(fn(*args))
                if setup:
                    # Even a late setup result belongs to this worker. Register it
                    # before checking cancellation so finally can close it.
                    with r.lock:
                        r.handle, r.has_handle = out, True
        finally:
            with r.lock:
                r.env_spent += time.monotonic() - (r.env_since or time.monotonic())
                r.env_since = None
                r.call = None
        with r.lock:
            if r.abandoned:
                raise _Abandoned
            if self.stop.is_set():
                raise _Stopped
        return out

    def check_stop(self, r: _Rollout) -> None:
        if r.abandoned:
            raise _Abandoned
        if self.stop.is_set():
            raise _Stopped

    # -- one rollout (rollout thread)

    def run(self, r: _Rollout) -> None:
        try:
            try:
                self.rollout(r)
            except _Fatal as exc:
                self.events.put(("fatal", r, exc.error))
            except (_Abandoned, _Stopped):
                pass
            except Exception as exc:  # an environment method raised: an infrastructure fault
                self.finish(r, "error", f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self.teardown(r)
            finally:
                self.events.put(("exit", r, None))

    def rollout(self, r: _Rollout) -> None:
        env, traj = self.env, r.traj
        # Snapshot inside the worker. A non-copyable fixture fails only this
        # attempt, and setup cannot mutate the grader's copy or the retry seed.
        try:
            task = copy.deepcopy(r.task)
            traj.expected_output, traj.metadata = copy.deepcopy((task.expected_output, task.metadata))
        except Exception as exc:
            raise ValueError("Task data must be copyable. Open live resources in environment.setup().") from exc
        try:
            handle = self.env_call(r, env.setup, task, traj.rollout_id, setup=True)
        except (_Abandoned, _Stopped):
            raise
        except Exception:  # no model call happened yet, so one retry is unbiased
            self.check_stop(r)
            handle = self.env_call(r, env.setup, copy.deepcopy(r.task), traj.rollout_id, setup=True)
        messages: list[dict[str, Any]] = []
        if env.system_prompt:
            messages.append({"role": "system", "content": env.system_prompt})
        messages.extend(copy.deepcopy(r.task.prompt_messages()))
        with r.lock:
            traj.messages = [dict(m) for m in messages]
        segment: TokenSegment | None = None
        max_turns = min(r.task.max_turns or self.max_turns, self.max_turns)
        reason = "max_turns"
        step_rewards: list[float] = []
        for turn in range(max_turns):
            self.check_stop(r)
            compacted_reset = False
            if turn > 0:
                compactor = getattr(env, "compaction", None)
                if compactor is not None:
                    seg_toks = None if segment is None else len(segment.tokens)
                    compacted = self.env_call(r, _call_compact, compactor, messages, self.tools, seg_toks)
                    if compacted.compacted:
                        messages = compacted.messages
                        compacted_reset = segment is not None
                        segment = None
                        with r.lock:
                            r.traj.metrics["compactions"] = r.traj.metrics.get("compactions", 0.0) + 1.0
            request = TurnRequest(
                messages=[dict(m) for m in messages],
                tools=self.tools,
                tokens=None if segment is None else list(segment.tokens),
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=None if r.seed is None else r.seed * 1000 + turn,
                thinking=self.thinking,
                preserve_thinking=self.preserve_thinking,
                reasoning_effort=self.reasoning_effort,
                metadata=self.metadata,
            )
            try:
                if turn == 0 and r.coalesced is not None:
                    group, slot = r.coalesced
                    result = group.get(self, r, request, slot)
                else:
                    result = self.policy.turn(request)
            except GradError as exc:
                if _fatal(exc):
                    raise _Fatal(exc) from exc
                if exc.code == "invalid_continuation":  # the last turn ended on a stop the template can't continue
                    reason = "length"
                    break
                self.finish(r, "error", f"policy: {type(exc).__name__}: {exc}")
                return
            except Exception as exc:
                raise _Fatal(exc) from exc
            self.check_stop(r)
            segment = self.add_turn(r, segment, result, turn, force_reset=compacted_reset, messages=messages)
            message = dict(result.message) if result.parsed else {"role": "assistant", "content": result.text}
            messages.append(message)
            with r.lock:
                traj.messages.append(dict(message))
                traj.turns = turn + 1
            if result.finish_reason in ("length", "context_full"):
                reason = result.finish_reason
                break
            obs = self.env_call(r, env.step, handle, Action.from_message(message, parsed=result.parsed))
            if obs.reward is not None:
                step_rewards.append(float(obs.reward))
            if obs.done:
                reason = "done"
                break
            new = obs.turn_messages()
            if not new:
                raise ValueError("Environment.step() returned done=False with no text or messages; return Observation(done=True) to end the rollout, or include text/messages for the next turn.")
            messages.extend(new)
            with r.lock:
                traj.messages.extend(dict(m) for m in new)
        raw = self.env_call(r, env.evaluate, handle, traj)
        scores = _scores(raw, where=f"rollout {traj.rollout_id}")
        if step_rewards:
            scores["step_reward"] = _as_score(sum(step_rewards), "step_reward", f"rollout {traj.rollout_id}")
        with r.lock:
            traj.scores = scores
            traj.reward = combine(_rubric_items(env.rubric, scores), scores)
        self.finish(r, reason, None)

    def add_turn(
        self,
        r: _Rollout,
        segment: TokenSegment | None,
        result: TurnResult,
        turn: int,
        *,
        force_reset: bool = False,
        messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> TokenSegment | None:
        usage = r.traj.usage
        for key in ("prompt_tokens", "completion_tokens"):
            usage[key] = int(usage.get(key, 0)) + int(result.usage.get(key) or 0)
        usage["cost_usd"] = float(usage.get("cost_usd", 0.0)) + float(result.usage.get("cost_usd") or 0.0)
        if not result.parsed:
            r.traj.metrics["parse_failures"] = r.traj.metrics.get("parse_failures", 0.0) + 1
        if result.tokens is None or result.prompt_tokens is None:
            return None  # a message-level policy (OpenAI): no tokens to train on
        prompt = list(result.prompt_tokens)
        if segment is None or result.reset:
            if segment is not None or force_reset:
                r.traj.metrics["resets"] = r.traj.metrics.get("resets", 0.0) + 1
                if force_reset:
                    r.traj.metrics["compaction_resets"] = r.traj.metrics.get("compaction_resets", 0.0) + 1
                else:
                    r.traj.metrics["template_resets"] = r.traj.metrics.get("template_resets", 0.0) + 1
            segment = TokenSegment()
            segment.add(prompt)
            with r.lock:
                r.traj.segments.append(segment)
        else:
            n = len(segment.tokens)
            if prompt[:n] != segment.tokens:
                raise GradError(f"The policy's prompt_tokens for turn {turn} do not extend the trajectory's tokens (and it did not say reset).")
            segment.add(prompt[n:])
        segment.add(result.tokens, turn, result.logprobs)
        media = list(result.media) if result.media else (extract_media(messages) if messages is not None else [])
        if media:
            segment.media = media
        return segment

    def finish(self, r: _Rollout, reason: str, error: str | None) -> None:
        with r.lock:
            if r.abandoned or r.delivered:
                return
            r.delivered = True
            traj = r.traj
            traj.finish_reason, traj.error = reason, error
            traj.metrics["env_seconds"] = round(r.env_spent, 3)
            if error is not None:
                traj.reward, traj.scores = None, {}
            traj.policy = info_of(self.policy)
        self.events.put(("done", r, traj))

    def teardown(self, r: _Rollout) -> None:
        with r.lock:
            if not r.has_handle or r.torn_down:
                return
            r.torn_down = True
        try:
            _aio.resolve(self.env.teardown(r.handle), timeout=TEARDOWN_S)
        except Exception as exc:  # a teardown failure must not lose the rollout's result
            warnings.warn(f"teardown of rollout {r.traj.rollout_id} raised {type(exc).__name__}: {exc}", RuntimeWarning, stacklevel=1)
        finally:
            with r.lock:
                r.teardown_done = True

    # -- supervisor

    def cancel_active(self, r: _Rollout) -> None:
        with r.lock:
            if r.call is not None:
                r.call.cancel()

    def abandon(self, r: _Rollout, reason: str) -> None:
        """Time out ``r``: deliver its partial trajectory and tear it down from a fresh thread."""
        with r.lock:
            if r.delivered or r.abandoned:
                return
            r.abandoned = r.delivered = True
            r.abandoned_at = time.monotonic()
            if r.call is not None:
                r.call.cancel()
            # A copy: the abandoned thread may still append to its own trajectory.
            t = r.traj
            traj = dataclasses.replace(t, messages=[dict(m) for m in t.messages], segments=list(t.segments), metrics=dict(t.metrics), usage=dict(t.usage))
            traj.finish_reason, traj.error, traj.reward, traj.scores = "timeout", reason, None, {}
            traj.metrics["env_seconds"] = round(r.env_spent, 3)
            traj.policy = info_of(self.policy)
        self.events.put(("done", r, traj))
        self.background_teardown(r)

    def background_teardown(self, r: _Rollout) -> None:
        with r.lock:
            if not r.has_handle or r.torn_down:
                return
        t = threading.Thread(target=self.teardown, args=(r,), name=f"grad-teardown-{r.traj.rollout_id}", daemon=True)
        t.start()
        self.teardowns.append(t)

    def join_teardowns(self, live: Sequence[_Rollout], *, deadline: float | None = None) -> None:
        """Wait (at most until ``deadline``, default ``TEARDOWN_S`` from now) for live rollouts to tear down."""
        end = time.monotonic() + TEARDOWN_S if deadline is None else deadline
        for r in live:
            self.cancel_active(r)
        grace = min(end, time.monotonic() + min(STOP_GRACE_S, TEARDOWN_S / 2.0))
        for r in live:
            if r.thread is None or not r.thread.is_alive():
                continue
            with r.lock:
                in_teardown = r.torn_down
                already_abandoned = r.abandoned
            if not already_abandoned and not in_teardown:
                r.thread.join(max(0.0, grace - time.monotonic()))
        for r in live:
            if r.thread is not None and r.thread.is_alive():
                with r.lock:
                    needs_bg = r.has_handle and not r.torn_down
                if needs_bg:
                    self.background_teardown(r)
        for t in self.teardowns:
            t.join(max(0.0, end - time.monotonic()))
        for r in live:
            if r.thread is not None and r.thread.is_alive():
                with r.lock:
                    running_teardown = r.torn_down and not r.teardown_done
                if running_teardown:
                    r.thread.join(max(0.0, end - time.monotonic()))


def _rubric_items(rubric: Rubric | None, scores: Mapping[str, float]) -> Any:
    """The rubric the reward combines with: the environment's, else every score weighted 1."""
    if rubric is not None:
        return rubric
    return [{"name": name, "weight": 1.0} for name in scores]


def _scores(raw: Any, *, where: str) -> dict[str, float]:
    if isinstance(raw, Mapping):
        return {str(k): _as_score(v, str(k), where) for k, v in raw.items()}
    if isinstance(raw, (int, float)):
        return {"reward": _as_score(raw, "reward", where)}
    raise ScorerError(f"evaluate() returned {type(raw).__name__} for {where}; return a float in [0, 1] or a dict of them.")


@contextmanager
def _policy_scope(policy: Any) -> Iterator[Any]:
    """A trainer or sampler samples from a snapshot taken now and released at the end."""
    from .trainers import SamplingClient, Trainer

    if isinstance(policy, (Trainer, SamplingClient)):
        with policy.snapshot() as snapshot:
            yield snapshot
        return
    check_policies([policy])
    yield policy


def iter_rollout_groups(
    env: Any,
    policy: Any,
    tasks: Any,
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
    judges: bool = False,
    metadata: Mapping[str, str] | None = None,
) -> Iterator[list[Trajectory]]:
    """Yield each task's ``group_size`` trajectories as soon as the group is complete (see
    ``Environment.iter_rollout_groups``). ``judges=True`` (agent evals) lets the rubric carry
    ``Judge`` items, which the server scores; a training rollout refuses them."""
    if isinstance(group_size, bool) or group_size < 1 or isinstance(max_concurrency, bool) or max_concurrency < 1:
        raise ValueError("group_size and max_concurrency must be at least 1.")
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or not timeout_s > 0:
        raise ValueError("timeout_s must be positive.")
    if max_turns is not None and (isinstance(max_turns, bool) or max_turns < 1):
        raise ValueError("max_turns must be at least 1.")
    task_list = tasks_of(tasks)
    work = [(t, task, s) for t, task in enumerate(task_list) for s in range(group_size)]
    if env.rubric is not None and env.rubric.judges and not judges:
        names = ", ".join(j.name for j in env.rubric.judges)
        raise ValueError(f"The rubric's Judge items ({names}) run only in evals; a training reward is computed in your process. Use a Scorer or validator.")
    env.check_requirements()
    rollouts = run_rollouts(
        env,
        [policy],
        work,
        max_turns=env.max_turns if max_turns is None else max_turns,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        max_concurrency=max_concurrency,
        timeout_s=timeout_s,
        seed=seed,
        thinking=thinking,
        preserve_thinking=preserve_thinking,
        reasoning_effort=reasoning_effort,
        metadata=metadata or {},
    )
    groups: dict[int, list[Trajectory | None]] = {}
    with contextlib.closing(rollouts):
        for _, traj in rollouts:
            key = traj.task_index or 0
            group = groups.setdefault(key, [None] * group_size)
            group[traj.sample_index or 0] = traj
            if all(t is not None for t in group):
                groups.pop(key)
                ready = [t for t in group if t is not None]
                if env.rubric is not None and env.rubric.group_scorers:
                    task = task_list[key]
                    env.rubric.score_group(ready, task=task, where=f"task {task.id or key}")
                yield ready


def run_rollouts(
    env: Any,
    policies: Sequence[Any],
    work: Sequence[tuple[int, Task, int]],
    *,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    max_concurrency: int,
    timeout_s: float,
    seed: int | None,
    metadata: Mapping[str, str],
    thinking: Any = None,
    preserve_thinking: bool | None = None,
    reasoning_effort: Any = None,
    work_by_policy: Sequence[Sequence[tuple[int, Task, int]]] | None = None,
) -> Generator[tuple[int, Trajectory], None, None]:
    """Run ``(task_index, task, sample_index)`` rollouts for every policy (``policies[k]``) with
    one ``max_concurrency`` across them, yielding ``(k, trajectory)`` as each finishes.

    Pass ``work_by_policy`` (one sequence per policy) when policies have different missing cells
    (e.g. resuming an agent eval); cells are interleaved across policies by ``(task_index, sample_index)``.
    """
    if isinstance(max_turns, bool) or max_turns < 1:
        raise ValueError("max_turns must be at least 1.")
    if isinstance(max_concurrency, bool) or max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1.")
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or not timeout_s > 0:
        raise ValueError("timeout_s must be positive.")
    thinking_mode: str | None = _thinking(thinking) if thinking is not None else None
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise ValueError(f"preserve_thinking must be a bool or None, got {preserve_thinking!r}.")
    effort_mode: str | None = _reasoning_effort(reasoning_effort) if reasoning_effort is not None else None
    with contextlib.ExitStack() as stack:
        scoped = [stack.enter_context(_policy_scope(p)) for p in policies]
        runners = [
            _Runner(
                env,
                p,
                max_turns=max_turns,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                timeout_s=timeout_s,
                metadata=metadata,
                thinking=thinking_mode,
                preserve_thinking=preserve_thinking,
                reasoning_effort=effort_mode,
            )
            for p in scoped
        ]
        events: queue.Queue[tuple[str, _Rollout, Any]] = queue.Queue()
        for runner in runners:
            runner.events = events
        if work_by_policy is not None:
            if len(work_by_policy) != len(runners):
                raise ValueError("work_by_policy must have one entry per policy.")
            todo = sorted(
                ((k, t, task, s) for k, items in enumerate(work_by_policy) for (t, task, s) in items),
                key=lambda item: (item[1], item[3], item[0]),
            )
        else:
            todo = [(k, t, task, s) for k in range(len(runners)) for (t, task, s) in work]
        todo.reverse()
        sample_stride = max((item[3] for item in todo), default=0) + 1
        from .trainers import SamplingPolicy, Snapshot

        coalesce_buckets: dict[tuple[int, int], list[tuple[int, int, Task, int]]] = {}
        for item in reversed(todo):
            k_i, t_i, task_i, _s_i = item
            pol = scoped[k_i]
            eff_turns = min(task_i.max_turns or max_turns, max_turns)
            if eff_turns == 1 and isinstance(pol, (Snapshot, SamplingPolicy)) and type(pol).turn in (Snapshot.turn, SamplingPolicy.turn):
                coalesce_buckets.setdefault((k_i, t_i), []).append(item)
        coalesced_map: dict[tuple[int, int, int], tuple[_CoalescedGroup, int]] = {}
        for (k_i, t_i), bucket in coalesce_buckets.items():
            if len(bucket) >= 2:
                base_seed = None if seed is None else seed + t_i * sample_stride + bucket[0][3] + 1
                grp = _CoalescedGroup(policy=scoped[k_i], count=len(bucket), base_seed=base_seed)
                for slot, (_, _, _, s_i) in enumerate(bucket):
                    coalesced_map[(k_i, t_i, s_i)] = (grp, slot)
        owner: dict[int, int] = {}
        live: list[_Rollout] = []  # threads still running (their slot is taken)
        fatal: BaseException | None = None
        total, yielded = len(todo), 0
        try:
            while yielded < total:
                while todo and len(live) < max_concurrency and fatal is None:
                    k, t, task, s = todo.pop()
                    traj = Trajectory(
                        # Keep diagnostics available when fixture copying fails.
                        # Successful attempts replace both with isolated copies.
                        expected_output=task.expected_output,
                        metadata=dict(task.metadata),
                        task_id=task.id,
                        task_index=t,
                        rollout_id=f"ro_{uuid.uuid4().hex[:16]}",
                        sample_index=s,
                        tools=runners[k].tools,
                        sampling={"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens},
                    )
                    cell_seed = None if seed is None else seed + t * sample_stride + s + 1
                    r = _Rollout(t, s, task, cell_seed, traj, coalesced=coalesced_map.get((k, t, s)))
                    owner[id(r)] = k
                    r.thread = threading.Thread(target=runners[k].run, args=(r,), name=f"grad-rollout-{traj.rollout_id}", daemon=True)
                    live.append(r)
                    r.thread.start()
                now = time.monotonic()
                if todo and len(live) >= max_concurrency and all(r.abandoned and r.abandoned_at is not None and (now - r.abandoned_at) >= STOP_GRACE_S for r in live):
                    raise EnvironmentHung(
                        f"All {max_concurrency} rollout slots are held by environment calls that never returned (timed out after "
                        f"{timeout_s:g}s and abandoned). Fix the hang, or raise max_concurrency."
                    )
                try:
                    kind, r, payload = events.get(timeout=TICK_S)
                except queue.Empty:
                    kind = ""
                if kind == "exit":
                    live.remove(r)
                elif kind == "done":
                    yielded += 1
                    yield owner[id(r)], payload
                elif kind == "fatal" and fatal is None:
                    fatal = payload
                    for runner in runners:
                        runner.stop.set()
                    todo.clear()
                    break
                now = time.monotonic()
                for r in live:
                    if not r.delivered and r.env_elapsed(now) > timeout_s:
                        runners[owner[id(r)]].abandon(r, f"environment calls took longer than timeout_s={timeout_s:g}")
            if fatal is not None:
                raise fatal
        finally:
            for runner in runners:
                runner.stop.set()
            deadline = time.monotonic() + TEARDOWN_S
            for k, runner in enumerate(runners):
                runner.join_teardowns([r for r in live if owner[id(r)] == k], deadline=deadline)


def rollout_metrics(groups: Sequence[Sequence[Trajectory]]) -> dict[str, float]:
    """Rates over rollouts: ``mean_reward`` (of the trained-on outcomes), ``error_rate``,
    ``timeout_rate``, ``truncation_rate`` (``length`` or ``context_full``), ``parse_fail_rate``
    and ``reset_rate`` (per turn after the first) and ``mean_turns``."""
    trajs = [t for g in groups for t in g]
    if not trajs:
        return {}
    n = len(trajs)
    turns = sum(t.turns for t in trajs)
    subsequent_turns = sum(max(0, t.turns - 1) for t in trajs)
    ok = [t for t in trajs if not t.failed]
    rewards = [t.reward for t in ok if t.reward is not None]
    out = {
        "rollouts": float(n),
        "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "error_rate": sum(t.finish_reason == "error" for t in trajs) / n,
        "timeout_rate": sum(t.finish_reason == "timeout" for t in trajs) / n,
        "truncation_rate": sum(t.finish_reason in ("length", "context_full") for t in trajs) / n,
        "parse_fail_rate": sum(t.metrics.get("parse_failures", 0.0) for t in trajs) / turns if turns else 0.0,
        "reset_rate": sum(t.metrics.get("resets", 0.0) for t in trajs) / subsequent_turns if subsequent_turns else 0.0,
        "compaction_resets": float(sum(t.metrics.get("compaction_resets", 0.0) for t in trajs)),
        "template_resets": float(sum(t.metrics.get("template_resets", 0.0) for t in trajs)),
        "compactions": float(sum(t.metrics.get("compactions", 0.0) for t in trajs)),
        "mean_segments": sum(len(t.segments) for t in trajs) / n,
        "mean_turns": turns / n,
    }
    return out
