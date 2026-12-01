"""GEPA / Reflective Prompt Optimization over local BYO eval rollouts.

Optimizes a system prompt iteratively using the exact same :func:`grad.run_byo_eval` +
:class:`grad.RolloutProxy` (``prompt_overrides``) + ``{reward, scores, feedback}`` contract —
requiring zero changes to the user's agent code.
"""

from __future__ import annotations

import difflib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from .records import Trajectory
from .rollouts import RolloutProxy, RolloutSession, _redact_secrets, _task_id_of, run_byo_eval

__all__ = [
    "GepaIteration",
    "GepaResult",
    "PromptCandidate",
    "optimize_prompt",
]


@dataclass
class PromptCandidate:
    """One prompt candidate evaluated during GEPA optimization."""

    id: str
    prompt: str
    iteration: int
    parent_id: str | None = None
    mean_reward: float = 0.0
    val_reward: float | None = None
    task_rewards: dict[str, float] = field(default_factory=dict)
    metric_averages: dict[str, float] = field(default_factory=dict)
    trajectories: list[Trajectory] = field(default_factory=list)


@dataclass(frozen=True)
class GepaIteration:
    """Summary of one GEPA reflective optimization step."""

    iteration: int
    parent_id: str
    candidate_id: str
    minibatch_parent_reward: float
    minibatch_candidate_reward: float
    accepted: bool
    train_reward: float | None
    val_reward: float | None
    frontier_size: int


@dataclass
class GepaResult:
    """Final result returned by :func:`optimize_prompt`."""

    best_prompt: str
    seed_prompt: str
    seed_score: float
    best_score: float
    diff: str
    history: list[GepaIteration]
    pareto_frontier: list[PromptCandidate]
    trajectories: list[Trajectory]

    def format_summary(self) -> str:
        """Render a crisp terminal summary with iteration progression and unified diff."""
        delta = self.best_score - self.seed_score
        lines = [
            f"GEPA Prompt Optimization: seed={self.seed_score:.3f} -> best={self.best_score:.3f} (delta={delta:+.3f})",
            f"Pareto frontier: {len(self.pareto_frontier)} candidate(s) | Total trajectories: {len(self.trajectories)}",
        ]
        if self.history:
            lines.append("")
            headers = ["Iter", "Parent", "Cand", "Mini P->C", "Accept", "Train", "Val", "Frontier"]
            rows = [
                [
                    str(h.iteration),
                    h.parent_id,
                    h.candidate_id,
                    f"{h.minibatch_parent_reward:.3f}->{h.minibatch_candidate_reward:.3f}",
                    "yes" if h.accepted else "no",
                    f"{h.train_reward:.3f}" if h.train_reward is not None else "-",
                    f"{h.val_reward:.3f}" if h.val_reward is not None else "-",
                    str(h.frontier_size),
                ]
                for h in self.history
            ]
            widths = [max(len(hdr), *(len(r[i]) for r in rows)) for i, hdr in enumerate(headers)]

            def _fmt(cols: Sequence[str]) -> str:
                return "  ".join(col.rjust(widths[i]) for i, col in enumerate(cols))

            lines.append(_fmt(headers))
            lines.append("  ".join("-" * w for w in widths))
            lines.extend(_fmt(r) for r in rows)
        if self.diff:
            lines.append("")
            lines.append("Prompt diff:")
            lines.append(self.diff)
        return "\n".join(lines)


def _format_failure_trace(traj: Trajectory) -> str:
    task_id = traj.task_id or traj.group_id or "task"
    reward = float(traj.reward if traj.reward is not None else 0.0)
    feedback = str(traj.metadata.get("feedback") or "").strip()
    scores_str = ", ".join(f"{k}={v:.2f}" for k, v in sorted(traj.scores.items()))
    lines = [f"Task {task_id} (reward={reward:.2f}{', ' + scores_str if scores_str else ''}):"]
    if traj.prompt:
        lines.append(f"  User: {traj.prompt[:300]}")
    if traj.text:
        lines.append(f"  Assistant: {traj.text[:400]}")
    if feedback:
        lines.append(f"  Feedback: {feedback[:400]}")
    if traj.error:
        lines.append(f"  Error: {traj.error[:200]}")
    return "\n".join(lines)


def _default_reflector(
    parent_prompt: str,
    failing_trajectories: Sequence[Trajectory],
    *,
    reflection_model: str,
    reflection_base_url: str,
    reflection_api_key: str,
    timeout_s: float,
) -> str:
    traces_block = "\n\n".join(_format_failure_trace(t) for t in failing_trajectories)
    user_content = (
        "Current system prompt:\n"
        "```\n"
        f"{parent_prompt}\n"
        "```\n\n"
        "Failing or low-reward rollouts with feedback:\n"
        f"{traces_block}\n\n"
        "Write an improved system prompt that fixes these failure modes while preserving good behavior on passing tasks. "
        "Return ONLY the new system prompt text with no markdown fences or extra commentary."
    )
    url = reflection_base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if reflection_api_key:
        headers["Authorization"] = f"Bearer {reflection_api_key}"
    payload = {
        "model": reflection_model,
        "messages": [
            {
                "role": "system",
                "content": "You are a reflective prompt optimizer (GEPA). Improve the candidate system prompt based on concrete rollout feedback.",
            },
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.4,
    }
    try:
        resp = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"GEPA reflection call failed: {_redact_secrets(str(exc))}") from None
    data = resp.json()
    choices = data.get("choices") if isinstance(data, Mapping) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping) and isinstance(msg.get("content"), str) and msg["content"].strip():
            return str(msg["content"]).strip()
    return parent_prompt


def _compute_pareto_frontier(candidates: Sequence[PromptCandidate]) -> list[PromptCandidate]:
    """Retain every candidate that achieves the best score on at least one task or metric."""
    if not candidates:
        return []
    task_keys: set[str] = set()
    metric_keys: set[str] = set()
    for c in candidates:
        task_keys.update(c.task_rewards.keys())
        metric_keys.update(c.metric_averages.keys())

    winners: set[str] = set()
    for tk in sorted(task_keys):
        best_val = max(c.task_rewards.get(tk, float("-inf")) for c in candidates)
        best_cands = [c for c in candidates if math.isclose(c.task_rewards.get(tk, float("-inf")), best_val, abs_tol=1e-9)]
        best_cands.sort(key=lambda c: (c.val_reward if c.val_reward is not None else c.mean_reward, -c.iteration), reverse=True)
        winners.add(best_cands[0].id)

    for mk in sorted(metric_keys):
        best_val = max(c.metric_averages.get(mk, float("-inf")) for c in candidates)
        best_cands = [c for c in candidates if math.isclose(c.metric_averages.get(mk, float("-inf")), best_val, abs_tol=1e-9)]
        best_cands.sort(key=lambda c: (c.val_reward if c.val_reward is not None else c.mean_reward, -c.iteration), reverse=True)
        winners.add(best_cands[0].id)

    overall_best = max(candidates, key=lambda c: (c.val_reward if c.val_reward is not None else c.mean_reward, c.mean_reward))
    winners.add(overall_best.id)
    return [c for c in candidates if c.id in winners]


def _evaluate_candidate(
    candidate_id: str,
    prompt: str,
    iteration: int,
    parent_id: str | None,
    train_tasks: Sequence[Any],
    val_tasks: Sequence[Any] | None,
    fn: Callable[[Any, RolloutSession], Any],
    *,
    model: str | None,
    proxy: RolloutProxy | None,
    pass_threshold: float,
    max_concurrency: int,
    timeout_s: float | None,
) -> tuple[PromptCandidate, list[Trajectory]]:
    models_arg = [model] if model is not None else None
    train_report = run_byo_eval(
        train_tasks,
        fn,
        models=models_arg,
        proxy=proxy,
        system_prompt=prompt,
        pass_threshold=pass_threshold,
        max_concurrency=max_concurrency,
        timeout_s=timeout_s,
    )
    summary = next(iter(train_report.models.values())) if train_report.models else None
    mean_reward = summary.mean_reward if summary is not None else 0.0
    metric_avgs = dict(summary.metric_averages) if summary is not None else {}
    task_rewards: dict[str, float] = {}
    for idx, traj in enumerate(train_report.trajectories):
        tid = traj.task_id or _task_id_of(train_tasks[idx], idx)
        task_rewards[tid] = float(traj.reward if traj.reward is not None else 0.0)

    all_trajs = list(train_report.trajectories)
    val_reward: float | None = None
    if val_tasks:
        val_report = run_byo_eval(
            val_tasks,
            fn,
            models=models_arg,
            proxy=proxy,
            system_prompt=prompt,
            pass_threshold=pass_threshold,
            max_concurrency=max_concurrency,
            timeout_s=timeout_s,
        )
        val_summary = next(iter(val_report.models.values())) if val_report.models else None
        val_reward = val_summary.mean_reward if val_summary is not None else 0.0
        all_trajs.extend(val_report.trajectories)

    cand = PromptCandidate(
        id=candidate_id,
        prompt=prompt,
        iteration=iteration,
        parent_id=parent_id,
        mean_reward=mean_reward,
        val_reward=val_reward,
        task_rewards=task_rewards,
        metric_averages=metric_avgs,
        trajectories=list(train_report.trajectories),
    )
    return cand, all_trajs


def optimize_prompt(
    seed_prompt: str,
    train_tasks: Sequence[Any],
    fn: Callable[[Any, RolloutSession], Any],
    *,
    val_tasks: Sequence[Any] | None = None,
    model: str | None = None,
    proxy: RolloutProxy | None = None,
    reflector_fn: Callable[[str, list[Trajectory]], str | Sequence[str]] | None = None,
    reflection_model: str = "gpt-4o-mini",
    reflection_base_url: str | None = None,
    reflection_api_key: str | None = None,
    max_iterations: int = 4,
    minibatch_size: int = 3,
    pass_threshold: float = 0.5,
    max_concurrency: int = 4,
    timeout_s: float | None = None,
    stop_on_perfect: bool = True,
) -> GepaResult:
    """Run GEPA / Reflective Prompt Optimization over local BYO eval rollouts.

    Evaluates ``seed_prompt``, reflects on failing / low-reward trajectories + ``feedback``,
    mutates candidate prompts, tracks a task/metric Pareto frontier, and returns a
    :class:`GepaResult` with the best prompt and unified diff.
    """
    if not train_tasks:
        raise ValueError("train_tasks must be a non-empty sequence.")
    if max_iterations < 0:
        raise ValueError(f"max_iterations must be >= 0, got {max_iterations!r}.")
    if minibatch_size < 1:
        raise ValueError(f"minibatch_size must be >= 1, got {minibatch_size!r}.")

    all_trajectories: list[Trajectory] = []
    seed_cand, seed_trajs = _evaluate_candidate(
        "c0",
        seed_prompt,
        0,
        None,
        train_tasks,
        val_tasks,
        fn,
        model=model,
        proxy=proxy,
        pass_threshold=pass_threshold,
        max_concurrency=max_concurrency,
        timeout_s=timeout_s,
    )
    all_trajectories.extend(seed_trajs)
    pool: list[PromptCandidate] = [seed_cand]
    frontier = _compute_pareto_frontier(pool)
    history: list[GepaIteration] = []
    cand_counter = 1

    eff_refl_base = reflection_base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    eff_refl_key = reflection_api_key if reflection_api_key is not None else os.environ.get("OPENAI_API_KEY", "")

    task_by_id = {_task_id_of(t, i): t for i, t in enumerate(train_tasks)}

    for step in range(1, max_iterations + 1):
        parent = frontier[(step - 1) % len(frontier)]
        ranked_trajs = sorted(
            parent.trajectories,
            key=lambda tr: (float(tr.reward if tr.reward is not None else 0.0), tr.task_id or ""),
        )
        failing = [tr for tr in ranked_trajs if float(tr.reward if tr.reward is not None else 0.0) < pass_threshold]
        minibatch_trajs = (failing if failing else ranked_trajs)[: min(minibatch_size, len(ranked_trajs))]
        if stop_on_perfect and all(float(tr.reward if tr.reward is not None else 0.0) >= 1.0 for tr in ranked_trajs):
            break

        if reflector_fn is not None:
            proposed_raw = reflector_fn(parent.prompt, list(minibatch_trajs))
            proposals = [proposed_raw] if isinstance(proposed_raw, str) else [str(p) for p in proposed_raw]
        else:
            proposals = [
                _default_reflector(
                    parent.prompt,
                    minibatch_trajs,
                    reflection_model=reflection_model,
                    reflection_base_url=eff_refl_base,
                    reflection_api_key=eff_refl_key,
                    timeout_s=timeout_s or 60.0,
                )
            ]

        minibatch_tasks = [task_by_id[tr.task_id] for tr in minibatch_trajs if tr.task_id in task_by_id]
        if not minibatch_tasks:
            minibatch_tasks = list(train_tasks[: min(minibatch_size, len(train_tasks))])
        parent_mini_reward = sum(float(tr.reward if tr.reward is not None else 0.0) for tr in minibatch_trajs) / max(1, len(minibatch_trajs))

        for new_prompt in proposals:
            cleaned = new_prompt.strip()
            cid = f"c{cand_counter}"
            cand_counter += 1
            if not cleaned or cleaned == parent.prompt:
                history.append(
                    GepaIteration(
                        iteration=step,
                        parent_id=parent.id,
                        candidate_id=cid,
                        minibatch_parent_reward=parent_mini_reward,
                        minibatch_candidate_reward=parent_mini_reward,
                        accepted=False,
                        train_reward=None,
                        val_reward=None,
                        frontier_size=len(frontier),
                    )
                )
                continue

            mini_report = run_byo_eval(
                minibatch_tasks,
                fn,
                models=[model] if model is not None else None,
                proxy=proxy,
                system_prompt=cleaned,
                pass_threshold=pass_threshold,
                max_concurrency=max_concurrency,
                timeout_s=timeout_s,
            )
            all_trajectories.extend(mini_report.trajectories)
            mini_summary = next(iter(mini_report.models.values())) if mini_report.models else None
            cand_mini_reward = mini_summary.mean_reward if mini_summary is not None else 0.0

            if cand_mini_reward > parent_mini_reward + 1e-9:
                cand, cand_trajs = _evaluate_candidate(
                    cid,
                    cleaned,
                    step,
                    parent.id,
                    train_tasks,
                    val_tasks,
                    fn,
                    model=model,
                    proxy=proxy,
                    pass_threshold=pass_threshold,
                    max_concurrency=max_concurrency,
                    timeout_s=timeout_s,
                )
                all_trajectories.extend(cand_trajs)
                pool.append(cand)
                frontier = _compute_pareto_frontier(pool)
                history.append(
                    GepaIteration(
                        iteration=step,
                        parent_id=parent.id,
                        candidate_id=cid,
                        minibatch_parent_reward=parent_mini_reward,
                        minibatch_candidate_reward=cand_mini_reward,
                        accepted=True,
                        train_reward=cand.mean_reward,
                        val_reward=cand.val_reward,
                        frontier_size=len(frontier),
                    )
                )
            else:
                history.append(
                    GepaIteration(
                        iteration=step,
                        parent_id=parent.id,
                        candidate_id=cid,
                        minibatch_parent_reward=parent_mini_reward,
                        minibatch_candidate_reward=cand_mini_reward,
                        accepted=False,
                        train_reward=None,
                        val_reward=None,
                        frontier_size=len(frontier),
                    )
                )

    def _score_of(c: PromptCandidate) -> float:
        return c.val_reward if c.val_reward is not None else c.mean_reward

    best = max(pool, key=lambda c: (_score_of(c), c.mean_reward, -c.iteration))
    diff = "\n".join(
        difflib.unified_diff(
            seed_prompt.splitlines(),
            best.prompt.splitlines(),
            fromfile="seed_prompt",
            tofile="best_prompt",
            lineterm="",
        )
    )
    return GepaResult(
        best_prompt=best.prompt,
        seed_prompt=seed_prompt,
        seed_score=_score_of(seed_cand),
        best_score=_score_of(best),
        diff=diff,
        history=history,
        pareto_frontier=frontier,
        trajectories=all_trajectories,
    )
