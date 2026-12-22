"""Composable trainer operations. Import from grad.training or edit the snapshot in a paper fork."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib import import_module
from statistics import fmean
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

import grad
from grad import losses, optim
from grad._curve import branch_curve as branch_curve, observe as _observe
from grad.specs import LossSpec

T = TypeVar("T")
Groups = list[list[grad.Trajectory]]
Examples = Iterable[tuple[str, str]]
PairObjective = Callable[[Any, Any, Any], Any]


@dataclass(frozen=True)
class Sampling:
    """Generation settings shared by rollout, synthesis and distillation loops."""

    group_size: int = 4
    max_tokens: int = 256
    seed: int = 11

    def __post_init__(self) -> None:
        if self.group_size < 1 or self.max_tokens < 1:
            raise ValueError("group_size and max_tokens must be positive")


DEFAULT_SAMPLING = Sampling()


@runtime_checkable
class _Weighted(Protocol):
    weights: Any


def normalized_ppo(
    batch: Sequence[_Weighted | Iterable[_Weighted]],
    *,
    budget: int | None = None,
) -> LossSpec:
    """Normalize in place, averaging over rollouts.

    Pass one datum per response or, for context resets, one iterable of segments
    per response. A fixed budget replaces the per-response length divisor.
    """
    if not batch:
        raise ValueError("Provide a non-empty batch")
    _normalize_response_weights(batch, budget)
    # Explicit scale prevents the trainer from renormalizing the token weights.
    return losses.PPO(scale=1 / len(batch))


def _normalize_response_weights(
    batch: Sequence[_Weighted | Iterable[_Weighted]], budget: int | None
) -> None:
    # Validate every rollout before modifying any datum. A caller can then
    # correct a malformed row and retry without scaling earlier rows twice.
    updates: list[tuple[_Weighted, list[float]]] = []
    seen: set[int] = set()
    for response in batch:
        segments: tuple[_Weighted, ...]
        if isinstance(response, _Weighted):
            segments = (response,)
        else:
            try:
                segments = tuple(response)
            except TypeError as exc:
                raise TypeError(
                    "Expected a grad.Datum or an iterable of grad.Datum segments"
                ) from exc
            if any(not isinstance(d, _Weighted) for d in segments):
                raise TypeError("Each grad.Datum segment must expose weights")
        for datum in segments:
            if id(datum) in seen:
                raise ValueError(
                    "Each rollout segment needs a distinct datum. Copy shared segments before normalizing."
                )
            seen.add(id(datum))
        rows = [(datum, list(datum.weights)) for datum in segments]
        divisor = (
            budget if budget is not None else sum(sum(weights) for _, weights in rows)
        )
        if not rows or divisor <= 0 or not math.isfinite(divisor):
            raise ValueError(
                "Completion needs a positive, finite token count or budget"
            )
        updates.extend(
            (datum, [w / divisor for w in weights]) for datum, weights in rows
        )
    for datum, normalized in updates:
        datum.weights = normalized


def centered(values: Sequence[float]) -> list[float]:
    """Subtract the mean while preserving the original reward scale."""
    # Even fmean([0.1] * 3) can differ from 0.1 by one rounding step.
    if len(values) and math.isfinite(values[0]) and all(v == values[0] for v in values):
        return [0.0] * len(values)
    mean = fmean(values)
    return [value - mean for value in values]


def group_ppo(
    groups: Groups,
    credit: Callable[[list[grad.Trajectory]], Sequence[float]] | None = None,
) -> tuple[list[grad.Datum], LossSpec | None]:
    """Assign one advantage per successful rollout, then normalize per response.

    The default centers rewards within each prompt. Pass a function of the
    trajectories to experiment with lengths, tool calls or a different baseline.
    Failed attempts and groups with fewer than two usable responses are excluded.
    Zero-credit responses count toward the mean but need no backward pass.
    """
    responses = []
    rollout_count = 0
    for group in groups:
        valid = [t for t in group if not t.failed]
        if len(valid) < 2:
            continue
        rollout_count += len(valid)
        values = (
            credit(valid)
            if credit is not None
            else centered([0.0 if t.reward is None else t.reward for t in valid])
        )
        for trajectory, value in zip(valid, values, strict=True):
            if not math.isfinite(value):
                raise ValueError("Advantages must be finite")
            if value:
                responses.append(grad.Datum.from_trajectory(trajectory, value))
    if not responses:
        return [], None
    _normalize_response_weights(responses, budget=None)
    loss = losses.PPO(scale=1 / rollout_count)
    return [datum for response in responses for datum in response], loss


def log(trainer: grad.Trainer, step: int, metrics: dict[str, float]) -> None:
    trainer.log_metrics(metrics, step=step)
    if _observe(step, metrics):
        return
    display = (
        "reward",
        "loss",
        "correct_tokens",
        "incorrect_tokens",
        "distill_tokens",
        "truncation_rate",
        "error_rate",
    )
    print(
        f"step {step}  "
        + "  ".join(f"{k}={metrics[k]:.4g}" for k in display if k in metrics),
        file=sys.stderr,
    )


def task_batch(tasks: list[T], index: int) -> list[T]:
    # Rotate through a partial final batch without losing or duplicating a task.
    if not tasks:
        raise ValueError("Provide at least one task")
    start = index * 4 % len(tasks)
    return (tasks[start : start + 4] + tasks[: max(0, start + 4 - len(tasks))])[
        : len(tasks)
    ]


def rl(
    trainer: grad.Trainer,
    env: grad.Environment[Any],
    tasks: list[grad.Task],
    steps: int,
    sampling: Sampling,
    objective: Callable[[Groups], tuple[Sequence[grad.Datum], Any]],
    *,
    dynamic: bool = False,
    updates_per_batch: int = 1,
    revisit: bool = False,
) -> None:
    """Reuse the original sampling logprobs across updates, bounded by the step budget."""
    if not tasks or updates_per_batch < 1:
        raise ValueError("Provide tasks and a positive number of updates per batch")
    updates = 0
    for step in range(0, steps, updates_per_batch):
        index = step // updates_per_batch
        if revisit:
            # Give a learned critic another rollout on the same prefixes.
            index //= 2
        options: dict[str, Any] = {
            "group_size": sampling.group_size,
            "max_tokens": sampling.max_tokens,
            "temperature": 1.0,
            # Keep the short example budget available for the visible answer.
            "thinking": "off",
            "seed": sampling.seed + step,
        }
        if dynamic:
            start = (index * 4) % len(tasks)
            groups = env.sample_varied_groups(
                trainer,
                tasks=tasks[start:] + tasks[:start],
                target_groups=min(4, len(tasks)),
                **options,
            )
        else:
            groups = env.rollout_groups(
                trainer, tasks=task_batch(tasks, index), **options
            )
        if not groups:
            print(f"Batch {step + 1}: no varied groups", file=sys.stderr)
            continue
        # Score lengths before objectives can shape the binary reward or reweight tokens.
        length_metrics = {}
        for correct, label in [
            (True, "correct_tokens"),
            (False, "incorrect_tokens"),
        ]:
            lengths = [
                sum(sum(s.weights) for s in t.segments)
                for g in groups
                for t in g
                if not t.failed and (t.reward == 1) == correct
            ]
            if lengths:
                length_metrics[label] = sum(lengths) / len(lengths)
        batch, loss = objective(groups)
        if not batch:
            capped = sum(t.finish_reason == "length" for group in groups for t in group)
            print(
                f"Batch {step + 1}: no mixed rewards ({capped} answers hit max_tokens)",
                file=sys.stderr,
            )
            continue
        for _ in range(min(updates_per_batch, steps - step)):
            fb = trainer.forward_backward(batch, loss=loss).result()
            result = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            updates += 1
            metrics = {"reward": grad.mean_reward(groups), "loss": fb.loss}
            metrics.update(length_metrics)
            log(trainer, result.step, metrics)
    if not updates:
        raise ValueError(
            "No trainable groups. Check the reward, try harder or easier questions, or raise max_tokens if answers were truncated."
        )


def distill(
    trainer: grad.Trainer,
    tasks: list[grad.Task],
    steps: int,
    sampling: Sampling,
    distiller: grad.OnPolicyDistiller,
) -> None:
    for step in range(steps):
        result = distiller.step(
            [t.prompt for t in task_batch(tasks, step)],
            sample={
                "num_samples": sampling.group_size,
                "thinking": "off",
                "max_tokens": sampling.max_tokens,
                "seed": sampling.seed + step,
            },
            optim=optim.AdamW(lr="auto", objective="rl"),
        )
        log(trainer, result.optim_step.step, result.metrics)


def chat(prompt: str | None, answer: str) -> dict[str, Any]:
    if prompt is None:
        raise ValueError("A chat needs a text prompt")
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        "train_on": "last",
    }


def update(
    trainer: grad.Trainer,
    batch: Sequence[Any],
    loss: Any,
    objective: Literal["sft", "rl", "dpo", "distill"] = "sft",
    **metrics: float,
) -> None:
    if not batch:
        raise ValueError(
            "No training examples survived selection. Check the tasks and filter."
        )
    fb = trainer.forward_backward(batch, loss=loss).result()
    step = trainer.optim_step(grad.optim.AdamW(lr="auto", objective=objective)).result()
    log(trainer, step.step, {"loss": fb.loss, **metrics})


def supervise(
    trainer: grad.Trainer,
    tasks: list[grad.Task],
    steps: int,
    examples: Callable[[grad.Task], Examples],
) -> None:
    """examples(task) yields the prompt/target pairs to teach for this task."""
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(steps):
        batch = [chat(q, a) for t in task_batch(tasks, i) for q, a in examples(t)]
        update(trainer, batch, grad.losses.CrossEntropy())


class PairLoss(grad.losses.CustomLoss):
    """Apply a paper's scalar objective to adjacent chosen and rejected answers."""

    def __init__(
        self,
        objective: PairObjective,
        reference: bool,
        *,
        normalize_ratios: bool = False,
    ) -> None:
        if normalize_ratios and not reference:
            raise ValueError(
                "Normalizing policy ratios requires reference log probabilities"
            )
        self.normalize_ratios = normalize_ratios
        self.objective = objective
        self.include_ref_logprobs = reference

    def compute(self, data: Any, out: Any) -> Any:
        torch = import_module("torch")

        if len(data) % 2:
            raise ValueError("Expected pairs of answers")
        sums, lengths, refs = [], [], []
        for i, lp in enumerate(out.logprobs):
            mask = out.mask(i)
            if mask.sum() <= 0:
                raise ValueError("One answer has no trainable tokens")
            lengths.append(mask.sum())
            sums.append((mask * lp).sum())
            if self.include_ref_logprobs:
                refs.append((mask * out.ref_logprobs[i]).sum())
        scores = torch.stack(sums).view(-1, 2)
        counts = torch.stack(lengths).view(-1, 2)
        mean = scores / counts
        ratios = scores - torch.stack(refs).view(-1, 2) if refs else None
        if self.normalize_ratios:
            ratios = ratios / counts
        return self.objective(scores, mean, ratios).mean()


def preferences(
    trainer: grad.Trainer,
    tasks: list[grad.Task],
    steps: int,
    objective: PairObjective,
    *,
    reference: bool = False,
) -> None:
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(steps):
        pairs = task_batch(tasks, i)
        records = [
            chat(t.prompt, answer)
            for t in pairs
            for answer in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, records, PairLoss(objective, reference), "dpo")


def rollouts(
    trainer: grad.Trainer,
    env: grad.Environment[Any],
    tasks: list[grad.Task],
    sampling: Sampling,
    i: int,
) -> Groups:
    return env.rollout_groups(
        trainer,
        tasks=task_batch(tasks, i),
        group_size=sampling.group_size,
        max_tokens=sampling.max_tokens,
        thinking="off",
        temperature=1.0,
        seed=sampling.seed + i,
    )


def self_train(
    trainer: grad.Trainer,
    env: grad.Environment[Any],
    tasks: list[grad.Task],
    steps: int,
    sampling: Sampling,
    select: Callable[[list[grad.Trajectory]], Iterable[grad.Trajectory]],
) -> None:
    """Regenerate from the current policy and fit the selected completions."""
    updates = 0
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(steps):
        groups = rollouts(trainer, env, tasks, sampling, i)
        batch = []
        for group in groups:
            candidates = [
                t for t in group if not t.failed and t.finish_reason != "length"
            ]
            if candidates:
                for t in select(candidates):
                    batch.extend(grad.Datum.from_trajectory(t))
        if batch:
            update(
                trainer,
                batch,
                grad.losses.CrossEntropy(),
                reward=grad.mean_reward(groups),
            )
            updates += 1
    if not updates:
        raise ValueError(
            "No eligible completions. Try more samples or a larger token budget."
        )


class IncompleteGeneration(ValueError):
    """A synthetic target was missing or truncated."""


def generate(
    trainer: grad.Trainer, prompts: Sequence[str], sampling: Sampling, seed: int
) -> list[str]:
    """Sample a single answer per chat. Never teach truncated generations."""
    samples = (
        trainer.sample(
            [{"messages": [{"role": "user", "content": q}]} for q in prompts],
            max_tokens=sampling.max_tokens,
            temperature=0.8,
            seed=seed,
            thinking="off",
        )
        .result()
        .results
    )
    if any(not s.samples for s in samples):
        raise IncompleteGeneration("Sampler returned no candidates")
    answers = [s.samples[0] for s in samples]
    if len(answers) != len(prompts) or any(
        not a.text.strip() or a.finish_reason == "length" for a in answers
    ):
        raise IncompleteGeneration(
            "Missing or incomplete synthetic answer. Increase max_tokens or simplify the prompt."
        )
    return [a.text.strip() for a in answers]


def synthesize(
    trainer: grad.Trainer,
    tasks: list[grad.Task],
    steps: int,
    sampling: Sampling,
    build: Callable[
        [list[grad.Task], Callable[[Sequence[str], int], list[str]]], Examples
    ],
) -> None:
    """Skip an incomplete round without mixing targets across prompts or stages."""
    updates = 0
    for i in range(steps):

        def ask(prompts: Sequence[str], stage: int, *, step: int = i) -> list[str]:
            return generate(
                trainer, prompts, sampling, sampling.seed + 10 * step + stage
            )

        try:
            examples = build(task_batch(tasks, i), ask)
            data = [chat(q, a) for q, a in examples]
        except IncompleteGeneration as exc:
            print(f"Skipped synthetic batch {i + 1}: {exc}", file=sys.stderr)
            continue
        if data:
            update(trainer, data, grad.losses.CrossEntropy())
            updates += 1
    if not updates:
        raise ValueError(
            "No complete synthetic batches. Increase max_tokens or simplify the prompt."
        )


def answer_scores(
    trainer: grad.Trainer, chats: Sequence[dict[str, Any]], *, weights: str = "current"
) -> list[float]:
    """Mean log probability of each answer, excluding prompt and padding."""
    rendered = trainer.render(chats).result().data
    scores = trainer.forward(rendered, weights=weights).result().logprobs
    result = []
    for datum, row in zip(rendered, scores, strict=True):
        mask = datum.weights
        if sum(mask) <= 0:
            raise ValueError("Answer has no trainable tokens")
        result.append(
            float(sum(w * lp for w, lp in zip(mask, row, strict=True)) / sum(mask))
        )
    return result


def demonstrations(
    env: grad.HarborEnvironment, tasks: Iterable[grad.Task]
) -> Iterable[tuple[grad.Task, dict[str, Any]]]:
    """Read labeled trajectories stored beside each oracle. Never execute commands."""
    import json

    for task in tasks:
        if not task.id or task.id not in env.harbor_tasks:
            raise ValueError(f"No Harbor package for task {task.id}")
        path = env.harbor_tasks[task.id].path / "solution" / "traces.json"
        for trace in json.loads(path.read_text()):
            if type(trace.get("passed")) is not bool:
                raise ValueError(f"{path}: each trace needs a boolean passed label")
            yield task, trace


def tool_chat(
    env: grad.HarborEnvironment,
    task: grad.Task,
    trace: dict[str, Any],
    *,
    explain: bool = True,
    last_only: bool = False,
) -> dict[str, Any]:
    """Convert recorded bash actions to the same tool messages the sampler sees."""
    import json

    tools = [t for t in env.tools() or [] if t["function"]["name"] == "bash"]
    if not tools:
        raise ValueError("The demonstration requires a bash tool")
    messages = task.prompt_messages()
    turns = trace["turns"]
    if not turns:
        raise ValueError("A demonstration needs at least one action")
    for i, (note, command, observation) in enumerate(turns):
        if not command.strip():
            raise ValueError("Empty action in demonstration")
        call_id = f"call_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": note if explain else "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": command}),
                        },
                    }
                ],
            }
        )
        if i < len(turns) - 1:
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": observation}
            )
    return {
        "messages": messages,
        "tools": tools,
        "train_on": "last" if last_only else "all_assistant",
        "thinking": "off",
    }
