"""Composable trainer operations. Import from grad.training or edit the snapshot in a paper fork."""

import sys
from dataclasses import dataclass

import grad
from grad import losses, optim


@dataclass(frozen=True)
class Sampling:
    """Generation settings shared by rollout, synthesis and distillation loops."""

    group_size: int = 4
    max_tokens: int = 256
    seed: int = 11


DEFAULT_SAMPLING = Sampling()


def normalized_ppo(batch, *, budget=None):
    """Mean over responses. A fixed budget removes the per-response length divisor."""
    for datum in batch:
        divisor = budget or sum(datum.weights)
        if divisor <= 0:
            raise ValueError("Completion has no trainable tokens")
        datum.weights = [w / divisor for w in datum.weights]
    # Explicit scale prevents the trainer from renormalizing the token weights.
    return losses.PPO(scale=1 / len(batch))


def log(trainer, step, metrics):
    trainer.log_metrics(metrics, step=step)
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


def task_batch(tasks, index):
    # Rotate through a partial final batch without losing or duplicating a task.
    start = index * 4 % len(tasks)
    return (tasks[start : start + 4] + tasks[: max(0, start + 4 - len(tasks))])[
        : len(tasks)
    ]


def rl(
    trainer,
    env,
    tasks,
    steps,
    sampling,
    objective,
    *,
    dynamic=False,
    updates_per_batch=1,
    revisit=False,
):
    """Reuse the original sampling logprobs across updates, bounded by the step budget."""
    updates = 0
    for step in range(0, steps, updates_per_batch):
        index = step // updates_per_batch
        if revisit:
            # Give a learned critic another rollout on the same prefixes.
            index //= 2
        options = {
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


def distill(trainer, tasks, steps, sampling, distiller):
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


def chat(prompt, answer):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        "train_on": "last",
    }


def update(trainer, batch, loss, objective="sft", **metrics):
    if not batch:
        raise ValueError(
            "No training examples survived selection. Check the tasks and filter."
        )
    fb = trainer.forward_backward(batch, loss=loss).result()
    step = trainer.optim_step(grad.optim.AdamW(lr="auto", objective=objective)).result()
    log(trainer, step.step, {"loss": fb.loss, **metrics})


def supervise(trainer, tasks, steps, examples):
    """examples(task) yields the prompt/target pairs to teach for this task."""
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(steps):
        batch = [chat(q, a) for t in task_batch(tasks, i) for q, a in examples(t)]
        update(trainer, batch, grad.losses.CrossEntropy())


class PairLoss(grad.losses.CustomLoss):
    """Apply a paper's scalar objective to adjacent chosen and rejected answers."""

    def __init__(self, objective, reference, *, normalize_ratios=False):
        self.normalize_ratios = normalize_ratios
        self.objective = objective
        self.include_ref_logprobs = reference

    def compute(self, data, out):
        import torch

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


def preferences(trainer, tasks, steps, objective, *, reference=False):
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


def rollouts(trainer, env, tasks, sampling, i):
    return env.rollout_groups(
        trainer,
        tasks=task_batch(tasks, i),
        group_size=sampling.group_size,
        max_tokens=sampling.max_tokens,
        thinking="off",
        temperature=1.0,
        seed=sampling.seed + i,
    )


def self_train(trainer, env, tasks, steps, sampling, select):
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


def generate(trainer, prompts, sampling, seed):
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
    answers = [s.samples[0] for s in samples]
    if len(answers) != len(prompts) or any(
        not a.text.strip() or a.finish_reason == "length" for a in answers
    ):
        raise ValueError(
            "Missing or incomplete synthetic answer. Increase max_tokens or simplify the prompt."
        )
    return [a.text.strip() for a in answers]


def synthesize(trainer, tasks, steps, sampling, build):
    """One generation round followed by one supervised update."""
    for i in range(steps):

        def ask(prompts, stage, *, step=i):
            return generate(
                trainer, prompts, sampling, sampling.seed + 10 * step + stage
            )

        examples = build(task_batch(tasks, i), ask)
        update(trainer, [chat(q, a) for q, a in examples], grad.losses.CrossEntropy())


def answer_scores(trainer, chats, *, weights="current"):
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
