"""Small training primitives. Paper-specific choices belong in train.py."""

import grad
from paper_runtime import log, task_batch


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


def supervise(trainer, tasks, config, examples):
    """examples(task) yields the prompt/target pairs to teach for this task."""
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(config["steps"]):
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


def preferences(trainer, tasks, config, objective, *, reference=False):
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(config["steps"]):
        pairs = task_batch(tasks, i)
        records = [
            chat(t.prompt, answer)
            for t in pairs
            for answer in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, records, PairLoss(objective, reference), "dpo")


def rollouts(trainer, env, tasks, config, i):
    return env.rollout_groups(
        trainer,
        tasks=task_batch(tasks, i),
        group_size=config["group_size"],
        max_tokens=config["max_tokens"],
        thinking="off",
        temperature=1.0,
        seed=config["seed"] + i,
    )


def self_train(trainer, env, tasks, config, select):
    """Regenerate from the current policy and fit the selected completions."""
    updates = 0
    if not tasks:
        raise ValueError("No tasks survived selection. Check the filter.")
    for i in range(config["steps"]):
        groups = rollouts(trainer, env, tasks, config, i)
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


def generate(trainer, prompts, config, seed):
    """Sample a single answer per chat. Never teach truncated generations."""
    samples = (
        trainer.sample(
            [{"messages": [{"role": "user", "content": q}]} for q in prompts],
            max_tokens=config["max_tokens"],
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


def synthesize(trainer, tasks, config, build):
    """One generation round followed by one supervised update."""
    for i in range(config["steps"]):

        def ask(prompts, stage, *, step=i):
            return generate(
                trainer, prompts, config, config["seed"] + 10 * step + stage
            )

        examples = build(task_batch(tasks, i), ask)
        update(trainer, [chat(q, a) for q, a in examples], grad.losses.CrossEntropy())
