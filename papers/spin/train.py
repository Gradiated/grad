import torch.nn.functional as F

if __package__:
    from .training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, task_batch, update
else:
    from training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, task_batch, update


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        batch = []
        for task, group in zip(
            task_batch(tasks, i),
            rollouts(trainer, env, tasks, sampling, i),
            strict=True,
        ):
            for t in group:
                if (
                    not t.failed
                    and t.text.strip()
                    and t.text.strip() != task.expected_output
                ):
                    batch.extend(
                        [
                            chat(task.prompt, task.expected_output),
                            chat(task.prompt, t.text),
                        ]
                    )
        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
