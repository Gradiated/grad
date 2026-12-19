import grad
import torch.nn.functional as F

if __package__:
    from .training import PairLoss, chat, task_batch, update
else:
    from training import PairLoss, chat, task_batch, update

CHECK_STEPS = 2  # Exercise both supervised and preference updates.


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4):
    # The reference stays fixed at the initial weights of this trainer.
    for i in range(steps):
        batch = task_batch(tasks, i)
        if i < max(1, steps // 2):
            update(
                trainer,
                [chat(t.prompt, t.expected_output) for t in batch],
                grad.losses.CrossEntropy(),
            )
        else:
            pairs = [
                chat(t.prompt, a)
                for t in batch
                for a in (t.expected_output, t.metadata["rejected"])
            ]
            update(
                trainer, pairs, PairLoss(objective, True, normalize_ratios=True), "dpo"
            )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
