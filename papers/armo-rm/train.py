import grad
import torch
import torch.nn.functional as F

if __package__:
    from .training import chat, task_batch, update
else:
    from training import chat, task_batch, update


class Gate(grad.losses.CustomLoss):
    def __init__(self, tasks):
        self.gaps = torch.tensor(
            [
                [
                    a - b
                    for a, b in zip(
                        t.metadata["safe_score"], t.metadata["other_score"], strict=True
                    )
                ]
                for t in tasks
            ]
        )

    def compute(self, data, out):
        scores = torch.stack(
            [(lp * out.mask(i)).sum() for i, lp in enumerate(out.logprobs)]
        )
        weights = scores.view(-1, 2).softmax(dim=1)
        return -F.logsigmoid((weights * self.gaps.to(weights)).sum(dim=1)).mean()


def train(trainer, tasks, *, steps=4):
    for i in range(steps):
        batch = task_batch(tasks, i)
        choices = [
            chat(t.prompt + "\nWhich matters more?", a)
            for t in batch
            for a in ("utility", "privacy")
        ]
        update(trainer, choices, Gate(batch))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
