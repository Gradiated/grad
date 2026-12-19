import torch

if __package__:
    from .training import PairLoss, chat, task_batch, update
else:
    from training import PairLoss, chat, task_batch, update


class ConstrainedLoss(PairLoss):
    def __init__(self, pairs, multiplier):
        self.labels = torch.tensor(
            [[t.metadata[k] for k in ("safe_score", "other_score")] for t in pairs]
        )
        self.multiplier = multiplier
        super().__init__(self.objective_loss, False)

    def objective_loss(self, total, mean, ratios):
        policy = total.softmax(dim=1)
        utility, safety = self.labels.to(total).unbind(dim=2)
        cost = (policy * (1 - safety)).sum(dim=1)
        self.cost = cost.detach().mean().item()
        return self.multiplier * cost - (policy * utility).sum(dim=1)


def train(trainer, tasks, *, steps=4, limit=0.2):
    multiplier = 0.0
    for i in range(steps):
        pairs = task_batch(tasks, i)
        loss = ConstrainedLoss(pairs, multiplier)
        data = [
            chat(t.prompt, a)
            for t in pairs
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, data, loss, "dpo", multiplier=multiplier)
        multiplier = max(0.0, multiplier + 0.5 * (loss.cost - limit))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
