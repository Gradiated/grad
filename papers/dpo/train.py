import torch.nn.functional as F

if __package__:
    from .training import preferences
else:
    from training import preferences


def objective(total, mean, ratios, *, beta):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    return -F.logsigmoid(beta * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, beta=0.1):
    from functools import partial

    loss = partial(objective, beta=beta)
    preferences(trainer, tasks, steps, loss, reference=True)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
