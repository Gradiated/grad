import torch.nn.functional as F

if __package__:
    from .training import preferences
else:
    from training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    # Treat the rejected answer as the sequence to forget.
    beta = 0.1
    return -(2 / beta) * F.logsigmoid(-beta * ratios[:, 1])


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=True)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
