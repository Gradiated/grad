import torch.nn.functional as F
from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    # Treat the rejected answer as the sequence to forget.
    beta = 0.1
    return -(2 / beta) * F.logsigmoid(-beta * ratios[:, 1])


def train(trainer, env, tasks, config, variant, teacher):
    preferences(trainer, tasks, config, objective, reference=True)


if __name__ == "__main__":
    run(train, ["npo"])
