import torch.nn.functional as F
from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    beta, margin = 2.0, 1.0
    return -F.logsigmoid(beta * (mean[:, 0] - mean[:, 1]) - margin)


def train(trainer, env, tasks, config, variant, teacher):
    preferences(trainer, tasks, config, objective, reference=False)


if __name__ == "__main__":
    run(train, ["simpo"])
