import torch.nn.functional as F
from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios, *, beta):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    return -F.logsigmoid(beta * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, env, tasks, config, variant, teacher):
    from functools import partial

    loss = partial(objective, beta=BETAS[variant])
    preferences(trainer, tasks, config, loss, reference=True)


BETAS = {"dpo": 0.1, "low-beta": 0.01, "high-beta": 0.5}

if __name__ == "__main__":
    run(train, BETAS)
