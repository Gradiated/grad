import torch.nn.functional as F
from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    import torch

    # log(1 - exp(x)) is stable near zero with expm1.
    x = mean.clamp_max(-1e-7)
    odds = x - torch.log(-torch.expm1(x))
    return -mean[:, 0] - 0.1 * F.logsigmoid(odds[:, 0] - odds[:, 1])


def train(trainer, env, tasks, config, variant, teacher):
    preferences(trainer, tasks, config, objective, reference=False)


if __name__ == "__main__":
    run(train, ["orpo"])
