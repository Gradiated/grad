from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    # Use the detached, nonnegative batch KL proxy from this balanced set.
    baseline = ratios.detach().mean().clamp_min(0)
    gains = (0.1 * (ratios[:, 0] - baseline)).sigmoid()
    losses = (0.1 * (baseline - ratios[:, 1])).sigmoid()
    return 1 - (gains + losses) / 2


def train(trainer, env, tasks, config, variant, teacher):
    preferences(trainer, tasks, config, objective, reference=True)


if __name__ == "__main__":
    run(train, ["kto"])
