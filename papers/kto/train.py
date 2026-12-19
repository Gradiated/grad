if __package__:
    from .training import preferences
else:
    from training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    # Use the detached, nonnegative batch KL proxy from this balanced set.
    baseline = ratios.detach().mean().clamp_min(0)
    gains = (0.1 * (ratios[:, 0] - baseline)).sigmoid()
    losses = (0.1 * (baseline - ratios[:, 1])).sigmoid()
    return 1 - (gains + losses) / 2


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=True)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
