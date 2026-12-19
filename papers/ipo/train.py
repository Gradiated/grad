if __package__:
    from .training import preferences
else:
    from training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    tau = 0.1
    target = 1 / (2 * tau)
    return (ratios[:, 0] - ratios[:, 1] - target).square()


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=True)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
