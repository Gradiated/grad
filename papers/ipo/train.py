from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    tau = 0.1
    target = 1 / (2 * tau)
    return (ratios[:, 0] - ratios[:, 1] - target).square()


def train(trainer, env, tasks, config, variant, teacher):
    preferences(trainer, tasks, config, objective, reference=True)


if __name__ == "__main__":
    run(train, ["ipo"])
