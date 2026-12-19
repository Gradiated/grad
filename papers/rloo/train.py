import grad
from paper_runtime import rl, run


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.RLOO())
    return batch, grad.losses.ImportanceSampling(
        scale=1 / len(batch)
    ) if batch else None


def train(trainer, env, tasks, config, variant, teacher):
    rl(trainer, env, tasks, config, objective)


if __name__ == "__main__":
    run(train, ["rloo"])
