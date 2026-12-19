import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.RLOO())
    return batch, grad.losses.ImportanceSampling(
        scale=1 / len(batch)
    ) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
