import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
