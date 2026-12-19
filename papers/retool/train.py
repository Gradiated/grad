import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupMean())
    # Give each generated segment equal total weight.
    for d in batch:
        size = sum(d.weights)
        if size:
            d.weights = [x / size for x in d.weights]
    return batch, grad.losses.PPO(scale=1 / max(1, len(batch)))


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
