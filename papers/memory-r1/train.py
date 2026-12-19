import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = []
    for group in groups:
        valid = [t for t in group if not t.failed]
        baseline = sum(t.reward for t in valid) / max(1, len(valid))
        for t in valid:
            if t.reward != baseline:
                turns = grad.Datum.from_trajectory(t, t.reward - baseline)
                batch.extend(turns)
    return batch, grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
