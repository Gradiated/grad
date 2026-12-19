import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    for group in groups:
        valid = [t for t in group if not t.failed]
        sizes = [sum(sum(s.weights) for s in t.segments) for t in valid]
        if not sizes:
            continue
        span = max(sizes) - min(sizes)
        if span:
            for t, n in zip(valid, sizes, strict=True):
                if t.reward == 1:
                    t.reward -= 0.2 * (n - min(sizes)) / span
    return grad.with_advantages(groups, grad.advantages.GroupStd()), grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
