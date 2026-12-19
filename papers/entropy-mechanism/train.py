import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    tokens = [(d, i) for d in batch for i, w in enumerate(d.weights) if w]
    if len(tokens) > 1:
        lp = sum(d.sampling_logprobs[i] for d, i in tokens) / len(tokens)
        adv = sum(d.advantages[i] for d, i in tokens) / len(tokens)

        def covariance(token):
            d, i = token
            return (d.sampling_logprobs[i] - lp) * (d.advantages[i] - adv)

        ranked = sorted(tokens, key=covariance, reverse=True)
        for d, i in ranked[: max(1, len(tokens) // 100)]:
            if covariance((d, i)) > 0:
                d.weights[i] = 0
    return batch, grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
