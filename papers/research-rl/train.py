import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    for group in groups:
        for t in group:
            actions = [m["content"] for m in t.messages if m["role"] == "assistant"]
            if not t.failed and actions:
                t.reward = 0.9 * t.reward + 0.1 * actions[0].startswith("SEARCH ")
    return grad.with_advantages(groups, grad.advantages.GroupStd()), grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
