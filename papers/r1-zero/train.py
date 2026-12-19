import grad

if __package__:
    from .training import DEFAULT_SAMPLING, normalized_ppo, rl
else:
    from training import DEFAULT_SAMPLING, normalized_ppo, rl


def objective(groups):
    for group in groups:
        for t in group:
            if t.failed:
                continue
            # Give a separate point for a correctly delimited final answer.
            formatted = "\\boxed{" in t.text and t.text.rstrip().endswith("}")
            t.reward = t.reward + float(formatted)
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
