import grad

if __package__:
    from .training import DEFAULT_SAMPLING, normalized_ppo, rl, supervise
else:
    from training import DEFAULT_SAMPLING, normalized_ppo, rl, supervise


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING, supervised=False):
    if supervised:
        supervise(
            trainer,
            tasks,
            steps,
            lambda t: [
                (
                    t.prompt,
                    t.metadata["rationale"] + " \\boxed{" + t.expected_output + "}",
                )
            ],
        )
    else:
        rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
