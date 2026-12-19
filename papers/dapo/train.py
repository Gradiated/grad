import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, grad.losses.PPO(clip_low=0.2, clip_high=0.28) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    rl(
        trainer,
        env,
        tasks,
        steps,
        sampling,
        objective,
        dynamic=True,
        updates_per_batch=2,
    )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
