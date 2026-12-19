"""Change either normalization without touching the training loop."""

import grad

if __package__:
    from .training import DEFAULT_SAMPLING, normalized_ppo, rollouts, update
else:
    from training import DEFAULT_SAMPLING, normalized_ppo, rollouts, update


def objective(groups, *, max_tokens, standardize=False, fixed_length=True):
    estimator = (
        grad.advantages.GroupStd() if standardize else grad.advantages.GroupMean()
    )
    batch = grad.with_advantages(groups, estimator)
    budget = max_tokens if fixed_length else None
    return batch, normalized_ppo(batch, budget=budget) if batch else None


def train(
    trainer,
    tasks,
    *,
    env,
    steps=4,
    sampling=DEFAULT_SAMPLING,
    standardize=False,
    fixed_length=True,
):
    updates = 0
    for step in range(steps):
        groups = rollouts(trainer, env, tasks, sampling, step)
        lengths = {}
        for reward, label in [(1, "correct_tokens"), (0, "incorrect_tokens")]:
            sizes = [
                sum(sum(s.weights) for s in t.segments)
                for group in groups
                for t in group
                if not t.failed and t.reward == reward
            ]
            if sizes:
                lengths[label] = sum(sizes) / len(sizes)
        batch, loss = objective(
            groups,
            max_tokens=sampling.max_tokens,
            standardize=standardize,
            fixed_length=fixed_length,
        )
        if batch:
            update(
                trainer, batch, loss, "rl", reward=grad.mean_reward(groups), **lengths
            )
            updates += 1
    if not updates:
        raise ValueError("No mixed rewards. Check your tasks or increase max_tokens.")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
