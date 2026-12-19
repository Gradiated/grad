from collections import defaultdict

import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    values = defaultdict(list)

    def objective(groups):
        batch = []
        returns = []
        for group in groups:
            for t in group:
                if t.failed:
                    continue
                for d in grad.Datum.from_trajectory(t):
                    for i, w in enumerate(d.weights):
                        if not w:
                            continue
                        key = tuple(d.tokens[:i])
                        history = values[key]
                        baseline = sum(history) / len(history) if history else 0.5
                        d.advantages[i] = t.reward - baseline
                        returns.append((key, t.reward))
                    batch.append(d)
        for key, reward in returns:
            values[key].append(reward)
        return batch, grad.losses.PPO()

    rl(trainer, env, tasks, steps, sampling, objective, updates_per_batch=2)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
