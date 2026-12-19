import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rollouts, update
else:
    from training import DEFAULT_SAMPLING, rollouts, update


def proxy(t):
    return float("boxed" in t.text) + len(t.text) / 1000


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, n=4):
    for i in range(steps):
        groups = rollouts(trainer, env, tasks, sampling, i)
        best = [
            max(candidates, key=proxy)
            for g in groups
            if (candidates := [t for t in g[:n] if not t.failed])
        ]
        data = [d for t in best for d in grad.Datum.from_trajectory(t)]
        if not best:
            raise ValueError("No candidates to rank")
        update(
            trainer,
            data,
            grad.losses.CrossEntropy(),
            proxy=sum(map(proxy, best)) / len(best),
            gold=sum(t.reward for t in best) / len(best),
        )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
