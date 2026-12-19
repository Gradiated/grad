import grad

if __package__:
    from .training import DEFAULT_SAMPLING, chat, task_batch, update
else:
    from training import DEFAULT_SAMPLING, chat, task_batch, update


def value(trainer, env, t, prefix, sampling, seed):
    task = grad.Task(
        prompt=t.prompt + "\nContinue:" + prefix, expected_output=t.expected_output
    )
    group = env.rollout_groups(
        trainer,
        tasks=[task],
        group_size=sampling.group_size,
        max_tokens=sampling.max_tokens,
        temperature=1.0,
        thinking="off",
        seed=seed,
    )[0]
    scores = [x.reward for x in group if not x.failed]
    if not scores:
        raise ValueError("No successful continuation requests")
    return sum(scores) / len(scores)


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        data = []
        for t in task_batch(tasks, i):

            def estimate(prefix, task=t, seed=sampling.seed + 100 * i):
                return value(trainer, env, task, prefix, sampling, seed)

            parts = t.metadata["rejected"].split(". ")
            lo, hi = 0, len(parts)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                prefix = ". ".join(parts[:mid])
                ok = estimate(prefix) > 0
                data.append(
                    chat(
                        t.prompt + " Steps: " + prefix + " Recoverable?",
                        "Yes" if ok else "No",
                    )
                )
                if ok:
                    lo = mid
                else:
                    hi = mid - 1
        update(trainer, data, grad.losses.CrossEntropy())


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
