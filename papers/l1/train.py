import grad
from paper_runtime import normalized_ppo, rl, run


def objective(groups):
    for group in groups:
        for t in group:
            if t.failed:
                continue
            # Penalize departures from a target response length.
            length = sum(sum(segment.weights) for segment in t.segments)
            t.reward -= 0.2 * abs(length - 64) / 64
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, env, tasks, config, variant, teacher):
    rl(trainer, env, tasks, config, objective)


if __name__ == "__main__":
    run(train, ["l1"])
