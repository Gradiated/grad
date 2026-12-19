import grad
from paper_runtime import normalized_ppo, rl, run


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


def train(trainer, env, tasks, config, variant, teacher):
    rl(trainer, env, tasks, config, objective)


if __name__ == "__main__":
    run(train, ["r1-zero"])
