import grad
from paper_runtime import normalized_ppo, rl, run


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, env, tasks, config, variant, teacher):
    rl(trainer, env, tasks, config, objective)


if __name__ == "__main__":
    run(train, ["grpo"])
