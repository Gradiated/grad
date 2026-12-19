import grad
from paper_runtime import rl, run


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, grad.losses.PPO(clip_low=0.2, clip_high=0.28) if batch else None


def train(trainer, env, tasks, config, variant, teacher):
    rl(trainer, env, tasks, config, objective, dynamic=True, updates_per_batch=2)


if __name__ == "__main__":
    run(train, ["dapo"])
