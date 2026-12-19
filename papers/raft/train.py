from paper_runtime import run
from post_training import self_train


def select(group):
    return [max(group, key=lambda t: t.reward)]


def train(trainer, env, tasks, config, variant, teacher):
    self_train(trainer, env, tasks, config, select)


if __name__ == "__main__":
    run(train, ["raft"])
