from paper_runtime import run
from post_training import self_train


def select(group):
    return [t for t in group if t.reward == 1][:2]


def train(trainer, env, tasks, config, variant, teacher):
    self_train(trainer, env, tasks, config, select)


if __name__ == "__main__":
    run(train, ["rest-em"])
