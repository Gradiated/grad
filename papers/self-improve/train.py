from paper_runtime import run
from post_training import self_train


def select(group):
    from collections import Counter

    answers = [t.text.rsplit("boxed{", 1)[-1].split("}", 1)[0].strip() for t in group]
    answer, votes = Counter(answers).most_common(1)[0]
    return [t for t, a in zip(group, answers) if a == answer and votes > len(group) / 2]


def train(trainer, env, tasks, config, variant, teacher):
    self_train(trainer, env, tasks, config, select)


if __name__ == "__main__":
    run(train, ["self-improve"])
