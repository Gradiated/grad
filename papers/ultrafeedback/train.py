import torch.nn.functional as F

if __package__:
    from .training import preferences
else:
    from training import preferences


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4):
    rated = [t for t in tasks if t.metadata["score"] >= 4]
    preferences(trainer, rated, steps, objective, reference=True)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
