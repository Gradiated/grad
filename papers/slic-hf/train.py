import torch.nn.functional as F

if __package__:
    from .training import preferences
else:
    from training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    margin = 1.0
    calibration = F.relu(margin - total[:, 0] + total[:, 1])
    return calibration - 0.1 * total[:, 0]


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=False)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
