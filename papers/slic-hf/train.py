import torch.nn.functional as F
from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    margin = 1.0
    calibration = F.relu(margin - total[:, 0] + total[:, 1])
    return calibration - 0.1 * total[:, 0]


def train(trainer, env, tasks, config, variant, teacher):
    preferences(trainer, tasks, config, objective, reference=False)


if __name__ == "__main__":
    run(train, ["slic-hf"])
