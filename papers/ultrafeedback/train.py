import torch.nn.functional as F
from paper_runtime import run
from post_training import preferences


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, env, tasks, config, variant, teacher):
    rated = [t for t in tasks if t.metadata["score"] >= 4]
    preferences(trainer, rated, config, objective, reference=True)


if __name__ == "__main__":
    run(train, ["ultrafeedback"])
