import torch

if __package__:
    from .training import preferences
else:
    from training import preferences


def train(trainer, tasks, *, steps=4, penalty=0.1):
    def objective(total, mean, ratios):
        feedback = mean[:, 1] - mean[:, 0]
        drift = (ratios + torch.exp(-ratios) - 1).mean(dim=1)
        return feedback + penalty * drift

    preferences(trainer, tasks, steps, objective, reference=True)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
