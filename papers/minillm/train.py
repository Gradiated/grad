import grad
from paper_runtime import distill, run


def train(trainer, env, tasks, config, variant, teacher):
    method = grad.OnPolicyDistiller(
        trainer, teacher, mode="reverse_kl", center_baseline=True
    )
    distill(trainer, tasks, config, method)


if __name__ == "__main__":
    run(train, ["minillm"])
