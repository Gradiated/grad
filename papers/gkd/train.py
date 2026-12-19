import grad
from paper_runtime import distill, run


def train(trainer, env, tasks, config, variant, teacher):
    method = grad.OnPolicyDistiller(trainer, teacher, mode="jsd")
    distill(trainer, tasks, config, method)


if __name__ == "__main__":
    run(train, ["gkd"])
