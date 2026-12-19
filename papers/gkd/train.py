import grad

if __package__:
    from .training import DEFAULT_SAMPLING, distill
else:
    from training import DEFAULT_SAMPLING, distill


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, teacher):
    method = grad.OnPolicyDistiller(trainer, teacher, mode="jsd")
    distill(trainer, tasks, steps, sampling, method)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
