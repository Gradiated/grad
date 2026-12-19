import grad
from paper_runtime import distill, run


def train(trainer, env, tasks, config, variant, teacher):
    hints = {task.prompt: task.metadata["hint"] for task in tasks}
    # Only the frozen teacher sees the hint. The student sees the bare question.
    method = grad.SelfDistiller(
        trainer, hint_fn=hints.__getitem__, teacher_weights="initial", mode="reverse_kl"
    )
    distill(trainer, tasks, config, method)


if __name__ == "__main__":
    run(train, ["sdft"])
