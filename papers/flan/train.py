if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    yield "Follow this instruction: " + t.prompt, t.expected_output
    yield "Task: " + t.prompt + "\nYour answer:", t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
