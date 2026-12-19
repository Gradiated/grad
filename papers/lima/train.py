if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    yield t.prompt, t.expected_output


def train(trainer, tasks, *, steps=4):
    # Use a small set with distinct tasks. Keep the first demonstration per prompt.
    tasks = list({t.prompt: t for t in reversed(tasks)}.values())
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
