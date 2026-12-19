if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    category = t.metadata["category"]
    yield (
        f"Definition: Solve this {category} task. Give only the requested output.\nInput: {t.prompt}\nOutput:",
        t.expected_output,
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
