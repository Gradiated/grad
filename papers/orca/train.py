if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    yield (
        "Explain each step to a student. " + t.prompt,
        t.metadata["rationale"] + " Therefore " + t.expected_output + ".",
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
