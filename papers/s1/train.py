if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    yield (
        t.prompt,
        "<think>" + t.metadata["rationale"] + "</think>\n" + t.expected_output,
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
