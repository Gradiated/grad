if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    yield t.prompt, "SEARCH " + t.metadata["query"]
    yield (
        t.prompt + "\nSource: " + t.metadata["document"],
        f'{t.expected_output} [1] "{t.metadata["document"]}"',
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
