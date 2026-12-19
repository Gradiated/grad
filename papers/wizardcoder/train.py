if __package__:
    from .training import DEFAULT_SAMPLING, synthesize
else:
    from training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    harder = ask(
        [
            "Add one testable edge case to this task: "
            + t.prompt
            + "\n"
            + t.metadata["before"]
            for t in tasks
        ],
        0,
    )
    return list(zip(harder, ask(harder, 1), strict=True))


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
