if __package__:
    from .training import DEFAULT_SAMPLING, synthesize
else:
    from training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    evolved = ask(
        [
            f"Make this task harder by adding a constraint. Keep it answerable. Return the revised task alone: {t.prompt}"
            for t in tasks
        ],
        0,
    )
    return zip(evolved, ask(evolved, 1), strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
