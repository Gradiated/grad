if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    good, bad = t.expected_output, t.metadata["rejected"]
    for first, second, answer in [(good, bad, "1"), (bad, good, "2")]:
        yield (
            f"{t.prompt}\n1. {first}\n2. {second}\nWhich summary is more faithful?",
            answer,
        )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
