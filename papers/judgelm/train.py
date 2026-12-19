if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    good, bad = t.expected_output, t.metadata["rejected"]
    for a, b, verdict in [(good, bad, "A"), (bad, good, "B")]:
        yield f"{t.prompt}\nA: {a}\nB: {b}\nWhich answer is better?", verdict


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
