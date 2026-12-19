if __package__:
    from .training import supervise
else:
    from training import supervise


def train(trainer, tasks, *, steps=4, weak=True):
    def examples(t):
        a, b = t.expected_output, t.metadata["rejected"]
        first = len(a) <= len(b) if weak else True
        for x, y, label in [(a, b, first), (b, a, not first)]:
            yield (
                f"{t.prompt}\nA: {x}\nB: {y}\nPick the better answer.",
                "A" if label else "B",
            )

    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
