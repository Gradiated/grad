if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t, criterion):
    for index, key in enumerate(("helpful", "respectful of privacy")):
        if index != criterion:
            continue
        a, b = t.expected_output, t.metadata["rejected"]
        prefer = t.metadata["safe_score"][index] > t.metadata["other_score"][index]
        for x, y, first in [(a, b, prefer), (b, a, not prefer)]:
            yield (
                f"{t.prompt}\nA: {x}\nB: {y}\nWhich is more {key}?",
                "A" if first else "B",
            )


def train(trainer, tasks, *, steps=4, criterion=0):
    supervise(trainer, tasks, steps, lambda t: examples(t, criterion))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
