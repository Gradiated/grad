if __package__:
    from .training import supervise
else:
    from training import supervise


def train(trainer, tasks, *, steps=4):
    # Score the pool once with an external judge before training.
    chosen = [t for t in tasks if t.metadata["score"] >= 4.5]
    supervise(trainer, chosen, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
