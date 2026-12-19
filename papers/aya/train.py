if __package__:
    from .training import supervise
else:
    from training import supervise


def train(trainer, tasks, *, steps=4, english_only=False):
    selected = [t for t in tasks if not english_only or t.metadata["language"] == "en"]
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
