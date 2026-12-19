if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    lemma = t.metadata["lemma"]
    yield t.prompt + "\n-- Propose an intermediate fact", lemma
    yield t.prompt + "\n  " + lemma + "\n  ", t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
