if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    draft = t.prompt + "\nDraft: " + t.metadata["rejected"]
    yield draft + "\nIdentify the issue.", t.metadata["issue"]
    yield draft + "\nFix this issue: " + t.metadata["issue"], t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
