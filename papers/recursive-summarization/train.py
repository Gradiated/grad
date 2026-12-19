if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    children = t.metadata["sections"]
    for sentence, summary in zip(t.prompt.split(". "), children, strict=True):
        yield "Summarize: " + sentence, summary
    yield "Combine these summaries: " + " ".join(children), t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
