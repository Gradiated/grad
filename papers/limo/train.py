if __package__:
    from .training import supervise
else:
    from training import supervise


def examples(t):
    yield t.prompt, t.metadata["rationale"] + " \\boxed{" + t.expected_output + "}"


def train(trainer, tasks, *, steps=4):
    # Keep the most detailed available solutions as a small curation ablation.
    tasks = sorted(tasks, key=lambda t: len(t.metadata["rationale"]), reverse=True)[:8]
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
