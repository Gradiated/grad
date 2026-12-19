if __package__:
    from .training import supervise
else:
    from training import supervise


def train(trainer, tasks, *, steps=4, limit=16):
    if len(tasks) < limit:
        raise ValueError("Supply at least as many problems as the largest subset")
    supervise(
        trainer,
        tasks[:limit],
        steps,
        lambda t: [
            (t.prompt, t.metadata["rationale"] + " Answer: " + t.expected_output)
        ],
    )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
