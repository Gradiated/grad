if __package__:
    from .training import DEFAULT_SAMPLING, synthesize
else:
    from training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    seeds = [t.prompt for t in tasks]
    prompts = ask(
        [
            f"Write one new task that uses the same skill as this example. Return only the new task. Example: {q}"
            for q in seeds
        ],
        0,
    )
    unique = list(
        dict.fromkeys(
            q for q in prompts if q.casefold() not in {s.casefold() for s in seeds}
        )
    )
    if not unique:
        raise ValueError("No new tasks generated")
    return zip(unique, ask(unique, 1), strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
