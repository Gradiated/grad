from paper_runtime import run
from post_training import synthesize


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


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["self-instruct"])
