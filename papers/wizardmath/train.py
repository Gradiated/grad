from paper_runtime import run
from post_training import synthesize


def build(tasks, ask):
    harder = ask(
        [
            f"Rewrite this as a two-step word problem with a unique numerical answer. Return only the question: {t.prompt}"
            for t in tasks
        ],
        0,
    )
    solutions = ask(
        [q + " Show your arithmetic and put the answer in a box." for q in harder], 1
    )
    return zip(harder, solutions, strict=True)


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["wizardmath"])
