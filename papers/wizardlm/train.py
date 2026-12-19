from paper_runtime import run
from post_training import synthesize


def build(tasks, ask):
    evolved = ask(
        [
            f"Make this task harder by adding a constraint. Keep it answerable. Return the revised task alone: {t.prompt}"
            for t in tasks
        ],
        0,
    )
    return zip(evolved, ask(evolved, 1), strict=True)


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["wizardlm"])
