from paper_runtime import run
from post_training import supervise


def examples(t):
    category = t.metadata["category"]
    yield (
        f"Definition: Solve this {category} task. Give only the requested output.\nInput: {t.prompt}\nOutput:",
        t.expected_output,
    )


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["super-natural-instructions"])
