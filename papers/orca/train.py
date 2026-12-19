from paper_runtime import run
from post_training import supervise


def examples(t):
    yield (
        "Explain each step to a student. " + t.prompt,
        t.metadata["rationale"] + " Therefore " + t.expected_output + ".",
    )


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["orca"])
