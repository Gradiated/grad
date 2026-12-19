from paper_runtime import run
from post_training import supervise


def examples(t):
    yield t.prompt, t.expected_output
    yield (
        t.prompt + " Explain your reasoning.",
        t.metadata["rationale"] + " Answer: " + t.expected_output,
    )


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["flan-t5"])
