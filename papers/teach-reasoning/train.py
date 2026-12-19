from paper_runtime import run
from post_training import supervise


def examples(t):
    yield t.prompt, t.metadata["rationale"] + " So the answer is " + t.expected_output


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["teach-reasoning"])
