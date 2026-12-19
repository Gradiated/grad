from paper_runtime import run
from post_training import supervise


def examples(t):
    yield t.prompt, t.expected_output


def train(trainer, env, tasks, config, variant, teacher):
    # Each target should be the teacher's answer to the same instruction.
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["gpt4-instructions"])
