from paper_runtime import run
from post_training import supervise


def examples(t):
    yield t.prompt, t.expected_output


def train(trainer, env, tasks, config, variant, teacher):
    # Use a small set with distinct tasks. Keep the first demonstration per prompt.
    tasks = list({t.prompt: t for t in reversed(tasks)}.values())
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["lima"])
