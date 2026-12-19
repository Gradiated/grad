from paper_runtime import run
from post_training import supervise


def examples(t):
    yield "Follow this instruction: " + t.prompt, t.expected_output
    yield "Task: " + t.prompt + "\nYour answer:", t.expected_output


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["flan"])
