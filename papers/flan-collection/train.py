from paper_runtime import run
from post_training import supervise


def examples(t):
    yield "Question: " + t.prompt, t.expected_output
    yield "Write a question with this answer: " + t.expected_output, t.prompt


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["flan-collection"])
