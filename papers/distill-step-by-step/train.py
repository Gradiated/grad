from paper_runtime import run
from post_training import supervise


def examples(t):
    yield "predict: " + t.prompt, t.expected_output
    yield "explain: " + t.prompt, t.metadata["rationale"]


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["distill-step-by-step"])
