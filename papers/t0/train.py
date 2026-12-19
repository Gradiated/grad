from paper_runtime import run
from post_training import supervise


def examples(t):
    for template in ("{q}", "Q: {q}\nA:", "What is the answer? {q}"):
        yield template.format(q=t.prompt), t.expected_output


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["t0"])
