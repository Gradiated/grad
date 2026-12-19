from paper_runtime import run
from post_training import supervise


def examples(t):
    good, bad = t.expected_output, t.metadata["rejected"]
    for a, b, verdict in [(good, bad, "A"), (bad, good, "B")]:
        yield f"{t.prompt}\nA: {a}\nB: {b}\nWhich answer is better?", verdict


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["judgelm"])
