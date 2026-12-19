from paper_runtime import run
from post_training import supervise


def train(trainer, env, tasks, config, variant, teacher):
    # Score the pool once with an external judge before training.
    chosen = [t for t in tasks if t.metadata["score"] >= 4.5]
    supervise(trainer, chosen, config, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    run(train, ["alpagasus"])
