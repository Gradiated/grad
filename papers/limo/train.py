from paper_runtime import run
from post_training import supervise


def examples(t):
    yield t.prompt, t.metadata["rationale"] + " \\boxed{" + t.expected_output + "}"


def train(trainer, env, tasks, config, variant, teacher):
    # Keep the most detailed available solutions as a small curation ablation.
    tasks = sorted(tasks, key=lambda t: len(t.metadata["rationale"]), reverse=True)[:8]
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["limo"])
