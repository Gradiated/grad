from paper_runtime import run
from post_training import supervise


def examples(t):
    if t.metadata.get("verdict"):
        yield (
            f"{t.prompt}\n{t.metadata['rationale']}\nIs the last step correct?",
            t.expected_output,
        )
        return
    for trace, verdict in [
        (t.metadata["rationale"], "Yes"),
        (t.metadata["rejected"], "No"),
    ]:
        yield f"{t.prompt}\n{trace}\nIs the last step correct?", verdict


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["process-supervision"])
