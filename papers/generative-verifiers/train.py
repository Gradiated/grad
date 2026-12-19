from paper_runtime import run
from post_training import supervise


def examples(t):
    for trace, verdict in [
        (t.metadata["rationale"], "correct"),
        (t.metadata["rejected"], "incorrect"),
    ]:
        yield (
            f"Verify this solution. {t.prompt}\n{trace}",
            t.metadata["rationale"] + " Verdict: " + verdict,
        )


def train(trainer, env, tasks, config, variant, teacher):
    supervise(trainer, tasks, config, examples)


if __name__ == "__main__":
    run(train, ["generative-verifiers"])
