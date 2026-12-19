from paper_runtime import run
from post_training import synthesize


def build(tasks, ask):
    examples = "\n".join(t.prompt for t in tasks)
    generated = ask(
        [
            f"Examples:\n{examples}\nWrite a new {t.metadata['category']} instruction. Output only that instruction."
            for t in tasks
        ],
        0,
    )
    replies = ask(generated, 1)
    rewrites = ask(
        [
            f"Paraphrase this request without changing its answer: {q}"
            for q in generated
        ],
        2,
    )
    return list(zip(generated, replies)) + list(zip(rewrites, replies))


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["unnatural-instructions"])
