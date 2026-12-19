from math import exp, sqrt

if __package__:
    from .training import chat, supervise
else:
    from training import chat, supervise


def sketch(datum, scores, width=64):
    projected = [0.0] * width
    for token, w, lp in zip(datum.tokens, datum.weights, scores, strict=True):
        key = int(token) * 2654435761
        projected[key % width] += w * (exp(lp) - 1) * (1 if (key // width) % 2 else -1)
    norm = sqrt(sum(v * v for v in projected))
    return [v / max(norm, 1e-12) for v in projected]


def train(trainer, tasks, *, steps=4, target="format"):
    batch = (
        trainer.render([chat(t.prompt, t.expected_output) for t in tasks]).result().data
    )
    scores = trainer.forward(batch, weights="initial").result().logprobs
    vectors = [sketch(d, s) for d, s in zip(batch, scores, strict=True)]
    examples = list(zip(tasks, vectors, strict=True))
    targets = [v for t, v in examples if t.metadata["category"] == target]
    if not targets:
        raise ValueError("Target category absent")
    direction = [sum(col) / len(col) for col in zip(*targets, strict=True)]
    pool = [
        (t, sum(a * b for a, b in zip(v, direction, strict=True)))
        for t, v in examples
        if t.metadata["category"] != target
    ]
    best = sorted(pool, key=lambda p: -p[1])[: max(1, len(pool) // 2)]
    supervise(
        trainer, [t for t, _ in best], steps, lambda t: [(t.prompt, t.expected_output)]
    )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
