from math import exp, log1p
from random import Random

if __package__:
    from .training import answer_scores, chat, supervise
else:
    from training import answer_scores, chat, supervise


def perturb(weights, scale, seed):
    rng = Random(seed)
    return [w + scale * rng.gauss(0, 1) for w in weights]


def mezo_step(weights, loss, seed, epsilon=1e-3, lr=0.1):
    plus = loss(perturb(weights, epsilon, seed))
    minus = loss(perturb(weights, -epsilon, seed))
    return perturb(weights, -lr * (plus - minus) / (2 * epsilon), seed)


def train(trainer, tasks, *, steps=4):
    records = [
        chat(t.prompt, a)
        for t in tasks
        for a in (t.expected_output, t.metadata["rejected"])
    ]
    scores = answer_scores(trainer, records)
    gaps = [
        (
            scores[2 * i] - scores[2 * i + 1],
            (len(t.expected_output) - len(t.metadata["rejected"])) / 100,
        )
        for i, t in enumerate(tasks)
    ]

    def dot(w, x):
        return sum(a * b for a, b in zip(w, x, strict=True))

    def loss(w):
        margins = [dot(w, x) for x in gaps]
        return sum(max(-m, 0) + log1p(exp(-abs(m))) for m in margins) / len(gaps)

    weights = [1.0, 0.0]
    for i in range(steps):
        weights = mezo_step(weights, loss, i)
    winners = {
        t.prompt: t.expected_output if dot(weights, x) >= 0 else t.metadata["rejected"]
        for t, x in zip(tasks, gaps, strict=True)
    }
    supervise(trainer, tasks, steps, lambda t: [(t.prompt, winners[t.prompt])])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
