import torch.nn.functional as F

if __package__:
    from .training import (
        DEFAULT_SAMPLING,
        PairLoss,
        answer_scores,
        chat,
        generate,
        task_batch,
        update,
    )
else:
    from training import (
        DEFAULT_SAMPLING,
        PairLoss,
        answer_scores,
        chat,
        generate,
        task_batch,
        update,
    )


def loss(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        batch = task_batch(tasks, i)
        drafts = generate(
            trainer, [t.prompt for t in batch], sampling, sampling.seed + i
        )
        pairs = []
        for t, draft in zip(batch, drafts, strict=True):
            candidates = [draft, t.expected_output]
            if draft == t.expected_output:
                continue
            verdicts = [
                chat(f"{t.prompt}\nAnswer: {a}\nIs it excellent?", "Yes")
                for a in candidates
            ]
            scores = answer_scores(trainer, verdicts)
            if scores[0] == scores[1]:
                continue
            if scores[0] < scores[1]:
                candidates.reverse()
            pairs.extend(chat(t.prompt, a) for a in candidates)
        update(trainer, pairs, PairLoss(loss, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
