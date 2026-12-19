import torch.nn.functional as F

if __package__:
    from .training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, update
else:
    from training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, update


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1])) - 0.1 * mean[:, 0]


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    updates = 0
    for i in range(steps):
        batch = []
        for group in rollouts(trainer, env, tasks, sampling, i):
            valid = [t for t in group if not t.failed]
            good = next((t for t in valid if t.reward == 1), None)
            bad = next((t for t in valid if t.reward == 0), None)
            if good and bad:
                prompt = next(
                    m["content"] for m in good.messages if m["role"] == "user"
                )
                batch.extend([chat(prompt, good.text), chat(prompt, bad.text)])
        if batch:
            update(trainer, batch, PairLoss(objective, True), "dpo")
            updates += 1
    if not updates:
        raise ValueError(
            "No mixed groups. Increase group_size or adjust the difficulty."
        )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
