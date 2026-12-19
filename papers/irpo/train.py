import torch.nn.functional as F
from paper_runtime import run
from post_training import PairLoss, chat, rollouts, update


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1])) - 0.1 * mean[:, 0]


def train(trainer, env, tasks, config, variant, teacher):
    updates = 0
    for i in range(config["steps"]):
        batch = []
        for group in rollouts(trainer, env, tasks, config, i):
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
    run(train, ["irpo"])
