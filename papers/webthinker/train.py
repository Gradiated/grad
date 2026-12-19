import torch.nn.functional as F

if __package__:
    from .training import PairLoss, chat, task_batch, update
else:
    from training import PairLoss, chat, task_batch, update


def loss(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4):
    for i in range(steps):
        pairs = []
        for t in task_batch(tasks, i):
            other = next(x for x in tasks if x.expected_output != t.expected_output)
            prompt = (
                t.prompt
                + "\nSource: "
                + t.metadata["document"]
                + "\nDraft a sourced answer."
            )
            for author in (t.expected_output, other.expected_output):
                pairs.append(chat(prompt, author + " [1]. " + t.metadata["document"]))
        update(trainer, pairs, PairLoss(loss, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
