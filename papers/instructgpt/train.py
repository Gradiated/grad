import torch.nn.functional as F

if __package__:
    from .training import PairLoss, chat, task_batch, update
else:
    from training import PairLoss, chat, task_batch, update


def ranking_loss(total, mean, ratios):
    return -F.logsigmoid(total[:, 0] - total[:, 1])


def score_prompt(question, answer):
    return f"Question: {question}\nAnswer: {answer}\nWould the user prefer this answer?"


def train(trainer, tasks, *, steps=4):
    for i in range(steps):
        pairs = [
            chat(score_prompt(t.prompt, a), "Yes")
            for t in task_batch(tasks, i)
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, pairs, PairLoss(ranking_loss, False), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
