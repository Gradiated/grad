from paper_runtime import run
from post_training import synthesize


def build(tasks, ask):
    seeds = [t.prompt for t in tasks]
    replies = ask(seeds, 0)
    followups = ask(
        [
            f"Question: {q}\nAnswer: {a}\nWrite one follow-up question a user might ask."
            for q, a in zip(seeds, replies)
        ],
        1,
    )
    chats = [
        f"User: {q}\nAssistant: {a}\nUser: {f}"
        for q, a, f in zip(seeds, replies, followups)
    ]
    return list(zip(seeds, replies)) + list(zip(chats, ask(chats, 2)))


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["baize"])
