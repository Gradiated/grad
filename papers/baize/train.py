if __package__:
    from .training import DEFAULT_SAMPLING, synthesize
else:
    from training import DEFAULT_SAMPLING, synthesize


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


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
