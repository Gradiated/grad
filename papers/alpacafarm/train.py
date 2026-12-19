if __package__:
    from .training import answer_scores, chat, supervise
else:
    from training import answer_scores, chat, supervise


def train(trainer, tasks, *, steps=4, criteria=("accuracy", "brevity", "format")):
    def examples(t):
        a, b = t.expected_output, t.metadata["rejected"]
        chats = [
            chat(f"{t.prompt}\nA: {a}\nB: {b}\nPick one for {c}.", label)
            for c in criteria
            for label in "AB"
        ]
        scores = answer_scores(trainer, chats, weights="initial")
        votes = sum(x > y for x, y in zip(scores[::2], scores[1::2], strict=True))
        yield t.prompt, a if votes > len(criteria) / 2 else b

    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
