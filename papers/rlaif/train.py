if __package__:
    from .training import answer_scores, chat, supervise
else:
    from training import answer_scores, chat, supervise


def train(trainer, tasks, *, steps=4, ai=True):
    def winner(t):
        a, b = t.expected_output, t.metadata["rejected"]
        if ai:
            prompt = f"{t.prompt}\nA: {a}\nB: {b}\nPick the better answer."
            left, right = answer_scores(
                trainer, [chat(prompt, label) for label in "AB"], weights="initial"
            )
            if right > left:
                a = b
        yield t.prompt, a

    supervise(trainer, tasks, steps, winner)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
