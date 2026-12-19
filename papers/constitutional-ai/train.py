if __package__:
    from .training import DEFAULT_SAMPLING, synthesize
else:
    from training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    principle = "Be honest about uncertainty. Remove unsupported claims and keep the answer useful."
    questions = [t.prompt for t in tasks]
    drafts = ask(questions, 0)
    critiques = ask(
        [
            f"Question: {q}\nDraft: {d}\nCritique the draft using this principle: {principle}"
            for q, d in zip(questions, drafts)
        ],
        1,
    )
    revisions = ask(
        [
            f"{q}\nDraft: {d}\nCritique: {c}\nReturn only the corrected answer."
            for q, d, c in zip(questions, drafts, critiques)
        ],
        2,
    )
    return zip(questions, revisions, strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
