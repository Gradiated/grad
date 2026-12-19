from paper_runtime import run
from post_training import synthesize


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


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["constitutional-ai"])
