if __package__:
    from .training import DEFAULT_SAMPLING, synthesize
else:
    from training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    questions = [t.prompt for t in tasks]
    principles = "Use precise language. Admit when information is missing. Avoid unsupported assumptions."
    guided = ask([f"Follow these principles: {principles}\n{q}" for q in questions], 0)
    # The principle prompt is private to the generator.
    return zip(questions, guided, strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
