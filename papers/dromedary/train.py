from paper_runtime import run
from post_training import synthesize


def build(tasks, ask):
    questions = [t.prompt for t in tasks]
    principles = "Use precise language. Admit when information is missing. Avoid unsupported assumptions."
    guided = ask([f"Follow these principles: {principles}\n{q}" for q in questions], 0)
    # The principle prompt is private to the generator.
    return zip(questions, guided, strict=True)


def train(trainer, env, tasks, config, variant, teacher):
    synthesize(trainer, tasks, config, build)


if __name__ == "__main__":
    run(train, ["dromedary"])
