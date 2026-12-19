if __package__:
    from .training import answer_scores, chat, supervise
else:
    from training import answer_scores, chat, supervise


def gain(trainer, env, t):
    call = " [calc(" + t.metadata["expression"] + ")"
    result = env.calculate(t.metadata["expression"])
    prompts = [
        t.prompt + suffix for suffix in ("", call + "]", call + " -> " + result + "]")
    ]
    plain, empty, full = answer_scores(
        trainer, [chat(q, t.expected_output) for q in prompts]
    )
    return full - max(plain, empty)


def train(trainer, tasks, *, env, steps=4, threshold=0.0):
    selected = [t for t in tasks if gain(trainer, env, t) >= threshold]

    def examples(t):
        expr = t.metadata["expression"]
        yield t.prompt, f"[calc({expr}) -> {env.calculate(expr)}] {t.expected_output}"

    supervise(trainer, selected, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
