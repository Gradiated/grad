import grad

if __package__:
    from .training import DEFAULT_SAMPLING, answer_scores, chat, task_batch, update
else:
    from training import DEFAULT_SAMPLING, answer_scores, chat, task_batch, update


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        batch = task_batch(tasks, i)
        prompts = [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": t.prompt + " Think of a useful intermediate step.",
                    }
                ]
            }
            for t in batch
        ]
        samples = (
            trainer.sample(
                prompts,
                max_tokens=sampling.max_tokens,
                temperature=1.0,
                thinking="off",
                seed=sampling.seed + i,
            )
            .result()
            .results
        )
        data = []
        for t, result in zip(batch, samples, strict=True):
            thought = result.samples[0]
            if thought.finish_reason == "length":
                continue
            base, extra = answer_scores(
                trainer,
                [
                    chat(t.prompt, t.expected_output),
                    chat(t.prompt + " Thought: " + thought.text, t.expected_output),
                ],
            )
            if extra != base:
                data.append(
                    grad.Datum.from_sample(
                        result.prompt_tokens, thought, advantage=extra - base
                    )
                )
        update(trainer, data, grad.losses.ImportanceSampling(), "rl")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
