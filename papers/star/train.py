import grad

if __package__:
    from .training import DEFAULT_SAMPLING, chat, rollouts, update
else:
    from training import DEFAULT_SAMPLING, chat, rollouts, update


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        batch = []
        for group in rollouts(trainer, env, tasks, sampling, i):
            good = next((t for t in group if not t.failed and t.reward == 1), None)
            if good:
                batch.extend(grad.Datum.from_trajectory(good))
                continue
            # Rationalize missed questions with the answer visible, then remove the hint.
            t = group[0]
            question = next(m["content"] for m in t.messages if m["role"] == "user")
            hinted = grad.Task(
                prompt=question
                + " The answer is "
                + t.expected_output
                + ". Explain why.",
                expected_output=t.expected_output,
            )
            retries = env.rollout_groups(
                trainer,
                tasks=[hinted],
                group_size=1,
                max_tokens=sampling.max_tokens,
                thinking="off",
                temperature=1.0,
                seed=sampling.seed + i + 1000,
            )
            for retry in retries[0]:
                if not retry.failed and retry.reward == 1:
                    batch.append(chat(question, retry.text))
        update(trainer, batch, grad.losses.CrossEntropy())


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
