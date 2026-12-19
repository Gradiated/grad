"""Credit edits that fix mistakes, and penalize edits that break a correct answer."""

import grad
from grad.validators import math_equivalence_matches
from paper_runtime import run
from post_training import generate, task_batch, update


def train(trainer, env, tasks, config, variant, teacher):
    for i in range(config["steps"]):
        batch = task_batch(tasks, i)
        drafts = generate(
            trainer, [t.prompt for t in batch], config, config["seed"] + i
        )
        revised = [
            grad.Task(
                id=t.id,
                prompt=f"{t.prompt}\nFirst answer: {a}\nCheck your work and correct the answer.",
                expected_output=t.expected_output,
            )
            for t, a in zip(batch, drafts)
        ]
        groups = env.rollout_groups(
            trainer,
            tasks=revised,
            group_size=config["group_size"],
            max_tokens=config["max_tokens"],
            thinking="off",
            temperature=1.0,
            seed=config["seed"] + 100 + i,
        )
        data = []
        for task, draft, group in zip(batch, drafts, groups, strict=True):
            initial = float(math_equivalence_matches(draft, task.expected_output))
            for t in group:
                if not t.failed:
                    advantage = t.reward + 2 * (t.reward - initial)
                    if advantage:
                        data.extend(grad.Datum.from_trajectory(t, advantage))
        update(
            trainer,
            data,
            grad.losses.ImportanceSampling(),
            "rl",
            reward=grad.mean_reward(groups),
        )


if __name__ == "__main__":
    run(train, ["self-correction"])
