import grad
from paper_runtime import normalized_ppo, rl, run
from post_training import supervise


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, env, tasks, config, variant, teacher):
    if variant == "sft":
        supervise(
            trainer,
            tasks,
            config,
            lambda t: [
                (
                    t.prompt,
                    t.metadata["rationale"] + " \\boxed{" + t.expected_output + "}",
                )
            ],
        )
    else:
        rl(trainer, env, tasks, config, objective)


if __name__ == "__main__":
    run(train, ["sft", "grpo"])
