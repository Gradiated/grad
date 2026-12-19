"""Ablate reward standardization independently of the response-length divisor."""

import grad
from paper_runtime import normalized_ppo, rl, run

#                         divide by group std, use the fixed response budget
VARIANTS = {
    "grpo": (True, False),
    "fixed-length": (True, True),
    "center-only": (False, False),
    "dr-grpo": (False, True),
}


def objective(groups, variant, max_tokens):
    standardize, fixed = VARIANTS[variant]
    estimator = (
        grad.advantages.GroupStd() if standardize else grad.advantages.GroupMean()
    )
    batch = grad.with_advantages(groups, estimator)
    loss = (
        normalized_ppo(batch, budget=max_tokens if fixed else None) if batch else None
    )
    return batch, loss


def train(trainer, env, tasks, config, variant, teacher):
    rl(
        trainer,
        env,
        tasks,
        config,
        lambda groups: objective(groups, variant, config["max_tokens"]),
    )


if __name__ == "__main__":
    run(train, VARIANTS)
