"""Single-turn math environment for the Grad Python SDK."""

from grad import Environment, Rubric, Scorer
from grad.validators import math_equivalence_matches


def score(trajectory):
    return float(math_equivalence_matches(trajectory.text, trajectory.expected_output))


def build(tasks):
    return Environment(
        tasks=tasks,
        system_prompt=r"Solve the problem. Put the final answer in \boxed{...}.",
        rubric=Rubric([Scorer("math", fn=score)]),
        max_turns=1,
        version="math-reasoning-v1",
    )
