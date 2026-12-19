"""Single-turn math environment for the Grad Python SDK."""

from grad import Environment, Rubric, Scorer
from grad.validators import math_equivalence_matches


def score(trajectory):
    return float(math_equivalence_matches(trajectory.text, trajectory.expected_output))


def build(tasks):
    return Environment(
        tasks=tasks,
        system_prompt=r"Give one short calculation and put the final answer in \boxed{...}.",
        rubric=Rubric([Scorer("math", fn=score)]),
        max_turns=1,
        version="math-reasoning-v1",
    )


def load_tasks(path):
    import json

    from grad import Task

    tasks = []
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(raw)
        if not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "answer")
        ):
            raise ValueError(f"{path}:{line} needs prompt and answer strings")
        tasks.append(
            Task(
                id=str(line),
                prompt=row["prompt"],
                expected_output=row["answer"],
                metadata={"hint": row.get("hint", row["answer"])},
            )
        )
    return tasks
